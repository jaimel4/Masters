"""Source Hypothesis Transfer (SHOT) for cross-site ICH detection.

Implements the source-free domain adaptation method from Liang, Hu, He &
Feng (ICML 2020), "Do We Really Need to Access the Source Data?".

SHOT is **source-free**: only the target domain (CQ500) is used at adaptation
time.  The source model checkpoint provides a frozen classifier head; only the
feature extractor is updated.  This is the thesis's headline DA method because
a South African hospital cannot legally ship patient data to a US RSNA server
under POPIA, but it can run SHOT using a pre-trained checkpoint plus its own
unlabelled CT scans.

The joint adaptation loss on the target domain is::

    L_IM  = L_ent - L_div
    L_ent = (1/n) sum_i H(hat_y_i)          conditional entropy (confidence)
    L_div = H(hat_y_mean)                   marginal entropy (diversity)
    L_pl  = (1/n) sum_i CE(hat_y_i, p_i)   pseudo-label cross-entropy

    L_total = im_weight * L_IM + pseudo_weight * L_pl

**Multi-label adaptation (6-class ICH subtypes)**

Liang 2020 uses categorical softmax for a single-label problem.  Our ICH
detection is multi-label (epidural, subdural, subarachnoid, intraparenchymal,
intraventricular, any-ICH), so each class head is treated independently:

- ``conditional_entropy``: per-class Bernoulli entropy H(p) = -p log p - (1-p) log(1-p),
  averaged over the batch and summed over classes.
- ``marginal_entropy``: entropy of the mean predicted probability per class,
  summed over classes.  Prevents the trivial collapse where all predictions
  are 0.5.
- Pseudo-labels: for each class k independently, a positive centroid in
  feature space is the weighted average of features where hat_y_k > 0.5;
  the negative centroid is the weighted average where hat_y_k <= 0.5.  Each
  sample is assigned the pseudo-label argmin cosine-distance to its class
  centroid (0 or 1 per class).

References:
    Liang, J., Hu, R., He, R., & Feng, J. (2020). Do We Really Need to
    Access the Source Data? Source Hypothesis Transfer for Unsupervised
    Domain Adaptation. ICML. arXiv:2002.08546.

§6.6 of the research roadmap (domain adaptation for cross-site deployment).
Research / education only — NOT for clinical use.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stroke_engine.ml.da.coral import FeatureHook, flatten_features

logger = logging.getLogger(__name__)

_EPS = 1e-8


# ---------------------------------------------------------------------------
# Information Maximisation losses
# ---------------------------------------------------------------------------


def conditional_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-class Bernoulli conditional entropy, averaged over batch and classes.

    For multi-label predictions, each class k has an independent Bernoulli
    distribution parameterised by p_k = sigmoid(logits_k).  The per-class
    entropy is::

        H_k = -p_k log(p_k) - (1 - p_k) log(1 - p_k)

    This function returns the mean over both the batch dimension and the class
    dimension, which is equivalent to Liang (2020) Eq. (2) adapted to the
    multi-label case.

    Args:
        logits: Raw (unnormalised) model outputs, shape ``(N, K)``.

    Returns:
        Scalar tensor: mean Bernoulli entropy across all samples and classes.
    """
    if logits.dim() != 2:
        raise ValueError(
            f"conditional_entropy expects (N, K) logits; got shape {tuple(logits.shape)}"
        )
    p = torch.sigmoid(logits)
    # Clamp both p and 1-p independently so saturated logits (sigmoid -> 1.0
    # exactly in float32) cannot produce log(0) = -inf and hence NaN.
    p_clamped = p.clamp(_EPS, 1.0 - _EPS)
    one_minus_p_clamped = (1.0 - p).clamp(_EPS, 1.0 - _EPS)
    h = -(p_clamped * torch.log(p_clamped) + one_minus_p_clamped * torch.log(one_minus_p_clamped))
    return h.mean()


def marginal_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy of the mean prediction across the batch (diversity term).

    Computes the Bernoulli entropy of the average predicted probability for
    each class across the batch.  A high value indicates that the model is
    using all its class heads and not collapsing to a single dominant output::

        p_mean_k = (1/N) sum_i sigmoid(logits_{i,k})
        H_div = sum_k [ -p_mean_k log(p_mean_k) - (1 - p_mean_k) log(1 - p_mean_k) ]

    This is Liang (2020) Eq. (3) adapted to the multi-label case.

    Args:
        logits: Raw model outputs, shape ``(N, K)``.

    Returns:
        Scalar tensor: sum of Bernoulli entropies of the mean predictions.
    """
    if logits.dim() != 2:
        raise ValueError(f"marginal_entropy expects (N, K) logits; got shape {tuple(logits.shape)}")
    p_mean = torch.sigmoid(logits).mean(dim=0)  # (K,)
    p_clamped = p_mean.clamp(_EPS, 1.0 - _EPS)
    one_minus_p_clamped = (1.0 - p_mean).clamp(_EPS, 1.0 - _EPS)
    h = -(p_clamped * torch.log(p_clamped) + one_minus_p_clamped * torch.log(one_minus_p_clamped))
    return h.sum()


def information_maximisation_loss(
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Information Maximisation (IM) loss: conditional entropy minus diversity.

    Returns the three components individually so the caller can log them::

        L_ent = conditional_entropy(logits)   (want to minimise -> confident)
        L_div = marginal_entropy(logits)      (want to maximise -> diverse)
        L_IM  = L_ent - L_div

    Minimising ``L_IM`` simultaneously encourages confident per-sample
    predictions and prevents collapse to a trivial constant output.

    This implements Liang (2020) Eq. (4) adapted for multi-label ICH.

    Args:
        logits: Raw model outputs, shape ``(N, K)``.

    Returns:
        Tuple ``(L_ent, L_div, L_IM)`` of scalar tensors.
    """
    l_ent = conditional_entropy(logits)
    l_div = marginal_entropy(logits)
    l_im = l_ent - l_div
    return l_ent, l_div, l_im


# ---------------------------------------------------------------------------
# Freeze helper
# ---------------------------------------------------------------------------


def freeze_classifier_head(model: nn.Module, head_name: str) -> None:
    """Freeze all parameters in the named classifier head sub-module.

    Walks the dotted attribute path ``head_name`` on ``model`` and sets
    ``requires_grad = False`` on every parameter found there.  This is the
    SHOT invariant: the source classifier hypothesis is kept fixed; only the
    feature extractor adapts.

    Args:
        model: The full model (feature extractor + classifier).
        head_name: Dotted attribute path to the classifier head, e.g.
            ``"classifier"`` or ``"backbone.fc"``.

    Raises:
        AttributeError: If the path cannot be resolved on ``model``.
    """
    module = model
    for attr in head_name.split("."):
        if not hasattr(module, attr):
            raise AttributeError(
                f"freeze_classifier_head: model has no submodule {head_name!r} "
                f"(failed at {attr!r})"
            )
        module = getattr(module, attr)
    for p in module.parameters():
        p.requires_grad = False
    logger.debug(
        "Froze classifier head %r (%d params)", head_name, sum(1 for _ in module.parameters())
    )


# ---------------------------------------------------------------------------
# Pseudo-label computation
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_multilabel_pseudo_labels(
    model: nn.Module,
    feature_layer_name: str,
    classifier_head_name: str,
    loader: Any,
    device: torch.device,
    n_refine: int = 1,
) -> torch.Tensor:
    """Compute multi-label pseudo-labels via feature-space centroid assignment.

    Implements the SHOT pseudo-labelling procedure (Liang 2020, §3.2) adapted
    for the multi-label 6-class ICH setting:

    1. Forward-pass the entire target dataset; collect features ``f(x)`` and
       sigmoid predictions ``hat_y = sigmoid(g(f(x)))``.
    2. For each class k independently, compute:
       - positive centroid: c_k^+ = weighted mean of features where hat_y_k > 0.5,
         with weights = hat_y_k (soft assignment).
       - negative centroid: c_k^- = weighted mean of features where hat_y_k <= 0.5,
         with weights = (1 - hat_y_k) (soft assignment).
    3. Assign binary pseudo-label for sample i, class k as 1 if
       cos(f(x_i), c_k^+) > cos(f(x_i), c_k^-), else 0.
    4. Repeat steps 2-3 for ``n_refine`` additional iterations using hard
       assignments from the previous round (Liang §3.2 refinement).

    For classes where no samples are confidently positive or negative, the
    centroid defaults to the mean feature vector and pseudo-labels default to 0
    (safe fallback that does not propagate wrong gradients).

    Args:
        model: The full model (must have both ``feature_layer_name`` and
            ``classifier_head_name`` reachable as attributes).
        feature_layer_name: Dotted path to the feature extractor output, e.g.
            ``"backbone.avgpool"``.  Used via :class:`~coral.FeatureHook`.
        classifier_head_name: Dotted path to the frozen classifier head.
            Not used directly here; the full forward pass through ``model``
            already applies it.
        loader: DataLoader over target-domain samples.  Each batch may be a
            raw tensor, a 1-tuple ``(tensor,)``, or a 2-tuple
            ``(tensor, label)``.  Labels are always ignored.
        device: Device to run inference on.
        n_refine: Number of centroid-refinement iterations (Liang uses 1).

    Returns:
        Binary pseudo-label tensor of shape ``(N, K)`` with values in
        ``{0.0, 1.0}`` and ``dtype=torch.float32``.
    """
    model.eval()

    all_features: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []

    for batch in loader:
        images = batch[0] if isinstance(batch, tuple | list) else batch
        images = images.to(device)
        with FeatureHook(model, feature_layer_name) as hook:
            logits = model(images)
            feats = flatten_features(hook.features)  # (N_batch, d)

        probs = torch.sigmoid(logits)  # (N_batch, K)
        all_features.append(feats.cpu())
        all_probs.append(probs.cpu())

    F_mat = torch.cat(all_features, dim=0)  # (N, d)
    P_mat = torch.cat(all_probs, dim=0)  # (N, K)

    N, d = F_mat.shape
    K = P_mat.shape[1]

    # L2-normalise features for cosine similarity.
    F_norm = F.normalize(F_mat, p=2, dim=1)  # (N, d)

    # Initial soft assignments from sigmoid predictions.
    pseudo = (P_mat > 0.5).float()  # (N, K)  — starting guess

    # Per-class degeneracy fallback: if the model is essentially unanimous about
    # a class (all predictions > 0.95 or < 0.05), the positive and negative
    # centroids collapse to the same feature mean and cosine comparison becomes
    # noise.  In that case just trust the predictions.  Record which classes
    # are degenerate so we can restore their pseudo-labels after clustering.
    p_min = P_mat.min(dim=0).values  # (K,)
    p_max = P_mat.max(dim=0).values  # (K,)
    degenerate_per_class = (p_min > 0.95) | (p_max < 0.05)  # (K,)
    prediction_based_pseudo = (P_mat > 0.5).float()  # (N, K)

    for _iter in range(1 + n_refine):
        centroids_pos = torch.zeros(K, d)
        centroids_neg = torch.zeros(K, d)

        if _iter == 0:
            # Soft-weighted centroid using predicted probability as weight.
            for k in range(K):
                w_pos = P_mat[:, k].unsqueeze(1)  # (N, 1)
                w_neg = (1.0 - P_mat[:, k]).unsqueeze(1)  # (N, 1)
                sum_w_pos = w_pos.sum() + _EPS
                sum_w_neg = w_neg.sum() + _EPS
                centroids_pos[k] = (w_pos * F_mat).sum(dim=0) / sum_w_pos
                centroids_neg[k] = (w_neg * F_mat).sum(dim=0) / sum_w_neg
        else:
            # Hard-assignment centroid refinement (Liang §3.2 second pass).
            for k in range(K):
                pos_mask = pseudo[:, k] == 1.0
                neg_mask = ~pos_mask
                if pos_mask.any():
                    centroids_pos[k] = F_mat[pos_mask].mean(dim=0)
                else:
                    centroids_pos[k] = F_mat.mean(dim=0)
                if neg_mask.any():
                    centroids_neg[k] = F_mat[neg_mask].mean(dim=0)
                else:
                    centroids_neg[k] = F_mat.mean(dim=0)

        # L2-normalise centroids.
        c_pos = F.normalize(centroids_pos, p=2, dim=1)  # (K, d)
        c_neg = F.normalize(centroids_neg, p=2, dim=1)  # (K, d)

        # Cosine similarities: (N, K)
        sim_pos = F_norm @ c_pos.t()  # (N, d) x (d, K) = (N, K)
        sim_neg = F_norm @ c_neg.t()  # (N, K)

        pseudo = (sim_pos > sim_neg).float()  # (N, K)

    # Override degenerate classes with prediction-based labels.
    if degenerate_per_class.any():
        degenerate_idx = degenerate_per_class.nonzero(as_tuple=False).squeeze(1)
        pseudo[:, degenerate_idx] = prediction_based_pseudo[:, degenerate_idx]

    return pseudo  # (N, K) float32 in {0.0, 1.0}


# ---------------------------------------------------------------------------
# Step / epoch log dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SHOTStepLog:
    """Per-training-step telemetry from :class:`SHOTTrainer`."""

    im_loss: float
    ent_loss: float
    div_loss: float
    pseudo_loss: float
    total_loss: float


@dataclass
class SHOTEpochLog:
    """Per-epoch averages (populated by :meth:`SHOTTrainer.train`)."""

    epoch: int
    im_loss: float
    ent_loss: float
    div_loss: float
    pseudo_loss: float
    total_loss: float
    n_batches: int


# ---------------------------------------------------------------------------
# SHOT Trainer
# ---------------------------------------------------------------------------


class SHOTTrainer:
    """SHOT adaptation loop — source-free target-domain optimisation.

    At construction the classifier head is frozen.  Only the feature extractor
    receives gradient updates.  Two loss components drive adaptation:

    1. **Information Maximisation (IM)**: ``L_IM = L_ent - L_div``.
       Minimising entropy encourages confident predictions; the diversity
       term prevents trivial collapse to all-zero or all-one outputs.

    2. **Pseudo-label cross-entropy**: binary CE against cluster-derived hard
       labels, updated every ``refresh_pseudo_every`` epochs via
       :func:`compute_multilabel_pseudo_labels`.

    The combined loss::

        L_total = im_weight * L_IM + pseudo_weight * L_pl

    Liang (2020) paper defaults: im_weight=1.0, pseudo_weight=0.3.

    **Source data is not used at all during adaptation.**  Only the pre-trained
    checkpoint and the target-domain unlabelled loader are required.

    Args:
        model: Pre-trained backbone + classifier.  The classifier head
            ``classifier_head_name`` will have its parameters frozen at
            construction time.
        feature_layer_name: Dotted path to the penultimate feature layer
            (same as CORAL/DANN — e.g. ``"backbone.avgpool"``).
        classifier_head_name: Dotted path to the classifier head to freeze
            (e.g. ``"classifier"`` for DenseNet/EfficientNet,
            ``"backbone.fc"`` for ResNet-50 wrapped models).
        optimizer: Should cover only the feature extractor parameters (those
            with ``requires_grad=True`` after the head is frozen).  The caller
            is responsible for constructing this correctly; passing an
            optimizer that includes frozen head parameters wastes memory but
            does not break correctness.
        im_weight: Multiplier for the IM loss term (default 1.0).
        pseudo_weight: Multiplier for the pseudo-label CE loss (default 0.3,
            Liang 2020 default).
        refresh_pseudo_every: Recompute pseudo-labels every N epochs
            (default 1 = every epoch, as in Liang 2020).
        n_pseudo_refine: Number of centroid-refinement passes inside
            :func:`compute_multilabel_pseudo_labels` (default 1).
        warmup_epochs: Train IM-only (no pseudo-label CE) for this many
            epochs before enabling the pseudo-label branch.
        device: Torch device or string.
    """

    def __init__(
        self,
        model: nn.Module,
        feature_layer_name: str,
        classifier_head_name: str,
        optimizer: torch.optim.Optimizer,
        im_weight: float = 1.0,
        pseudo_weight: float = 0.3,
        refresh_pseudo_every: int = 1,
        n_pseudo_refine: int = 1,
        warmup_epochs: int = 0,
        device: torch.device | str = "cpu",
    ):
        if im_weight < 0:
            raise ValueError(f"im_weight must be >= 0, got {im_weight}")
        if pseudo_weight < 0:
            raise ValueError(f"pseudo_weight must be >= 0, got {pseudo_weight}")
        if refresh_pseudo_every < 1:
            raise ValueError(f"refresh_pseudo_every must be >= 1, got {refresh_pseudo_every}")
        if warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")

        self.model = model
        self.feature_layer_name = feature_layer_name
        self.classifier_head_name = classifier_head_name
        self.optimizer = optimizer
        self.im_weight = float(im_weight)
        self.pseudo_weight = float(pseudo_weight)
        self.refresh_pseudo_every = int(refresh_pseudo_every)
        self.n_pseudo_refine = int(n_pseudo_refine)
        self.warmup_epochs = int(warmup_epochs)
        self.device = torch.device(device)

        self.model.to(self.device)

        # Freeze the classifier head immediately.
        freeze_classifier_head(self.model, self.classifier_head_name)

        self.history: list[SHOTEpochLog] = []

        # Pseudo-label store: populated on first call to train_epoch.
        # Shape (N, K); None means "not yet computed".
        self._pseudo_labels: torch.Tensor | None = None
        # Index into the full-dataset pseudo-label buffer; reset per epoch.
        self._pseudo_idx: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _refresh_pseudo_labels(self, target_loader: Any) -> None:
        """Recompute pseudo-labels for the full target loader."""
        logger.debug("Refreshing pseudo-labels...")
        self._pseudo_labels = compute_multilabel_pseudo_labels(
            model=self.model,
            feature_layer_name=self.feature_layer_name,
            classifier_head_name=self.classifier_head_name,
            loader=target_loader,
            device=self.device,
            n_refine=self.n_pseudo_refine,
        ).to(self.device)
        self._pseudo_idx = 0
        logger.debug("Pseudo-labels shape: %s", tuple(self._pseudo_labels.shape))

    def _get_pseudo_batch(self, batch_size: int) -> torch.Tensor:
        """Slice the next ``batch_size`` rows from the pseudo-label buffer.

        Wraps around if we exhaust the buffer within an epoch (can happen when
        the target loader uses shuffle=True and the order diverges from the
        buffer order).  In practice the buffer is rebuilt every epoch so this
        only matters if ``refresh_pseudo_every`` > 1.
        """
        if self._pseudo_labels is None:
            raise RuntimeError("_pseudo_labels is None; call _refresh_pseudo_labels first.")
        N = self._pseudo_labels.size(0)
        start = self._pseudo_idx % N
        end = start + batch_size
        if end <= N:
            batch = self._pseudo_labels[start:end]
        else:
            # Wrap around (edge case: last batch spans buffer boundary).
            batch = torch.cat([self._pseudo_labels[start:], self._pseudo_labels[: end - N]], dim=0)
        self._pseudo_idx = (self._pseudo_idx + batch_size) % N
        return batch

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_step(
        self,
        target_batch: torch.Tensor,
        pseudo_batch: torch.Tensor,
        use_pseudo: bool = True,
    ) -> SHOTStepLog:
        """Run one optimisation step on a target batch.

        No source data is used.  The step:
        1. Forwards ``target_batch`` through the model.
        2. Computes IM loss (conditional entropy minus diversity).
        3. Optionally computes pseudo-label CE against ``pseudo_batch``.
        4. Backprops ``im_weight * L_IM + pseudo_weight * L_pl`` through the
           feature extractor only (classifier head is frozen).

        Args:
            target_batch: Images ``(N, C, H, W)`` from the target domain.
            pseudo_batch: Binary pseudo-labels ``(N, K)`` for this batch.
                Ignored when ``use_pseudo=False``.
            use_pseudo: Whether to include the pseudo-label CE term.  Set to
                False during warm-up epochs.

        Returns:
            :class:`SHOTStepLog` with all per-step losses (detached floats).
        """
        self.model.train()
        target_batch = target_batch.to(self.device)
        pseudo_batch = pseudo_batch.to(self.device)

        self.optimizer.zero_grad()
        logits = self.model(target_batch)

        l_ent, l_div, l_im = information_maximisation_loss(logits)

        if use_pseudo:
            # Clamp pseudo to valid label shape (handles batch-size edge cases).
            pl = pseudo_batch[: logits.size(0)]
            pseudo_loss = F.binary_cross_entropy_with_logits(logits, pl, reduction="mean")
        else:
            pseudo_loss = torch.tensor(0.0, device=self.device)

        total = self.im_weight * l_im + self.pseudo_weight * pseudo_loss
        total.backward()
        self.optimizer.step()

        return SHOTStepLog(
            im_loss=float(l_im.detach()),
            ent_loss=float(l_ent.detach()),
            div_loss=float(l_div.detach()),
            pseudo_loss=float(pseudo_loss.detach()),
            total_loss=float(total.detach()),
        )

    # ------------------------------------------------------------------
    # Epoch loop
    # ------------------------------------------------------------------

    def train_epoch(
        self,
        target_loader: Any,
        epoch_idx: int,
    ) -> SHOTEpochLog:
        """Run one full epoch of SHOT adaptation.

        Refreshes pseudo-labels at the start if ``epoch_idx %
        refresh_pseudo_every == 0`` (always on epoch 0).

        Args:
            target_loader: Iterable yielding target-domain batches.  Each
                element may be a raw tensor, ``(tensor,)`` or
                ``(tensor, _label)`` (labels are ignored).
            epoch_idx: Zero-indexed epoch number used to decide when to
                refresh pseudo-labels.

        Returns:
            :class:`SHOTEpochLog` with epoch-averaged losses.
        """
        # Always refresh on epoch 0 or on the schedule.
        if epoch_idx == 0 or (epoch_idx % self.refresh_pseudo_every == 0):
            self._refresh_pseudo_labels(target_loader)

        use_pseudo = epoch_idx >= self.warmup_epochs

        im_sum = 0.0
        ent_sum = 0.0
        div_sum = 0.0
        pl_sum = 0.0
        tot_sum = 0.0
        n_batches = 0

        for batch in target_loader:
            images = batch[0] if isinstance(batch, tuple | list) else batch
            images = images.to(self.device)
            batch_size = images.size(0)
            pseudo_batch = self._get_pseudo_batch(batch_size)

            log = self.train_step(images, pseudo_batch, use_pseudo=use_pseudo)
            im_sum += log.im_loss
            ent_sum += log.ent_loss
            div_sum += log.div_loss
            pl_sum += log.pseudo_loss
            tot_sum += log.total_loss
            n_batches += 1

        n = max(n_batches, 1)
        epoch_log = SHOTEpochLog(
            epoch=epoch_idx,
            im_loss=im_sum / n,
            ent_loss=ent_sum / n,
            div_loss=div_sum / n,
            pseudo_loss=pl_sum / n,
            total_loss=tot_sum / n,
            n_batches=n_batches,
        )
        self.history.append(epoch_log)
        return epoch_log

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def train(
        self,
        target_loader: Any,
        epochs: int,
        progress_cb: Callable[[SHOTEpochLog], None] | None = None,
    ) -> list[SHOTEpochLog]:
        """Train for ``epochs`` passes over the target loader.

        Args:
            target_loader: Target-domain unlabelled DataLoader.
            epochs: Number of passes over the target dataset.
            progress_cb: Optional callback invoked after each epoch with the
                :class:`SHOTEpochLog` for that epoch.

        Returns:
            List of :class:`SHOTEpochLog` records (also stored in
            :attr:`history`).
        """
        for ep in range(epochs):
            log = self.train_epoch(target_loader, epoch_idx=ep)
            if progress_cb is not None:
                progress_cb(log)
        return list(self.history)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        loader: Any,
        compute_auroc: bool = True,
    ) -> dict[str, float]:
        """Evaluate the model's classifier on a labelled loader.

        Mirrors :meth:`CORALTrainer.evaluate` and :meth:`DANNTrainer.evaluate`
        exactly.  Returns BCE loss and, when ``compute_auroc=True``, per-class
        and macro AUROC.

        Args:
            loader: Labelled DataLoader yielding ``(images, labels)`` tuples.
            compute_auroc: Compute AUROC metrics (requires scikit-learn).

        Raises:
            ValueError: If the loader yields unlabelled batches.
        """
        self.model.eval()
        cls_loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
        total_loss = 0.0
        n_batches = 0
        all_logits: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []

        for batch in loader:
            if not isinstance(batch, tuple | list) or len(batch) < 2:
                raise ValueError("evaluate() requires a labelled loader yielding (images, labels)")
            images, labels = batch[0], batch[1]
            images = images.to(self.device)
            labels = labels.to(self.device).float()
            logits = self.model(images)
            loss = cls_loss_fn(logits, labels)
            total_loss += float(loss.detach())
            n_batches += 1
            all_logits.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        metrics: dict[str, float] = {"loss": total_loss / max(n_batches, 1)}

        if compute_auroc and all_logits:
            try:
                from sklearn.metrics import roc_auc_score  # noqa: PLC0415

                probs = np.concatenate(all_logits, axis=0)
                lab = np.concatenate(all_labels, axis=0)
                aurocs = []
                for c in range(lab.shape[1]):
                    if len(np.unique(lab[:, c])) > 1:
                        aurocs.append(roc_auc_score(lab[:, c], probs[:, c]))
                if aurocs:
                    metrics["auroc_macro"] = float(np.mean(aurocs))
                if lab.shape[1] >= 6 and len(np.unique(lab[:, -1])) > 1:
                    metrics["auroc_any"] = float(roc_auc_score(lab[:, -1], probs[:, -1]))
            except ImportError:  # pragma: no cover
                pass

        return metrics

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint payload.

        Includes the model weights, optimizer state, training history, config
        hyperparameters, and the current pseudo-label buffer so a resumed run
        does not need to recompute them.
        """
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "history": [log.__dict__ for log in self.history],
            "feature_layer_name": self.feature_layer_name,
            "classifier_head_name": self.classifier_head_name,
            "im_weight": self.im_weight,
            "pseudo_weight": self.pseudo_weight,
            "refresh_pseudo_every": self.refresh_pseudo_every,
            "n_pseudo_refine": self.n_pseudo_refine,
            "warmup_epochs": self.warmup_epochs,
            "pseudo_labels": self._pseudo_labels.cpu() if self._pseudo_labels is not None else None,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        """Restore trainer state from a :meth:`state_dict` payload."""
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.history = [SHOTEpochLog(**log) for log in payload.get("history", [])]
        pl = payload.get("pseudo_labels")
        self._pseudo_labels = pl.to(self.device) if pl is not None else None


__all__ = [
    "SHOTEpochLog",
    "SHOTStepLog",
    "SHOTTrainer",
    "compute_multilabel_pseudo_labels",
    "conditional_entropy",
    "freeze_classifier_head",
    "information_maximisation_loss",
    "marginal_entropy",
]
