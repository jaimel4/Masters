"""Domain-Adversarial Neural Network (DANN) for cross-site ICH detection.

Implements the domain-adversarial training objective from Ganin & Lempitsky
(2015) and Ganin et al. (2016).  A gradient reversal layer (GRL) sits between
the shared feature extractor and a domain classifier, flipping the sign of
gradients that flow back into the backbone.  This forces the backbone to learn
domain-invariant representations: the domain classifier is trained to
distinguish RSNA (source) from CQ500 (target) slices, while the backbone is
trained to *confuse* the domain classifier.

The joint objective is::

    L_total = L_cls(source only) + lambda * L_domain(source + target)

where ``L_domain`` is binary cross-entropy (source=0, target=1) and ``lambda``
is scheduled from 0 to 1 following Ganin's sigmoid ramp::

    lambda(p) = 2 / (1 + exp(-gamma * p)) - 1,   p in [0, 1]

Key properties:
  - **Unsupervised on target**: no CQ500 labels are used for anything but
    optional post-hoc evaluation.
  - **Backbone-agnostic**: identical hook strategy to Deep CORAL; works with
    DenseNet-121, EfficientNet-B3, ResNet-50.
  - **Warm-up compatible**: set ``warmup_epochs`` to train the classifier
    alone before enabling domain adversarial loss (same API as CORALTrainer).

References:
    Ganin, Y., & Lempitsky, V. (2015). Unsupervised domain adaptation by
    backpropagation. ICML.

    Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H.,
    Laviolette, F., Marchand, M., & Lempitsky, V. (2016). Domain-adversarial
    training of neural networks. JMLR, 17(59), 1-35.

§6.6 of the research roadmap (domain adaptation for cross-site deployment).
Research / education only — NOT for clinical use.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from stroke_engine.ml.da.coral import FeatureHook, flatten_features

# ---------------------------------------------------------------------------
# Gradient reversal layer
# ---------------------------------------------------------------------------


class GradientReversalFn(torch.autograd.Function):
    """Gradient reversal layer (Ganin & Lempitsky, 2015).

    Forward pass is the identity; backward pass multiplies the gradient by
    ``-lambda_``.  This is the canonical DANN trick that forces the shared
    backbone to produce domain-invariant features.

    Call via the :func:`grad_reverse` helper rather than instantiating this
    class directly.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:  # type: ignore[override]
        ctx.lambda_ = float(lambda_)
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    """Apply gradient reversal to ``x`` with reversal strength ``lambda_``.

    Args:
        x: Input tensor (any shape).
        lambda_: Gradient reversal coefficient.  Typically in ``[0, 1]``
            following Ganin's schedule; larger values apply stronger domain
            confusion pressure.

    Returns:
        Tensor identical to ``x`` on the forward pass; gradients are negated
        and scaled by ``lambda_`` on the backward pass.
    """
    return GradientReversalFn.apply(x, lambda_)


# ---------------------------------------------------------------------------
# Lambda schedule
# ---------------------------------------------------------------------------


def compute_lambda(step: int, total_steps: int, gamma: float = 10.0) -> float:
    """Ganin's sigmoid lambda schedule.

    Ramps ``lambda`` smoothly from ~0 to ~1 over ``total_steps``::

        p = step / total_steps
        lambda = 2 / (1 + exp(-gamma * p)) - 1

    Args:
        step: Current global training step (0-indexed).
        total_steps: Total number of training steps (``epochs * steps_per_epoch``).
        gamma: Steepness of the sigmoid ramp.  Ganin et al. (2016) use 10.

    Returns:
        Float in ``(-1, 1)``; effectively 0 at step 0, 1 at step=total_steps.

    Raises:
        ValueError: if ``total_steps`` < 1.
    """
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    p = step / total_steps
    return float(2.0 / (1.0 + np.exp(-gamma * p)) - 1.0)


# ---------------------------------------------------------------------------
# Domain classifier
# ---------------------------------------------------------------------------


class DomainClassifier(nn.Module):
    """Small MLP domain discriminator (source vs target).

    Sits after the gradient reversal layer; predicts whether a feature vector
    came from the source (RSNA, label 0) or target (CQ500, label 1) domain.

    Architecture: FC(in_features -> hidden_dim) → ReLU → Dropout →
                  FC(hidden_dim -> hidden_dim//2) → ReLU → Dropout →
                  FC(hidden_dim//2 -> 1)

    The output is a single unnormalised logit; use ``BCEWithLogitsLoss``
    (sigmoid is fused into the loss for numerical stability).

    Args:
        in_features: Input feature dimension (backbone output width).
        hidden_dim: Width of the first hidden layer (default 256).
        dropout: Dropout probability applied after each hidden activation
            (default 0.5, matching Ganin et al.).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 256,
        dropout: float = 0.5,
    ):
        super().__init__()
        if in_features < 1:
            raise ValueError(f"in_features must be >= 1, got {in_features}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, max(1, hidden_dim // 2)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.net(x)


# ---------------------------------------------------------------------------
# Step / epoch log dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DANNStepLog:
    """Per-training-step telemetry from :class:`DANNTrainer`."""

    cls_loss: float
    domain_loss: float
    total_loss: float
    domain_acc: float
    lambda_value: float


@dataclass
class DANNEpochLog:
    """Per-epoch averages (populated by :meth:`DANNTrainer.train`)."""

    epoch: int
    cls_loss: float
    domain_loss: float
    total_loss: float
    domain_acc: float
    lambda_value: float
    n_source_batches: int
    n_target_batches: int


# ---------------------------------------------------------------------------
# DANN Trainer
# ---------------------------------------------------------------------------


class DANNTrainer:
    """DANN training loop combining supervised source + domain adversarial loss.

    Training step (Ganin & Lempitsky 2015):
      1. Forward source batch through backbone to get feature activations
         (via :class:`FeatureHook`) and class logits.
      2. Forward target batch through backbone to get target features.
      3. Compute classification loss ``L_cls`` on source logits (BCE,
         multi-label ICH subtypes — same as CORAL).
      4. Concatenate source + target features; apply gradient reversal with
         the current ``lambda``.
      5. Forward reversed features through ``DomainClassifier``; compute
         ``L_domain`` (BCE, source=0, target=1).
      6. Backprop ``L_total = L_cls + lambda * L_domain`` through *both*
         classifier/backbone (via normal gradients) and domain classifier
         (via reversed gradients in the backbone path).

    Note: the domain classifier parameters receive *normal* (un-reversed)
    gradients because the GRL sits at the backbone output, before the domain
    classifier.  The backbone receives *reversed* gradients from the domain
    branch, which is what drives domain confusion.

    Args:
        model: Backbone + classifier (must expose ``feature_layer_name``).
        feature_layer_name: Dotted attribute path to the penultimate module
            (e.g. ``"backbone.avgpool"`` for ResNet-50 / DenseNet-121).
            Non-2D outputs are global-avg-pooled to ``(N, C)``.
        domain_classifier: :class:`DomainClassifier` instance.  Its
            ``in_features`` must match the backbone's output width.
        optimizer: PyTorch optimiser covering **both** ``model`` and
            ``domain_classifier`` parameters.
        lambda_max: Maximum lambda after the ramp completes (default 1.0).
        gamma: Steepness of the Ganin lambda schedule (default 10.0).
        cls_loss_fn: Classification loss (default ``BCEWithLogitsLoss``).
        warmup_epochs: Train classification-only for this many epochs before
            enabling the domain adversarial branch.  Default 0 = no warm-up.
        device: Torch device or string.
    """

    def __init__(
        self,
        model: nn.Module,
        feature_layer_name: str,
        domain_classifier: DomainClassifier,
        optimizer: torch.optim.Optimizer,
        lambda_max: float = 1.0,
        gamma: float = 10.0,
        cls_loss_fn: nn.Module | None = None,
        warmup_epochs: int = 0,
        device: torch.device | str = "cpu",
    ):
        if lambda_max < 0:
            raise ValueError(f"lambda_max must be >= 0, got {lambda_max}")
        if warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")

        self.model = model
        self.feature_layer_name = feature_layer_name
        self.domain_classifier = domain_classifier
        self.optimizer = optimizer
        self.lambda_max = float(lambda_max)
        self.gamma = float(gamma)
        self.cls_loss_fn = cls_loss_fn or nn.BCEWithLogitsLoss(reduction="mean")
        self.domain_loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
        self.warmup_epochs = int(warmup_epochs)
        self.device = torch.device(device)

        self.model.to(self.device)
        self.domain_classifier.to(self.device)

        self.history: list[DANNEpochLog] = []
        # Updated at the start of each epoch so train_step knows where we are.
        self._current_epoch_idx: int = 0
        self._steps_per_epoch: int = 1  # updated inside train_epoch

    # ------------------------------------------------------------------
    # Lambda schedule
    # ------------------------------------------------------------------

    def _current_lambda(self, epoch_index: int, step_in_epoch: int = 0) -> float:
        """Return the effective lambda for a given (epoch, step_in_epoch).

        Uses the global step count to feed into Ganin's schedule, then scales
        by ``lambda_max``.  Returns 0 during warm-up epochs.
        """
        if epoch_index < self.warmup_epochs:
            return 0.0
        # Compute global step counting only post-warmup steps.
        effective_epoch = epoch_index - self.warmup_epochs
        global_step = effective_epoch * self._steps_per_epoch + step_in_epoch
        # For total_steps use a "long enough" horizon so the schedule fully
        # ramps; using 10 * steps_per_epoch gives a reasonable ramp.
        total_steps = max(1, 10 * self._steps_per_epoch)
        raw = compute_lambda(global_step, total_steps, gamma=self.gamma)
        return float(np.clip(raw * self.lambda_max, 0.0, self.lambda_max))

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_step(
        self,
        source_batch: tuple[torch.Tensor, torch.Tensor],
        target_batch: torch.Tensor,
        lambda_: float | None = None,
    ) -> DANNStepLog:
        """Run one optimisation step on a paired (source, target) batch.

        Args:
            source_batch: ``(images, labels)`` from RSNA.  ``images`` is
                ``(Ns, C, H, W)``; ``labels`` is ``(Ns, K)`` multi-label.
            target_batch: Images ``(Nt, C, H, W)`` from CQ500; no labels used.
            lambda_: Override for this step; if ``None`` the current scheduled
                value is used.

        Returns:
            :class:`DANNStepLog` with all per-step metrics (detached floats).
        """
        self.model.train()
        self.domain_classifier.train()

        src_images, src_labels = source_batch
        src_images = src_images.to(self.device)
        src_labels = src_labels.to(self.device)
        tgt_images = target_batch.to(self.device)

        lam = lambda_ if lambda_ is not None else self._current_lambda(self._current_epoch_idx)

        self.optimizer.zero_grad()

        # --- Forward backbone to capture features -------------------------
        with FeatureHook(self.model, self.feature_layer_name) as hook:
            src_logits = self.model(src_images)
            src_features = flatten_features(hook.features)  # (Ns, d)

            _ = self.model(tgt_images)
            tgt_features = flatten_features(hook.features)  # (Nt, d)

        # --- Classification loss (source only) ----------------------------
        cls_loss = self.cls_loss_fn(src_logits, src_labels.float())

        # --- Domain adversarial loss (source + target) --------------------
        ns = src_features.size(0)
        nt = tgt_features.size(0)
        domain_features = torch.cat([src_features, tgt_features], dim=0)

        # Domain labels: source=0, target=1.
        domain_labels = torch.cat(
            [
                torch.zeros(ns, 1, device=self.device),
                torch.ones(nt, 1, device=self.device),
            ],
            dim=0,
        )

        # Apply GRL so backbone gets reversed gradients from domain branch.
        domain_features_rev = grad_reverse(domain_features, lam)
        domain_logits = self.domain_classifier(domain_features_rev)
        domain_loss = self.domain_loss_fn(domain_logits, domain_labels)

        total_loss = cls_loss + lam * domain_loss
        total_loss.backward()
        self.optimizer.step()

        # --- Domain accuracy (for monitoring; computed without grad) ------
        with torch.no_grad():
            domain_preds = (torch.sigmoid(domain_logits.detach()) > 0.5).float()
            domain_acc = float((domain_preds == domain_labels).float().mean().item())

        return DANNStepLog(
            cls_loss=float(cls_loss.detach()),
            domain_loss=float(domain_loss.detach()),
            total_loss=float(total_loss.detach()),
            domain_acc=domain_acc,
            lambda_value=lam,
        )

    # ------------------------------------------------------------------
    # Epoch loop
    # ------------------------------------------------------------------

    def train_epoch(
        self,
        source_loader: Iterator,
        target_loader: Iterator,
        epoch_index: int,
    ) -> DANNEpochLog:
        """Run one full epoch; pairs source and target batches per step.

        The target loader is recycled in a round-robin cycle when shorter than
        the source loader (same pattern as :class:`CORALTrainer`).
        """
        self._current_epoch_idx = epoch_index
        # Cache steps-per-epoch for the lambda schedule.
        if hasattr(source_loader, "__len__"):
            self._steps_per_epoch = max(1, len(source_loader))  # type: ignore[arg-type]

        cls_sum = 0.0
        domain_sum = 0.0
        total_sum = 0.0
        domain_acc_sum = 0.0
        lambda_sum = 0.0
        n_src_batches = 0
        n_tgt_batches = 0

        target_iter = iter(target_loader)

        for step_i, (src_images, src_labels) in enumerate(source_loader):
            try:
                tgt_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                tgt_batch = next(target_iter)

            tgt_images = tgt_batch[0] if isinstance(tgt_batch, tuple | list) else tgt_batch

            lam = self._current_lambda(epoch_index, step_in_epoch=step_i)
            log = self.train_step((src_images, src_labels), tgt_images, lambda_=lam)

            cls_sum += log.cls_loss
            domain_sum += log.domain_loss
            total_sum += log.total_loss
            domain_acc_sum += log.domain_acc
            lambda_sum += log.lambda_value
            n_src_batches += 1
            n_tgt_batches += 1

        n = max(n_src_batches, 1)
        epoch_log = DANNEpochLog(
            epoch=epoch_index,
            cls_loss=cls_sum / n,
            domain_loss=domain_sum / n,
            total_loss=total_sum / n,
            domain_acc=domain_acc_sum / n,
            lambda_value=lambda_sum / n,
            n_source_batches=n_src_batches,
            n_target_batches=n_tgt_batches,
        )
        self.history.append(epoch_log)
        return epoch_log

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def train(
        self,
        source_loader: Any,
        target_loader: Any,
        epochs: int,
        progress_cb: Callable[[DANNEpochLog], None] | None = None,
    ) -> list[DANNEpochLog]:
        """Train for ``epochs`` passes over the source loader."""
        for ep in range(epochs):
            log = self.train_epoch(source_loader, target_loader, epoch_index=ep)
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
        """Evaluate the classifier on a labelled loader.

        Mirrors :meth:`CORALTrainer.evaluate` exactly.  Returns loss and,
        when ``compute_auroc``, per-class + macro AUROC.
        """
        self.model.eval()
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
            loss = self.cls_loss_fn(logits, labels)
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
        """Checkpoint payload (model + domain_classifier + optimizer + history + config)."""
        return {
            "model": self.model.state_dict(),
            "domain_classifier": self.domain_classifier.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "history": [log.__dict__ for log in self.history],
            "feature_layer_name": self.feature_layer_name,
            "lambda_max": self.lambda_max,
            "gamma": self.gamma,
            "warmup_epochs": self.warmup_epochs,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        """Restore trainer state from a :meth:`state_dict` payload."""
        self.model.load_state_dict(payload["model"])
        self.domain_classifier.load_state_dict(payload["domain_classifier"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.history = [DANNEpochLog(**log) for log in payload.get("history", [])]


__all__ = [
    "DANNEpochLog",
    "DANNStepLog",
    "DANNTrainer",
    "DomainClassifier",
    "GradientReversalFn",
    "compute_lambda",
    "grad_reverse",
]
