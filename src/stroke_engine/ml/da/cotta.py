"""Continual Test-Time Adaptation (CoTTA) for cross-site ICH detection.

Implements the test-time adaptation method from Wang et al. (CVPR 2022),
"Continual Test-Time Domain Adaptation" (arXiv:2203.13591).

TENT (Wang 2021) updates only BatchNorm affine parameters and accumulates
adaptation updates indefinitely.  Under non-stationary domain shift -- for
example, CT scans from multiple South African hospital scanners arriving
sequentially -- TENT drifts and accumulates error.  CoTTA addresses this with
three mechanisms:

1. **Augmentation-averaged teacher prediction** (pseudo-labels): apply N
   augmentations to each target batch, forward each through the teacher
   (frozen by EMA), average the sigmoid predictions.  The averaged prediction
   is used as a soft pseudo-label for the student update.  Averaging reduces
   the variance of the pseudo-label signal.

2. **Full-parameter adaptation**: unlike TENT, CoTTA updates ALL student
   parameters (conv, FC, BN affine, BN running stats).  BN modules are set to
   use current-batch statistics (model.train()) throughout adaptation.

3. **Stochastic restoration**: after each student update, a Bernoulli mask of
   shape matching each parameter tensor is sampled with restore probability
   ``p`` (default 0.01).  Parameters selected by the mask are reset to the
   frozen source snapshot.  Averaging over many steps, this ensures the student
   stays within a bounded neighbourhood of the source model, preventing
   catastrophic forgetting of the source domain.

Teacher EMA:

    teacher_param = alpha * teacher_param + (1 - alpha) * student_param

where ``alpha = 0.999`` (Wang 2022 default).

Multi-label adaptation (6-class ICH):

    Wang (2022) uses categorical cross-entropy against soft teacher labels.
    Our ICH task is multi-label.  We use per-class binary cross-entropy
    (BCEWithLogitsLoss) between student logits and teacher sigmoid predictions.
    This is the natural multi-label generalisation; it reduces to the Wang
    formulation in the single-label limit.

Differences from Wang (2022):

    - Multi-label BCE pseudo-label loss instead of categorical cross-entropy
      (see above).
    - Augmentations for CT: horizontal flip (p=0.5 per sample), brightness
      jitter (+-brightness), Gaussian noise (sigma=noise_sigma).  Wang uses
      standard ImageNet augmentations (RandAugment); we skip rotation and
      geometric transforms that would change the ICH subtype label semantics.
    - GroupNorm layers are adapted (their affine parameters are included in
      the student optimiser); the EMA and restoration logic treat them the
      same as all other parameters.

References:
    Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2022).
    Continual test-time domain adaptation. CVPR. arXiv:2203.13591.

§6.6 Phase E (CoTTA) of the research roadmap.
Research / education only — NOT for clinical use.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stroke_engine.ml.da.shot import conditional_entropy

logger = logging.getLogger(__name__)

_EPS = 1e-8


# ---------------------------------------------------------------------------
# Augmentation utilities
# ---------------------------------------------------------------------------


def apply_cotta_augmentations(
    x: torch.Tensor,
    n_aug: int = 32,
    noise_sigma: float = 0.02,
    brightness: float = 0.1,
) -> list[torch.Tensor]:
    """Apply N stochastic augmentations to a batch of CT images.

    Each augmentation independently applies:
        1. Per-sample horizontal flip with probability 0.5.
        2. Additive brightness jitter (uniform in [-brightness, +brightness]).
        3. Additive Gaussian noise (zero-mean, standard deviation noise_sigma).

    Geometric transforms (rotation, crop, elastic deformation) are omitted
    because they can change the spatial relationship between ICH subtype regions
    and the bounding box visible in a single slice, potentially inverting the
    ground-truth label for spatial subtypes (e.g. epidural vs subdural).

    Args:
        x: Batch of images, shape ``(N, C, H, W)``.  Values are assumed to be
            float; no normalisation is applied or removed.
        n_aug: Number of augmented copies to return.
        noise_sigma: Standard deviation of additive Gaussian noise.
        brightness: Maximum absolute brightness offset (uniform jitter).

    Returns:
        List of ``n_aug`` tensors, each with the same shape as ``x``.
        The augmentations are sampled independently for each element of the
        list; two elements will differ (with probability 1) even for the same
        input batch.

    Note:
        The function is fully differentiable with respect to ``x`` (all ops
        are standard PyTorch arithmetic).  In practice it is called inside
        ``torch.no_grad()`` in the teacher forward pass.
    """
    if x.dim() != 4:
        raise ValueError(
            f"apply_cotta_augmentations expects (N, C, H, W); got shape {tuple(x.shape)}"
        )
    augmented: list[torch.Tensor] = []
    for _ in range(n_aug):
        aug = x.clone()

        # Per-sample horizontal flip (p=0.5).
        flip_mask = torch.rand(aug.size(0), device=x.device) < 0.5  # (N,)
        if flip_mask.any():
            aug[flip_mask] = torch.flip(aug[flip_mask], dims=[-1])

        # Brightness jitter: uniform in [-brightness, +brightness].
        delta = (torch.rand(1, device=x.device) * 2 - 1) * brightness
        aug = aug + delta

        # Gaussian noise.
        noise = torch.randn_like(aug) * noise_sigma
        aug = aug + noise

        augmented.append(aug)
    return augmented


# ---------------------------------------------------------------------------
# Stochastic restoration
# ---------------------------------------------------------------------------


def stochastic_restoration(
    student: nn.Module,
    source_snapshot: dict[str, torch.Tensor],
    restore_prob: float = 0.01,
) -> float:
    """Partially reset student parameters toward the frozen source snapshot.

    For each parameter in the student that also exists in ``source_snapshot``,
    sample a per-element Bernoulli mask with probability ``restore_prob``.
    Elements selected by the mask are copied from the source; all others are
    left unchanged.

    Formally, for parameter tensor :math:`\\theta`:

    .. math::
        m \\sim \\text{Bernoulli}(p)^{|\\theta|}
        \\theta \\leftarrow m \\odot \\theta_0 + (1 - m) \\odot \\theta

    where :math:`\\theta_0` is the source snapshot and :math:`p = \\text{restore\\_prob}`.

    When ``restore_prob = 0.0`` the student is entirely unchanged.
    When ``restore_prob = 1.0`` the student is reset to the source exactly.

    Args:
        student: The adapted student model.  Modified in-place.
        source_snapshot: ``{name: tensor}`` mapping from
            :meth:`CoTTAAdapter._snapshot_source`.
        restore_prob: Bernoulli probability of restoring each element.

    Returns:
        Mean fraction of elements actually restored across all parameters.
        Useful for logging and tests (p=0.5 -> ~0.5).
    """
    if not 0.0 <= restore_prob <= 1.0:
        raise ValueError(f"restore_prob must be in [0, 1]; got {restore_prob}")

    if restore_prob == 0.0:
        return 0.0

    total_elements = 0
    restored_elements = 0

    with torch.no_grad():
        for name, param in student.named_parameters():
            if name not in source_snapshot:
                continue
            src = source_snapshot[name].to(param.device)
            if restore_prob == 1.0:
                param.data.copy_(src)
                restored_elements += param.numel()
            else:
                mask = torch.bernoulli(torch.full_like(param.data, restore_prob)).bool()
                param.data[mask] = src[mask]
                restored_elements += int(mask.sum().item())
            total_elements += param.numel()

    return restored_elements / max(total_elements, 1)


# ---------------------------------------------------------------------------
# Teacher EMA update
# ---------------------------------------------------------------------------


def ema_update(
    teacher: nn.Module,
    student: nn.Module,
    alpha: float = 0.999,
) -> None:
    """Update teacher parameters as an exponential moving average of the student.

    For each named parameter pair (theta_t for teacher, theta_s for student):

    .. math::
        \\theta_t \\leftarrow \\alpha \\cdot \\theta_t + (1 - \\alpha) \\cdot \\theta_s

    When ``alpha = 1.0`` the teacher is unchanged.
    When ``alpha = 0.0`` the teacher is overwritten with the student.

    Only parameters present in both teacher and student are updated.  Buffers
    (e.g. BatchNorm running_mean / running_var) are also updated with the same
    EMA rule so the teacher's BN statistics track the student's.

    Args:
        teacher: EMA model.  Modified in-place.  Must have
            ``requires_grad = False`` on all parameters.
        student: Current adapted model.
        alpha: EMA decay coefficient (default 0.999, Wang 2022).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1]; got {alpha}")

    with torch.no_grad():
        # Update parameters.
        teacher_params = dict(teacher.named_parameters())
        for name, student_param in student.named_parameters():
            if name in teacher_params:
                teacher_params[name].data.mul_(alpha).add_(student_param.data, alpha=(1.0 - alpha))

        # Update buffers (BN running stats, etc.).
        teacher_buffers = dict(teacher.named_buffers())
        for name, student_buf in student.named_buffers():
            if name in teacher_buffers and torch.is_floating_point(student_buf):
                teacher_buffers[name].data.mul_(alpha).add_(student_buf.data, alpha=(1.0 - alpha))


# ---------------------------------------------------------------------------
# Log dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CoTTAStepLog:
    """Per-batch telemetry from :meth:`CoTTAAdapter.adapt`.

    Attributes:
        teacher_entropy: Mean Bernoulli entropy of the teacher pseudo-labels
            (averaged over all n_aug augmented forwards).  Lower => more
            confident teacher.
        student_entropy: Mean Bernoulli entropy of the final student logits
            (after the gradient step).
        pseudo_label_loss: BCE loss between student logits and teacher
            pseudo-labels.
        fraction_restored: Mean fraction of parameter elements restored from
            the source snapshot by stochastic restoration this step.
        ema_drift: L2 norm of (teacher - source_snapshot) concatenated across
            all parameters.  Measures how far the teacher has drifted from
            the source over time.
        batch_size: Number of samples in this batch.
    """

    teacher_entropy: float
    student_entropy: float
    pseudo_label_loss: float
    fraction_restored: float
    ema_drift: float
    batch_size: int


@dataclass
class CoTTAStreamLog:
    """Aggregated telemetry over a stream of batches.

    Attributes:
        step_logs: Per-batch :class:`CoTTAStepLog` records.
        mean_teacher_entropy: Running mean of teacher entropy.
        mean_student_entropy: Running mean of student entropy.
        mean_pseudo_label_loss: Running mean of BCE pseudo-label loss.
        total_batches: Total number of batches processed.
        total_samples: Total number of samples processed.
    """

    step_logs: list[CoTTAStepLog] = field(default_factory=list)
    mean_teacher_entropy: float = 0.0
    mean_student_entropy: float = 0.0
    mean_pseudo_label_loss: float = 0.0
    total_batches: int = 0
    total_samples: int = 0

    def append(self, log: CoTTAStepLog) -> None:
        """Add a step log and update running averages."""
        self.step_logs.append(log)
        n = len(self.step_logs)
        self.mean_teacher_entropy += (log.teacher_entropy - self.mean_teacher_entropy) / n
        self.mean_student_entropy += (log.student_entropy - self.mean_student_entropy) / n
        self.mean_pseudo_label_loss += (log.pseudo_label_loss - self.mean_pseudo_label_loss) / n
        self.total_batches += 1
        self.total_samples += log.batch_size


# ---------------------------------------------------------------------------
# CoTTA Adapter
# ---------------------------------------------------------------------------


class CoTTAAdapter:
    """CoTTA online adapter: continual test-time adaptation.

    CoTTA simultaneously prevents catastrophic forgetting (via stochastic
    restoration toward the source snapshot) and adapts to the current target
    domain (via augmentation-averaged teacher pseudo-labels and full-parameter
    student updates).

    Three copies of the model are maintained:

    - **student**: the actively adapted model; all parameters have
      ``requires_grad = True``; updated by the optimizer each step.
    - **teacher**: EMA of the student (``requires_grad = False``); provides
      stable pseudo-labels.
    - **source_snapshot**: a frozen copy of the initial source model weights,
      stored as a ``state_dict`` copy on CPU.  Never updated.  Used by
      :func:`stochastic_restoration` to partially reset the student.

    Args:
        model: Pre-trained source model.  CoTTAAdapter creates three
            independent copies at construction time; the original ``model``
            object is **not** used or modified after construction (it is only
            the template).
        optimizer: Optimizer over **all** student parameters (not just BN).
            Wang (2022) uses SGD with lr=1e-3; Adam also works.
        restore_prob: Bernoulli probability for stochastic restoration of each
            parameter element per step.  Wang (2022) uses 0.01.  Set to 0.0
            to disable restoration (degrades to continuous full-parameter
            TENT).
        ema_alpha: EMA decay coefficient for the teacher (default 0.999).
        n_augmentations: Number of augmented forward passes through the teacher
            used to form the pseudo-label.  Wang (2022) uses 32.
        augmentation_config: Optional dict with keys ``noise_sigma`` (float)
            and ``brightness`` (float).  Passed to
            :func:`apply_cotta_augmentations`.  If None, uses defaults
            (noise_sigma=0.02, brightness=0.1).
        device: Torch device.

    Example::

        model = build_model("densenet121", pretrained=True)
        load_rsna_checkpoint(model, ckpt_path, device)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
        adapter = CoTTAAdapter(model, optimizer, device=device)

        for batch in cq500_loader:
            logits, log = adapter.adapt(batch)
            probs = torch.sigmoid(logits)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        restore_prob: float = 0.01,
        ema_alpha: float = 0.999,
        n_augmentations: int = 32,
        augmentation_config: dict[str, float] | None = None,
        device: torch.device | str = "cpu",
    ):
        if not 0.0 <= restore_prob <= 1.0:
            raise ValueError(f"restore_prob must be in [0, 1]; got {restore_prob}")
        if not 0.0 <= ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in [0, 1]; got {ema_alpha}")
        if n_augmentations < 1:
            raise ValueError(f"n_augmentations must be >= 1; got {n_augmentations}")

        self.device = torch.device(device)
        self.restore_prob = float(restore_prob)
        self.ema_alpha = float(ema_alpha)
        self.n_augmentations = int(n_augmentations)
        self.augmentation_config = augmentation_config or {}

        # --- Student: adapted, all params trainable -----------------------
        self.student = copy.deepcopy(model).to(self.device)
        self.student.train()
        for param in self.student.parameters():
            param.requires_grad = True

        # Set BN to use current-batch statistics (not stored running stats).
        for module in self.student.modules():
            if isinstance(module, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d):
                module.track_running_stats = True  # keep buffers for EMA propagation
                module.train()

        # --- Teacher: EMA, frozen -----------------------------------------
        self.teacher = copy.deepcopy(model).to(self.device)
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

        # --- Source snapshot: frozen, stored on CPU -----------------------
        # Stored as a plain dict of tensors (not a live nn.Module) to make
        # the invariant explicit: source_snapshot is NEVER a gradient node.
        self._source_snapshot: dict[str, torch.Tensor] = {
            name: param.data.clone().cpu() for name, param in model.named_parameters()
        }

        # Wire in the optimizer.  Common caller mistake: construct the optimizer
        # on ``model.parameters()`` before passing to CoTTAAdapter; because the
        # adapter deepcopies ``model`` into ``student``, that optimizer would
        # reference dead tensors and no gradient updates would happen on the
        # live student.  Detect this and re-point the optimizer at the student's
        # parameters while preserving the per-param-group hyperparameters (lr,
        # betas, weight_decay, etc.).
        student_params = list(self.student.parameters())
        student_param_ids = {id(p) for p in student_params}
        optimizer_owns_student = any(
            id(p) in student_param_ids for group in optimizer.param_groups for p in group["params"]
        )
        if not optimizer_owns_student:
            # Rebuild the optimizer with the live student params, preserving
            # hyperparameters from the first param group of the original.
            orig_group = optimizer.param_groups[0]
            hp = {k: v for k, v in orig_group.items() if k != "params"}
            optimizer = optimizer.__class__(student_params, **hp)
        self.optimizer = optimizer

        self.stream_log = CoTTAStreamLog()

    # ------------------------------------------------------------------
    # Core adaptation step
    # ------------------------------------------------------------------

    def adapt(self, batch: torch.Tensor | tuple | list) -> tuple[torch.Tensor, CoTTAStepLog]:
        """Run one CoTTA adaptation step; return student logits and telemetry.

        Steps (Wang 2022 Algorithm 1):
            1. Extract images from batch (ignore labels if present).
            2. Compute augmentation-averaged teacher pseudo-label (soft sigmoid
               probabilities) over ``n_augmentations`` augmented copies.
            3. Forward student through the (un-augmented) batch.
            4. Compute BCE pseudo-label loss between student logits and teacher
               soft probabilities.
            5. Backprop + optimizer.step() (updates ALL student params).
            6. Stochastic restoration of a fraction of student params toward
               source snapshot.
            7. Teacher EMA update.

        Args:
            batch: One of:
                - ``torch.Tensor`` of shape ``(N, C, H, W)``
                - ``(images,)`` 1-tuple
                - ``(images, labels)`` 2-tuple (labels are ignored)

        Returns:
            Tuple ``(logits, log)`` where ``logits`` has shape ``(N, K)``
            (from the student's final forward on the un-augmented batch) and
            ``log`` is a :class:`CoTTAStepLog`.
        """
        images = batch[0] if isinstance(batch, tuple | list) else batch
        images = images.to(self.device)
        batch_size = images.size(0)

        # --- Step 2: augmentation-averaged teacher pseudo-label ----------
        aug_kwargs = {
            "n_aug": self.n_augmentations,
            "noise_sigma": self.augmentation_config.get("noise_sigma", 0.02),
            "brightness": self.augmentation_config.get("brightness", 0.1),
        }
        with torch.no_grad():
            aug_batches = apply_cotta_augmentations(images, **aug_kwargs)
            # Forward each augmented copy through the teacher; collect sigmoid
            # probabilities and average over all augmentations.
            teacher_probs_list: list[torch.Tensor] = []
            for aug_x in aug_batches:
                t_logits = self.teacher(aug_x)
                teacher_probs_list.append(torch.sigmoid(t_logits))
            teacher_probs = torch.stack(teacher_probs_list, dim=0).mean(dim=0)  # (N, K)

        # Teacher entropy (on the averaged pseudo-label, for telemetry).
        # Compute directly from the averaged probabilities.
        with torch.no_grad():
            p_t = teacher_probs.clamp(_EPS, 1.0 - _EPS)
            h_teacher = float((-(p_t * p_t.log() + (1 - p_t) * (1 - p_t).log())).mean().item())

        # --- Step 3: student forward (un-augmented) ----------------------
        self.student.train()
        self.optimizer.zero_grad()
        student_logits = self.student(images)  # (N, K)

        # --- Step 4: pseudo-label BCE loss --------------------------------
        pseudo_loss = F.binary_cross_entropy_with_logits(
            student_logits,
            teacher_probs.detach(),
            reduction="mean",
        )

        # --- Step 5: backprop + step -------------------------------------
        pseudo_loss.backward()
        self.optimizer.step()

        pseudo_loss_val = float(pseudo_loss.detach().item())

        # --- Post-update student entropy (on un-augmented batch) ---------
        self.student.eval()
        with torch.no_grad():
            student_logits_eval = self.student(images)
        h_student = float(conditional_entropy(student_logits_eval).item())
        self.student.train()  # restore train mode for BN stats

        # --- Step 6: stochastic restoration ------------------------------
        fraction_restored = stochastic_restoration(
            self.student, self._source_snapshot, restore_prob=self.restore_prob
        )

        # --- Step 7: teacher EMA update ----------------------------------
        ema_update(self.teacher, self.student, alpha=self.ema_alpha)

        # --- EMA drift: L2(teacher - source) across all params -----------
        ema_drift = self._compute_ema_drift()

        log = CoTTAStepLog(
            teacher_entropy=h_teacher,
            student_entropy=h_student,
            pseudo_label_loss=pseudo_loss_val,
            fraction_restored=fraction_restored,
            ema_drift=ema_drift,
            batch_size=batch_size,
        )
        self.stream_log.append(log)

        return student_logits_eval.detach(), log

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_ema_drift(self) -> float:
        """L2 norm of (teacher_params - source_snapshot_params), all params."""
        sq_sum = 0.0
        with torch.no_grad():
            for name, t_param in self.teacher.named_parameters():
                if name in self._source_snapshot:
                    src = self._source_snapshot[name].to(self.device)
                    diff = (t_param.data - src).float()
                    sq_sum += float(diff.pow(2).sum().item())
        return float(sq_sum**0.5)

    def reset(self) -> None:
        """Restore both student and teacher to the source snapshot.

        Resets the optimizer state so momentum accumulators do not carry over.
        Useful between test streams to implement a fresh-start adaptation.
        """
        with torch.no_grad():
            for name, param in self.student.named_parameters():
                if name in self._source_snapshot:
                    param.data.copy_(self._source_snapshot[name].to(self.device))
            for name, param in self.teacher.named_parameters():
                if name in self._source_snapshot:
                    param.data.copy_(self._source_snapshot[name].to(self.device))

        # Reset optimizer momentum.
        self.optimizer.state.clear()
        logger.debug("CoTTA: reset student and teacher to source snapshot.")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        loader: Any,
        compute_auroc: bool = True,
    ) -> dict[str, float]:
        """Evaluate the current student model on a labelled loader.

        Does not run any further adaptation.  The student is placed in eval
        mode for stable BN statistics during evaluation, then restored to
        train mode.

        Args:
            loader: Labelled DataLoader yielding ``(images, labels)`` tuples.
            compute_auroc: Compute AUROC metrics (requires scikit-learn).

        Returns:
            Dict with ``"loss"`` and, when scikit-learn is available,
            ``"auroc_macro"`` and ``"auroc_any"``.
        """
        import numpy as np

        self.student.eval()
        cls_loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
        total_loss = 0.0
        n_batches = 0
        all_logits: list[Any] = []
        all_labels: list[Any] = []

        for batch in loader:
            if not isinstance(batch, tuple | list) or len(batch) < 2:
                raise ValueError("evaluate() requires a labelled loader yielding (images, labels)")
            images, labels = batch[0], batch[1]
            images = images.to(self.device)
            labels = labels.to(self.device).float()
            logits = self.student(images)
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

        self.student.train()
        return metrics

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Return a checkpoint payload for the current adapter state.

        Includes:
            - ``student``: student model state_dict.
            - ``teacher``: teacher model state_dict.
            - ``source_snapshot``: frozen source parameter dict (CPU tensors).
            - ``optimizer``: optimizer state_dict.
            - ``config``: hyperparameters for reproducibility.
            - ``stream_log``: total_batches and running mean entropies.

        Returns:
            Dict suitable for ``torch.save``.
        """
        return {
            "student": self.student.state_dict(),
            "teacher": self.teacher.state_dict(),
            "source_snapshot": {k: v.clone() for k, v in self._source_snapshot.items()},
            "optimizer": self.optimizer.state_dict(),
            "config": {
                "restore_prob": self.restore_prob,
                "ema_alpha": self.ema_alpha,
                "n_augmentations": self.n_augmentations,
                "augmentation_config": self.augmentation_config,
            },
            "stream_log_total_batches": self.stream_log.total_batches,
            "stream_log_mean_teacher_entropy": self.stream_log.mean_teacher_entropy,
            "stream_log_mean_student_entropy": self.stream_log.mean_student_entropy,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        """Restore adapter state from a :meth:`state_dict` payload.

        Args:
            payload: Dict previously returned by :meth:`state_dict`.
        """
        self.student.load_state_dict(payload["student"])
        self.teacher.load_state_dict(payload["teacher"])
        self._source_snapshot = {k: v.cpu() for k, v in payload["source_snapshot"].items()}
        self.optimizer.load_state_dict(payload["optimizer"])
        cfg = payload.get("config", {})
        self.restore_prob = float(cfg.get("restore_prob", self.restore_prob))
        self.ema_alpha = float(cfg.get("ema_alpha", self.ema_alpha))
        self.n_augmentations = int(cfg.get("n_augmentations", self.n_augmentations))
        logger.debug(
            "CoTTA: loaded state_dict (%d total batches previously adapted)",
            payload.get("stream_log_total_batches", 0),
        )


__all__ = [
    "CoTTAAdapter",
    "CoTTAStepLog",
    "CoTTAStreamLog",
    "apply_cotta_augmentations",
    "ema_update",
    "stochastic_restoration",
]
