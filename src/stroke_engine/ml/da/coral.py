"""Deep CORAL: covariance-alignment domain adaptation.

Implements the Deep Correlation Alignment loss from Sun & Saenko (2016),
which minimises the Frobenius norm of the difference between source and
target feature covariance matrices.  Combined with the supervised
classification loss on source data, the joint objective is::

    L_total = L_cls(source) + lambda_coral * L_coral(f_s, f_t)

where ``f_s`` and ``f_t`` are feature activations from a shared backbone
on source (RSNA) and target (CQ500) mini-batches, respectively.

Key properties:
  - **Unsupervised on target**: no CQ500 labels are used; only the model's
    feature distribution is aligned.
  - **Backbone-agnostic**: works with any model that exposes penultimate
    features (DenseNet-121, EfficientNet-B3, ResNet-50).
  - **Low overhead**: one extra forward pass on target + two covariance
    computations per training step.

References:
    Sun, B., & Saenko, K. (2016). Deep CORAL: Correlation alignment for
    deep domain adaptation. ECCV Workshops.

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

# ---------------------------------------------------------------------------
# CORAL loss
# ---------------------------------------------------------------------------


def coral_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Frobenius-norm difference between source and target feature covariances.

    Given feature matrices ``source`` (Ns x d) and ``target`` (Nt x d),
    compute the per-batch covariance matrices ``C_s``, ``C_t`` and return::

        L = ||C_s - C_t||_F^2 / (4 * d^2)

    The ``1 / (4 d^2)`` normalisation is the Deep CORAL paper's exact
    formulation, which keeps the loss magnitude independent of the feature
    dimension so it can be summed with the classification loss without
    re-scaling per architecture.

    Args:
        source: Source-domain feature batch, shape ``(Ns, d)``.
        target: Target-domain feature batch, shape ``(Nt, d)``.

    Returns:
        Scalar tensor with CORAL loss (requires grad if inputs do).

    Raises:
        ValueError: if either batch has < 2 samples (covariance undefined)
        or the feature dimensions differ.
    """
    if source.dim() != 2 or target.dim() != 2:
        raise ValueError(
            f"CORAL expects 2D (N, d) feature tensors; "
            f"got source.shape={tuple(source.shape)}, target.shape={tuple(target.shape)}"
        )
    if source.size(1) != target.size(1):
        raise ValueError(
            f"Feature dim mismatch: source d={source.size(1)} vs target d={target.size(1)}"
        )
    ns = source.size(0)
    nt = target.size(0)
    if ns < 2 or nt < 2:
        raise ValueError(f"CORAL requires >= 2 samples per domain; got Ns={ns}, Nt={nt}")

    d = source.size(1)

    # Unbiased covariance: (X^T X - n * mean^T mean) / (n - 1).
    s_mean = source.mean(dim=0, keepdim=True)
    t_mean = target.mean(dim=0, keepdim=True)

    s_centered = source - s_mean
    t_centered = target - t_mean

    cov_s = (s_centered.t() @ s_centered) / (ns - 1)
    cov_t = (t_centered.t() @ t_centered) / (nt - 1)

    diff = cov_s - cov_t
    # Frobenius norm squared / (4 * d^2).
    return (diff * diff).sum() / (4.0 * d * d)


class CORALLoss(nn.Module):
    """nn.Module wrapper around :func:`coral_loss` for convenient use in Trainers.

    Args:
        weight: Multiplier ``lambda_coral`` applied to the raw CORAL term when
            combined with the classification loss.  Sun & Saenko (2016)
            recommend ``1.0`` as a starting point; in practice ``0.1`` -
            ``10.0`` is swept per task.
    """

    def __init__(self, weight: float = 1.0):
        super().__init__()
        if weight < 0:
            raise ValueError(f"weight must be >= 0, got {weight}")
        self.weight = weight

    def forward(self, source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
        return self.weight * coral_loss(source_features, target_features)


# ---------------------------------------------------------------------------
# Feature extractor hook
# ---------------------------------------------------------------------------


class FeatureHook:
    """Capture activations from a named module for CORAL alignment.

    Registers a forward hook on ``model.<feature_layer_name>`` and stores the
    most recent output in :attr:`features`.  Use as a context manager so the
    hook is properly removed on exit.

    Example::

        with FeatureHook(model, "avgpool") as hook:
            _ = model(images)
            feats = hook.features  # (N, C, 1, 1) or (N, d) depending on layer
    """

    def __init__(self, model: nn.Module, feature_layer_name: str):
        module = model
        for attr in feature_layer_name.split("."):
            if not hasattr(module, attr):
                raise AttributeError(
                    f"Model has no submodule {feature_layer_name!r} " f"(failed at {attr!r})"
                )
            module = getattr(module, attr)
        self._module = module
        self._handle: Any | None = None
        self.features: torch.Tensor | None = None

    def _hook(self, _mod, _inp, out):
        self.features = out

    def __enter__(self) -> FeatureHook:
        self._handle = self._module.register_forward_hook(self._hook)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def flatten_features(features: torch.Tensor) -> torch.Tensor:
    """Flatten 4D (N, C, H, W) or 3D (N, C, L) feature maps to 2D (N, d).

    Deep CORAL operates on 2D feature matrices.  For spatial feature maps
    (e.g. ``avgpool`` output of DenseNet-121) this is a no-op after flatten;
    for conv feature maps the features are averaged over spatial dims first.
    """
    if features.dim() == 2:
        return features
    if features.dim() in (3, 4):
        # Global average pool over all non-batch, non-channel dims.
        dims_to_reduce = tuple(range(2, features.dim()))
        return features.mean(dim=dims_to_reduce)
    raise ValueError(
        f"Unexpected feature tensor shape {tuple(features.shape)}; "
        "expected (N, d), (N, C, L), or (N, C, H, W)."
    )


# ---------------------------------------------------------------------------
# Deep CORAL Trainer
# ---------------------------------------------------------------------------


@dataclass
class CORALStepLog:
    """Per-training-step telemetry from :class:`CORALTrainer`."""

    cls_loss: float
    coral_loss: float
    total_loss: float


@dataclass
class CORALEpochLog:
    """Per-epoch averages (populated by :meth:`CORALTrainer.train`)."""

    epoch: int
    cls_loss: float
    coral_loss: float
    total_loss: float
    n_source_batches: int
    n_target_batches: int


class CORALTrainer:
    """Deep CORAL training loop combining supervised source + covariance alignment.

    Training step:
      1. Forward source batch through the model to get logits AND penultimate
         features (via :class:`FeatureHook`).
      2. Forward target batch to get target features.
      3. Compute classification loss on source (BCE with logits — multi-label
         ICH subtypes).
      4. Compute CORAL loss between source/target features.
      5. Backprop ``L_cls + lambda_coral * L_coral``.

    Target batches provide features only; their labels (if present) are
    ignored — Deep CORAL is unsupervised on target.

    Args:
        model: Backbone + classifier (must expose ``feature_layer_name``).
        feature_layer_name: Dotted attribute path to the module whose output
            is used for alignment (e.g. ``"avgpool"`` for ResNet / DenseNet,
            ``"features"`` for EfficientNet if its features are 2D already).
            If the layer output is not 2D, it is global-avg-pooled to
            ``(N, C)`` before CORAL.
        optimizer: PyTorch optimiser over model parameters.
        coral_weight: ``lambda_coral`` — initial weight for the CORAL term.
            The paper anneals it linearly from 0 to its final value over the
            first ``warmup_epochs`` so the model can learn a classifier
            before domain-alignment kicks in.
        cls_loss_fn: Classification loss.  Default is
            ``BCEWithLogitsLoss(reduction="mean")`` to match the RSNA ICH
            multi-label target (6 classes).
        warmup_epochs: Linearly ramp ``coral_weight`` from 0 to final value
            over this many epochs.  Default 0 disables annealing.
        device: Torch device or string.
    """

    def __init__(
        self,
        model: nn.Module,
        feature_layer_name: str,
        optimizer: torch.optim.Optimizer,
        coral_weight: float = 1.0,
        cls_loss_fn: nn.Module | None = None,
        warmup_epochs: int = 0,
        device: torch.device | str = "cpu",
    ):
        if coral_weight < 0:
            raise ValueError(f"coral_weight must be >= 0, got {coral_weight}")
        if warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")

        self.model = model
        self.feature_layer_name = feature_layer_name
        self.optimizer = optimizer
        self.final_coral_weight = float(coral_weight)
        self.warmup_epochs = int(warmup_epochs)
        self.cls_loss_fn = cls_loss_fn or nn.BCEWithLogitsLoss(reduction="mean")
        self.device = torch.device(device)
        self.model.to(self.device)

        self.history: list[CORALEpochLog] = []

    def _current_coral_weight(self, epoch_index: int) -> float:
        """Linear warmup: 0 -> final_coral_weight over ``warmup_epochs``."""
        if self.warmup_epochs == 0:
            return self.final_coral_weight
        if epoch_index >= self.warmup_epochs:
            return self.final_coral_weight
        frac = (epoch_index + 1) / self.warmup_epochs
        return frac * self.final_coral_weight

    def train_step(
        self,
        source_batch: tuple[torch.Tensor, torch.Tensor],
        target_batch: torch.Tensor,
        coral_weight: float | None = None,
    ) -> CORALStepLog:
        """Run one optimisation step on a paired (source, target) batch.

        Args:
            source_batch: (images, labels) from RSNA — images ``(Ns, C, H, W)``,
                labels ``(Ns, K)`` for K-way multi-label.
            target_batch: Images ``(Nt, C, H, W)`` from CQ500; no labels used.
            coral_weight: Optional override for this step's lambda; if None,
                uses the current warmup-scheduled value.

        Returns:
            :class:`CORALStepLog` with per-step losses (detached floats).
        """
        self.model.train()
        src_images, src_labels = source_batch
        src_images = src_images.to(self.device)
        src_labels = src_labels.to(self.device)
        tgt_images = target_batch.to(self.device)

        w = (
            coral_weight
            if coral_weight is not None
            else self._current_coral_weight(self._current_epoch_idx)
        )

        self.optimizer.zero_grad()

        with FeatureHook(self.model, self.feature_layer_name) as hook:
            src_logits = self.model(src_images)
            src_features = flatten_features(hook.features)

            _ = self.model(tgt_images)
            tgt_features = flatten_features(hook.features)

        cls_loss = self.cls_loss_fn(src_logits, src_labels)
        c_loss = coral_loss(src_features, tgt_features)
        total = cls_loss + w * c_loss
        total.backward()
        self.optimizer.step()

        return CORALStepLog(
            cls_loss=float(cls_loss.detach()),
            coral_loss=float(c_loss.detach()),
            total_loss=float(total.detach()),
        )

    _current_epoch_idx: int = 0

    def train_epoch(
        self,
        source_loader: Iterator,
        target_loader: Iterator,
        epoch_index: int,
    ) -> CORALEpochLog:
        """Run one full epoch; pairs source and target batches per step.

        The target loader is iterated in a round-robin cycle if shorter than
        the source loader — standard practice in DA when target is smaller.
        """
        self._current_epoch_idx = epoch_index
        coral_w = self._current_coral_weight(epoch_index)

        cls_sum = 0.0
        coral_sum = 0.0
        total_sum = 0.0
        n_src_batches = 0
        n_tgt_batches = 0

        target_iter = iter(target_loader)

        for src_images, src_labels in source_loader:
            try:
                tgt_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                tgt_batch = next(target_iter)
            # Target may come as (images,) or (images, _label)
            tgt_images = tgt_batch[0] if isinstance(tgt_batch, tuple | list) else tgt_batch

            log = self.train_step((src_images, src_labels), tgt_images, coral_weight=coral_w)
            cls_sum += log.cls_loss
            coral_sum += log.coral_loss
            total_sum += log.total_loss
            n_src_batches += 1
            n_tgt_batches += 1

        n = max(n_src_batches, 1)
        epoch_log = CORALEpochLog(
            epoch=epoch_index,
            cls_loss=cls_sum / n,
            coral_loss=coral_sum / n,
            total_loss=total_sum / n,
            n_source_batches=n_src_batches,
            n_target_batches=n_tgt_batches,
        )
        self.history.append(epoch_log)
        return epoch_log

    def train(
        self,
        source_loader: Any,
        target_loader: Any,
        epochs: int,
        progress_cb: Callable[[CORALEpochLog], None] | None = None,
    ) -> list[CORALEpochLog]:
        """Train for ``epochs`` passes over the source loader."""
        for ep in range(epochs):
            log = self.train_epoch(source_loader, target_loader, epoch_index=ep)
            if progress_cb is not None:
                progress_cb(log)
        return list(self.history)

    # ------------------------------------------------------------------
    # Evaluation (reuse for source + target domains)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        loader: Any,
        compute_auroc: bool = True,
    ) -> dict[str, float]:
        """Evaluate the model's classifier on a labelled loader.

        Returns loss and, when ``compute_auroc``, per-class + macro AUROC.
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
                from sklearn.metrics import roc_auc_score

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

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint payload (model + optimizer + history + config)."""
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "history": [log.__dict__ for log in self.history],
            "feature_layer_name": self.feature_layer_name,
            "final_coral_weight": self.final_coral_weight,
            "warmup_epochs": self.warmup_epochs,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.history = [CORALEpochLog(**log) for log in payload.get("history", [])]


__all__ = [
    "CORALEpochLog",
    "CORALLoss",
    "CORALStepLog",
    "CORALTrainer",
    "FeatureHook",
    "coral_loss",
    "flatten_features",
]
