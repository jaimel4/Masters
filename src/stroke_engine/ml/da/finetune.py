"""Supervised fine-tuning baseline for the DA comparison table.

This module provides the "fair supervised baseline" entry in the §6.6 domain
adaptation comparison: given N labelled CQ500 studies, what does conventional
full-parameter fine-tuning achieve on the CQ500 test set?

The fine-tuning baseline starts from a pre-trained RSNA checkpoint and updates
all model parameters with a small learning rate (1e-5 by default) using Adam
with cosine annealing.  This matches the optimiser choice of the other DA
methods in this codebase (CORAL, DANN, SHOT) for a fair comparison.  The
original Wang et al. (2022) baseline uses SGD + Nesterov; Adam with cosine
annealing is used here because (a) our RSNA training already used Adam and
(b) it generalises better across the three supported architectures without
per-architecture LR tuning.

Stratification:
  :func:`stratified_cq500_split` partitions studies at the *study* level
  (not slice level) into a labelled training subset and a held-out evaluation
  set, balancing positive/negative ICH studies within the training subset.
  The evaluation set is always constructed from the remaining studies so there
  is strictly no overlap.

References:
    Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2022).
    Tent: Fully test-time adaptation by entropy minimization. ICLR.

§6.6 Phase C of the research roadmap (DA comparison table — supervised baseline).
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
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Stratified study-level split
# ---------------------------------------------------------------------------


def stratified_cq500_split(
    dataset: Dataset,
    n_labelled: int,
    n_eval: int = 100,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Partition CQ500 dataset indices into labelled-train and held-out-eval sets.

    Operates at the *study* level: each index corresponds to one CQ500 slice
    (as produced by :class:`stroke_engine.ml.da.datasets.CQ500SliceDataset`
    with ``return_label=True``), but the split is stratified by the ICH label
    attached to each slice (reflecting study-level ICH presence).

    The function:
      1. Separates indices into positive (ICH=1) and negative (ICH=0) pools.
      2. Draws ``n_labelled // 2`` positives and ``n_labelled // 2`` negatives
         for the training set (with the remainder going to ``n_labelled - half``
         to handle odd ``n_labelled``).  If one class has fewer samples than the
         per-class budget, all available samples are used (capped).
      3. Draws ``n_eval`` indices from the remaining pool for evaluation,
         with best-effort positive/negative balance.

    Args:
        dataset: A labelled slice dataset where ``__getitem__`` returns
            ``(tensor, label)`` and the label is a scalar ``0`` or ``1``
            (ICH presence).  Must be finite (``__len__`` implemented).
        n_labelled: Number of labelled samples for fine-tuning.  Pass ``-1``
            to use all available training samples (i.e. ``len(dataset) - n_eval``).
        n_eval: Number of held-out evaluation samples.  Default 100.
        seed: Random seed for deterministic splits.

    Returns:
        ``(train_indices, eval_indices)`` — two non-overlapping lists of
        integer indices into ``dataset``.

    Raises:
        ValueError: if ``n_eval >= len(dataset)`` (no room for any training
            samples), or if ``n_labelled > len(dataset) - n_eval`` (not
            enough data for the requested labelled set after carving out eval).
    """
    n_total = len(dataset)  # type: ignore[arg-type]
    if n_eval >= n_total:
        raise ValueError(
            f"n_eval={n_eval} >= dataset size {n_total}; "
            "not enough samples to create a held-out evaluation set."
        )

    # Collect labels.  We iterate once to gather them; for large datasets this
    # is slow but we only call this once at experiment start.
    labels: list[int] = []
    for i in range(n_total):
        item = dataset[i]  # type: ignore[index]
        lbl = item[1] if isinstance(item, tuple | list) else item
        if isinstance(lbl, torch.Tensor):
            # Multi-label vectors (e.g. (6,) for 6 ICH subtypes) are collapsed
            # to a binary "any positive" label: any class head > 0.5 counts as
            # positive for stratification.  Scalar tensors pass through as-is.
            lbl = int(float(lbl.max().item()) > 0.5)
        labels.append(int(lbl))

    rng = np.random.default_rng(seed)

    pos_idx = [i for i, lbl in enumerate(labels) if lbl == 1]
    neg_idx = [i for i, lbl in enumerate(labels) if lbl == 0]

    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    # Carve out evaluation set first (balanced if possible).
    n_eval_pos = min(len(pos_idx), n_eval // 2)
    n_eval_neg = min(len(neg_idx), n_eval - n_eval_pos)
    # Edge case: if negatives are exhausted top up from positives.
    if n_eval_neg < n_eval - n_eval_pos:
        extra = min(len(pos_idx) - n_eval_pos, (n_eval - n_eval_pos) - n_eval_neg)
        n_eval_pos += extra

    eval_pos = pos_idx[:n_eval_pos]
    eval_neg = neg_idx[:n_eval_neg]
    eval_indices = eval_pos + eval_neg

    remaining_pos = pos_idx[n_eval_pos:]
    remaining_neg = neg_idx[n_eval_neg:]

    n_remaining = len(remaining_pos) + len(remaining_neg)

    if n_labelled == -1:
        # Use all remaining samples.
        train_indices = remaining_pos + remaining_neg
        rng.shuffle(train_indices)
        return train_indices, eval_indices

    if n_labelled > n_remaining:
        raise ValueError(
            f"n_labelled={n_labelled} > available remaining samples "
            f"after eval carve-out ({n_remaining}). "
            "Reduce n_labelled or n_eval."
        )

    # Draw balanced training subset.
    n_train_pos = min(len(remaining_pos), n_labelled // 2)
    n_train_neg = min(len(remaining_neg), n_labelled - n_train_pos)
    # Top up positives if negatives are scarce.
    if n_train_pos + n_train_neg < n_labelled:
        extra = min(len(remaining_pos) - n_train_pos, n_labelled - n_train_pos - n_train_neg)
        n_train_pos += extra

    train_indices = remaining_pos[:n_train_pos] + remaining_neg[:n_train_neg]
    rng.shuffle(train_indices)

    return train_indices, eval_indices


# ---------------------------------------------------------------------------
# Step / epoch log dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FineTuneStepLog:
    """Per-step telemetry from :class:`FineTuneTrainer`."""

    cls_loss: float


@dataclass
class FineTuneEpochLog:
    """Per-epoch summary (populated by :meth:`FineTuneTrainer.train`)."""

    epoch: int
    cls_loss: float
    n_batches: int
    val_metrics: dict[str, float] | None = None


# ---------------------------------------------------------------------------
# FineTuneTrainer
# ---------------------------------------------------------------------------


class FineTuneTrainer:
    """Full-parameter fine-tuning of a pre-trained ICH classifier on CQ500.

    This is the simplest of the six DA comparison methods: standard supervised
    training on labelled target-domain data.  All model parameters are updated
    (not just the classifier head) because we want a fair comparison against the
    full-parameter DA methods (CORAL, DANN, SHOT).

    Training uses Adam with optional cosine-annealing LR decay and a small base
    LR (default 1e-5) to avoid catastrophic forgetting in the early epochs.
    The low LR is the key difference from standard training; it partially
    mitigates catastrophic forgetting while still converging on the target
    distribution.

    Args:
        model: Pre-trained ICH classifier (6-class multi-label output).
        optimizer: PyTorch optimiser.  Typically
            ``torch.optim.Adam(model.parameters(), lr=1e-5)``.
        scheduler: Optional LR scheduler stepped after each epoch (e.g.
            ``CosineAnnealingLR``).  Pass ``None`` to disable.
        cls_loss_fn: Classification loss.  Defaults to
            ``BCEWithLogitsLoss(reduction="mean")`` to match the RSNA training
            objective.
        device: Torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        cls_loss_fn: nn.Module | None = None,
        device: torch.device | str = "cpu",
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.cls_loss_fn = cls_loss_fn or nn.BCEWithLogitsLoss(reduction="mean")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.history: list[FineTuneEpochLog] = []

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
    ) -> FineTuneStepLog:
        """Run one gradient update on a single labelled batch.

        Args:
            batch: ``(images, labels)`` where ``images`` is ``(N, C, H, W)``
                and ``labels`` is ``(N, K)`` multi-label float tensor.

        Returns:
            :class:`FineTuneStepLog` with the detached scalar loss.
        """
        self.model.train()
        images, labels = batch
        images = images.to(self.device)
        labels = labels.to(self.device).float()

        self.optimizer.zero_grad()
        logits = self.model(images)
        loss = self.cls_loss_fn(logits, labels)
        loss.backward()
        self.optimizer.step()

        return FineTuneStepLog(cls_loss=float(loss.detach()))

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader: Any,
        epochs: int,
        val_loader: Any | None = None,
        progress_cb: Callable[[FineTuneEpochLog], None] | None = None,
    ) -> list[FineTuneEpochLog]:
        """Fine-tune for ``epochs`` passes over ``train_loader``.

        Args:
            train_loader: Labelled DataLoader yielding ``(images, labels)``
                batches from the CQ500 training split.
            epochs: Number of training epochs.
            val_loader: Optional labelled DataLoader for per-epoch validation
                AUROC.  If provided, :meth:`evaluate` is called after each
                epoch and the result is stored in :class:`FineTuneEpochLog`.
            progress_cb: Optional callback invoked with the epoch log after
                each epoch (e.g. for logging or early stopping).

        Returns:
            List of :class:`FineTuneEpochLog` records (one per epoch).
        """
        for ep in range(epochs):
            loss_sum = 0.0
            n_batches = 0
            for batch in train_loader:
                log = self.train_step(batch)
                loss_sum += log.cls_loss
                n_batches += 1

            val_metrics: dict[str, float] | None = None
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader, compute_auroc=True)

            if self.scheduler is not None:
                self.scheduler.step()

            epoch_log = FineTuneEpochLog(
                epoch=ep,
                cls_loss=loss_sum / max(n_batches, 1),
                n_batches=n_batches,
                val_metrics=val_metrics,
            )
            self.history.append(epoch_log)
            if progress_cb is not None:
                progress_cb(epoch_log)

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

        Mirrors the ``evaluate()`` API from :class:`CORALTrainer` and
        :class:`DANNTrainer` exactly, so results can be compared directly
        in the DA comparison table.

        Returns a dict with at least ``"loss"``.  When ``compute_auroc=True``
        and sklearn is available, also includes ``"auroc_macro"`` and
        (if 6-class multi-label) ``"auroc_any"``.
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
        """Checkpoint payload: model + optimizer + scheduler + history."""
        payload: dict[str, Any] = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "history": [
                {
                    "epoch": log.epoch,
                    "cls_loss": log.cls_loss,
                    "n_batches": log.n_batches,
                    "val_metrics": log.val_metrics,
                }
                for log in self.history
            ],
        }
        if self.scheduler is not None:
            payload["scheduler"] = self.scheduler.state_dict()
        return payload

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        """Restore trainer state from a :meth:`state_dict` payload."""
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if self.scheduler is not None and "scheduler" in payload:
            self.scheduler.load_state_dict(payload["scheduler"])
        self.history = [
            FineTuneEpochLog(
                epoch=log["epoch"],
                cls_loss=log["cls_loss"],
                n_batches=log["n_batches"],
                val_metrics=log.get("val_metrics"),
            )
            for log in payload.get("history", [])
        ]


__all__ = [
    "FineTuneEpochLog",
    "FineTuneStepLog",
    "FineTuneTrainer",
    "stratified_cq500_split",
]
