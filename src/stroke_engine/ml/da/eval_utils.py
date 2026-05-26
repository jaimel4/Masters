"""Study-level evaluation helpers for domain adaptation on CQ500.

CQ500 labels are per-study (one ICH/Normal per scan), not per-slice. A naive
per-slice AUROC attaches the study's "any ICH" label to every slice, which
inflates false negatives on non-bleed slices of positive studies and
systematically deflates AUROC by ~10 percentage points vs. the study-level
protocol used in Ch6.

This module provides:
    * :func:`evaluate_study_level` — runs a model over a labelled slice
      loader, aggregates slice predictions back to study level via
      ``max`` (matching the "any ICH" aggregation), and returns AUROC
      computed on study-level ``(y_true, y_pred)`` pairs.

It is a thin, protocol-matched replacement for each DA trainer's private
``evaluate()`` when the target loader is CQ500. Source-domain (RSNA)
evaluation is genuinely per-slice and is not affected.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn

__all__ = ["evaluate_study_level"]


def evaluate_study_level(
    model: nn.Module,
    loader: Any,
    study_names: list[str],
    device: torch.device | str = "cpu",
    any_ich_index: int = -1,
    aggregation: str | Callable[[np.ndarray], float] = "max",
) -> dict[str, float]:
    """Run ``model`` over ``loader`` and compute study-level any-ICH AUROC.

    Args:
        model: Trained multi-label binary classifier outputting logits of
            shape ``(N, C)`` where one channel is the "any ICH" label.
        loader: DataLoader yielding ``(images, labels)``. Labels are the
            study-level ICH flag broadcast to ``(C,)`` per slice — they
            are used only as the study-level ground truth.
        study_names: List of study names with length equal to the total
            number of slices the loader will yield, in iteration order.
            Typically ``cq500_slice_dataset.study_names`` (or a ``Subset``
            view thereof). **Must match slice iteration order exactly** —
            pass ``shuffle=False`` to the DataLoader.
        device: Torch device.
        any_ich_index: Which channel is the "any ICH" label. Defaults to
            the last column, matching RSNA ordering
            ``[epidural, intraparenchymal, intraventricular, subarachnoid,
            subdural, any]``.
        aggregation: ``"max"`` (default) or a callable ``np.ndarray -> float``.
            Max aggregation matches how the "any ICH" study label is
            defined: a study is positive iff any slice contains blood.

    Returns:
        Dict with:
            ``auroc_any``      — study-level any-ICH AUROC
            ``n_studies``      — number of studies contributing
            ``n_positive``     — number of ICH-positive studies
            ``loss``           — mean slice-level BCE loss (for continuity
                                 with the existing per-slice evaluators).

    Notes:
        If ``loader`` yields fewer samples than ``len(study_names)`` (e.g.
        because the dataset is wrapped in a ``Subset``), the caller is
        responsible for passing a ``study_names`` list matching the subset.
    """

    def _max(x: np.ndarray) -> float:
        return float(np.max(x))

    def _mean(x: np.ndarray) -> float:
        return float(np.mean(x))

    agg_fn: Callable[[np.ndarray], float]
    if isinstance(aggregation, str):
        if aggregation == "max":
            agg_fn = _max
        elif aggregation == "mean":
            agg_fn = _mean
        else:
            raise ValueError(f"Unknown aggregation: {aggregation!r}")
    else:
        agg_fn = aggregation

    device_obj = torch.device(device)
    model.eval()

    all_probs: list[float] = []
    all_labels: list[float] = []
    total_loss = 0.0
    n_batches = 0
    loss_fn = nn.BCEWithLogitsLoss(reduction="mean")

    with torch.no_grad():
        for batch in loader:
            if not isinstance(batch, tuple | list) or len(batch) < 2:
                raise ValueError(
                    "evaluate_study_level requires a labelled loader yielding (images, labels)"
                )
            images, labels = batch[0], batch[1]
            images = images.to(device_obj)
            labels = labels.to(device_obj).float()
            logits = model(images)
            loss_val = float(loss_fn(logits, labels).detach())
            if not np.isnan(loss_val):
                total_loss += loss_val
            n_batches += 1
            probs = torch.sigmoid(logits)[:, any_ich_index].cpu().numpy()
            # Slice-level ground truth is the study's "any ICH" label, same
            # for every slice in the study; grab from the specified channel.
            y = labels[:, any_ich_index].cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(y.tolist())

    all_probs_arr = np.asarray(all_probs, dtype=np.float32)
    all_labels_arr = np.asarray(all_labels, dtype=np.float32)

    # DP-SGD noise can produce NaN logits → NaN probs; replace with 0.5
    nan_mask = np.isnan(all_probs_arr)
    if nan_mask.any():
        all_probs_arr = np.where(nan_mask, 0.5, all_probs_arr)

    if len(all_probs_arr) != len(study_names):
        raise ValueError(
            f"study_names length ({len(study_names)}) does not match "
            f"slice count emitted by loader ({len(all_probs_arr)}). "
            "Ensure shuffle=False and that study_names is the Subset-aware view."
        )

    # Aggregate per study
    study_to_probs: dict[str, list[float]] = {}
    study_to_label: dict[str, float] = {}
    for study, p, y in zip(study_names, all_probs_arr, all_labels_arr, strict=True):
        study_to_probs.setdefault(study, []).append(float(p))
        # Any slice's label is the study's label (they're all the same).
        study_to_label[study] = float(y)

    y_true = np.array([study_to_label[s] for s in study_to_probs], dtype=np.float32)
    y_pred = np.array(
        [agg_fn(np.asarray(study_to_probs[s])) for s in study_to_probs],
        dtype=np.float32,
    )

    metrics: dict[str, float] = {
        "loss": total_loss / max(n_batches, 1),
        "n_studies": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }

    if len(np.unique(y_true)) > 1:
        try:
            from sklearn.metrics import roc_auc_score  # noqa: PLC0415

            metrics["auroc_any"] = float(roc_auc_score(y_true, y_pred))
        except ImportError:  # pragma: no cover
            pass

    return metrics
