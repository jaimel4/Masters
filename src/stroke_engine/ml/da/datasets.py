"""Slice-level datasets for domain-adaptation training (§6.6).

Deep CORAL / DANN / SHOT / TENT / CoTTA all consume mini-batches of
individual CT slices from the target domain (CQ500) paired with source
RSNA slices.  The canonical ``CQ500Dataset`` in ``experiments/ml_training``
returns variable-length lists of slices per *study*, which is appropriate
for volume-level evaluation but not for batched gradient training.

This module provides thin slice-level wrappers that share all preprocessing
(HU windowing, ImageNet norm, resize) with the canonical dataset but yield
one tensor per ``__getitem__`` call so standard ``DataLoader`` batching works
end-to-end.

Research / education only — NOT for clinical use.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# CT windowing parameters (brain, subdural, bone), chosen for this work
CT_WINDOWS = {
    "brain": (40, 80),
    "subdural": (80, 200),
    "bone": (600, 2800),
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Preprocessing helpers (duplicated to keep this module dependency-light)
# ---------------------------------------------------------------------------


def _apply_ct_window(image: np.ndarray, center: int, width: int) -> np.ndarray:
    min_hu = center - width // 2
    max_hu = center + width // 2
    windowed = np.clip(image, min_hu, max_hu)
    return ((windowed - min_hu) / max(max_hu - min_hu, 1)).astype(np.float32)


def _multi_window(image: np.ndarray) -> np.ndarray:
    return np.stack([_apply_ct_window(image, c, w) for c, w in CT_WINDOWS.values()], axis=0)


def _dicom_to_hu(dcm) -> np.ndarray:
    pixel_array = dcm.pixel_array.astype(np.float32)
    slope = float(getattr(dcm, "RescaleSlope", 1.0))
    intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
    return pixel_array * slope + intercept


def _preprocess_slice(
    pixel_array: np.ndarray,
    image_size: int,
    normalise: bool,
) -> torch.Tensor:
    """HU slice -> (3, image_size, image_size) ImageNet-normed tensor."""
    multi_ch = _multi_window(pixel_array)
    tensor = torch.from_numpy(multi_ch)
    if tensor.shape[1] != image_size or tensor.shape[2] != image_size:
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    if normalise:
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - mean) / std
    return tensor


# ---------------------------------------------------------------------------
# CQ500 slice-level dataset (unlabelled target domain for DA)
# ---------------------------------------------------------------------------


class CQ500SliceDataset(Dataset):
    """Flatten CQ500 studies to a list of individual CT slices.

    Each ``__getitem__(i)`` returns a single preprocessed tensor (and,
    optionally, the study-level ICH label) suitable for Deep CORAL / DANN /
    SHOT / TENT batched training.  Unlike the canonical :class:`CQ500Dataset`,
    this wrapper does not group slices into studies — it is intended for
    unsupervised target-domain adaptation where study-level labels are
    unavailable or ignored.

    DICOM I/O is performed lazily; a corrupt slice returns a zero tensor so
    one bad file doesn't crash a training epoch (matches the RSNA loader's
    resilience).

    Args:
        root: Root directory containing per-study subfolders with ``*.dcm``.
        labels_csv: Optional study-level CSV (``name`` + ``ICH`` columns).
            When present, ``return_label=True`` yields the study's ICH label
            alongside the slice tensor.
        image_size: Output H = W (default 224 for ImageNet backbones).
        normalise: Apply ImageNet mean/std normalisation (default True).
        return_label: If True, ``__getitem__`` returns ``(tensor, label)``;
            if False (the typical DA training mode), returns just the tensor.
        limit_slices_per_study: Cap slices per study (useful when balancing
            a small training budget across many studies).  ``None`` = keep all.
    """

    def __init__(
        self,
        root: str | Path,
        labels_csv: str | Path | None = None,
        image_size: int = 224,
        normalise: bool = True,
        return_label: bool = False,
        limit_slices_per_study: int | None = None,
    ):
        self.root = Path(root)
        self.image_size = image_size
        self.normalise = normalise
        self.return_label = return_label
        self.limit_slices_per_study = limit_slices_per_study

        if labels_csv is not None:
            labels_df = pd.read_csv(labels_csv)
        else:
            csv_path = self.root / "reads.csv"
            labels_df = (
                pd.read_csv(csv_path)
                if csv_path.exists()
                else pd.DataFrame(columns=["name", "ICH"])
            )

        self.slices: list[dict[str, Any]] = self._build_slice_index(labels_df)

    def _build_slice_index(self, labels_df: pd.DataFrame) -> list[dict[str, Any]]:
        """Flatten studies to a list of (dcm_path, study_name, ich_label)."""
        slices: list[dict[str, Any]] = []
        for _, row in labels_df.iterrows():
            study_name = str(row.get("name", ""))
            study_dir = self.root / study_name
            if not study_dir.exists():
                continue
            ich_label = int(row.get("ICH", 0))
            dcm_files = sorted(study_dir.rglob("*.dcm"))
            if self.limit_slices_per_study is not None:
                dcm_files = dcm_files[: self.limit_slices_per_study]
            for dcm_path in dcm_files:
                slices.append(
                    {
                        "dcm_path": str(dcm_path),
                        "study": study_name,
                        "ich_label": ich_label,
                    }
                )
        return slices

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int):
        entry = self.slices[idx]
        tensor = self._load_slice(entry["dcm_path"])
        if self.return_label:
            # Broadcast binary ICH label across the 6 RSNA subtype channels so
            # loss/AUROC functions expecting (N, 6) can shape-match. Consumers
            # can collapse to a scalar via `label.max()` when needed.
            label = torch.full((6,), float(entry["ich_label"]), dtype=torch.float32)
            return tensor, label
        return (tensor,)

    @property
    def study_names(self) -> list[str]:
        """Per-slice study identifiers, aligned with ``__getitem__`` order.

        Study-level AUROC aggregation uses this to group slice predictions
        back to their parent study before computing the metric.
        """
        return [s["study"] for s in self.slices]

    def _load_slice(self, dcm_path: str) -> torch.Tensor:
        try:
            import pydicom

            dcm = pydicom.dcmread(dcm_path)
            hu = _dicom_to_hu(dcm)
            return _preprocess_slice(hu, self.image_size, self.normalise)
        except Exception as exc:  # pragma: no cover - corrupt-file path
            logger.warning("Failed to load DICOM %s: %s", dcm_path, exc)
            return torch.zeros(3, self.image_size, self.image_size)


# ---------------------------------------------------------------------------
# Paired source/target iteration helper
# ---------------------------------------------------------------------------


class PairedDomainIterator:
    """Yield (source_batch, target_batch) pairs for DA training epochs.

    When the target loader is shorter than the source loader (typical for
    CQ500, ~50x smaller than RSNA), the target is recycled from the start
    so every source batch has a paired target batch.

    This is a thin helper for entrypoint scripts; :class:`CORALTrainer`
    already implements the same pattern internally, but external callers
    (e.g. evaluation loops, DANN trainer) can reuse this object directly.

    Args:
        source_loader: Any iterable yielding source batches.
        target_loader: Any iterable yielding target batches.

    Yields:
        Tuples ``(source_batch, target_batch)`` for as long as the source
        loader produces batches.
    """

    def __init__(self, source_loader: Any, target_loader: Any):
        self.source_loader = source_loader
        self.target_loader = target_loader

    def __iter__(self):
        target_iter = iter(self.target_loader)
        for src_batch in self.source_loader:
            try:
                tgt_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(self.target_loader)
                tgt_batch = next(target_iter)
            yield src_batch, tgt_batch


__all__ = [
    "CQ500SliceDataset",
    "CT_WINDOWS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "PairedDomainIterator",
]
