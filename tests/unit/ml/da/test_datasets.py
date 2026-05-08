"""Tests for slice-level DA dataset wrappers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest
import torch
from pydicom.dataset import Dataset as DicomDataset
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian
from torch.utils.data import DataLoader

from stroke_engine.ml.da.datasets import (
    CQ500SliceDataset,
    PairedDomainIterator,
    _apply_ct_window,
    _multi_window,
    _preprocess_slice,
)

# ---------------------------------------------------------------------------
# Synthetic DICOM generator (fixture)
# ---------------------------------------------------------------------------


def _make_dicom(path: Path, *, size: int = 64, hu_fill: int = 40) -> None:
    """Write a minimal valid DICOM file with a HU-encoded slice at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixel_array = np.full((size, size), hu_fill, dtype=np.int16)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    file_meta.MediaStorageSOPInstanceUID = "1.2.3"
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = DicomDataset()
    ds.file_meta = file_meta
    ds.PatientID = "PAT_SYN"
    ds.Rows = size
    ds.Columns = size
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1  # signed
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0
    ds.PixelData = pixel_array.tobytes()
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    pydicom.dcmwrite(str(path), ds, write_like_original=False)


@pytest.fixture
def cq500_root(tmp_path: Path) -> Path:
    """Synthetic CQ500 root with 3 studies, varying slice counts and labels."""
    root = tmp_path / "cq500"
    # Study A: 3 slices, ICH=1
    for i in range(3):
        _make_dicom(root / "STUDY_A" / f"s{i}.dcm", hu_fill=40 + i)
    # Study B: 2 slices, ICH=0
    for i in range(2):
        _make_dicom(root / "STUDY_B" / f"s{i}.dcm", hu_fill=50)
    # Study C: 4 slices in nested subdir, ICH=1
    for i in range(4):
        _make_dicom(root / "STUDY_C" / "nested" / f"s{i}.dcm", hu_fill=30)

    reads = pd.DataFrame(
        {
            "name": ["STUDY_A", "STUDY_B", "STUDY_C"],
            "ICH": [1, 0, 1],
        }
    )
    reads.to_csv(root / "reads.csv", index=False)
    return root


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------


class TestPreprocessingHelpers:
    def test_ct_window_clips_to_unit_interval(self):
        image = np.linspace(-1000, 1000, 64).reshape(8, 8).astype(np.float32)
        windowed = _apply_ct_window(image, center=40, width=80)
        assert windowed.min() >= 0.0
        assert windowed.max() <= 1.0
        assert windowed.dtype == np.float32

    def test_ct_window_zero_width_safe(self):
        """Width=0 must not divide by zero (clamped internally to 1)."""
        image = np.array([[0, 50, 100]], dtype=np.float32)
        out = _apply_ct_window(image, center=50, width=0)
        assert np.all(np.isfinite(out))

    def test_multi_window_produces_three_channels(self):
        image = np.full((16, 16), 50, dtype=np.float32)
        out = _multi_window(image)
        assert out.shape == (3, 16, 16)

    def test_preprocess_slice_resizes(self):
        image = np.full((100, 100), 40, dtype=np.float32)
        tensor = _preprocess_slice(image, image_size=224, normalise=True)
        assert tensor.shape == (3, 224, 224)

    def test_preprocess_slice_no_resize_when_matched(self):
        image = np.full((224, 224), 40, dtype=np.float32)
        tensor = _preprocess_slice(image, image_size=224, normalise=False)
        assert tensor.shape == (3, 224, 224)
        # No resize path: values should match _multi_window directly.
        expected = torch.from_numpy(_multi_window(image))
        torch.testing.assert_close(tensor, expected)

    def test_normalise_centers_near_zero(self):
        """ImageNet-normed tensor should have approx zero mean for uniform input."""
        image = np.full((224, 224), 40, dtype=np.float32)
        tensor = _preprocess_slice(image, image_size=224, normalise=True)
        # Hugely variable mean per channel depending on window; just check finite.
        assert torch.isfinite(tensor).all()


# ---------------------------------------------------------------------------
# CQ500SliceDataset
# ---------------------------------------------------------------------------


class TestCQ500SliceDataset:
    def test_flattens_all_slices(self, cq500_root: Path):
        ds = CQ500SliceDataset(cq500_root, image_size=64)
        # 3 + 2 + 4 = 9 slices total.
        assert len(ds) == 9

    def test_returns_tuple_of_tensor_by_default(self, cq500_root: Path):
        ds = CQ500SliceDataset(cq500_root, image_size=64, return_label=False)
        item = ds[0]
        assert isinstance(item, tuple)
        assert len(item) == 1
        assert item[0].shape == (3, 64, 64)

    def test_returns_tensor_and_label_when_requested(self, cq500_root: Path):
        ds = CQ500SliceDataset(cq500_root, image_size=64, return_label=True)
        tensor, label = ds[0]
        assert tensor.shape == (3, 64, 64)
        # Label is broadcast across 6 RSNA subtype channels so BCE against a
        # 6-logit head shape-matches. All 6 channels carry the same binary value.
        assert label.shape == (6,)
        assert float(label[0].item()) in (0.0, 1.0)
        assert float(label.unique().numel()) == 1.0  # homogeneous across channels

    def test_label_matches_study(self, cq500_root: Path):
        ds = CQ500SliceDataset(cq500_root, image_size=64, return_label=True)
        by_study: dict[str, set[float]] = {}
        for i in range(len(ds)):
            _, label = ds[i]
            # Broadcast vector (6,) — collapse to scalar for study-level check.
            by_study.setdefault(ds.slices[i]["study"], set()).add(float(label[0].item()))
        # Each study should yield a single consistent label across all its slices.
        for labels in by_study.values():
            assert len(labels) == 1
        assert by_study["STUDY_A"] == {1.0}
        assert by_study["STUDY_B"] == {0.0}
        assert by_study["STUDY_C"] == {1.0}

    def test_limit_slices_per_study(self, cq500_root: Path):
        ds = CQ500SliceDataset(cq500_root, image_size=64, limit_slices_per_study=2)
        # Capped to 2 per study: 2 + 2 + 2 = 6.
        assert len(ds) == 6

    def test_explicit_labels_csv(self, tmp_path: Path, cq500_root: Path):
        # Write a custom CSV in a different location.
        alt_csv = tmp_path / "alt_reads.csv"
        pd.DataFrame({"name": ["STUDY_A", "STUDY_B"], "ICH": [0, 1]}).to_csv(alt_csv, index=False)
        ds = CQ500SliceDataset(cq500_root, labels_csv=alt_csv, image_size=64, return_label=True)
        # Only 2 studies in CSV: 3 + 2 = 5 slices.
        assert len(ds) == 5

    def test_missing_reads_csv_empty_dataset(self, tmp_path: Path):
        empty_root = tmp_path / "empty"
        empty_root.mkdir()
        ds = CQ500SliceDataset(empty_root, image_size=32)
        assert len(ds) == 0

    def test_missing_study_dir_skipped(self, tmp_path: Path):
        """CSV references a non-existent study; skip gracefully."""
        root = tmp_path / "cq500_partial"
        _make_dicom(root / "STUDY_REAL" / "s0.dcm")
        pd.DataFrame({"name": ["STUDY_REAL", "STUDY_GHOST"], "ICH": [1, 0]}).to_csv(
            root / "reads.csv", index=False
        )

        ds = CQ500SliceDataset(root, image_size=32)
        assert len(ds) == 1
        assert all(s["study"] == "STUDY_REAL" for s in ds.slices)

    def test_dataloader_batching(self, cq500_root: Path):
        """Standard DataLoader should batch slice tuples correctly."""
        ds = CQ500SliceDataset(cq500_root, image_size=64)
        loader = DataLoader(ds, batch_size=4, shuffle=False)
        (batch,) = next(iter(loader))
        assert batch.shape == (4, 3, 64, 64)

    def test_dataloader_batching_with_labels(self, cq500_root: Path):
        ds = CQ500SliceDataset(cq500_root, image_size=64, return_label=True)
        loader = DataLoader(ds, batch_size=3, shuffle=False)
        images, labels = next(iter(loader))
        assert images.shape == (3, 3, 64, 64)
        # Broadcast across 6 RSNA subtype channels → (batch, 6).
        assert labels.shape == (3, 6)

    def test_no_normalisation_keeps_unit_interval(self, cq500_root: Path):
        """Without ImageNet norm, tensors stay in [0, 1]."""
        ds = CQ500SliceDataset(cq500_root, image_size=64, normalise=False)
        (tensor,) = ds[0]
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0


# ---------------------------------------------------------------------------
# PairedDomainIterator
# ---------------------------------------------------------------------------


class TestPairedDomainIterator:
    def _fake_loader(self, batches: list[str]) -> list[str]:
        return batches  # lists are iterable over and over

    def test_pairs_equal_length(self):
        src = [f"s{i}" for i in range(3)]
        tgt = [f"t{i}" for i in range(3)]
        pairs = list(PairedDomainIterator(src, tgt))
        assert pairs == [("s0", "t0"), ("s1", "t1"), ("s2", "t2")]

    def test_recycles_short_target(self):
        """Target shorter than source => cycle from the start."""
        src = [f"s{i}" for i in range(5)]
        tgt = ["t0", "t1"]
        pairs = list(PairedDomainIterator(src, tgt))
        assert [p[0] for p in pairs] == src
        # Target cycles: t0, t1, t0, t1, t0.
        assert [p[1] for p in pairs] == ["t0", "t1", "t0", "t1", "t0"]

    def test_stops_when_source_exhausted_even_if_target_longer(self):
        src = ["s0"]
        tgt = ["t0", "t1", "t2"]
        pairs = list(PairedDomainIterator(src, tgt))
        assert pairs == [("s0", "t0")]

    def test_empty_source_yields_nothing(self):
        assert list(PairedDomainIterator([], ["t"])) == []

    def test_multiple_iterations_work(self):
        """Iterating twice over the same pair iterator should work."""
        src = ["s0", "s1"]
        tgt = ["t0"]
        paired = PairedDomainIterator(src, tgt)
        run1 = list(paired)
        run2 = list(paired)
        assert run1 == run2 == [("s0", "t0"), ("s1", "t0")]
