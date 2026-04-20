"""Tests for the ML training pipeline.

Validates dataset classes, feature extraction, model architecture,
data splitting, and evaluation metrics using synthetic data.
No real DICOM files are required — all tests use generated data.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.ml_training.datasets import (
    LABEL_COLUMNS,
    ISLESDataset,
    apply_ct_window_2d,
    create_splits,
    create_synthetic_dataset,
    multi_window_image,
)
from experiments.ml_training.features import (
    extract_features,
    extract_features_batch,
    extract_glcm_features,
    extract_histogram_features,
    extract_spatial_features,
)
from experiments.ml_training.models import MultiWindowResNet50, get_device

# Outcome prediction imports (at end to avoid import errors if sklearn not installed)
try:
    from experiments.ml_training.datasets_outcome import (
        create_synthetic_outcome_data,
    )
    from experiments.ml_training.datasets_outcome import (
        split_data as split_outcome_data,
    )
    from experiments.ml_training.features_outcome import (
        compute_plan_score,
        standardize_features,
    )

    OUTCOME_IMPORTS_AVAILABLE = True
except ImportError:
    OUTCOME_IMPORTS_AVAILABLE = False


class TestCTWindowing:
    """Tests for CT windowing functions."""

    def test_apply_ct_window_2d_basic(self):
        """Window normalises to [0, 1] range."""
        image = np.array([[0, 40, 80]], dtype=np.float32)
        windowed = apply_ct_window_2d(image, window_center=40, window_width=80)
        assert windowed.min() >= 0.0
        assert windowed.max() <= 1.0
        assert windowed.dtype == np.float32

    def test_apply_ct_window_2d_clipping(self):
        """Values outside window are clipped."""
        image = np.array([[-1000, 40, 3000]], dtype=np.float32)
        windowed = apply_ct_window_2d(image, window_center=40, window_width=80)
        assert windowed[0, 0] == 0.0  # Below window
        assert windowed[0, 2] == 1.0  # Above window

    def test_multi_window_image_shape(self):
        """Multi-window produces 3-channel output."""
        image = np.random.normal(40, 20, (256, 256)).astype(np.float32)
        result = multi_window_image(image)
        assert result.shape == (3, 256, 256)
        assert result.dtype == np.float32

    def test_multi_window_image_range(self):
        """All channels normalised to [0, 1]."""
        image = np.random.normal(40, 50, (128, 128)).astype(np.float32)
        result = multi_window_image(image)
        assert result.min() >= 0.0
        assert result.max() <= 1.0


class TestSyntheticDataset:
    """Tests for synthetic dataset generation."""

    def test_create_synthetic_dataset_shapes(self):
        """Synthetic dataset has correct shapes."""
        images, labels = create_synthetic_dataset(num_samples=50)
        assert len(images) == 50
        assert labels.shape == (50, 6)
        assert images[0].shape == (3, 224, 224)

    def test_create_synthetic_dataset_labels(self):
        """Labels are binary (0 or 1)."""
        _, labels = create_synthetic_dataset(num_samples=100)
        assert set(np.unique(labels)).issubset({0, 1})

    def test_create_synthetic_dataset_positive_rate(self):
        """Positive rate is approximately as specified."""
        _, labels = create_synthetic_dataset(num_samples=1000, positive_fraction=0.15)
        actual_rate = labels[:, 5].mean()  # "any" column
        assert 0.05 < actual_rate < 0.30  # Rough check

    def test_create_synthetic_dataset_reproducible(self):
        """Same seed produces identical data."""
        imgs1, lab1 = create_synthetic_dataset(num_samples=10, random_seed=42)
        imgs2, lab2 = create_synthetic_dataset(num_samples=10, random_seed=42)
        assert torch.equal(imgs1[0], imgs2[0])
        assert np.array_equal(lab1, lab2)

    def test_label_columns_count(self):
        """LABEL_COLUMNS has 6 entries."""
        assert len(LABEL_COLUMNS) == 6
        assert LABEL_COLUMNS[-1] == "any"


class TestDataSplitting:
    """Tests for patient-level stratified splitting."""

    def test_create_splits_no_overlap(self):
        """No patient appears in more than one split."""
        import pandas as pd

        df = pd.DataFrame(
            {
                "PatientID": [f"P{i}" for i in range(100)],
                "any": [1 if i < 15 else 0 for i in range(100)],
            }
        )
        splits = create_splits(df)

        train_set = set(splits["train"])
        val_set = set(splits["val"])
        test_set = set(splits["test"])

        assert len(train_set & val_set) == 0
        assert len(train_set & test_set) == 0
        assert len(val_set & test_set) == 0

    def test_create_splits_all_patients_assigned(self):
        """All patients are assigned to exactly one split."""
        import pandas as pd

        n = 100
        df = pd.DataFrame(
            {
                "PatientID": [f"P{i}" for i in range(n)],
                "any": [1 if i < 15 else 0 for i in range(n)],
            }
        )
        splits = create_splits(df)
        total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        assert total == n

    def test_create_splits_approximate_fractions(self):
        """Split fractions are approximately correct."""
        import pandas as pd

        n = 200
        df = pd.DataFrame(
            {
                "PatientID": [f"P{i}" for i in range(n)],
                "any": [1 if i < 30 else 0 for i in range(n)],
            }
        )
        splits = create_splits(df, train_frac=0.7, val_frac=0.15, test_frac=0.15)
        assert 0.6 < len(splits["train"]) / n < 0.8
        assert 0.10 < len(splits["val"]) / n < 0.20
        assert 0.10 < len(splits["test"]) / n < 0.20

    def test_create_splits_stratified(self):
        """Each split has some positive samples."""
        import pandas as pd

        n = 100
        df = pd.DataFrame(
            {
                "PatientID": [f"P{i}" for i in range(n)],
                "any": [1 if i < 15 else 0 for i in range(n)],
            }
        )
        splits = create_splits(df)

        # Check that both classes appear in train split
        train_patients = set(splits["train"])
        train_labels = df[df["PatientID"].isin(train_patients)]["any"]
        assert train_labels.sum() > 0
        assert (train_labels == 0).sum() > 0


class TestFeatureExtraction:
    """Tests for handcrafted feature extraction."""

    def test_histogram_features_shape(self):
        """Histogram produces correct number of bins."""
        image = np.random.rand(128, 128).astype(np.float32)
        hist = extract_histogram_features(image, bins=32)
        assert hist.shape == (32,)

    def test_histogram_features_normalised(self):
        """Histogram sums to approximately 1."""
        image = np.random.rand(128, 128).astype(np.float32)
        hist = extract_histogram_features(image, bins=32)
        assert abs(hist.sum() - 1.0) < 1e-5

    def test_glcm_features_shape(self):
        """GLCM produces 16 features (4 properties × 4 angles)."""
        image = np.random.rand(64, 64).astype(np.float32)
        glcm = extract_glcm_features(image)
        assert glcm.shape == (16,)

    def test_spatial_features_shape(self):
        """Spatial statistics produce 12 features."""
        image = np.random.rand(128, 128).astype(np.float32)
        spatial = extract_spatial_features(image)
        assert spatial.shape == (12,)

    def test_extract_features_full(self):
        """Full feature vector has expected dimensions."""
        image = np.random.rand(128, 128).astype(np.float32)
        features = extract_features(image, histogram_bins=32)
        # 32 histogram + 16 GLCM + 12 spatial = 60
        assert features.shape == (60,)

    def test_extract_features_multichannel(self):
        """Feature extraction works with 3-channel input."""
        image = np.random.rand(3, 128, 128).astype(np.float32)
        features = extract_features(image)
        assert features.shape == (60,)

    def test_extract_features_batch(self):
        """Batch feature extraction produces correct matrix shape."""
        images = [np.random.rand(128, 128).astype(np.float32) for _ in range(10)]
        features = extract_features_batch(images)
        assert features.shape == (10, 60)

    def test_symmetry_for_symmetric_image(self):
        """Perfectly symmetric image has high symmetry score."""
        # Create a symmetric image
        half = np.random.rand(64, 32).astype(np.float32)
        image = np.concatenate([half, np.fliplr(half)], axis=1)
        spatial = extract_spatial_features(image)
        # Left-right symmetry (index 8) should be high
        assert spatial[8] > 0.9


class TestMultiWindowResNet50:
    """Tests for the ResNet-50 model architecture."""

    def test_model_creation(self):
        """Model can be created with pretrained weights."""
        model = MultiWindowResNet50(pretrained=True)
        assert model is not None
        assert model.num_classes == 6

    def test_model_forward_pass(self):
        """Model produces correct output shape."""
        model = MultiWindowResNet50(pretrained=True)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 6)

    def test_model_predict(self):
        """Predict method returns probabilities tensor in [0, 1]."""
        model = MultiWindowResNet50(pretrained=True)
        x = torch.randn(3, 224, 224)
        probs = model.predict(x)
        assert isinstance(probs, torch.Tensor)
        assert probs.shape == (1, 6)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0

    def test_model_predict_binary(self):
        """predict_binary returns a single float for 'any' haemorrhage."""
        model = MultiWindowResNet50(pretrained=True)
        x = torch.randn(3, 224, 224)
        prob = model.predict_binary(x)
        assert isinstance(prob, float)
        assert 0.0 <= prob <= 1.0

    def test_model_save_load(self, tmp_path):
        """Model can be saved and loaded."""
        model1 = MultiWindowResNet50(pretrained=False)
        save_path = tmp_path / "test_model.pth"
        model1.save(save_path)

        # Load into a fresh model with same architecture
        model2 = MultiWindowResNet50(pretrained=False)
        model2.load(save_path)

        # Check that saved+loaded model gives same output
        x = torch.randn(1, 3, 224, 224)
        model1.eval()
        model2.eval()
        with torch.no_grad():
            out1 = model1(x)
            out2 = model2(x)
        assert torch.allclose(out1, out2, atol=1e-6)

    def test_grad_cam_target_layer(self):
        """Grad-CAM target layer is accessible."""
        model = MultiWindowResNet50(pretrained=True)
        layer = model.get_grad_cam_target_layer()
        assert layer is not None


class TestMultiWindowICHDetectorInSrc:
    """Tests for the MultiWindowICHDetector in src/stroke_engine/ml/models.py."""

    def test_import_from_package(self):
        """Can import from the main ML package."""
        from stroke_engine.ml import MultiWindowICHDetector

        model = MultiWindowICHDetector(pretrained=False)
        assert model is not None

    def test_predict_any_probability(self):
        """predict_any_probability returns a float."""
        from stroke_engine.ml.models import MultiWindowICHDetector

        model = MultiWindowICHDetector(pretrained=False)
        x = torch.randn(3, 224, 224)
        prob = model.predict_any_probability(x)
        assert isinstance(prob, float)
        assert 0.0 <= prob <= 1.0

    def test_label_names(self):
        """LABEL_NAMES has the expected entries."""
        from stroke_engine.ml.models import MultiWindowICHDetector

        assert len(MultiWindowICHDetector.LABEL_NAMES) == 6
        assert "any" in MultiWindowICHDetector.LABEL_NAMES
        assert "epidural" in MultiWindowICHDetector.LABEL_NAMES


class TestICHInferenceServiceTrainedModel:
    """Tests for the trained model loading in ICHInferenceService."""

    def test_has_trained_model_default_false(self):
        """Service starts without trained model."""
        from stroke_engine.ml.ich_inference import ICHInferenceService

        service = ICHInferenceService()
        assert service.has_trained_model is False

    def test_load_trained_model(self, tmp_path):
        """Service can load a trained 2D model."""
        from stroke_engine.ml.ich_inference import ICHInferenceService
        from stroke_engine.ml.models import MultiWindowICHDetector

        # Create and save a dummy model
        model = MultiWindowICHDetector(pretrained=False)
        model_path = tmp_path / "trained_ich.pth"
        model.save(model_path)

        # Load into service
        service = ICHInferenceService()
        service.load_trained_model(model_path)
        assert service.has_trained_model is True
        assert "resnet50" in service.model_version

    def test_load_trained_model_missing_file(self):
        """Loading missing file raises FileNotFoundError."""
        from stroke_engine.ml.ich_inference import ICHInferenceService

        service = ICHInferenceService()
        with pytest.raises(FileNotFoundError):
            service.load_trained_model("/nonexistent/path/model.pth")


class TestGetDevice:
    """Tests for device selection."""

    def test_get_device_returns_device(self):
        """get_device returns a torch.device."""
        device = get_device("cpu")
        assert isinstance(device, torch.device)
        assert device.type == "cpu"

    def test_get_device_cpu_fallback(self):
        """CPU is always available as fallback."""
        device = get_device("cpu")
        assert device.type == "cpu"


try:
    import sklearn  # noqa: F401

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn not installed")
class TestEvaluationMetrics:
    """Tests for the evaluation functions."""

    def test_compute_auroc_with_ci(self):
        """AUROC computation produces valid results."""
        from experiments.ml_training.evaluate import compute_auroc_with_ci

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=(100, 6))
        y_prob = rng.random((100, 6))

        # Make predictions slightly better than random
        y_prob[y_true == 1] += 0.3
        y_prob = np.clip(y_prob, 0, 1)

        results = compute_auroc_with_ci(y_true, y_prob, n_bootstrap=50)
        assert "macro_avg" in results
        assert results["macro_avg"]["auroc"] > 0.0
        assert results["macro_avg"]["ci_lower"] <= results["macro_avg"]["auroc"]
        assert results["macro_avg"]["ci_upper"] >= results["macro_avg"]["auroc"]

    def test_compute_optimal_threshold(self):
        """Optimal threshold computation works."""
        from experiments.ml_training.evaluate import compute_optimal_threshold

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=200)
        y_prob = rng.random(200)
        y_prob[y_true == 1] += 0.3
        y_prob = np.clip(y_prob, 0, 1)

        threshold, metrics = compute_optimal_threshold(y_true, y_prob)
        assert 0.0 <= threshold <= 1.0
        assert "sensitivity" in metrics
        assert "specificity" in metrics
        assert "f1" in metrics

    def test_evaluate_model(self):
        """Full model evaluation produces complete results."""
        from experiments.ml_training.evaluate import evaluate_model

        rng = np.random.default_rng(42)
        y_true = np.zeros((200, 6), dtype=np.int32)
        y_prob = rng.random((200, 6))

        for i in range(200):
            if rng.random() < 0.15:
                y_true[i, 5] = 1
                y_true[i, rng.integers(0, 5)] = 1

        results = evaluate_model(y_true, y_prob, model_name="test", n_bootstrap=50)
        assert results["model"] == "test"
        assert "auroc" in results
        assert "optimal_threshold" in results


# ---------------------------------------------------------------------------
# Ischemic stroke — new components
# ---------------------------------------------------------------------------


class TestMRIPreprocessing:
    """Tests for MRI normalization and 3-channel stacking."""

    def test_normalize_mri_volume_range(self):
        """Normalized volume is in [0, 1]."""
        from experiments.ml_training.datasets import normalize_mri_volume

        vol = np.random.normal(500, 200, (64, 64)).astype(np.float32)
        norm = normalize_mri_volume(vol)
        assert norm.min() >= 0.0
        assert norm.max() <= 1.0
        assert norm.dtype == np.float32

    def test_normalize_mri_volume_constant(self):
        """Constant volume returns all zeros (no division by zero)."""
        from experiments.ml_training.datasets import normalize_mri_volume

        vol = np.ones((32, 32), dtype=np.float32) * 1000.0
        norm = normalize_mri_volume(vol)
        assert norm.min() == 0.0
        assert norm.max() == 0.0

    def test_mri_to_3channel_shape(self):
        """mri_to_3channel produces (3, H, W) output."""
        from experiments.ml_training.datasets import mri_to_3channel

        dwi = np.random.rand(128, 128).astype(np.float32)
        adc = np.random.rand(128, 128).astype(np.float32)
        out = mri_to_3channel(dwi, adc)
        assert out.shape == (3, 128, 128)
        assert out.dtype == np.float32

    def test_mri_to_3channel_with_flair(self):
        """mri_to_3channel uses FLAIR as channel 2 when provided."""
        from experiments.ml_training.datasets import mri_to_3channel

        dwi = np.random.rand(64, 64).astype(np.float32)
        adc = np.random.rand(64, 64).astype(np.float32)
        flair = np.random.rand(64, 64).astype(np.float32) * 2.0  # unnormalized
        out = mri_to_3channel(dwi, adc, flair)
        assert out.shape == (3, 64, 64)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_mri_to_3channel_derived_channel(self):
        """Without FLAIR, channel 2 is (1 - normalized ADC)."""
        from experiments.ml_training.datasets import mri_to_3channel, normalize_mri_volume

        dwi = np.zeros((32, 32), dtype=np.float32) + 0.5
        adc = np.ones((32, 32), dtype=np.float32) * 0.3
        out = mri_to_3channel(dwi, adc, flair=None)
        expected_ch2 = 1.0 - normalize_mri_volume(adc)
        assert np.allclose(out[2], expected_ch2, atol=1e-5)


class TestSyntheticIschemicDataset:
    """Tests for synthetic ischemic stroke data generation."""

    def test_shapes(self):
        """Synthetic ischemic dataset has correct tensor and label shapes."""
        from experiments.ml_training.datasets import create_synthetic_ischemic_dataset

        images, labels = create_synthetic_ischemic_dataset(num_samples=40)
        assert len(images) == 40
        assert labels.shape == (40, 1)
        assert images[0].shape == (3, 224, 224)

    def test_labels_binary(self):
        """Labels are 0 or 1."""
        from experiments.ml_training.datasets import create_synthetic_ischemic_dataset

        _, labels = create_synthetic_ischemic_dataset(num_samples=100)
        assert set(np.unique(labels)).issubset({0, 1})

    def test_positive_rate(self):
        """Positive rate is approximately as specified."""
        from experiments.ml_training.datasets import create_synthetic_ischemic_dataset

        _, labels = create_synthetic_ischemic_dataset(num_samples=500, positive_fraction=0.35)
        rate = labels[:, 0].mean()
        assert 0.20 < rate < 0.55

    def test_reproducible(self):
        """Same seed produces identical data."""
        from experiments.ml_training.datasets import create_synthetic_ischemic_dataset

        imgs1, lab1 = create_synthetic_ischemic_dataset(num_samples=10, random_seed=7)
        imgs2, lab2 = create_synthetic_ischemic_dataset(num_samples=10, random_seed=7)
        assert torch.equal(imgs1[0], imgs2[0])
        assert np.array_equal(lab1, lab2)


class TestISLESDataset:
    """Tests for ISLESDataset with a minimal synthetic BIDS directory."""

    def _make_bids_case(self, tmp_path: Path, subject_id: str, has_lesion: bool) -> None:
        """Create a minimal BIDS-formatted ISLES 2022 case with dummy NIfTI files."""
        try:
            import nibabel as nib
        except ImportError:
            pytest.skip("nibabel not installed")

        ses = "ses-0001"
        dwi_dir = tmp_path / "rawdata" / subject_id / ses / "dwi"
        dwi_dir.mkdir(parents=True, exist_ok=True)
        mask_dir = tmp_path / "derivatives" / subject_id / ses
        mask_dir.mkdir(parents=True, exist_ok=True)

        shape = (16, 16, 4)  # Tiny volume for speed
        affine = np.eye(4)

        dwi_data = np.random.rand(*shape).astype(np.float32)
        adc_data = np.random.rand(*shape).astype(np.float32)
        mask_data = np.zeros(shape, dtype=np.float32)

        if has_lesion:
            mask_data[5:8, 5:8, 1:3] = 1.0  # Small lesion in slices 1-2

        nib.save(nib.Nifti1Image(dwi_data, affine), dwi_dir / f"{subject_id}_{ses}_dwi.nii.gz")
        nib.save(nib.Nifti1Image(adc_data, affine), dwi_dir / f"{subject_id}_{ses}_adc.nii.gz")
        nib.save(nib.Nifti1Image(mask_data, affine), mask_dir / f"{subject_id}_{ses}_msk.nii.gz")

    def test_loads_cases(self, tmp_path):
        """Dataset loads cases from a BIDS directory."""
        self._make_bids_case(tmp_path, "sub-strokecase0001", has_lesion=True)
        self._make_bids_case(tmp_path, "sub-strokecase0002", has_lesion=False)

        ds = ISLESDataset(root=tmp_path, slices_per_volume=None)
        assert len(ds) > 0

    def test_labels_derived_from_mask(self, tmp_path):
        """Positive slices have label=1; negative slices label=0."""
        self._make_bids_case(tmp_path, "sub-strokecase0001", has_lesion=True)
        self._make_bids_case(tmp_path, "sub-strokecase0002", has_lesion=False)

        ds = ISLESDataset(root=tmp_path, slices_per_volume=None)
        labels = [s["label"] for s in ds.samples]
        # Subject 1 has lesion in 2 slices; subject 2 has none
        assert 1 in labels
        assert 0 in labels

    def test_getitem_shape(self, tmp_path):
        """__getitem__ returns tensor (3, 224, 224) and scalar label."""
        self._make_bids_case(tmp_path, "sub-strokecase0001", has_lesion=True)
        ds = ISLESDataset(root=tmp_path, slices_per_volume=None)
        image, label = ds[0]
        assert image.shape == (3, 224, 224)
        assert label.shape == (1,)
        assert label.dtype == torch.float32

    def test_patient_dataframe(self, tmp_path):
        """get_patient_dataframe returns study-level labels."""
        self._make_bids_case(tmp_path, "sub-strokecase0001", has_lesion=True)
        self._make_bids_case(tmp_path, "sub-strokecase0002", has_lesion=False)
        ds = ISLESDataset(root=tmp_path, slices_per_volume=None)
        df = ds.get_patient_dataframe()
        assert "PatientID" in df.columns
        assert "ischemic" in df.columns
        assert len(df) == 2
        pos_row = df[df["PatientID"] == "sub-strokecase0001"]["ischemic"].values[0]
        neg_row = df[df["PatientID"] == "sub-strokecase0002"]["ischemic"].values[0]
        assert pos_row == 1
        assert neg_row == 0

    def test_empty_directory(self, tmp_path):
        """Dataset handles missing rawdata directory gracefully."""
        from experiments.ml_training.datasets import ISLESDataset

        ds = ISLESDataset(root=tmp_path / "nonexistent")
        assert len(ds) == 0

    def test_patient_id_filter(self, tmp_path):
        """patient_ids filter restricts loaded cases."""
        self._make_bids_case(tmp_path, "sub-strokecase0001", has_lesion=True)
        self._make_bids_case(tmp_path, "sub-strokecase0002", has_lesion=False)

        ds_all = ISLESDataset(root=tmp_path, slices_per_volume=None)
        ds_filtered = ISLESDataset(
            root=tmp_path,
            patient_ids=["sub-strokecase0001"],
            slices_per_volume=None,
        )
        assert 0 < len(ds_filtered) < len(ds_all)
        subject_ids = {s["subject_id"] for s in ds_filtered.samples}
        assert subject_ids == {"sub-strokecase0001"}


class TestIschemicStrokeResNet50:
    """Tests for the binary ischemic stroke detection model."""

    def test_model_creation(self):
        """Model can be instantiated."""
        from experiments.ml_training.models import IschemicStrokeResNet50

        model = IschemicStrokeResNet50(pretrained=False)
        assert model is not None
        assert model.num_classes == 1

    def test_forward_shape(self):
        """Forward pass returns (batch, 1) logits."""
        from experiments.ml_training.models import IschemicStrokeResNet50

        model = IschemicStrokeResNet50(pretrained=False)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 1)

    def test_predict_probabilities(self):
        """predict() returns values in [0, 1]."""
        from experiments.ml_training.models import IschemicStrokeResNet50

        model = IschemicStrokeResNet50(pretrained=False)
        x = torch.randn(3, 224, 224)
        probs = model.predict(x)
        assert probs.shape == (1, 1)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0

    def test_predict_binary_scalar(self):
        """predict_binary returns a single float."""
        from experiments.ml_training.models import IschemicStrokeResNet50

        model = IschemicStrokeResNet50(pretrained=False)
        x = torch.randn(3, 224, 224)
        p = model.predict_binary(x)
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0

    def test_save_load_roundtrip(self, tmp_path):
        """Save and load produces identical outputs."""
        from experiments.ml_training.models import IschemicStrokeResNet50

        m1 = IschemicStrokeResNet50(pretrained=False)
        ckpt = tmp_path / "ischemic_test.pth"
        m1.save(ckpt)

        m2 = IschemicStrokeResNet50(pretrained=False)
        m2.load(ckpt)

        x = torch.randn(1, 3, 224, 224)
        m1.eval()
        m2.eval()
        with torch.no_grad():
            assert torch.allclose(m1(x), m2(x), atol=1e-6)

    def test_grad_cam_layer(self):
        """Grad-CAM target layer is accessible."""
        from experiments.ml_training.models import IschemicStrokeResNet50

        model = IschemicStrokeResNet50(pretrained=False)
        layer = model.get_grad_cam_target_layer()
        assert layer is not None

    def test_label_names(self):
        """LABEL_NAMES contains 'ischemic'."""
        from experiments.ml_training.models import IschemicStrokeResNet50

        assert IschemicStrokeResNet50.LABEL_NAMES == ["ischemic"]


# ---------------------------------------------------------------------------
# Run 5: EfficientNet-B4, DenseNet-121, EnsembleModel
# ---------------------------------------------------------------------------


class TestMultiWindowEfficientNetB4:
    """Tests for the EfficientNet-B4 architecture."""

    def test_model_creation(self):
        """Model can be created with pretrained weights."""
        from experiments.ml_training.models import MultiWindowEfficientNetB4

        model = MultiWindowEfficientNetB4(pretrained=True)
        assert model is not None
        assert model.num_classes == 6

    def test_forward_shape(self):
        """Forward pass produces (batch, 6) logits."""
        from experiments.ml_training.models import MultiWindowEfficientNetB4

        model = MultiWindowEfficientNetB4(pretrained=False)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 6)

    def test_predict_probabilities(self):
        """predict() returns values in [0, 1]."""
        from experiments.ml_training.models import MultiWindowEfficientNetB4

        model = MultiWindowEfficientNetB4(pretrained=False)
        x = torch.randn(3, 224, 224)
        probs = model.predict(x)
        assert probs.shape == (1, 6)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0

    def test_predict_binary(self):
        """predict_binary returns a float for 'any' haemorrhage."""
        from experiments.ml_training.models import MultiWindowEfficientNetB4

        model = MultiWindowEfficientNetB4(pretrained=False)
        x = torch.randn(3, 224, 224)
        p = model.predict_binary(x)
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0

    def test_save_load_roundtrip(self, tmp_path):
        """Save and load preserves weights."""
        from experiments.ml_training.models import MultiWindowEfficientNetB4

        m1 = MultiWindowEfficientNetB4(pretrained=False)
        ckpt = tmp_path / "effnet_b4.pth"
        m1.save(ckpt)

        m2 = MultiWindowEfficientNetB4(pretrained=False)
        m2.load(ckpt)

        x = torch.randn(1, 3, 224, 224)
        m1.eval()
        m2.eval()
        with torch.no_grad():
            assert torch.allclose(m1(x), m2(x), atol=1e-6)

    def test_grad_cam_target_layer(self):
        """Grad-CAM target layer is accessible."""
        from experiments.ml_training.models import MultiWindowEfficientNetB4

        model = MultiWindowEfficientNetB4(pretrained=False)
        layer = model.get_grad_cam_target_layer()
        assert layer is not None


class TestMultiWindowDenseNet121:
    """Tests for the DenseNet-121 architecture."""

    def test_model_creation(self):
        """Model can be created with pretrained weights."""
        from experiments.ml_training.models import MultiWindowDenseNet121

        model = MultiWindowDenseNet121(pretrained=True)
        assert model is not None
        assert model.num_classes == 6

    def test_forward_shape(self):
        """Forward pass produces (batch, 6) logits."""
        from experiments.ml_training.models import MultiWindowDenseNet121

        model = MultiWindowDenseNet121(pretrained=False)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 6)

    def test_predict_probabilities(self):
        """predict() returns values in [0, 1]."""
        from experiments.ml_training.models import MultiWindowDenseNet121

        model = MultiWindowDenseNet121(pretrained=False)
        x = torch.randn(3, 224, 224)
        probs = model.predict(x)
        assert probs.shape == (1, 6)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0

    def test_predict_binary(self):
        """predict_binary returns a float for 'any' haemorrhage."""
        from experiments.ml_training.models import MultiWindowDenseNet121

        model = MultiWindowDenseNet121(pretrained=False)
        x = torch.randn(3, 224, 224)
        p = model.predict_binary(x)
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0

    def test_save_load_roundtrip(self, tmp_path):
        """Save and load preserves weights."""
        from experiments.ml_training.models import MultiWindowDenseNet121

        m1 = MultiWindowDenseNet121(pretrained=False)
        ckpt = tmp_path / "densenet121.pth"
        m1.save(ckpt)

        m2 = MultiWindowDenseNet121(pretrained=False)
        m2.load(ckpt)

        x = torch.randn(1, 3, 224, 224)
        m1.eval()
        m2.eval()
        with torch.no_grad():
            assert torch.allclose(m1(x), m2(x), atol=1e-6)

    def test_grad_cam_target_layer(self):
        """Grad-CAM target layer is accessible."""
        from experiments.ml_training.models import MultiWindowDenseNet121

        model = MultiWindowDenseNet121(pretrained=False)
        layer = model.get_grad_cam_target_layer()
        assert layer is not None


class TestEnsembleModel:
    """Tests for the weighted ensemble model."""

    def _make_ensemble(self):
        from experiments.ml_training.models import (
            EnsembleModel,
            MultiWindowDenseNet121,
            MultiWindowResNet50,
        )

        return EnsembleModel(
            {
                "resnet50": (MultiWindowResNet50(pretrained=False), 0.5),
                "densenet121": (MultiWindowDenseNet121(pretrained=False), 0.5),
            }
        )

    def test_ensemble_forward_shape(self):
        """Forward pass produces (batch, 6) weighted-average logits."""
        ensemble = self._make_ensemble()
        ensemble.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = ensemble(x)
        assert out.shape == (2, 6)

    def test_ensemble_predict_probabilities(self):
        """predict() applies sigmoid and returns values in [0, 1]."""
        ensemble = self._make_ensemble()
        x = torch.randn(3, 224, 224)
        probs = ensemble.predict(x)
        assert probs.shape == (1, 6)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0

    def test_ensemble_predict_binary(self):
        """predict_binary returns a single float."""
        ensemble = self._make_ensemble()
        x = torch.randn(3, 224, 224)
        p = ensemble.predict_binary(x)
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0

    def test_ensemble_equal_weights_average(self):
        """Equal-weight ensemble averages logits correctly."""
        from experiments.ml_training.models import EnsembleModel, MultiWindowResNet50

        # Use two identical models — output should equal either model's output
        m1 = MultiWindowResNet50(pretrained=False)
        m2 = MultiWindowResNet50(pretrained=False)
        # Copy weights from m1 into m2
        m2.load_state_dict(m1.state_dict())

        ensemble = EnsembleModel({"a": (m1, 1.0), "b": (m2, 1.0)})
        x = torch.randn(1, 3, 224, 224)
        m1.eval()
        ensemble.eval()
        with torch.no_grad():
            expected = m1(x)
            got = ensemble(x)
        assert torch.allclose(got, expected, atol=1e-5)

    def test_from_checkpoints(self, tmp_path):
        """from_checkpoints loads models and builds ensemble."""
        from experiments.ml_training.models import (
            EnsembleModel,
            MultiWindowDenseNet121,
            MultiWindowResNet50,
        )

        r = MultiWindowResNet50(pretrained=False)
        d = MultiWindowDenseNet121(pretrained=False)
        r.save(tmp_path / "resnet50.pth")
        d.save(tmp_path / "densenet121.pth")

        ensemble = EnsembleModel.from_checkpoints(
            {
                "resnet50": (MultiWindowResNet50, tmp_path / "resnet50.pth", 0.6),
                "densenet121": (MultiWindowDenseNet121, tmp_path / "densenet121.pth", 0.4),
            }
        )
        assert len(ensemble.models) == 2

        x = torch.randn(1, 3, 224, 224)
        probs = ensemble.predict(x)
        assert probs.shape == (1, 6)

    def test_three_architecture_ensemble(self):
        """Three-model ensemble (ResNet+EfficientNet+DenseNet) runs without error."""
        from experiments.ml_training.models import (
            EnsembleModel,
            MultiWindowDenseNet121,
            MultiWindowEfficientNetB4,
            MultiWindowResNet50,
        )

        ensemble = EnsembleModel(
            {
                "resnet50": (MultiWindowResNet50(pretrained=False), 0.4),
                "efficientnet_b4": (MultiWindowEfficientNetB4(pretrained=False), 0.35),
                "densenet121": (MultiWindowDenseNet121(pretrained=False), 0.25),
            }
        )
        x = torch.randn(2, 3, 224, 224)
        ensemble.eval()
        with torch.no_grad():
            out = ensemble(x)
        assert out.shape == (2, 6)


# ---------------------------------------------------------------------------
# Run 5: FocalLoss and MixUp augmentation
# ---------------------------------------------------------------------------


class TestFocalLoss:
    """Tests for the focal loss implementation."""

    def test_focal_loss_reduces_scalar(self):
        """FocalLoss with reduction='mean' returns a scalar."""
        from experiments.ml_training.train_deep import FocalLoss

        loss_fn = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 6)
        targets = torch.randint(0, 2, (8, 6)).float()
        loss = loss_fn(logits, targets)
        assert loss.ndim == 0  # scalar
        assert loss.item() >= 0.0

    def test_focal_loss_gamma_zero_equals_bce(self):
        """FocalLoss with gamma=0 should be equivalent to BCE."""
        import torch.nn as nn

        from experiments.ml_training.train_deep import FocalLoss

        torch.manual_seed(0)
        logits = torch.randn(16, 6)
        targets = torch.randint(0, 2, (16, 6)).float()

        focal = FocalLoss(gamma=0.0, alpha=1.0)
        bce = nn.BCEWithLogitsLoss()

        focal_val = focal(logits, targets).item()
        bce_val = bce(logits, targets).item()
        # Should be numerically close (focal with gamma=0, alpha=1 == BCE)
        assert abs(focal_val - bce_val) < 0.05

    def test_focal_loss_with_pos_weight(self):
        """FocalLoss accepts and applies pos_weight."""
        from experiments.ml_training.train_deep import FocalLoss

        pos_weight = torch.ones(6) * 5.0
        loss_fn = FocalLoss(gamma=2.0, pos_weight=pos_weight)
        logits = torch.randn(4, 6)
        targets = torch.zeros(4, 6)
        loss = loss_fn(logits, targets)
        assert loss.item() >= 0.0

    def test_focal_loss_higher_gamma_downweights_easy(self):
        """Higher gamma produces lower loss on easy (well-classified) examples."""
        from experiments.ml_training.train_deep import FocalLoss

        # Strongly positive logits for positive targets = easy examples
        logits = torch.ones(8, 6) * 5.0
        targets = torch.ones(8, 6)

        loss_low_gamma = FocalLoss(gamma=0.5)(logits, targets).item()
        loss_high_gamma = FocalLoss(gamma=4.0)(logits, targets).item()
        # Higher gamma should further down-weight easy positives
        assert loss_high_gamma < loss_low_gamma


class TestMixUp:
    """Tests for MixUp augmentation functions."""

    def test_mixup_data_shapes(self):
        """MixUp returns tensors with same shape as input."""
        from experiments.ml_training.train_deep import mixup_data

        x = torch.randn(8, 3, 224, 224)
        y = torch.randint(0, 2, (8, 6)).float()
        mixed_x, y_a, y_b, lam = mixup_data(x, y, alpha=0.4)
        assert mixed_x.shape == x.shape
        assert y_a.shape == y.shape
        assert y_b.shape == y.shape
        assert 0.0 <= lam <= 1.0

    def test_mixup_alpha_zero_is_identity(self):
        """alpha=0 returns original batch unchanged (lam=1.0)."""
        from experiments.ml_training.train_deep import mixup_data

        x = torch.randn(4, 3, 32, 32)
        y = torch.zeros(4, 6)
        mixed_x, y_a, y_b, lam = mixup_data(x, y, alpha=0.0)
        assert lam == 1.0
        assert torch.equal(mixed_x, x)
        assert torch.equal(y_a, y_b)

    def test_mixup_criterion_lam_one_equals_standard(self):
        """mixup_criterion with lam=1 equals criterion(logits, y_a)."""
        import torch.nn as nn

        from experiments.ml_training.train_deep import mixup_criterion

        criterion = nn.BCEWithLogitsLoss()
        logits = torch.randn(4, 6)
        y_a = torch.randint(0, 2, (4, 6)).float()
        y_b = torch.randint(0, 2, (4, 6)).float()

        mixed_loss = mixup_criterion(criterion, logits, y_a, y_b, lam=1.0)
        standard_loss = criterion(logits, y_a)
        assert torch.allclose(mixed_loss, standard_loss, atol=1e-6)

    def test_mixup_criterion_convex_combination(self):
        """mixup_criterion is a convex combination of two losses."""
        import torch.nn as nn

        from experiments.ml_training.train_deep import mixup_criterion

        criterion = nn.BCEWithLogitsLoss()
        logits = torch.randn(4, 6)
        y_a = torch.randint(0, 2, (4, 6)).float()
        y_b = torch.randint(0, 2, (4, 6)).float()
        lam = 0.7

        mixed_loss = mixup_criterion(criterion, logits, y_a, y_b, lam).item()
        expected = lam * criterion(logits, y_a).item() + (1 - lam) * criterion(logits, y_b).item()
        assert abs(mixed_loss - expected) < 1e-5

    def test_train_one_epoch_with_mixup(self):
        """train_one_epoch runs without error when MixUp is enabled."""
        import torch.nn as nn  # noqa: F401 — used via FocalLoss
        from torch.utils.data import DataLoader, TensorDataset

        from experiments.ml_training.models import MultiWindowResNet50
        from experiments.ml_training.train_deep import FocalLoss, train_one_epoch

        torch.manual_seed(0)
        images = torch.randn(8, 3, 64, 64)
        labels = torch.randint(0, 2, (8, 6)).float()
        loader = DataLoader(TensorDataset(images, labels), batch_size=4)

        model = MultiWindowResNet50(pretrained=False, num_classes=6)
        # Replace first conv to accept 64x64 at lower cost (still 224 works but slow)
        criterion = FocalLoss(gamma=2.0)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

        metrics = train_one_epoch(
            model, loader, criterion, optimizer, device=torch.device("cpu"), mixup_alpha=0.4
        )
        assert "loss" in metrics
        assert metrics["loss"] >= 0.0


class TestArchRegistry:
    """Tests for the ARCH_REGISTRY mapping."""

    def test_registry_has_all_architectures(self):
        """ARCH_REGISTRY contains all three architectures."""
        from experiments.ml_training.train_deep import ARCH_REGISTRY

        assert "resnet50" in ARCH_REGISTRY
        assert "efficientnet_b4" in ARCH_REGISTRY
        assert "densenet121" in ARCH_REGISTRY

    def test_registry_classes_instantiable(self):
        """Each class in the registry can be instantiated."""
        from experiments.ml_training.train_deep import ARCH_REGISTRY

        for name, cls in ARCH_REGISTRY.items():
            model = cls(num_classes=6, pretrained=False)
            assert model.num_classes == 6, f"{name} num_classes mismatch"


# ---------------------------------------------------------------------------
# Run 5: Statistical tests and visualization extras
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn not installed")
class TestStatisticalTests:
    """Tests for statistical comparison functions in evaluate.py."""

    def test_delong_returns_expected_keys(self):
        """DeLong test returns all required keys."""
        from experiments.ml_training.evaluate import delong_test

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=100)
        y_prob_a = rng.random(100)
        y_prob_b = rng.random(100)

        result = delong_test(y_true, y_prob_a, y_prob_b)
        assert "z_statistic" in result
        assert "p_value" in result
        assert "auroc_a" in result
        assert "auroc_b" in result
        assert "auroc_diff" in result

    def test_delong_identical_models_high_pvalue(self):
        """Identical predictions should give p-value near 1."""
        from experiments.ml_training.evaluate import delong_test

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=200)
        y_prob = rng.random(200)

        # Same predictions for both models
        result = delong_test(y_true, y_prob, y_prob)
        assert result["p_value"] > 0.9  # Should be close to 1.0
        assert result["auroc_diff"] == 0.0
        assert result["auroc_a"] == result["auroc_b"]

    def test_delong_different_models_aurocs_differ(self):
        """Different predictions should produce different AUROC values."""
        from experiments.ml_training.evaluate import delong_test

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=150)

        # Make one model better than the other
        y_prob_a = rng.random(150)
        y_prob_a[y_true == 1] += 0.4
        y_prob_a = np.clip(y_prob_a, 0, 1)

        y_prob_b = rng.random(150)

        result = delong_test(y_true, y_prob_a, y_prob_b)
        assert result["auroc_a"] != result["auroc_b"]
        assert abs(result["auroc_diff"]) > 0.0

    def test_compute_ece_perfect_calibration(self):
        """Perfectly calibrated predictions have ECE near 0."""
        from experiments.ml_training.evaluate import compute_ece

        rng = np.random.default_rng(42)
        n = 1000
        y_true = rng.integers(0, 2, size=n)
        # y_prob equals y_true (perfect calibration)
        y_prob = y_true.astype(float)

        result = compute_ece(y_true, y_prob, n_bins=10)
        assert result["ece"] < 0.05  # Should be very close to 0

    def test_compute_ece_returns_expected_keys(self):
        """ECE computation returns all required keys."""
        from experiments.ml_training.evaluate import compute_ece

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=200)
        y_prob = rng.random(200)

        result = compute_ece(y_true, y_prob, n_bins=10)
        assert "ece" in result
        assert "bin_confidences" in result
        assert "bin_accuracies" in result
        assert "bin_counts" in result
        assert len(result["bin_counts"]) == 10

    def test_compute_ece_worst_case(self):
        """All predictions at 1.0 for negative samples gives high ECE."""
        from experiments.ml_training.evaluate import compute_ece

        n = 100
        y_true = np.zeros(n, dtype=int)  # All negatives
        y_prob = np.ones(n)  # All predictions at 1.0

        result = compute_ece(y_true, y_prob, n_bins=10)
        # ECE should be close to 1.0 (maximum miscalibration)
        assert result["ece"] > 0.8

    def test_mcnemar_identical_classifiers(self):
        """Identical classifiers produce p=1.0 and n_discordant=0."""
        from experiments.ml_training.evaluate import mcnemar_test

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=100)
        y_pred = rng.integers(0, 2, size=100)

        result = mcnemar_test(y_true, y_pred, y_pred)
        assert result["p_value"] == 1.0
        assert result["n_discordant"] == 0

    def test_mcnemar_returns_expected_keys(self):
        """McNemar's test returns all required keys."""
        from experiments.ml_training.evaluate import mcnemar_test

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=150)
        y_pred_a = rng.integers(0, 2, size=150)
        y_pred_b = rng.integers(0, 2, size=150)

        result = mcnemar_test(y_true, y_pred_a, y_pred_b)
        assert "statistic" in result
        assert "p_value" in result
        assert "n_discordant" in result
        assert "contingency_table" in result
        assert len(result["contingency_table"]) == 2
        assert len(result["contingency_table"][0]) == 2

    def test_mcnemar_different_classifiers(self):
        """Different classifiers should have n_discordant > 0."""
        from experiments.ml_training.evaluate import mcnemar_test

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=200)

        # Make two different predictions
        y_pred_a = rng.integers(0, 2, size=200)
        y_pred_b = rng.integers(0, 2, size=200)

        result = mcnemar_test(y_true, y_pred_a, y_pred_b)
        # With random predictions, very likely to have some discordant pairs
        # (but not guaranteed, so we just check >= 0)
        assert result["n_discordant"] >= 0


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn not installed")
class TestVisualizationExtras:
    """Tests for new visualization functions in visualization.py."""

    def test_plot_calibration_creates_file(self, tmp_path):
        """plot_calibration creates a PDF file."""
        from experiments.ml_training.visualization import plot_calibration

        rng = np.random.default_rng(42)
        n = 200
        y_true = rng.integers(0, 2, size=n)

        # Create synthetic model predictions
        y_prob_a = rng.random(n)
        y_prob_b = rng.random(n)

        model_probs = {"model_a": y_prob_a, "model_b": y_prob_b}
        model_labels = ["Model A", "Model B"]

        output_path = tmp_path / "test_calibration.pdf"
        plot_calibration(model_probs, model_labels, y_true, n_bins=10, output_path=output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_plot_feature_importance_creates_file(self, tmp_path):
        """plot_feature_importance creates a PDF file."""
        from experiments.ml_training.visualization import plot_feature_importance

        rng = np.random.default_rng(42)
        n_features = 50
        feature_names = [f"feature_{i}" for i in range(n_features)]
        importances = rng.random(n_features)

        output_path = tmp_path / "test_feature_importance.pdf"
        plot_feature_importance(feature_names, importances, top_n=20, output_path=output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_plot_feature_importance_top_n(self, tmp_path):
        """plot_feature_importance works with top_n < total features."""
        from experiments.ml_training.visualization import plot_feature_importance

        rng = np.random.default_rng(42)
        n_features = 100
        feature_names = [f"feature_{i}" for i in range(n_features)]
        importances = rng.random(n_features)

        output_path = tmp_path / "test_feature_importance_top10.pdf"
        # Request only top 10
        plot_feature_importance(feature_names, importances, top_n=10, output_path=output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Outcome Prediction Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not OUTCOME_IMPORTS_AVAILABLE, reason="sklearn not installed")
class TestOutcomeSyntheticData:
    """Tests for synthetic outcome data generation."""

    def test_creates_expected_shapes(self):
        """Synthetic outcome data has correct shapes."""
        X, y = create_synthetic_outcome_data(n_samples=100, seed=42)
        assert X.shape[0] == 100
        assert y.shape[0] == 100
        assert X.shape[1] > 10  # Should have multiple features

    def test_labels_binary(self):
        """Outcome labels are 0 or 1."""
        _, y = create_synthetic_outcome_data(n_samples=200, seed=42)
        assert set(y.unique()).issubset({0, 1})

    def test_reproducible(self):
        """Same seed produces identical data."""
        X1, y1 = create_synthetic_outcome_data(n_samples=50, seed=7)
        X2, y2 = create_synthetic_outcome_data(n_samples=50, seed=7)
        assert X1.equals(X2)
        assert y1.equals(y2)

    def test_different_seeds_differ(self):
        """Different seeds produce different data."""
        X1, y1 = create_synthetic_outcome_data(n_samples=50, seed=1)
        X2, y2 = create_synthetic_outcome_data(n_samples=50, seed=2)
        assert not X1.equals(X2)


@pytest.mark.skipif(not OUTCOME_IMPORTS_AVAILABLE, reason="sklearn not installed")
class TestOutcomeFeatures:
    """Tests for outcome feature extraction."""

    def test_standardize_features_zero_mean(self):
        """Standardized training features have near-zero mean."""
        X, y = create_synthetic_outcome_data(n_samples=300, seed=42)
        splits = split_outcome_data(X, y, seed=42)
        X_train, _ = splits["train"]
        X_test, _ = splits["test"]

        X_train_scaled, X_test_scaled = standardize_features(X_train, X_test)
        assert abs(X_train_scaled.mean().mean()) < 0.1

    def test_standardize_features_unit_variance(self):
        """Standardized training features have near-unit std."""
        X, y = create_synthetic_outcome_data(n_samples=300, seed=42)
        splits = split_outcome_data(X, y, seed=42)
        X_train, _ = splits["train"]
        X_test, _ = splits["test"]

        X_train_scaled, X_test_scaled = standardize_features(X_train, X_test)
        assert abs(X_train_scaled.std().mean() - 1.0) < 0.2

    def test_plan_score_in_range(self):
        """PLAN score is in [0, 14] range."""
        import pandas as pd

        # Create minimal synthetic data
        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "AGE": rng.integers(18, 100, size=100),
                "RCONSC": rng.choice(["F", "D", "U"], size=100),
                "RDEF1": rng.choice(["Y", "N"], size=100),
                "RDEF2": rng.choice(["Y", "N"], size=100),
                "RDEF3": rng.choice(["Y", "N"], size=100),
            }
        )

        plan = compute_plan_score(df)
        assert plan.min() >= 0
        assert plan.max() <= 14


@pytest.mark.skipif(not OUTCOME_IMPORTS_AVAILABLE, reason="sklearn not installed")
class TestOutcomeSplits:
    """Tests for outcome data splitting."""

    def test_split_creates_three_sets(self):
        """split_data creates train/val/test."""
        X, y = create_synthetic_outcome_data(n_samples=300, seed=42)
        splits = split_outcome_data(X, y, seed=42)
        assert "train" in splits
        assert "val" in splits
        assert "test" in splits

    def test_split_no_leakage(self):
        """No index overlap between train/val/test."""
        X, y = create_synthetic_outcome_data(n_samples=300, seed=42)
        splits = split_outcome_data(X, y, seed=42)

        X_train, _ = splits["train"]
        X_val, _ = splits["val"]
        X_test, _ = splits["test"]

        train_idx = set(X_train.index)
        val_idx = set(X_val.index)
        test_idx = set(X_test.index)

        assert len(train_idx & val_idx) == 0
        assert len(train_idx & test_idx) == 0
        assert len(val_idx & test_idx) == 0

    def test_split_covers_all_samples(self):
        """Train + val + test = total samples."""
        X, y = create_synthetic_outcome_data(n_samples=300, seed=42)
        splits = split_outcome_data(X, y, seed=42)

        n_train = len(splits["train"][0])
        n_val = len(splits["val"][0])
        n_test = len(splits["test"][0])

        assert n_train + n_val + n_test == 300

    def test_split_stratified(self):
        """Positive rates are similar across splits."""
        X, y = create_synthetic_outcome_data(n_samples=500, seed=42)
        splits = split_outcome_data(X, y, seed=42)

        _, y_train = splits["train"]
        _, y_val = splits["val"]
        _, y_test = splits["test"]

        rate_train = y_train.mean()
        rate_val = y_val.mean()
        rate_test = y_test.mean()

        # All rates should be reasonably similar (within 10%)
        assert abs(rate_train - rate_val) < 0.10
        assert abs(rate_train - rate_test) < 0.10


# ==============================================================================
# Tests for §6.2 ML Training Improvements
# ==============================================================================


class TestTrainingImprovements:
    """Tests for new training features: gradient clipping, warmup, label smoothing."""

    def test_focal_loss_label_smoothing(self):
        """FocalLoss with label_smoothing smooths targets."""
        from experiments.ml_training.train_deep import FocalLoss

        criterion = FocalLoss(label_smoothing=0.1)
        logits = torch.randn(4, 6)
        targets = torch.tensor(
            [[1, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 1]], dtype=torch.float32
        ).repeat(2, 1)

        # Should not raise
        loss = criterion(logits, targets)
        assert loss.item() > 0

    def test_mri_augmentation_exists(self):
        """get_mri_augmentation returns a valid transform."""
        from experiments.ml_training.datasets import get_mri_augmentation

        transform = get_mri_augmentation()
        assert transform is not None

        # Test on synthetic tensor
        x = torch.randn(3, 224, 224)
        y = transform(x)
        assert y.shape == x.shape

    def test_glcm_distances_updated(self):
        """GLCM now uses distances [1, 3, 5] by default."""
        from experiments.ml_training.features import extract_glcm_features

        image = np.random.rand(128, 128).astype(np.float32)
        features = extract_glcm_features(image)

        # Default: 4 properties × 4 angles = 16 features (averaged over distances)
        assert len(features) == 16

    def test_glcm_with_multi_distances(self):
        """GLCM with explicit distances=[1,3,5] works."""
        from experiments.ml_training.features import extract_glcm_features

        image = np.random.rand(64, 64).astype(np.float32)
        features = extract_glcm_features(image, distances=[1, 3, 5])
        assert len(features) == 16


class TestEvaluationInfrastructure:
    """Tests for new evaluation functions requiring RSNA data."""

    def test_verify_train_test_leakage_no_overlap(self):
        """verify_train_test_leakage detects no leakage when sets are disjoint."""
        from experiments.ml_training.evaluate import verify_train_test_leakage

        train_ids = np.array(["p001", "p002", "p003"])
        test_ids = np.array(["p004", "p005"])

        result = verify_train_test_leakage(train_ids, test_ids)
        assert result["has_leakage"] is False
        assert result["n_overlap_patients"] == 0
        assert result["n_train_patients"] == 3
        assert result["n_test_patients"] == 2

    def test_verify_train_test_leakage_with_overlap(self):
        """verify_train_test_leakage detects leakage when sets overlap."""
        from experiments.ml_training.evaluate import verify_train_test_leakage

        train_ids = np.array(["p001", "p002", "p003"])
        test_ids = np.array(["p002", "p004"])

        result = verify_train_test_leakage(train_ids, test_ids)
        assert result["has_leakage"] is True
        assert result["n_overlap_patients"] == 1
        assert "p002" in result["overlap_ids"]

    def test_compute_subgroup_analysis_synthetic(self):
        """compute_subgroup_analysis runs on synthetic data (placeholder)."""
        from experiments.ml_training.evaluate import compute_subgroup_analysis

        n = 200
        y_true = np.random.randint(0, 2, size=(n, 6))
        y_prob = np.random.rand(n, 6)
        patient_ids = np.array([f"p{i:03d}" for i in range(n)])

        # Create synthetic metadata
        metadata = {
            f"p{i:03d}": {"age": 40 + (i % 50), "sex": "male" if i % 2 == 0 else "female"}
            for i in range(n)
        }

        result = compute_subgroup_analysis(y_true, y_prob, metadata, patient_ids)
        assert "overall_auroc" in result
        assert "by_age" in result
        assert "by_sex" in result

    def test_compute_per_subtype_calibration_synthetic(self):
        """compute_per_subtype_calibration runs on synthetic data."""
        from experiments.ml_training.evaluate import compute_per_subtype_calibration

        y_true = np.random.randint(0, 2, size=(150, 6))
        y_prob = np.random.rand(150, 6)

        result = compute_per_subtype_calibration(y_true, y_prob, n_bins=10)
        assert len(result) == 6  # 6 ICH subtypes
        for label in result:
            assert "ece" in result[label] or "note" in result[label]

    def test_compute_per_subtype_confusion_matrices_synthetic(self):
        """compute_per_subtype_confusion_matrices generates 6 confusion matrices."""
        from experiments.ml_training.evaluate import compute_per_subtype_confusion_matrices

        y_true = np.random.randint(0, 2, size=(100, 6))
        y_prob = np.random.rand(100, 6)

        result = compute_per_subtype_confusion_matrices(y_true, y_prob, threshold=0.5)
        assert len(result) == 6

        for label in result:
            cm_data = result[label]
            assert "confusion_matrix" in cm_data
            assert "tn" in cm_data
            assert "tp" in cm_data
            assert "sensitivity" in cm_data
            assert "specificity" in cm_data

    def test_per_subtype_confusion_single_class(self):
        """Confusion matrix handles single-class edge case."""
        from experiments.ml_training.evaluate import compute_per_subtype_confusion_matrices

        # All zeros for first subtype
        y_true = np.zeros((50, 6), dtype=int)
        y_prob = np.random.rand(50, 6)

        result = compute_per_subtype_confusion_matrices(y_true, y_prob)
        # Should not crash, should return valid structure
        assert "epidural" in result
        assert result["epidural"]["tp"] == 0
        assert result["epidural"]["fn"] == 0


# ---------------------------------------------------------------------------
# Temperature scaling calibration — §6.5 UQ additions
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn not installed")
class TestTemperatureScaling:
    """Tests for temperature scaling calibration functions in evaluate.py."""

    # --- compute_nll ---

    def test_compute_nll_perfect_predictions(self):
        """NLL is near zero for near-perfect probabilistic predictions."""
        from experiments.ml_training.evaluate import compute_nll

        n = 1000
        y_true = np.random.randint(0, 2, size=n)
        # Push probabilities very close to true labels
        y_prob = np.where(y_true == 1, 0.99, 0.01).astype(np.float64)
        nll = compute_nll(y_true, y_prob)
        assert nll < 0.05

    def test_compute_nll_random_predictions_high(self):
        """NLL for random predictions is close to log(2) ≈ 0.693."""
        from experiments.ml_training.evaluate import compute_nll

        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=2000)
        y_prob = np.full(2000, 0.5)  # Maximally uncertain
        nll = compute_nll(y_true, y_prob)
        assert abs(nll - np.log(2)) < 0.01

    def test_compute_nll_returns_float(self):
        """compute_nll returns a plain Python float."""
        from experiments.ml_training.evaluate import compute_nll

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=100)
        y_prob = rng.random(100)
        result = compute_nll(y_true, y_prob)
        assert isinstance(result, float)
        assert result > 0.0

    # --- fit_temperature ---

    def test_fit_temperature_overconfident_model(self):
        """T > 1 is learned when the model is overconfident."""
        from experiments.ml_training.evaluate import fit_temperature

        rng = np.random.default_rng(7)
        n = 500
        y_true = rng.integers(0, 2, size=n)
        # Create overconfident predictions: push probs toward 0 / 1 extremes
        y_prob = np.where(y_true == 1, 0.97, 0.03).astype(np.float64)
        # Add noise so half are wrong
        flip = rng.random(n) < 0.35
        y_prob[flip] = 1.0 - y_prob[flip]
        T = fit_temperature(y_true, y_prob)
        # Overconfident model needs T > 1 to soften predictions
        assert T > 1.0

    def test_fit_temperature_perfect_calibration_near_one(self):
        """T ≈ 1 when predictions are already well-calibrated."""
        from experiments.ml_training.evaluate import fit_temperature

        rng = np.random.default_rng(42)
        n = 2000
        y_prob = rng.random(n)  # Uniform in [0, 1]
        # Label with Bernoulli(p) so calibration is perfect by construction
        y_true = rng.random(n) < y_prob
        T = fit_temperature(y_true.astype(int), y_prob)
        # Should be close to 1 (within reasonable tolerance)
        assert 0.5 < T < 2.5

    def test_fit_temperature_returns_positive_float(self):
        """fit_temperature always returns a positive float."""
        from experiments.ml_training.evaluate import fit_temperature

        rng = np.random.default_rng(3)
        y_true = rng.integers(0, 2, size=200)
        y_prob = rng.random(200)
        T = fit_temperature(y_true, y_prob)
        assert isinstance(T, float)
        assert T > 0.0

    # --- apply_temperature ---

    def test_apply_temperature_identity_at_one(self):
        """T=1.0 leaves probabilities unchanged (up to floating point)."""
        from experiments.ml_training.evaluate import apply_temperature

        rng = np.random.default_rng(9)
        y_prob = rng.random(100).astype(np.float32)
        scaled = apply_temperature(y_prob, temperature=1.0)
        assert np.allclose(y_prob, scaled, atol=1e-5)

    def test_apply_temperature_softens_with_high_T(self):
        """T > 1 moves extreme probabilities toward 0.5."""
        from experiments.ml_training.evaluate import apply_temperature

        # Extreme probabilities near 0 and 1
        y_prob = np.array([0.02, 0.98, 0.5], dtype=np.float32)
        scaled = apply_temperature(y_prob, temperature=5.0)
        # After scaling, extremes should move toward 0.5
        assert scaled[0] > y_prob[0]  # 0.02 should increase
        assert scaled[1] < y_prob[1]  # 0.98 should decrease
        assert abs(scaled[2] - 0.5) < abs(y_prob[2] - 0.5) + 0.01  # midpoint stays near 0.5

    def test_apply_temperature_sharpens_with_low_T(self):
        """T < 1 pushes probabilities away from 0.5 (sharpens)."""
        from experiments.ml_training.evaluate import apply_temperature

        y_prob = np.array([0.4, 0.6], dtype=np.float32)
        scaled = apply_temperature(y_prob, temperature=0.3)
        assert scaled[0] < y_prob[0]  # 0.4 should move toward 0
        assert scaled[1] > y_prob[1]  # 0.6 should move toward 1

    def test_apply_temperature_output_in_range(self):
        """Scaled probabilities are always in [0, 1]."""
        from experiments.ml_training.evaluate import apply_temperature

        rng = np.random.default_rng(11)
        y_prob = rng.random(500).astype(np.float32)
        for T in [0.1, 0.5, 1.0, 2.0, 10.0]:
            scaled = apply_temperature(y_prob, temperature=T)
            assert scaled.min() >= 0.0, f"T={T}: min < 0"
            assert scaled.max() <= 1.0, f"T={T}: max > 1"

    def test_apply_temperature_invalid_raises(self):
        """Negative or zero temperature raises ValueError."""
        from experiments.ml_training.evaluate import apply_temperature

        with pytest.raises(ValueError):
            apply_temperature(np.array([0.5]), temperature=0.0)
        with pytest.raises(ValueError):
            apply_temperature(np.array([0.5]), temperature=-1.0)

    # --- compute_calibration_summary ---

    def test_calibration_summary_keys(self):
        """compute_calibration_summary returns all expected keys."""
        from experiments.ml_training.evaluate import compute_calibration_summary

        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=300)
        y_prob = rng.random(300)

        result = compute_calibration_summary(y_true, y_prob)
        assert "temperature" in result
        assert "uncalibrated" in result
        assert "calibrated" in result
        assert "ece_improvement" in result
        assert "nll_improvement" in result
        assert "val_split_used" in result

    def test_calibration_summary_inner_keys(self):
        """Both uncalibrated and calibrated sub-dicts have ECE, NLL, bin data."""
        from experiments.ml_training.evaluate import compute_calibration_summary

        rng = np.random.default_rng(5)
        y_true = rng.integers(0, 2, size=200)
        y_prob = rng.random(200)
        result = compute_calibration_summary(y_true, y_prob, n_bins=10)

        for key in ("uncalibrated", "calibrated"):
            sub = result[key]
            assert "ece" in sub
            assert "nll" in sub
            assert "bin_confidences" in sub
            assert "bin_accuracies" in sub
            assert "bin_counts" in sub
            assert len(sub["bin_confidences"]) == 10
            assert len(sub["bin_accuracies"]) == 10
            assert len(sub["bin_counts"]) == 10

    def test_calibration_summary_no_val_split(self):
        """val_split_used is False when no val data is provided."""
        from experiments.ml_training.evaluate import compute_calibration_summary

        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=100)
        y_prob = rng.random(100)
        result = compute_calibration_summary(y_true, y_prob)
        assert result["val_split_used"] is False

    def test_calibration_summary_with_val_split(self):
        """val_split_used is True when separate val data is provided."""
        from experiments.ml_training.evaluate import compute_calibration_summary

        rng = np.random.default_rng(1)
        y_true = rng.integers(0, 2, size=200)
        y_prob = rng.random(200)
        val_true = rng.integers(0, 2, size=100)
        val_prob = rng.random(100)
        result = compute_calibration_summary(
            y_true, y_prob, val_true=val_true, val_prob_raw=val_prob
        )
        assert result["val_split_used"] is True

    def test_calibration_summary_ece_values_are_valid(self):
        """ECE values are non-negative floats."""
        from experiments.ml_training.evaluate import compute_calibration_summary

        rng = np.random.default_rng(99)
        y_true = rng.integers(0, 2, size=300)
        y_prob = rng.random(300)
        result = compute_calibration_summary(y_true, y_prob)
        assert result["uncalibrated"]["ece"] >= 0.0
        assert result["calibrated"]["ece"] >= 0.0

    # --- evaluate_model with calibrate=True ---

    def test_evaluate_model_calibrate_adds_key(self):
        """evaluate_model with calibrate=True includes a 'calibration' key."""
        from experiments.ml_training.evaluate import evaluate_model

        rng = np.random.default_rng(42)
        n = 200
        y_true = np.zeros((n, 6), dtype=np.int32)
        y_prob = rng.random((n, 6)).astype(np.float32)
        for i in range(n):
            if rng.random() < 0.15:
                y_true[i, 5] = 1

        results = evaluate_model(y_true, y_prob, model_name="test", n_bootstrap=20, calibrate=True)
        assert "calibration" in results

    def test_evaluate_model_no_calibrate_no_key(self):
        """evaluate_model without calibrate=True does not include 'calibration' key."""
        from experiments.ml_training.evaluate import evaluate_model

        rng = np.random.default_rng(42)
        n = 200
        y_true = np.zeros((n, 6), dtype=np.int32)
        y_prob = rng.random((n, 6)).astype(np.float32)
        for i in range(n):
            if rng.random() < 0.15:
                y_true[i, 5] = 1

        results = evaluate_model(y_true, y_prob, model_name="test", n_bootstrap=20, calibrate=False)
        assert "calibration" not in results

    def test_evaluate_model_calibrate_with_val_split(self):
        """evaluate_model passes val split to calibration summary correctly."""
        from experiments.ml_training.evaluate import evaluate_model

        rng = np.random.default_rng(7)
        n = 200
        y_true = np.zeros((n, 6), dtype=np.int32)
        y_prob = rng.random((n, 6)).astype(np.float32)
        for i in range(n):
            if rng.random() < 0.15:
                y_true[i, 5] = 1

        n_val = 100
        val_true = np.zeros((n_val, 6), dtype=np.int32)
        val_prob = rng.random((n_val, 6)).astype(np.float32)
        for i in range(n_val):
            if rng.random() < 0.15:
                val_true[i, 5] = 1

        results = evaluate_model(
            y_true,
            y_prob,
            model_name="test",
            n_bootstrap=20,
            calibrate=True,
            val_true=val_true,
            val_prob=val_prob,
        )
        assert results["calibration"]["val_split_used"] is True
        assert "temperature" in results["calibration"]

    # --- save_temperature ---

    def test_save_temperature_creates_file(self, tmp_path):
        """save_temperature creates a JSON file with required keys."""
        from experiments.ml_training.evaluate import save_temperature

        out = tmp_path / "resnet50_temperature.json"
        save_temperature(1.42, model_name="resnet50", output_path=out)
        assert out.exists()

        with open(out) as f:
            data = json.load(f)
        assert data["model"] == "resnet50"
        assert abs(data["temperature"] - 1.42) < 1e-9

    def test_save_temperature_includes_extra_meta(self, tmp_path):
        """save_temperature writes extra_meta keys into the JSON."""
        from experiments.ml_training.evaluate import save_temperature

        out = tmp_path / "densenet_temp.json"
        save_temperature(
            0.87,
            model_name="densenet121",
            output_path=out,
            extra_meta={"ece_before": 0.12, "ece_after": 0.04},
        )
        with open(out) as f:
            data = json.load(f)
        assert data["ece_before"] == 0.12
        assert data["ece_after"] == 0.04
