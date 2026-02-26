"""Tests for the ML training pipeline.

Validates dataset classes, feature extraction, model architecture,
data splitting, and evaluation metrics using synthetic data.
No real DICOM files are required — all tests use generated data.
"""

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
