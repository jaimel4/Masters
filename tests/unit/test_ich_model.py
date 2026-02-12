"""Tests for the ICH (Intracerebral Hemorrhage) detection model.

Tests the 3D U-Net encoder architecture, volume preprocessing,
and ICH inference service.
"""

import numpy as np
import pytest
import torch

from stroke_engine.ml.ich_inference import (
    ICHInferenceService,
    ICHPrediction,
    ICHSubtype,
)
from stroke_engine.ml.ich_model import ConvBlock3D, ICHDetector
from stroke_engine.ml.volume_preprocessing import (
    CT_WINDOWS,
    DEFAULT_VOLUME_SHAPE,
    apply_ct_window_3d,
    create_dummy_ct_volume,
    crop_or_pad_volume,
    multi_window_ct,
    preprocess_ct_volume,
)

# =====================================================================
# 3D U-Net Encoder Model Tests
# =====================================================================


class TestConvBlock3D:
    """Tests for the 3D convolutional building block."""

    def test_block_creation(self) -> None:
        """Block can be instantiated."""
        block = ConvBlock3D(in_channels=1, out_channels=32)
        assert block is not None

    def test_block_output_shape(self) -> None:
        """Block preserves spatial dimensions (same padding)."""
        block = ConvBlock3D(1, 32)
        x = torch.randn(1, 1, 16, 32, 32)
        out = block(x)
        assert out.shape == (1, 32, 16, 32, 32)

    def test_block_different_channels(self) -> None:
        """Block works with different input/output channel counts."""
        block = ConvBlock3D(3, 64)
        x = torch.randn(2, 3, 8, 16, 16)
        out = block(x)
        assert out.shape == (2, 64, 8, 16, 16)


class TestICHDetector:
    """Tests for the ICH detector model."""

    def test_model_creation_defaults(self) -> None:
        """Model can be created with default parameters."""
        model = ICHDetector()
        assert model is not None
        assert model.in_channels == 1
        assert model.base_features == 32
        assert model.num_levels == 4

    def test_model_creation_custom(self) -> None:
        """Model can be created with custom parameters."""
        model = ICHDetector(
            in_channels=3,
            base_features=16,
            num_levels=3,
            dropout=0.3,
        )
        assert model.in_channels == 3
        assert model.base_features == 16
        assert model.num_levels == 3

    def test_forward_pass_single_channel(self) -> None:
        """Forward pass with single-channel input produces correct outputs."""
        model = ICHDetector(in_channels=1)
        model.eval()

        x = torch.randn(1, 1, 32, 128, 128)
        with torch.no_grad():
            output = model(x)

        assert "probability" in output
        assert "volume_ml" in output
        assert output["probability"].shape == (1,)
        assert output["volume_ml"].shape == (1,)
        assert 0 <= output["probability"].item() <= 1
        assert output["volume_ml"].item() >= 0

    def test_forward_pass_multi_channel(self) -> None:
        """Forward pass with multi-channel input (3 CT windows)."""
        model = ICHDetector(in_channels=3)
        model.eval()

        x = torch.randn(1, 3, 32, 128, 128)
        with torch.no_grad():
            output = model(x)

        assert 0 <= output["probability"].item() <= 1
        assert output["volume_ml"].item() >= 0

    def test_forward_pass_batch(self) -> None:
        """Forward pass with batch size > 1."""
        model = ICHDetector(in_channels=1, base_features=16, num_levels=3)
        model.eval()

        x = torch.randn(4, 1, 16, 64, 64)
        with torch.no_grad():
            output = model(x)

        assert output["probability"].shape == (4,)
        assert output["volume_ml"].shape == (4,)

    def test_predict_method(self) -> None:
        """predict() returns Python floats for a single volume."""
        model = ICHDetector(in_channels=1, base_features=16, num_levels=3)
        x = torch.randn(1, 1, 16, 64, 64)
        result = model.predict(x)

        assert isinstance(result["probability"], float)
        assert isinstance(result["volume_ml"], float)
        assert 0 <= result["probability"] <= 1

    def test_predict_auto_batch(self) -> None:
        """predict() handles 4D input (no batch dimension)."""
        model = ICHDetector(in_channels=1, base_features=16, num_levels=3)
        x = torch.randn(1, 16, 64, 64)  # Missing batch dim
        result = model.predict(x)

        assert isinstance(result["probability"], float)

    def test_save_and_load(self, tmp_path) -> None:
        """Model weights can be saved and reloaded."""
        model1 = ICHDetector(in_channels=1, base_features=16, num_levels=3)
        path = tmp_path / "test_model.pt"
        model1.save(path)

        model2 = ICHDetector(in_channels=1, base_features=16, num_levels=3)
        model2.load(path)

        # Predictions should match
        x = torch.randn(1, 1, 16, 64, 64)
        r1 = model1.predict(x)
        r2 = model2.predict(x)
        assert abs(r1["probability"] - r2["probability"]) < 1e-5

    def test_from_pretrained(self, tmp_path) -> None:
        """from_pretrained() class method works correctly."""
        model1 = ICHDetector(in_channels=1, base_features=16, num_levels=3)
        path = tmp_path / "pretrained.pt"
        model1.save(path)

        model2 = ICHDetector.from_pretrained(path)
        assert model2 is not None

        x = torch.randn(1, 1, 16, 64, 64)
        r1 = model1.predict(x)
        r2 = model2.predict(x)
        assert abs(r1["probability"] - r2["probability"]) < 1e-5

    def test_encoder_level_count(self) -> None:
        """Correct number of encoder levels are created."""
        model = ICHDetector(num_levels=5)
        assert len(model.encoders) == 5
        assert len(model.pools) == 4  # One less pool than encoder levels


# =====================================================================
# Volume Preprocessing Tests
# =====================================================================


class TestCTWindowing:
    """Tests for CT windowing functions."""

    def test_brain_window_range(self) -> None:
        """Brain window maps HU to [0, 1] range."""
        volume = np.array([0, 20, 40, 60, 80], dtype=np.float32)
        result = apply_ct_window_3d(volume, window_center=40, window_width=80)
        assert result.min() >= 0.0
        assert result.max() <= 1.0
        assert result.dtype == np.float32

    def test_brain_window_center(self) -> None:
        """Center of window maps to 0.5."""
        volume = np.array([40.0], dtype=np.float32)
        result = apply_ct_window_3d(volume, window_center=40, window_width=80)
        assert abs(result[0] - 0.5) < 0.01

    def test_window_clipping(self) -> None:
        """Values outside window are clipped to 0 or 1."""
        volume = np.array([-100, 200], dtype=np.float32)
        result = apply_ct_window_3d(volume, window_center=40, window_width=80)
        assert result[0] == 0.0
        assert result[1] == 1.0

    def test_multi_window_channels(self) -> None:
        """multi_window_ct produces correct number of channels."""
        volume = np.random.randn(16, 64, 64).astype(np.float32) * 50 + 40
        result = multi_window_ct(volume, windows=["brain", "subdural", "blood"])
        assert result.shape == (3, 16, 64, 64)
        assert result.dtype == np.float32

    def test_multi_window_default(self) -> None:
        """Default multi-window produces 3 channels."""
        volume = np.random.randn(8, 32, 32).astype(np.float32) * 50
        result = multi_window_ct(volume)
        assert result.shape[0] == 3

    def test_ct_windows_presets(self) -> None:
        """All defined window presets exist and have correct structure."""
        for _name, (center, width) in CT_WINDOWS.items():
            assert isinstance(center, int)
            assert isinstance(width, int)
            assert width > 0


class TestCropOrPad:
    """Tests for the crop/pad utility."""

    def test_exact_size(self) -> None:
        """Volume matching target shape passes through unchanged."""
        vol = np.random.randn(32, 128, 128).astype(np.float32)
        result = crop_or_pad_volume(vol, (32, 128, 128))
        np.testing.assert_array_equal(result, vol)

    def test_padding_small_volume(self) -> None:
        """Small volume is padded to target shape."""
        vol = np.ones((10, 50, 50), dtype=np.float32)
        result = crop_or_pad_volume(vol, (32, 128, 128), pad_value=0.0)
        assert result.shape == (32, 128, 128)
        # Original content is centered
        assert result[11, 39, 39] == 1.0  # Inside original
        assert result[0, 0, 0] == 0.0  # Padded region

    def test_cropping_large_volume(self) -> None:
        """Large volume is center-cropped to target shape."""
        vol = np.ones((64, 256, 256), dtype=np.float32)
        result = crop_or_pad_volume(vol, (32, 128, 128))
        assert result.shape == (32, 128, 128)
        assert result[0, 0, 0] == 1.0  # Should be content

    def test_mixed_crop_and_pad(self) -> None:
        """Volume that is larger in some dims and smaller in others."""
        vol = np.ones((64, 50, 200), dtype=np.float32)
        result = crop_or_pad_volume(vol, (32, 128, 128))
        assert result.shape == (32, 128, 128)

    def test_multi_channel(self) -> None:
        """Works with (C, D, H, W) input."""
        vol = np.ones((3, 10, 50, 50), dtype=np.float32)
        result = crop_or_pad_volume(vol, (32, 128, 128))
        assert result.shape == (3, 32, 128, 128)


class TestDummyVolume:
    """Tests for the synthetic volume generator."""

    def test_basic_volume(self) -> None:
        """Creates a volume of correct shape and type."""
        vol = create_dummy_ct_volume(shape=(16, 64, 64))
        assert vol.shape == (16, 64, 64)
        assert vol.dtype == np.float32

    def test_default_shape(self) -> None:
        """Default shape matches DEFAULT_VOLUME_SHAPE."""
        vol = create_dummy_ct_volume()
        assert vol.shape == DEFAULT_VOLUME_SHAPE

    def test_with_hemorrhage(self) -> None:
        """Volume with hemorrhage has higher-density region."""
        vol_no = create_dummy_ct_volume(has_hemorrhage=False)
        vol_yes = create_dummy_ct_volume(has_hemorrhage=True)
        # Hemorrhagic volume should have some voxels with higher HU (~60)
        assert vol_yes.max() > vol_no.max() or np.mean(vol_yes > 50) > np.mean(vol_no > 50)

    def test_reproducible(self) -> None:
        """Synthetic volumes are deterministic (seeded RNG)."""
        v1 = create_dummy_ct_volume()
        v2 = create_dummy_ct_volume()
        np.testing.assert_array_equal(v1, v2)


class TestPreprocessVolume:
    """Tests for the full preprocessing pipeline."""

    def test_single_window_output(self) -> None:
        """Single-window preprocessing produces (1, 1, D, H, W) tensor."""
        vol = create_dummy_ct_volume(shape=(16, 64, 64))
        tensor = preprocess_ct_volume(vol, use_multi_window=False)
        assert tensor.shape == (1, 1, *DEFAULT_VOLUME_SHAPE)
        assert tensor.dtype == torch.float32

    def test_multi_window_output(self) -> None:
        """Multi-window preprocessing produces (1, 3, D, H, W) tensor."""
        vol = create_dummy_ct_volume(shape=(16, 64, 64))
        tensor = preprocess_ct_volume(vol, use_multi_window=True)
        assert tensor.shape == (1, 3, *DEFAULT_VOLUME_SHAPE)

    def test_custom_target_shape(self) -> None:
        """Custom target shape is respected."""
        vol = create_dummy_ct_volume(shape=(16, 64, 64))
        target = (24, 96, 96)
        tensor = preprocess_ct_volume(vol, target_shape=target, use_multi_window=False)
        assert tensor.shape == (1, 1, *target)

    def test_values_normalised(self) -> None:
        """Output values are in [0, 1] range (after windowing)."""
        vol = create_dummy_ct_volume()
        tensor = preprocess_ct_volume(vol, use_multi_window=False)
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0


# =====================================================================
# ICH Inference Service Tests
# =====================================================================


class TestICHPrediction:
    """Tests for the ICHPrediction dataclass."""

    def test_risk_classification_low(self) -> None:
        """Probability < 0.2 is low risk."""
        assert ICHPrediction.classify_risk(0.1) == "low"

    def test_risk_classification_medium(self) -> None:
        """Probability 0.2-0.5 is medium risk."""
        assert ICHPrediction.classify_risk(0.35) == "medium"

    def test_risk_classification_high(self) -> None:
        """Probability 0.5-0.8 is high risk."""
        assert ICHPrediction.classify_risk(0.65) == "high"

    def test_risk_classification_critical(self) -> None:
        """Probability > 0.8 is critical."""
        assert ICHPrediction.classify_risk(0.9) == "critical"

    def test_severity_none(self) -> None:
        """Zero volume is 'none' severity."""
        assert ICHPrediction.classify_severity(0.0) == "none"

    def test_severity_small(self) -> None:
        """< 10 mL is 'small'."""
        assert ICHPrediction.classify_severity(5.0) == "small"

    def test_severity_moderate(self) -> None:
        """10-30 mL is 'moderate'."""
        assert ICHPrediction.classify_severity(20.0) == "moderate"

    def test_severity_large(self) -> None:
        """30-60 mL is 'large'."""
        assert ICHPrediction.classify_severity(45.0) == "large"

    def test_severity_massive(self) -> None:
        """> 60 mL is 'massive'."""
        assert ICHPrediction.classify_severity(80.0) == "massive"


class TestICHSubtype:
    """Tests for ICH subtype enum."""

    def test_all_subtypes(self) -> None:
        """All expected subtypes exist."""
        expected = {
            "intraparenchymal",
            "subarachnoid",
            "subdural",
            "epidural",
            "intraventricular",
            "unknown",
        }
        actual = {s.value for s in ICHSubtype}
        assert actual == expected


class TestICHInferenceService:
    """Tests for the ICH inference service."""

    @pytest.fixture
    def service(self) -> ICHInferenceService:
        """Create ICH inference service."""
        return ICHInferenceService(device="cpu", threshold=0.5)

    def test_service_creation(self, service: ICHInferenceService) -> None:
        """Service can be created."""
        assert service is not None
        assert service.is_ready()
        assert service.device == "cpu"
        assert service.threshold == 0.5

    def test_model_version(self, service: ICHInferenceService) -> None:
        """Model version string is set."""
        assert "ich-3dunet" in service.model_version

    def test_predict_demo_no_hemorrhage(self, service: ICHInferenceService) -> None:
        """Demo prediction without hemorrhage produces valid result."""
        prediction = service.predict_demo(has_hemorrhage=False)

        assert isinstance(prediction, ICHPrediction)
        assert 0 <= prediction.probability <= 1
        assert isinstance(prediction.detected, bool)
        assert prediction.risk_level in ["low", "medium", "high", "critical"]
        assert prediction.clinical_severity in ["none", "small", "moderate", "large", "massive"]
        assert prediction.subtype == "unknown"

    def test_predict_demo_with_hemorrhage(self, service: ICHInferenceService) -> None:
        """Demo prediction with hemorrhage produces valid result."""
        prediction = service.predict_demo(has_hemorrhage=True)

        assert isinstance(prediction, ICHPrediction)
        assert 0 <= prediction.probability <= 1
        assert prediction.model_version == service.model_version

    def test_predict_raw_volume(self, service: ICHInferenceService) -> None:
        """Can predict on a raw numpy volume."""
        volume = create_dummy_ct_volume()
        prediction = service.predict(volume)

        assert isinstance(prediction, ICHPrediction)
        assert 0 <= prediction.probability <= 1
        assert 0 <= prediction.confidence <= 1

    def test_predict_with_spacing(self, service: ICHInferenceService) -> None:
        """Can predict with voxel spacing specified."""
        volume = create_dummy_ct_volume(shape=(20, 80, 80))
        prediction = service.predict(volume, spacing=(3.0, 0.5, 0.5))

        assert isinstance(prediction, ICHPrediction)
        assert 0 <= prediction.probability <= 1

    def test_volume_ml_zero_when_not_detected(self, service: ICHInferenceService) -> None:
        """Volume is 0 mL when ICH is not detected."""
        # Force threshold very high so detection is unlikely
        service.threshold = 0.999
        prediction = service.predict_demo(has_hemorrhage=False)
        if not prediction.detected:
            assert prediction.volume_ml == 0.0

    def test_confidence_calculation(self, service: ICHInferenceService) -> None:
        """Confidence is in [0, 1] and relates to distance from 0.5."""
        prediction = service.predict_demo()
        assert 0 <= prediction.confidence <= 1
        # Confidence should be |prob - 0.5| * 2
        expected = abs(prediction.probability - 0.5) * 2
        assert abs(prediction.confidence - expected) < 0.01

    def test_load_nonexistent_model(self, service: ICHInferenceService) -> None:
        """Loading nonexistent model raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            service.load_model("/nonexistent/path/model.pt")

    def test_load_model_weights(self, service: ICHInferenceService, tmp_path) -> None:
        """Can save and reload model weights."""
        # Save current model
        path = tmp_path / "ich_test.pt"
        service.model.save(path)

        # Create new service and load
        new_service = ICHInferenceService(device="cpu")
        new_service.load_model(path)
        assert new_service._weights_loaded is True

    def test_single_window_mode(self) -> None:
        """Service works in single-window mode."""
        service = ICHInferenceService(device="cpu", use_multi_window=False)
        prediction = service.predict_demo()
        assert isinstance(prediction, ICHPrediction)

    def test_multi_window_mode(self) -> None:
        """Service works in multi-window mode."""
        service = ICHInferenceService(device="cpu", use_multi_window=True)
        prediction = service.predict_demo()
        assert isinstance(prediction, ICHPrediction)


# =====================================================================
# Integration test: model + preprocessing pipeline
# =====================================================================


class TestICHEndToEnd:
    """End-to-end tests for the ICH pipeline."""

    def test_full_pipeline_no_hemorrhage(self) -> None:
        """Full pipeline: generate → preprocess → infer (no hemorrhage)."""
        volume = create_dummy_ct_volume(has_hemorrhage=False)
        tensor = preprocess_ct_volume(volume, use_multi_window=True)

        model = ICHDetector(in_channels=3, base_features=16, num_levels=3)
        model.eval()

        with torch.no_grad():
            output = model(tensor)

        assert 0 <= output["probability"].item() <= 1
        assert output["volume_ml"].item() >= 0

    def test_full_pipeline_with_hemorrhage(self) -> None:
        """Full pipeline: generate hemorrhage → preprocess → infer."""
        volume = create_dummy_ct_volume(has_hemorrhage=True)
        tensor = preprocess_ct_volume(volume, use_multi_window=True)

        model = ICHDetector(in_channels=3, base_features=16, num_levels=3)
        model.eval()

        with torch.no_grad():
            output = model(tensor)

        assert 0 <= output["probability"].item() <= 1

    def test_service_round_trip(self) -> None:
        """ICHInferenceService predict_demo → ICHPrediction round trip."""
        service = ICHInferenceService(device="cpu")

        pred_normal = service.predict_demo(has_hemorrhage=False)
        pred_hemorrhage = service.predict_demo(has_hemorrhage=True)

        # Both should be valid predictions
        for pred in [pred_normal, pred_hemorrhage]:
            assert isinstance(pred, ICHPrediction)
            assert 0 <= pred.probability <= 1
            assert pred.risk_level in ["low", "medium", "high", "critical"]
            assert pred.clinical_severity in ["none", "small", "moderate", "large", "massive"]
