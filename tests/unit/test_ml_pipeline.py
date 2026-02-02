"""Tests for the ML pipeline."""

import numpy as np
import pytest
import torch

from stroke_engine.ml import (
    LVODetector,
    LVOInferenceService,
    LVOPrediction,
    create_dummy_ct_image,
    preprocess_ct_image,
)


class TestLVODetector:
    """Tests for the LVO detector model."""

    def test_model_creation(self):
        """Model can be created with pre-trained weights."""
        model = LVODetector(pretrained=True)
        assert model is not None

    def test_model_forward_pass(self):
        """Model can process input and produce output."""
        model = LVODetector(pretrained=True)
        model.eval()

        # Create dummy input (batch=1, channels=3, height=224, width=224)
        x = torch.randn(1, 3, 224, 224)

        with torch.no_grad():
            output = model(x)

        # Output should be probability (0-1)
        assert output.shape == (1, 1)
        assert 0 <= output.item() <= 1

    def test_model_predict(self):
        """Model predict method works correctly."""
        model = LVODetector(pretrained=True)
        x = torch.randn(3, 224, 224)

        prob = model.predict(x)

        assert isinstance(prob, float)
        assert 0 <= prob <= 1


class TestPreprocessing:
    """Tests for image preprocessing."""

    def test_create_dummy_image(self):
        """Can create dummy CT images."""
        image = create_dummy_ct_image(size=(256, 256), has_lvo=False)

        assert image.shape == (256, 256)
        assert image.dtype == np.float32

    def test_create_dummy_image_with_lvo(self):
        """Can create dummy CT image with simulated LVO."""
        image = create_dummy_ct_image(size=(256, 256), has_lvo=True)

        assert image.shape == (256, 256)

    def test_preprocess_grayscale(self):
        """Can preprocess grayscale images."""
        image = np.random.rand(256, 256).astype(np.float32) * 100

        tensor = preprocess_ct_image(image)

        assert tensor.shape == (1, 3, 224, 224)
        assert tensor.dtype == torch.float32

    def test_preprocess_rgb(self):
        """Can preprocess RGB images."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

        tensor = preprocess_ct_image(image, apply_window=False)

        assert tensor.shape == (1, 3, 224, 224)


class TestInferenceService:
    """Tests for the inference service."""

    @pytest.fixture
    def service(self):
        """Create inference service."""
        return LVOInferenceService(model_type="small", device="cpu")

    def test_service_creation(self, service):
        """Service can be created."""
        assert service is not None
        assert service.is_ready()

    def test_predict_dummy_image(self, service):
        """Can predict on dummy images."""
        prediction = service.predict_demo(has_lvo=False)

        assert isinstance(prediction, LVOPrediction)
        assert 0 <= prediction.probability <= 1
        assert isinstance(prediction.detected, bool)
        assert prediction.risk_level in ["low", "medium", "high"]

    def test_predict_array(self, service):
        """Can predict on numpy arrays."""
        image = create_dummy_ct_image()
        prediction = service.predict(image)

        assert isinstance(prediction, LVOPrediction)
        assert 0 <= prediction.probability <= 1


class TestLVOPrediction:
    """Tests for the prediction dataclass."""

    def test_risk_level_low(self):
        """Low probability gives low risk."""
        pred = LVOPrediction(
            probability=0.1,
            detected=False,
            confidence=0.8,
            model_version="test",
        )
        assert pred.risk_level == "low"

    def test_risk_level_medium(self):
        """Medium probability gives medium risk."""
        pred = LVOPrediction(
            probability=0.5,
            detected=True,
            confidence=0.0,
            model_version="test",
        )
        assert pred.risk_level == "medium"

    def test_risk_level_high(self):
        """High probability gives high risk."""
        pred = LVOPrediction(
            probability=0.9,
            detected=True,
            confidence=0.8,
            model_version="test",
        )
        assert pred.risk_level == "high"
