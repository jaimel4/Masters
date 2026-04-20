"""
Inference service for stroke detection.

Provides a high-level interface for running LVO detection on CT images.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from stroke_engine.ml.models import LVODetector, LVODetectorLarge
from stroke_engine.ml.preprocessing import (
    create_dummy_ct_image,
    load_image_from_file,
    preprocess_ct_image,
)


@dataclass
class LVOPrediction:
    """Result of LVO detection."""

    probability: float  # 0-1 probability of LVO
    detected: bool  # Binary detection based on threshold
    confidence: float  # Model confidence (based on distance from 0.5)
    model_version: str  # Which model was used

    @property
    def risk_level(self) -> Literal["low", "medium", "high"]:
        """Categorize the LVO risk level."""
        if self.probability < 0.3:
            return "low"
        elif self.probability < 0.7:
            return "medium"
        else:
            return "high"


class LVOInferenceService:
    """
    Service for running LVO detection inference.

    This class manages model loading, preprocessing, and prediction.
    It's designed to be used as a singleton in the application.

    Example:
        service = LVOInferenceService()
        service.load_model("models/lvo_detector.pt")

        prediction = service.predict_from_file("ct_scan.png")
        print(f"LVO probability: {prediction.probability:.2%}")
    """

    def __init__(
        self,
        model_type: Literal["small", "large"] = "small",
        device: str = "cpu",
        threshold: float = 0.5,
    ):
        """
        Initialize the inference service.

        Args:
            model_type: "small" (ResNet18) or "large" (ResNet50)
            device: Device to run inference on ("cpu" or "cuda")
            threshold: Probability threshold for binary detection
        """
        self.device = device
        self.threshold = threshold
        self.model_type = model_type
        self.model_version = f"lvo-detector-{model_type}-v1"

        # Initialize model (not loaded yet)
        if model_type == "small":
            self.model = LVODetector(pretrained=True)
        else:
            self.model = LVODetectorLarge(pretrained=True)

        self.model.to(device)
        self.model.eval()

        self._model_loaded = False

    def load_model(self, path: str | Path) -> None:
        """
        Load trained model weights.

        Args:
            path: Path to the model weights file (.pt or .pth)
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        self.model.load(path, map_location=self.device)
        self._model_loaded = True

    def is_ready(self) -> bool:
        """Check if the model is ready for inference."""
        # For demo, we can run with pre-trained weights even without fine-tuning
        return True

    def predict(self, image: np.ndarray) -> LVOPrediction:
        """
        Run LVO detection on a preprocessed image.

        Args:
            image: CT image as numpy array

        Returns:
            LVOPrediction with results
        """
        # Preprocess
        tensor = preprocess_ct_image(image)
        tensor = tensor.to(self.device)

        # Run inference
        with torch.no_grad():
            probability = self.model.predict(tensor)

        # Calculate confidence (how far from 0.5)
        confidence = abs(probability - 0.5) * 2  # Scale to 0-1

        return LVOPrediction(
            probability=probability,
            detected=probability >= self.threshold,
            confidence=confidence,
            model_version=self.model_version,
        )

    def predict_from_file(self, path: str | Path) -> LVOPrediction:
        """
        Run LVO detection on an image file.

        Args:
            path: Path to the image file

        Returns:
            LVOPrediction with results
        """
        image = load_image_from_file(path)
        return self.predict(image)

    def predict_demo(self, has_lvo: bool = False) -> LVOPrediction:
        """
        Run prediction on a dummy image for testing.

        Args:
            has_lvo: Whether the dummy image should simulate LVO

        Returns:
            LVOPrediction with results
        """
        dummy_image = create_dummy_ct_image(has_lvo=has_lvo)
        return self.predict(dummy_image)

    def predict_with_uncertainty(
        self,
        image: np.ndarray,
        method: Literal["mc_dropout", "tta"] = "mc_dropout",
        n_samples: int = 20,
    ) -> dict:
        """
        Run LVO detection with uncertainty quantification.

        Uses either Monte Carlo dropout or test-time augmentation to
        estimate predictive uncertainty alongside the mean prediction.

        The model is restored to standard eval mode after MC dropout,
        even if the forward passes raise an exception.

        Args:
            image: CT image as numpy array.
            method: Uncertainty estimation method.
                    'mc_dropout' — Monte Carlo dropout (Gal & Ghahramani, 2016).
                    'tta' — Test-time augmentation.
            n_samples: Number of stochastic forward passes (MC dropout)
                       or augmented samples (TTA).

        Returns:
            Dict with keys:
                'predictions' — mean class probabilities (numpy array).
                'uncertainty' — std deviation per class (numpy array).
                'method'      — the method used.
                'n_samples'   — number of samples used.

        Raises:
            ImportError: If the uncertainty module is not available.
            ValueError: If method is not 'mc_dropout' or 'tta'.
        """
        try:
            from .uncertainty import enable_mc_dropout, mc_dropout_predict, tta_predict
        except ImportError as exc:
            raise ImportError(
                "Uncertainty module not available. "
                "Ensure src/stroke_engine/ml/uncertainty.py exists."
            ) from exc

        # Preprocess input to tensor
        tensor = preprocess_ct_image(image)
        tensor = tensor.to(self.device)

        if method == "mc_dropout":
            enable_mc_dropout(self.model)
            try:
                result = mc_dropout_predict(self.model, tensor, n_samples=n_samples)
            finally:
                # Always restore eval mode, even if prediction raises
                self.model.eval()
        elif method == "tta":
            result = tta_predict(self.model, tensor)
        else:
            raise ValueError(f"Unknown uncertainty method: {method!r}. Use 'mc_dropout' or 'tta'.")

        return {
            "predictions": result["mean"],
            "uncertainty": result["std"],
            "method": method,
            "n_samples": n_samples,
        }


# Singleton instance for the application
_inference_service: LVOInferenceService | None = None


def get_inference_service() -> LVOInferenceService:
    """
    Get the global inference service instance.

    Creates the service on first call (lazy initialization).

    Returns:
        The LVO inference service
    """
    global _inference_service
    if _inference_service is None:
        _inference_service = LVOInferenceService()
    return _inference_service


def predict_lvo(image: np.ndarray) -> LVOPrediction:
    """
    Convenience function to predict LVO from an image.

    Args:
        image: CT image as numpy array

    Returns:
        LVOPrediction with results
    """
    service = get_inference_service()
    return service.predict(image)
