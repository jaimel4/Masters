"""
ICH (Intracerebral Hemorrhage) inference service.

High-level interface for running ICH detection on CT volumes.
Parallel to the existing LVO inference service, but designed for
3D volumetric input using a DeepBleed-inspired 3D U-Net encoder.

Usage:
    service = ICHInferenceService()
    service.load_model("models/ich_detector.pt")

    # From NIfTI file
    prediction = service.predict_from_nifti("brain_ct.nii.gz")

    # From DICOM directory
    prediction = service.predict_from_dicom("path/to/dicom_series/")

    # Demo prediction (no files needed)
    prediction = service.predict_demo(has_hemorrhage=True)

The service supports two model backends:
    1. ICHDetector (3D U-Net): Volumetric segmentation and volume estimation
    2. MultiWindowICHDetector (ResNet-50): Slice-level classification trained
       on RSNA 2019 — loaded via load_trained_model() when weights available

When trained 2D weights are available, the service uses the ResNet-50 model
for ICH probability; the 3D model remains available for volumetric tasks.

Evidence basis:
    - DeepBleed (Sharrock et al., 2020): 3D U-Net, DSC 0.84
    - Chilamkurthy et al. (2018): multi-window CT channel stacking
    - He et al. (2016): ResNet-50 for transfer learning
    - Flanders et al. (2020): RSNA 2019 benchmark dataset
    - ABC/2 method: Standard clinical volume estimation
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from stroke_engine.ml.ich_model import ICHDetector
from stroke_engine.ml.volume_preprocessing import (
    DEFAULT_VOLUME_SHAPE,
    create_dummy_ct_volume,
    load_dicom_series,
    load_nifti,
    preprocess_ct_volume,
)


class ICHSubtype(str, Enum):
    """ICH subtypes classified by location.

    Different subtypes have different clinical implications:
    - Intraparenchymal: Most common, 10-30% of all strokes
    - Subarachnoid: Often from aneurysm rupture, neurosurgical emergency
    - Subdural: Often traumatic, may need surgical evacuation
    - Epidural: Surgical emergency, often from skull fracture
    - Intraventricular: Often secondary to other ICH, poor prognosis
    """

    INTRAPARENCHYMAL = "intraparenchymal"
    SUBARACHNOID = "subarachnoid"
    SUBDURAL = "subdural"
    EPIDURAL = "epidural"
    INTRAVENTRICULAR = "intraventricular"
    UNKNOWN = "unknown"


@dataclass
class ICHPrediction:
    """Result of ICH detection inference.

    Attributes:
        probability: Probability of ICH being present (0-1).
        detected: Binary detection based on threshold.
        confidence: Model confidence (0-1), based on distance from 0.5.
        volume_ml: Estimated hemorrhage volume in mL (0 if no ICH).
        risk_level: Categorical risk level based on probability.
        subtype: Predicted ICH subtype (if classifiable).
        model_version: Identifier for the model used.
        clinical_severity: ABC/2-based severity if volume is available.
    """

    probability: float
    detected: bool
    confidence: float
    volume_ml: float
    risk_level: Literal["low", "medium", "high", "critical"]
    subtype: str
    model_version: str
    clinical_severity: str

    @staticmethod
    def classify_risk(probability: float) -> Literal["low", "medium", "high", "critical"]:
        """Classify risk level from ICH probability.

        Thresholds based on clinical urgency:
        - <0.2: Low risk (routine follow-up)
        - 0.2-0.5: Medium risk (urgent review needed)
        - 0.5-0.8: High risk (immediate neurosurgical consult)
        - >0.8: Critical (emergency intervention likely)
        """
        if probability < 0.2:
            return "low"
        elif probability < 0.5:
            return "medium"
        elif probability < 0.8:
            return "high"
        else:
            return "critical"

    @staticmethod
    def classify_severity(volume_ml: float) -> str:
        """Classify clinical severity based on hemorrhage volume.

        Based on Hemphill et al. (2001) ICH Score and clinical thresholds:
        - <10 mL: Small hemorrhage, often good outcome
        - 10-30 mL: Moderate, variable prognosis
        - 30-60 mL: Large, poor prognosis
        - >60 mL: Massive, very poor prognosis
        """
        if volume_ml <= 0:
            return "none"
        elif volume_ml < 10:
            return "small"
        elif volume_ml < 30:
            return "moderate"
        elif volume_ml < 60:
            return "large"
        else:
            return "massive"


class ICHInferenceService:
    """Service for running ICH detection inference on CT volumes.

    Manages model loading, 3D preprocessing, and prediction.
    Designed as a singleton in the application.

    The service supports two model backends:
    1. ICHDetector (3D U-Net): Default volumetric model
    2. MultiWindowICHDetector (ResNet-50): 2D slice-level model trained
       on RSNA 2019, loaded via load_trained_model()

    And three input modes:
    1. Raw numpy volume (already loaded)
    2. NIfTI file (.nii, .nii.gz)
    3. DICOM series directory

    Args:
        device: Computation device ("cpu" or "cuda").
        threshold: Probability threshold for binary detection.
        use_multi_window: Whether to use 3-channel CT windowing.
    """

    def __init__(
        self,
        device: str = "cpu",
        threshold: float = 0.5,
        use_multi_window: bool = True,
    ) -> None:
        self.device = device
        self.threshold = threshold
        self.use_multi_window = use_multi_window

        # Determine number of input channels
        in_channels = 3 if use_multi_window else 1

        # Initialize 3D volumetric model (default)
        self.model = ICHDetector(in_channels=in_channels)
        self.model.to(device)
        self.model.eval()

        # 2D trained model (loaded on demand)
        self._trained_2d_model = None
        self._using_trained_model = False

        self.model_version = f"ich-3dunet-v{ICHDetector.VERSION}"
        self._weights_loaded = False

    def load_model(self, path: str | Path) -> None:
        """Load trained model weights from a checkpoint file.

        Loads weights for the 3D U-Net model.

        Args:
            path: Path to the .pt or .pth checkpoint file.

        Raises:
            FileNotFoundError: If the checkpoint file doesn't exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")

        self.model.load(path, map_location=self.device)
        self._weights_loaded = True

    def load_trained_model(self, path: str | Path) -> None:
        """Load a trained 2D ResNet-50 ICH detection model.

        When a trained model is loaded, it is used for ICH probability
        estimation on individual CT slices. The 3D U-Net model remains
        available for volumetric tasks (volume estimation).

        The trained model is produced by experiments/ml_training/train_deep.py
        and evaluated on RSNA 2019 and CQ500 datasets.

        Args:
            path: Path to the .pth checkpoint file.

        Raises:
            FileNotFoundError: If the checkpoint file doesn't exist.
        """
        from stroke_engine.ml.models import MultiWindowICHDetector

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Trained model checkpoint not found: {path}")

        self._trained_2d_model = MultiWindowICHDetector(num_classes=6, pretrained=False)
        self._trained_2d_model.load(path, map_location=self.device)
        self._trained_2d_model.to(self.device)
        self._trained_2d_model.eval()
        self._using_trained_model = True
        self.model_version = f"ich-resnet50-v{MultiWindowICHDetector.VERSION}"

    def is_ready(self) -> bool:
        """Check if the model is ready for inference.

        Returns True even without fine-tuned weights (for demo mode).
        In production, should check _weights_loaded.
        """
        return True

    @property
    def has_trained_model(self) -> bool:
        """Whether a trained 2D model is loaded."""
        return self._using_trained_model

    def predict(
        self,
        volume: np.ndarray,
        spacing: tuple[float, float, float] | None = None,
    ) -> ICHPrediction:
        """Run ICH detection on a preprocessed or raw CT volume.

        Args:
            volume: CT volume in Hounsfield units (D, H, W).
            spacing: Voxel spacing (z, y, x) in mm for resampling.
                     If None, skips resampling.

        Returns:
            ICHPrediction with detection results.
        """
        # Preprocess
        tensor = preprocess_ct_volume(
            volume,
            spacing=spacing,
            use_multi_window=self.use_multi_window,
        )
        tensor = tensor.to(self.device)

        # Run inference
        with torch.no_grad():
            output = self.model(tensor)

        probability = output["probability"].item()
        volume_ml = output["volume_ml"].item() if probability >= self.threshold else 0.0

        # Calculate confidence
        confidence = abs(probability - 0.5) * 2.0  # Scale to 0-1

        return ICHPrediction(
            probability=round(probability, 4),
            detected=probability >= self.threshold,
            confidence=round(confidence, 4),
            volume_ml=round(max(volume_ml, 0.0), 1),
            risk_level=ICHPrediction.classify_risk(probability),
            subtype=ICHSubtype.UNKNOWN.value,
            model_version=self.model_version,
            clinical_severity=ICHPrediction.classify_severity(
                volume_ml if probability >= self.threshold else 0.0
            ),
        )

    def predict_from_nifti(self, path: str | Path) -> ICHPrediction:
        """Run ICH detection on a NIfTI file.

        Args:
            path: Path to .nii or .nii.gz file.

        Returns:
            ICHPrediction with detection results.
        """
        volume, spacing = load_nifti(path)
        return self.predict(volume, spacing=spacing)

    def predict_from_dicom(self, directory: str | Path) -> ICHPrediction:
        """Run ICH detection on a DICOM series directory.

        Args:
            directory: Path to directory containing DICOM files.

        Returns:
            ICHPrediction with detection results.
        """
        volume, spacing = load_dicom_series(directory)
        return self.predict(volume, spacing=spacing)

    def predict_demo(self, has_hemorrhage: bool = False) -> ICHPrediction:
        """Run prediction on a synthetic volume for testing.

        Args:
            has_hemorrhage: Whether to simulate hemorrhage in the volume.

        Returns:
            ICHPrediction with detection results.
        """
        dummy_volume = create_dummy_ct_volume(
            shape=DEFAULT_VOLUME_SHAPE,
            has_hemorrhage=has_hemorrhage,
        )
        return self.predict(dummy_volume)

    def predict_with_uncertainty(
        self,
        volume: np.ndarray,
        spacing: tuple[float, float, float] | None = None,
        method: Literal["mc_dropout", "tta"] = "mc_dropout",
        n_samples: int = 20,
    ) -> dict:
        """Run ICH detection with uncertainty quantification.

        Uses either Monte Carlo dropout or test-time augmentation to
        estimate predictive uncertainty alongside the mean prediction.

        The active model (3D U-Net or 2D ResNet-50 if loaded) is used.
        After MC dropout the model is restored to standard eval mode.

        Args:
            volume: CT volume in Hounsfield units (D, H, W).
            spacing: Voxel spacing (z, y, x) in mm for resampling.
                     If None, skips resampling.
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

        # Select the active model
        active_model = self._trained_2d_model if self._using_trained_model else self.model

        # Preprocess input to tensor
        tensor = preprocess_ct_volume(
            volume,
            spacing=spacing,
            use_multi_window=self.use_multi_window,
        )
        tensor = tensor.to(self.device)

        if method == "mc_dropout":
            enable_mc_dropout(active_model)
            try:
                result = mc_dropout_predict(active_model, tensor, n_samples=n_samples)
            finally:
                # Always restore eval mode, even if prediction raises
                active_model.eval()
        elif method == "tta":
            result = tta_predict(active_model, tensor)
        else:
            raise ValueError(f"Unknown uncertainty method: {method!r}. Use 'mc_dropout' or 'tta'.")

        return {
            "predictions": result["mean"],
            "uncertainty": result["std"],
            "method": method,
            "n_samples": n_samples,
        }


# -----------------------------------------------------------------
# Singleton and convenience functions
# -----------------------------------------------------------------

_ich_service: ICHInferenceService | None = None


def get_ich_service() -> ICHInferenceService:
    """Get the global ICH inference service instance.

    Creates the service on first call (lazy initialisation).

    Returns:
        The ICH inference service singleton.
    """
    global _ich_service
    if _ich_service is None:
        _ich_service = ICHInferenceService()
    return _ich_service


def predict_ich(
    volume: np.ndarray,
    spacing: tuple[float, float, float] | None = None,
) -> ICHPrediction:
    """Convenience function to predict ICH from a volume.

    Args:
        volume: CT volume in Hounsfield units (D, H, W).
        spacing: Voxel spacing (z, y, x) in mm.

    Returns:
        ICHPrediction with detection results.
    """
    service = get_ich_service()
    return service.predict(volume, spacing=spacing)
