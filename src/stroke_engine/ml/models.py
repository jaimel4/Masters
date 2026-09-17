"""
ML models for stroke detection.

This module contains:
- LVO (Large Vessel Occlusion) detector using ResNet-18/50 transfer learning
- MultiWindowICHDetector: 2D slice-level ICH classification using ResNet-50
  with multi-window CT input (brain/subdural/bone as RGB channels)

The MultiWindowICHDetector bridges the training pipeline
(experiments/ml_training/) with the production inference service
(ich_inference.py). When trained weights are available, the ICH inference
service loads this model; otherwise it falls back to the existing 3D U-Net.

References:
    - He et al. (2016): Deep Residual Learning, CVPR
    - Chilamkurthy et al. (2018): multi-window CT channel stacking, Lancet
"""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


class LVODetector(nn.Module):
    """
    Large Vessel Occlusion detector using transfer learning.

    Uses a pre-trained ResNet18 backbone with a custom classification head.
    ResNet18 is chosen for:
    - Good balance of accuracy and speed
    - Well-suited for medical imaging transfer learning
    - Small enough to run on CPU for inference

    Input: 3-channel image (224x224)
    Output: Probability of LVO (0-1)
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.5):
        """
        Initialize the LVO detector.

        Args:
            pretrained: Whether to use ImageNet pre-trained weights
            dropout: Dropout rate for regularization
        """
        super().__init__()

        # Load pre-trained ResNet18 backbone
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        # Get the number of features from the backbone
        num_features = self.backbone.fc.in_features

        # Replace the final classification layer
        # Original: 1000 classes (ImageNet) -> New: 1 class (LVO probability)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, 1),
            nn.Sigmoid(),  # Output probability 0-1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, 3, 224, 224)

        Returns:
            Tensor of shape (batch, 1) with LVO probabilities
        """
        return self.backbone(x)

    def predict(self, x: torch.Tensor) -> float:
        """
        Make a prediction for a single image.

        Args:
            x: Input tensor of shape (1, 3, 224, 224) or (3, 224, 224)

        Returns:
            LVO probability as a float
        """
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            output = self.forward(x)
            return output.item()

    def save(self, path: str | Path) -> None:
        """Save model weights to file."""
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        """Load model weights from file."""
        self.load_state_dict(torch.load(path, map_location=map_location))


class LVODetectorLarge(nn.Module):
    """
    Larger LVO detector using ResNet50 for higher accuracy.

    Use this when accuracy is more important than speed.
    Requires more computational resources.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.5):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)

        num_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def predict(self, x: torch.Tensor) -> float:
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            output = self.forward(x)
            return output.item()

    def save(self, path: str | Path) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        self.load_state_dict(torch.load(path, map_location=map_location))


class MultiWindowICHDetector(nn.Module):
    """2D slice-level ICH detector using ResNet-50 with multi-window CT input.

    Trained on the RSNA 2019 Intracranial Hemorrhage Detection dataset.
    Input: 3-channel image where each channel is a different CT window
    (brain W:80/L:40, subdural W:200/L:80, bone W:2800/L:600), following
    the window-stacking approach of Chilamkurthy et al. (2018).

    When used for inference via ICHInferenceService, the model provides:
    - ICH probability (sigmoid of the "any" logit)
    - Per-subtype probabilities (5 subtypes)

    This model is loaded from trained weights produced by
    experiments/ml_training/train_deep.py.

    Args:
        num_classes: Number of output classes (default 6: 5 subtypes + any).
        pretrained: Whether to use ImageNet pre-trained weights for init.
        dropout: Dropout rate before the classification head.
    """

    VERSION = "1.0"

    # Subtype label order matching RSNA 2019 convention
    LABEL_NAMES = [
        "epidural",
        "intraparenchymal",
        "intraventricular",
        "subarachnoid",
        "subdural",
        "any",
    ]

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)

        num_features = self.backbone.fc.in_features  # 2048

        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits.

        Args:
            x: Input tensor of shape (batch, 3, 224, 224).

        Returns:
            Logits tensor of shape (batch, num_classes).
        """
        return self.backbone(x)

    def predict(self, x: torch.Tensor) -> dict[str, float]:
        """Predict ICH probabilities for a single image.

        Args:
            x: Input tensor of shape (3, 224, 224) or (1, 3, 224, 224).

        Returns:
            Dict mapping label name to probability.
        """
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            logits = self.forward(x)
            probs = torch.sigmoid(logits).squeeze(0)

        result = {}
        for i, name in enumerate(self.LABEL_NAMES):
            if i < probs.shape[0]:
                result[name] = round(probs[i].item(), 4)
        return result

    def predict_any_probability(self, x: torch.Tensor) -> float:
        """Predict the probability of any haemorrhage.

        Convenience method for integration with ICHInferenceService.

        Args:
            x: Input tensor of shape (3, 224, 224) or (1, 3, 224, 224).

        Returns:
            Probability of any ICH as a float.
        """
        preds = self.predict(x)
        return preds.get("any", 0.0)

    def save(self, path: str | Path) -> None:
        """Save model weights to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        """Load model weights from file."""
        self.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))
