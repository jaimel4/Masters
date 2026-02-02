"""
ML models for stroke detection.

This module contains the LVO (Large Vessel Occlusion) detector model
using transfer learning from pre-trained ImageNet models.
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
