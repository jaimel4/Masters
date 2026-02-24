"""
Deep learning model for ICH detection: MultiWindowResNet50.

Implements a ResNet-50 with multi-window CT input (Kuo et al. 2019) for
6-class multi-label slice-level ICH classification on the RSNA 2019 dataset.

Architecture:
    - Backbone: ResNet-50 pretrained on ImageNet (He et al. 2016)
    - Input: 3-channel image (brain/subdural/bone windows as RGB)
    - Head: Linear(2048, 6) with sigmoid for multi-label output
    - Labels: epidural, intraparenchymal, intraventricular, subarachnoid,
              subdural, any

The architecture directly reuses the LVODetector pattern from
src/stroke_engine/ml/models.py, adapted for multi-label ICH classification.

References:
    - He et al. (2016): Deep Residual Learning, CVPR
    - Kuo et al. (2019): Multi-window CT technique, Radiology
    - Flanders et al. (2020): RSNA 2019 dataset paper
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

# Label names matching RSNA 2019 convention
ICH_LABEL_NAMES = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]


class MultiWindowResNet50(nn.Module):
    """ResNet-50 for multi-label ICH detection with multi-window CT input.

    Uses a pretrained ImageNet ResNet-50 backbone. The 3-channel input
    corresponds to 3 CT windows (brain, subdural, bone) stacked as RGB,
    following the technique from Kuo et al. (2019).

    The final FC layer is replaced with:
        Dropout → Linear(2048, num_classes)

    No sigmoid is applied in forward() — use BCEWithLogitsLoss for training.
    For inference, apply sigmoid to the output.

    Args:
        num_classes: Number of output classes (default 6 for RSNA).
        pretrained: Whether to use ImageNet pre-trained weights.
        dropout: Dropout rate before the classification head.
    """

    VERSION = "1.0"

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        # Load pretrained ResNet-50 backbone
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)

        # Get feature dimension from backbone
        num_features = self.backbone.fc.in_features  # 2048

        # Replace final FC with multi-label classification head
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes),
            # No sigmoid — use BCEWithLogitsLoss
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, 3, 224, 224).

        Returns:
            Logits tensor of shape (batch, num_classes).
        """
        return self.backbone(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Make predictions with sigmoid activation.

        Args:
            x: Input tensor of shape (batch, 3, 224, 224) or (3, 224, 224).

        Returns:
            Probabilities tensor of shape (batch, num_classes).
        """
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            logits = self.forward(x)
            return torch.sigmoid(logits)

    def predict_binary(self, x: torch.Tensor) -> float:
        """Predict the 'any haemorrhage' probability for a single image.

        Args:
            x: Input tensor of shape (3, 224, 224) or (1, 3, 224, 224).

        Returns:
            Probability of any haemorrhage as a float.
        """
        probs = self.predict(x)
        # "any" is the last label (index 5)
        return probs[0, -1].item()

    def save(self, path: str | Path) -> None:
        """Save model weights to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        """Load model weights from file."""
        self.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))

    def get_grad_cam_target_layer(self) -> nn.Module:
        """Return the target layer for Grad-CAM visualization.

        Returns the last convolutional block (layer4) of the ResNet-50.
        """
        return self.backbone.layer4


def get_device(prefer: str = "mps") -> torch.device:
    """Get the best available compute device.

    Priority: MPS (Apple Silicon) → CUDA → CPU.

    Args:
        prefer: Preferred device ("mps", "cuda", or "cpu").

    Returns:
        torch.device for computation.
    """
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if (
        prefer == "cuda" or (prefer == "mps" and not torch.backends.mps.is_available())
    ) and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
