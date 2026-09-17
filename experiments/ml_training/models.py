"""
Deep learning models for ICH detection: ResNet-50, EfficientNet-B3/B4, DenseNet-121, Ensemble.

Implements CNN architectures with multi-window CT input (Chilamkurthy et al. 2018) for
6-class multi-label slice-level ICH classification on the RSNA 2019 dataset.

Architectures:
    - MultiWindowResNet50: ResNet-50 pretrained on ImageNet (He et al. 2016)
    - MultiWindowEfficientNetB3: EfficientNet-B3 (Tan & Le 2019)
    - MultiWindowEfficientNetB4: EfficientNet-B4 (Tan & Le 2019)
    - MultiWindowDenseNet121: DenseNet-121 (Huang et al. 2017)
    - EnsembleModel: Weighted average of multiple architectures

All models share:
    - Input: 3-channel image (brain/subdural/bone windows as RGB)
    - Head: Dropout → Linear(features, 6) with sigmoid for multi-label output
    - Labels: epidural, intraparenchymal, intraventricular, subarachnoid, subdural, any

References:
    - He et al. (2016): Deep Residual Learning, CVPR
    - Chilamkurthy et al. (2018): multi-window CT channel stacking, Lancet
    - Flanders et al. (2020): RSNA 2019 dataset paper
    - Tan & Le (2019): EfficientNet, ICML
    - Huang et al. (2017): Densely Connected CNNs, CVPR
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torchvision import models

if TYPE_CHECKING:
    pass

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
    following the window-stacking approach of Chilamkurthy et al. (2018).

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


class MultiWindowEfficientNetB3(nn.Module):
    """EfficientNet-B3 for multi-label ICH detection with multi-window CT input.

    Uses a pretrained ImageNet EfficientNet-B3 backbone. The 3-channel input
    corresponds to 3 CT windows (brain, subdural, bone) stacked as RGB.
    EfficientNet-B3 is smaller and faster than B4 while retaining strong
    accuracy, making it a practical comparator (Tan & Le 2019).

    The classifier head is replaced with:
        Dropout → Linear(1536, num_classes)

    No sigmoid is applied in forward() — use BCEWithLogitsLoss or FocalLoss for training.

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
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        weights = models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b3(weights=weights)

        # EfficientNet-B3 feature dimension: 1536
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            return torch.sigmoid(self.forward(x))

    def predict_binary(self, x: torch.Tensor) -> float:
        probs = self.predict(x)
        return probs[0, -1].item()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        self.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))

    def get_grad_cam_target_layer(self) -> nn.Module:
        """Return the last convolutional block for Grad-CAM."""
        return self.backbone.features[-1]


class MultiWindowEfficientNetB4(nn.Module):
    """EfficientNet-B4 for multi-label ICH detection with multi-window CT input.

    Uses a pretrained ImageNet EfficientNet-B4 backbone. The 3-channel input
    corresponds to 3 CT windows (brain, subdural, bone) stacked as RGB.
    EfficientNet-B4 provides a better accuracy/efficiency trade-off than
    ResNet-50 and may generalize better across CT scanners (Tan & Le 2019).

    The classifier head is replaced with:
        Dropout → Linear(1792, num_classes)

    No sigmoid is applied in forward() — use BCEWithLogitsLoss or FocalLoss for training.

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
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b4(weights=weights)

        # EfficientNet-B4 feature dimension: 1792
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            return torch.sigmoid(self.forward(x))

    def predict_binary(self, x: torch.Tensor) -> float:
        probs = self.predict(x)
        return probs[0, -1].item()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        self.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))

    def get_grad_cam_target_layer(self) -> nn.Module:
        """Return the last convolutional block for Grad-CAM."""
        return self.backbone.features[-1]


class MultiWindowDenseNet121(nn.Module):
    """DenseNet-121 for multi-label ICH detection with multi-window CT input.

    Uses a pretrained ImageNet DenseNet-121 backbone. DenseNet's dense
    connections improve gradient flow and feature reuse, which can aid
    generalisation across imaging domains (Huang et al. 2017).

    The classifier head is replaced with:
        Dropout → Linear(1024, num_classes)

    No sigmoid is applied in forward() — use BCEWithLogitsLoss or FocalLoss for training.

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

        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=weights)

        # DenseNet-121 feature dimension: 1024
        num_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            return torch.sigmoid(self.forward(x))

    def predict_binary(self, x: torch.Tensor) -> float:
        probs = self.predict(x)
        return probs[0, -1].item()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        self.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))

    def get_grad_cam_target_layer(self) -> nn.Module:
        """Return the second-to-last dense block for Grad-CAM."""
        return self.backbone.features.denseblock4


class EnsembleModel(nn.Module):
    """Weighted ensemble of multiple ICH detection models.

    Combines predictions from several architectures by computing a weighted
    average of their output logits before applying sigmoid. Ensemble methods
    consistently reduce variance and improve out-of-distribution generalisation
    (Lakshminarayanan et al. 2017), which is the primary strategy for improving
    CQ500 external validation performance.

    Models are weighted by their validation AUROC to give higher-performing
    architectures more influence.

    Args:
        model_dict: Dict mapping name → (model_instance, weight). If weights
                    are None, equal weighting is used.

    Example::

        ensemble = EnsembleModel({
            "resnet50": (resnet_model, 0.4),
            "efficientnet_b4": (effnet_model, 0.35),
            "densenet121": (dense_model, 0.25),
        })
        probs = ensemble.predict(x)
    """

    def __init__(self, model_dict: dict[str, tuple[nn.Module, float]]) -> None:
        super().__init__()
        names = list(model_dict.keys())
        module_list = [model_dict[k][0] for k in names]
        weights = [model_dict[k][1] for k in names]

        self._names = names
        self._weights = weights
        # Register sub-models so parameters are tracked
        self.models = nn.ModuleList(module_list)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Weighted average of logits across all sub-models."""
        total_weight = sum(self._weights)
        logit_sum = None
        for model, w in zip(self.models, self._weights, strict=False):
            logits = model(x) * (w / total_weight)
            logit_sum = logits if logit_sum is None else logit_sum + logits
        return logit_sum  # type: ignore[return-value]

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-class probabilities (sigmoid applied after averaging logits)."""
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            return torch.sigmoid(self.forward(x))

    def predict_binary(self, x: torch.Tensor) -> float:
        probs = self.predict(x)
        return probs[0, -1].item()

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_spec: dict[str, tuple[type, str | Path, float]],
        map_location: str = "cpu",
    ) -> EnsembleModel:
        """Load an ensemble from saved checkpoints.

        Args:
            checkpoint_spec: Dict mapping name → (ModelClass, checkpoint_path, weight).
            map_location: Device for loading ('cpu', 'cuda', 'mps').

        Returns:
            Loaded EnsembleModel.

        Example::

            ensemble = EnsembleModel.from_checkpoints({
                "resnet50": (MultiWindowResNet50, "checkpoints/best_resnet50.pth", 0.4),
                "efficientnet_b4": (MultiWindowEfficientNetB4, "checkpoints/best_effnet.pth", 0.35),
            })
        """
        model_dict = {}
        for name, (model_cls, ckpt_path, weight) in checkpoint_spec.items():
            m = model_cls()
            m.load(ckpt_path, map_location=map_location)
            m.eval()
            model_dict[name] = (m, weight)
        return cls(model_dict)


class IschemicStrokeResNet50(nn.Module):
    """ResNet-50 binary classifier for ischemic stroke detection from MRI.

    Input: 3-channel image constructed from DWI, ADC, and FLAIR (or derived
    channel) following the multi-window stacking approach of Chilamkurthy et al. (2018)
    adapted for MRI instead of CT.

    Ischemia is characterised by DWI hyperintensity and ADC hypointensity.
    The 3-channel pseudo-RGB input enables use of ImageNet-pretrained weights.

    Architecture:
        ResNet-50 backbone → Dropout → Linear(2048, 1)
        Single sigmoid output for binary classification.

    Labels:
        0 = no ischemic lesion
        1 = ischemic lesion present

    Args:
        pretrained: Whether to use ImageNet pre-trained weights.
        dropout: Dropout rate before the classification head.

    References:
        He et al. (2016): Deep Residual Learning, CVPR.
        Hernandez Petzsche et al. (2022): ISLES 2022, Scientific Data.
        Chilamkurthy et al. (2018): multi-window CT channel stacking, Lancet.
    """

    VERSION = "1.0"
    LABEL_NAMES = ["ischemic"]

    def __init__(
        self,
        pretrained: bool = True,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)

        num_features = self.backbone.fc.in_features  # 2048

        # Binary head: single output — no sigmoid (use BCEWithLogitsLoss)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 1),
        )

        self.num_classes = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, 3, H, W).

        Returns:
            Logits tensor of shape (batch, 1).
        """
        return self.backbone(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict ischemic stroke probability.

        Args:
            x: Input tensor of shape (3, H, W) or (batch, 3, H, W).

        Returns:
            Probability tensor of shape (batch, 1) in [0, 1].
        """
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            return torch.sigmoid(self.forward(x))

    def predict_binary(self, x: torch.Tensor) -> float:
        """Predict ischemic probability as a scalar float.

        Args:
            x: Input tensor of shape (3, H, W) or (1, 3, H, W).

        Returns:
            Probability of ischemic stroke as float in [0, 1].
        """
        return self.predict(x)[0, 0].item()

    def save(self, path: str | Path) -> None:
        """Save model weights."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        """Load model weights."""
        self.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))

    def get_grad_cam_target_layer(self) -> nn.Module:
        """Return layer4 of ResNet-50 for Grad-CAM visualization."""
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
