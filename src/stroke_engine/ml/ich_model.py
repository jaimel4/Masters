"""
ICH (Intracerebral Hemorrhage) detection model.

Implements a 3D U-Net encoder architecture inspired by DeepBleed
(Sharrock et al., 2020) for hemorrhage detection and volume estimation
from non-contrast CT (NCCT) brain volumes.

Architecture overview:
    - 3D convolutional encoder path (contracting) extracts spatial features
    - Global average pooling produces a fixed-size feature vector
    - Classification head outputs ICH probability
    - Optional segmentation decoder for hemorrhage localisation

The model is designed for inference-only integration with pre-trained
weights. No training code is included (thesis scope: integration, not
training).

Evidence basis:
    - DeepBleed: Sharrock et al. (2020), DSC 0.84 on NCCT
    - Cao et al. (2023): 3D U-Net ICH validation
    - MONAI: Used as reference for 3D medical imaging patterns
"""

from pathlib import Path

import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    """3D convolutional block with batch normalisation and ReLU.

    Standard building block for 3D U-Net encoder. Each block consists of
    two 3x3x3 convolutions, each followed by batch normalisation and ReLU.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the convolutional block."""
        return self.block(x)


class ICHDetector(nn.Module):
    """3D U-Net encoder for ICH detection from NCCT volumes.

    Uses the contracting path of a 3D U-Net to extract volumetric features,
    followed by global average pooling and a classification head. This
    architecture mirrors DeepBleed's encoder but is simplified for
    binary classification (ICH present/absent) with volume estimation.

    Input: 3D volume tensor of shape (batch, 1, D, H, W)
        - D: depth (number of slices), typically 32-64
        - H: height, typically 128-256
        - W: width, typically 128-256

    Output: Dictionary with:
        - 'probability': ICH probability (0-1)
        - 'volume_ml': Estimated hemorrhage volume in mL (if segmentation enabled)

    Args:
        in_channels: Number of input channels (1 for NCCT).
        base_features: Number of features in the first encoder level.
        num_levels: Number of encoder levels (depth of the U-Net encoder).
        dropout: Dropout rate for the classification head.
    """

    VERSION = "0.1.0"

    def __init__(
        self,
        in_channels: int = 1,
        base_features: int = 32,
        num_levels: int = 4,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.base_features = base_features
        self.num_levels = num_levels

        # Build encoder path
        encoder_layers: list[nn.Module] = []
        pool_layers: list[nn.Module] = []

        channels = in_channels
        for level in range(num_levels):
            out_ch = base_features * (2**level)
            encoder_layers.append(ConvBlock3D(channels, out_ch))
            if level < num_levels - 1:
                pool_layers.append(nn.MaxPool3d(kernel_size=2, stride=2))
            channels = out_ch

        self.encoders = nn.ModuleList(encoder_layers)
        self.pools = nn.ModuleList(pool_layers)

        # Bottleneck features
        bottleneck_features = base_features * (2 ** (num_levels - 1))

        # Classification head (global average pooling → FC layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),  # Global average pooling → (B, C, 1, 1, 1)
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

        # Volume estimation head (regression)
        self.volume_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(bottleneck_features, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.ReLU(),  # Volume is always positive
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass through the encoder and classification heads.

        Args:
            x: Input volume tensor (batch, 1, D, H, W).

        Returns:
            Dictionary with 'probability' and 'volume_ml' tensors.
        """
        # Encoder path
        for level in range(self.num_levels):
            x = self.encoders[level](x)
            if level < self.num_levels - 1:
                x = self.pools[level](x)

        # Classification
        probability = self.classifier(x)

        # Volume estimation
        volume_ml = self.volume_head(x)

        return {
            "probability": probability.squeeze(-1),
            "volume_ml": volume_ml.squeeze(-1),
        }

    def predict(self, x: torch.Tensor) -> dict[str, float]:
        """Make a prediction for a single volume.

        Args:
            x: Input tensor (1, 1, D, H, W) or (1, D, H, W).

        Returns:
            Dictionary with 'probability' and 'volume_ml' as floats.
        """
        self.eval()
        with torch.no_grad():
            if x.dim() == 4:
                x = x.unsqueeze(0)  # Add batch dimension
            output = self.forward(x)
            return {
                "probability": output["probability"].item(),
                "volume_ml": output["volume_ml"].item(),
            }

    def save(self, path: str | Path) -> None:
        """Save model weights and metadata."""
        torch.save(
            {
                "state_dict": self.state_dict(),
                "version": self.VERSION,
                "in_channels": self.in_channels,
                "base_features": self.base_features,
                "num_levels": self.num_levels,
            },
            path,
        )

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        """Load model weights from a checkpoint.

        Supports both full checkpoints (with metadata) and plain state_dicts.

        Args:
            path: Path to the checkpoint file.
            map_location: Device to load the model onto.
        """
        checkpoint = torch.load(path, map_location=map_location)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            self.load_state_dict(checkpoint["state_dict"])
        else:
            self.load_state_dict(checkpoint)

    @classmethod
    def from_pretrained(cls, path: str | Path, map_location: str = "cpu") -> "ICHDetector":
        """Load a pre-trained ICH detector from a checkpoint file.

        Args:
            path: Path to the checkpoint.
            map_location: Device to map the model to.

        Returns:
            Loaded ICHDetector instance.
        """
        checkpoint = torch.load(path, map_location=map_location)
        if isinstance(checkpoint, dict) and "in_channels" in checkpoint:
            model = cls(
                in_channels=checkpoint.get("in_channels", 1),
                base_features=checkpoint.get("base_features", 32),
                num_levels=checkpoint.get("num_levels", 4),
            )
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model = cls()
            state = checkpoint if not isinstance(checkpoint, dict) else checkpoint
            model.load_state_dict(state)

        model.eval()
        return model
