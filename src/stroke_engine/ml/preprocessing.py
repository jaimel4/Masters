"""
Image preprocessing utilities for CT scan analysis.

Handles loading and preparing CT images for the ML model.
"""

from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

# Standard preprocessing for ResNet models
# ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# CT windowing parameters for brain
# These values enhance brain tissue visibility
CT_BRAIN_WINDOW_CENTER = 40  # Hounsfield units
CT_BRAIN_WINDOW_WIDTH = 80  # Hounsfield units


def get_inference_transform() -> transforms.Compose:
    """
    Get the standard transform for inference.

    Returns:
        Transform pipeline for preprocessing images
    """
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_training_transform() -> transforms.Compose:
    """
    Get transform with augmentation for training.

    Includes random flips and rotations for data augmentation.

    Returns:
        Transform pipeline for training
    """
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def apply_ct_window(
    image: np.ndarray,
    window_center: int = CT_BRAIN_WINDOW_CENTER,
    window_width: int = CT_BRAIN_WINDOW_WIDTH,
) -> np.ndarray:
    """
    Apply CT windowing to enhance brain tissue visibility.

    CT images are stored in Hounsfield units (HU). Different tissues
    have different HU values. Windowing maps a range of HU values
    to the display range (0-255) to enhance specific tissues.

    Brain window: center=40, width=80 (shows gray/white matter)
    Stroke window: center=32, width=8 (highlights acute ischemia)
    Bone window: center=400, width=2000 (shows skull)

    Args:
        image: CT image in Hounsfield units
        window_center: Center of the window in HU
        window_width: Width of the window in HU

    Returns:
        Windowed image normalized to 0-255
    """
    min_value = window_center - window_width // 2
    max_value = window_center + window_width // 2

    # Clip values to window range
    windowed = np.clip(image, min_value, max_value)

    # Normalize to 0-255
    windowed = ((windowed - min_value) / (max_value - min_value) * 255).astype(np.uint8)

    return windowed


def preprocess_ct_image(
    image: np.ndarray,
    apply_window: bool = True,
    window_center: int = CT_BRAIN_WINDOW_CENTER,
    window_width: int = CT_BRAIN_WINDOW_WIDTH,
) -> torch.Tensor:
    """
    Preprocess a CT image for model inference.

    Args:
        image: CT image as numpy array (can be grayscale or RGB)
        apply_window: Whether to apply CT windowing
        window_center: CT window center in HU
        window_width: CT window width in HU

    Returns:
        Preprocessed tensor ready for model input (1, 3, 224, 224)
    """
    # Apply CT windowing if needed
    if apply_window and image.dtype != np.uint8:
        image = apply_ct_window(image, window_center, window_width)

    # Convert grayscale to RGB (model expects 3 channels)
    if len(image.shape) == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)

    # Ensure uint8
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8) if image.max() <= 1 else image.astype(np.uint8)

    # Apply transforms
    transform = get_inference_transform()
    tensor = transform(image)

    # Add batch dimension
    return tensor.unsqueeze(0)


def load_image_from_file(path: str | Path) -> np.ndarray:
    """
    Load an image from file.

    Supports common image formats (PNG, JPEG, etc.)
    For DICOM files, use load_dicom_image instead.

    Args:
        path: Path to the image file

    Returns:
        Image as numpy array
    """
    from PIL import Image

    img = Image.open(path)
    return np.array(img)


def create_dummy_ct_image(
    size: tuple[int, int] = (512, 512),
    has_lvo: bool = False,
) -> np.ndarray:
    """
    Create a dummy CT image for testing.

    This is for development/testing only - not real medical data.

    Args:
        size: Image dimensions
        has_lvo: Whether to add a simulated LVO marker

    Returns:
        Dummy CT-like image as numpy array
    """
    # Create base brain-like image with some noise
    image = np.random.normal(40, 10, size).astype(np.float32)

    # Add circular brain region
    center = (size[0] // 2, size[1] // 2)
    radius = min(size) // 3
    y, x = np.ogrid[: size[0], : size[1]]
    mask = (x - center[1]) ** 2 + (y - center[0]) ** 2 <= radius**2
    image[mask] += 20

    if has_lvo:
        # Add a dark region simulating ischemia
        lvo_center = (center[0] + radius // 2, center[1] + radius // 3)
        lvo_radius = radius // 4
        lvo_mask = (x - lvo_center[1]) ** 2 + (y - lvo_center[0]) ** 2 <= lvo_radius**2
        image[lvo_mask] -= 30

    return image
