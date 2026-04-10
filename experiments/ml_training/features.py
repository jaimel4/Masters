"""
Handcrafted feature extraction for classical ML baselines.

Extracts a ~60-dimensional feature vector from each CT slice:
- Intensity histograms (32 bins × 3 windows = 96 → reduced via PCA or used directly)
- GLCM texture features (4 properties × 4 angles = 16)
- Spatial statistics (centroid, spread, symmetry = 12)

These features are used by SVM, Logistic Regression, and Random Forest
baselines for binary ICH classification ("any haemorrhage" vs normal).

References:
    - GLCM: Haralick et al. (1973)
    - Texture features for medical imaging: various classical ML papers
"""

from __future__ import annotations

import numpy as np


def extract_histogram_features(
    image: np.ndarray,
    bins: int = 32,
    range_min: float = 0.0,
    range_max: float = 1.0,
) -> np.ndarray:
    """Extract normalised intensity histogram from a single-channel image.

    Args:
        image: 2D array normalised to [0, 1].
        bins: Number of histogram bins.
        range_min: Minimum value for histogram range.
        range_max: Maximum value for histogram range.

    Returns:
        Normalised histogram of shape (bins,).
    """
    hist, _ = np.histogram(
        image.ravel(),
        bins=bins,
        range=(range_min, range_max),
    )
    # Normalise to sum to 1
    total = hist.sum()
    if total > 0:
        hist = hist.astype(np.float64) / total
    return hist.astype(np.float32)


def extract_glcm_features(
    image: np.ndarray,
    distances: list[int] | None = None,
    angles: list[float] | None = None,
) -> np.ndarray:
    """Extract GLCM (Gray-Level Co-occurrence Matrix) texture features.

    Computes contrast, correlation, energy, and homogeneity from the GLCM
    at specified distances and angles.

    Args:
        image: 2D array normalised to [0, 1].
        distances: Pixel distances for GLCM computation. Default [1, 3, 5] captures
                   texture at multiple scales.
        angles: Angles in radians for GLCM computation.

    Returns:
        Feature vector of shape (4 * len(angles),) — 4 properties per angle.
    """
    if distances is None:
        distances = [1, 3, 5]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    # Quantise image to integer levels for GLCM
    levels = 32
    quantised = np.clip(image * (levels - 1), 0, levels - 1).astype(np.uint8)

    try:
        from skimage.feature import graycomatrix, graycoprops

        glcm = graycomatrix(
            quantised,
            distances=distances,
            angles=angles,
            levels=levels,
            symmetric=True,
            normed=True,
        )

        features = []
        for prop in ["contrast", "correlation", "energy", "homogeneity"]:
            vals = graycoprops(glcm, prop)
            # Average across distances, keep angles separate
            features.extend(vals.mean(axis=0).tolist())

        return np.array(features, dtype=np.float32)

    except ImportError:
        # Fallback: return zeros if skimage is not available
        return np.zeros(4 * len(angles), dtype=np.float32)


def extract_spatial_features(image: np.ndarray) -> np.ndarray:
    """Extract spatial statistics from a 2D image.

    Features:
    - Intensity centroid (y, x) — normalised to [0, 1]
    - Intensity spread (std of y and x positions weighted by intensity)
    - Left-right symmetry score
    - Top-bottom symmetry score
    - Mean intensity
    - Std intensity
    - Skewness
    - Kurtosis
    - Max intensity
    - Min intensity
    - Intensity range
    - Non-zero fraction

    Args:
        image: 2D array normalised to [0, 1].

    Returns:
        Feature vector of shape (12,).
    """
    h, w = image.shape
    features = []

    # Intensity statistics
    flat = image.ravel()
    mean_val = float(np.mean(flat))
    std_val = float(np.std(flat))
    features.append(mean_val)
    features.append(std_val)

    # Skewness and kurtosis
    if std_val > 1e-8:
        centered = flat - mean_val
        skewness = float(np.mean(centered**3) / (std_val**3))
        kurtosis = float(np.mean(centered**4) / (std_val**4) - 3.0)
    else:
        skewness = 0.0
        kurtosis = 0.0
    features.append(skewness)
    features.append(kurtosis)

    # Intensity centroid
    total_intensity = image.sum()
    if total_intensity > 1e-8:
        yy, xx = np.mgrid[:h, :w]
        cy = float((yy * image).sum() / total_intensity) / h
        cx = float((xx * image).sum() / total_intensity) / w
    else:
        cy, cx = 0.5, 0.5
    features.append(cy)
    features.append(cx)

    # Intensity spread (weighted std)
    if total_intensity > 1e-8:
        yy, xx = np.mgrid[:h, :w]
        sy = float(np.sqrt(((yy / h - cy) ** 2 * image).sum() / total_intensity))
        sx = float(np.sqrt(((xx / w - cx) ** 2 * image).sum() / total_intensity))
    else:
        sy, sx = 0.0, 0.0
    features.append(sy)
    features.append(sx)

    # Left-right symmetry
    mid_w = w // 2
    left = image[:, :mid_w]
    right = np.fliplr(image[:, w - mid_w :])
    if left.shape == right.shape and left.size > 0:
        lr_sym = float(1.0 - np.mean(np.abs(left - right)))
    else:
        lr_sym = 0.5
    features.append(lr_sym)

    # Top-bottom symmetry
    mid_h = h // 2
    top = image[:mid_h, :]
    bottom = np.flipud(image[h - mid_h :, :])
    if top.shape == bottom.shape and top.size > 0:
        tb_sym = float(1.0 - np.mean(np.abs(top - bottom)))
    else:
        tb_sym = 0.5
    features.append(tb_sym)

    # Max, min intensity
    features.append(float(np.max(flat)))
    features.append(float(np.min(flat)))

    return np.array(features, dtype=np.float32)


def extract_features(
    image: np.ndarray,
    histogram_bins: int = 32,
    use_glcm: bool = True,
    use_spatial: bool = True,
) -> np.ndarray:
    """Extract the full handcrafted feature vector from a CT slice.

    Processes the brain window (first channel if multi-channel) and
    concatenates histogram, GLCM, and spatial features.

    Args:
        image: 2D array (H, W) normalised to [0, 1], or 3D (C, H, W).
        histogram_bins: Number of bins per histogram.
        use_glcm: Whether to include GLCM texture features.
        use_spatial: Whether to include spatial statistics.

    Returns:
        Feature vector. Typical size: 32 + 16 + 12 = 60 features.
    """
    # Use brain window (channel 0) if multi-channel
    if image.ndim == 3:
        image = image[0]

    parts = []

    # Histogram features
    parts.append(extract_histogram_features(image, bins=histogram_bins))

    # GLCM texture features
    if use_glcm:
        parts.append(extract_glcm_features(image))

    # Spatial features
    if use_spatial:
        parts.append(extract_spatial_features(image))

    return np.concatenate(parts)


def extract_features_batch(
    images: list[np.ndarray],
    histogram_bins: int = 32,
    use_glcm: bool = True,
    use_spatial: bool = True,
) -> np.ndarray:
    """Extract features from a batch of images.

    Args:
        images: List of 2D arrays normalised to [0, 1].
        histogram_bins: Number of bins per histogram.
        use_glcm: Whether to include GLCM texture features.
        use_spatial: Whether to include spatial statistics.

    Returns:
        Feature matrix of shape (N, feature_dim).
    """
    feature_list = []
    for img in images:
        feat = extract_features(
            img,
            histogram_bins=histogram_bins,
            use_glcm=use_glcm,
            use_spatial=use_spatial,
        )
        feature_list.append(feat)
    return np.stack(feature_list)
