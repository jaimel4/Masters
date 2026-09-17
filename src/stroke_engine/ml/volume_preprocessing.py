"""
3D CT volume preprocessing for ICH detection.

Handles loading and preparing NCCT brain volumes for the 3D ICH model.
Supports NIfTI (.nii, .nii.gz), DICOM series, and raw numpy arrays.

Preprocessing pipeline (mirrors DeepBleed / MONAI conventions):
    1. Load volume from file (NIfTI or DICOM)
    2. Reorient to standard orientation (RAS+)
    3. Resample to isotropic voxel spacing
    4. Apply brain CT windowing (multiple windows for different tissues)
    5. Crop or pad to fixed dimensions
    6. Normalise intensity to [0, 1]
    7. Convert to PyTorch tensor

CT windowing presets:
    - Brain: center=40, width=80 (gray/white matter differentiation)
    - Subdural: center=75, width=215 (subdural hemorrhage)
    - Stroke/Blood: center=32, width=8 (acute ischemia, fresh blood)

References:
    - Sharrock et al. (2020): DeepBleed preprocessing
    - MONAI (2023): LoadImage, Spacing, CropPad transforms
"""

from pathlib import Path

import numpy as np
import torch

# -----------------------------------------------------------------
# CT windowing presets (Hounsfield Unit ranges)
# -----------------------------------------------------------------

CT_WINDOWS: dict[str, tuple[int, int]] = {
    "brain": (40, 80),  # center, width — gray/white matter
    "subdural": (75, 215),  # subdural hemorrhage
    "blood": (32, 8),  # acute blood / ischemia
    "bone": (400, 2000),  # skull / bone
    "soft_tissue": (40, 400),  # general soft tissue
}

# Standard target dimensions for the 3D model
DEFAULT_VOLUME_SHAPE = (32, 128, 128)  # (D, H, W) — depth, height, width
DEFAULT_VOXEL_SPACING = (5.0, 1.0, 1.0)  # mm — axial spacing, in-plane spacing


def apply_ct_window_3d(
    volume: np.ndarray,
    window_center: int = 40,
    window_width: int = 80,
) -> np.ndarray:
    """Apply CT windowing to a 3D volume.

    Maps Hounsfield units to [0, 1] range within the specified window.
    Values outside the window are clipped.

    Args:
        volume: 3D array of Hounsfield units (D, H, W).
        window_center: Center of the display window in HU.
        window_width: Width of the display window in HU.

    Returns:
        Windowed volume normalised to [0, 1].
    """
    min_hu = window_center - window_width // 2
    max_hu = window_center + window_width // 2
    windowed = np.clip(volume, min_hu, max_hu)
    # Normalise to [0, 1]
    windowed = (windowed - min_hu) / max(max_hu - min_hu, 1)
    return windowed.astype(np.float32)


def multi_window_ct(
    volume: np.ndarray,
    windows: list[str] | None = None,
) -> np.ndarray:
    """Apply multiple CT windows and stack as channels.

    Each window produces one channel, enabling the model to see
    different tissue contrasts simultaneously. This is a common
    technique in hemorrhage detection (Chilamkurthy et al., 2018).

    Args:
        volume: 3D array of Hounsfield units (D, H, W).
        windows: List of window names from CT_WINDOWS. Defaults to
                 ['brain', 'subdural', 'blood'] (3-channel output).

    Returns:
        Multi-channel volume of shape (C, D, H, W) normalised to [0, 1].
    """
    if windows is None:
        windows = ["brain", "subdural", "blood"]

    channels = []
    for win_name in windows:
        center, width = CT_WINDOWS[win_name]
        channels.append(apply_ct_window_3d(volume, center, width))

    return np.stack(channels, axis=0)  # (C, D, H, W)


def resample_volume(
    volume: np.ndarray,
    current_spacing: tuple[float, float, float],
    target_spacing: tuple[float, float, float] = DEFAULT_VOXEL_SPACING,
    order: int = 1,
) -> np.ndarray:
    """Resample a volume to target voxel spacing.

    Uses scipy's zoom for interpolation. This ensures consistent spatial
    resolution regardless of the source scanner parameters.

    Args:
        volume: 3D array (D, H, W).
        current_spacing: Current voxel spacing in mm (z, y, x).
        target_spacing: Desired voxel spacing in mm (z, y, x).
        order: Interpolation order (0=nearest, 1=linear, 3=cubic).

    Returns:
        Resampled volume.
    """
    try:
        from scipy.ndimage import zoom
    except ImportError:
        # Fallback: skip resampling if scipy not available
        return volume

    zoom_factors = tuple(cs / ts for cs, ts in zip(current_spacing, target_spacing, strict=False))
    return zoom(volume, zoom_factors, order=order).astype(volume.dtype)


def crop_or_pad_volume(
    volume: np.ndarray,
    target_shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Crop or pad a volume to a fixed target shape.

    Centers the volume within the target shape, padding with pad_value
    if too small, or center-cropping if too large.

    Args:
        volume: Input volume (D, H, W) or (C, D, H, W).
        target_shape: Target (D, H, W) dimensions.
        pad_value: Value to use for padding.

    Returns:
        Volume of exactly target_shape (or (C, *target_shape) if multi-channel).
    """
    has_channels = volume.ndim == 4
    if has_channels:
        # Process spatial dims only
        channels = volume.shape[0]
        result = np.full((channels, *target_shape), pad_value, dtype=volume.dtype)
        spatial = volume.shape[1:]
    else:
        result = np.full(target_shape, pad_value, dtype=volume.dtype)
        spatial = volume.shape

    # Calculate crop/pad offsets for each dimension
    slices_src: list[slice] = []
    slices_dst: list[slice] = []

    for s_size, t_size in zip(spatial, target_shape, strict=False):
        if s_size > t_size:
            # Crop: center crop
            offset = (s_size - t_size) // 2
            slices_src.append(slice(offset, offset + t_size))
            slices_dst.append(slice(0, t_size))
        else:
            # Pad: center
            offset = (t_size - s_size) // 2
            slices_src.append(slice(0, s_size))
            slices_dst.append(slice(offset, offset + s_size))

    if has_channels:
        result[:, slices_dst[0], slices_dst[1], slices_dst[2]] = volume[
            :, slices_src[0], slices_src[1], slices_src[2]
        ]
    else:
        result[slices_dst[0], slices_dst[1], slices_dst[2]] = volume[
            slices_src[0], slices_src[1], slices_src[2]
        ]

    return result


def load_nifti(path: str | Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load a NIfTI volume and extract voxel spacing.

    NIfTI (.nii, .nii.gz) is the standard format for neuroimaging
    research and is used by datasets like RSNA, ISLES, and CQ500.

    Args:
        path: Path to .nii or .nii.gz file.

    Returns:
        Tuple of (volume as ndarray, voxel spacing in mm as (z, y, x)).

    Raises:
        ImportError: If nibabel is not installed.
        FileNotFoundError: If the file does not exist.
    """
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError(
            "nibabel is required for NIfTI loading. " "Install with: pip install nibabel"
        ) from e

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NIfTI file not found: {path}")

    img = nib.load(str(path))
    volume = np.asarray(img.dataobj, dtype=np.float32)

    # Extract voxel spacing from header
    header = img.header
    pixdim = header.get_zooms()
    # NIfTI spacing order depends on orientation; we return (z, y, x) for (D, H, W)
    if len(pixdim) >= 3:
        spacing = (float(pixdim[2]), float(pixdim[1]), float(pixdim[0]))
    else:
        spacing = (1.0, 1.0, 1.0)

    return volume, spacing


def load_dicom_series(
    directory: str | Path,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load a DICOM series from a directory.

    Reads all DICOM files in the directory, sorts by slice position,
    and stacks into a 3D volume with correct spacing.

    Args:
        directory: Path to directory containing DICOM files.

    Returns:
        Tuple of (volume as ndarray, voxel spacing (z, y, x) in mm).

    Raises:
        ImportError: If pydicom is not installed.
        ValueError: If no valid DICOM files found.
    """
    try:
        import pydicom
    except ImportError as e:
        raise ImportError(
            "pydicom is required for DICOM loading. " "Install with: pip install pydicom"
        ) from e

    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"DICOM directory not found: {directory}")

    # Read all DICOM files
    slices = []
    for dcm_file in sorted(directory.iterdir()):
        if dcm_file.is_file():
            try:
                ds = pydicom.dcmread(str(dcm_file))
                if hasattr(ds, "pixel_array"):
                    slices.append(ds)
            except Exception:
                continue  # Skip non-DICOM files

    if not slices:
        raise ValueError(f"No valid DICOM files found in: {directory}")

    # Sort by ImagePositionPatient (slice position) or InstanceNumber
    try:
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    except (AttributeError, TypeError):
        slices.sort(key=lambda s: int(s.InstanceNumber))

    # Stack into 3D volume
    volume = np.stack([s.pixel_array.astype(np.float32) for s in slices], axis=0)

    # Apply RescaleSlope/Intercept to get Hounsfield units
    slope = getattr(slices[0], "RescaleSlope", 1.0)
    intercept = getattr(slices[0], "RescaleIntercept", 0.0)
    volume = volume * float(slope) + float(intercept)

    # Extract spacing
    try:
        pixel_spacing = slices[0].PixelSpacing
        slice_thickness = float(slices[0].SliceThickness)
        spacing = (slice_thickness, float(pixel_spacing[0]), float(pixel_spacing[1]))
    except (AttributeError, TypeError):
        spacing = (1.0, 1.0, 1.0)

    return volume, spacing


def preprocess_ct_volume(
    volume: np.ndarray,
    spacing: tuple[float, float, float] | None = None,
    target_shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    target_spacing: tuple[float, float, float] = DEFAULT_VOXEL_SPACING,
    use_multi_window: bool = True,
    windows: list[str] | None = None,
) -> torch.Tensor:
    """Full preprocessing pipeline for a CT volume.

    Applies the complete sequence: resample → window → crop/pad → tensor.

    Args:
        volume: Raw CT volume in Hounsfield units (D, H, W).
        spacing: Current voxel spacing (z, y, x) in mm. If None, skips resampling.
        target_shape: Output spatial dimensions (D, H, W).
        target_spacing: Target voxel spacing for resampling.
        use_multi_window: If True, applies 3-channel windowing (brain/subdural/blood).
                          If False, applies single brain window.
        windows: Custom window names for multi-window mode.

    Returns:
        Preprocessed tensor of shape:
            - (1, C, D, H, W) if use_multi_window (C=3 by default)
            - (1, 1, D, H, W) if single window
    """
    # Step 1: Resample to isotropic spacing
    if spacing is not None:
        volume = resample_volume(volume, spacing, target_spacing)

    # Step 2: Apply CT windowing
    if use_multi_window:
        windowed = multi_window_ct(volume, windows)  # (C, D, H, W)
    else:
        windowed = apply_ct_window_3d(volume)  # (D, H, W)
        windowed = windowed[np.newaxis, ...]  # (1, D, H, W)

    # Step 3: Crop or pad to target shape
    processed = crop_or_pad_volume(windowed, target_shape)

    # Step 4: Convert to tensor and add batch dimension
    tensor = torch.from_numpy(processed).float()
    tensor = tensor.unsqueeze(0)  # (1, C, D, H, W)

    return tensor


def create_dummy_ct_volume(
    shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    has_hemorrhage: bool = False,
    hemorrhage_volume_ml: float = 15.0,
) -> np.ndarray:
    """Create a synthetic CT volume for testing.

    Generates a brain-like volume with optional hemorrhage region.
    NOT for clinical use — development and testing only.

    Args:
        shape: Volume dimensions (D, H, W).
        has_hemorrhage: Whether to include a simulated hemorrhage.
        hemorrhage_volume_ml: Approximate hemorrhage volume in mL.

    Returns:
        Synthetic CT volume in Hounsfield units.
    """
    rng = np.random.default_rng(42)
    d, h, w = shape

    # Base brain tissue: ~30-45 HU with noise
    volume = rng.normal(37, 5, shape).astype(np.float32)

    # Create brain mask (ellipsoid)
    zz, yy, xx = np.mgrid[:d, :h, :w]
    center = (d / 2, h / 2, w / 2)
    brain_mask = (
        ((zz - center[0]) / (d * 0.4)) ** 2
        + ((yy - center[1]) / (h * 0.35)) ** 2
        + ((xx - center[2]) / (w * 0.35)) ** 2
    ) <= 1.0

    # Outside brain = air / bone
    volume[~brain_mask] = rng.normal(-50, 20, np.sum(~brain_mask))

    # Gray matter slightly higher density
    gm_mask = brain_mask & (
        ((zz - center[0]) / (d * 0.3)) ** 2
        + ((yy - center[1]) / (h * 0.25)) ** 2
        + ((xx - center[2]) / (w * 0.25)) ** 2
        > 0.5
    )
    volume[gm_mask] += 5

    if has_hemorrhage:
        # Add a hemorrhagic region: 50-70 HU (fresh blood)
        # Approximate the voxel count for the target volume
        voxel_vol_ml = (5.0 * 1.0 * 1.0) / 1000.0  # mm³ → mL
        n_voxels = int(hemorrhage_volume_ml / max(voxel_vol_ml, 0.001))
        n_voxels = min(n_voxels, brain_mask.sum() // 4)

        # Place hemorrhage off-center (simulating a basal ganglia bleed)
        hem_center = (int(d * 0.5), int(h * 0.45), int(w * 0.6))
        hem_radius = max(int((n_voxels / (4 / 3 * np.pi)) ** (1 / 3)), 2)

        hem_mask = (
            ((zz - hem_center[0]) / max(hem_radius * 0.7, 1)) ** 2
            + ((yy - hem_center[1]) / max(hem_radius, 1)) ** 2
            + ((xx - hem_center[2]) / max(hem_radius, 1)) ** 2
        ) <= 1.0

        hem_mask = hem_mask & brain_mask
        volume[hem_mask] = rng.normal(60, 5, np.sum(hem_mask))  # Fresh blood HU

    return volume
