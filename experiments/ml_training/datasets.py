"""
Dataset classes for RSNA 2019 ICH Detection and CQ500 external validation.

Provides PyTorch Dataset implementations that load DICOM slices, apply
multi-window CT preprocessing (Chilamkurthy et al. 2018), and support patient-level
stratified splitting to prevent data leakage.

References:
    - Flanders et al. (2020): RSNA 2019 dataset paper
    - Chilamkurthy et al. (2018): multi-window CT channel stacking
    - Chilamkurthy et al. (2018): CQ500 dataset

Usage:
    from experiments.ml_training.datasets import RSNAICHDataset, create_splits

    dataset = RSNAICHDataset(root="data/rsna-ich-2019", split="train")
    image, labels = dataset[0]
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)

# CT windowing parameters (brain, subdural, bone), chosen for this work
CT_WINDOWS = {
    "brain": (40, 80),  # center, width — gray/white matter
    "subdural": (80, 200),  # subdural haemorrhage
    "bone": (600, 2800),  # skull / bone
}

# ImageNet normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# RSNA 2019 label columns
LABEL_COLUMNS = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]


def apply_ct_window_2d(
    image: np.ndarray,
    window_center: int,
    window_width: int,
) -> np.ndarray:
    """Apply CT windowing to a 2D slice, normalising to [0, 1].

    Args:
        image: 2D array of Hounsfield units.
        window_center: Centre of the display window in HU.
        window_width: Width of the display window in HU.

    Returns:
        Windowed image normalised to [0, 1] as float32.
    """
    min_hu = window_center - window_width // 2
    max_hu = window_center + window_width // 2
    windowed = np.clip(image, min_hu, max_hu)
    return ((windowed - min_hu) / max(max_hu - min_hu, 1)).astype(np.float32)


def multi_window_image(
    image: np.ndarray,
    windows: dict[str, tuple[int, int]] | None = None,
) -> np.ndarray:
    """Apply 3 CT windows and stack as RGB channels.

    Each window produces one channel, enabling ImageNet-pretrained CNNs
    to process CT data directly (Chilamkurthy et al. 2018).

    Args:
        image: 2D array of Hounsfield units (H, W).
        windows: Dict of window_name → (center, width). Defaults to
                 brain/subdural/bone.

    Returns:
        Multi-channel image of shape (3, H, W) normalised to [0, 1].
    """
    if windows is None:
        windows = CT_WINDOWS
    channels = []
    for center, width in windows.values():
        channels.append(apply_ct_window_2d(image, center, width))
    return np.stack(channels, axis=0)  # (3, H, W)


def dicom_to_hu(dcm) -> np.ndarray:
    """Convert a pydicom Dataset to Hounsfield units.

    Args:
        dcm: pydicom Dataset with pixel_array.

    Returns:
        2D numpy array in Hounsfield units.
    """
    pixel_array = dcm.pixel_array.astype(np.float32)
    slope = float(getattr(dcm, "RescaleSlope", 1.0))
    intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
    return pixel_array * slope + intercept


def get_patient_id(dcm) -> str:
    """Extract patient identifier from a DICOM file.

    Raises:
        ValueError: If PatientID is missing (no silent fallback).
    """
    patient_id = getattr(dcm, "PatientID", None)
    if patient_id:
        return str(patient_id)

    # No silent fallback — require explicit PatientID for patient-level splitting
    raise ValueError(
        "DICOM file missing PatientID tag. Patient-level data splitting requires "
        "explicit patient identifiers. Consider extracting PatientID from filename "
        "or metadata if StudyInstanceUID is not a valid patient grouping."
    )


def create_splits(
    labels_df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    random_seed: int = 42,
    patient_col: str = "PatientID",
    stratify_col: str = "any",
) -> dict[str, list[str]]:
    """Create patient-level stratified train/val/test splits.

    Ensures no patient appears in more than one split. Stratifies by
    haemorrhage prevalence to maintain representative class distribution
    across splits.

    If ``labels_df`` already contains a ``split`` column (e.g. populated from
    the canonical rsna_patient_splits.csv via RSNAICHDataset's
    ``patient_splits_csv`` argument), the pre-existing assignments are used
    directly and the fraction arguments are ignored.

    Args:
        labels_df: DataFrame with at least patient_col and stratify_col.
        train_frac: Fraction of patients for training (ignored if ``split``
                    column is present).
        val_frac: Fraction of patients for validation (ignored if ``split``
                  column is present).
        test_frac: Fraction of patients for testing (ignored if ``split``
                   column is present).
        random_seed: Random seed for reproducibility.
        patient_col: Column name for patient identifier.
        stratify_col: Column name for stratification label.

    Returns:
        Dict with "train", "val", "test" keys mapping to lists of patient IDs.
    """
    # If the DataFrame already carries canonical split assignments, use them.
    if "split" in labels_df.columns and patient_col in labels_df.columns:
        patient_split = labels_df[[patient_col, "split"]].drop_duplicates(subset=[patient_col])
        splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        for _, row in patient_split.iterrows():
            split_name = str(row["split"]).lower()
            if split_name in splits:
                splits[split_name].append(str(row[patient_col]))
        return splits

    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6

    rng = np.random.default_rng(random_seed)

    # Get unique patients with their stratification label
    patient_labels = (
        labels_df.groupby(patient_col)[stratify_col]
        .max()  # Patient has haemorrhage if any slice does
        .reset_index()
    )

    splits = {"train": [], "val": [], "test": []}

    # Stratified split: process positive and negative patients separately
    for label_val in [0, 1]:
        patients = patient_labels[patient_labels[stratify_col] == label_val][
            patient_col
        ].values.copy()
        rng.shuffle(patients)

        n = len(patients)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)

        splits["train"].extend(patients[:n_train].tolist())
        splits["val"].extend(patients[n_train : n_train + n_val].tolist())
        splits["test"].extend(patients[n_train + n_val :].tolist())

    return splits


class RSNAICHDataset(Dataset):
    """PyTorch Dataset for the RSNA 2019 Intracranial Hemorrhage Detection dataset.

    Loads individual DICOM slices, applies multi-window CT preprocessing,
    and returns (image_tensor, label_tensor) pairs.

    The dataset can operate in two modes:
    1. From DICOM files: reads raw DICOM, converts to HU, applies windowing
    2. From cached tensors: loads preprocessed .pt files for speed

    Args:
        root: Path to the RSNA dataset root directory.
        labels_csv: Path to the labels CSV file.
        patient_ids: List of patient IDs to include (from create_splits).
        transform: Optional torchvision transform for augmentation.
        cache_dir: Directory for caching preprocessed tensors.
        use_cache: Whether to use/create cached tensors.
        image_size: Target image size (default 224 for ResNet).
    """

    def __init__(
        self,
        root: str | Path,
        labels_csv: str | Path | None = None,
        patient_ids: list[str] | None = None,
        transform: transforms.Compose | None = None,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        image_size: int = 224,
        patient_splits_csv: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.image_size = image_size
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._load_failures: int = 0

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Load labels
        if labels_csv is not None:
            self.labels_df = pd.read_csv(labels_csv)
        else:
            # Try standard RSNA labels location
            csv_path = self.root / "stage_2_train.csv"
            if csv_path.exists():
                self.labels_df = self._parse_rsna_labels(csv_path)
            else:
                self.labels_df = pd.DataFrame(columns=["SOPInstanceUID"] + LABEL_COLUMNS)

        # Merge canonical patient split CSV when provided.
        # Columns expected: ImageId (== SOPInstanceUID), PatientID, split.
        if patient_splits_csv is not None:
            splits_df = pd.read_csv(patient_splits_csv)
            splits_df = splits_df.rename(columns={"ImageId": "SOPInstanceUID"})
            cols_to_merge = [
                c for c in ["SOPInstanceUID", "PatientID", "split"] if c in splits_df.columns
            ]
            self.labels_df = self.labels_df.merge(
                splits_df[cols_to_merge],
                on="SOPInstanceUID",
                how="left",
            )

        # Filter by patient IDs if provided
        if patient_ids is not None and "PatientID" in self.labels_df.columns:
            self.labels_df = self.labels_df[
                self.labels_df["PatientID"].isin(patient_ids)
            ].reset_index(drop=True)

        # Build file index
        self.samples = self._build_sample_index()

    @staticmethod
    def _parse_rsna_labels(csv_path: Path) -> pd.DataFrame:
        """Parse the RSNA competition labels CSV into a slice-level DataFrame.

        The RSNA CSV has rows like:
            ID_abc123_epidural,0
            ID_abc123_intraparenchymal,1
            ...

        We pivot this into one row per slice with 6 binary label columns.
        PatientID is NOT extracted here — SOPInstanceUIDs are per-slice unique
        identifiers and their hex prefix does not encode patient identity.
        PatientID must be provided via the ``patient_splits_csv`` argument to
        RSNAICHDataset, which merges a canonical patient-to-split mapping.
        """
        raw = pd.read_csv(csv_path)

        # Split the ID column into SOPInstanceUID and subtype
        split_ids = raw["ID"].str.rsplit("_", n=1, expand=True)
        raw["SOPInstanceUID"] = split_ids[0].str.replace("ID_", "", regex=False)
        raw["subtype"] = split_ids[1]

        # Pivot to one row per slice
        pivoted = raw.pivot_table(
            index="SOPInstanceUID",
            columns="subtype",
            values="Label",
            aggfunc="max",
        ).reset_index()

        # Ensure all label columns exist
        for col in LABEL_COLUMNS:
            if col not in pivoted.columns:
                pivoted[col] = 0

        pivoted = pivoted[["SOPInstanceUID"] + LABEL_COLUMNS].copy()

        # Fill NaN labels with 0
        for col in LABEL_COLUMNS:
            pivoted[col] = pivoted[col].fillna(0).astype(int)

        # PatientID is intentionally absent here. Callers must supply a
        # patient_splits_csv to RSNAICHDataset to populate PatientID and split.

        return pivoted

    def _build_sample_index(self) -> list[dict]:
        """Build an index mapping each sample to its file path and labels.

        Raises:
            ValueError: If PatientID is absent from any row. Provide a
                ``patient_splits_csv`` to RSNAICHDataset to populate PatientID.
        """
        samples = []
        dicom_dir = self.root / "stage_2_train"

        if not dicom_dir.exists():
            # Fall back: look for DICOM files directly in root
            dicom_dir = self.root

        has_patient_id = "PatientID" in self.labels_df.columns

        for _, row in self.labels_df.iterrows():
            sop_uid = row.get("SOPInstanceUID", "")
            dcm_path = dicom_dir / f"ID_{sop_uid}.dcm"

            if not dcm_path.exists():
                dcm_path = dicom_dir / f"{sop_uid}.dcm"

            labels = [int(row.get(col, 0)) for col in LABEL_COLUMNS]

            # Require PatientID — no silent SOP[:6] fallback
            if not has_patient_id:
                raise ValueError(
                    f"PatientID column is absent for SOPInstanceUID {sop_uid!r}. "
                    "Patient-level splitting requires valid patient identifiers. "
                    "Pass patient_splits_csv= to RSNAICHDataset to supply a "
                    "canonical ImageId→PatientID mapping (e.g. rsna_patient_splits.csv)."
                )

            patient_id = row.get("PatientID")
            if patient_id is None or (isinstance(patient_id, float) and np.isnan(patient_id)):
                raise ValueError(
                    f"PatientID is null for SOPInstanceUID {sop_uid!r}. "
                    "Ensure the patient_splits_csv covers all slices."
                )

            samples.append(
                {
                    "sop_uid": sop_uid,
                    "dcm_path": str(dcm_path),
                    "labels": labels,
                    "patient_id": str(patient_id),
                }
            )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        labels = torch.tensor(sample["labels"], dtype=torch.float32)

        # Try cache first
        if self.use_cache and self.cache_dir:
            cache_key = hashlib.md5(sample["sop_uid"].encode()).hexdigest()
            cache_path = self.cache_dir / f"{cache_key}.pt"

            if cache_path.exists():
                image = torch.load(cache_path, weights_only=True)
                if self.transform:
                    image = self.transform(image)
                return image, labels

        # Load and preprocess DICOM
        image = self._load_and_preprocess(sample["dcm_path"])

        # Cache the preprocessed tensor
        if self.use_cache and self.cache_dir:
            torch.save(image, cache_path)

        if self.transform:
            image = self.transform(image)

        return image, labels

    def _load_and_preprocess(self, dcm_path: str) -> torch.Tensor:
        """Load a DICOM file and apply multi-window preprocessing.

        Returns:
            Tensor of shape (3, image_size, image_size).
        """
        try:
            import pydicom

            dcm = pydicom.dcmread(dcm_path)
            hu_image = dicom_to_hu(dcm)
        except Exception as exc:
            logger.warning("Failed to load DICOM %s: %s", dcm_path, exc)
            self._load_failures += 1
            # Return a blank image if DICOM loading fails
            hu_image = np.zeros((512, 512), dtype=np.float32)

        # Apply multi-window CT (3 channels)
        multi_ch = multi_window_image(hu_image)  # (3, H, W)

        # Convert to tensor and resize
        tensor = torch.from_numpy(multi_ch)  # (3, H, W)

        # Resize to target size
        if tensor.shape[1] != self.image_size or tensor.shape[2] != self.image_size:
            tensor = torch.nn.functional.interpolate(
                tensor.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        # Apply ImageNet normalisation
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - mean) / std

        return tensor

    def get_class_weights(self) -> torch.Tensor:
        """Calculate pos_weight for BCEWithLogitsLoss based on class prevalence.

        Returns:
            Tensor of shape (num_classes,) with inverse prevalence weights.
        """
        all_labels = np.array([s["labels"] for s in self.samples])
        pos_counts = all_labels.sum(axis=0)
        neg_counts = len(all_labels) - pos_counts
        # Avoid division by zero
        pos_counts = np.maximum(pos_counts, 1)
        weights = neg_counts / pos_counts
        return torch.tensor(weights, dtype=torch.float32)

    def get_label_distribution(self) -> dict[str, dict[str, int]]:
        """Get the label distribution for the dataset.

        Returns:
            Dict mapping label name to {"positive": count, "negative": count}.
        """
        all_labels = np.array([s["labels"] for s in self.samples])
        dist = {}
        for i, col in enumerate(LABEL_COLUMNS):
            pos = int(all_labels[:, i].sum())
            dist[col] = {"positive": pos, "negative": len(all_labels) - pos}
        return dist


class CQ500Dataset(Dataset):
    """PyTorch Dataset for CQ500 external validation.

    The CQ500 dataset (Chilamkurthy et al. 2018) contains 491 CT scans
    with study-level annotations for ICH presence/absence.

    This dataset is used for external validation only — no training.

    Args:
        root: Path to the CQ500 dataset root directory.
        labels_csv: Path to the labels CSV file.
        image_size: Target image size (default 224).
    """

    def __init__(
        self,
        root: str | Path,
        labels_csv: str | Path | None = None,
        image_size: int = 224,
    ) -> None:
        self.root = Path(root)
        self.image_size = image_size

        # Load study-level labels
        if labels_csv is not None:
            self.labels_df = pd.read_csv(labels_csv)
        else:
            csv_path = self.root / "reads.csv"
            if csv_path.exists():
                self.labels_df = pd.read_csv(csv_path)
            else:
                self.labels_df = pd.DataFrame(columns=["name", "ICH"])

        self.studies = self._build_study_index()

    def _build_study_index(self) -> list[dict]:
        """Build index of studies with their labels and DICOM paths."""
        studies = []
        for _, row in self.labels_df.iterrows():
            study_name = str(row.get("name", ""))
            study_dir = self.root / study_name

            # CQ500 labels: ICH column (1 = haemorrhage, 0 = normal)
            ich_label = int(row.get("ICH", 0))

            # Find DICOM files for this study
            dcm_files = []
            if study_dir.exists():
                dcm_files = sorted(study_dir.rglob("*.dcm"))

            studies.append(
                {
                    "name": study_name,
                    "ich_label": ich_label,
                    "dcm_files": [str(f) for f in dcm_files],
                }
            )

        return studies

    def __len__(self) -> int:
        return len(self.studies)

    def __getitem__(self, idx: int) -> tuple[list[torch.Tensor], int]:
        """Return all slices for a study and the study-level ICH label.

        Returns:
            Tuple of (list of slice tensors, ICH label).
        """
        study = self.studies[idx]
        label = study["ich_label"]

        slices = []
        for dcm_path in study["dcm_files"]:
            try:
                import pydicom

                dcm = pydicom.dcmread(dcm_path)
                hu_image = dicom_to_hu(dcm)
                multi_ch = multi_window_image(hu_image)
                tensor = torch.from_numpy(multi_ch)

                if tensor.shape[1] != self.image_size or tensor.shape[2] != self.image_size:
                    tensor = torch.nn.functional.interpolate(
                        tensor.unsqueeze(0),
                        size=(self.image_size, self.image_size),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)

                # ImageNet normalisation
                mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
                std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
                tensor = (tensor - mean) / std

                slices.append(tensor)
            except Exception as exc:
                logger.warning("Failed to load DICOM %s: %s", dcm_path, exc)
                continue

        return slices, label


def get_training_augmentation(image_size: int = 224) -> transforms.Compose:
    """Get augmentation transforms for deep learning training.

    Augmentations preserve anatomical orientation (no vertical flip).

    Args:
        image_size: Target image size.

    Returns:
        Composed transform for training augmentation.
    """
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    )


def get_mri_augmentation(image_size: int = 224) -> transforms.Compose:
    """Get MRI-specific augmentation transforms for ischemic stroke detection.

    MRI augmentations include:
    - Gaussian noise: simulates scanner noise
    - Bias field simulation: models intensity inhomogeneity common in MRI
    - Standard geometric augmentations (flip, rotation)

    NOTE: Bias field augmentation is currently a placeholder using ColorJitter.
    For production use with real ISLES data, replace with proper B1 field simulation
    (e.g., scipy.ndimage.gaussian_filter for smooth multiplicative field).

    Args:
        image_size: Target image size.

    Returns:
        Composed transform for MRI-specific augmentation.
    """
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            # Gaussian noise simulation (simulates scanner noise)
            transforms.Lambda(
                lambda x: x + torch.randn_like(x) * 0.02 if torch.rand(1) < 0.5 else x
            ),
            # Bias field simulation (placeholder via brightness/contrast jitter)
            # TODO: Replace with proper smooth multiplicative field for real data
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    )


# ---------------------------------------------------------------------------
# MRI preprocessing for ischemic stroke (ISLES 2022)
# ---------------------------------------------------------------------------

# ISLES 2022 dataset reference: Hernandez Petzsche et al. (2022), Sci. Data
# DWI (diffusion-weighted) and ADC (apparent diffusion coefficient) are the
# two primary sequences for detecting acute ischemic stroke.
# Ischemia appears hyperintense on DWI and hypointense on ADC.
ISLES_LABEL = "ischemic"  # binary: 1 = ischemic lesion present


def normalize_mri_volume(
    volume: np.ndarray,
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
) -> np.ndarray:
    """Robust percentile normalization for MRI volumes to [0, 1].

    Uses percentile clipping to suppress intensity outliers common in MRI
    (e.g. noise, artefacts). Each volume is normalized independently.

    Args:
        volume: MRI array of any shape (H, W) or (D, H, W).
        percentile_low: Lower percentile for clipping (default 1.0).
        percentile_high: Upper percentile for clipping (default 99.0).

    Returns:
        Float32 array normalized to [0, 1].
    """
    p_low = np.percentile(volume, percentile_low)
    p_high = np.percentile(volume, percentile_high)
    if p_high - p_low < 1e-6:
        return np.zeros_like(volume, dtype=np.float32)
    clipped = np.clip(volume, p_low, p_high)
    return ((clipped - p_low) / (p_high - p_low)).astype(np.float32)


def mri_to_3channel(
    dwi: np.ndarray,
    adc: np.ndarray,
    flair: np.ndarray | None = None,
) -> np.ndarray:
    """Stack DWI, ADC, and FLAIR/derived channel as a 3-channel image.

    Mirrors the multi-window CT approach (Chilamkurthy et al. 2018) but for MRI:
    three clinically complementary sequences are stacked as pseudo-RGB
    channels, enabling use of ImageNet-pretrained CNNs.

    Ischemia signature:
        - DWI channel 0: hyperintense (bright) at lesion
        - ADC channel 1: hypointense (dark) at lesion
        - Channel 2: FLAIR if available, otherwise inverted ADC (1 - ADC),
                     which approximates the DWI/ADC ratio (rADC pattern)

    Args:
        dwi: 2D DWI slice (H, W), already normalized to [0, 1].
        adc: 2D ADC slice (H, W), already normalized to [0, 1].
        flair: Optional 2D FLAIR slice (H, W), already normalized.

    Returns:
        3-channel array of shape (3, H, W) normalized to [0, 1].
    """
    ch1 = normalize_mri_volume(dwi)
    ch2 = normalize_mri_volume(adc)
    ch3 = normalize_mri_volume(flair) if flair is not None else (1.0 - ch2)
    return np.stack([ch1, ch2, ch3], axis=0).astype(np.float32)


class ISLESDataset(Dataset):
    """PyTorch Dataset for ISLES 2022 Ischemic Stroke Lesion Segmentation.

    ISLES 2022 (Hernandez Petzsche et al. 2022) contains 400 multi-center
    MRI cases with DWI/ADC sequences and expert lesion segmentation masks.
    Binary classification labels are derived: mask volume > 0 → ischemic.

    Dataset is organized in BIDS format:
        root/
        ├── rawdata/sub-strokecaseNNNN/ses-0001/
        │   └── dwi/
        │       ├── *_dwi.nii.gz
        │       └── *_adc.nii.gz
        └── derivatives/sub-strokecaseNNNN/ses-0001/
            └── *_msk.nii.gz

    Each 3D volume is processed slice-by-slice (axial). Slices are labeled
    positive if the corresponding mask slice contains any lesion voxels.

    Args:
        root: Path to the ISLES 2022 root directory.
        patient_ids: Optional list of subject IDs to include.
        image_size: Target image size (default 224 for ResNet).
        slices_per_volume: Number of central slices to use per volume.
                           None = use all slices.
        transform: Optional torchvision transform for augmentation.

    References:
        Hernandez Petzsche et al. (2022): ISLES 2022, Scientific Data.
        Chilamkurthy et al. (2018): multi-window CT channel stacking, Lancet.
    """

    def __init__(
        self,
        root: str | Path,
        patient_ids: list[str] | None = None,
        image_size: int = 224,
        slices_per_volume: int | None = 32,
        transform=None,
    ) -> None:
        self.root = Path(root)
        self.image_size = image_size
        self.slices_per_volume = slices_per_volume
        self.transform = transform

        self._cases = self._discover_cases()

        if patient_ids is not None:
            self._cases = [c for c in self._cases if c["subject_id"] in patient_ids]

        self.samples = self._build_slice_index()

    def _discover_cases(self) -> list[dict]:
        """Scan the BIDS directory tree and collect (dwi, adc, mask) triplets."""
        cases = []
        rawdata = self.root / "rawdata"
        derivatives = self.root / "derivatives"

        if not rawdata.exists():
            # Flat layout fallback: root contains subject folders directly
            rawdata = self.root

        if not rawdata.exists():
            return cases

        for subj_dir in sorted(rawdata.iterdir()):
            if not subj_dir.is_dir() or not subj_dir.name.startswith("sub-"):
                continue

            subject_id = subj_dir.name

            # Walk sessions (usually ses-0001)
            for ses_dir in sorted(subj_dir.iterdir()):
                if not ses_dir.is_dir():
                    continue

                dwi_dir = ses_dir / "dwi"
                if not dwi_dir.exists():
                    dwi_dir = ses_dir  # Flat session layout

                # Find DWI and ADC files
                dwi_path = self._find_nifti(dwi_dir, "_dwi.nii")
                adc_path = self._find_nifti(dwi_dir, "_adc.nii")
                flair_path = self._find_nifti(ses_dir / "anat", "_FLAIR.nii")

                # Mask in derivatives
                mask_path = None
                if derivatives.exists():
                    mask_candidates = list(
                        (derivatives / subject_id / ses_dir.name).rglob("*_msk.nii*")
                    )
                    if mask_candidates:
                        mask_path = mask_candidates[0]

                if dwi_path and adc_path:
                    cases.append(
                        {
                            "subject_id": subject_id,
                            "dwi_path": str(dwi_path),
                            "adc_path": str(adc_path),
                            "flair_path": str(flair_path) if flair_path else None,
                            "mask_path": str(mask_path) if mask_path else None,
                        }
                    )

        return cases

    @staticmethod
    def _find_nifti(directory: Path, suffix: str) -> Path | None:
        """Find the first NIfTI file matching a suffix pattern."""
        if not directory.exists():
            return None
        # Strip .nii/.nii.gz from suffix to avoid double-extension bugs
        base = suffix.replace(".nii.gz", "").replace(".nii", "")
        for ext in [".nii.gz", ".nii"]:
            matches = list(directory.glob(f"*{base}{ext}"))
            if matches:
                return matches[0]
        return None

    def _build_slice_index(self) -> list[dict]:
        """Build slice-level index from all volumes.

        Each entry maps to one axial slice of a volume, with the binary
        ischemic label derived from the corresponding mask slice.
        """
        samples = []
        for case in self._cases:
            try:
                import nibabel as nib

                dwi_vol = nib.load(case["dwi_path"]).get_fdata(dtype=np.float32)
                adc_vol = nib.load(case["adc_path"]).get_fdata(dtype=np.float32)
                flair_vol = None
                if case["flair_path"]:
                    flair_vol = nib.load(case["flair_path"]).get_fdata(dtype=np.float32)

                mask_vol = None
                if case["mask_path"]:
                    mask_vol = nib.load(case["mask_path"]).get_fdata(dtype=np.float32)

                n_slices = dwi_vol.shape[-1]  # Axial slices along last axis

                # Select which slices to include
                if self.slices_per_volume is not None and n_slices > self.slices_per_volume:
                    # Take central slices symmetrically
                    center = n_slices // 2
                    half = self.slices_per_volume // 2
                    slice_indices = range(max(0, center - half), min(n_slices, center + half))
                else:
                    slice_indices = range(n_slices)

                for z in slice_indices:
                    dwi_slice = dwi_vol[:, :, z]
                    adc_slice = adc_vol[:, :, z]
                    flair_slice = flair_vol[:, :, z] if flair_vol is not None else None

                    # Label: 1 if mask slice has any lesion voxels
                    label = int(mask_vol[:, :, z].sum() > 0) if mask_vol is not None else 0

                    samples.append(
                        {
                            "subject_id": case["subject_id"],
                            "slice_z": z,
                            "dwi_path": case["dwi_path"],
                            "adc_path": case["adc_path"],
                            "dwi_slice": dwi_slice,
                            "adc_slice": adc_slice,
                            "flair_slice": flair_slice,
                            "label": label,
                        }
                    )
            except Exception:
                # Skip volumes that fail to load
                continue

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return preprocessed 3-channel MRI slice and binary ischemic label."""
        sample = self.samples[idx]
        label = torch.tensor([sample["label"]], dtype=torch.float32)

        dwi = sample["dwi_slice"]
        adc = sample["adc_slice"]
        flair = sample.get("flair_slice")

        # Stack 3 channels: DWI + ADC + FLAIR/derived
        multi_ch = mri_to_3channel(dwi, adc, flair)  # (3, H, W)
        tensor = torch.from_numpy(multi_ch)

        # Resize to target size
        if tensor.shape[1] != self.image_size or tensor.shape[2] != self.image_size:
            tensor = torch.nn.functional.interpolate(
                tensor.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        # Apply ImageNet normalization (enables transfer learning from ImageNet)
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - mean) / std

        if self.transform:
            tensor = self.transform(tensor)

        return tensor, label

    def get_patient_dataframe(self) -> pd.DataFrame:
        """Return a study-level DataFrame for patient-level splitting."""
        rows = []
        subject_labels: dict[str, int] = {}
        for s in self.samples:
            sid = s["subject_id"]
            # Positive if any slice in the subject is labeled ischemic
            subject_labels[sid] = max(subject_labels.get(sid, 0), s["label"])
        for sid, lbl in subject_labels.items():
            rows.append({"PatientID": sid, ISLES_LABEL: lbl})
        return pd.DataFrame(rows)

    def get_class_weights(self) -> torch.Tensor:
        """Compute pos_weight for BCEWithLogitsLoss."""
        labels = np.array([s["label"] for s in self.samples], dtype=np.float32)
        pos = max(labels.sum(), 1)
        neg = len(labels) - pos
        return torch.tensor([neg / pos], dtype=torch.float32)

    def get_label_distribution(self) -> dict[str, int]:
        """Return positive/negative slice counts."""
        labels = np.array([s["label"] for s in self.samples])
        return {"positive": int(labels.sum()), "negative": int((labels == 0).sum())}

    @staticmethod
    def get_subject_ids(root: str | Path) -> list[str]:
        """Return sorted list of all subject IDs in a BIDS ISLES directory."""
        rawdata = Path(root) / "rawdata"
        if not rawdata.exists():
            rawdata = Path(root)
        return sorted(d.name for d in rawdata.iterdir() if d.is_dir() and d.name.startswith("sub-"))


def create_synthetic_ischemic_dataset(
    num_samples: int = 100,
    image_size: int = 224,
    positive_fraction: float = 0.35,
    random_seed: int = 42,
) -> tuple[list[torch.Tensor], np.ndarray]:
    """Create synthetic ischemic stroke dataset for testing without real MRI.

    Generates random 3-channel MRI-like images (DWI + ADC + derived) with
    binary ischemic labels. Positive samples have a simulated hyperintense
    DWI lesion and corresponding hypointense ADC region.

    Ischemia prevalence (~35%) is higher than ICH because ISLES 2022 includes
    many acute ischemic cases across multiple centers.

    Args:
        num_samples: Number of synthetic samples.
        image_size: Image dimensions.
        positive_fraction: Fraction of ischemic (positive) samples.
        random_seed: Random seed for reproducibility.

    Returns:
        Tuple of (list of image tensors of shape (3, H, W), label array (N, 1)).
    """
    rng = np.random.default_rng(random_seed)

    images = []
    labels = np.zeros((num_samples, 1), dtype=np.int32)

    for i in range(num_samples):
        # Generate baseline MRI-like noise (Rician noise approximated by Gaussian)
        dwi = rng.standard_normal((image_size, image_size)).astype(np.float32) * 0.1 + 0.3
        adc = rng.standard_normal((image_size, image_size)).astype(np.float32) * 0.05 + 0.5

        is_ischemic = rng.random() < positive_fraction
        if is_ischemic:
            labels[i, 0] = 1
            # Simulate DWI-bright / ADC-dark lesion (ischemia core)
            cy, cx = rng.integers(40, image_size - 40, size=2)
            r = rng.integers(10, 35)
            yy, xx = np.ogrid[:image_size, :image_size]
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2
            dwi[mask] += rng.uniform(1.5, 3.0)  # DWI hyperintensity
            adc[mask] -= rng.uniform(0.3, 0.5)  # ADC hypointensity

        dwi = np.clip(dwi, 0, None)
        adc = np.clip(adc, 0, 1)

        # Build 3-channel image (ch0=DWI, ch1=ADC, ch2=1-ADC)
        multi_ch = mri_to_3channel(dwi, adc)  # (3, H, W)
        images.append(torch.from_numpy(multi_ch))

    return images, labels


def create_synthetic_dataset(
    num_samples: int = 100,
    image_size: int = 224,
    positive_fraction: float = 0.15,
    random_seed: int = 42,
) -> tuple[list[torch.Tensor], np.ndarray]:
    """Create a synthetic dataset for testing the pipeline without real DICOM data.

    Generates random multi-window CT images with binary labels matching the
    approximate class distribution of RSNA 2019.

    Args:
        num_samples: Number of synthetic samples.
        image_size: Image dimensions.
        positive_fraction: Fraction of positive (haemorrhage) samples.
        random_seed: Random seed for reproducibility.

    Returns:
        Tuple of (list of image tensors, label array of shape (N, 6)).
    """
    rng = np.random.default_rng(random_seed)

    images = []
    labels = np.zeros((num_samples, 6), dtype=np.int32)

    for i in range(num_samples):
        # Generate a random 3-channel "CT" image
        img = rng.standard_normal((3, image_size, image_size)).astype(np.float32)

        has_hemorrhage = rng.random() < positive_fraction
        if has_hemorrhage:
            labels[i, 5] = 1  # "any" label
            # Randomly assign one or more subtypes
            n_subtypes = rng.integers(1, 4)
            subtype_indices = rng.choice(5, size=n_subtypes, replace=False)
            for idx in subtype_indices:
                labels[i, idx] = 1

            # Add a bright region to simulate haemorrhage
            cy, cx = rng.integers(50, image_size - 50, size=2)
            r = rng.integers(10, 30)
            yy, xx = np.ogrid[:image_size, :image_size]
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2
            img[0, mask] += 2.0  # Brighter in brain window

        images.append(torch.from_numpy(img))

    return images, labels
