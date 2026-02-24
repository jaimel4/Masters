"""
Dataset classes for RSNA 2019 ICH Detection and CQ500 external validation.

Provides PyTorch Dataset implementations that load DICOM slices, apply
multi-window CT preprocessing (Kuo et al. 2019), and support patient-level
stratified splitting to prevent data leakage.

References:
    - Flanders et al. (2020): RSNA 2019 dataset paper
    - Kuo et al. (2019): Multi-window CT technique
    - Chilamkurthy et al. (2018): CQ500 dataset

Usage:
    from experiments.ml_training.datasets import RSNAICHDataset, create_splits

    dataset = RSNAICHDataset(root="data/rsna-ich-2019", split="train")
    image, labels = dataset[0]
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# CT windowing parameters (Kuo et al. 2019)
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
    to process CT data directly (Kuo et al. 2019).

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

    Falls back to StudyInstanceUID if PatientID is absent.
    """
    patient_id = getattr(dcm, "PatientID", None)
    if patient_id:
        return str(patient_id)
    study_uid = getattr(dcm, "StudyInstanceUID", "unknown")
    return str(study_uid)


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

    Args:
        labels_df: DataFrame with at least patient_col and stratify_col.
        train_frac: Fraction of patients for training.
        val_frac: Fraction of patients for validation.
        test_frac: Fraction of patients for testing.
        random_seed: Random seed for reproducibility.
        patient_col: Column name for patient identifier.
        stratify_col: Column name for stratification label.

    Returns:
        Dict with "train", "val", "test" keys mapping to lists of patient IDs.
    """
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
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.image_size = image_size
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else None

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
                self.labels_df = pd.DataFrame(
                    columns=["SOPInstanceUID", "PatientID"] + LABEL_COLUMNS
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

        return pivoted

    def _build_sample_index(self) -> list[dict]:
        """Build an index mapping each sample to its file path and labels."""
        samples = []
        dicom_dir = self.root / "stage_2_train"

        if not dicom_dir.exists():
            # Fall back: look for DICOM files directly in root
            dicom_dir = self.root

        for _, row in self.labels_df.iterrows():
            sop_uid = row.get("SOPInstanceUID", "")
            dcm_path = dicom_dir / f"ID_{sop_uid}.dcm"

            if not dcm_path.exists():
                dcm_path = dicom_dir / f"{sop_uid}.dcm"

            labels = [int(row.get(col, 0)) for col in LABEL_COLUMNS]

            samples.append(
                {
                    "sop_uid": sop_uid,
                    "dcm_path": str(dcm_path),
                    "labels": labels,
                    "patient_id": row.get("PatientID", "unknown"),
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
        except Exception:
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
            except Exception:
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
