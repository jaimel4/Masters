#!/usr/bin/env python3
"""Local training for ISLES ischemic stroke detection with Grad-CAM improvements.

Improvements over baseline:
1. Higher resolution (384×384) - better small lesion detection
2. Attention-guided CAM loss - spatial supervision from segmentation masks
3. Label smoothing (0.1) - reduced overconfidence
4. CutMix augmentation - better local feature learning

Training on Apple Silicon MPS device.

Requirements: torch, nibabel, scipy, sklearn, numpy
Usage: source .venv/bin/activate && python experiments/train_isles_local.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import zoom as scipy_zoom
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models

# ── Configuration ──────────────────────────────────────────────────────
SEED = 42
IMG_SIZE = 384  # Increased from 224 for better resolution
SLICES_PER_VOL = 16
MIN_LESION_VOXELS = 100
BATCH_SIZE = 16  # Reduced from 32 due to larger images
EPOCHS = 50
EARLY_STOPPING_PATIENCE = 7
LR = 1e-4
WEIGHT_DECAY = 1e-4
CAM_LOSS_WEIGHT = 0.1  # Lambda for attention-guided CAM loss
LABEL_SMOOTHING = 0.1
CUTMIX_PROB = 0.5  # Probability of applying CutMix
CUTMIX_ALPHA = 1.0  # Beta distribution parameter
GRAD_CLIP_NORM = 1.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = (
    PROJECT_ROOT / "experiments" / "results" / "checkpoints" / "best_ischemic_resnet50_local.pth"
)
HISTORY_PATH = PROJECT_ROOT / "experiments" / "results" / "ischemic_local_training_history.json"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

# Dataset paths
ISLES_CANDIDATES = [
    Path("/tmp/isles-data/ISLES-2022/ISLES-2022"),
    Path("/tmp/isles-data/ISLES-2022"),
    Path("/tmp/isles-data"),
]

torch.manual_seed(SEED)
np.random.seed(SEED)


# ── Model definition (exact match with Kaggle notebook) ────────────────
class IschemicStrokeResNet50(nn.Module):
    """Matches the Kaggle notebook architecture exactly.

    Checkpoint keys: features.0.weight ... features.7.* / classifier.1.*
    features = Sequential(*list(resnet50.children())[:-1])
    classifier = Sequential(Dropout(0.3), Linear(2048, 1))
    """

    def __init__(self, pretrained=False):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(2048, 1),
        )
        nn.init.xavier_uniform_(self.classifier[1].weight)

    def forward(self, x):
        feat = self.features(x).flatten(1)
        return self.classifier(feat).squeeze(-1)


# ── Dataset with CutMix ────────────────────────────────────────────────
class ISLESDataset(Dataset):
    """Dataset with optional CutMix augmentation."""

    def __init__(self, images, labels, masks=None, is_train=False, cutmix_prob=0.0):
        self.images = images  # (N, 3, H, W)
        self.labels = labels  # (N,)
        self.masks = masks  # (N, H, W) or None
        self.is_train = is_train
        self.cutmix_prob = cutmix_prob

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32)
        label = self.labels[idx]
        mask = self.masks[idx] if self.masks is not None else None

        # Apply CutMix during training
        if self.is_train and self.cutmix_prob > 0 and np.random.rand() < self.cutmix_prob:
            img, label, mask = self._apply_cutmix(img, label, mask, idx)

        img_tensor = torch.tensor(img)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        if mask is not None:
            mask_tensor = torch.tensor(mask, dtype=torch.float32)
            return img_tensor, label_tensor, mask_tensor
        else:
            return img_tensor, label_tensor, torch.zeros((IMG_SIZE, IMG_SIZE), dtype=torch.float32)

    def _apply_cutmix(self, img, label, mask, idx):
        """CutMix augmentation (Yun et al. 2019).

        Randomly cuts a region from another image and pastes it.
        Forces model to focus on local features.
        """
        # Sample another random image
        idx2 = np.random.randint(0, len(self.labels))
        img2 = self.images[idx2].astype(np.float32)
        label2 = self.labels[idx2]
        mask2 = self.masks[idx2] if self.masks is not None else None

        # Sample lambda from Beta distribution
        lam = np.random.beta(CUTMIX_ALPHA, CUTMIX_ALPHA)

        # Sample bounding box
        H, W = img.shape[1], img.shape[2]
        cut_rat = np.sqrt(1.0 - lam)
        cut_h = int(H * cut_rat)
        cut_w = int(W * cut_rat)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        x1 = np.clip(cx - cut_w // 2, 0, W)
        y1 = np.clip(cy - cut_h // 2, 0, H)
        x2 = np.clip(cx + cut_w // 2, 0, W)
        y2 = np.clip(cy + cut_h // 2, 0, H)

        # Apply cut and paste
        img[:, y1:y2, x1:x2] = img2[:, y1:y2, x1:x2]

        # Adjust label proportionally
        lam = 1 - ((x2 - x1) * (y2 - y1) / (H * W))
        label = lam * label + (1 - lam) * label2

        # Mix masks if available
        if mask is not None and mask2 is not None:
            mask[y1:y2, x1:x2] = mask2[y1:y2, x1:x2]

        return img, label, mask


# ── Helper functions ───────────────────────────────────────────────────
def resolve_nifti(p: Path) -> Path | None:
    """Handle macOS directory handling for .nii files."""
    if p.is_file():
        return p
    if p.is_dir():
        nii_files = list(p.glob("*.nii")) + list(p.glob("*.nii.gz"))
        return nii_files[0] if nii_files else None
    gz = Path(str(p) + ".gz")
    return gz if gz.is_file() else None


def find_isles_root() -> Path:
    """Find ISLES root directory with derivatives/ folder."""
    for candidate in ISLES_CANDIDATES:
        if candidate.exists() and (candidate / "derivatives").exists():
            return candidate
    # Walk /tmp/isles-data
    base = Path("/tmp/isles-data")
    if base.exists():
        for root, dirs, _ in os.walk(str(base)):
            if "derivatives" in dirs:
                return Path(root)
    raise FileNotFoundError(
        "ISLES dataset not found. Download with: "
        "kaggle datasets download orvile/isles-2022-brain-stoke-dataset -p /tmp/isles-data"
    )


def discover_cases(isles_root: Path) -> list[dict]:
    """Find all ISLES cases with DWI, ADC, and optional mask paths."""
    cases = []
    deriv = isles_root / "derivatives"
    for subj_dir in sorted(isles_root.iterdir()):
        if not subj_dir.is_dir() or not subj_dir.name.startswith("sub-"):
            continue
        sid = subj_dir.name
        for ses_dir in sorted(subj_dir.iterdir()):
            if not ses_dir.is_dir():
                continue
            dwi_dir = ses_dir / "dwi" if (ses_dir / "dwi").exists() else ses_dir
            dwi_candidates = list(dwi_dir.glob("*_dwi.nii*"))
            adc_candidates = list(dwi_dir.glob("*_adc.nii*"))
            if not dwi_candidates or not adc_candidates:
                continue
            dwi_path = resolve_nifti(dwi_candidates[0])
            adc_path = resolve_nifti(adc_candidates[0])
            mask_path = None
            mask_dir = deriv / sid / ses_dir.name
            if mask_dir.exists():
                mask_candidates = list(mask_dir.glob("*_msk.nii*"))
                if mask_candidates:
                    mask_path = resolve_nifti(mask_candidates[0])
            if dwi_path and adc_path:
                cases.append({"sid": sid, "dwi": dwi_path, "adc": adc_path, "mask": mask_path})
    return cases


def load_and_preprocess(case: dict) -> tuple[list[np.ndarray], bool, str, list[np.ndarray]]:
    """Load a case and extract central slices as 3-channel images + masks."""
    dwi_vol = nib.load(str(case["dwi"])).get_fdata().astype(np.float32)
    adc_vol = nib.load(str(case["adc"])).get_fdata().astype(np.float32)

    has_lesion = False
    mask_vol = None
    if case["mask"]:
        mask_vol = nib.load(str(case["mask"])).get_fdata().astype(np.float32)
        has_lesion = mask_vol.sum() > MIN_LESION_VOXELS

    n_slices = dwi_vol.shape[2] if len(dwi_vol.shape) >= 3 else dwi_vol.shape[0]
    center = n_slices // 2
    half = SLICES_PER_VOL // 2
    start = max(0, center - half)
    end = min(n_slices, start + SLICES_PER_VOL)

    images = []
    masks = []
    for z in range(start, end):
        if len(dwi_vol.shape) >= 3:
            dwi_slice = dwi_vol[:, :, z]
            adc_slice = adc_vol[:, :, z]
            mask_slice = mask_vol[:, :, z] if mask_vol is not None else None
        else:
            dwi_slice = dwi_vol[z]
            adc_slice = adc_vol[z]
            mask_slice = mask_vol[z] if mask_vol is not None else None

        def norm(x):
            mn, mx = x.min(), x.max()
            return (x - mn) / (mx - mn + 1e-8)

        dwi_n = norm(dwi_slice)
        adc_n = norm(adc_slice)
        derived = np.clip(dwi_n - adc_n, 0, 1)

        h, w = dwi_n.shape
        zh, zw = IMG_SIZE / h, IMG_SIZE / w
        dwi_r = scipy_zoom(dwi_n, (zh, zw), order=1)
        adc_r = scipy_zoom(adc_n, (zh, zw), order=1)
        der_r = scipy_zoom(derived, (zh, zw), order=1)

        img = np.stack([dwi_r, adc_r, der_r], axis=0).astype(np.float16)
        images.append(img)

        # Resize mask
        if mask_slice is not None:
            mask_r = scipy_zoom(mask_slice, (zh, zw), order=0)
            masks.append((mask_r > 0).astype(np.float16))
        else:
            masks.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float16))

    return images, has_lesion, case["sid"], masks


def compute_activation_cam(activations: torch.Tensor, img_size: int) -> torch.Tensor:
    """Activation-based spatial attention (no backward needed).

    Uses channel-mean pooling of layer4 activations as spatial attention map.
    This avoids the double-backward problem of Grad-CAM during training.

    Args:
        activations: (B, C, H, W) feature maps from a forward hook
        img_size: target spatial size for upsampling

    Returns: (B, H, W) attention map
    """
    cam = activations.mean(dim=1, keepdim=True)  # (B, 1, H, W)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return cam.squeeze(1)  # (B, H, W)


def cam_spatial_loss(cam: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention-guided CAM loss using cosine similarity.

    Loss = 1 - cosine_similarity(CAM, mask)
    Only applied to positive samples with masks.
    """
    # Normalize CAM and mask
    cam_flat = cam.view(cam.size(0), -1)
    mask_flat = mask.view(mask.size(0), -1)

    # Cosine similarity
    cam_norm = F.normalize(cam_flat, p=2, dim=1)
    mask_norm = F.normalize(mask_flat, p=2, dim=1)
    cos_sim = (cam_norm * mask_norm).sum(dim=1)

    # Loss = 1 - similarity
    loss = 1.0 - cos_sim
    return loss.mean()


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight: float,
) -> dict[str, float]:
    """Train for one epoch with CAM loss."""
    model.train()
    total_loss = 0.0
    total_bce = 0.0
    total_cam = 0.0
    n_batches = 0

    # Get layer4 for Grad-CAM
    target_layer = model.features[7]  # layer4

    for X, y, masks in loader:
        X, y, masks = X.to(device), y.to(device), masks.to(device)

        # Register forward hook to capture layer4 activations
        layer4_acts = []

        def fwd_hook(module, inp, out):
            layer4_acts.append(out)  # noqa: B023

        hook = target_layer.register_forward_hook(fwd_hook)

        # Forward pass
        logits = model(X)
        hook.remove()

        # BCE loss with label smoothing
        y_smooth = y * (1 - LABEL_SMOOTHING) + 0.5 * LABEL_SMOOTHING
        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            y_smooth,
            pos_weight=torch.tensor(float(pos_weight), dtype=torch.float32, device=device),
        )

        # Activation-based spatial attention loss (no backward needed)
        cam_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
        has_lesion = (y > 0.5) & (masks.sum(dim=[1, 2]) > 0)
        if has_lesion.any() and layer4_acts:
            cam = compute_activation_cam(layer4_acts[0][has_lesion], IMG_SIZE)
            mask_subset = masks[has_lesion]
            cam_loss = cam_spatial_loss(cam, mask_subset)

        # Total loss
        loss = bce_loss + CAM_LOSS_WEIGHT * cam_loss

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        total_loss += loss.item()
        total_bce += bce_loss.item()
        total_cam += cam_loss.item()
        n_batches += 1

    return {
        "loss": total_loss / n_batches,
        "bce_loss": total_bce / n_batches,
        "cam_loss": total_cam / n_batches,
    }


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, pos_weight: float
) -> dict[str, float]:
    """Evaluate model."""
    model.eval()
    all_y, all_p = [], []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for X, y, _ in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            probs = torch.sigmoid(logits)

            loss = F.binary_cross_entropy_with_logits(
                logits,
                y,
                pos_weight=torch.tensor(float(pos_weight), dtype=torch.float32, device=device),
            )
            total_loss += loss.item()
            n_batches += 1

            all_y.append(y.cpu().numpy())
            all_p.append(probs.cpu().numpy())

    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_p)

    auroc = roc_auc_score(y_true, y_prob)

    return {
        "loss": total_loss / n_batches,
        "auroc": auroc,
    }


# ── Main ───────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("ISLES Ischemic Stroke Detection - Local Training with Improvements")
    print("=" * 70)
    print(f"Resolution: {IMG_SIZE}×{IMG_SIZE} (up from 224×224)")
    print(f"CAM loss weight: {CAM_LOSS_WEIGHT}")
    print(f"Label smoothing: {LABEL_SMOOTHING}")
    print(f"CutMix probability: {CUTMIX_PROB}")
    print()

    # Device
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS device not available. This script requires Apple Silicon.")
    device = torch.device("mps")
    print(f"Device: {device}")
    print()

    # Dataset
    isles_root = find_isles_root()
    print(f"ISLES root: {isles_root}")

    cases = discover_cases(isles_root)
    print(f"Found {len(cases)} cases ({sum(1 for c in cases if c['mask'])} with masks)")

    # Load all slices
    all_images = []
    all_labels = []
    all_masks = []
    patient_ids = []
    patient_labels = {}

    print("\nLoading data...")
    for i, case in enumerate(cases):
        try:
            imgs, is_ischemic, sid, masks = load_and_preprocess(case)
            label = 1.0 if is_ischemic else 0.0
            for img, mask in zip(imgs, masks, strict=False):
                all_images.append(img)
                all_labels.append(label)
                all_masks.append(mask)
                patient_ids.append(sid)
            patient_labels[sid] = label
            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1}/{len(cases)} cases...")
        except Exception as e:
            print(f"  Skip {case['sid']}: {e}")

    all_images = np.array(all_images, dtype=np.float16)
    all_labels = np.array(all_labels, dtype=np.float32)
    all_masks = np.array(all_masks, dtype=np.float16)

    n_pos = sum(1 for v in patient_labels.values() if v == 1.0)
    print(f"\nLoaded {len(all_images)} slices from {len(patient_labels)} patients")
    print(f"Patients: {n_pos} ischemic, {len(patient_labels) - n_pos} normal")
    print(f"Class balance: {n_pos / len(patient_labels):.1%} positive")

    # Split (same as Kaggle: 70/15/15 patient-level stratified)
    unique_pids = sorted(patient_labels.keys())
    unique_lbls = [patient_labels[p] for p in unique_pids]
    train_pids, temp_pids = train_test_split(
        unique_pids, test_size=0.3, stratify=unique_lbls, random_state=SEED
    )
    temp_lbls = [patient_labels[p] for p in temp_pids]
    val_pids, test_pids = train_test_split(
        temp_pids, test_size=0.5, stratify=temp_lbls, random_state=SEED
    )

    train_pids_set = set(train_pids)
    val_pids_set = set(val_pids)
    test_pids_set = set(test_pids)

    train_idx = [i for i, p in enumerate(patient_ids) if p in train_pids_set]
    val_idx = [i for i, p in enumerate(patient_ids) if p in val_pids_set]
    test_idx = [i for i, p in enumerate(patient_ids) if p in test_pids_set]

    train_X, train_y, train_masks = (
        all_images[train_idx],
        all_labels[train_idx],
        all_masks[train_idx],
    )
    val_X, val_y, val_masks = all_images[val_idx], all_labels[val_idx], all_masks[val_idx]
    test_X, test_y, test_masks = all_images[test_idx], all_labels[test_idx], all_masks[test_idx]

    print(f"\nSplit: {len(train_X)} train, {len(val_X)} val, {len(test_X)} test slices")
    print(f"Patients: {len(train_pids)} train, {len(val_pids)} val, {len(test_pids)} test")

    # Compute class weight
    pos_weight = (train_y == 0).sum() / max((train_y == 1).sum(), 1)
    print(f"Positive weight: {pos_weight:.2f}")
    print()

    # Datasets
    train_ds = ISLESDataset(train_X, train_y, train_masks, is_train=True, cutmix_prob=CUTMIX_PROB)
    val_ds = ISLESDataset(val_X, val_y, val_masks, is_train=False)
    test_ds = ISLESDataset(test_X, test_y, test_masks, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    print("Initializing ResNet-50 (ImageNet pretrained)...")
    model = IschemicStrokeResNet50(pretrained=True)
    model.to(device)

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Training loop
    print(f"\nTraining for {EPOCHS} epochs...")
    print("─" * 70)

    best_val_auroc = 0.0
    best_epoch = 0
    patience_counter = 0
    history = {"train": [], "val": []}

    start_time = time.time()

    for epoch in range(EPOCHS):
        epoch_start = time.time()

        train_metrics = train_epoch(model, train_loader, optimizer, device, pos_weight)
        val_metrics = evaluate(model, val_loader, device, pos_weight)

        scheduler.step()

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        epoch_time = time.time() - epoch_start

        print(
            f"Epoch {epoch+1:02d}/{EPOCHS} ({epoch_time:.1f}s) | "
            f"Train: loss={train_metrics['loss']:.4f} (BCE={train_metrics['bce_loss']:.4f}, "
            f"CAM={train_metrics['cam_loss']:.4f}) | "
            f"Val: loss={val_metrics['loss']:.4f}, AUROC={val_metrics['auroc']:.4f}"
        )

        # Early stopping & checkpointing
        if val_metrics["auroc"] > best_val_auroc:
            best_val_auroc = val_metrics["auroc"]
            best_epoch = epoch + 1
            patience_counter = 0

            # Save checkpoint
            CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(CHECKPOINT_PATH))
            print(f"  → New best! Saved checkpoint (AUROC={best_val_auroc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch+1} (patience={EARLY_STOPPING_PATIENCE})")
                break

    total_time = time.time() - start_time
    print("─" * 70)
    print(f"Training complete in {total_time/60:.1f} minutes")
    print(f"Best val AUROC: {best_val_auroc:.4f} at epoch {best_epoch}")
    print()

    # Save history
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(str(HISTORY_PATH), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {HISTORY_PATH}")

    # Load best checkpoint for test evaluation
    print("\nLoading best checkpoint for test evaluation...")
    model.load_state_dict(torch.load(str(CHECKPOINT_PATH), map_location=device, weights_only=True))

    # Test evaluation
    print("\nTest set evaluation...")
    model.eval()
    all_y, all_p = [], []

    with torch.no_grad():
        for X, y, _ in test_loader:
            X = X.to(device)
            probs = torch.sigmoid(model(X))
            all_y.append(y.numpy())
            all_p.append(probs.cpu().numpy())

    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_p)

    test_auroc = roc_auc_score(y_true, y_prob)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    opt_thresh = thresholds[best_idx]
    y_pred = (y_prob >= opt_thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)

    print("─" * 70)
    print("TEST SET RESULTS")
    print("─" * 70)
    print(f"AUROC: {test_auroc:.4f}")
    print(f"Optimal threshold: {opt_thresh:.3f}")
    print("\nConfusion matrix:")
    print(f"  TN={tn:4d}  FP={fp:4d}")
    print(f"  FN={fn:4d}  TP={tp:4d}")
    print("\nMetrics:")
    print(f"  Sensitivity (recall): {sens:.3f}")
    print(f"  Specificity:          {spec:.3f}")
    print(f"  PPV (precision):      {ppv:.3f}")
    print(f"  NPV:                  {npv:.3f}")
    print()

    # Comparison with baseline
    baseline_auroc = 0.776
    improvement = test_auroc - baseline_auroc
    print("─" * 70)
    print("COMPARISON WITH BASELINE")
    print("─" * 70)
    print(f"Baseline (224×224, no CAM loss):  {baseline_auroc:.4f}")
    print(f"This model (384×384 + CAM loss): {test_auroc:.4f}")
    print(
        f"Improvement:                      {improvement:+.4f} ({improvement/baseline_auroc*100:+.1f}%)"
    )
    print()

    # Save test results
    test_results = {
        "auroc": round(float(test_auroc), 4),
        "optimal_threshold": round(float(opt_thresh), 3),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "metrics": {
            "sensitivity": round(float(sens), 3),
            "specificity": round(float(spec), 3),
            "ppv": round(float(ppv), 3),
            "npv": round(float(npv), 3),
        },
        "baseline_comparison": {
            "baseline_auroc": baseline_auroc,
            "improvement": round(float(improvement), 4),
            "improvement_pct": round(float(improvement / baseline_auroc * 100), 1),
        },
        "config": {
            "img_size": IMG_SIZE,
            "cam_loss_weight": CAM_LOSS_WEIGHT,
            "label_smoothing": LABEL_SMOOTHING,
            "cutmix_prob": CUTMIX_PROB,
            "epochs_trained": best_epoch,
            "best_val_auroc": round(float(best_val_auroc), 4),
        },
    }

    test_results_path = RESULTS_DIR / "ischemic_local_test_results.json"
    with open(str(test_results_path), "w") as f:
        json.dump(test_results, f, indent=2)
    print(f"Saved test results to {test_results_path}")

    print("\n" + "=" * 70)
    print("Training complete!")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
