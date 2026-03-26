#!/usr/bin/env python3
"""CAM method comparison for ISLES ischemic stroke ResNet-50.

Compares four Class Activation Mapping methods on ISLES-2022 test set:
1. GradCAM (Selvaraju et al. 2017) - standard gradient averaging
2. GradCAM++ (Chattopadhyay et al. 2018) - pixel-wise weighting for small objects
3. MultiLayer - fusion of layer3 (14x14) and layer4 (7x7) feature maps
4. EigenCAM (Muhammad & Yeasin 2020) - gradient-free SVD-based approach

Evaluates each method using:
- IoU at multiple thresholds (0.1, 0.2, 0.3, 0.5)
- Inside/outside activation ratio
- Pointing game accuracy (Zhang et al. 2018)
- Size-stratified analysis (small/medium/large lesions)

Outputs: PDF figure with best method, JSON results with method comparison.

Requirements: torch, nibabel, scipy, sklearn, matplotlib, numpy
Usage: python experiments/run_gradcam_isles.py
"""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.lines import Line2D
from scipy.ndimage import zoom as scipy_zoom
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models

# ── Configuration ──────────────────────────────────────────────────────
SEED = 42
IMG_SIZE = 224
SLICES_PER_VOL = 16
MIN_LESION_VOXELS = 100
BATCH_SIZE = 32

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Use the Kaggle-trained checkpoint (features.* keys, notebook architecture)
# The local models.py checkpoint (backbone.* keys) was never trained on ISLES
CHECKPOINT_PATH = Path("/tmp/isles-output/best_ischemic_resnet50.pth")
LOCAL_CHECKPOINT = (
    PROJECT_ROOT / "experiments" / "results" / "checkpoints" / "best_ischemic_resnet50_kaggle.pth"
)
FIGURES_DIR = PROJECT_ROOT / "experiments" / "figures"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

# Dataset paths — try local first, then /tmp download location
ISLES_CANDIDATES = [
    Path("/tmp/isles-data/ISLES-2022/ISLES-2022"),
    Path("/tmp/isles-data/ISLES-2022"),
    Path("/tmp/isles-data"),
]

torch.manual_seed(SEED)
np.random.seed(SEED)


# ── Model definition (must match Kaggle notebook checkpoint) ───────────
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


# ── Dataset ────────────────────────────────────────────────────────────
class SimpleDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32)
        return torch.tensor(img), torch.tensor(self.labels[idx])


# ── Helper functions ───────────────────────────────────────────────────
def resolve_nifti(p: Path) -> Path | None:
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


def load_and_preprocess(case: dict) -> tuple[list[np.ndarray], bool, str]:
    """Load a case and extract central slices as 3-channel images."""
    dwi_vol = nib.load(str(case["dwi"])).get_fdata().astype(np.float32)
    adc_vol = nib.load(str(case["adc"])).get_fdata().astype(np.float32)

    has_lesion = False
    if case["mask"]:
        mask_vol = nib.load(str(case["mask"])).get_fdata().astype(np.float32)
        has_lesion = mask_vol.sum() > MIN_LESION_VOXELS

    n_slices = dwi_vol.shape[2] if len(dwi_vol.shape) >= 3 else dwi_vol.shape[0]
    center = n_slices // 2
    half = SLICES_PER_VOL // 2
    start = max(0, center - half)
    end = min(n_slices, start + SLICES_PER_VOL)

    images = []
    for z in range(start, end):
        if len(dwi_vol.shape) >= 3:
            dwi_slice = dwi_vol[:, :, z]
            adc_slice = adc_vol[:, :, z]
        else:
            dwi_slice = dwi_vol[z]
            adc_slice = adc_vol[z]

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

    return images, has_lesion, case["sid"]


# ── Grad-CAM ──────────────────────────────────────────────────────────
def compute_gradcam(
    model: nn.Module, img_tensor: torch.Tensor, target_layer: nn.Module
) -> np.ndarray:
    """Compute Grad-CAM heatmap (Selvaraju et al. 2017).

    Returns (224, 224) array normalised to [0, 1].
    """
    model.eval()
    gradients: list[torch.Tensor] = []
    activations: list[torch.Tensor] = []

    def fwd_hook(module, inp, out):
        activations.append(out.detach())

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fh = target_layer.register_forward_hook(fwd_hook)
    bh = target_layer.register_full_backward_hook(bwd_hook)

    img_tensor = img_tensor.clone().requires_grad_(True)
    logits = model(img_tensor)  # already scalar from forward's squeeze(-1)
    model.zero_grad()
    logits.backward()

    fh.remove()
    bh.remove()

    grads = gradients[0]
    acts = activations[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()

    cmin, cmax = cam.min(), cam.max()
    cam = (cam - cmin) / (cmax - cmin) if cmax - cmin > 1e-8 else np.zeros_like(cam)
    return cam


def compute_gradcampp(
    model: nn.Module, img_tensor: torch.Tensor, target_layer: nn.Module
) -> np.ndarray:
    """Compute Grad-CAM++ heatmap (Chattopadhyay et al. 2018).

    Uses pixel-wise weighting: alpha = ReLU(grad)^2 / (2*grad^2 + sum(act * grad^3) + eps)
    Better for small objects and multiple instances.

    Returns (224, 224) array normalised to [0, 1].
    """
    model.eval()
    gradients: list[torch.Tensor] = []
    activations: list[torch.Tensor] = []

    def fwd_hook(module, inp, out):
        activations.append(out.detach())

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fh = target_layer.register_forward_hook(fwd_hook)
    bh = target_layer.register_full_backward_hook(bwd_hook)

    img_tensor = img_tensor.clone().requires_grad_(True)
    logits = model(img_tensor)
    model.zero_grad()
    logits.backward()

    fh.remove()
    bh.remove()

    grads = gradients[0]  # (1, C, H, W)
    acts = activations[0]

    # Grad-CAM++ weighting
    grad_2 = grads.pow(2)
    grad_3 = grads.pow(3)

    # Compute alpha: ReLU(grad)^2 / (2*grad^2 + sum(act * grad^3) + eps)
    alpha_num = F.relu(grad_2)
    alpha_denom = 2 * grad_2 + (acts * grad_3).sum(dim=(2, 3), keepdim=True) + 1e-8
    alpha = alpha_num / alpha_denom

    # Weight by ReLU(grad) and alpha
    weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()

    cmin, cmax = cam.min(), cam.max()
    cam = (cam - cmin) / (cmax - cmin) if cmax - cmin > 1e-8 else np.zeros_like(cam)
    return cam


def compute_multilayer_cam(model: nn.Module, img_tensor: torch.Tensor) -> np.ndarray:
    """Compute multi-layer CAM fusion from layer3 (14x14) and layer4 (7x7).

    Layer3 has higher spatial resolution, good for small lesions.
    Layer4 has higher semantic info, good for classification.

    Returns (224, 224) array normalised to [0, 1].
    """
    layer3 = model.features[6]  # 14x14 feature maps
    layer4 = model.features[7]  # 7x7 feature maps

    # Compute Grad-CAM for both layers
    cam3 = compute_gradcam(model, img_tensor, layer3)
    cam4 = compute_gradcam(model, img_tensor, layer4)

    # Average the two maps
    cam_fused = (cam3 + cam4) / 2.0

    return cam_fused


def compute_eigencam(
    model: nn.Module, img_tensor: torch.Tensor, target_layer: nn.Module
) -> np.ndarray:
    """Compute EigenCAM (Muhammad & Yeasin 2020).

    No gradients needed. Takes activations from target layer, runs SVD,
    takes first principal component (captures main visual patterns).
    Often better for fine-grained localization.

    Returns (224, 224) array normalised to [0, 1].
    """
    model.eval()
    activations: list[torch.Tensor] = []

    def fwd_hook(module, inp, out):
        activations.append(out.detach())

    fh = target_layer.register_forward_hook(fwd_hook)

    with torch.no_grad():
        _ = model(img_tensor)

    fh.remove()

    acts = activations[0]  # (1, C, H, W)
    b, c, h, w = acts.shape

    # Reshape to (C, H*W)
    acts_reshaped = acts.squeeze(0).reshape(c, h * w)

    # Run SVD and take first principal component
    try:
        U, S, V = torch.svd(acts_reshaped.T)  # (H*W, C)
        principal = V[:, 0]  # First principal component (C,)

        # Project activations onto principal component
        cam = (acts_reshaped.T @ principal).reshape(h, w)  # (H, W)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().cpu().numpy()
    except Exception:
        # If SVD fails, return zeros
        cam = np.zeros((IMG_SIZE, IMG_SIZE))

    cmin, cmax = cam.min(), cam.max()
    cam = (cam - cmin) / (cmax - cmin) if cmax - cmin > 1e-8 else np.zeros_like(cam)
    return cam


def load_mask_slice(case: dict, z_idx: int) -> np.ndarray | None:
    """Load a single mask slice resized to IMG_SIZE."""
    if case["mask"] is None:
        return None
    mask_vol = nib.load(str(case["mask"])).get_fdata().astype(np.float32)
    mask_slice = mask_vol[:, :, z_idx] if len(mask_vol.shape) >= 3 else mask_vol[z_idx]
    h, w = mask_slice.shape
    mask_resized = scipy_zoom(mask_slice, (IMG_SIZE / h, IMG_SIZE / w), order=0)
    return (mask_resized > 0).astype(np.float32)


def compute_iou(cam: np.ndarray, mask: np.ndarray, threshold: float = 0.5) -> float:
    cam_binary = (cam >= threshold).astype(np.float32)
    intersection = (cam_binary * mask).sum()
    union = ((cam_binary + mask) > 0).astype(np.float32).sum()
    return float(intersection / union) if union > 0 else 0.0


def pointing_game(cam: np.ndarray, mask: np.ndarray) -> float | None:
    """Does the CAM peak fall inside the lesion? (Zhang et al. 2018)"""
    if mask.sum() == 0:
        return None
    peak = np.unravel_index(cam.argmax(), cam.shape)
    return 1.0 if mask[peak[0], peak[1]] > 0 else 0.0


# ── Main ───────────────────────────────────────────────────────────────
def main():
    # Device selection: MPS > CUDA > CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Check/extract dataset
    isles_zip = Path("/tmp/isles-data/isles-2022-brain-stoke-dataset.zip")
    if isles_zip.exists():
        print(f"Extracting {isles_zip} ({isles_zip.stat().st_size / 1e9:.1f} GB)...")
        with zipfile.ZipFile(isles_zip, "r") as zf:
            zf.extractall(isles_zip.parent)
        isles_zip.unlink()
        print("Zip extracted and deleted.")

    isles_root = find_isles_root()
    print(f"ISLES root: {isles_root}")

    # Discover cases
    cases = discover_cases(isles_root)
    print(f"Found {len(cases)} cases ({sum(1 for c in cases if c['mask'])} with masks)")

    # Load all slices
    all_images: list[np.ndarray] = []
    all_labels: list[float] = []
    patient_ids: list[str] = []
    patient_labels: dict[str, float] = {}

    for i, case in enumerate(cases):
        try:
            imgs, is_ischemic, sid = load_and_preprocess(case)
            label = 1.0 if is_ischemic else 0.0
            for img in imgs:
                all_images.append(img)
                all_labels.append(label)
                patient_ids.append(sid)
            patient_labels[sid] = label
            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1}/{len(cases)} cases...")
        except Exception as e:
            print(f"  Skip {case['sid']}: {e}")

    all_images_arr = np.array(all_images, dtype=np.float16)
    all_labels_arr = np.array(all_labels, dtype=np.float32)
    n_pos = sum(1 for v in patient_labels.values() if v == 1.0)
    print(f"Loaded {len(all_images_arr)} slices from {len(patient_labels)} patients")
    print(f"Patients: {n_pos} ischemic, {len(patient_labels) - n_pos} normal")

    # Recreate the exact same split (same SEED=42 as Kaggle notebook)
    unique_pids = sorted(patient_labels.keys())
    unique_lbls = [patient_labels[p] for p in unique_pids]
    train_pids, temp_pids = train_test_split(
        unique_pids, test_size=0.3, stratify=unique_lbls, random_state=SEED
    )
    temp_lbls = [patient_labels[p] for p in temp_pids]
    _, test_pids = train_test_split(temp_pids, test_size=0.5, stratify=temp_lbls, random_state=SEED)
    test_pids_set = set(test_pids)

    # Extract test split
    test_idx = [i for i, p in enumerate(patient_ids) if p in test_pids_set]
    test_X = all_images_arr[test_idx]
    test_y = all_labels_arr[test_idx]

    print(f"Test set: {len(test_X)} slices from {len(test_pids)} patients")

    # Load model — prefer Kaggle-downloaded checkpoint
    ckpt = CHECKPOINT_PATH if CHECKPOINT_PATH.exists() else LOCAL_CHECKPOINT
    if not ckpt.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {CHECKPOINT_PATH} or {LOCAL_CHECKPOINT}. "
            "Run: kaggle kernels output jaimekruger/isles2022-ischemic-stroke-resnet50 -p /tmp/isles-output/"
        )
    print(f"\nLoading checkpoint: {ckpt}")
    model = IschemicStrokeResNet50(pretrained=False)
    # Load on CPU first, then move — avoids device mismatch issues
    state_dict = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # Run inference on test set (CPU for Grad-CAM hook compatibility)
    # MPS doesn't support full_backward_hook reliably, so use CPU for everything
    grad_device = torch.device("cpu")
    model.to(grad_device)
    print(f"Running inference on {grad_device} (Grad-CAM hooks need CPU)...")

    test_ds = SimpleDataset(test_X, test_y)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_y_list, all_p_list = [], []
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(grad_device)
            probs = torch.sigmoid(model(X)).cpu().numpy()
            all_y_list.append(y.numpy())
            all_p_list.append(probs)

    y_true = np.concatenate(all_y_list)
    y_prob = np.concatenate(all_p_list)

    # Evaluation
    test_auroc = roc_auc_score(y_true, y_prob)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    opt_thresh = thresholds[best_idx]
    y_pred = (y_prob >= opt_thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\nSlice-level AUROC: {test_auroc:.3f}")
    print(f"Optimal threshold: {opt_thresh:.3f}")
    print(f"Confusion matrix:\n{cm}")

    # ── Grad-CAM on test slices ────────────────────────────────────────
    target_layer = model.features[7]  # layer4

    # Build test slice info for z-index lookup
    test_slice_info = []
    for case in cases:
        if case["sid"] not in test_pids_set:
            continue
        dwi_vol = nib.load(str(case["dwi"])).get_fdata().astype(np.float32)
        n_slices = dwi_vol.shape[2] if len(dwi_vol.shape) >= 3 else dwi_vol.shape[0]
        center = n_slices // 2
        half = SLICES_PER_VOL // 2
        start = max(0, center - half)
        end = min(n_slices, start + SLICES_PER_VOL)
        for z in range(start, end):
            test_slice_info.append({"sid": case["sid"], "z": z, "case": case})

    tp_indices = np.where((y_true == 1) & (y_pred == 1))[0]
    fp_indices = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_indices = np.where((y_true == 1) & (y_pred == 0))[0]

    print(f"\nTP: {len(tp_indices)}, FP: {len(fp_indices)}, FN: {len(fn_indices)}")
    print(f"Test slice info entries: {len(test_slice_info)}")
    print("Running ALL CAM methods on TP slices with masks...")

    # Multi-threshold analysis: t=0.5 is too aggressive for small lesions
    THRESHOLDS = [0.1, 0.2, 0.3, 0.5]
    METHODS = ["GradCAM", "GradCAM++", "MultiLayer", "EigenCAM"]

    # Track metrics per method
    method_metrics = {
        method: {
            "iou_by_thresh": {t: [] for t in THRESHOLDS},
            "pointing_scores": [],
            "cam_inside_mask": [],
            "cam_outside_mask": [],
        }
        for method in METHODS
    }

    mask_sizes: list[float] = []  # fraction of image covered by mask (shared across methods)
    gradcam_examples: dict[str, list] = {"TP": [], "FP": [], "FN": []}  # Will use best method's CAM

    for idx in tp_indices:
        if idx >= len(test_slice_info):
            continue
        info = test_slice_info[idx]
        mask = load_mask_slice(info["case"], info["z"])
        if mask is None or mask.sum() == 0:
            continue

        img_tensor = torch.tensor(test_X[idx].astype(np.float32)).unsqueeze(0).to(grad_device)

        # Compute ALL CAM methods
        cams = {
            "GradCAM": compute_gradcam(model, img_tensor, target_layer),
            "GradCAM++": compute_gradcampp(model, img_tensor, target_layer),
            "MultiLayer": compute_multilayer_cam(model, img_tensor),
            "EigenCAM": compute_eigencam(model, img_tensor, target_layer),
        }

        # Evaluate each method
        for method, cam in cams.items():
            # Multi-threshold IoU
            for t in THRESHOLDS:
                method_metrics[method]["iou_by_thresh"][t].append(
                    compute_iou(cam, mask, threshold=t)
                )

            pg = pointing_game(cam, mask)
            if pg is not None:
                method_metrics[method]["pointing_scores"].append(pg)

            # Mean CAM activation inside vs outside mask
            method_metrics[method]["cam_inside_mask"].append(float(cam[mask > 0].mean()))
            method_metrics[method]["cam_outside_mask"].append(float(cam[mask == 0].mean()))

        # Track mask size (once per slice)
        mask_sizes.append(float(mask.sum()) / (IMG_SIZE * IMG_SIZE))

        # Pick best examples using GradCAM (standard method) at t=0.2 for visualization
        cam = cams["GradCAM"]
        best_iou = method_metrics["GradCAM"]["iou_by_thresh"][0.2][-1]
        if len(gradcam_examples["TP"]) < 4:
            gradcam_examples["TP"].append(
                {
                    "dwi": test_X[idx][0].astype(np.float32),
                    "cam": cam,
                    "mask": mask,
                    "prob": float(y_prob[idx]),
                    "iou": best_iou,
                }
            )
        else:
            # Replace worst example if this one is better
            worst_idx = min(range(4), key=lambda i: gradcam_examples["TP"][i]["iou"])
            if best_iou > gradcam_examples["TP"][worst_idx]["iou"]:
                gradcam_examples["TP"][worst_idx] = {
                    "dwi": test_X[idx][0].astype(np.float32),
                    "cam": cam,
                    "mask": mask,
                    "prob": float(y_prob[idx]),
                    "iou": best_iou,
                }

        n_done = len(method_metrics["GradCAM"]["iou_by_thresh"][0.2])
        if n_done % 50 == 0:
            print(f"  Processed {n_done} TP slices...")

    # Determine best method by mean IoU at t=0.2
    best_method = max(
        METHODS,
        key=lambda m: (
            np.mean(method_metrics[m]["iou_by_thresh"][0.2])
            if method_metrics[m]["iou_by_thresh"][0.2]
            else 0
        ),
    )
    print(f"\nBest method (by mean IoU at t=0.2): {best_method}")

    # Collect FP and FN examples using best method
    for category, indices in [("FP", fp_indices), ("FN", fn_indices)]:
        for idx in indices[:20]:
            if idx >= len(test_slice_info) or len(gradcam_examples[category]) >= 2:
                break
            info = test_slice_info[idx]
            mask = load_mask_slice(info["case"], info["z"])
            img_tensor = torch.tensor(test_X[idx].astype(np.float32)).unsqueeze(0).to(grad_device)

            # Use the best method for visualization
            if best_method == "GradCAM":
                cam = compute_gradcam(model, img_tensor, target_layer)
            elif best_method == "GradCAM++":
                cam = compute_gradcampp(model, img_tensor, target_layer)
            elif best_method == "MultiLayer":
                cam = compute_multilayer_cam(model, img_tensor)
            else:  # EigenCAM
                cam = compute_eigencam(model, img_tensor, target_layer)

            gradcam_examples[category].append(
                {
                    "dwi": test_X[idx][0].astype(np.float32),
                    "cam": cam,
                    "mask": mask if mask is not None else np.zeros((IMG_SIZE, IMG_SIZE)),
                    "prob": float(y_prob[idx]),
                    "iou": (
                        compute_iou(cam, mask, 0.5) if mask is not None and mask.sum() > 0 else None
                    ),
                }
            )

    # ── Report ─────────────────────────────────────────────────────────
    n_eval = len(method_metrics["GradCAM"]["iou_by_thresh"][0.2])
    print(f"\n{'=' * 70}")
    print("CAM METHOD COMPARISON")
    print(f"{'=' * 70}")
    print(f"TP slices with masks evaluated: {n_eval}")

    # ── Method comparison table ────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print(f"{'Method':<15} {'Mean IoU':>10} {'In/Out Ratio':>15} {'Pointing Game':>15}")
    print(f"{'─' * 70}")

    method_comparison_results = {}
    for method in METHODS:
        metrics = method_metrics[method]
        iou_scores = metrics["iou_by_thresh"][0.2]  # Use t=0.2 as reference
        mean_iou = float(np.mean(iou_scores)) if iou_scores else 0.0

        cam_in = metrics["cam_inside_mask"]
        cam_out = metrics["cam_outside_mask"]
        mean_in = np.mean(cam_in) if cam_in else 0.0
        mean_out = np.mean(cam_out) if cam_out else 1e-8
        ratio = mean_in / mean_out if mean_out > 0 else float("inf")

        pg_scores = metrics["pointing_scores"]
        pg_acc = float(np.mean(pg_scores)) if pg_scores else 0.0

        print(f"{method:<15} {mean_iou:>10.4f} {ratio:>14.2f}x {pg_acc:>14.1%}")

        method_comparison_results[method] = {
            "mean_iou_t0.2": round(mean_iou, 4),
            "inside_outside_ratio": round(ratio, 2),
            "pointing_game_accuracy": round(pg_acc, 4),
            "n_evaluated": len(iou_scores),
        }

    print(f"{'─' * 70}")
    print(
        f"\nBest method: {best_method} (IoU={method_comparison_results[best_method]['mean_iou_t0.2']:.4f})"
    )

    # Detailed report for best method
    print(f"\n{'=' * 70}")
    print(f"DETAILED ANALYSIS: {best_method}")
    print(f"{'=' * 70}")

    best_metrics = method_metrics[best_method]
    print("\nIoU by threshold:")
    best_thresh, best_mean_iou = 0.2, 0.0
    for t in THRESHOLDS:
        scores = best_metrics["iou_by_thresh"][t]
        if scores:
            m = np.mean(scores)
            print(
                f"  t={t}: Mean IoU={m:.3f} ± {np.std(scores):.3f}, "
                f"Median={np.median(scores):.3f}, "
                f">0.1: {sum(1 for x in scores if x > 0.1)}/{len(scores)}"
            )
            if m > best_mean_iou:
                best_mean_iou = m
                best_thresh = t

    print(f"\nBest threshold: t={best_thresh} (Mean IoU={best_mean_iou:.3f})")

    # Mean activation inside vs outside mask
    cam_inside_mask = best_metrics["cam_inside_mask"]
    cam_outside_mask = best_metrics["cam_outside_mask"]
    pointing_scores = best_metrics["pointing_scores"]

    if cam_inside_mask:
        mean_in = np.mean(cam_inside_mask)
        mean_out = np.mean(cam_outside_mask)
        ratio = mean_in / mean_out if mean_out > 0 else float("inf")
        print("\nCAM activation analysis:")
        print(f"  Mean CAM inside mask:  {mean_in:.4f}")
        print(f"  Mean CAM outside mask: {mean_out:.4f}")
        print(f"  Inside/outside ratio:  {ratio:.1f}x")

    if pointing_scores:
        hits = sum(1 for x in pointing_scores if x > 0)
        print(f"\nPointing game: {np.mean(pointing_scores):.3f} ({hits}/{len(pointing_scores)})")

    # ── Size-stratified analysis ───────────────────────────────────────
    # Key insight: large lesions are well-localised, small lesions are not
    if mask_sizes and best_metrics["iou_by_thresh"][0.2]:
        mask_arr = np.array(mask_sizes)
        iou_arr = np.array(best_metrics["iou_by_thresh"][0.2])
        inside_arr = np.array(cam_inside_mask)
        outside_arr = np.array(cam_outside_mask)
        pg_arr = np.array(pointing_scores) if pointing_scores else np.array([])

        # Stratify by lesion size: small (<5%), medium (5-15%), large (>15%)
        SIZE_BINS = [
            ("Small (<5%)", mask_arr < 0.05),
            ("Medium (5-15%)", (mask_arr >= 0.05) & (mask_arr < 0.15)),
            ("Large (>15%)", mask_arr >= 0.15),
        ]

        print(f"\n{'─' * 60}")
        print(f"SIZE-STRATIFIED ANALYSIS ({best_method}, IoU at t=0.2)")
        print(f"{'─' * 60}")
        print(f"{'Category':<20} {'n':>4} {'IoU':>8} {'In/Out':>8} {'PG':>8}")
        print(f"{'─' * 60}")

        size_strat_results = {}
        for name, sel in SIZE_BINS:
            n = sel.sum()
            if n == 0:
                continue
            mean_iou = float(iou_arr[sel].mean())
            in_mean = float(inside_arr[sel].mean())
            out_mean = float(outside_arr[sel].mean())
            ratio = in_mean / out_mean if out_mean > 0 else float("inf")
            pg_sel = pg_arr[sel[: len(pg_arr)]] if len(pg_arr) == len(mask_arr) else None
            pg_val = float(pg_sel.mean()) if pg_sel is not None and len(pg_sel) > 0 else None

            print(
                f"{name:<20} {n:>4} {mean_iou:>8.3f} {ratio:>7.1f}x " f"{pg_val:>7.1%}"
                if pg_val is not None
                else f"{name:<20} {n:>4} {mean_iou:>8.3f} {ratio:>7.1f}x {'N/A':>8}"
            )

            size_strat_results[name] = {
                "n": int(n),
                "mean_iou": round(mean_iou, 4),
                "cam_inside": round(in_mean, 4),
                "cam_outside": round(out_mean, 4),
                "inside_outside_ratio": round(ratio, 2),
                "pointing_game": round(pg_val, 4) if pg_val is not None else None,
            }

        # Correlation between mask size and IoU
        from scipy.stats import spearmanr

        rho, p_val = spearmanr(mask_arr, iou_arr)
        print(f"\nSpearman correlation (mask size vs IoU): rho={rho:.3f}, p={p_val:.4f}")

    # ── Generate figure ────────────────────────────────────────────────
    n_tp = min(4, len(gradcam_examples["TP"]))
    n_fp = min(1, len(gradcam_examples["FP"]))
    n_fn = min(1, len(gradcam_examples["FN"]))
    n_rows = n_tp + n_fp + n_fn

    if n_rows == 0:
        print("\nNo Grad-CAM examples to plot.")
        return

    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    col_titles = ["DWI Input", "Grad-CAM Heatmap", "Ground Truth Mask", "Overlay (CAM + Mask)"]
    row_idx = 0

    # True Positives
    for i in range(n_tp):
        ex = gradcam_examples["TP"][i]
        dwi, cam, mask = ex["dwi"], ex["cam"], ex["mask"]
        axes[row_idx, 0].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 0].set_ylabel(
            f"TP (p={ex['prob']:.2f})\nIoU={ex['iou']:.3f}",
            fontsize=10,
            weight="bold",
            color="green",
        )
        axes[row_idx, 1].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 1].imshow(cam, cmap="jet", alpha=0.5, aspect="equal")
        axes[row_idx, 2].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 2].imshow(mask, cmap="Reds", alpha=0.5, aspect="equal")
        axes[row_idx, 3].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 3].contour(cam, levels=[0.5], colors=["yellow"], linewidths=2)
        axes[row_idx, 3].contour(mask, levels=[0.5], colors=["red"], linewidths=2)
        for c in range(4):
            axes[row_idx, c].axis("off")
            if row_idx == 0:
                axes[row_idx, c].set_title(col_titles[c], fontsize=12, weight="bold")
        row_idx += 1

    # False Positives
    for i in range(n_fp):
        ex = gradcam_examples["FP"][i]
        dwi, cam, mask = ex["dwi"], ex["cam"], ex["mask"]
        axes[row_idx, 0].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 0].set_ylabel(
            f"FP (p={ex['prob']:.2f})", fontsize=10, weight="bold", color="red"
        )
        axes[row_idx, 1].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 1].imshow(cam, cmap="jet", alpha=0.5, aspect="equal")
        axes[row_idx, 2].imshow(dwi, cmap="gray", aspect="equal")
        if mask.sum() > 0:
            axes[row_idx, 2].imshow(mask, cmap="Reds", alpha=0.5, aspect="equal")
        else:
            axes[row_idx, 2].text(
                IMG_SIZE // 2,
                IMG_SIZE // 2,
                "No lesion",
                ha="center",
                va="center",
                fontsize=11,
                color="white",
                bbox={"boxstyle": "round", "facecolor": "black", "alpha": 0.7},
            )
        axes[row_idx, 3].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 3].contour(cam, levels=[0.5], colors=["yellow"], linewidths=2)
        for c in range(4):
            axes[row_idx, c].axis("off")
        row_idx += 1

    # False Negatives
    for i in range(n_fn):
        ex = gradcam_examples["FN"][i]
        dwi, cam, mask = ex["dwi"], ex["cam"], ex["mask"]
        axes[row_idx, 0].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 0].set_ylabel(
            f"FN (p={ex['prob']:.2f})", fontsize=10, weight="bold", color="orange"
        )
        axes[row_idx, 1].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 1].imshow(cam, cmap="jet", alpha=0.5, aspect="equal")
        axes[row_idx, 2].imshow(dwi, cmap="gray", aspect="equal")
        if mask.sum() > 0:
            axes[row_idx, 2].imshow(mask, cmap="Reds", alpha=0.5, aspect="equal")
        axes[row_idx, 3].imshow(dwi, cmap="gray", aspect="equal")
        axes[row_idx, 3].contour(cam, levels=[0.5], colors=["yellow"], linewidths=2)
        if mask.sum() > 0:
            axes[row_idx, 3].contour(mask, levels=[0.5], colors=["red"], linewidths=2)
        for c in range(4):
            axes[row_idx, c].axis("off")
        row_idx += 1

    legend_elements = [
        Line2D([0], [0], color="yellow", linewidth=2, label=f"{best_method} (t=0.5)"),
        Line2D([0], [0], color="red", linewidth=2, label="Ground truth mask"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=2,
        fontsize=11,
        bbox_to_anchor=(0.5, -0.02),
    )

    if cam_inside_mask:
        summary = (
            f"{best_method} Localisation: Mean IoU={best_mean_iou:.3f} (t={best_thresh}), "
            f"CAM inside/outside={np.mean(cam_inside_mask)/max(np.mean(cam_outside_mask), 1e-8):.1f}x "
            f"(n={n_eval} TP slices)"
        )
    else:
        summary = f"{best_method} Localisation"

    plt.suptitle(summary, fontsize=13, weight="bold", y=1.01)
    plt.tight_layout()

    output_path = FIGURES_DIR / "isles_gradcam.pdf"
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {output_path}")

    # ── Save JSON results ──────────────────────────────────────────────
    # Build IoU results per threshold for best method
    iou_results = {}
    for t in THRESHOLDS:
        scores = best_metrics["iou_by_thresh"][t]
        if scores:
            iou_results[f"t_{t}"] = {
                "mean_iou": round(float(np.mean(scores)), 4),
                "median_iou": round(float(np.median(scores)), 4),
                "std_iou": round(float(np.std(scores)), 4),
                "iou_above_0.1_pct": round(
                    100 * sum(1 for x in scores if x > 0.1) / len(scores), 1
                ),
                "iou_above_0.3_pct": round(
                    100 * sum(1 for x in scores if x > 0.3) / len(scores), 1
                ),
            }

    gradcam_results = {
        "n_tp_slices_evaluated": n_eval,
        "best_method": best_method,
        "method_comparison": method_comparison_results,
        "best_threshold": best_thresh,
        "best_mean_iou": round(best_mean_iou, 4),
        "iou_by_threshold": iou_results,
        "cam_mean_inside_mask": (
            round(float(np.mean(cam_inside_mask)), 4) if cam_inside_mask else None
        ),
        "cam_mean_outside_mask": (
            round(float(np.mean(cam_outside_mask)), 4) if cam_outside_mask else None
        ),
        "cam_inside_outside_ratio": (
            round(float(np.mean(cam_inside_mask) / max(np.mean(cam_outside_mask), 1e-8)), 2)
            if cam_inside_mask
            else None
        ),
        "pointing_game_accuracy": (
            round(float(np.mean(pointing_scores)), 4) if pointing_scores else None
        ),
        "pointing_game_n": len(pointing_scores),
        "size_stratified": size_strat_results if mask_sizes else None,
        "spearman_rho": round(float(rho), 3) if mask_sizes else None,
        "spearman_p": round(float(p_val), 6) if mask_sizes else None,
        "target_layer": "layer4 (model.features[7]) for single-layer methods, layer3+layer4 for MultiLayer",
        "reference": "Selvaraju et al. (2017) Grad-CAM; Chattopadhyay et al. (2018) Grad-CAM++; Zhang et al. (2018) Pointing Game; Muhammad & Yeasin (2020) EigenCAM",
    }

    json_path = RESULTS_DIR / "isles_gradcam_results.json"
    with open(str(json_path), "w") as f:
        json.dump(gradcam_results, f, indent=2)
    print(f"Saved {json_path}")

    # Also update existing ischemic_results.json if it exists
    existing_json = RESULTS_DIR / "ischemic" / "ischemic_results.json"
    if not existing_json.exists():
        existing_json = RESULTS_DIR / "ischemic_results.json"
    if existing_json.exists():
        with open(str(existing_json)) as f:
            existing = json.load(f)
        existing["gradcam"] = gradcam_results
        with open(str(existing_json), "w") as f:
            json.dump(existing, f, indent=2)
        print(f"Updated {existing_json} with Grad-CAM results")


if __name__ == "__main__":
    main()
