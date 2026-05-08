#!/usr/bin/env python3
"""
Build script for Phase D deep ensemble single-seed notebooks.
Optimized for speed: AMP, batch 128, cached splits, TTA.

Usage:
    python build_single_seed_notebook.py 123
    python build_single_seed_notebook.py 456
"""

import json
import sys
from pathlib import Path


def to_lines(src):
    """Convert source string to Kaggle-compatible list of lines."""
    lines = src.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def build_notebook(seed):
    """Generate notebook JSON for given seed."""

    cells = []

    # Cell 0: Title
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": to_lines(
                f"""# RSNA ICH Deep Ensemble - Seed {seed}

**Phase D: Deep Ensembles for Epistemic Uncertainty**

Training ONE DenseNet-121 model with seed={seed}. Optimizations:
- Mixed precision (AMP) for 2x speedup
- Batch size 128 (was 64)
- Cached patient splits (no DICOM scan)
- Test-time augmentation (horizontal flip)

Target: ~6-7h runtime (fits in 12h limit)."""
            ),
        }
    )

    # Cell 1: CUDA compat — detect GPU via nvidia-smi (no torch import), pip-install cu124 if P100.
    # Splitting into two cells is REQUIRED; reimporting torch in the same cell after
    # pip-install triggers "_has_torch_function already has a docstring".
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                """# --- Kaggle P100/T4 CUDA compat guard (MUST be first, before any torch import) ---
import subprocess, sys

def _gpu_name():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, timeout=10
        ).decode().strip()
        return out.splitlines()[0] if out else ""
    except Exception:
        return ""

_gpu = _gpu_name()
print(f"Detected GPU: {_gpu!r}")

_needs_downgrade = ("P100" in _gpu) or ("K80" in _gpu) or ("Tesla M" in _gpu)

if _needs_downgrade:
    print("Installing torch 2.5.1+cu124 (compat with sm_60)...")
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"], check=False)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps",
        "torch==2.5.1", "torchvision==0.20.1",
        "--index-url", "https://download.pytorch.org/whl/cu124"
    ])
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "filelock", "typing-extensions", "sympy", "networkx", "jinja2", "fsspec"
    ])
    print("cu124 install complete.  DO NOT import torch in this cell.")
else:
    print("GPU compatible with cu128; no downgrade needed.")"""
            ),
        }
    )

    # Cell 2: Imports + config
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                f"""import json, time as _time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torch.cuda.amp import autocast, GradScaler
import matplotlib
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
matplotlib.use('Agg')

SEED = {seed}
# Real kernel probe — matmul-only / `torch.zeros(1).cuda()` gives false-positive on P100+cu128
if torch.cuda.is_available():
    _conv = torch.nn.Conv2d(3, 3, 3).cuda()
    _x = torch.randn(1, 3, 8, 8, device='cuda')
    _y = F.relu(_conv(_x))
    _y.sum().item()
    print("CUDA kernel probe: OK")
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(DEVICE)
print(f"PyTorch: {{torch.__version__}}, Device: {{DEVICE}}")
if DEVICE == 'cuda':
    print(f"GPU: {{torch.cuda.get_device_name(0)}}")

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

LABEL_COLUMNS = ["epidural", "intraparenchymal", "intraventricular",
                 "subarachnoid", "subdural", "any"]
CT_WINDOWS = {{"brain": (40, 80), "subdural": (80, 200), "bone": (600, 2800)}}
INPUT_ROOT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")

print(f"Seed: {{SEED}}")"""
            ),
        }
    )

    # Cell 3: Data discovery + cached split
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                """# Find cached split
SPLIT_CSV = None
for p in INPUT_ROOT.rglob("rsna_patient_splits.csv"):
    SPLIT_CSV = p
    break

# Find RSNA data
LABELS_CSV = None
for csv in INPUT_ROOT.rglob("stage_2_train.csv"):
    LABELS_CSV = csv
    break
assert LABELS_CSV is not None, "No stage_2_train.csv found"
dcm_dirs = [d for d in LABELS_CSV.parent.parent.rglob("*") if d.is_dir() and list(d.glob("ID_*.dcm"))[:1]]
DICOM_DIR = dcm_dirs[0] if dcm_dirs else LABELS_CSV.parent
print(f"DICOM dir: {DICOM_DIR}")

print("Parsing labels...")
df_labels = pd.read_csv(LABELS_CSV)
df_labels[["ID", "subtype"]] = df_labels["ID"].str.rsplit("_", n=1, expand=True)
df_labels["ImageId"] = df_labels["ID"].str.replace("ID_", "")
df_pivot = df_labels.pivot_table(
    index="ImageId", columns="subtype", values="Label", aggfunc="first"
).reset_index()

if SPLIT_CSV is not None:
    print(f"Using cached split: {SPLIT_CSV}")
    df_split = pd.read_csv(SPLIT_CSV)
    df_pivot = df_pivot.merge(df_split[["ImageId", "split"]], on="ImageId", how="inner")
    df_train = df_pivot[df_pivot["split"] == "train"].reset_index(drop=True)
    df_val = df_pivot[df_pivot["split"] == "val"].reset_index(drop=True)
    df_test = df_pivot[df_pivot["split"] == "test"].reset_index(drop=True)
else:
    print("WARNING: No cached split, falling back to DICOM scan...")
    from concurrent.futures import ThreadPoolExecutor, as_completed
    def get_patient_id(img_id):
        try:
            dcm_path = DICOM_DIR / f"ID_{img_id}.dcm"
            if dcm_path.exists():
                ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
                return getattr(ds, "PatientID", None)
        except Exception:
            pass
        return None
    image_ids = df_pivot["ImageId"].tolist()
    patient_map = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(get_patient_id, img_id): img_id for img_id in image_ids}
        for i, future in enumerate(as_completed(futures), 1):
            img_id = futures[future]
            pid = future.result()
            if pid:
                patient_map[img_id] = pid
            if i % 50000 == 0:
                print(f"  {i:,}/{len(image_ids):,}")
    df_pivot["PatientID"] = df_pivot["ImageId"].map(patient_map)
    df_pivot = df_pivot.dropna(subset=["PatientID"])
    unique_patients = sorted(df_pivot["PatientID"].unique())
    n = len(unique_patients)
    n_train, n_val = int(0.70 * n), int(0.15 * n)
    patients_train = unique_patients[:n_train]
    patients_val = unique_patients[n_train:n_train+n_val]
    patients_test = unique_patients[n_train+n_val:]
    df_train = df_pivot[df_pivot["PatientID"].isin(patients_train)].reset_index(drop=True)
    df_val = df_pivot[df_pivot["PatientID"].isin(patients_val)].reset_index(drop=True)
    df_test = df_pivot[df_pivot["PatientID"].isin(patients_test)].reset_index(drop=True)

print(f"Train: {len(df_train):,}, Val: {len(df_val):,}, Test: {len(df_test):,}")"""
            ),
        }
    )

    # Cell 4: Dataset, Model, Loss
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                """def apply_ct_window(hu_pixels, window_center, window_width):
    lower = window_center - window_width / 2
    upper = window_center + window_width / 2
    windowed = np.clip(hu_pixels, lower, upper)
    return ((windowed - lower) / (upper - lower) * 255).astype(np.uint8)

def dicom_to_hu(dcm):
    pixels = dcm.pixel_array.astype(np.float32)
    intercept = getattr(dcm, "RescaleIntercept", 0)
    slope = getattr(dcm, "RescaleSlope", 1)
    return pixels * slope + intercept

def multi_window(hu_pixels, windows):
    channels = []
    for wc, ww in windows.values():
        channels.append(apply_ct_window(hu_pixels, wc, ww))
    return np.stack(channels, axis=-1)

class RSNADataset(Dataset):
    def __init__(self, df, dicom_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.dicom_dir = Path(dicom_dir)
        self.transform = transform
        self.label_cols = ["epidural", "intraparenchymal", "intraventricular",
                           "subarachnoid", "subdural", "any"]
        self.windows = {"brain": (40, 80), "subdural": (80, 200), "bone": (600, 2800)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["ImageId"]
        dcm_path = self.dicom_dir / f"ID_{img_id}.dcm"
        try:
            dcm = pydicom.dcmread(str(dcm_path))
            hu = dicom_to_hu(dcm)
            img_np = multi_window(hu, self.windows)
            img = Image.fromarray(img_np)
        except Exception:
            img = Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8))
        if self.transform:
            img = self.transform(img)
        labels = torch.tensor(row[self.label_cols].values.astype(np.float32))
        return img, labels

class MultiWindowDenseNet121(nn.Module):
    def __init__(self, num_classes=6, pretrained=True, dropout=0.5):
        super().__init__()
        self.densenet = models.densenet121(weights='IMAGENET1K_V1' if pretrained else None)
        num_ftrs = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        x = self.densenet(x)
        x = self.dropout(x)
        return self.fc(x)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        loss = focal_weight * bce
        return loss.mean()

print("Dataset, Model, Loss classes defined.")"""
            ),
        }
    )

    # Cell 5: DataLoaders
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                """train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = RSNADataset(df_train, DICOM_DIR, transform=train_transform)
val_dataset = RSNADataset(df_val, DICOM_DIR, transform=test_transform)
test_dataset = RSNADataset(df_test, DICOM_DIR, transform=test_transform)

BATCH_SIZE = 128  # doubled from 64 — AMP reduces memory
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Batch size: {BATCH_SIZE}")
print(f"Batches: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")"""
            ),
        }
    )

    # Cell 6: Training with AMP
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                """print("=" * 60)
print(f"Training DenseNet-121 seed={SEED} with AMP")
print("=" * 60)

model = MultiWindowDenseNet121(num_classes=6, pretrained=True, dropout=0.5).to(device)
criterion = FocalLoss(gamma=2.0, label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

MAX_EPOCHS = 15
total_steps = MAX_EPOCHS * len(train_loader)
warmup_steps = int(total_steps * 0.05)
current_step = 0

def warmup_lambda(step):
    if step < warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    return 1.0

warmup_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_lambda)
cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

# AMP scaler
scaler = GradScaler()

best_auroc = 0.0
patience_counter = 0
PATIENCE = 4
history = {'train_loss': [], 'val_loss': [], 'val_auroc': []}

print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Val AUROC':>12} {'Time':>8}")
print("-" * 55)

for epoch in range(MAX_EPOCHS):
    t0 = _time.time()

    # Train with AMP
    model.train()
    train_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast():
            logits = model(imgs)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if current_step < warmup_steps:
            warmup_sched.step()
        current_step += 1
        train_loss += loss.item()
    cosine_sched.step()
    train_loss /= len(train_loader)

    # Validate with AMP
    model.eval()
    val_loss = 0
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            with autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)
            val_loss += loss.item()
            all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    val_loss /= len(val_loader)
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_probs)

    aucs = []
    for i in range(6):
        if len(np.unique(y_true[:, i])) > 1:
            aucs.append(roc_auc_score(y_true[:, i], y_pred[:, i]))
    val_auroc = np.mean(aucs) if aucs else 0.0

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['val_auroc'].append(val_auroc)

    elapsed = _time.time() - t0
    print(f"{epoch+1:6d} {train_loss:12.4f} {val_loss:12.4f} {val_auroc:12.4f} {elapsed:7.0f}s")

    if val_auroc > best_auroc:
        best_auroc = val_auroc
        patience_counter = 0
        torch.save(model.state_dict(), OUTPUT_DIR / f"ensemble_seed{SEED}.pth")
        print(f"       -> Saved ensemble_seed{SEED}.pth (AUROC {best_auroc:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"       -> Early stopping at epoch {epoch+1}")
            break

print(f"\\nBest val AUROC: {best_auroc:.4f}")"""
            ),
        }
    )

    # Cell 7: Test evaluation with TTA
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                """print("=" * 60)
print("Evaluating on test set (with TTA)")
print("=" * 60)

model.load_state_dict(torch.load(OUTPUT_DIR / f"ensemble_seed{SEED}.pth", map_location=device, weights_only=True))
model.eval()

all_probs, all_labels = [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        with autocast():
            logits = model(imgs)
            logits_flip = model(torch.flip(imgs, dims=[3]))
        probs = torch.sigmoid(((logits + logits_flip) / 2).float()).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())

y_test = np.concatenate(all_labels)
y_pred = np.concatenate(all_probs)

def bootstrap_auroc(y_true, y_pred, n_boot=1000):
    n = len(y_true)
    rng = np.random.RandomState(42)
    aucs = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) > 1:
            aucs.append(roc_auc_score(y_true[idx], y_pred[idx]))
    aucs = np.array(aucs)
    return aucs.mean(), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)

print(f"\\nSeed {SEED} Test AUROC:")
results = {"seed": SEED, "best_val_auroc": float(best_auroc), "test_aurocs": {}}
for i, label in enumerate(LABEL_COLUMNS):
    if len(np.unique(y_test[:, i])) > 1:
        m, lo, hi = bootstrap_auroc(y_test[:, i], y_pred[:, i])
        results["test_aurocs"][label] = {"auroc": round(m, 4), "ci_lower": round(lo, 4), "ci_upper": round(hi, 4)}
        print(f"  {label:20s}: {m:.4f} [{lo:.4f}, {hi:.4f}]")
macro = np.mean([v["auroc"] for v in results["test_aurocs"].values()])
results["test_aurocs"]["macro"] = round(float(macro), 4)
print(f"  {'Macro':20s}: {macro:.4f}")
results["history"] = history"""
            ),
        }
    )

    # Cell 8: Save results + figures
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                """# ROC curve
fig, ax = plt.subplots(figsize=(8, 6))
for i, label in enumerate(LABEL_COLUMNS):
    fpr, tpr, _ = roc_curve(y_test[:, i], y_pred[:, i])
    auc_val = results["test_aurocs"].get(label, {}).get("auroc", 0)
    ax.plot(fpr, tpr, label=f"{label} ({auc_val:.3f})")
ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
ax.set_xlabel('FPR')
ax.set_ylabel('TPR')
ax.set_title(f'Seed {SEED} ROC Curves')
ax.legend(loc='lower right', fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / f"roc_seed{SEED}.pdf", dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_DIR / f"roc_seed{SEED}.png", dpi=150, bbox_inches='tight')
plt.close()

# Training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.plot(history['val_auroc'], 'b-o', markersize=4)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Val AUROC')
ax1.set_title(f'Seed {SEED} Val AUROC')
ax1.grid(True, alpha=0.3)
ax2.plot(history['train_loss'], 'b-o', markersize=4, label='Train')
ax2.plot(history['val_loss'], 'r-o', markersize=4, label='Val')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.set_title(f'Seed {SEED} Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / f"training_seed{SEED}.pdf", dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_DIR / f"training_seed{SEED}.png", dpi=150, bbox_inches='tight')
plt.close()

with open(OUTPUT_DIR / f"results_seed{SEED}.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved results_seed{SEED}.json")"""
            ),
        }
    )

    # Cell 9: Summary
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                """print("=" * 60)
print(f"SEED {SEED} COMPLETE")
print("=" * 60)
print(f"Best val AUROC: {best_auroc:.4f}")
print(f"Test macro AUROC: {macro:.4f}")
print("\\nOutputs:")
for p in sorted(OUTPUT_DIR.glob("*")):
    if p.is_file():
        size_mb = p.stat().st_size / (1024**2)
        print(f"  {p.name:30s} ({size_mb:6.1f} MB)")"""
            ),
        }
    )

    notebook = {
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {
                "name": "python",
                "version": "3.10.0",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": cells,
    }

    return notebook


def build_metadata(seed):
    """Generate kernel-metadata.json for given seed."""
    return {
        "id": f"jaimekruger/rsna-ich-ensemble-seed-{seed}",
        "title": f"RSNA ICH Ensemble Seed {seed}",
        "code_file": f"ensemble-seed-{seed}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "competition_sources": ["rsna-intracranial-hemorrhage-detection"],
        "dataset_sources": ["jaimekruger/rsna-ich-resnet50-checkpoint"],
        "kernel_sources": [],
        "category_ids": [],
    }


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 123

    output_dir = Path(__file__).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building notebook for seed {seed}...")

    # Generate notebook
    notebook = build_notebook(seed)
    notebook_path = output_dir / f"ensemble-seed-{seed}.ipynb"
    with open(notebook_path, "w") as f:
        json.dump(notebook, f, indent=2)
    print(f"  Created: {notebook_path}")

    # Generate metadata
    metadata = build_metadata(seed)
    metadata_path = output_dir / f"kernel-metadata-seed-{seed}.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Created: {metadata_path}")

    print("\nTo push to Kaggle:")
    print(f"  cd {output_dir}")
    print(f"  kaggle kernels push -p . -m kernel-metadata-seed-{seed}.json")


if __name__ == "__main__":
    main()
