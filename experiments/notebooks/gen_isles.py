"""Generate ISLES 2022 Kaggle notebook (v6 — improved training)."""

import json

cells = []


def md(src):
    lines = [line + "\n" for line in src.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")  # last line no trailing newline
    cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})


def code(src):
    lines = [line + "\n" for line in src.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "source": lines,
            "outputs": [],
            "execution_count": None,
        }
    )


# Cell 1: Title
md(
    """# ISLES 2022: Ischemic Stroke Detection (ResNet-50 v2)

Train a ResNet-50 binary classifier for ischemic stroke detection on MRI.
- Dataset: ISLES 2022 (250 multi-centre cases, DWI + ADC)
- Model: ResNet-50 with frozen early layers, dropout, focal loss
- Augmentation: random flip, rotation, intensity jitter
- Evaluation: AUROC with bootstrap CIs, confusion matrix"""
)

# Cell 2: Imports
code(
    """import os, json, time, warnings, subprocess, zipfile, gc
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms
import nibabel as nib
from scipy.ndimage import zoom as scipy_zoom

warnings.filterwarnings('ignore')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True"""
)

# Cell 3: Discover dataset (with download fallback)
code(
    """# Discover ISLES 2022 cases on Kaggle
# First check if dataset is mounted; if not, download it
INPUT = Path('/kaggle/input/isles-2022-brain-stoke-dataset')
DATASET_SLUG = 'orvile/isles-2022-brain-stoke-dataset'

print("=== Checking dataset availability ===")
if INPUT.exists():
    print(f"Dataset mounted at {INPUT}")
else:
    print(f"Dataset NOT mounted at {INPUT}")
    print("Available inputs:", os.listdir('/kaggle/input/') if Path('/kaggle/input/').exists() else 'NONE')
    print(f"Downloading {DATASET_SLUG} via kaggle API...")
    dl_dir = Path('/tmp/isles-data')
    dl_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'kaggle', 'datasets', 'download', DATASET_SLUG,
        '-p', str(dl_dir)
    ], check=True)
    # Extract and delete zip to save disk space
    zip_path = dl_dir / 'isles-2022-brain-stoke-dataset.zip'
    if zip_path.exists():
        print(f"Extracting {zip_path} ({zip_path.stat().st_size / 1e9:.1f} GB)...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(dl_dir)
        zip_path.unlink()
        print("Zip deleted to save space.")
    print("Download complete. Contents:", os.listdir(str(dl_dir)))
    INPUT = dl_dir

# Show directory structure for debugging
print("\\n=== Dataset structure ===")
for item in sorted(INPUT.iterdir()):
    print(f"  {item.name}/" if item.is_dir() else f"  {item.name}")
    if item.is_dir():
        for sub in sorted(item.iterdir())[:5]:
            print(f"    {sub.name}/" if sub.is_dir() else f"    {sub.name}")
            if sub.is_dir():
                for sub2 in sorted(sub.iterdir())[:3]:
                    print(f"      {sub2.name}/" if sub2.is_dir() else f"      {sub2.name}")

# Find ISLES root (directory containing 'derivatives' and 'sub-strokecase*')
ISLES_ROOT = None
for candidate in [INPUT / 'ISLES-2022' / 'ISLES-2022', INPUT / 'ISLES-2022', INPUT]:
    if candidate.exists() and (candidate / 'derivatives').exists():
        ISLES_ROOT = candidate
        break

# Fallback: walk the tree
if ISLES_ROOT is None:
    for root, dirs, files in os.walk(str(INPUT)):
        if 'derivatives' in dirs:
            ISLES_ROOT = Path(root)
            break

assert ISLES_ROOT is not None, f"Cannot find ISLES root with derivatives/ in {INPUT}"
print(f"\\nISLES root: {ISLES_ROOT}")

def resolve_nifti(p):
    p = Path(p)
    if p.is_file():
        return p
    if p.is_dir():
        nii_files = list(p.glob('*.nii')) + list(p.glob('*.nii.gz'))
        if nii_files:
            return nii_files[0]
    gz = Path(str(p) + '.gz')
    if gz.is_file():
        return gz
    return None

cases = []
deriv = ISLES_ROOT / 'derivatives'
for subj_dir in sorted(ISLES_ROOT.iterdir()):
    if not subj_dir.is_dir() or not subj_dir.name.startswith('sub-'):
        continue
    sid = subj_dir.name
    for ses_dir in sorted(subj_dir.iterdir()):
        if not ses_dir.is_dir():
            continue
        dwi_dir = ses_dir / 'dwi' if (ses_dir / 'dwi').exists() else ses_dir
        dwi_candidates = list(dwi_dir.glob('*_dwi.nii*'))
        adc_candidates = list(dwi_dir.glob('*_adc.nii*'))
        if not dwi_candidates or not adc_candidates:
            continue
        dwi_path = resolve_nifti(dwi_candidates[0])
        adc_path = resolve_nifti(adc_candidates[0])
        mask_path = None
        mask_dir = deriv / sid / ses_dir.name
        if mask_dir.exists():
            mask_candidates = list(mask_dir.glob('*_msk.nii*'))
            if mask_candidates:
                mask_path = resolve_nifti(mask_candidates[0])
        if dwi_path and adc_path:
            cases.append({'sid': sid, 'dwi': dwi_path, 'adc': adc_path, 'mask': mask_path})

print(f"Found {len(cases)} cases ({sum(1 for c in cases if c['mask'])} with masks)")
if cases:
    print(f"First case: {cases[0]['sid']}")"""
)

# Cell 4: Load and preprocess
code(
    """# Load volumes, extract central slices, create 3-channel images
IMG_SIZE = 224
SLICES_PER_VOL = 16  # More slices for better coverage
MIN_LESION_VOXELS = 100

def load_and_preprocess(case):
    dwi_vol = nib.load(str(case['dwi'])).get_fdata().astype(np.float32)
    adc_vol = nib.load(str(case['adc'])).get_fdata().astype(np.float32)

    has_lesion = False
    if case['mask']:
        mask_vol = nib.load(str(case['mask'])).get_fdata().astype(np.float32)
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

    return images, has_lesion, case['sid']

all_images = []
all_labels = []
patient_ids = []
patient_labels = {}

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

all_images = np.array(all_images, dtype=np.float16)
all_labels = np.array(all_labels, dtype=np.float32)
n_pos = sum(1 for v in patient_labels.values() if v == 1.0)
n_neg = len(patient_labels) - n_pos
mem_gb = all_images.nbytes / 1e9
print(f"\\nLoaded {len(all_images)} slices from {len(patient_labels)} patients ({mem_gb:.1f} GB)")
print(f"Patients: {n_pos} ischemic, {n_neg} normal")"""
)

NB_PATH = "/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/ISLES_Ischemic_Training.ipynb"
with open(NB_PATH, "w") as f:
    json.dump(
        {
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.10.0"},
            },
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": cells,
        },
        f,
        indent=1,
    )
print(f"Wrote {len(cells)} cells (part 1)")
