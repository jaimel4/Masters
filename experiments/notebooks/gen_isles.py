"""Generate ISLES 2022 Kaggle notebook."""

import json

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.split("\n")})


def code(src):
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "source": src.split("\n"),
            "outputs": [],
            "execution_count": None,
        }
    )


# Cell 1: Title
md(
    "# ISLES 2022: Ischemic Stroke Detection (ResNet-50)\n\nTrain a ResNet-50 binary classifier for ischemic stroke detection on MRI.\n- Dataset: ISLES 2022 (400 multi-centre cases, DWI + ADC)\n- Model: ResNet-50 with 3-channel pseudo-RGB (DWI, ADC, DWI−ADC)\n- Evaluation: AUROC with bootstrap CIs, confusion matrix"
)

# Cell 2: Imports
code(
    """import os, json, time, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
import nibabel as nib
from scipy.ndimage import zoom as scipy_zoom

warnings.filterwarnings('ignore')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)"""
)

# Cell 3: Discover dataset
code(
    """# Discover ISLES 2022 cases on Kaggle
INPUT = Path('/kaggle/input/isles-2022-brain-stoke-dataset')
ISLES_ROOT = None
for candidate in [INPUT / 'ISLES-2022' / 'ISLES-2022', INPUT / 'ISLES-2022', INPUT]:
    if (candidate / 'derivatives').exists():
        ISLES_ROOT = candidate
        break
assert ISLES_ROOT is not None, f"Cannot find ISLES root in {INPUT}"
print(f"ISLES root: {ISLES_ROOT}")

def resolve_nifti(p):
    \"\"\"Handle Kaggle quirk where *.nii can be a directory containing the real file.\"\"\"
    p = Path(p)
    if p.is_file():
        return p
    if p.is_dir():
        nii_files = list(p.glob('*.nii')) + list(p.glob('*.nii.gz'))
        if nii_files:
            return nii_files[0]
    # Try .gz variant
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
        # Find DWI and ADC
        dwi_candidates = list(dwi_dir.glob(f'*_dwi.nii*'))
        adc_candidates = list(dwi_dir.glob(f'*_adc.nii*'))
        if not dwi_candidates or not adc_candidates:
            continue
        dwi_path = resolve_nifti(dwi_candidates[0])
        adc_path = resolve_nifti(adc_candidates[0])
        # Find mask
        mask_path = None
        mask_dir = deriv / sid / ses_dir.name
        if mask_dir.exists():
            mask_candidates = list(mask_dir.glob('*_msk.nii*'))
            if mask_candidates:
                mask_path = resolve_nifti(mask_candidates[0])
        if dwi_path and adc_path:
            cases.append({'sid': sid, 'dwi': dwi_path, 'adc': adc_path, 'mask': mask_path})

print(f"Found {len(cases)} cases ({sum(1 for c in cases if c['mask'])} with masks)")
print(f"First case: {cases[0]['sid']}")"""
)

# Cell 4: Load and preprocess
code(
    """# Load volumes, extract central slices, create 3-channel images
IMG_SIZE = 224
SLICES_PER_VOL = 32
MIN_LESION_VOXELS = 100  # ~1mL threshold

def load_and_preprocess(case):
    \"\"\"Load DWI+ADC, create 3-channel slices, derive labels from mask.\"\"\"
    dwi_vol = nib.load(str(case['dwi'])).get_fdata().astype(np.float32)
    adc_vol = nib.load(str(case['adc'])).get_fdata().astype(np.float32)

    # Load mask if available
    has_lesion = False
    mask_vol = None
    if case['mask']:
        mask_vol = nib.load(str(case['mask'])).get_fdata().astype(np.float32)
        has_lesion = mask_vol.sum() > MIN_LESION_VOXELS

    # Get central slices (axial = last dim typically)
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

        # Normalize to [0, 1]
        def norm(x):
            mn, mx = x.min(), x.max()
            return (x - mn) / (mx - mn + 1e-8)

        dwi_n = norm(dwi_slice)
        adc_n = norm(adc_slice)
        derived = np.clip(dwi_n - adc_n, 0, 1)

        # Resize to IMG_SIZE x IMG_SIZE
        h, w = dwi_n.shape
        zh, zw = IMG_SIZE / h, IMG_SIZE / w
        dwi_r = scipy_zoom(dwi_n, (zh, zw), order=1)
        adc_r = scipy_zoom(adc_n, (zh, zw), order=1)
        der_r = scipy_zoom(derived, (zh, zw), order=1)

        img = np.stack([dwi_r, adc_r, der_r], axis=0)  # (3, 224, 224)
        images.append(img)

    return images, has_lesion, case['sid']

# Process all cases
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

all_images = np.array(all_images, dtype=np.float32)
all_labels = np.array(all_labels, dtype=np.float32)
n_pos = sum(1 for v in patient_labels.values() if v == 1.0)
n_neg = len(patient_labels) - n_pos
print(f"\\nLoaded {len(all_images)} slices from {len(patient_labels)} patients")
print(f"Patients: {n_pos} ischemic, {n_neg} normal")"""
)

with open(
    "/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/ISLES_Ischemic_Training.ipynb",
    "w",
) as f:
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
