#!/usr/bin/env python3
"""Build split-cache.ipynb — caches RSNA PatientID→split mapping."""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent / "split-cache.ipynb"


def to_lines(src):
    lines = src.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def md_cell(src):
    return {"cell_type": "markdown", "metadata": {}, "source": to_lines(src)}


def code_cell(src):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": to_lines(src),
        "execution_count": None,
        "outputs": [],
    }


cells = [
    md_cell(
        "# RSNA ICH: Patient Split Cache\n\nExtracts PatientID from 752K DICOM headers and saves a cached `ImageId,PatientID,split` CSV for reuse in future notebooks."
    ),
    code_cell(
        """from pathlib import Path
import pandas as pd
import pydicom
from concurrent.futures import ThreadPoolExecutor, as_completed
import time as _time

INPUT_ROOT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")

# Find RSNA data
LABELS_CSV = None
for csv in INPUT_ROOT.rglob("stage_2_train.csv"):
    LABELS_CSV = csv
    break
assert LABELS_CSV is not None, "RSNA data not found!"
dcm_dirs = [d for d in LABELS_CSV.parent.parent.rglob("*") if d.is_dir() and list(d.glob("ID_*.dcm"))[:1]]
DICOM_DIR = dcm_dirs[0] if dcm_dirs else LABELS_CSV.parent
print(f"Labels: {LABELS_CSV}")
print(f"DICOMs: {DICOM_DIR}")"""
    ),
    code_cell(
        """print("Parsing labels...")
df_labels = pd.read_csv(LABELS_CSV)
df_labels[["ID", "subtype"]] = df_labels["ID"].str.rsplit("_", n=1, expand=True)
df_labels["ImageId"] = df_labels["ID"].str.replace("ID_", "")
df_pivot = df_labels.pivot_table(
    index="ImageId", columns="subtype", values="Label", aggfunc="first"
).reset_index()
print(f"Total images: {len(df_pivot):,}")

print("Extracting PatientID from DICOM headers...")
t0 = _time.time()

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
            print(f"  Processed {i:,}/{len(image_ids):,}")

elapsed = _time.time() - t0
print(f"Done in {elapsed/60:.1f} min")
df_pivot["PatientID"] = df_pivot["ImageId"].map(patient_map)
df_pivot = df_pivot.dropna(subset=["PatientID"])
print(f"Images with PatientID: {len(df_pivot):,}")
print(f"Unique patients: {df_pivot['PatientID'].nunique():,}")"""
    ),
    code_cell(
        """# Deterministic split — MUST match existing notebooks exactly
unique_patients = sorted(df_pivot["PatientID"].unique())
n = len(unique_patients)
n_train, n_val = int(0.70 * n), int(0.15 * n)
patients_train = set(unique_patients[:n_train])
patients_val = set(unique_patients[n_train:n_train + n_val])
patients_test = set(unique_patients[n_train + n_val:])

def assign_split(pid):
    if pid in patients_train: return "train"
    if pid in patients_val: return "val"
    return "test"

df_pivot["split"] = df_pivot["PatientID"].apply(assign_split)

# Save compact CSV
df_out = df_pivot[["ImageId", "PatientID", "split"]].copy()
df_out.to_csv(OUTPUT_DIR / "rsna_patient_splits.csv", index=False)

# Verification
for s in ["train", "val", "test"]:
    count = (df_out["split"] == s).sum()
    patients = df_out[df_out["split"] == s]["PatientID"].nunique()
    print(f"  {s:5s}: {count:>7,} images ({patients:,} patients)")

import os
fsize = os.path.getsize(OUTPUT_DIR / "rsna_patient_splits.csv") / 1e6
print(f"\\nSaved rsna_patient_splits.csv ({fsize:.1f} MB)")"""
    ),
    code_cell(
        """print("Expected counts (from previous notebooks):")
print("  Train: 526,663 (13,256 patients)")
print("  Val:   111,637 (2,840 patients)")
print("  Test:  114,503 (2,842 patients)")
print("\\nIf counts match, the cache is consistent.")
print("Upload this CSV to the Kaggle dataset for use in future notebooks.")"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "cells": cells,
}

OUTPUT.write_text(json.dumps(nb, indent=1))
print(f"Generated {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")
