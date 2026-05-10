#!/usr/bin/env python3
"""
Build Phase B shift characterisation feature-extraction notebook.

Runs on Kaggle. For both RSNA (sampled 5K test slices) and CQ500 (all studies):
  - Samples HU pixel values (brain-window range) for distributional comparison
  - Extracts DenseNet-121 penultimate-layer features (1024-d) via forward hook
  - Records per-slice labels and study IDs

Outputs: rsna_shift_features.npz, cq500_shift_features.npz

Downstream: analyze_shift.py (local) consumes NPZs and produces KL/Wasserstein,
label-shift table, t-SNE plot, and A-distance.
"""
import json
from pathlib import Path


def to_lines(src: str) -> list[str]:
    """Kaggle expects list-of-lines, not string."""
    lines = src.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": to_lines(src)}


def code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_lines(src),
    }


def build():
    cells = []

    cells.append(
        md_cell(
            "# Phase B: RSNA vs CQ500 Shift Characterisation — Feature Extraction\n"
            "\n"
            "Extracts HU samples, DenseNet-121 penultimate features, and labels from\n"
            "both domains. Downstream analysis (KL/Wasserstein divergence, t-SNE,\n"
            "A-distance) runs locally on the exported NPZ files.\n"
            "\n"
            "**Time budget**: ~30 min (sampling-based, no training)."
        )
    )

    # --- Cell 1: GPU detection via nvidia-smi + pip install cu124 torch.
    # CRITICAL: Do NOT import torch anywhere in this cell. The
    # del-sys.modules-then-re-import-torch pattern breaks torch C extensions
    # ('_has_torch_function already has a docstring'). Reference: MEMORY.md
    # gotcha #10, fix pattern from phase-c-aleatoric/aleatoric-eval.ipynb.
    cells.append(
        code_cell(
            "import subprocess\n"
            "import sys\n"
            "import re\n"
            "\n"
            "# CQ500 DICOMs use JPEG Lossless codec\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n"
            "                       'pylibjpeg', 'pylibjpeg-libjpeg'])\n"
            "\n"
            "# Detect GPU compute capability via nvidia-smi, NOT torch (torch\n"
            "# must not be imported in this cell).\n"
            "def _nvidia_smi_compute_cap():\n"
            "    try:\n"
            "        out = subprocess.check_output(\n"
            "            ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],\n"
            "            text=True).strip()\n"
            "        m = re.match(r'(\\d+)\\.(\\d+)', out)\n"
            "        if m:\n"
            "            return int(m.group(1)), int(m.group(2))\n"
            "    except Exception as e:\n"
            "        print(f'nvidia-smi probe failed: {e}')\n"
            "    return None\n"
            "\n"
            "cap = _nvidia_smi_compute_cap()\n"
            "print(f'Detected GPU compute capability: {cap}')\n"
            "\n"
            "if cap is not None and cap[0] < 7:\n"
            "    print(f'sm_{cap[0]}{cap[1]} needs cu124 downgrade; uninstalling torchaudio then installing torch 2.5.1+cu124...')\n"
            "    # torchaudio pins torch >= 2.10 on default Kaggle images; must uninstall first\n"
            "    subprocess.call([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchaudio'])\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',\n"
            "        'torch==2.5.1', 'torchvision==0.20.1',\n"
            "        '--index-url', 'https://download.pytorch.org/whl/cu124'])\n"
            "    print('cu124 install done; continuing to fresh torch import in next cell.')\n"
            "else:\n"
            "    print('GPU compatible with default cu128; skipping downgrade.')\n"
        )
    )

    # --- Cell 2: Fresh torch import + CUDA probe (separate cell on purpose) ---
    cells.append(
        code_cell(
            "import torch\n"
            "import torch.nn.functional as _F\n"
            "\n"
            "print(f'torch={torch.__version__}  cuda={torch.cuda.is_available()}')\n"
            "if torch.cuda.is_available():\n"
            "    # Real kernel probe: small conv + relu actually exercises cuDNN.\n"
            "    conv = torch.nn.Conv2d(3, 3, 3).cuda()\n"
            "    x = torch.randn(1, 3, 8, 8, device='cuda')\n"
            "    _F.relu(conv(x)).sum().item()\n"
            "    print(f'CUDA probe OK  gpu={torch.cuda.get_device_name(0)}')\n"
        )
    )

    # --- Cell 2: Imports + path discovery ---
    cells.append(
        code_cell(
            "import numpy as np\n"
            "import pandas as pd\n"
            "import pydicom\n"
            "import torch\n"
            "import torch.nn as nn\n"
            "import torch.nn.functional as F\n"
            "from pathlib import Path\n"
            "from torchvision import models\n"
            "from tqdm import tqdm\n"
            "import warnings\n"
            "warnings.filterwarnings('ignore')\n"
            "\n"
            "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "print(f'Device: {DEVICE}')\n"
            "\n"
            "INPUT_ROOT = Path('/kaggle/input')\n"
            "OUT = Path('/kaggle/working')\n"
            "OUT.mkdir(exist_ok=True)\n"
            "\n"
            "# Discover DenseNet-121 checkpoint\n"
            "CKPT = next(INPUT_ROOT.rglob('best_densenet121_ich.pth'), None)\n"
            "assert CKPT is not None, 'DenseNet-121 checkpoint not found'\n"
            "print(f'Checkpoint: {CKPT}')\n"
            "\n"
            "# Discover RSNA paths (competition mount)\n"
            "RSNA_LABELS = next(INPUT_ROOT.rglob('stage_2_train.csv'), None)\n"
            "assert RSNA_LABELS is not None, 'RSNA labels not found'\n"
            "# DICOM dir: deepest dir with ID_*.dcm\n"
            "RSNA_DCM_DIR = None\n"
            "for d in RSNA_LABELS.parent.parent.rglob('*'):\n"
            "    if d.is_dir() and next(d.glob('ID_*.dcm'), None):\n"
            "        RSNA_DCM_DIR = d; break\n"
            "assert RSNA_DCM_DIR is not None, 'RSNA DICOM dir not found'\n"
            "print(f'RSNA labels: {RSNA_LABELS}')\n"
            "print(f'RSNA DICOM dir: {RSNA_DCM_DIR}')\n"
            "\n"
            "# RSNA patient split cache (test set only)\n"
            "SPLIT_CSV = next(INPUT_ROOT.rglob('rsna_patient_splits.csv'), None)\n"
            "assert SPLIT_CSV is not None, 'Split CSV not found'\n"
            "print(f'Splits: {SPLIT_CSV}')\n"
            "\n"
            "# Discover CQ500 dir (has ICH/ and Normal/ subdirs)\n"
            "CQ500_DIR = None\n"
            "for d in INPUT_ROOT.rglob('ICH'):\n"
            "    if d.is_dir() and (d.parent / 'Normal').is_dir():\n"
            "        CQ500_DIR = d.parent; break\n"
            "assert CQ500_DIR is not None, 'CQ500 dir not found'\n"
            "print(f'CQ500: {CQ500_DIR}')\n"
        )
    )

    # --- Cell 3: Preprocessing + model with feature hook ---
    cells.append(
        code_cell(
            "# Multi-window CT preprocessing (matches training pipeline)\n"
            "CT_WINDOWS = {'brain': (40, 80), 'subdural': (80, 200), 'bone': (600, 2800)}\n"
            "IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)\n"
            "IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)\n"
            "\n"
            "def dicom_to_hu(dcm):\n"
            "    try:\n"
            "        arr = dcm.pixel_array.astype(np.float32)\n"
            "    except Exception:\n"
            "        return None\n"
            "    slope = float(getattr(dcm, 'RescaleSlope', 1.0))\n"
            "    intercept = float(getattr(dcm, 'RescaleIntercept', 0.0))\n"
            "    return arr * slope + intercept\n"
            "\n"
            "def apply_window(hu, c, w):\n"
            "    lo, hi = c - w / 2, c + w / 2\n"
            "    return ((np.clip(hu, lo, hi) - lo) / max(hi - lo, 1)).astype(np.float32)\n"
            "\n"
            "def multi_window(hu):\n"
            "    return np.stack([apply_window(hu, c, w) for c, w in CT_WINDOWS.values()])\n"
            "\n"
            "def hu_to_tensor(hu, size=224):\n"
            "    mw = torch.from_numpy(multi_window(hu))\n"
            "    if mw.shape[1] != size or mw.shape[2] != size:\n"
            "        mw = F.interpolate(mw.unsqueeze(0), size=(size, size),\n"
            "                           mode='bilinear', align_corners=False).squeeze(0)\n"
            "    return (mw - IMAGENET_MEAN) / IMAGENET_STD\n"
            "\n"
            "def sample_brain_hu(hu, n=500, seed=0):\n"
            '    """Sample n HU values from the brain/tissue range (-100 to 200).\n'
            "    \n"
            "    Bone/air values are dominated by skull and background; clipping to the\n"
            "    brain-relevant window gives a fairer comparison of soft tissue distribution.\n"
            '    """\n'
            "    rng = np.random.RandomState(seed)\n"
            "    flat = hu.flatten()\n"
            "    mask = (flat >= -100) & (flat <= 200)\n"
            "    pool = flat[mask]\n"
            "    if len(pool) == 0:\n"
            "        return np.array([], dtype=np.float32)\n"
            "    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)\n"
            "    return pool[idx].astype(np.float32)\n"
            "\n"
            "# DenseNet-121 with penultimate-feature hook (1024-d)\n"
            "class DenseNet121ICH(nn.Module):\n"
            "    def __init__(self, num_classes=6, dropout=0.5):\n"
            "        super().__init__()\n"
            "        self.backbone = models.densenet121(weights=None)\n"
            "        nf = self.backbone.classifier.in_features\n"
            "        self.backbone.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(nf, num_classes))\n"
            "    def forward(self, x):\n"
            "        return self.backbone(x)\n"
            "\n"
            "model = DenseNet121ICH().to(DEVICE)\n"
            "model.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=True))\n"
            "model.eval()\n"
            "print(f'Loaded DenseNet-121 ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)')\n"
            "\n"
            "# Hook on backbone.features output (post global pooling) — 1024-d\n"
            "_captured = {}\n"
            "def _hook(module, inp, out):\n"
            "    # out: (B, 1024, H, W) -> global average pool\n"
            "    pooled = F.adaptive_avg_pool2d(F.relu(out), 1).flatten(1)\n"
            "    _captured['feat'] = pooled.detach().cpu()\n"
            "\n"
            "model.backbone.features.register_forward_hook(_hook)\n"
            "print('Feature hook registered on backbone.features (post-pool, 1024-d)')\n"
        )
    )

    # --- Cell 4: RSNA sampling ---
    cells.append(
        code_cell(
            "# RSNA: sample 5000 test slices stratified by label\n"
            "LABEL_COLS = ['epidural','intraparenchymal','intraventricular',\n"
            "              'subarachnoid','subdural','any']\n"
            "N_RSNA = 5000\n"
            "N_HU_PER_SLICE = 500  # 5000 * 500 = 2.5M HU samples per domain\n"
            "\n"
            "df = pd.read_csv(RSNA_LABELS)\n"
            "df[['ID','subtype']] = df['ID'].str.rsplit('_', n=1, expand=True)\n"
            "df['ImageId'] = df['ID'].str.replace('ID_', '')\n"
            "pivot = df.pivot_table(index='ImageId', columns='subtype', values='Label',\n"
            "                       aggfunc='first').reset_index()\n"
            "splits = pd.read_csv(SPLIT_CSV)\n"
            "test = pivot.merge(splits[['ImageId','split']], on='ImageId', how='inner')\n"
            "test = test[test['split'] == 'test'].reset_index(drop=True)\n"
            "print(f'RSNA test slices: {len(test):,}')\n"
            "\n"
            "# Stratified sample: 50/50 positive/negative on any-ICH\n"
            "pos = test[test['any'] == 1]\n"
            "neg = test[test['any'] == 0]\n"
            "n_each = N_RSNA // 2\n"
            "rng = np.random.RandomState(42)\n"
            "pos_idx = rng.choice(len(pos), min(n_each, len(pos)), replace=False)\n"
            "neg_idx = rng.choice(len(neg), min(n_each, len(neg)), replace=False)\n"
            "rsna_sample = pd.concat([pos.iloc[pos_idx], neg.iloc[neg_idx]]).reset_index(drop=True)\n"
            "print(f'RSNA stratified sample: {len(rsna_sample):,} '\n"
            '      f\'(pos={rsna_sample["any"].sum()}, neg={(1-rsna_sample["any"]).sum()})\')\n'
        )
    )

    # --- Cell 5: RSNA extraction ---
    cells.append(
        code_cell(
            "# Extract HU samples + features + labels from RSNA\n"
            "BATCH = 32\n"
            "rsna_feats = []\n"
            "rsna_hu = []\n"
            "rsna_labels = []\n"
            "rsna_probs = []\n"
            "rsna_ids = []\n"
            "\n"
            "def process_batch(paths, domain_labels):\n"
            "    tensors = []\n"
            "    hu_samples = []\n"
            "    kept_labels = []\n"
            "    for p, lbl in zip(paths, domain_labels):\n"
            "        try:\n"
            "            dcm = pydicom.dcmread(str(p))\n"
            "            hu = dicom_to_hu(dcm)\n"
            "            if hu is None:\n"
            "                continue\n"
            "            tensors.append(hu_to_tensor(hu))\n"
            "            hu_samples.append(sample_brain_hu(hu, n=N_HU_PER_SLICE, seed=len(rsna_hu)+len(tensors)))\n"
            "            kept_labels.append(lbl)\n"
            "        except Exception:\n"
            "            continue\n"
            "    if not tensors:\n"
            "        return None, None, None, None\n"
            "    batch = torch.stack(tensors).to(DEVICE)\n"
            "    with torch.no_grad():\n"
            "        logits = model(batch)\n"
            "        probs = torch.sigmoid(logits).cpu().numpy()\n"
            "    feats = _captured['feat'].numpy()\n"
            "    return feats, hu_samples, kept_labels, probs\n"
            "\n"
            "print(f'Extracting RSNA ({len(rsna_sample):,} slices)...')\n"
            "for start in tqdm(range(0, len(rsna_sample), BATCH)):\n"
            "    chunk = rsna_sample.iloc[start:start+BATCH]\n"
            "    paths = [RSNA_DCM_DIR / f'ID_{r.ImageId}.dcm' for r in chunk.itertuples()]\n"
            "    labels_chunk = chunk[LABEL_COLS].values.astype(np.float32)\n"
            "    feats, hus, kept_lbls, probs = process_batch(paths, labels_chunk)\n"
            "    if feats is None:\n"
            "        continue\n"
            "    rsna_feats.append(feats)\n"
            "    rsna_hu.extend(hus)\n"
            "    rsna_labels.append(np.array(kept_lbls))\n"
            "    rsna_probs.append(probs)\n"
            "    rsna_ids.extend(chunk['ImageId'].tolist()[:len(kept_lbls)])\n"
            "\n"
            "rsna_feats = np.concatenate(rsna_feats)\n"
            "rsna_hu_all = np.concatenate(rsna_hu) if rsna_hu else np.array([])\n"
            "rsna_labels_arr = np.concatenate(rsna_labels)\n"
            "rsna_probs_arr = np.concatenate(rsna_probs)\n"
            "\n"
            "print(f'\\nRSNA extracted:')\n"
            "print(f'  features: {rsna_feats.shape}')\n"
            "print(f'  HU samples: {len(rsna_hu_all):,}')\n"
            "print(f'  labels: {rsna_labels_arr.shape}')\n"
            "\n"
            "np.savez_compressed(OUT / 'rsna_shift_features.npz',\n"
            "                    features=rsna_feats.astype(np.float32),\n"
            "                    hu_samples=rsna_hu_all.astype(np.float32),\n"
            "                    labels=rsna_labels_arr.astype(np.float32),\n"
            "                    probs=rsna_probs_arr.astype(np.float32),\n"
            "                    label_cols=np.array(LABEL_COLS))\n"
            "print('Saved: rsna_shift_features.npz')\n"
        )
    )

    # --- Cell 6: CQ500 extraction ---
    cells.append(
        code_cell(
            "# CQ500: iterate all studies, sample up to 60 slices per study\n"
            "CQ500_MAX_SLICES_PER_STUDY = 60  # ~5000 slices total across ~490 studies\n"
            "\n"
            "cq_feats = []\n"
            "cq_hu = []\n"
            "cq_labels = []\n"
            "cq_probs = []\n"
            "cq_study_ids = []\n"
            "\n"
            "ich_dir = CQ500_DIR / 'ICH'\n"
            "norm_dir = CQ500_DIR / 'Normal'\n"
            "studies = []\n"
            "for d in sorted(ich_dir.iterdir()):\n"
            "    if d.is_dir():\n"
            "        dcms = sorted(d.glob('*.dcm'))\n"
            "        if dcms: studies.append((d.name, 1, dcms))\n"
            "for d in sorted(norm_dir.iterdir()):\n"
            "    if d.is_dir():\n"
            "        dcms = sorted(d.glob('*.dcm'))\n"
            "        if dcms: studies.append((d.name, 0, dcms))\n"
            "print(f'CQ500 studies: {len(studies)} '\n"
            "      f'(ICH={sum(l for _,l,_ in studies)}, '\n"
            "      f'Normal={sum(1-l for _,l,_ in studies)})')\n"
            "\n"
            "rng = np.random.RandomState(42)\n"
            "for name, lbl, dcms in tqdm(studies, desc='CQ500'):\n"
            "    # Sample slices if study is large\n"
            "    if len(dcms) > CQ500_MAX_SLICES_PER_STUDY:\n"
            "        idx = rng.choice(len(dcms), CQ500_MAX_SLICES_PER_STUDY, replace=False)\n"
            "        dcms_sub = [dcms[i] for i in sorted(idx)]\n"
            "    else:\n"
            "        dcms_sub = dcms\n"
            "    for start in range(0, len(dcms_sub), BATCH):\n"
            "        chunk = dcms_sub[start:start+BATCH]\n"
            "        labels_chunk = [lbl] * len(chunk)\n"
            "        feats, hus, kept_lbls, probs = process_batch(chunk, labels_chunk)\n"
            "        if feats is None:\n"
            "            continue\n"
            "        cq_feats.append(feats)\n"
            "        cq_hu.extend(hus)\n"
            "        cq_labels.extend(kept_lbls)\n"
            "        cq_probs.append(probs)\n"
            "        cq_study_ids.extend([name] * len(kept_lbls))\n"
            "\n"
            "cq_feats = np.concatenate(cq_feats)\n"
            "cq_hu_all = np.concatenate(cq_hu) if cq_hu else np.array([])\n"
            "cq_labels_arr = np.array(cq_labels, dtype=np.float32)\n"
            "cq_probs_arr = np.concatenate(cq_probs)\n"
            "\n"
            "print(f'\\nCQ500 extracted:')\n"
            "print(f'  features: {cq_feats.shape}')\n"
            "print(f'  HU samples: {len(cq_hu_all):,}')\n"
            "print(f'  labels: {cq_labels_arr.shape}')\n"
            "\n"
            "np.savez_compressed(OUT / 'cq500_shift_features.npz',\n"
            "                    features=cq_feats.astype(np.float32),\n"
            "                    hu_samples=cq_hu_all.astype(np.float32),\n"
            "                    labels=cq_labels_arr.astype(np.float32),\n"
            "                    probs=cq_probs_arr.astype(np.float32),\n"
            "                    study_ids=np.array(cq_study_ids),\n"
            "                    note='CQ500 labels are binary any-ICH only; subtype labels not available')\n"
            "print('Saved: cq500_shift_features.npz')\n"
        )
    )

    # --- Cell 7: Quick sanity summary ---
    cells.append(
        code_cell(
            "# Sanity summary: shapes, prevalence, simple stats\n"
            "import json\n"
            "summary = {\n"
            "    'rsna': {\n"
            "        'n_slices': int(rsna_feats.shape[0]),\n"
            "        'feat_dim': int(rsna_feats.shape[1]),\n"
            "        'any_prevalence': float(rsna_labels_arr[:,-1].mean()),\n"
            "        'hu_n_samples': int(len(rsna_hu_all)),\n"
            "        'hu_mean': float(rsna_hu_all.mean()) if len(rsna_hu_all) else None,\n"
            "        'hu_std': float(rsna_hu_all.std()) if len(rsna_hu_all) else None,\n"
            "        'mean_prob_any': float(rsna_probs_arr[:,-1].mean()),\n"
            "    },\n"
            "    'cq500': {\n"
            "        'n_slices': int(cq_feats.shape[0]),\n"
            "        'feat_dim': int(cq_feats.shape[1]),\n"
            "        'any_prevalence': float(cq_labels_arr.mean()),\n"
            "        'hu_n_samples': int(len(cq_hu_all)),\n"
            "        'hu_mean': float(cq_hu_all.mean()) if len(cq_hu_all) else None,\n"
            "        'hu_std': float(cq_hu_all.std()) if len(cq_hu_all) else None,\n"
            "        'mean_prob_any': float(cq_probs_arr[:,-1].mean()),\n"
            "    },\n"
            "}\n"
            "with open(OUT / 'shift_extraction_summary.json', 'w') as f:\n"
            "    json.dump(summary, f, indent=2)\n"
            "print(json.dumps(summary, indent=2))\n"
            "\n"
            "print('\\nOutputs in /kaggle/working:')\n"
            "for p in sorted(OUT.glob('*')):\n"
            "    if p.is_file():\n"
            "        print(f'  {p.name:40s} {p.stat().st_size/1e6:6.1f} MB')\n"
        )
    )

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


def main():
    nb = build()
    out = Path(__file__).parent / "extract_features.ipynb"
    with open(out, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"Wrote {out}")
    print(f"Cells: {len(nb['cells'])}")


if __name__ == "__main__":
    main()
