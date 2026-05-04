#!/usr/bin/env python3
"""
Build script for Phase C aleatoric uncertainty evaluation notebook.
Generates aleatoric-eval.ipynb for Kaggle.
"""

import json
from pathlib import Path


def to_lines(src: str) -> list[str]:
    """Convert source string to list of lines for Kaggle notebook format."""
    lines = src.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def build_notebook():
    """Generate the aleatoric evaluation notebook."""

    cells = []

    # Cell 0: Title
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": to_lines(
                "# RSNA ICH: Aleatoric Uncertainty Eval & Decomposition\n"
                "\n"
                "Loads pre-trained aleatoric DenseNet-121, runs 20 MC Dropout passes, "
                "decomposes epistemic vs aleatoric uncertainty.\n"
                "\n"
                "**Time budget**: ~2-3 hours (no training)"
            ),
        }
    )

    # Cell 1: CUDA compat + imports
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "# --- Kaggle P100/T4 CUDA compat guard (MUST be first, before any torch import) ---\n"
                "# Kaggle ships PyTorch 2.10+cu128 which drops sm_60 (P100) kernel images.\n"
                "# Detect GPU via nvidia-smi (no torch import) and pin cu124 for P100.\n"
                "# Reimporting torch in the same cell after pip-install breaks ('docstring\n"
                "# already set') because the C-extension state persists.  Split into 2 cells.\n"
                "import subprocess, sys\n"
                "\n"
                "def _gpu_name():\n"
                "    try:\n"
                "        out = subprocess.check_output(\n"
                '            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],\n'
                "            stderr=subprocess.DEVNULL, timeout=10\n"
                "        ).decode().strip()\n"
                '        return out.splitlines()[0] if out else ""\n'
                "    except Exception:\n"
                '        return ""\n'
                "\n"
                "_gpu = _gpu_name()\n"
                'print(f"Detected GPU: {_gpu!r}")\n'
                "\n"
                '_needs_downgrade = ("P100" in _gpu) or ("K80" in _gpu) or ("Tesla M" in _gpu)\n'
                "\n"
                "if _needs_downgrade:\n"
                '    print("Installing torch 2.5.1+cu124 (compat with sm_60)...")\n'
                '    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"], check=False)\n'
                "    subprocess.check_call([\n"
                '        sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps",\n'
                '        "torch==2.5.1", "torchvision==0.20.1",\n'
                '        "--index-url", "https://download.pytorch.org/whl/cu124"\n'
                "    ])\n"
                "    subprocess.check_call([\n"
                '        sys.executable, "-m", "pip", "install", "-q",\n'
                '        "filelock", "typing-extensions", "sympy", "networkx", "jinja2", "fsspec"\n'
                "    ])\n"
                '    print("cu124 install complete.  DO NOT import torch in this cell.")\n'
                "else:\n"
                '    print("GPU compatible with cu128; no downgrade needed.")'
            ),
        }
    )

    # Cell 1b: Fresh torch import (must be separate cell from install).
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "import json\n"
                "import time\n"
                "import warnings\n"
                "from pathlib import Path\n"
                "from concurrent.futures import ThreadPoolExecutor, as_completed\n"
                "\n"
                "import numpy as np\n"
                "import pandas as pd\n"
                "import pydicom\n"
                "import torch\n"
                "import torch.nn as nn\n"
                "import torch.nn.functional as F\n"
                "from torch.utils.data import Dataset, DataLoader\n"
                "from sklearn.metrics import roc_auc_score, roc_curve\n"
                "import matplotlib.pyplot as plt\n"
                "import seaborn as sns\n"
                "from PIL import Image\n"
                "from torchvision import transforms, models\n"
                "\n"
                "warnings.filterwarnings('ignore')\n"
                "sns.set_style('whitegrid')\n"
                "\n"
                "if torch.cuda.is_available():\n"
                "    _conv = torch.nn.Conv2d(3, 3, 3).cuda()\n"
                "    _x = torch.randn(1, 3, 8, 8, device='cuda')\n"
                "    _y = F.relu(_conv(_x))\n"
                "    _y.sum().item()\n"
                '    print("CUDA kernel probe: OK")\n'
                "\n"
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
                'print(f"Device: {device}")\n'
                'print(f"PyTorch: {torch.__version__}")\n'
                "\n"
                "LABEL_COLUMNS = ['epidural', 'intraparenchymal', 'intraventricular',\n"
                "                 'subarachnoid', 'subdural', 'any']\n"
                "\n"
                "CT_WINDOWS = [\n"
                "    ('brain', 40, 80),\n"
                "    ('subdural', 80, 200),\n"
                "    ('bone', 600, 2800),\n"
                "]\n"
                "\n"
                "OUTPUT_DIR = Path('/kaggle/working')\n"
                "OUTPUT_DIR.mkdir(exist_ok=True)"
            ),
        }
    )

    # Cell 2: Discover data + load cached split
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                'INPUT_ROOT = Path("/kaggle/input")\n'
                "\n"
                "# Find checkpoint\n"
                "CKPT_PATH = None\n"
                'for p in INPUT_ROOT.rglob("aleatoric_densenet121.pth"):\n'
                "    CKPT_PATH = p\n"
                "    break\n"
                'assert CKPT_PATH is not None, "Aleatoric checkpoint not found!"\n'
                'print(f"Checkpoint: {CKPT_PATH}")\n'
                "\n"
                "# Find cached split\n"
                "SPLIT_CSV = None\n"
                'for p in INPUT_ROOT.rglob("rsna_patient_splits.csv"):\n'
                "    SPLIT_CSV = p\n"
                "    break\n"
                "if SPLIT_CSV:\n"
                '    print(f"Split CSV: {SPLIT_CSV}")\n'
                "else:\n"
                '    print("WARNING: No cached split found")\n'
                "\n"
                "# Find RSNA data\n"
                "LABELS_CSV = None\n"
                'for csv in INPUT_ROOT.rglob("stage_2_train.csv"):\n'
                "    LABELS_CSV = csv\n"
                "    break\n"
                'assert LABELS_CSV is not None, "RSNA labels CSV not found!"\n'
                'print(f"Labels CSV: {LABELS_CSV}")\n'
                "\n"
                "# Find DICOM directory\n"
                'dcm_dirs = [d for d in LABELS_CSV.parent.parent.rglob("*")\n'
                '           if d.is_dir() and list(d.glob("ID_*.dcm"))[:1]]\n'
                "DICOM_DIR = dcm_dirs[0] if dcm_dirs else LABELS_CSV.parent\n"
                'print(f"DICOM dir: {DICOM_DIR}")'
            ),
        }
    )

    # Cell 3: Load labels + split
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                'print("Parsing labels...")\n'
                "df_labels = pd.read_csv(LABELS_CSV)\n"
                'df_labels[["ID", "subtype"]] = df_labels["ID"].str.rsplit("_", n=1, expand=True)\n'
                'df_labels["ImageId"] = df_labels["ID"].str.replace("ID_", "")\n'
                "\n"
                "df_pivot = df_labels.pivot_table(\n"
                '    index="ImageId", columns="subtype", values="Label", aggfunc="first"\n'
                ").reset_index()\n"
                'print(f"Total images: {len(df_pivot):,}")\n'
                "\n"
                "if SPLIT_CSV is not None:\n"
                '    print(f"Loading cached split from {SPLIT_CSV}")\n'
                "    df_split = pd.read_csv(SPLIT_CSV)\n"
                '    df_pivot = df_pivot.merge(df_split[["ImageId", "split"]], on="ImageId", how="inner")\n'
                '    df_test = df_pivot[df_pivot["split"] == "test"].reset_index(drop=True)\n'
                '    print(f"Test set: {len(df_test):,} images")\n'
                "else:\n"
                '    print("WARNING: No cached split found, falling back to DICOM PatientID extraction...")\n'
                '    print("This will take ~15-20 minutes.")\n'
                "    \n"
                "    def get_patient_id(img_id):\n"
                "        try:\n"
                '            dcm_path = DICOM_DIR / f"ID_{img_id}.dcm"\n'
                "            if dcm_path.exists():\n"
                "                ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)\n"
                '                return getattr(ds, "PatientID", None)\n'
                "        except Exception:\n"
                "            pass\n"
                "        return None\n"
                "    \n"
                '    image_ids = df_pivot["ImageId"].tolist()\n'
                "    patient_map = {}\n"
                "    \n"
                "    with ThreadPoolExecutor(max_workers=8) as executor:\n"
                "        futures = {executor.submit(get_patient_id, img_id): img_id\n"
                "                  for img_id in image_ids}\n"
                "        for i, future in enumerate(as_completed(futures), 1):\n"
                "            img_id = futures[future]\n"
                "            pid = future.result()\n"
                "            if pid:\n"
                "                patient_map[img_id] = pid\n"
                "            if i % 50000 == 0:\n"
                '                print(f"  Processed {i:,}/{len(image_ids):,}")\n'
                "    \n"
                '    df_pivot["PatientID"] = df_pivot["ImageId"].map(patient_map)\n'
                '    df_pivot = df_pivot.dropna(subset=["PatientID"])\n'
                '    print(f"Images with PatientID: {len(df_pivot):,}")\n'
                "    \n"
                "    # Split by patient\n"
                '    unique_patients = sorted(df_pivot["PatientID"].unique())\n'
                "    n = len(unique_patients)\n"
                "    n_train, n_val = int(0.70 * n), int(0.15 * n)\n"
                "    patients_test = unique_patients[n_train + n_val:]\n"
                "    \n"
                '    df_test = df_pivot[df_pivot["PatientID"].isin(patients_test)].reset_index(drop=True)\n'
                '    print(f"Test set: {len(df_test):,} images from {len(patients_test):,} patients")'
            ),
        }
    )

    # Cell 4: Dataset + DataLoader + Model
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "def apply_ct_window(hu_img, center, width):\n"
                '    """Apply CT window/level transformation."""\n'
                "    img_min = center - width // 2\n"
                "    img_max = center + width // 2\n"
                "    windowed = np.clip(hu_img, img_min, img_max)\n"
                "    windowed = ((windowed - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)\n"
                "    return windowed\n"
                "\n"
                "def dicom_to_hu(dcm):\n"
                '    """Convert DICOM pixel array to Hounsfield Units."""\n'
                "    try:\n"
                "        img = dcm.pixel_array.astype(np.float32)\n"
                "    except Exception:\n"
                "        return np.zeros((512, 512), dtype=np.float32)\n"
                "    \n"
                '    intercept = float(getattr(dcm, "RescaleIntercept", 0))\n'
                '    slope = float(getattr(dcm, "RescaleSlope", 1))\n'
                "    \n"
                "    if slope != 1:\n"
                "        img = slope * img\n"
                "    img += intercept\n"
                "    return img\n"
                "\n"
                "def multi_window(hu_img, windows=CT_WINDOWS):\n"
                '    """Apply multiple CT windows and stack as RGB channels."""\n'
                "    channels = [apply_ct_window(hu_img, c, w) for _, c, w in windows]\n"
                "    return np.stack(channels, axis=-1)\n"
                "\n"
                "class RSNADataset(Dataset):\n"
                "    def __init__(self, df, dicom_dir, label_cols=LABEL_COLUMNS, transform=None):\n"
                "        self.df = df.reset_index(drop=True)\n"
                "        self.dicom_dir = Path(dicom_dir)\n"
                "        self.label_cols = label_cols\n"
                "        self.transform = transform\n"
                "    \n"
                "    def __len__(self):\n"
                "        return len(self.df)\n"
                "    \n"
                "    def __getitem__(self, idx):\n"
                "        row = self.df.iloc[idx]\n"
                '        img_id = row["ImageId"]\n'
                '        dcm_path = self.dicom_dir / f"ID_{img_id}.dcm"\n'
                "        \n"
                "        try:\n"
                "            dcm = pydicom.dcmread(str(dcm_path))\n"
                "            hu_img = dicom_to_hu(dcm)\n"
                "            img_rgb = multi_window(hu_img)\n"
                "        except Exception:\n"
                "            img_rgb = np.zeros((512, 512, 3), dtype=np.uint8)\n"
                "        \n"
                "        img_pil = Image.fromarray(img_rgb)\n"
                "        if self.transform:\n"
                "            img_pil = self.transform(img_pil)\n"
                "        \n"
                "        labels = row[self.label_cols].values.astype(np.float32)\n"
                "        return img_pil, torch.tensor(labels)\n"
                "\n"
                "class AleatoricDenseNet121(nn.Module):\n"
                '    """DenseNet-121 with dual heads for aleatoric uncertainty."""\n'
                "    def __init__(self, num_classes=6, pretrained=False, dropout=0.5):\n"
                "        super().__init__()\n"
                "        w = models.DenseNet121_Weights.DEFAULT if pretrained else None\n"
                "        self.backbone = models.densenet121(weights=w)\n"
                "        nf = self.backbone.classifier.in_features\n"
                "        self.backbone.classifier = nn.Identity()\n"
                "        self.dropout = nn.Dropout(dropout)\n"
                "        self.mean_head = nn.Linear(nf, num_classes)\n"
                "        self.logvar_head = nn.Linear(nf, num_classes)\n"
                "    \n"
                "    def forward(self, x):\n"
                "        features = self.backbone(x)\n"
                "        features = self.dropout(features)\n"
                "        mean = self.mean_head(features)\n"
                "        log_var = torch.clamp(self.logvar_head(features), min=-10, max=10)\n"
                "        return mean, log_var\n"
                "\n"
                "# Test transform\n"
                "test_transform = transforms.Compose([\n"
                "    transforms.Resize((224, 224)),\n"
                "    transforms.ToTensor(),\n"
                "    transforms.Normalize(\n"
                "        mean=[0.485, 0.456, 0.406],\n"
                "        std=[0.229, 0.224, 0.225]\n"
                "    )\n"
                "])\n"
                "\n"
                "test_dataset = RSNADataset(df_test, DICOM_DIR, transform=test_transform)\n"
                "test_loader = DataLoader(\n"
                "    test_dataset,\n"
                "    batch_size=64,\n"
                "    shuffle=False,\n"
                "    num_workers=4,\n"
                "    pin_memory=True\n"
                ")\n"
                "\n"
                'print(f"Test dataset: {len(test_dataset):,} images")\n'
                'print(f"Test batches: {len(test_loader)}")'
            ),
        }
    )

    # Cell 5: Load checkpoint + verify
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "model = AleatoricDenseNet121(num_classes=6, pretrained=False, dropout=0.5).to(device)\n"
                "model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))\n"
                "model.eval()\n"
                'print(f"Loaded aleatoric model: {sum(p.numel() for p in model.parameters()):,} params")\n'
                "\n"
                "# Quick deterministic eval to verify checkpoint\n"
                'print("\\nRunning deterministic evaluation...")\n'
                "all_probs, all_labels = [], []\n"
                "\n"
                "with torch.no_grad():\n"
                "    for imgs, labels in test_loader:\n"
                "        imgs = imgs.to(device)\n"
                "        mean, _ = model(imgs)\n"
                "        all_probs.append(torch.sigmoid(mean).cpu().numpy())\n"
                "        all_labels.append(labels.numpy())\n"
                "\n"
                "y_test = np.concatenate(all_labels)\n"
                "y_prob_det = np.concatenate(all_probs)\n"
                "\n"
                'print(f"Test set shape: {y_test.shape}")\n'
                'print(f"Predictions shape: {y_prob_det.shape}")\n'
                "\n"
                'print("\\nDeterministic test AUROC:")\n'
                "test_aurocs = {}\n"
                "for i, label in enumerate(LABEL_COLUMNS):\n"
                "    if len(np.unique(y_test[:, i])) > 1:\n"
                "        auc = roc_auc_score(y_test[:, i], y_prob_det[:, i])\n"
                "        test_aurocs[label] = auc\n"
                '        print(f"  {label:20s}: {auc:.4f}")\n'
                "\n"
                "macro = np.mean(list(test_aurocs.values()))\n"
                "test_aurocs['macro'] = macro\n"
                "print(f\"  {'Macro':20s}: {macro:.4f}\")\n"
                'print(f"\\nExpected: any ~0.9753, macro ~0.9694")'
            ),
        }
    )

    # Cell 6: 20 MC Dropout passes
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                'print("=" * 60)\n'
                'print("Uncertainty decomposition: 20 MC Dropout passes")\n'
                'print("=" * 60)\n'
                "\n"
                "# Enable MC Dropout (dropout layers in train mode, rest in eval)\n"
                "model.eval()\n"
                "for m in model.modules():\n"
                "    if isinstance(m, (nn.Dropout, nn.Dropout2d)):\n"
                "        m.train()\n"
                "\n"
                "N_MC = 20\n"
                "mc_means = []\n"
                "mc_logvars = []\n"
                "\n"
                "t0 = time.time()\n"
                "for mc_i in range(N_MC):\n"
                "    batch_means, batch_logvars = [], []\n"
                "    with torch.no_grad(), torch.amp.autocast('cuda'):\n"
                "        for imgs, _ in test_loader:\n"
                "            imgs = imgs.to(device)\n"
                "            mean, log_var = model(imgs)\n"
                "            batch_means.append(torch.sigmoid(mean).cpu().numpy())\n"
                "            batch_logvars.append(log_var.cpu().numpy())\n"
                "    \n"
                "    mc_means.append(np.concatenate(batch_means))\n"
                "    mc_logvars.append(np.concatenate(batch_logvars))\n"
                "    \n"
                "    if (mc_i + 1) % 5 == 0:\n"
                "        elapsed = (time.time() - t0) / 60\n"
                '        print(f"  MC pass {mc_i+1}/{N_MC} ({elapsed:.1f} min)")\n'
                "\n"
                "model.eval()  # Restore full eval mode\n"
                "\n"
                "mc_means = np.stack(mc_means)      # (N_MC, N_test, 6)\n"
                "mc_logvars = np.stack(mc_logvars)  # (N_MC, N_test, 6)\n"
                "\n"
                'print(f"\\nMC means shape: {mc_means.shape}")\n'
                'print(f"MC logvars shape: {mc_logvars.shape}")\n'
                "\n"
                "# Decompose uncertainty\n"
                "predictive_mean = mc_means.mean(axis=0)\n"
                "epistemic = mc_means.std(axis=0)\n"
                "aleatoric = np.exp(mc_logvars.mean(axis=0) / 2)  # mean sigma\n"
                "total_unc = np.sqrt(epistemic**2 + aleatoric**2)\n"
                "\n"
                'print(f"\\nDecomposition (mean over test set):")\n'
                "print(f\"  {'Subtype':20s} {'Epistemic':>10s} {'Aleatoric':>10s} {'Total':>10s}\")\n"
                "for i, label in enumerate(LABEL_COLUMNS):\n"
                '    print(f"  {label:20s} {epistemic[:,i].mean():10.4f} "\n'
                '          f"{aleatoric[:,i].mean():10.4f} {total_unc[:,i].mean():10.4f}")\n'
                "\n"
                "epi_frac = epistemic.mean() / total_unc.mean()\n"
                "ale_frac = aleatoric.mean() / total_unc.mean()\n"
                'print(f"\\nEpistemic/Total: {epi_frac:.1%}")\n'
                'print(f"Aleatoric/Total: {ale_frac:.1%}")\n'
                "\n"
                "total_elapsed = (time.time() - t0) / 60\n"
                'print(f"\\nTotal MC time: {total_elapsed:.1f} min")'
            ),
        }
    )

    # Cell 7: 4-panel figure
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "# Generate 4-panel uncertainty decomposition figure\n"
                "any_idx = 5\n"
                "pred_any = predictive_mean[:, any_idx]\n"
                "ale_any = aleatoric[:, any_idx]\n"
                "epi_any = epistemic[:, any_idx]\n"
                "total_any = total_unc[:, any_idx]\n"
                "labels_any = y_test[:, any_idx]\n"
                "correct = ((pred_any >= 0.5) == (labels_any >= 0.5))\n"
                "\n"
                "fig, axes = plt.subplots(2, 2, figsize=(14, 12))\n"
                "\n"
                "# (a) Scatter: P(any ICH) vs aleatoric, colored by true label\n"
                "ax = axes[0, 0]\n"
                "colors = ['#1f77b4' if lbl == 0 else '#ff7f0e' for lbl in labels_any]\n"
                "ax.scatter(pred_any, ale_any, c=colors, alpha=0.3, s=5)\n"
                "ax.set_xlabel('Predicted P(any ICH)')\n"
                "ax.set_ylabel('Aleatoric Uncertainty (σ)')\n"
                "ax.set_title('(a) Predicted Probability vs Aleatoric Uncertainty')\n"
                "ax.grid(True, alpha=0.3)\n"
                "from matplotlib.patches import Patch\n"
                "legend_elements = [\n"
                "    Patch(facecolor='#1f77b4', label='Normal'),\n"
                "    Patch(facecolor='#ff7f0e', label='ICH')\n"
                "]\n"
                "ax.legend(handles=legend_elements, loc='upper right')\n"
                "\n"
                "# (b) Boxplot: aleatoric for correct vs incorrect\n"
                "ax = axes[0, 1]\n"
                "data_box = [\n"
                "    ale_any[correct],\n"
                "    ale_any[~correct]\n"
                "]\n"
                "bp = ax.boxplot(data_box, patch_artist=True)\n"
                "ax.set_xticklabels(['Correct', 'Incorrect'])\n"
                "for patch in bp['boxes']:\n"
                "    patch.set_facecolor('#8dd3c7')\n"
                "ax.set_ylabel('Aleatoric Uncertainty')\n"
                "ax.set_title('(b) Aleatoric: Correct vs Incorrect Predictions')\n"
                "ax.grid(True, alpha=0.3, axis='y')\n"
                "\n"
                "# (c) Bar chart: mean epistemic vs aleatoric per subtype\n"
                "ax = axes[1, 0]\n"
                "epi_means = [epistemic[:, i].mean() for i in range(6)]\n"
                "ale_means = [aleatoric[:, i].mean() for i in range(6)]\n"
                "x = np.arange(6)\n"
                "width = 0.35\n"
                "ax.bar(x - width/2, epi_means, width, label='Epistemic', color='#fb8072')\n"
                "ax.bar(x + width/2, ale_means, width, label='Aleatoric', color='#80b1d3')\n"
                "ax.set_xlabel('ICH Subtype')\n"
                "ax.set_ylabel('Mean Uncertainty')\n"
                "ax.set_title('(c) Epistemic vs Aleatoric by Subtype')\n"
                "ax.set_xticks(x)\n"
                "ax.set_xticklabels([lbl[:6] for lbl in LABEL_COLUMNS], rotation=45, ha='right')\n"
                "ax.legend()\n"
                "ax.grid(True, alpha=0.3, axis='y')\n"
                "\n"
                "# (d) Histogram: total uncertainty for correct vs incorrect\n"
                "ax = axes[1, 1]\n"
                "ax.hist(total_any[correct], bins=50, alpha=0.6, label='Correct', color='#8dd3c7')\n"
                "ax.hist(total_any[~correct], bins=50, alpha=0.6, label='Incorrect', color='#fb8072')\n"
                "ax.set_xlabel('Total Uncertainty')\n"
                "ax.set_ylabel('Frequency')\n"
                "ax.set_title('(d) Total Uncertainty Distribution')\n"
                "ax.legend()\n"
                "ax.grid(True, alpha=0.3, axis='y')\n"
                "\n"
                "plt.tight_layout()\n"
                "plt.savefig(OUTPUT_DIR / 'uncertainty_decomposition.pdf', dpi=300, bbox_inches='tight')\n"
                "plt.savefig(OUTPUT_DIR / 'uncertainty_decomposition.png', dpi=150, bbox_inches='tight')\n"
                'print("Saved: uncertainty_decomposition.pdf / .png")\n'
                "plt.show()\n"
                "plt.close()"
            ),
        }
    )

    # Cell 8: Selective prediction curve
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "# Selective prediction curve: abstain on most uncertain\n"
                'print("\\nSelective prediction analysis...")\n'
                "\n"
                "thresholds = np.percentile(total_any, np.arange(0, 100, 5))\n"
                "coverages, accuracies, aurocs = [], [], []\n"
                "\n"
                "for thr in thresholds:\n"
                "    mask = total_any <= thr\n"
                "    if mask.sum() < 10:\n"
                "        continue\n"
                "    coverage = mask.mean()\n"
                "    acc = ((pred_any[mask] >= 0.5) == (labels_any[mask] >= 0.5)).mean()\n"
                "    \n"
                "    if len(np.unique(labels_any[mask])) > 1:\n"
                "        auc = roc_auc_score(labels_any[mask], pred_any[mask])\n"
                "    else:\n"
                "        auc = float('nan')\n"
                "    \n"
                "    coverages.append(coverage)\n"
                "    accuracies.append(acc)\n"
                "    aurocs.append(auc)\n"
                "\n"
                "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n"
                "\n"
                "ax1.plot(coverages, accuracies, 'b-o', markersize=4)\n"
                "ax1.set_xlabel('Coverage (fraction retained)')\n"
                "ax1.set_ylabel('Accuracy')\n"
                "ax1.set_title('(a) Selective Prediction: Accuracy vs Coverage')\n"
                "ax1.grid(True, alpha=0.3)\n"
                "\n"
                "ax2.plot(coverages, aurocs, 'r-o', markersize=4)\n"
                "ax2.set_xlabel('Coverage (fraction retained)')\n"
                "ax2.set_ylabel('AUROC')\n"
                "ax2.set_title('(b) Selective Prediction: AUROC vs Coverage')\n"
                "ax2.grid(True, alpha=0.3)\n"
                "\n"
                "plt.tight_layout()\n"
                "plt.savefig(OUTPUT_DIR / 'selective_prediction.pdf', dpi=300, bbox_inches='tight')\n"
                "plt.savefig(OUTPUT_DIR / 'selective_prediction.png', dpi=150, bbox_inches='tight')\n"
                'print("Saved: selective_prediction.pdf / .png")\n'
                "plt.show()\n"
                "plt.close()"
            ),
        }
    )

    # Cell 9: Save JSON results
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "# Save analysis results\n"
                "analysis = {\n"
                '    "test_aurocs": {k: round(v, 4) for k, v in test_aurocs.items()},\n'
                '    "uncertainty_per_subtype": {},\n'
                '    "correct_vs_incorrect": {\n'
                '        "n_correct": int(correct.sum()),\n'
                '        "n_incorrect": int((~correct).sum()),\n'
                '        "aleatoric_correct_mean": float(ale_any[correct].mean()),\n'
                '        "aleatoric_incorrect_mean": float(ale_any[~correct].mean()),\n'
                '        "epistemic_correct_mean": float(epi_any[correct].mean()),\n'
                '        "epistemic_incorrect_mean": float(epi_any[~correct].mean()),\n'
                '        "total_correct_mean": float(total_any[correct].mean()),\n'
                '        "total_incorrect_mean": float(total_any[~correct].mean()),\n'
                "    },\n"
                '    "global_ratios": {\n'
                '        "epistemic_fraction": float(epistemic.mean() / total_unc.mean()),\n'
                '        "aleatoric_fraction": float(aleatoric.mean() / total_unc.mean()),\n'
                "    },\n"
                '    "n_mc_passes": N_MC,\n'
                "}\n"
                "\n"
                "for i, label in enumerate(LABEL_COLUMNS):\n"
                '    analysis["uncertainty_per_subtype"][label] = {\n'
                '        "epistemic_mean": float(epistemic[:, i].mean()),\n'
                '        "aleatoric_mean": float(aleatoric[:, i].mean()),\n'
                '        "total_mean": float(total_unc[:, i].mean()),\n'
                "    }\n"
                "\n"
                "with open(OUTPUT_DIR / 'uncertainty_analysis.json', 'w') as f:\n"
                "    json.dump(analysis, f, indent=2)\n"
                "\n"
                'print("Saved: uncertainty_analysis.json")\n'
                'print("\\n" + "=" * 60)\n'
                'print("Analysis Summary")\n'
                'print("=" * 60)\n'
                "print(json.dumps(analysis, indent=2))"
            ),
        }
    )

    # Cell 10: Summary
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": to_lines(
                "# List outputs\n"
                "import os\n"
                "\n"
                'print("\\n" + "=" * 60)\n'
                'print("Outputs:")\n'
                'print("=" * 60)\n'
                "for f in sorted(OUTPUT_DIR.glob('*')):\n"
                "    if f.is_file():\n"
                "        size_mb = f.stat().st_size / (1024 * 1024)\n"
                '        print(f"  {f.name:40s} {size_mb:6.2f} MB")\n'
                "\n"
                'print("\\n" + "=" * 60)\n'
                'print("Phase C Aleatoric Evaluation Complete!")\n'
                'print("=" * 60)\n'
                "print(f\"Test AUROC: any={test_aurocs['any']:.4f}, macro={test_aurocs['macro']:.4f}\")\n"
                'print(f"MC Dropout passes: {N_MC}")\n'
                'print(f"Epistemic fraction: {epi_frac:.1%}")\n'
                'print(f"Aleatoric fraction: {ale_frac:.1%}")\n'
                'print(f"Total time: {total_elapsed:.1f} min")'
            ),
        }
    )

    # Build notebook
    notebook = {
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {
                "name": "python",
                "version": "3.10.12",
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

    # Write notebook
    output_path = Path(__file__).parent / "aleatoric-eval.ipynb"
    with open(output_path, "w") as f:
        json.dump(notebook, f, indent=1)

    print(f"Generated: {output_path}")
    print(f"Cells: {len(cells)}")
    return output_path


if __name__ == "__main__":
    build_notebook()
