#!/usr/bin/env python3
"""Generate RSNA_Analysis_Figures.ipynb with proper dynamic path discovery."""
import json
from pathlib import Path


def cell(source, cell_type="code"):
    """Create a notebook cell."""
    c = {
        "cell_type": cell_type,
        "metadata": {},
        "source": source.split("\n") if isinstance(source, str) else source,
    }
    # Convert to line-separated format with \n
    lines = []
    raw_lines = c["source"]
    for i, line in enumerate(raw_lines):
        if i < len(raw_lines) - 1:
            lines.append(line + "\n")
        else:
            lines.append(line)
    c["source"] = lines
    if cell_type == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


cells = []

# --- CELL 0: Title ---
cells.append(
    cell(
        """# RSNA ICH: Analysis Figures

Generates analysis figures from existing checkpoints:
- Feature importance (Random Forest)
- Calibration curves (all models)
- Grad-CAM visualizations (ResNet-50)
- DeLong statistical tests (model comparisons)
- CQ500 external validation ROC curves

**Inputs**: Checkpoints from `rsna-ich-classical-ml-vs-deep-learning` kernel.
**Expected runtime**: ~1-2 hours on Kaggle GPU.""",
        "markdown",
    )
)

# --- CELL 1: Setup + Path Discovery ---
cells.append(
    cell(
        """import json, time, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

warnings.filterwarnings('ignore')
matplotlib.use('Agg')
sns.set_style('whitegrid')
plt.rcParams.update({'font.size': 11})

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LABEL_COLUMNS = ["epidural","intraparenchymal","intraventricular","subarachnoid","subdural","any"]
CT_WINDOWS = {"brain": (40, 80), "subdural": (80, 200), "bone": (600, 2800)}

INPUT_ROOT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")

print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")

# --- List everything in /kaggle/input/ for debugging ---
print("\\n/kaggle/input/ contents:")
for p in sorted(INPUT_ROOT.iterdir()):
    if p.is_dir():
        n = len(list(p.iterdir()))
        print(f"  {p.name}/  ({n} items)")
    else:
        print(f"  {p.name}  ({p.stat().st_size/1e6:.1f} MB)")

# --- Discover previous kernel output ---
PREV_OUTPUT_DIR = None
for p in sorted(INPUT_ROOT.iterdir()):
    if "rsna-ich-classical-ml" in p.name.lower() and p.is_dir():
        PREV_OUTPUT_DIR = p; break
# Broader search if not found
if PREV_OUTPUT_DIR is None:
    for p in sorted(INPUT_ROOT.iterdir()):
        if p.is_dir() and (p / "best_resnet50_ich.pth").exists():
            PREV_OUTPUT_DIR = p; break
if PREV_OUTPUT_DIR is None:
    for p in INPUT_ROOT.rglob("best_resnet50_ich.pth"):
        PREV_OUTPUT_DIR = p.parent; break
assert PREV_OUTPUT_DIR is not None, f"Previous kernel output not found! Contents: {[p.name for p in INPUT_ROOT.iterdir()]}"
print(f"\\nPrevious output: {PREV_OUTPUT_DIR}")
for item in sorted(PREV_OUTPUT_DIR.iterdir()):
    sz = item.stat().st_size / 1e6
    print(f"  {item.name} ({sz:.1f} MB)")

PREV_CKPT = PREV_OUTPUT_DIR / "best_resnet50_ich.pth"
if not PREV_CKPT.exists():
    for p in PREV_OUTPUT_DIR.rglob("best_resnet50_ich.pth"):
        PREV_CKPT = p; break

PREV_BASELINE_MODELS = {}
for name in ["svm", "logreg", "rf"]:
    jpath = PREV_OUTPUT_DIR / f"baseline_{name}.joblib"
    if jpath.exists():
        PREV_BASELINE_MODELS[name] = jpath
PREV_SCALER = PREV_OUTPUT_DIR / "feature_scaler.joblib"

print(f"\\nCheckpoint: {PREV_CKPT} (exists={PREV_CKPT.exists()})")
print(f"Baselines: {list(PREV_BASELINE_MODELS.keys())}")
print(f"Scaler: {PREV_SCALER.exists()}")

# --- Discover RSNA competition data (dynamic) ---
RSNA_ROOT = None
for pattern in ["rsna-intracranial-hemorrhage-detection", "*intracranial*hemorrhage*", "*rsna*hemorrhage*detection*"]:
    matches = sorted(INPUT_ROOT.glob(pattern))
    if matches:
        RSNA_ROOT = matches[0]; break
if RSNA_ROOT is None:
    for candidate in sorted(INPUT_ROOT.glob("rsna*")):
        if list(candidate.rglob("*train*.csv")):
            RSNA_ROOT = candidate; break
if RSNA_ROOT is None:
    for csv in INPUT_ROOT.rglob("stage_2_train.csv"):
        RSNA_ROOT = INPUT_ROOT / csv.relative_to(INPUT_ROOT).parts[0]; break
assert RSNA_ROOT is not None, "RSNA competition data not found!"

LABELS_CSV = None
for pattern in ["stage_2_train.csv", "stage_1_train.csv", "*train*.csv"]:
    matches = list(RSNA_ROOT.rglob(pattern))
    if matches:
        LABELS_CSV = matches[0]; break

dcm_dirs = [d for d in RSNA_ROOT.rglob("*") if d.is_dir() and list(d.glob("*.dcm"))[:1]]
DICOM_DIR = dcm_dirs[0] if dcm_dirs else RSNA_ROOT

print(f"\\nRSNA root: {RSNA_ROOT}")
print(f"Labels CSV: {LABELS_CSV}")
print(f"DICOM dir: {DICOM_DIR}")

# --- Discover CQ500 ---
CQ500_DIR = None
for p in sorted(INPUT_ROOT.iterdir()):
    if "cq500" in p.name.lower():
        CQ500_DIR = p; break
print(f"CQ500: {CQ500_DIR}")"""
    )
)

# --- CELL 2: Parse labels + DICOM headers + patient split ---
cells.append(
    cell(
        """# Parse RSNA labels
print("Parsing labels CSV...")
raw = pd.read_csv(LABELS_CSV)
print(f"Raw CSV: {raw.shape[0]:,} rows")
split_ids = raw["ID"].str.rsplit("_", n=1, expand=True)
raw["SOPInstanceUID"] = split_ids[0].str.replace("ID_", "", regex=False)
raw["subtype"] = split_ids[1]
labels_df = raw.pivot_table(index="SOPInstanceUID", columns="subtype",
                            values="Label", aggfunc="max").reset_index()
for c in LABEL_COLUMNS:
    labels_df[c] = labels_df[c].fillna(0).astype(int)
labels_df = labels_df[["SOPInstanceUID"] + LABEL_COLUMNS]
print(f"Parsed: {len(labels_df):,} slices, ICH prevalence: {labels_df['any'].mean():.1%}")

# Read DICOM headers for PatientID
print("\\nReading DICOM headers (parallel, 8 workers)...")
dcm_files = sorted(DICOM_DIR.glob("*.dcm"))
print(f"  Total DICOM files: {len(dcm_files):,}")

def read_patient_id(fpath):
    try:
        dcm = pydicom.dcmread(fpath, stop_before_pixels=True, specific_tags=["PatientID"])
        short_id = fpath.stem.replace("ID_", "")
        return short_id, str(getattr(dcm, "PatientID", "unknown"))
    except Exception:
        return None, None

filename_to_patient = {}
done = 0
t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(read_patient_id, f): f for f in dcm_files}
    for future in as_completed(futures):
        short_id, pid = future.result()
        if short_id and pid:
            filename_to_patient[short_id] = pid
        done += 1
        if done % 100000 == 0:
            print(f"  {done:,}/{len(dcm_files):,} ({time.time()-t0:.0f}s)")

print(f"  Done: {len(filename_to_patient):,} files -> {len(set(filename_to_patient.values())):,} patients ({time.time()-t0:.0f}s)")

labels_df["PatientID"] = labels_df["SOPInstanceUID"].map(filename_to_patient)
labels_df = labels_df.dropna(subset=["PatientID"]).reset_index(drop=True)

# Patient-level split: 70/15/15
patients = sorted(labels_df["PatientID"].unique())
rng = np.random.default_rng(SEED)
rng.shuffle(patients)
n = len(patients)
n_train, n_val = int(0.7 * n), int(0.15 * n)

train_patients = set(patients[:n_train])
val_patients = set(patients[n_train:n_train+n_val])
test_patients = set(patients[n_train+n_val:])

labels_df["split"] = "train"
labels_df.loc[labels_df["PatientID"].isin(val_patients), "split"] = "val"
labels_df.loc[labels_df["PatientID"].isin(test_patients), "split"] = "test"

df_test = labels_df[labels_df["split"] == "test"].reset_index(drop=True)
print(f"\\nSplits: train={len(train_patients):,}, val={len(val_patients):,}, test={len(test_patients):,}")
print(f"Test slices: {len(df_test):,}")"""
    )
)

# --- CELL 3: Model + helpers ---
cells.append(
    cell(
        """class MultiWindowResNet50(nn.Module):
    def __init__(self, num_classes=6, pretrained=True, dropout=0.5):
        super().__init__()
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=w)
        nf = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(nf, num_classes))
    def forward(self, x): return self.backbone(x)

def dicom_to_hu(dcm):
    pixel_array = dcm.pixel_array.astype(np.float32)
    slope = float(getattr(dcm, 'RescaleSlope', 1.0))
    intercept = float(getattr(dcm, 'RescaleIntercept', 0.0))
    return pixel_array * slope + intercept

def apply_ct_window(image, center, width):
    lower = center - width / 2
    upper = center + width / 2
    windowed = np.clip(image, lower, upper)
    return ((windowed - lower) / max(upper - lower, 1)).astype(np.float32)

def multi_window(hu_image):
    channels = [apply_ct_window(hu_image, c, w) for c, w in CT_WINDOWS.values()]
    return np.stack(channels, axis=0)  # (3, H, W)

def extract_features_56dim(dcm_path):
    dcm = pydicom.dcmread(str(dcm_path))
    hu = dicom_to_hu(dcm)
    brain = apply_ct_window(hu, 40, 80)
    # Histogram (32)
    hist, _ = np.histogram(brain.ravel(), bins=32, range=(0, 1))
    total = hist.sum()
    if total > 0: hist = hist / total
    hist = hist.astype(np.float32)
    # GLCM (16)
    levels = 32
    quantised = np.clip(brain * (levels-1), 0, levels-1).astype(np.uint8)
    glcm = graycomatrix(quantised, distances=[1],
                        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=levels, symmetric=True, normed=True)
    glcm_feats = []
    for prop in ['contrast', 'correlation', 'energy', 'homogeneity']:
        vals = graycoprops(glcm, prop)
        glcm_feats.extend(vals.mean(axis=0).tolist())
    glcm_feats = np.array(glcm_feats, dtype=np.float32)
    # Spatial (8)
    h, w = brain.shape
    y, x = np.ogrid[:h, :w]
    mask = brain > 0.1
    total_px = mask.sum()
    if total_px == 0:
        spatial = np.zeros(8, dtype=np.float32)
    else:
        cx = (x[0,:] * mask.sum(axis=0)).sum() / total_px
        cy = (y[:,0] * mask.sum(axis=1)).sum() / total_px
        sx = np.sqrt(((x[0,:]-cx)**2 * mask.sum(axis=0)).sum() / total_px)
        sy = np.sqrt(((y[:,0]-cy)**2 * mask.sum(axis=1)).sum() / total_px)
        spatial = np.array([cx/w, cy/h, sx/w, sy/h,
                           brain[:,:w//2].mean(), brain[:,w//2:].mean(),
                           brain[:h//2,:].mean(), brain[h//2:,:].mean()], dtype=np.float32)
    return np.concatenate([hist, glcm_feats, spatial])

class RSNADataset(Dataset):
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    def __init__(self, df, dicom_dir, size=224):
        self.df = df.reset_index(drop=True)
        self.dicom_dir = Path(dicom_dir)
        self.size = size
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        dcm_path = self.dicom_dir / f"{row['SOPInstanceUID']}.dcm"
        dcm = pydicom.dcmread(str(dcm_path))
        hu = dicom_to_hu(dcm)
        mw = multi_window(hu)
        t = torch.from_numpy(mw)
        if t.shape[1] != self.size or t.shape[2] != self.size:
            t = F.interpolate(t.unsqueeze(0), size=(self.size, self.size),
                             mode="bilinear", align_corners=False).squeeze(0)
        t = (t - self.MEAN) / self.STD
        labels = torch.tensor([row[c] for c in LABEL_COLUMNS], dtype=torch.float32)
        return t, labels

print("Model + helpers defined.")"""
    )
)

# --- CELL 4: Load models + create test dataset ---
cells.append(
    cell(
        """# Load ResNet-50
print("Loading ResNet-50...")
model = MultiWindowResNet50(num_classes=6, pretrained=False).to(device)
model.load_state_dict(torch.load(PREV_CKPT, map_location=device, weights_only=True))
model.eval()
print(f"  Loaded: {PREV_CKPT.name}")

# Load classical ML models
rf_model = joblib.load(PREV_BASELINE_MODELS["rf"]) if "rf" in PREV_BASELINE_MODELS else None
svm_model = joblib.load(PREV_BASELINE_MODELS["svm"]) if "svm" in PREV_BASELINE_MODELS else None
lr_model = joblib.load(PREV_BASELINE_MODELS["logreg"]) if "logreg" in PREV_BASELINE_MODELS else None
scaler = joblib.load(PREV_SCALER) if PREV_SCALER.exists() else None
print(f"  RF: {rf_model is not None}, SVM: {svm_model is not None}, LR: {lr_model is not None}, Scaler: {scaler is not None}")

# Create test dataset
test_dataset = RSNADataset(df_test, DICOM_DIR)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)
print(f"  Test samples: {len(test_dataset):,}")"""
    )
)

# --- CELL 5: Run inference ---
cells.append(
    cell(
        """# ResNet-50 inference with TTA
print("Running ResNet-50 inference with TTA...")
all_probs, all_labels = [], []
with torch.no_grad():
    for imgs, lbls in test_loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        logits_flip = model(torch.flip(imgs, dims=[3]))
        probs = torch.sigmoid((logits + logits_flip) / 2).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(lbls.numpy())

y_true_test = np.concatenate(all_labels)
y_prob_resnet = np.concatenate(all_probs)
print(f"  ResNet-50 done: {y_prob_resnet.shape}")

# Extract features for classical ML (cap at 5000)
print("\\nExtracting features for classical ML (max 5000 samples)...")
n_feat = min(5000, len(df_test))
feat_indices = np.random.default_rng(SEED).choice(len(df_test), n_feat, replace=False)
feat_indices.sort()

features_test = []
for i, idx in enumerate(feat_indices):
    row = df_test.iloc[idx]
    dcm_path = DICOM_DIR / f"{row['SOPInstanceUID']}.dcm"
    try:
        feat = extract_features_56dim(dcm_path)
        features_test.append(feat)
    except Exception:
        features_test.append(np.zeros(56, dtype=np.float32))
    if (i+1) % 1000 == 0:
        print(f"  {i+1}/{n_feat}")

X_test_feat = np.array(features_test)
y_true_feat = y_true_test[feat_indices]
y_prob_resnet_feat = y_prob_resnet[feat_indices]

if scaler is not None:
    X_test_scaled = scaler.transform(X_test_feat)
else:
    X_test_scaled = X_test_feat

# Classical ML predictions (any-ICH only)
y_prob_rf = rf_model.predict_proba(X_test_scaled)[:, 1] if rf_model else np.zeros(n_feat)
y_prob_svm = svm_model.predict_proba(X_test_scaled)[:, 1] if svm_model and hasattr(svm_model, 'predict_proba') else np.zeros(n_feat)
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1] if lr_model else np.zeros(n_feat)

# For classical ML, use any-ICH column
y_true_any = y_true_feat[:, -1]  # 'any' column
y_prob_resnet_any = y_prob_resnet_feat[:, -1]

print(f"\\nFeatures: {X_test_scaled.shape}")
print(f"Classical ML predictions ready (any-ICH).")"""
    )
)

# --- CELL 6: Feature Importance header ---
cells.append(cell("## 1. Feature Importance (Random Forest)", "markdown"))

# --- CELL 7: Feature importance ---
cells.append(
    cell(
        """if rf_model is not None:
    feature_names = (
        [f'hist_{i}' for i in range(32)] +
        ['glcm_contrast', 'glcm_correlation', 'glcm_energy', 'glcm_homogeneity'] +
        [f'glcm_{p}_a{a}' for a in range(1,4) for p in ['contrast','correlation','energy','homogeneity']] +
        ['centroid_x', 'centroid_y', 'spread_x', 'spread_y',
         'mean_left', 'mean_right', 'mean_top', 'mean_bottom']
    )
    # Trim/pad to match model
    n_feats = len(rf_model.feature_importances_)
    if len(feature_names) < n_feats:
        feature_names += [f'feat_{i}' for i in range(len(feature_names), n_feats)]
    feature_names = feature_names[:n_feats]

    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:20]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(indices)), importances[indices], color='#2ca02c', edgecolor='white')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title('Random Forest: Top 20 Feature Importances', fontsize=13)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'feature_importance_rf.pdf', dpi=150)
    plt.close(fig)
    print('Saved feature_importance_rf.pdf')
else:
    print('RF model not available, skipping.')"""
    )
)

# --- CELL 8: Calibration header ---
cells.append(cell("## 2. Calibration Curves", "markdown"))

# --- CELL 9: Calibration curves ---
cells.append(
    cell(
        """def compute_calibration(y_true, y_prob, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    confs, accs, counts = [], [], []
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() > 0:
            confs.append(y_prob[mask].mean())
            accs.append(y_true[mask].mean())
            counts.append(mask.sum())
    return confs, accs, counts

fig, ax = plt.subplots(figsize=(8, 8))
ax.plot([0, 1], [0, 1], 'k--', label='Perfect', linewidth=2)

for name, y_prob, color in [
    ('ResNet-50', y_prob_resnet_any, '#1f77b4'),
    ('Random Forest', y_prob_rf, '#2ca02c'),
    ('SVM', y_prob_svm, '#ff7f0e'),
    ('Logistic Regression', y_prob_lr, '#d62728'),
]:
    if np.any(y_prob > 0):
        conf, acc, _ = compute_calibration(y_true_any, y_prob)
        ax.plot(conf, acc, 'o-', label=name, color=color, markersize=6, linewidth=2)

ax.set_xlabel('Mean Predicted Probability', fontsize=12)
ax.set_ylabel('Fraction of Positives', fontsize=12)
ax.set_title('Calibration Curves (Any-ICH)', fontsize=13)
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_xlim([-0.05, 1.05])
ax.set_ylim([-0.05, 1.05])
plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'calibration_curve.pdf', dpi=150)
plt.close(fig)
print('Saved calibration_curve.pdf')"""
    )
)

# --- CELL 10: Grad-CAM header ---
cells.append(cell("## 3. Grad-CAM Visualizations", "markdown"))

# --- CELL 11: Grad-CAM ---
cells.append(
    cell(
        """def compute_gradcam(model, img_tensor, target_layer, target_class=5):
    model.eval()
    features, gradients = [], []
    def fwd_hook(m, inp, out): features.append(out)
    def bwd_hook(m, gi, go): gradients.append(go[0])
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    output = model(img_tensor)
    model.zero_grad()
    output[0, target_class].backward()
    fmap = features[0]
    grad = gradients[0]
    weights = grad.mean(dim=(2,3), keepdim=True)
    cam = (weights * fmap).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)
    cam = cam - cam.min()
    if cam.max() > 0: cam = cam / cam.max()
    h1.remove(); h2.remove()
    return cam.squeeze().cpu().detach().numpy()

# Select 4 test samples: 2 positive, 2 negative
pos_idx = df_test[df_test['any'] == 1].index[:2].tolist()
neg_idx = df_test[df_test['any'] == 0].index[:2].tolist()
sample_indices = (pos_idx + neg_idx)[:4]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
target_layer = model.backbone.layer4[-1]

for col, idx in enumerate(sample_indices):
    if col >= 4: break
    row_data = df_test.iloc[idx]
    dcm_path = DICOM_DIR / f"{row_data['SOPInstanceUID']}.dcm"
    try:
        dcm = pydicom.dcmread(str(dcm_path))
        hu = dicom_to_hu(dcm)
        mw = multi_window(hu)
        t = torch.from_numpy(mw)
        if t.shape[1] != 224 or t.shape[2] != 224:
            t = F.interpolate(t.unsqueeze(0), size=(224,224), mode="bilinear", align_corners=False).squeeze(0)
        t_norm = (t - RSNADataset.MEAN) / RSNADataset.STD
        img_tensor = t_norm.unsqueeze(0).to(device)

        cam = compute_gradcam(model, img_tensor, target_layer, target_class=5)
        cam_resized = cv2.resize(cam, (224, 224))

        display_img = (mw.transpose(1,2,0) * 255).astype(np.uint8)
        display_img = cv2.resize(display_img, (224, 224))

        axes[0, col].imshow(display_img)
        axes[0, col].set_title(f"Label: {int(row_data['any'])}")
        axes[0, col].axis('off')

        axes[1, col].imshow(display_img)
        axes[1, col].imshow(cam_resized, cmap='jet', alpha=0.5)
        axes[1, col].set_title('Grad-CAM')
        axes[1, col].axis('off')
    except Exception as e:
        axes[0, col].text(0.5, 0.5, f'Error: {e}', ha='center', va='center', fontsize=8)
        axes[0, col].axis('off')
        axes[1, col].axis('off')

plt.suptitle('Grad-CAM Examples (Any-ICH)', fontsize=14, y=0.98)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'gradcam_examples.pdf', dpi=150)
plt.close(fig)
print('Saved gradcam_examples.pdf')"""
    )
)

# --- CELL 12: DeLong header ---
cells.append(cell("## 4. DeLong Statistical Test", "markdown"))

# --- CELL 13: DeLong ---
cells.append(
    cell(
        """def delong_test(y_true, y_prob_a, y_prob_b):
    auroc_a = roc_auc_score(y_true, y_prob_a)
    auroc_b = roc_auc_score(y_true, y_prob_b)
    pos = y_true == 1; neg = y_true == 0
    pa_pos, pa_neg = y_prob_a[pos], y_prob_a[neg]
    pb_pos, pb_neg = y_prob_b[pos], y_prob_b[neg]
    n_pos, n_neg = len(pa_pos), len(pa_neg)
    V_a = np.zeros(n_pos + n_neg)
    V_b = np.zeros(n_pos + n_neg)
    for i in range(n_pos):
        V_a[i] = np.mean(pa_pos[i] > pa_neg)
        V_b[i] = np.mean(pb_pos[i] > pb_neg)
    for j in range(n_neg):
        V_a[n_pos+j] = np.mean(pa_neg[j] < pa_pos)
        V_b[n_pos+j] = np.mean(pb_neg[j] < pb_pos)
    cov = np.cov(V_a, V_b)
    var_diff = cov[0,0] + cov[1,1] - 2*cov[0,1]
    se = np.sqrt(var_diff / len(y_true))
    z = (auroc_a - auroc_b) / se if se > 0 else 0.0
    p = 2 * (1 - norm.cdf(abs(z)))
    return {"z": round(float(z), 4), "p": round(float(p), 6),
            "auroc_a": round(float(auroc_a), 4), "auroc_b": round(float(auroc_b), 4),
            "diff": round(float(auroc_a - auroc_b), 4)}

comparisons = {}
model_pairs = [
    ("ResNet50_vs_RF", y_prob_resnet_any, y_prob_rf),
    ("ResNet50_vs_SVM", y_prob_resnet_any, y_prob_svm),
    ("ResNet50_vs_LR", y_prob_resnet_any, y_prob_lr),
    ("RF_vs_SVM", y_prob_rf, y_prob_svm),
    ("RF_vs_LR", y_prob_rf, y_prob_lr),
    ("SVM_vs_LR", y_prob_svm, y_prob_lr),
]

for name, pa, pb in model_pairs:
    if np.any(pa > 0) and np.any(pb > 0):
        comparisons[name] = delong_test(y_true_any, pa, pb)

with open(OUTPUT_DIR / 'delong_results.json', 'w') as f:
    json.dump(comparisons, f, indent=2)

print('Saved delong_results.json')
print('\\nDeLong Test Results:')
for comp, r in comparisons.items():
    print(f"  {comp}: diff={r['diff']:.4f}, p={r['p']:.6f}")"""
    )
)

# --- CELL 14: CQ500 header ---
cells.append(cell("## 5. CQ500 External Validation ROC", "markdown"))

# --- CELL 15: CQ500 ---
cells.append(
    cell(
        """if CQ500_DIR is not None:
    # Discover folder structure
    ich_dir = norm_dir = None
    for candidate in [CQ500_DIR, CQ500_DIR / "Dataset"]:
        if (candidate / "ICH").exists(): ich_dir = candidate / "ICH"
        if (candidate / "Normal").exists(): norm_dir = candidate / "Normal"
    if ich_dir is None:
        for sub in CQ500_DIR.iterdir():
            if sub.is_dir():
                if (sub / "ICH").exists(): ich_dir = sub / "ICH"
                if (sub / "Normal").exists(): norm_dir = sub / "Normal"

    print(f"ICH dir: {ich_dir}")
    print(f"Normal dir: {norm_dir}")

    studies = []
    if ich_dir:
        for d in sorted(ich_dir.iterdir()):
            if d.is_dir():
                dcms = sorted(d.glob("*.dcm"))
                if dcms: studies.append({"name": d.name, "label": 1, "dcms": dcms})
    if norm_dir:
        for d in sorted(norm_dir.iterdir()):
            if d.is_dir():
                dcms = sorted(d.glob("*.dcm"))
                if dcms: studies.append({"name": d.name, "label": 0, "dcms": dcms})

    print(f"Studies: {len(studies)} ({sum(s['label'] for s in studies)} ICH, {sum(1-s['label'] for s in studies)} Normal)")

    cq_labels, cq_resnet_probs, cq_rf_probs = [], [], []
    model.eval()

    for si, study in enumerate(studies):
        slice_probs_resnet = []
        slice_features = []
        for dcm_path in study["dcms"]:
            try:
                dcm = pydicom.dcmread(dcm_path)
                hu = dicom_to_hu(dcm)
                mw = multi_window(hu)
                t = torch.from_numpy(mw)
                if t.shape[1] != 224 or t.shape[2] != 224:
                    t = F.interpolate(t.unsqueeze(0), size=(224,224), mode="bilinear", align_corners=False).squeeze(0)
                t_norm = (t - RSNADataset.MEAN) / RSNADataset.STD
                with torch.no_grad():
                    logit = model(t_norm.unsqueeze(0).to(device))
                    prob = torch.sigmoid(logit).cpu().numpy()[0, -1]
                slice_probs_resnet.append(prob)
                # Feature extraction for RF
                if rf_model is not None and scaler is not None:
                    try:
                        feat = extract_features_56dim(dcm_path)
                        slice_features.append(feat)
                    except: pass
            except: pass

        if slice_probs_resnet:
            cq_labels.append(study["label"])
            cq_resnet_probs.append(max(slice_probs_resnet))
            if slice_features and rf_model is not None and scaler is not None:
                X_feat = scaler.transform(np.array(slice_features))
                rf_probs = rf_model.predict_proba(X_feat)[:, 1]
                cq_rf_probs.append(max(rf_probs))
            else:
                cq_rf_probs.append(0.5)

        if (si+1) % 50 == 0:
            print(f"  {si+1}/{len(studies)} studies processed")

    cq_labels = np.array(cq_labels)
    cq_resnet_probs = np.array(cq_resnet_probs)
    cq_rf_probs = np.array(cq_rf_probs)

    # Plot ROC
    fpr_r, tpr_r, _ = roc_curve(cq_labels, cq_resnet_probs)
    auroc_r = roc_auc_score(cq_labels, cq_resnet_probs)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([0, 1], [0, 1], 'k--', label='Random (0.500)', linewidth=2)
    ax.plot(fpr_r, tpr_r, label=f'ResNet-50 ({auroc_r:.3f})', color='#1f77b4', linewidth=2.5)

    if rf_model is not None and np.any(cq_rf_probs != 0.5):
        fpr_rf, tpr_rf, _ = roc_curve(cq_labels, cq_rf_probs)
        auroc_rf = roc_auc_score(cq_labels, cq_rf_probs)
        ax.plot(fpr_rf, tpr_rf, label=f'Random Forest ({auroc_rf:.3f})', color='#2ca02c', linewidth=2.5)

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('CQ500 External Validation ROC (Any-ICH)', fontsize=13)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'roc_cq500.pdf', dpi=150)
    plt.close(fig)
    print(f'Saved roc_cq500.pdf (ResNet AUROC={auroc_r:.3f})')
else:
    print("CQ500 dataset not found, skipping.")"""
    )
)

# --- CELL 16: Summary header ---
cells.append(cell("## Summary", "markdown"))

# --- CELL 17: Final summary ---
cells.append(
    cell(
        """print('\\n' + '='*60)
print('All figures generated!')
print('='*60)
outputs = ['feature_importance_rf.pdf', 'calibration_curve.pdf',
           'gradcam_examples.pdf', 'delong_results.json', 'roc_cq500.pdf']
for f in outputs:
    p = OUTPUT_DIR / f
    status = f"{p.stat().st_size/1024:.1f} KB" if p.exists() else "MISSING"
    print(f"  {f:30s} {status}")"""
    )
)

# --- Build notebook ---
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

output_path = Path(__file__).parent / "RSNA_Analysis_Figures.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Generated: {output_path}")
print(f"Size: {output_path.stat().st_size / 1024:.1f} KB")
print(f"Cells: {len(cells)}")
