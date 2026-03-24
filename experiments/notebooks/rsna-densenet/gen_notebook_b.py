#!/usr/bin/env python3
"""
Generate RSNA_DenseNet_Training.ipynb
Trains DenseNet-121, resumes EfficientNet-B4, generates architecture comparison.
Expected runtime: 6-8 hours on Kaggle GPU.
"""

import json
from pathlib import Path


def cell(source, cell_type="code"):
    """Create a notebook cell."""
    if cell_type == "markdown":
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": source if isinstance(source, list) else [source],
        }
    else:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source if isinstance(source, list) else [source],
        }


def main():
    cells = []

    # Cell 0: Title
    cells.append(
        cell(
            """# RSNA ICH Detection: DenseNet-121 + Architecture Comparison

**Objective**: Train DenseNet-121, resume EfficientNet-B4 training, generate architecture comparison figure.

**Runtime**: ~6-8 hours on Kaggle GPU.

**Models**:
- ResNet-50 (loaded from previous kernel)
- EfficientNet-B4 (resumed from checkpoint)
- DenseNet-121 (trained from scratch)
- Weighted ensemble

**Outputs**:
- `best_densenet121_ich.pth` (90MB)
- `best_efficientnet_b4_ich.pth` (updated)
- `architecture_roc.pdf`
- `training_curves_arch.pdf`
- `architecture_comparison.json`
""",
            "markdown",
        )
    )

    # Cell 1: Setup + Path Discovery
    cells.append(
        cell(
            """import json
import time
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

warnings.filterwarnings('ignore')
matplotlib.use('Agg')
sns.set_style('whitegrid')
plt.rcParams.update({'font.size': 11, 'figure.dpi': 100})

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LABEL_COLUMNS = ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural", "any"]
CT_WINDOWS = {"brain": (40, 80), "subdural": (80, 200), "bone": (600, 2800)}

INPUT_ROOT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# List /kaggle/input/ for debugging
print("\\n/kaggle/input/ contents:")
for p in sorted(INPUT_ROOT.iterdir()):
    if p.is_dir():
        n = len(list(p.iterdir()))
        print(f"  {p.name}/  ({n} items)")
    else:
        print(f"  {p.name}  ({p.stat().st_size/1e6:.1f} MB)")

# Discover previous kernel output directory
PREV_OUTPUT_DIR = None
for p in sorted(INPUT_ROOT.iterdir()):
    if "rsna-ich-classical-ml" in p.name.lower() and p.is_dir():
        PREV_OUTPUT_DIR = p
        break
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

# Find ResNet-50 and EfficientNet checkpoints
RESNET_CKPT = PREV_OUTPUT_DIR / "best_resnet50_ich.pth"
if not RESNET_CKPT.exists():
    for p in PREV_OUTPUT_DIR.rglob("best_resnet50_ich.pth"):
        RESNET_CKPT = p
        break

EFFNET_CKPT = PREV_OUTPUT_DIR / "best_efficientnet_b4_ich.pth"
if not EFFNET_CKPT.exists():
    for p in PREV_OUTPUT_DIR.rglob("best_efficientnet_b4_ich.pth"):
        EFFNET_CKPT = p
        break

print(f"\\nResNet-50 checkpoint: {RESNET_CKPT} (exists={RESNET_CKPT.exists()})")
print(f"EfficientNet-B4 checkpoint: {EFFNET_CKPT} (exists={EFFNET_CKPT.exists()})")

# Discover RSNA competition data (dynamic — NOT hardcoded)
RSNA_ROOT = None
for pattern in ["rsna-intracranial-hemorrhage-detection", "*intracranial*hemorrhage*"]:
    matches = sorted(INPUT_ROOT.glob(pattern))
    if matches:
        RSNA_ROOT = matches[0]
        break

if RSNA_ROOT is None:
    for candidate in sorted(INPUT_ROOT.glob("rsna*")):
        if list(candidate.rglob("*train*.csv")):
            RSNA_ROOT = candidate
            break

if RSNA_ROOT is None:
    for csv in INPUT_ROOT.rglob("stage_2_train.csv"):
        RSNA_ROOT = INPUT_ROOT / csv.relative_to(INPUT_ROOT).parts[0]
        break

assert RSNA_ROOT is not None, "RSNA competition data not found!"

# Find labels CSV
LABELS_CSV = None
for pattern in ["stage_2_train.csv", "stage_1_train.csv", "*train*.csv"]:
    matches = list(RSNA_ROOT.rglob(pattern))
    if matches:
        LABELS_CSV = matches[0]
        break

# Find DICOM directory
dcm_dirs = [d for d in RSNA_ROOT.rglob("*") if d.is_dir() and list(d.glob("*.dcm"))[:1]]
DICOM_DIR = dcm_dirs[0] if dcm_dirs else RSNA_ROOT

print(f"\\nRSNA root: {RSNA_ROOT}")
print(f"Labels CSV: {LABELS_CSV}")
print(f"DICOM dir: {DICOM_DIR}")
"""
        )
    )

    # Cell 2: Parse labels + patient split
    cells.append(
        cell(
            """print("Parsing labels...")
df_labels = pd.read_csv(LABELS_CSV)

# Parse ID_subtype format
df_labels[["ID", "subtype"]] = df_labels["ID"].str.rsplit("_", n=1, expand=True)
df_labels["ImageId"] = df_labels["ID"].str.replace("ID_", "")

# Pivot to one row per image
df_pivot = df_labels.pivot_table(
    index="ImageId",
    columns="subtype",
    values="Label",
    aggfunc="first"
).reset_index()

print(f"Total images: {len(df_pivot):,}")
print(f"Label distribution:\\n{df_pivot[LABEL_COLUMNS].sum()}")

# Extract PatientID from DICOM headers
print("\\nExtracting PatientID from DICOM headers...")

def get_patient_id(img_id):
    try:
        dcm_path = DICOM_DIR / f"{img_id}.dcm"
        if dcm_path.exists():
            ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
            return ds.PatientID if hasattr(ds, "PatientID") else None
    except Exception:
        pass
    return None

image_ids = df_pivot["ImageId"].tolist()
patient_map = {}

with ThreadPoolExecutor(max_workers=8) as executor:
    futures = {executor.submit(get_patient_id, img_id): img_id for img_id in image_ids}
    for i, future in enumerate(as_completed(futures), 1):
        img_id = futures[future]
        patient_id = future.result()
        if patient_id:
            patient_map[img_id] = patient_id
        if i % 50000 == 0:
            print(f"  Processed {i:,}/{len(image_ids):,} images")

df_pivot["PatientID"] = df_pivot["ImageId"].map(patient_map)
df_pivot = df_pivot.dropna(subset=["PatientID"])

print(f"Images with PatientID: {len(df_pivot):,}")
print(f"Unique patients: {df_pivot['PatientID'].nunique():,}")

# Patient-level split (70/15/15)
unique_patients = sorted(df_pivot["PatientID"].unique())
n = len(unique_patients)
n_train = int(0.70 * n)
n_val = int(0.15 * n)

patients_train = unique_patients[:n_train]
patients_val = unique_patients[n_train:n_train + n_val]
patients_test = unique_patients[n_train + n_val:]

df_train = df_pivot[df_pivot["PatientID"].isin(patients_train)].reset_index(drop=True)
df_val = df_pivot[df_pivot["PatientID"].isin(patients_val)].reset_index(drop=True)
df_test = df_pivot[df_pivot["PatientID"].isin(patients_test)].reset_index(drop=True)

print(f"\\nSplit:")
print(f"  Train: {len(df_train):,} images, {len(patients_train):,} patients")
print(f"  Val:   {len(df_val):,} images, {len(patients_val):,} patients")
print(f"  Test:  {len(df_test):,} images, {len(patients_test):,} patients")
"""
        )
    )

    # Cell 3: Model classes
    cells.append(
        cell(
            """class MultiWindowResNet50(nn.Module):
    \"\"\"ResNet-50 with 3-channel multi-window CT input.\"\"\"
    def __init__(self, num_classes=6, pretrained=True, dropout=0.5):
        super().__init__()
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=w)
        nf = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(nf, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class MultiWindowEfficientNetB4(nn.Module):
    \"\"\"EfficientNet-B4 with 3-channel multi-window CT input.\"\"\"
    def __init__(self, num_classes=6, pretrained=True, dropout=0.4):
        super().__init__()
        w = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b4(weights=w)
        nf = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(nf, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class MultiWindowDenseNet121(nn.Module):
    \"\"\"DenseNet-121 with 3-channel multi-window CT input.\"\"\"
    def __init__(self, num_classes=6, pretrained=True, dropout=0.5):
        super().__init__()
        w = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=w)
        nf = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(nf, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class FocalLoss(nn.Module):
    \"\"\"Focal loss for class imbalance.\"\"\"
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
        p_t = torch.sigmoid(logits) * targets + (1 - torch.sigmoid(logits)) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


def mixup_data(x, y, alpha=0.4):
    \"\"\"Apply MixUp augmentation.\"\"\"
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0

    batch_size = x.size(0)
    idx = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    \"\"\"MixUp loss.\"\"\"
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


print("Model classes defined.")
"""
        )
    )

    # Cell 4: Dataset + DataLoader
    cells.append(
        cell(
            """def apply_ct_window(dcm_array, center, width):
    \"\"\"Apply CT windowing.\"\"\"
    lower = center - width / 2
    upper = center + width / 2
    windowed = np.clip(dcm_array, lower, upper)
    return ((windowed - lower) / (upper - lower) * 255).astype(np.uint8)


def dicom_to_hu(dcm_path):
    \"\"\"Load DICOM and convert to Hounsfield Units.\"\"\"
    ds = pydicom.dcmread(str(dcm_path))
    img = ds.pixel_array.astype(np.float32)

    # Apply rescale slope and intercept
    slope = float(ds.RescaleSlope) if hasattr(ds, "RescaleSlope") else 1.0
    intercept = float(ds.RescaleIntercept) if hasattr(ds, "RescaleIntercept") else 0.0

    return img * slope + intercept


def multi_window(dcm_path, windows=CT_WINDOWS):
    \"\"\"Load DICOM and apply multiple CT windows.\"\"\"
    hu = dicom_to_hu(dcm_path)

    channels = []
    for name in ["brain", "subdural", "bone"]:
        center, width = windows[name]
        windowed = apply_ct_window(hu, center, width)
        channels.append(windowed)

    # Stack as (H, W, 3)
    return np.stack(channels, axis=-1)


class RSNADataset(Dataset):
    \"\"\"RSNA ICH dataset with multi-window CT input.\"\"\"
    def __init__(self, df, dicom_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.dicom_dir = Path(dicom_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["ImageId"]
        labels = row[LABEL_COLUMNS].values.astype(np.float32)

        # Load multi-window image
        dcm_path = self.dicom_dir / f"{img_id}.dcm"
        img_np = multi_window(dcm_path)

        # Convert to PIL for transforms
        img_pil = Image.fromarray(img_np.astype(np.uint8))

        if self.transform:
            img_tensor = self.transform(img_pil)
        else:
            img_tensor = transforms.ToTensor()(img_pil)

        return img_tensor, torch.tensor(labels, dtype=torch.float32)


# Transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create datasets
print("Creating datasets...")
train_dataset = RSNADataset(df_train, DICOM_DIR, transform=train_transform)
val_dataset = RSNADataset(df_val, DICOM_DIR, transform=test_transform)
test_dataset = RSNADataset(df_test, DICOM_DIR, transform=test_transform)

# Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")

# Compute pos_weight for focal loss
pos_counts = df_train[LABEL_COLUMNS].sum().values
neg_counts = len(df_train) - pos_counts
pos_weight = torch.tensor(neg_counts / (pos_counts + 1e-6), dtype=torch.float32)

print(f"\\nPos weight: {pos_weight.numpy()}")
"""
        )
    )

    # Cell 5: Section header
    cells.append(cell("## 1. Train DenseNet-121", "markdown"))

    # Cell 6: Training function
    cells.append(
        cell(
            """def train_one_arch(model, train_loader, val_loader, criterion, device,
                   max_epochs=30, patience=7, lr=5e-5, mixup_alpha=0.4, ckpt_name="model"):
    \"\"\"Train a single architecture with early stopping.\"\"\"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    ckpt_path = OUTPUT_DIR / f"best_{ckpt_name}_ich.pth"
    best_auroc = 0.0
    no_improve = 0
    history = {"train_loss": [], "val_auroc": []}

    for epoch in range(max_epochs):
        t0 = time.time()

        # Training
        model.train()
        train_loss = 0.0
        n_batches = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            if mixup_alpha > 0:
                mixed_x, y_a, y_b, lam = mixup_data(imgs, labels, mixup_alpha)
                outputs = model(mixed_x)
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        avg_train_loss = train_loss / n_batches

        # Validation
        model.eval()
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                outputs = model(imgs)
                probs = torch.sigmoid(outputs).cpu().numpy()
                all_probs.append(probs)
                all_labels.append(labels.numpy())

        y_true = np.concatenate(all_labels)
        y_pred = np.concatenate(all_probs)

        # Compute per-class AUROC
        aucs = []
        for i in range(6):
            if len(np.unique(y_true[:, i])) > 1:
                auc = roc_auc_score(y_true[:, i], y_pred[:, i])
                aucs.append(auc)

        val_auroc = np.mean(aucs) if aucs else 0.0

        history["train_loss"].append(avg_train_loss)
        history["val_auroc"].append(val_auroc)

        scheduler.step()

        # Check improvement
        suffix = ""
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
            suffix = "  [saved]"
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Epoch {epoch+1:>2} ValAUROC={val_auroc:.4f} - early stop")
                break

        elapsed = time.time() - t0
        print(f"  Epoch {epoch+1:>2}/{max_epochs} TrainLoss={avg_train_loss:.4f} ValAUROC={val_auroc:.4f} ({elapsed:.0f}s){suffix}")

    # Load best checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    return model, best_auroc, history


print("Training function defined.")
"""
        )
    )

    # Cell 7: Train DenseNet
    cells.append(
        cell(
            """print("=" * 80)
print("Training DenseNet-121...")
print("=" * 80)

densenet = MultiWindowDenseNet121(num_classes=6, pretrained=True, dropout=0.5).to(device)
pw = pos_weight.to(device)
criterion = FocalLoss(gamma=2.0, pos_weight=pw)

densenet, auroc_densenet, hist_densenet = train_one_arch(
    densenet, train_loader, val_loader, criterion, device,
    max_epochs=30, patience=7, lr=5e-5, mixup_alpha=0.4, ckpt_name="densenet121"
)

print(f"\\nDenseNet-121 best validation AUROC: {auroc_densenet:.4f}")
"""
        )
    )

    # Cell 8: Section header
    cells.append(cell("## 2. Resume EfficientNet-B4", "markdown"))

    # Cell 9: Resume EfficientNet
    cells.append(
        cell(
            """print("=" * 80)
print("Resuming EfficientNet-B4 from checkpoint...")
print("=" * 80)

effnet = MultiWindowEfficientNetB4(num_classes=6, pretrained=True, dropout=0.4).to(device)

if EFFNET_CKPT.exists():
    effnet.load_state_dict(torch.load(EFFNET_CKPT, map_location=device, weights_only=True))
    print(f"Loaded checkpoint: {EFFNET_CKPT.name}")
else:
    print("WARNING: EfficientNet checkpoint not found, training from scratch")

criterion = FocalLoss(gamma=2.0, pos_weight=pw)

effnet, auroc_effnet, hist_effnet = train_one_arch(
    effnet, train_loader, val_loader, criterion, device,
    max_epochs=25, patience=7, lr=2e-5, mixup_alpha=0.4, ckpt_name="efficientnet_b4"
)

print(f"\\nEfficientNet-B4 best validation AUROC: {auroc_effnet:.4f}")
"""
        )
    )

    # Cell 10: Section header
    cells.append(cell("## 3. Load ResNet-50", "markdown"))

    # Cell 11: Load ResNet
    cells.append(
        cell(
            """print("=" * 80)
print("Loading ResNet-50 from previous kernel...")
print("=" * 80)

resnet = MultiWindowResNet50(num_classes=6, pretrained=False, dropout=0.5).to(device)

if RESNET_CKPT.exists():
    resnet.load_state_dict(torch.load(RESNET_CKPT, map_location=device, weights_only=True))
    print(f"Loaded ResNet-50 from: {RESNET_CKPT.name}")
else:
    raise FileNotFoundError(f"ResNet-50 checkpoint not found: {RESNET_CKPT}")

resnet.eval()

# Get ResNet validation AUROC for ensemble weighting
print("\\nEvaluating ResNet-50 on validation set...")
all_probs_resnet_val = []
all_labels_val = []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        outputs = resnet(imgs)
        probs = torch.sigmoid(outputs).cpu().numpy()
        all_probs_resnet_val.append(probs)
        all_labels_val.append(labels.numpy())

y_true_val = np.concatenate(all_labels_val)
y_pred_resnet_val = np.concatenate(all_probs_resnet_val)

aucs_resnet_val = []
for i in range(6):
    if len(np.unique(y_true_val[:, i])) > 1:
        auc = roc_auc_score(y_true_val[:, i], y_pred_resnet_val[:, i])
        aucs_resnet_val.append(auc)

auroc_resnet = np.mean(aucs_resnet_val) if aucs_resnet_val else 0.0
print(f"ResNet-50 validation AUROC: {auroc_resnet:.4f}")
"""
        )
    )

    # Cell 12: Section header
    cells.append(cell("## 4. Evaluate All Architectures on Test Set", "markdown"))

    # Cell 13: Evaluate with TTA
    cells.append(
        cell(
            """def evaluate_with_tta(model, loader, device):
    \"\"\"Evaluate model with test-time augmentation (horizontal flip).\"\"\"
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)

            # Original + horizontal flip
            logits = model(imgs)
            logits_flip = model(torch.flip(imgs, dims=[3]))

            # Average predictions
            probs = torch.sigmoid((logits + logits_flip) / 2).cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels.numpy())

    return np.concatenate(all_labels), np.concatenate(all_probs)


print("=" * 80)
print("Evaluating all architectures on test set with TTA...")
print("=" * 80)

y_test, y_prob_resnet = evaluate_with_tta(resnet, test_loader, device)
print("ResNet-50 evaluated")

_, y_prob_effnet = evaluate_with_tta(effnet, test_loader, device)
print("EfficientNet-B4 evaluated")

_, y_prob_densenet = evaluate_with_tta(densenet, test_loader, device)
print("DenseNet-121 evaluated")

print(f"\\nTest set shape: {y_test.shape}")
print(f"Predictions shape: {y_prob_resnet.shape}")
"""
        )
    )

    # Cell 14: Bootstrap CIs + results table
    cells.append(
        cell(
            """def bootstrap_auroc(y_true, y_pred, n_bootstrap=1000, ci=0.95):
    \"\"\"Compute bootstrap confidence interval for AUROC.\"\"\"
    n_samples = len(y_true)
    aurocs = []

    for _ in range(n_bootstrap):
        idx = np.random.choice(n_samples, size=n_samples, replace=True)
        y_t = y_true[idx]
        y_p = y_pred[idx]

        if len(np.unique(y_t)) > 1:
            aurocs.append(roc_auc_score(y_t, y_p))

    aurocs = np.array(aurocs)
    mean_auroc = aurocs.mean()
    lower = np.percentile(aurocs, (1 - ci) / 2 * 100)
    upper = np.percentile(aurocs, (1 + ci) / 2 * 100)

    return mean_auroc, lower, upper


print("Computing bootstrap confidence intervals...")

results = {
    "ResNet-50": {},
    "EfficientNet-B4": {},
    "DenseNet-121": {}
}

model_preds = {
    "ResNet-50": y_prob_resnet,
    "EfficientNet-B4": y_prob_effnet,
    "DenseNet-121": y_prob_densenet
}

for model_name, y_pred in model_preds.items():
    print(f"\\n{model_name}:")

    # Per-class metrics
    for i, label in enumerate(LABEL_COLUMNS):
        if len(np.unique(y_test[:, i])) > 1:
            mean_auc, lower, upper = bootstrap_auroc(y_test[:, i], y_pred[:, i])
            results[model_name][label] = {
                "auroc": mean_auc,
                "ci_lower": lower,
                "ci_upper": upper
            }
            print(f"  {label:20s}: {mean_auc:.4f} [{lower:.4f}, {upper:.4f}]")

    # Macro average
    aucs = [results[model_name][label]["auroc"] for label in LABEL_COLUMNS if label in results[model_name]]
    macro_auroc = np.mean(aucs) if aucs else 0.0
    results[model_name]["macro"] = {"auroc": macro_auroc}
    print(f"  {'Macro AUROC':20s}: {macro_auroc:.4f}")

# Save results
with open(OUTPUT_DIR / "architecture_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

print("\\nResults saved to architecture_comparison.json")
"""
        )
    )

    # Cell 15: Section header
    cells.append(cell("## 5. Architecture Comparison ROC Curves", "markdown"))

    # Cell 16: ROC figure
    cells.append(
        cell(
            """print("Generating architecture comparison ROC curves...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

colors = {
    "ResNet-50": "#1f77b4",
    "EfficientNet-B4": "#ff7f0e",
    "DenseNet-121": "#2ca02c"
}

for i, label in enumerate(LABEL_COLUMNS):
    ax = axes[i]

    if len(np.unique(y_test[:, i])) > 1:
        for model_name, y_pred in model_preds.items():
            fpr, tpr, _ = roc_curve(y_test[:, i], y_pred[:, i])
            auc_val = results[model_name][label]["auroc"]
            ci_lower = results[model_name][label]["ci_lower"]
            ci_upper = results[model_name][label]["ci_upper"]

            ax.plot(
                fpr, tpr,
                label=f"{model_name} (AUC={auc_val:.3f} [{ci_lower:.3f}, {ci_upper:.3f}])",
                color=colors[model_name],
                linewidth=2
            )

        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3)
        ax.set_xlabel('False Positive Rate', fontsize=11)
        ax.set_ylabel('True Positive Rate', fontsize=11)
        ax.set_title(f'{label.replace("_", " ").title()} ICH', fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
    else:
        ax.text(0.5, 0.5, f'Insufficient data for {label}',
                ha='center', va='center', fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "architecture_roc.pdf", dpi=300, bbox_inches='tight')
print("Saved: architecture_roc.pdf")
plt.show()
"""
        )
    )

    # Cell 17: Section header
    cells.append(cell("## 6. Ensemble", "markdown"))

    # Cell 18: Ensemble
    cells.append(
        cell(
            """print("=" * 80)
print("Building weighted ensemble...")
print("=" * 80)

# Weight by validation AUROC
weights = {
    "ResNet-50": auroc_resnet,
    "EfficientNet-B4": auroc_effnet,
    "DenseNet-121": auroc_densenet
}

print(f"\\nEnsemble weights:")
for name, w in weights.items():
    print(f"  {name:20s}: {w:.4f}")

total_weight = sum(weights.values())
normalized_weights = {k: v / total_weight for k, v in weights.items()}

print(f"\\nNormalized weights:")
for name, w in normalized_weights.items():
    print(f"  {name:20s}: {w:.4f}")

# Compute weighted ensemble predictions
y_prob_ensemble = (
    y_prob_resnet * normalized_weights["ResNet-50"] +
    y_prob_effnet * normalized_weights["EfficientNet-B4"] +
    y_prob_densenet * normalized_weights["DenseNet-121"]
)

# Evaluate ensemble
print(f"\\nEnsemble results:")
results["Ensemble"] = {}

for i, label in enumerate(LABEL_COLUMNS):
    if len(np.unique(y_test[:, i])) > 1:
        mean_auc, lower, upper = bootstrap_auroc(y_test[:, i], y_prob_ensemble[:, i])
        results["Ensemble"][label] = {
            "auroc": mean_auc,
            "ci_lower": lower,
            "ci_upper": upper
        }
        print(f"  {label:20s}: {mean_auc:.4f} [{lower:.4f}, {upper:.4f}]")

# Macro average
aucs_ensemble = [results["Ensemble"][label]["auroc"] for label in LABEL_COLUMNS if label in results["Ensemble"]]
macro_auroc_ensemble = np.mean(aucs_ensemble) if aucs_ensemble else 0.0
results["Ensemble"]["macro"] = {"auroc": macro_auroc_ensemble}
print(f"  {'Macro AUROC':20s}: {macro_auroc_ensemble:.4f}")

# Save updated results
with open(OUTPUT_DIR / "architecture_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

print("\\nUpdated results saved to architecture_comparison.json")
"""
        )
    )

    # Cell 19: Training curves
    cells.append(
        cell(
            """print("Generating training curves...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# DenseNet-121
ax = axes[0]
ax.plot(hist_densenet["train_loss"], label="Train Loss", color="#2ca02c", linewidth=2)
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Loss", fontsize=11, color="#2ca02c")
ax.tick_params(axis='y', labelcolor="#2ca02c")
ax.set_title("DenseNet-121 Training", fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

ax2 = ax.twinx()
ax2.plot(hist_densenet["val_auroc"], label="Val AUROC", color="#d62728", linewidth=2)
ax2.set_ylabel("AUROC", fontsize=11, color="#d62728")
ax2.tick_params(axis='y', labelcolor="#d62728")
ax2.set_ylim([0.5, 1.0])

# EfficientNet-B4
ax = axes[1]
ax.plot(hist_effnet["train_loss"], label="Train Loss", color="#ff7f0e", linewidth=2)
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Loss", fontsize=11, color="#ff7f0e")
ax.tick_params(axis='y', labelcolor="#ff7f0e")
ax.set_title("EfficientNet-B4 Training (Resumed)", fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

ax2 = ax.twinx()
ax2.plot(hist_effnet["val_auroc"], label="Val AUROC", color="#d62728", linewidth=2)
ax2.set_ylabel("AUROC", fontsize=11, color="#d62728")
ax2.tick_params(axis='y', labelcolor="#d62728")
ax2.set_ylim([0.5, 1.0])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves_arch.pdf", dpi=300, bbox_inches='tight')
print("Saved: training_curves_arch.pdf")
plt.show()
"""
        )
    )

    # Cell 20: Summary header
    cells.append(cell("## Summary", "markdown"))

    # Cell 21: Final summary
    cells.append(
        cell(
            """print("=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

print("\\nMacro AUROC (Test Set):")
for model_name in ["ResNet-50", "EfficientNet-B4", "DenseNet-121", "Ensemble"]:
    auroc = results[model_name]["macro"]["auroc"]
    print(f"  {model_name:20s}: {auroc:.4f}")

print("\\nBest single architecture:", max(
    [("ResNet-50", auroc_resnet), ("EfficientNet-B4", auroc_effnet), ("DenseNet-121", auroc_densenet)],
    key=lambda x: x[1]
)[0])

print(f"\\nEnsemble improvement: {macro_auroc_ensemble - max(auroc_resnet, auroc_effnet, auroc_densenet):.4f}")

print("\\nOutputs:")
outputs = [
    "best_densenet121_ich.pth",
    "best_efficientnet_b4_ich.pth",
    "architecture_roc.pdf",
    "training_curves_arch.pdf",
    "architecture_comparison.json"
]

for fname in outputs:
    fpath = OUTPUT_DIR / fname
    if fpath.exists():
        size_mb = fpath.stat().st_size / 1e6
        print(f"  {fname:40s} ({size_mb:.1f} MB)")
    else:
        print(f"  {fname:40s} (NOT FOUND)")

print("\\nNotebook complete!")
"""
        )
    )

    # Build notebook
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

    # Write notebook
    output_dir = Path(__file__).parent
    output_path = output_dir / "RSNA_DenseNet_Training.ipynb"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)

    print(f"Generated: {output_path}")
    print(f"Size: {output_path.stat().st_size / 1024:.1f} KB")
    print(f"Cells: {len(cells)}")


if __name__ == "__main__":
    main()
