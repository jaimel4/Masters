"""
Self-contained utility module for ICH detection on Kaggle.
No project imports — everything inlined for portability.

References:
    - Flanders et al. (2020): RSNA 2019 dataset
    - Kuo et al. (2019): Multi-window CT technique
    - He et al. (2016): ResNet-50
    - Selvaraju et al. (2017): Grad-CAM
"""

import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from torchvision import models

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 11})

# ── Constants ──────────────────────────────────────────────────────────────

CT_WINDOWS = {"brain": (40, 80), "subdural": (80, 200), "bone": (600, 2800)}
LABEL_COLUMNS = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ── CT Preprocessing ──────────────────────────────────────────────────────


def apply_ct_window_2d(image, center, width):
    """Apply CT windowing to a 2D HU image, normalise to [0, 1]."""
    lo = center - width // 2
    hi = center + width // 2
    w = np.clip(image, lo, hi)
    return ((w - lo) / max(hi - lo, 1)).astype(np.float32)


def multi_window_image(image, windows=None):
    """Stack 3 CT windows as RGB channels (Kuo et al. 2019). Returns (3,H,W)."""
    if windows is None:
        windows = CT_WINDOWS
    return np.stack([apply_ct_window_2d(image, c, w) for c, w in windows.values()], axis=0)


def dicom_to_hu(dcm):
    """Convert pydicom Dataset to Hounsfield units."""
    arr = dcm.pixel_array.astype(np.float32)
    slope = float(getattr(dcm, "RescaleSlope", 1.0))
    intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
    return arr * slope + intercept


def get_device():
    """Best available device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Dataset Parsing ───────────────────────────────────────────────────────


def parse_rsna_labels(csv_path):
    """Parse RSNA competition CSV into one-row-per-slice DataFrame.

    RSNA format: ID_{sop_uid}_{subtype}, Label
    Output: SOPInstanceUID | PatientID | epidural | ... | any
    """
    raw = pd.read_csv(csv_path)
    split_ids = raw["ID"].str.rsplit("_", n=1, expand=True)
    raw["SOPInstanceUID"] = split_ids[0].str.replace("ID_", "", regex=False)
    raw["subtype"] = split_ids[1]
    pivoted = raw.pivot_table(
        index="SOPInstanceUID", columns="subtype", values="Label", aggfunc="max"
    ).reset_index()
    for col in LABEL_COLUMNS:
        if col not in pivoted.columns:
            pivoted[col] = 0
        pivoted[col] = pivoted[col].fillna(0).astype(int)
    return pivoted[["SOPInstanceUID"] + LABEL_COLUMNS].copy()


def add_patient_ids(labels_df, dicom_dir):
    """Add PatientID column by reading DICOM headers (sampled for speed)."""
    import pydicom

    sop_to_patient = {}
    dcm_files = list(Path(dicom_dir).glob("*.dcm"))
    for f in dcm_files:
        try:
            dcm = pydicom.dcmread(f, stop_before_pixels=True)
            sop = str(getattr(dcm, "SOPInstanceUID", ""))
            pid = str(getattr(dcm, "PatientID", sop))
            sop_to_patient[sop] = pid
        except Exception:
            continue
    # Match by filename if DICOM reading is too slow
    for _, row in labels_df.iterrows():
        sop = row["SOPInstanceUID"]
        if sop not in sop_to_patient:
            sop_to_patient[sop] = sop[:12]  # Use SOP prefix as pseudo-patient
    labels_df["PatientID"] = labels_df["SOPInstanceUID"].map(sop_to_patient)
    labels_df["PatientID"] = labels_df["PatientID"].fillna(labels_df["SOPInstanceUID"].str[:12])
    return labels_df


def create_patient_splits(labels_df, train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=42):
    """Patient-level stratified split. Returns dict of PatientID lists."""
    rng = np.random.default_rng(seed)
    patient_labels = labels_df.groupby("PatientID")["any"].max().reset_index()
    splits = {"train": [], "val": [], "test": []}
    for label_val in [0, 1]:
        patients = patient_labels[patient_labels["any"] == label_val]["PatientID"].values.copy()
        rng.shuffle(patients)
        n = len(patients)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        splits["train"].extend(patients[:n_train].tolist())
        splits["val"].extend(patients[n_train : n_train + n_val].tolist())
        splits["test"].extend(patients[n_train + n_val :].tolist())
    return splits


class RSNADataset(torch.utils.data.Dataset):
    """PyTorch Dataset for RSNA 2019 ICH DICOM slices."""

    def __init__(self, dicom_dir, labels_df, patient_ids=None, image_size=224, transform=None):
        self.dicom_dir = Path(dicom_dir)
        self.image_size = image_size
        self.transform = transform
        df = labels_df.copy()
        if patient_ids is not None:
            df = df[df["PatientID"].isin(patient_ids)].reset_index(drop=True)
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sop = row["SOPInstanceUID"]
        labels = torch.tensor([int(row[c]) for c in LABEL_COLUMNS], dtype=torch.float32)
        # Load DICOM
        dcm_path = self.dicom_dir / f"ID_{sop}.dcm"
        if not dcm_path.exists():
            dcm_path = self.dicom_dir / f"{sop}.dcm"
        try:
            import pydicom

            dcm = pydicom.dcmread(dcm_path)
            hu = dicom_to_hu(dcm)
        except Exception:
            hu = np.zeros((512, 512), dtype=np.float32)
        img = multi_window_image(hu)  # (3, H, W)
        tensor = torch.from_numpy(img)
        if tensor.shape[1] != self.image_size or tensor.shape[2] != self.image_size:
            tensor = nn.functional.interpolate(
                tensor.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        # ImageNet normalisation
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - mean) / std
        if self.transform:
            tensor = self.transform(tensor)
        return tensor, labels

    def get_class_weights(self):
        """Inverse class prevalence for BCEWithLogitsLoss pos_weight."""
        arr = self.df[LABEL_COLUMNS].values
        pos = arr.sum(axis=0).astype(float)
        neg = len(arr) - pos
        return torch.tensor(np.maximum(neg, 1) / np.maximum(pos, 1), dtype=torch.float32)


# ── Feature Extraction (Classical ML) ─────────────────────────────────────


def extract_histogram_features(image, bins=32):
    """Normalised intensity histogram from a 2D image."""
    hist, _ = np.histogram(image.ravel(), bins=bins, range=(0.0, 1.0))
    total = hist.sum()
    if total > 0:
        hist = hist.astype(np.float64) / total
    return hist.astype(np.float32)


def extract_glcm_features(image):
    """GLCM texture features (contrast, correlation, energy, homogeneity)."""
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    quantised = np.clip(image * 31, 0, 31).astype(np.uint8)
    try:
        from skimage.feature import graycomatrix, graycoprops

        glcm = graycomatrix(
            quantised, distances=[1], angles=angles, levels=32, symmetric=True, normed=True
        )
        feats = []
        for prop in ["contrast", "correlation", "energy", "homogeneity"]:
            feats.extend(graycoprops(glcm, prop).mean(axis=0).tolist())
        return np.array(feats, dtype=np.float32)
    except ImportError:
        return np.zeros(4 * len(angles), dtype=np.float32)


def extract_spatial_features(image):
    """12 spatial statistics from a 2D image."""
    h, w = image.shape
    flat = image.ravel()
    mean_v = float(np.mean(flat))
    std_v = float(np.std(flat))
    if std_v > 1e-8:
        centered = flat - mean_v
        skew = float(np.mean(centered**3) / (std_v**3))
        kurt = float(np.mean(centered**4) / (std_v**4) - 3.0)
    else:
        skew, kurt = 0.0, 0.0
    total = image.sum()
    if total > 1e-8:
        yy, xx = np.mgrid[:h, :w]
        cy = float((yy * image).sum() / total) / h
        cx = float((xx * image).sum() / total) / w
        sy = float(np.sqrt(((yy / h - cy) ** 2 * image).sum() / total))
        sx = float(np.sqrt(((xx / w - cx) ** 2 * image).sum() / total))
    else:
        cy, cx, sy, sx = 0.5, 0.5, 0.0, 0.0
    mid_w = w // 2
    left, right = image[:, :mid_w], np.fliplr(image[:, w - mid_w :])
    lr_sym = float(1.0 - np.mean(np.abs(left - right))) if left.shape == right.shape else 0.5
    mid_h = h // 2
    top, bot = image[:mid_h, :], np.flipud(image[h - mid_h :, :])
    tb_sym = float(1.0 - np.mean(np.abs(top - bot))) if top.shape == bot.shape else 0.5
    return np.array(
        [
            mean_v,
            std_v,
            skew,
            kurt,
            cy,
            cx,
            sy,
            sx,
            lr_sym,
            tb_sym,
            float(np.max(flat)),
            float(np.min(flat)),
        ],
        dtype=np.float32,
    )


def extract_features(image):
    """Full feature vector (~60 dim) from a CT slice. Input: (C,H,W) or (H,W)."""
    if image.ndim == 3:
        image = image[0]
    return np.concatenate(
        [
            extract_histogram_features(image),
            extract_glcm_features(image),
            extract_spatial_features(image),
        ]
    )


# ── Deep Learning Model ───────────────────────────────────────────────────


class MultiWindowResNet50(nn.Module):
    """ResNet-50 for multi-label ICH detection (Kuo et al. 2019)."""

    def __init__(self, num_classes=6, pretrained=True, dropout=0.5):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        n_feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_feat, num_classes))
        self.num_classes = num_classes

    def forward(self, x):
        return self.backbone(x)

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)
            return torch.sigmoid(self.forward(x))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path, map_location="cpu"):
        self.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))

    def get_grad_cam_target_layer(self):
        return self.backbone.layer4


# ── Training ──────────────────────────────────────────────────────────────


def _compute_auroc(y_true, y_prob):
    """Per-class and macro AUROC."""
    results = {}
    aurocs = []
    for i, label in enumerate(LABEL_COLUMNS):
        if len(np.unique(y_true[:, i])) > 1:
            auc = roc_auc_score(y_true[:, i], y_prob[:, i])
            results[label] = round(auc, 4)
            aurocs.append(auc)
        else:
            results[label] = None
    results["macro_avg"] = round(np.mean(aurocs), 4) if aurocs else 0.0
    return results


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, n = 0.0, 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), lbls)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return {"loss": total_loss / max(n, 1)}


@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    all_labels, all_probs = [], []
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        logits = model(imgs)
        total_loss += criterion(logits, lbls).item()
        n += 1
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(lbls.cpu().numpy())
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    auroc = _compute_auroc(y_true, y_prob)
    return {
        "loss": total_loss / max(n, 1),
        "auroc": auroc,
        "auroc_macro": auroc.get("macro_avg", 0.0),
        "y_true": y_true,
        "y_prob": y_prob,
    }


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    max_epochs=20,
    lr=1e-4,
    patience=5,
    pos_weight=None,
    checkpoint_path=None,
):
    """Full training loop with early stopping. Returns history dict."""
    model = model.to(device)
    pw = pos_weight.to(device) if pos_weight is not None else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    history = {"train_loss": [], "val_loss": [], "val_auroc_macro": [], "lr": []}
    best_auroc, best_epoch, no_improve = 0.0, 0, 0

    print(f"Training on {device} for up to {max_epochs} epochs")
    print(f"{'Ep':>4} {'TrLoss':>8} {'VaLoss':>8} {'VaAUROC':>8} {'LR':>10}")
    print("-" * 44)

    for epoch in range(max_epochs):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step()
        cur_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(round(tr["loss"], 4))
        history["val_loss"].append(round(va["loss"], 4))
        history["val_auroc_macro"].append(round(va["auroc_macro"], 4))
        history["lr"].append(round(cur_lr, 6))

        dt = time.time() - t0
        print(
            f"{epoch+1:>4} {tr['loss']:>8.4f} {va['loss']:>8.4f} "
            f"{va['auroc_macro']:>8.4f} {cur_lr:>10.6f} ({dt:.0f}s)"
        )

        if va["auroc_macro"] > best_auroc:
            best_auroc = va["auroc_macro"]
            best_epoch = epoch + 1
            no_improve = 0
            if checkpoint_path:
                model.save(checkpoint_path)
                print(f"  -> saved (AUROC={best_auroc:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stop at epoch {epoch+1}")
                break

    return {
        "best_epoch": best_epoch,
        "best_val_auroc_macro": round(best_auroc, 4),
        "total_epochs": epoch + 1,
        "history": history,
    }


# ── Evaluation ────────────────────────────────────────────────────────────


def compute_auroc_with_ci(y_true, y_prob, n_bootstrap=1000, seed=42):
    """AUROC with bootstrap 95% CIs per class + macro."""
    rng = np.random.default_rng(seed)
    if y_true.ndim == 1:
        y_true, y_prob = y_true.reshape(-1, 1), y_prob.reshape(-1, 1)
    results = {}
    for c in range(y_true.shape[1]):
        name = LABEL_COLUMNS[c] if c < len(LABEL_COLUMNS) else f"class_{c}"
        if len(np.unique(y_true[:, c])) < 2:
            results[name] = {"auroc": None, "ci_lower": None, "ci_upper": None}
            continue
        auc = roc_auc_score(y_true[:, c], y_prob[:, c])
        boots = []
        n = len(y_true)
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y_true[idx, c])) > 1:
                boots.append(roc_auc_score(y_true[idx, c], y_prob[idx, c]))
        ci_lo = float(np.percentile(boots, 2.5)) if boots else auc
        ci_hi = float(np.percentile(boots, 97.5)) if boots else auc
        results[name] = {
            "auroc": round(auc, 4),
            "ci_lower": round(ci_lo, 4),
            "ci_upper": round(ci_hi, 4),
        }
    valid = [r["auroc"] for r in results.values() if r["auroc"] is not None]
    results["macro_avg"] = {
        "auroc": round(np.mean(valid), 4) if valid else 0.0,
        "ci_lower": (
            round(
                np.mean([r["ci_lower"] for r in results.values() if r["ci_lower"] is not None]), 4
            )
            if valid
            else 0.0
        ),
        "ci_upper": (
            round(
                np.mean([r["ci_upper"] for r in results.values() if r["ci_upper"] is not None]), 4
            )
            if valid
            else 0.0
        ),
    }
    return results


def compute_optimal_threshold(y_true, y_prob):
    """Optimal threshold via Youden's J. Returns (threshold, metrics_dict)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    best_idx = np.argmax(tpr - fpr)
    thresh = float(thresholds[best_idx])
    y_pred = (y_prob >= thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    return thresh, {
        "threshold": round(thresh, 4),
        "sensitivity": round(tp / max(tp + fn, 1), 4),
        "specificity": round(tn / max(tn + fp, 1), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "confusion_matrix": cm.tolist(),
    }


def compute_roc_data(y_true, y_prob):
    """Compute FPR/TPR for each class. Returns dict of {label: {fpr, tpr, auroc}}."""
    if y_true.ndim == 1:
        y_true, y_prob = y_true.reshape(-1, 1), y_prob.reshape(-1, 1)
    data = {}
    for c in range(y_true.shape[1]):
        name = LABEL_COLUMNS[c] if c < len(LABEL_COLUMNS) else f"class_{c}"
        if len(np.unique(y_true[:, c])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true[:, c], y_prob[:, c])
        data[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "auroc": round(roc_auc_score(y_true[:, c], y_prob[:, c]), 4),
        }
    return data


# ── Visualization ─────────────────────────────────────────────────────────


def plot_class_distribution(labels_df, output_path):
    """Bar chart of ICH subtype prevalence."""
    fig, ax = plt.subplots(figsize=(10, 5))
    pos = [int(labels_df[c].sum()) for c in LABEL_COLUMNS]
    neg = [len(labels_df) - p for p in pos]
    x = np.arange(6)
    ax.bar(x - 0.175, pos, 0.35, label="Positive", color="#d62728")
    ax.bar(x + 0.175, neg, 0.35, label="Negative", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in LABEL_COLUMNS])
    ax.set_ylabel("Count")
    ax.set_title("RSNA 2019 Subset: Label Distribution")
    ax.legend()
    for i, (p, n) in enumerate(zip(pos, neg, strict=False)):
        if p + n > 0:
            ax.text(i, max(p, n) * 1.02, f"{100*p/(p+n):.1f}%", ha="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history, output_path):
    """Loss + AUROC vs epoch."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    a1.plot(epochs, history["train_loss"], "o-", label="Train", ms=4)
    a1.plot(epochs, history["val_loss"], "s-", label="Val", ms=4)
    a1.set_xlabel("Epoch")
    a1.set_ylabel("Loss")
    a1.set_title("Loss")
    a1.legend()
    a2.plot(epochs, history["val_auroc_macro"], "D-", color="green", ms=4)
    best_ep = int(np.argmax(history["val_auroc_macro"])) + 1
    best_v = max(history["val_auroc_macro"])
    a2.axvline(best_ep, color="red", ls="--", alpha=0.5)
    a2.annotate(
        f"{best_v:.4f}",
        xy=(best_ep, best_v),
        xytext=(best_ep + 0.5, best_v - 0.02),
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color="red"),
    )
    a2.set_xlabel("Epoch")
    a2.set_ylabel("AUROC (macro)")
    a2.set_title("Validation AUROC")
    a2.set_ylim(0.4, 1.0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(model_roc_data, output_path):
    """ROC curves per subtype, all models overlaid.

    Args:
        model_roc_data: {model_name: {label: {fpr, tpr, auroc}}}
    """
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    for i, label in enumerate(LABEL_COLUMNS):
        ax = axes[i]
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        for j, (mname, roc_dict) in enumerate(model_roc_data.items()):
            if label in roc_dict:
                d = roc_dict[label]
                ax.plot(
                    d["fpr"],
                    d["tpr"],
                    color=colors[j % len(colors)],
                    label=f"{mname} ({d['auroc']:.3f})",
                    lw=2,
                )
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_title(label.replace("_", " ").title())
        ax.legend(fontsize=8, loc="lower right")
    plt.suptitle("ROC Curves by ICH Subtype", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(model_cm_data, output_path):
    """Confusion matrices for all models.

    Args:
        model_cm_data: {model_name: 2x2 list}
    """
    n = len(model_cm_data)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]
    for idx, (name, cm_list) in enumerate(model_cm_data.items()):
        ax = axes[idx]
        cm = np.array(cm_list)
        total = cm.sum()
        annot = np.array(
            [
                [
                    f"TN\n{cm[0,0]}\n({100*cm[0,0]/max(total,1):.0f}%)",
                    f"FP\n{cm[0,1]}\n({100*cm[0,1]/max(total,1):.0f}%)",
                ],
                [
                    f"FN\n{cm[1,0]}\n({100*cm[1,0]/max(total,1):.0f}%)",
                    f"TP\n{cm[1,1]}\n({100*cm[1,1]/max(total,1):.0f}%)",
                ],
            ]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="YlOrRd_r",
            cbar=False,
            ax=ax,
            xticklabels=["Pred Normal", "Pred ICH"],
            yticklabels=["Actual Normal", "Actual ICH"],
            linewidths=2,
            linecolor="white",
        )
        ax.set_title(name)
    plt.suptitle("Confusion Matrices (Binary: Any ICH)", fontsize=14)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_gradcam(model, image_tensor, device, target_class=5):
    """Grad-CAM heatmap for a single image. Returns (224,224) array."""
    model.eval()
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.to(device).requires_grad_(True)
    target_layer = model.get_grad_cam_target_layer()
    grads, acts = [], []
    fh = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    bh = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    out = model(image_tensor)
    model.zero_grad()
    out[0, target_class].backward()
    fh.remove()
    bh.remove()
    g = grads[0].detach().cpu()
    a = acts[0].detach().cpu()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = nn.functional.relu((w * a).sum(dim=1, keepdim=True))
    cam = (
        nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        .squeeze()
        .numpy()
    )
    mn, mx = cam.min(), cam.max()
    return (cam - mn) / (mx - mn + 1e-8)
