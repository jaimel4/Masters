#!/usr/bin/env python3
"""
Generate RSNA_DenseNet_Training.ipynb programmatically.
This notebook trains DenseNet-121, resumes EfficientNet-B4, and compares all architectures.
"""

import json
from pathlib import Path


def create_markdown_cell(text):
    """Create a markdown cell."""
    return {"cell_type": "markdown", "metadata": {}, "source": [text.strip() + "\n"]}


def create_code_cell(code):
    """Create a code cell."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [code.strip() + "\n"],
    }


def main():
    cells = []

    # Title
    cells.append(
        create_markdown_cell(
            """
# RSNA ICH: DenseNet + Architecture Comparison

This notebook:
- Resumes EfficientNet-B4 training from 5-epoch checkpoint
- Trains DenseNet-121 from scratch
- Compares ResNet-50, EfficientNet-B4, DenseNet-121, and weighted ensemble
- Produces architecture ROC curves and comparison table

**Estimated runtime**: 6-8 hours on Kaggle GPU
    """
        )
    )

    # Imports
    cells.append(create_markdown_cell("## Setup and Imports"))
    cells.append(
        create_code_cell(
            """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import pydicom
import cv2
from tqdm.notebook import tqdm
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import roc_auc_score, roc_curve
import scipy.stats as stats

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
    """
        )
    )

    # Constants
    cells.append(create_markdown_cell("## Constants and Configuration"))
    cells.append(
        create_code_cell(
            """
# Input paths
KAGGLE_INPUT = Path('/kaggle/input/rsna-intracranial-hemorrhage-detection')
STAGE_2_TRAIN = KAGGLE_INPUT / 'stage_2_train'
STAGE_2_TRAIN_CSV = KAGGLE_INPUT / 'stage_2_train.csv'

# Checkpoint from previous notebook
CHECKPOINT_PATH = Path('/kaggle/input/rsna-ich-classical-ml-vs-deep-learning/efficientnetb4_epoch5.pth')
RESNET_CHECKPOINT = Path('/kaggle/input/rsna-ich-classical-ml-vs-deep-learning/best_resnet50_ich.pth')

# Output paths
OUTPUT_DIR = Path('/kaggle/working')
OUTPUT_DIR.mkdir(exist_ok=True)

# Label columns
LABEL_COLUMNS = [
    'epidural', 'intraparenchymal', 'intraventricular',
    'subarachnoid', 'subdural', 'any'
]

# CT windowing parameters
WINDOWS = {
    'brain': {'level': 40, 'width': 80},
    'subdural': {'level': 80, 'width': 200},
    'bone': {'level': 600, 'width': 2800}
}

# Training parameters
BATCH_SIZE = 32
NUM_WORKERS = 4
EFFICIENTNET_MAX_EPOCHS = 25  # Resume from epoch 5
DENSENET_MAX_EPOCHS = 30
MIXUP_ALPHA = 0.4
EARLY_STOP_PATIENCE = 7

print(f"Batch size: {BATCH_SIZE}")
print(f"Label columns: {LABEL_COLUMNS}")
print(f"CT windows: {list(WINDOWS.keys())}")
    """
        )
    )

    # Data loading
    cells.append(create_markdown_cell("## Data Loading and Patient Split"))
    cells.append(
        create_code_cell(
            """
# Load labels
print("Loading labels...")
df = pd.read_csv(STAGE_2_TRAIN_CSV)

# Parse image IDs and labels
df[['image_id', 'subtype']] = df['ID'].str.rsplit('_', n=1, expand=True)
df = df.pivot(index='image_id', columns='subtype', values='Label').reset_index()
df.columns.name = None

# Verify all label columns exist
for col in LABEL_COLUMNS:
    assert col in df.columns, f"Missing label column: {col}"

print(f"Total images: {len(df)}")
print(f"Label distribution:")
for col in LABEL_COLUMNS:
    print(f"  {col}: {df[col].sum()} ({100*df[col].mean():.2f}%)")

# Extract patient IDs
df['patient_id'] = df['image_id'].str.split('_').str[1]
patient_ids = sorted(df['patient_id'].unique())
print(f"Total patients: {len(patient_ids)}")

# Split patients (70/15/15)
rng = np.random.default_rng(SEED)
rng.shuffle(patient_ids)
n_train = int(0.70 * len(patient_ids))
n_val = int(0.15 * len(patient_ids))

train_patients = patient_ids[:n_train]
val_patients = patient_ids[n_train:n_train+n_val]
test_patients = patient_ids[n_train+n_val:]

print(f"Train patients: {len(train_patients)}")
print(f"Val patients: {len(val_patients)}")
print(f"Test patients: {len(test_patients)}")

# Split dataframe
train_df = df[df['patient_id'].isin(train_patients)].copy()
val_df = df[df['patient_id'].isin(val_patients)].copy()
test_df = df[df['patient_id'].isin(test_patients)].copy()

print(f"Train images: {len(train_df)}")
print(f"Val images: {len(val_df)}")
print(f"Test images: {len(test_df)}")
    """
        )
    )

    # Dataset class
    cells.append(create_markdown_cell("## Dataset Class"))
    cells.append(
        create_code_cell(
            """
def apply_window(image, level, width):
    \"\"\"Apply CT windowing.\"\"\"
    lower = level - width / 2
    upper = level + width / 2
    windowed = np.clip(image, lower, upper)
    windowed = ((windowed - lower) / (upper - lower) * 255).astype(np.uint8)
    return windowed

def load_dicom_as_windows(dcm_path):
    \"\"\"Load DICOM and apply 3 CT windows as RGB channels.\"\"\"
    dcm = pydicom.dcmread(dcm_path)
    img = dcm.pixel_array.astype(np.float32)

    # Apply intercept/slope
    intercept = dcm.RescaleIntercept if hasattr(dcm, 'RescaleIntercept') else 0
    slope = dcm.RescaleSlope if hasattr(dcm, 'RescaleSlope') else 1
    img = img * slope + intercept

    # Apply 3 windows
    brain = apply_window(img, WINDOWS['brain']['level'], WINDOWS['brain']['width'])
    subdural = apply_window(img, WINDOWS['subdural']['level'], WINDOWS['subdural']['width'])
    bone = apply_window(img, WINDOWS['bone']['level'], WINDOWS['bone']['width'])

    # Stack as RGB
    multi_window = np.stack([brain, subdural, bone], axis=-1)
    return multi_window

class RSNADataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row['image_id']
        dcm_path = self.img_dir / f"{img_id}.dcm"

        # Load image with 3 windows
        img = load_dicom_as_windows(dcm_path)

        # Resize
        img = cv2.resize(img, (224, 224))

        # To tensor
        img = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        img = torch.from_numpy(img)

        # Transform
        if self.transform:
            img = self.transform(img)

        # Labels
        labels = torch.tensor(row[LABEL_COLUMNS].values.astype(np.float32))

        return img, labels

print("Dataset class defined.")
    """
        )
    )

    # Model classes
    cells.append(create_markdown_cell("## Model Architectures"))
    cells.append(
        create_code_cell(
            """
class MultiWindowResNet50(nn.Module):
    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()
        self.backbone = models.resnet50(pretrained=pretrained)
        # First conv already accepts 3 channels
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

class MultiWindowEfficientNetB4(nn.Module):
    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()
        self.backbone = models.efficientnet_b4(pretrained=pretrained)
        # First conv already accepts 3 channels
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

class MultiWindowDenseNet121(nn.Module):
    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()
        self.backbone = models.densenet121(pretrained=pretrained)
        # First conv already accepts 3 channels
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

class EnsembleModel(nn.Module):
    def __init__(self, models, weights):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = torch.tensor(weights, dtype=torch.float32)

    def forward(self, x):
        # Weighted average of logits
        logits = torch.stack([model(x) for model in self.models], dim=0)
        weighted_logits = (logits * self.weights.view(-1, 1, 1).to(logits.device)).sum(dim=0)
        return weighted_logits

print("Model classes defined.")
print("- MultiWindowResNet50")
print("- MultiWindowEfficientNetB4")
print("- MultiWindowDenseNet121")
print("- EnsembleModel")
    """
        )
    )

    # Loss and augmentation
    cells.append(create_markdown_cell("## Loss Function and MixUp Augmentation"))
    cells.append(
        create_code_cell(
            """
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        focal_loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def mixup_data(x, y, alpha=0.4):
    \"\"\"Apply MixUp augmentation.\"\"\"
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    \"\"\"MixUp loss.\"\"\"
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

print("FocalLoss and MixUp defined.")
    """
        )
    )

    # Training function
    cells.append(create_markdown_cell("## Training Function"))
    cells.append(
        create_code_cell(
            """
def train_one_arch(model_class, model_name, train_loader, val_loader,
                   max_epochs, checkpoint=None, start_epoch=0):
    \"\"\"Train a single architecture with early stopping.\"\"\"
    print(f"\\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")

    # Create model
    model = model_class(num_classes=len(LABEL_COLUMNS), pretrained=True)

    # Load checkpoint if provided
    if checkpoint and checkpoint.exists():
        print(f"Loading checkpoint: {checkpoint}")
        ckpt = torch.load(checkpoint, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"Resuming from epoch {start_epoch}")

    model = model.to(device)

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = FocalLoss(gamma=2.0)

    # Training state
    best_val_auroc = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_auroc': []}

    for epoch in range(start_epoch, max_epochs):
        # Train
        model.train()
        train_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs} [Train]"):
            images, labels = images.to(device), labels.to(device)

            # MixUp
            images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=MIXUP_ALPHA)

            optimizer.zero_grad()
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{max_epochs} [Val]"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = torch.sigmoid(outputs).cpu().numpy()
                all_preds.append(preds)
                all_labels.append(labels.cpu().numpy())

        val_loss /= len(val_loader)
        all_preds = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)

        # Compute AUROC per label
        aurocs = []
        for i in range(len(LABEL_COLUMNS)):
            if len(np.unique(all_labels[:, i])) > 1:
                aurocs.append(roc_auc_score(all_labels[:, i], all_preds[:, i]))
            else:
                aurocs.append(np.nan)

        mean_auroc = np.nanmean(aurocs)
        history['val_loss'].append(val_loss)
        history['val_auroc'].append(mean_auroc)

        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_auroc={mean_auroc:.4f}")

        # Early stopping
        if mean_auroc > best_val_auroc:
            best_val_auroc = mean_auroc
            patience_counter = 0
            # Save best checkpoint
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auroc': mean_auroc
            }, OUTPUT_DIR / f'best_{model_name.lower().replace(" ", "_")}.pth')
            print(f"  -> New best val AUROC: {best_val_auroc:.4f}")
        else:
            patience_counter += 1
            print(f"  -> No improvement (patience {patience_counter}/{EARLY_STOP_PATIENCE})")
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

        scheduler.step()

    print(f"\\nTraining complete. Best val AUROC: {best_val_auroc:.4f}")

    # Load best checkpoint
    best_checkpoint = OUTPUT_DIR / f'best_{model_name.lower().replace(" ", "_")}.pth'
    model.load_state_dict(torch.load(best_checkpoint)['model_state_dict'])

    return model, history, best_val_auroc

print("Training function defined.")
    """
        )
    )

    # Evaluation with TTA
    cells.append(create_markdown_cell("## Evaluation with Test-Time Augmentation"))
    cells.append(
        create_code_cell(
            """
def evaluate_with_tta(model, test_loader):
    \"\"\"Evaluate with horizontal flip TTA.\"\"\"
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating with TTA"):
            images = images.to(device)

            # Original
            outputs1 = torch.sigmoid(model(images))

            # Horizontal flip
            images_flip = torch.flip(images, dims=[3])
            outputs2 = torch.sigmoid(model(images_flip))

            # Average
            outputs_avg = (outputs1 + outputs2) / 2

            all_preds.append(outputs_avg.cpu().numpy())
            all_labels.append(labels.numpy())

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    # Compute AUROC per label
    results = {}
    for i, col in enumerate(LABEL_COLUMNS):
        if len(np.unique(all_labels[:, i])) > 1:
            auroc = roc_auc_score(all_labels[:, i], all_preds[:, i])
            fpr, tpr, _ = roc_curve(all_labels[:, i], all_preds[:, i])
            results[col] = {
                'auroc': auroc,
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist()
            }
        else:
            results[col] = {
                'auroc': np.nan,
                'fpr': [],
                'tpr': []
            }

    mean_auroc = np.nanmean([results[col]['auroc'] for col in LABEL_COLUMNS])
    results['mean'] = mean_auroc

    return results, all_preds, all_labels

print("Evaluation function defined.")
    """
        )
    )

    # Create data loaders
    cells.append(create_markdown_cell("## Create Data Loaders"))
    cells.append(
        create_code_cell(
            """
# No augmentation transforms (MixUp handles augmentation)
train_dataset = RSNADataset(train_df, STAGE_2_TRAIN, transform=None)
val_dataset = RSNADataset(val_df, STAGE_2_TRAIN, transform=None)
test_dataset = RSNADataset(test_df, STAGE_2_TRAIN, transform=None)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=True)

print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")
    """
        )
    )

    # Resume EfficientNet
    cells.append(create_markdown_cell("## Resume EfficientNet-B4 Training"))
    cells.append(
        create_code_cell(
            """
efficientnet_model, efficientnet_history, efficientnet_val_auroc = train_one_arch(
    model_class=MultiWindowEfficientNetB4,
    model_name="EfficientNet-B4",
    train_loader=train_loader,
    val_loader=val_loader,
    max_epochs=EFFICIENTNET_MAX_EPOCHS,
    checkpoint=CHECKPOINT_PATH,
    start_epoch=5
)

print(f"\\nEfficientNet-B4 best val AUROC: {efficientnet_val_auroc:.4f}")
    """
        )
    )

    # Train DenseNet
    cells.append(create_markdown_cell("## Train DenseNet-121 from Scratch"))
    cells.append(
        create_code_cell(
            """
densenet_model, densenet_history, densenet_val_auroc = train_one_arch(
    model_class=MultiWindowDenseNet121,
    model_name="DenseNet-121",
    train_loader=train_loader,
    val_loader=val_loader,
    max_epochs=DENSENET_MAX_EPOCHS,
    checkpoint=None,
    start_epoch=0
)

print(f"\\nDenseNet-121 best val AUROC: {densenet_val_auroc:.4f}")
    """
        )
    )

    # Load ResNet
    cells.append(create_markdown_cell("## Load ResNet-50 from Previous Notebook"))
    cells.append(
        create_code_cell(
            """
print("Loading ResNet-50 checkpoint...")
resnet_model = MultiWindowResNet50(num_classes=len(LABEL_COLUMNS), pretrained=False)
resnet_checkpoint = torch.load(RESNET_CHECKPOINT, map_location='cpu')
resnet_model.load_state_dict(resnet_checkpoint['model_state_dict'])
resnet_model = resnet_model.to(device)
resnet_val_auroc = resnet_checkpoint.get('val_auroc', 0.0)
print(f"ResNet-50 val AUROC: {resnet_val_auroc:.4f}")
    """
        )
    )

    # Evaluate all models
    cells.append(create_markdown_cell("## Evaluate All Models on Test Set"))
    cells.append(
        create_code_cell(
            """
print("\\nEvaluating ResNet-50...")
resnet_results, resnet_preds, test_labels = evaluate_with_tta(resnet_model, test_loader)
print(f"ResNet-50 test AUROC: {resnet_results['mean']:.4f}")

print("\\nEvaluating EfficientNet-B4...")
efficientnet_results, efficientnet_preds, _ = evaluate_with_tta(efficientnet_model, test_loader)
print(f"EfficientNet-B4 test AUROC: {efficientnet_results['mean']:.4f}")

print("\\nEvaluating DenseNet-121...")
densenet_results, densenet_preds, _ = evaluate_with_tta(densenet_model, test_loader)
print(f"DenseNet-121 test AUROC: {densenet_results['mean']:.4f}")
    """
        )
    )

    # Create ensemble
    cells.append(create_markdown_cell("## Create Weighted Ensemble"))
    cells.append(
        create_code_cell(
            """
# Weights based on validation AUROC
weights = np.array([resnet_val_auroc, efficientnet_val_auroc, densenet_val_auroc])
weights = weights / weights.sum()  # Normalize

print(f"Ensemble weights:")
print(f"  ResNet-50: {weights[0]:.4f}")
print(f"  EfficientNet-B4: {weights[1]:.4f}")
print(f"  DenseNet-121: {weights[2]:.4f}")

ensemble_model = EnsembleModel(
    models=[resnet_model, efficientnet_model, densenet_model],
    weights=weights
)

print("\\nEvaluating ensemble...")
ensemble_results, ensemble_preds, _ = evaluate_with_tta(ensemble_model, test_loader)
print(f"Ensemble test AUROC: {ensemble_results['mean']:.4f}")
    """
        )
    )

    # Create architecture ROC figure
    cells.append(create_markdown_cell("## Architecture Comparison ROC Curves"))
    cells.append(
        create_code_cell(
            """
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

colors = {
    'ResNet-50': 'red',
    'EfficientNet-B4': 'blue',
    'DenseNet-121': 'green',
    'Ensemble': 'purple'
}

for i, col in enumerate(LABEL_COLUMNS):
    ax = axes[i]

    # Plot each model
    models_data = [
        ('ResNet-50', resnet_results[col]),
        ('EfficientNet-B4', efficientnet_results[col]),
        ('DenseNet-121', densenet_results[col]),
        ('Ensemble', ensemble_results[col])
    ]

    for model_name, result in models_data:
        if not np.isnan(result['auroc']):
            ax.plot(result['fpr'], result['tpr'],
                   label=f"{model_name} (AUROC={result['auroc']:.3f})",
                   color=colors[model_name], linewidth=2)

    # Diagonal
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3)

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'{col.capitalize()}', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'architecture_roc.pdf', dpi=300, bbox_inches='tight')
plt.show()

print("Saved: architecture_roc.pdf")
    """
        )
    )

    # Create comparison table
    cells.append(create_markdown_cell("## Architecture Comparison Table"))
    cells.append(
        create_code_cell(
            """
# Collect results
comparison_data = {
    'ResNet-50': resnet_results,
    'EfficientNet-B4': efficientnet_results,
    'DenseNet-121': densenet_results,
    'Ensemble': ensemble_results
}

# Create DataFrame
rows = []
for model_name, results in comparison_data.items():
    row = {'Model': model_name}
    for col in LABEL_COLUMNS:
        row[col.capitalize()] = f"{results[col]['auroc']:.4f}" if not np.isnan(results[col]['auroc']) else 'N/A'
    row['Mean'] = f"{results['mean']:.4f}"
    rows.append(row)

comparison_df = pd.DataFrame(rows)
print(comparison_df.to_string(index=False))

# Save as JSON
json_output = {
    model: {col: results[col]['auroc'] for col in LABEL_COLUMNS + ['mean']}
    for model, results in comparison_data.items()
}
with open(OUTPUT_DIR / 'architecture_comparison.json', 'w') as f:
    json.dump(json_output, f, indent=2)

print("\\nSaved: architecture_comparison.json")
    """
        )
    )

    # Create LaTeX table
    cells.append(create_markdown_cell("## Generate LaTeX Table"))
    cells.append(
        create_code_cell(
            """
latex_lines = []
latex_lines.append(r"\\begin{table}[ht]")
latex_lines.append(r"\\centering")
latex_lines.append(r"\\caption{Architecture Comparison on RSNA Test Set}")
latex_lines.append(r"\\label{tab:arch-comparison}")
latex_lines.append(r"\\begin{tabular}{lccccccc}")
latex_lines.append(r"\\toprule")

# Header
header = "Model & " + " & ".join([col.capitalize() for col in LABEL_COLUMNS]) + " & Mean \\\\\\\\"
latex_lines.append(header)
latex_lines.append(r"\\midrule")

# Rows
for model_name, results in comparison_data.items():
    values = [f"{results[col]['auroc']:.3f}" if not np.isnan(results[col]['auroc']) else "---"
              for col in LABEL_COLUMNS]
    values.append(f"{results['mean']:.3f}")

    # Bold best in each column
    row = model_name.replace('_', '\\\\_') + " & " + " & ".join(values) + " \\\\\\\\"
    latex_lines.append(row)

latex_lines.append(r"\\bottomrule")
latex_lines.append(r"\\end{tabular}")
latex_lines.append(r"\\end{table}")

latex_table = "\\n".join(latex_lines)
print(latex_table)

with open(OUTPUT_DIR / 'architecture_comparison.tex', 'w') as f:
    f.write(latex_table)

print("\\nSaved: architecture_comparison.tex")
    """
        )
    )

    # Summary
    cells.append(create_markdown_cell("## Summary"))
    cells.append(
        create_code_cell(
            """
print("\\n" + "="*60)
print("ARCHITECTURE COMPARISON COMPLETE")
print("="*60)
print(f"ResNet-50:       {resnet_results['mean']:.4f}")
print(f"EfficientNet-B4: {efficientnet_results['mean']:.4f}")
print(f"DenseNet-121:    {densenet_results['mean']:.4f}")
print(f"Ensemble:        {ensemble_results['mean']:.4f}")
print("\\nOutputs:")
print("  - architecture_roc.pdf")
print("  - architecture_comparison.json")
print("  - architecture_comparison.tex")
print("  - best_efficientnet_b4.pth")
print("  - best_densenet_121.pth")
    """
        )
    )

    # Create notebook structure
    notebook = {
        "cells": cells,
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
    }

    # Write notebook
    output_path = Path(__file__).parent / "RSNA_DenseNet_Training.ipynb"
    with open(output_path, "w") as f:
        json.dump(notebook, f, indent=1)

    print(f"Generated: {output_path}")
    print(f"Total cells: {len(cells)}")


if __name__ == "__main__":
    main()
