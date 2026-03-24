#!/usr/bin/env python3
"""
Generator script for RSNA_Analysis_Figures.ipynb

This script programmatically builds the notebook JSON structure cell by cell
to avoid errors from directly writing large JSON files.

Usage:
    python gen_notebook.py
"""

import json
from pathlib import Path


def create_markdown_cell(source):
    """Create a markdown cell."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source if isinstance(source, list) else [source],
    }


def create_code_cell(source):
    """Create a code cell with empty outputs."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source if isinstance(source, list) else [source],
    }


def build_notebook():
    """Build the complete notebook structure."""

    cells = []

    # Title
    cells.append(
        create_markdown_cell(
            [
                "# RSNA ICH: Analysis Figures\n",
                "\n",
                "Generates additional analysis figures from existing checkpoints:\n",
                "- Feature importance (Random Forest)\n",
                "- Calibration curves (all models)\n",
                "- Grad-CAM visualizations (ResNet-50)\n",
                "- DeLong statistical tests (model comparisons)\n",
                "- CQ500 external validation ROC curves\n",
                "\n",
                "**Inputs from source kernel:**\n",
                "- `best_resnet50_ich.pth`\n",
                "- `baseline_models.joblib` (SVM, LR, RF)\n",
                "- `scaler.joblib`\n",
                "- `rsna_metadata.csv`\n",
                "- `test_predictions_*.json`\n",
                "- `cq500_predictions_*.json`\n",
                "\n",
                "**Outputs:**\n",
                "- `feature_importance_rf.pdf`\n",
                "- `calibration_curve.pdf`\n",
                "- `gradcam_examples.pdf`\n",
                "- `delong_results.json`\n",
                "- `roc_cq500.pdf`",
            ]
        )
    )

    # Cell 1: Imports
    cells.append(
        create_code_cell(
            [
                "import json\n",
                "import sys\n",
                "from pathlib import Path\n",
                "\n",
                "import cv2\n",
                "import joblib\n",
                "import matplotlib\n",
                "import matplotlib.pyplot as plt\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import pydicom\n",
                "import seaborn as sns\n",
                "import torch\n",
                "import torch.nn as nn\n",
                "from scipy.stats import norm\n",
                "from skimage.feature import graycomatrix, graycoprops\n",
                "from sklearn.metrics import roc_auc_score, roc_curve\n",
                "from torch.utils.data import DataLoader, Dataset\n",
                "from torchvision import models, transforms\n",
                "from tqdm.auto import tqdm\n",
                "\n",
                "matplotlib.use('Agg')\n",
                "sns.set_style('whitegrid')\n",
                "plt.rcParams.update({'font.size': 11})\n",
                "\n",
                'print(f"PyTorch version: {torch.__version__}")\n',
                'print(f"CUDA available: {torch.cuda.is_available()}")\n',
                "if torch.cuda.is_available():\n",
                '    print(f"CUDA device: {torch.cuda.get_device_name(0)}")',
            ]
        )
    )

    # Cell 2: Constants
    cells.append(
        create_code_cell(
            [
                "# Constants\n",
                "LABEL_COLUMNS = ['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural', 'any']\n",
                "CT_WINDOWS = {\n",
                "    'brain': (40, 80),\n",
                "    'subdural': (80, 200),\n",
                "    'bone': (600, 2800),\n",
                "}\n",
                "IMAGENET_MEAN = [0.485, 0.456, 0.406]\n",
                "IMAGENET_STD = [0.229, 0.224, 0.225]\n",
                "\n",
                "# Paths\n",
                "SOURCE_DIR = Path('/kaggle/input/rsna-ich-classical-ml-vs-deep-learning')\n",
                "RSNA_ROOT = Path('/kaggle/input/rsna-intracranial-hemorrhage-detection')\n",
                "CQ500_ROOT = Path('/kaggle/input/cq500-ich-classification-patient-level')\n",
                "OUTPUT_DIR = Path('/kaggle/working')\n",
                "\n",
                "# Load source kernel outputs\n",
                "resnet_ckpt = SOURCE_DIR / 'best_resnet50_ich.pth'\n",
                "baselines_path = SOURCE_DIR / 'baseline_models.joblib'\n",
                "scaler_path = SOURCE_DIR / 'scaler.joblib'\n",
                "metadata_path = SOURCE_DIR / 'rsna_metadata.csv'\n",
                "test_preds_resnet = SOURCE_DIR / 'test_predictions_resnet50.json'\n",
                "test_preds_rf = SOURCE_DIR / 'test_predictions_rf.json'\n",
                "test_preds_svm = SOURCE_DIR / 'test_predictions_svm.json'\n",
                "test_preds_lr = SOURCE_DIR / 'test_predictions_lr.json'\n",
                "cq500_preds_resnet = SOURCE_DIR / 'cq500_predictions_resnet50.json'\n",
                "cq500_preds_rf = SOURCE_DIR / 'cq500_predictions_rf.json'\n",
                "\n",
                "print('Paths configured.')",
            ]
        )
    )

    # Cell 3: MultiWindowResNet50 model
    cells.append(
        create_code_cell(
            [
                "class MultiWindowResNet50(nn.Module):\n",
                '    """ResNet-50 for multi-label ICH detection with multi-window CT input."""\n',
                "    \n",
                "    VERSION = '1.0'\n",
                "    \n",
                "    def __init__(self, num_classes=6, pretrained=True, dropout=0.5):\n",
                "        super().__init__()\n",
                "        weights = models.ResNet50_Weights.DEFAULT if pretrained else None\n",
                "        self.backbone = models.resnet50(weights=weights)\n",
                "        num_features = self.backbone.fc.in_features\n",
                "        self.backbone.fc = nn.Sequential(\n",
                "            nn.Dropout(dropout),\n",
                "            nn.Linear(num_features, num_classes),\n",
                "        )\n",
                "        self.num_classes = num_classes\n",
                "    \n",
                "    def forward(self, x):\n",
                "        return self.backbone(x)\n",
                "\n",
                "print('Model class defined.')",
            ]
        )
    )

    # Cell 4: Helper functions
    cells.append(
        create_code_cell(
            [
                "def apply_ct_window_2d(image, window_center, window_width):\n",
                '    """Apply CT windowing to a 2D slice, normalising to [0, 1]."""\n',
                "    min_hu = window_center - window_width // 2\n",
                "    max_hu = window_center + window_width // 2\n",
                "    windowed = np.clip(image, min_hu, max_hu)\n",
                "    return ((windowed - min_hu) / max(max_hu - min_hu, 1)).astype(np.float32)\n",
                "\n",
                "def multi_window_image(image, windows=None):\n",
                '    """Apply 3 CT windows and stack as RGB channels."""\n',
                "    if windows is None:\n",
                "        windows = CT_WINDOWS\n",
                "    channels = []\n",
                "    for center, width in windows.values():\n",
                "        channels.append(apply_ct_window_2d(image, center, width))\n",
                "    return np.stack(channels, axis=0)  # (3, H, W)\n",
                "\n",
                "def dicom_to_hu(dcm):\n",
                '    """Convert a pydicom Dataset to Hounsfield units."""\n',
                "    pixel_array = dcm.pixel_array.astype(np.float32)\n",
                "    slope = float(getattr(dcm, 'RescaleSlope', 1.0))\n",
                "    intercept = float(getattr(dcm, 'RescaleIntercept', 0.0))\n",
                "    return pixel_array * slope + intercept\n",
                "\n",
                "def extract_histogram_features(image, bins=32, range_min=0.0, range_max=1.0):\n",
                '    """Extract normalised intensity histogram."""\n',
                "    hist, _ = np.histogram(image.ravel(), bins=bins, range=(range_min, range_max))\n",
                "    total = hist.sum()\n",
                "    if total > 0:\n",
                "        hist = hist.astype(np.float64) / total\n",
                "    return hist.astype(np.float32)\n",
                "\n",
                "def extract_glcm_features(image, distances=None, angles=None):\n",
                '    """Extract GLCM texture features."""\n',
                "    if distances is None:\n",
                "        distances = [1]\n",
                "    if angles is None:\n",
                "        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]\n",
                "    \n",
                "    levels = 32\n",
                "    quantised = np.clip(image * (levels - 1), 0, levels - 1).astype(np.uint8)\n",
                "    \n",
                "    glcm = graycomatrix(\n",
                "        quantised, distances=distances, angles=angles,\n",
                "        levels=levels, symmetric=True, normed=True\n",
                "    )\n",
                "    \n",
                "    features = []\n",
                "    for prop in ['contrast', 'correlation', 'energy', 'homogeneity']:\n",
                "        vals = graycoprops(glcm, prop)\n",
                "        features.extend(vals.mean(axis=0).tolist())\n",
                "    \n",
                "    return np.array(features, dtype=np.float32)\n",
                "\n",
                "def extract_spatial_features(image):\n",
                '    """Extract spatial statistics."""\n',
                "    h, w = image.shape\n",
                "    y, x = np.ogrid[:h, :w]\n",
                "    mask = image > 0.1\n",
                "    total = mask.sum()\n",
                "    \n",
                "    if total == 0:\n",
                "        return np.zeros(8, dtype=np.float32)\n",
                "    \n",
                "    cx = (x[0, :] * mask.sum(axis=0)).sum() / total\n",
                "    cy = (y[:, 0] * mask.sum(axis=1)).sum() / total\n",
                "    spread_x = np.sqrt(((x[0, :] - cx) ** 2 * mask.sum(axis=0)).sum() / total)\n",
                "    spread_y = np.sqrt(((y[:, 0] - cy) ** 2 * mask.sum(axis=1)).sum() / total)\n",
                "    \n",
                "    left = image[:, :w//2].mean()\n",
                "    right = image[:, w//2:].mean()\n",
                "    top = image[:h//2, :].mean()\n",
                "    bottom = image[h//2:, :].mean()\n",
                "    \n",
                "    return np.array([\n",
                "        cx / w, cy / h, spread_x / w, spread_y / h,\n",
                "        left, right, top, bottom\n",
                "    ], dtype=np.float32)\n",
                "\n",
                "def extract_features_56dim(dicom_path):\n",
                '    """Extract 56-dimensional feature vector."""\n',
                "    dcm = pydicom.dcmread(str(dicom_path))\n",
                "    hu_image = dicom_to_hu(dcm)\n",
                "    \n",
                "    # Apply windows\n",
                "    brain_img = apply_ct_window_2d(hu_image, 40, 80)\n",
                "    subdural_img = apply_ct_window_2d(hu_image, 80, 200)\n",
                "    bone_img = apply_ct_window_2d(hu_image, 600, 2800)\n",
                "    \n",
                "    # Extract features per window\n",
                "    hist_brain = extract_histogram_features(brain_img, bins=32)\n",
                "    glcm_brain = extract_glcm_features(brain_img)\n",
                "    spatial_brain = extract_spatial_features(brain_img)\n",
                "    \n",
                "    # Concatenate: 32 + 16 + 8 = 56\n",
                "    return np.concatenate([hist_brain, glcm_brain, spatial_brain])\n",
                "\n",
                "print('Helper functions defined.')",
            ]
        )
    )

    # Cell 5: Load models and data
    cells.append(
        create_code_cell(
            [
                "# Load ResNet-50 checkpoint\n",
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                "model = MultiWindowResNet50(num_classes=6, pretrained=False)\n",
                "checkpoint = torch.load(resnet_ckpt, map_location=device)\n",
                "model.load_state_dict(checkpoint['model_state_dict'])\n",
                "model = model.to(device)\n",
                "model.eval()\n",
                'print(f\'Loaded ResNet-50 checkpoint: epoch {checkpoint["epoch"]}, val_auroc_macro {checkpoint["val_auroc_macro"]:.4f}\')\n',
                "\n",
                "# Load classical ML models\n",
                "baselines = joblib.load(baselines_path)\n",
                "scaler = joblib.load(scaler_path)\n",
                "svm_model = baselines['svm']\n",
                "lr_model = baselines['logistic_regression']\n",
                "rf_model = baselines['random_forest']\n",
                "print('Loaded classical ML models (SVM, LR, RF).')\n",
                "\n",
                "# Load metadata\n",
                "metadata = pd.read_csv(metadata_path)\n",
                "print(f'Loaded metadata: {len(metadata)} slices.')",
            ]
        )
    )

    # Cell 6: Load predictions
    cells.append(
        create_code_cell(
            [
                "# Load test predictions\n",
                "with open(test_preds_resnet) as f:\n",
                "    preds_resnet = json.load(f)\n",
                "with open(test_preds_rf) as f:\n",
                "    preds_rf = json.load(f)\n",
                "with open(test_preds_svm) as f:\n",
                "    preds_svm = json.load(f)\n",
                "with open(test_preds_lr) as f:\n",
                "    preds_lr = json.load(f)\n",
                "\n",
                "# Extract arrays for any-ICH\n",
                "y_true_test = np.array(preds_resnet['y_true'])[:, -1]  # 'any' column\n",
                "y_prob_resnet = np.array(preds_resnet['y_prob'])[:, -1]\n",
                "y_prob_rf = np.array(preds_rf['y_prob'])\n",
                "y_prob_svm = np.array(preds_svm['y_prob'])\n",
                "y_prob_lr = np.array(preds_lr['y_prob'])\n",
                "\n",
                "print(f'Loaded test predictions: {len(y_true_test)} samples.')\n",
                "\n",
                "# Load CQ500 predictions\n",
                "with open(cq500_preds_resnet) as f:\n",
                "    cq500_resnet = json.load(f)\n",
                "with open(cq500_preds_rf) as f:\n",
                "    cq500_rf = json.load(f)\n",
                "\n",
                "y_true_cq500 = np.array(cq500_resnet['y_true'])\n",
                "y_prob_cq500_resnet = np.array(cq500_resnet['y_prob'])\n",
                "y_prob_cq500_rf = np.array(cq500_rf['y_prob'])\n",
                "\n",
                "print(f'Loaded CQ500 predictions: {len(y_true_cq500)} patients.')",
            ]
        )
    )

    # Cell 7: Feature importance
    cells.append(create_markdown_cell("## 1. Feature Importance (Random Forest)"))

    cells.append(
        create_code_cell(
            [
                "# Get feature importances from Random Forest\n",
                "feature_names = (\n",
                "    [f'hist_{i}' for i in range(32)] +\n",
                "    ['glcm_contrast', 'glcm_correlation', 'glcm_energy', 'glcm_homogeneity'] * 4 +\n",
                "    ['centroid_x', 'centroid_y', 'spread_x', 'spread_y', 'left', 'right', 'top', 'bottom']\n",
                ")\n",
                "\n",
                "importances = rf_model.feature_importances_\n",
                "indices = np.argsort(importances)[::-1][:20]  # Top 20\n",
                "\n",
                "fig, ax = plt.subplots(figsize=(10, 6))\n",
                "ax.barh(range(len(indices)), importances[indices], color='#2ca02c', edgecolor='white')\n",
                "ax.set_yticks(range(len(indices)))\n",
                "ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)\n",
                "ax.invert_yaxis()\n",
                "ax.set_xlabel('Feature Importance', fontsize=12)\n",
                "ax.set_title('Random Forest: Top 20 Feature Importances', fontsize=13)\n",
                "ax.grid(axis='x', alpha=0.3)\n",
                "plt.tight_layout()\n",
                "fig.savefig(OUTPUT_DIR / 'feature_importance_rf.pdf', dpi=150)\n",
                "plt.close(fig)\n",
                "print('✓ Saved feature_importance_rf.pdf')",
            ]
        )
    )

    # Cell 8: Calibration curves
    cells.append(create_markdown_cell("## 2. Calibration Curves"))

    cells.append(
        create_code_cell(
            [
                "def compute_calibration(y_true, y_prob, n_bins=10):\n",
                '    """Compute calibration curve."""\n',
                "    bin_boundaries = np.linspace(0, 1, n_bins + 1)\n",
                "    bin_lowers = bin_boundaries[:-1]\n",
                "    bin_uppers = bin_boundaries[1:]\n",
                "    \n",
                "    bin_confidences = []\n",
                "    bin_accuracies = []\n",
                "    bin_counts = []\n",
                "    \n",
                "    for lower, upper in zip(bin_lowers, bin_uppers):\n",
                "        mask = (y_prob >= lower) & (y_prob < upper)\n",
                "        if mask.sum() > 0:\n",
                "            conf = y_prob[mask].mean()\n",
                "            acc = y_true[mask].mean()\n",
                "            count = mask.sum()\n",
                "            bin_confidences.append(conf)\n",
                "            bin_accuracies.append(acc)\n",
                "            bin_counts.append(count)\n",
                "    \n",
                "    return bin_confidences, bin_accuracies, bin_counts\n",
                "\n",
                "# Compute calibration for all models\n",
                "cal_resnet = compute_calibration(y_true_test, y_prob_resnet)\n",
                "cal_rf = compute_calibration(y_true_test, y_prob_rf)\n",
                "cal_svm = compute_calibration(y_true_test, y_prob_svm)\n",
                "cal_lr = compute_calibration(y_true_test, y_prob_lr)\n",
                "\n",
                "# Plot\n",
                "fig, ax = plt.subplots(figsize=(8, 8))\n",
                "ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', linewidth=2)\n",
                "\n",
                "models_cal = [\n",
                "    ('ResNet-50', cal_resnet, '#1f77b4'),\n",
                "    ('Random Forest', cal_rf, '#2ca02c'),\n",
                "    ('SVM', cal_svm, '#ff7f0e'),\n",
                "    ('Logistic Regression', cal_lr, '#d62728'),\n",
                "]\n",
                "\n",
                "for name, (conf, acc, counts), color in models_cal:\n",
                "    ax.plot(conf, acc, 'o-', label=name, color=color, markersize=6, linewidth=2)\n",
                "\n",
                "ax.set_xlabel('Mean Predicted Probability', fontsize=12)\n",
                "ax.set_ylabel('Fraction of Positives', fontsize=12)\n",
                "ax.set_title('Calibration Curves (Any-ICH)', fontsize=13)\n",
                "ax.legend(loc='lower right', fontsize=11)\n",
                "ax.grid(True, alpha=0.3)\n",
                "ax.set_xlim([-0.05, 1.05])\n",
                "ax.set_ylim([-0.05, 1.05])\n",
                "plt.tight_layout()\n",
                "fig.savefig(OUTPUT_DIR / 'calibration_curve.pdf', dpi=150)\n",
                "plt.close(fig)\n",
                "print('✓ Saved calibration_curve.pdf')",
            ]
        )
    )

    # Cell 9: Grad-CAM
    cells.append(create_markdown_cell("## 3. Grad-CAM Visualizations"))

    cells.append(
        create_code_cell(
            [
                "def compute_gradcam(model, img_tensor, target_layer, target_class=None):\n",
                '    """Compute Grad-CAM heatmap."""\n',
                "    model.eval()\n",
                "    \n",
                "    # Forward pass\n",
                "    features = []\n",
                "    gradients = []\n",
                "    \n",
                "    def forward_hook(module, input, output):\n",
                "        features.append(output)\n",
                "    \n",
                "    def backward_hook(module, grad_in, grad_out):\n",
                "        gradients.append(grad_out[0])\n",
                "    \n",
                "    handle_forward = target_layer.register_forward_hook(forward_hook)\n",
                "    handle_backward = target_layer.register_full_backward_hook(backward_hook)\n",
                "    \n",
                "    output = model(img_tensor)\n",
                "    \n",
                "    if target_class is None:\n",
                "        target_class = output.argmax(dim=1)\n",
                "    \n",
                "    model.zero_grad()\n",
                "    output[0, target_class].backward()\n",
                "    \n",
                "    # Compute Grad-CAM\n",
                "    feature_map = features[0]\n",
                "    grad = gradients[0]\n",
                "    \n",
                "    weights = grad.mean(dim=(2, 3), keepdim=True)\n",
                "    cam = (weights * feature_map).sum(dim=1, keepdim=True)\n",
                "    cam = torch.relu(cam)\n",
                "    cam = cam - cam.min()\n",
                "    if cam.max() > 0:\n",
                "        cam = cam / cam.max()\n",
                "    \n",
                "    handle_forward.remove()\n",
                "    handle_backward.remove()\n",
                "    \n",
                "    return cam.squeeze().cpu().detach().numpy()\n",
                "\n",
                "# Select a few test samples\n",
                "test_split = metadata[metadata['split'] == 'test'].head(4)\n",
                "\n",
                "fig, axes = plt.subplots(2, 4, figsize=(16, 8))\n",
                "transform = transforms.Compose([\n",
                "    transforms.ToPILImage(),\n",
                "    transforms.Resize((224, 224)),\n",
                "    transforms.ToTensor(),\n",
                "    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),\n",
                "])\n",
                "\n",
                "for idx, (i, row) in enumerate(test_split.iterrows()):\n",
                "    if idx >= 4:\n",
                "        break\n",
                "    \n",
                "    # Load DICOM\n",
                "    dcm_path = RSNA_ROOT / 'stage_2_train' / f\"{row['image_id']}.dcm\"\n",
                "    if not dcm_path.exists():\n",
                "        continue\n",
                "    \n",
                "    dcm = pydicom.dcmread(str(dcm_path))\n",
                "    hu_image = dicom_to_hu(dcm)\n",
                "    multi_img = multi_window_image(hu_image)\n",
                "    \n",
                "    # Prepare tensor\n",
                "    img_pil = (multi_img.transpose(1, 2, 0) * 255).astype(np.uint8)\n",
                "    img_tensor = transform(img_pil).unsqueeze(0).to(device)\n",
                "    \n",
                "    # Compute Grad-CAM\n",
                "    target_layer = model.backbone.layer4[-1]\n",
                "    cam = compute_gradcam(model, img_tensor, target_layer, target_class=5)  # 'any' class\n",
                "    \n",
                "    # Resize CAM to match image\n",
                "    cam_resized = cv2.resize(cam, (224, 224))\n",
                "    \n",
                "    # Display\n",
                "    axes[0, idx].imshow(img_pil)\n",
                "    axes[0, idx].set_title(f\"Slice {idx+1}\\nLabel: {int(row['any'])}\")\n",
                "    axes[0, idx].axis('off')\n",
                "    \n",
                "    axes[1, idx].imshow(img_pil)\n",
                "    axes[1, idx].imshow(cam_resized, cmap='jet', alpha=0.5)\n",
                "    axes[1, idx].set_title('Grad-CAM')\n",
                "    axes[1, idx].axis('off')\n",
                "\n",
                "plt.suptitle('Grad-CAM Examples (Any-ICH)', fontsize=14, y=0.98)\n",
                "plt.tight_layout()\n",
                "fig.savefig(OUTPUT_DIR / 'gradcam_examples.pdf', dpi=150)\n",
                "plt.close(fig)\n",
                "print('✓ Saved gradcam_examples.pdf')",
            ]
        )
    )

    # Cell 10: DeLong test
    cells.append(create_markdown_cell("## 4. DeLong Statistical Test"))

    cells.append(
        create_code_cell(
            [
                "def delong_test(y_true, y_prob_a, y_prob_b):\n",
                '    """DeLong\'s test for comparing two correlated AUROCs."""\n',
                "    auroc_a = roc_auc_score(y_true, y_prob_a)\n",
                "    auroc_b = roc_auc_score(y_true, y_prob_b)\n",
                "    \n",
                "    pos_mask = y_true == 1\n",
                "    neg_mask = y_true == 0\n",
                "    \n",
                "    prob_a_pos = y_prob_a[pos_mask]\n",
                "    prob_a_neg = y_prob_a[neg_mask]\n",
                "    prob_b_pos = y_prob_b[pos_mask]\n",
                "    prob_b_neg = y_prob_b[neg_mask]\n",
                "    \n",
                "    n_pos = len(prob_a_pos)\n",
                "    n_neg = len(prob_a_neg)\n",
                "    \n",
                "    V_a = np.zeros(n_pos + n_neg)\n",
                "    V_b = np.zeros(n_pos + n_neg)\n",
                "    \n",
                "    for i in range(n_pos):\n",
                "        V_a[i] = np.mean(prob_a_pos[i] > prob_a_neg)\n",
                "        V_b[i] = np.mean(prob_b_pos[i] > prob_b_neg)\n",
                "    \n",
                "    for j in range(n_neg):\n",
                "        V_a[n_pos + j] = np.mean(prob_a_neg[j] < prob_a_pos)\n",
                "        V_b[n_pos + j] = np.mean(prob_b_neg[j] < prob_b_pos)\n",
                "    \n",
                "    cov_matrix = np.cov(V_a, V_b)\n",
                "    var_diff = cov_matrix[0, 0] + cov_matrix[1, 1] - 2 * cov_matrix[0, 1]\n",
                "    se_diff = np.sqrt(var_diff / len(y_true))\n",
                "    \n",
                "    z_stat = (auroc_a - auroc_b) / se_diff if se_diff > 0 else 0.0\n",
                "    p_value = 2 * (1 - norm.cdf(abs(z_stat)))\n",
                "    \n",
                "    return {\n",
                "        'z_statistic': round(float(z_stat), 4),\n",
                "        'p_value': round(float(p_value), 4),\n",
                "        'auroc_a': round(float(auroc_a), 4),\n",
                "        'auroc_b': round(float(auroc_b), 4),\n",
                "        'auroc_diff': round(float(auroc_a - auroc_b), 4),\n",
                "    }\n",
                "\n",
                "# Compare ResNet-50 vs each classical model\n",
                "comparisons = {\n",
                "    'ResNet50_vs_RF': delong_test(y_true_test, y_prob_resnet, y_prob_rf),\n",
                "    'ResNet50_vs_SVM': delong_test(y_true_test, y_prob_resnet, y_prob_svm),\n",
                "    'ResNet50_vs_LR': delong_test(y_true_test, y_prob_resnet, y_prob_lr),\n",
                "    'RF_vs_SVM': delong_test(y_true_test, y_prob_rf, y_prob_svm),\n",
                "    'RF_vs_LR': delong_test(y_true_test, y_prob_rf, y_prob_lr),\n",
                "    'SVM_vs_LR': delong_test(y_true_test, y_prob_svm, y_prob_lr),\n",
                "}\n",
                "\n",
                "with open(OUTPUT_DIR / 'delong_results.json', 'w') as f:\n",
                "    json.dump(comparisons, f, indent=2)\n",
                "\n",
                "print('✓ Saved delong_results.json')\n",
                "print('\\nDeLong Test Results:')\n",
                "for comp, result in comparisons.items():\n",
                "    print(f\"  {comp}: AUROC diff={result['auroc_diff']:.4f}, p={result['p_value']:.4f}\")",
            ]
        )
    )

    # Cell 11: CQ500 ROC curves
    cells.append(create_markdown_cell("## 5. CQ500 External Validation ROC Curves"))

    cells.append(
        create_code_cell(
            [
                "# Compute ROC curves\n",
                "fpr_resnet, tpr_resnet, _ = roc_curve(y_true_cq500, y_prob_cq500_resnet)\n",
                "fpr_rf, tpr_rf, _ = roc_curve(y_true_cq500, y_prob_cq500_rf)\n",
                "\n",
                "auroc_resnet = roc_auc_score(y_true_cq500, y_prob_cq500_resnet)\n",
                "auroc_rf = roc_auc_score(y_true_cq500, y_prob_cq500_rf)\n",
                "\n",
                "# Plot\n",
                "fig, ax = plt.subplots(figsize=(8, 8))\n",
                "ax.plot([0, 1], [0, 1], 'k--', label='Random (0.500)', linewidth=2)\n",
                "ax.plot(fpr_resnet, tpr_resnet, label=f'ResNet-50 ({auroc_resnet:.3f})', color='#1f77b4', linewidth=2.5)\n",
                "ax.plot(fpr_rf, tpr_rf, label=f'Random Forest ({auroc_rf:.3f})', color='#2ca02c', linewidth=2.5)\n",
                "\n",
                "ax.set_xlabel('False Positive Rate', fontsize=12)\n",
                "ax.set_ylabel('True Positive Rate', fontsize=12)\n",
                "ax.set_title('CQ500 External Validation ROC Curves (Any-ICH)', fontsize=13)\n",
                "ax.legend(loc='lower right', fontsize=11)\n",
                "ax.grid(True, alpha=0.3)\n",
                "plt.tight_layout()\n",
                "fig.savefig(OUTPUT_DIR / 'roc_cq500.pdf', dpi=150)\n",
                "plt.close(fig)\n",
                "print('✓ Saved roc_cq500.pdf')",
            ]
        )
    )

    # Cell 12: Summary
    cells.append(
        create_markdown_cell(
            [
                "## Summary\n",
                "\n",
                "Generated figures:\n",
                "1. `feature_importance_rf.pdf` — Top 20 features from Random Forest\n",
                "2. `calibration_curve.pdf` — Calibration curves for all 4 models\n",
                "3. `gradcam_examples.pdf` — Grad-CAM heatmaps for 4 test slices\n",
                "4. `delong_results.json` — Statistical significance tests\n",
                "5. `roc_cq500.pdf` — External validation ROC curves\n",
                "\n",
                "All outputs saved to `/kaggle/working/`.",
            ]
        )
    )

    cells.append(
        create_code_cell(
            [
                "print('\\n' + '='*60)\n",
                "print('All figures generated successfully!')\n",
                "print('='*60)",
            ]
        )
    )

    # Build notebook structure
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
                "version": "3.10.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    return notebook


def main():
    """Generate the notebook."""
    output_path = Path(__file__).parent / "RSNA_Analysis_Figures.ipynb"

    print("Generating RSNA_Analysis_Figures.ipynb...")
    notebook = build_notebook()

    with open(output_path, "w") as f:
        json.dump(notebook, f, indent=1)

    print(f"✓ Notebook written to {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1024:.1f} KB")
    print(f"  Cells: {len(notebook['cells'])}")


if __name__ == "__main__":
    main()
