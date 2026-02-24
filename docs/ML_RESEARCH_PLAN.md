# ML Research Plan — ICH Detection Model Comparison

> **Created**: 2026-02-19
> **Status**: In Progress
> **Research Question (RQ5)**: How do classical machine learning approaches compare with deep convolutional neural networks for automated intracranial haemorrhage detection on head CT?

---

## 1. Supervisor Direction

Supervisor directed a pivot to research-heavy MSc (Feb 2026):

1. Survey available datasets for stroke/ICH detection
2. Start with simplest algorithm (SVM) then scale to CNNs
3. Evaluate on benchmark dataset with proper metrics
4. Do visualization
5. Use AWS or Google Colab for computation (supervisor has research funds)
6. No ethical clearance needed — using publicly available datasets

---

## 2. Dataset Strategy

### 2.1 Primary: RSNA 2019 Intracranial Hemorrhage Detection

- **Paper**: Flanders et al. (2020), *Radiology*
- **Size**: ~675,000 DICOM slices from ~20,000+ patients
- **Labels**: 6 binary labels per slice (epidural, intraparenchymal, intraventricular, subarachnoid, subdural, any)
- **Kaggle**: `rsna-intracranial-hemorrhage-detection` (competition)
- **Download size**: ~70-80 GB (DICOM images) — TOO LARGE for local Mac
- **Subset strategy**: Sample 5,000 patients (~75,000 slices) via `subset_size` in config

### 2.2 External Validation: CQ500

- **Paper**: Chilamkurthy et al. (2018), *Lancet*
- **Size**: 491 CT scans with study-level ICH annotations
- **Kaggle**: `snikhilrao/cq500-ich-classification-patient-level` (2.5 GB)
- **Purpose**: External validation only (no training)

### 2.3 Data Download Strategy

**Problem**: Full RSNA dataset is ~70GB+. Local Mac can't handle it. Corrupt 465MB partial download exists at `data/rsna-ich-2019/rsna-intracranial-hemorrhage-detection.zip` — DELETE THIS.

**Solution**: Google Colab

1. **Colab notebook** downloads RSNA directly to Colab runtime disk via Kaggle API
2. Subsample patients in code (5,000 patients = ~15-20GB of DICOMs)
3. Preprocess to cached tensors (much smaller)
4. Train all models on Colab GPU (T4 or better)
5. Download results back: checkpoints (.pth), metrics (.json), figures (.pdf)

**Local development**: Use synthetic data (`--synthetic` flag) to test pipeline changes

### 2.4 Alternative: Pre-processed PNG Datasets (if DICOM access fails)

| Dataset | Size | Notes |
|---------|------|-------|
| `guiferviz/rsna_stage1_png_128` | 3.5 GB | 128×128 PNGs, Stage 1 only, loses HU values |
| `raresvisan/rsna-intracranial-hemorrhage-detection` | 2 GB | PNGs with labels |

**Limitation**: PNGs are pre-windowed — cannot apply multi-window CT technique (Kuo et al. 2019). Only use as fallback.

---

## 3. Pipeline Architecture (Already Built)

### 3.1 Classical ML Baselines (`train_baselines.py`)

| Model | Hyperparameter Search | Features |
|-------|----------------------|----------|
| SVM (RBF kernel) | C ∈ {0.1, 1, 10, 100}, γ ∈ {scale, auto, 0.01, 0.001} | ~60-dim handcrafted |
| Logistic Regression | C ∈ {0.01, 0.1, 1, 10} | ~60-dim handcrafted |
| Random Forest | n_estimators ∈ {100, 300, 500}, max_depth ∈ {10, 20, 30, None} | ~60-dim handcrafted |

**Features** (`features.py`):
- Histogram features (32 bins × 3 windows = 96 features)
- GLCM texture (contrast, correlation, energy, homogeneity × 4 angles = 16)
- Spatial features (centroid, spread, symmetry)

### 3.2 Deep Learning (`train_deep.py`)

| Component | Choice | Reference |
|-----------|--------|-----------|
| Backbone | ResNet-50 (ImageNet pretrained) | He et al. (2016) |
| Input | Multi-window CT (brain/subdural/bone → 3 channels) | Kuo et al. (2019) |
| Head | 6-class multi-label (BCEWithLogitsLoss) | — |
| Optimizer | AdamW (lr=1e-4, wd=1e-4) | — |
| Scheduler | Cosine annealing (T_max=20) | — |
| Augmentation | Horizontal flip, rotation ±10°, brightness/contrast | — |
| Early stopping | Patience 5 on val AUROC (macro) | — |
| Device | MPS (Apple Silicon) → CUDA → CPU | — |

### 3.3 Evaluation (`evaluate.py`)

| Metric | Implementation |
|--------|---------------|
| AUROC (per-class + macro) | sklearn.metrics.roc_auc_score |
| Bootstrap 95% CI | 1,000 resamples |
| Optimal threshold | Youden's J statistic |
| Sensitivity @ specificity 0.90 | Operating point analysis |
| Specificity @ sensitivity 0.90 | Operating point analysis |
| Confusion matrix | Per-class at optimal threshold |

### 3.4 Visualization (`visualization.py`, `compare_models.py`)

- ROC curves (per-class + macro, all models overlaid)
- Confusion matrices (per model)
- Training curves (loss + AUROC over epochs)
- Grad-CAM heatmaps (TP, TN, FP, FN examples)
- Model comparison table (LaTeX-ready)

---

## 4. Execution Plan

### Step 1: Verify Pipeline Locally (synthetic data)
- [x] Run `train_baselines.py --synthetic` — confirm outputs
- [x] Run `train_deep.py --synthetic --epochs 5` — confirm training loop
- [x] Run `compare_models.py` — confirm figure/table generation
- [x] Run `pytest tests/experiments/ -v` — all tests pass
- [x] Delete corrupt zip: `data/rsna-ich-2019/rsna-intracranial-hemorrhage-detection.zip`

### Step 2: Prepare Kaggle Notebook (pivoted from Colab)
- [x] Adapt `experiments/notebooks/RSNA_ICH_Training.ipynb` for Kaggle:
  - Kaggle has RSNA data pre-attached (no download needed)
  - Auto-discovery of data paths in `/kaggle/input/`
  - Patient subsample (5,000 patients via DICOM header PatientID)
  - Labels CSV parsing (stage_2_train.csv)
  - Feature extraction for classical ML (56-dim)
  - Baseline training (SVM, LR, RF with GridSearchCV)
  - ResNet-50 training (T4 GPU, multi-window CT)
  - Evaluation + visualization (bootstrap CIs, ROC, confusion matrices)
  - Outputs saved to `/kaggle/working/` (auto-available in Output tab)
- [x] Uploaded to Kaggle via `kaggle kernels push`
- [x] Iteratively fixed: v1 (path error), v2-v3 (auto-discovery), v4 (SOPInstanceUID mapping), v5 (filename-based mapping — final working version)

### Step 3: Full Training Run on Kaggle ✅ COMPLETE (Run 3 — v5, 2026-02-23)
- [x] RSNA 2019 data accessed via Kaggle (752,803 slices, 18,781 patients)
- [x] Subsampled 5,000 patients (26,259 slices)
- [x] Trained classical ML baselines: SVM (0.768), LR (0.762), RF (0.813)
- [x] Trained ResNet-50: AUROC 0.939 [0.927, 0.950] (early stopped epoch 10, best epoch 5)
- [x] Generated all evaluation metrics (bootstrap CIs, Youden's J thresholds, patient-level aggregation)
- [x] Generated all thesis figures (class_distribution, roc_any_ich, confusion_matrices, training_curves)
- [x] Checkpoint saved: `best_resnet50_ich.pth` (90MB)

### Step 4: External Validation (CQ500)
- [ ] Download CQ500 dataset on Kaggle
- [ ] Run best ResNet-50 model on CQ500
- [ ] Report external validation AUROC
- [ ] Generate external validation figures

### Step 5: Integrate Results
- [x] Copy checkpoints back to local: `experiments/results/checkpoints/`
- [x] Copy figures back: `experiments/figures/`
- [x] Results documented in `docs/ML_EXPERIMENT_LOG.md` (Run 3)
- [ ] Load trained model into production inference service: `ICHInferenceService.load_trained_model()`
- [ ] Update thesis chapters (Ch4, Ch5) with real results
- [ ] Update model card

### Step 6: Thesis Updates
- [ ] Chapter 4 §4.6: Update with actual training details (epochs, time, hardware)
- [ ] Chapter 5: Replace synthetic results with real RSNA results
- [ ] Chapter 5: Add external validation section (CQ500)
- [x] Chapter 2: Dataset survey section covers RSNA + CQ500 (expanded in Session 42)
- [ ] LaTeX conversion of updated chapters

---

## 5. Results — Expected vs Actual

| Model | Expected AUROC | **Actual AUROC** | Status |
|-------|---------------|-----------------|--------|
| SVM | 0.78–0.82 | **0.768** | Slightly below range (56-dim features, not exhaustive tuning) |
| Logistic Regression | 0.75–0.80 | **0.762** | Within range |
| Random Forest | 0.80–0.85 | **0.813** | Within range |
| ResNet-50 (multi-window) | 0.92–0.96 | **0.939** | Within range (5K subset of ~20K patients) |
| CQ500 external validation | 0.88–0.94 | *Pending* | Not yet run |

The observed **+0.126 AUROC gap** between classical ML (RF: 0.813) and deep learning (ResNet-50: 0.939) confirms the thesis hypothesis: CNNs learn spatial features from raw CT images that handcrafted histogram/texture features cannot capture. This 12.6 percentage-point improvement is consistent with published literature.

---

## 6. Code Status

| Component | Status | Notes |
|-----------|--------|-------|
| `datasets.py` | ✅ Complete | RSNA + CQ500 + synthetic. Needs real data to test DICOM path. |
| `features.py` | ✅ Complete | 60-dim feature vectors. Tested on synthetic. |
| `models.py` | ✅ Complete | MultiWindowResNet50, 6-class head. |
| `train_baselines.py` | ✅ Complete | SVM/LR/RF + GridSearchCV. |
| `train_deep.py` | ✅ Complete | Training loop, early stopping, checkpointing. |
| `evaluate.py` | ✅ Complete | AUROC, bootstrap CIs, thresholds. Minor: ROC curve data not saved (FPR/TPR arrays). |
| `visualization.py` | ✅ Complete | ROC, confusion, Grad-CAM framework. |
| `compare_models.py` | ✅ Complete | Comparison table + figures. |
| `configs/default.yaml` | ✅ Complete | All hyperparameters documented. |
| Notebook | ✅ Complete | Self-contained Kaggle notebook, v5 ran successfully on T4 GPU. |
| Tests | ✅ 100+ tests | All pass with synthetic data. |
| Production integration | ✅ Ready | `MultiWindowICHDetector` + `load_trained_model()` in place. |

---

## 7. Risks and Mitigations

| Risk | Mitigation |
|------|-----------|
| RSNA competition data no longer downloadable | Use re-uploaded datasets on Kaggle; or download via Colab Kaggle integration which has better access |
| Colab disconnects during training | Save checkpoints every epoch; resume from best checkpoint |
| Colab free tier insufficient (GPU quota) | Supervisor has research funds for Colab Pro or AWS |
| Classical ML too slow on full dataset | Subsample to 5,000 patients; feature extraction is parallelisable |
| Multi-window technique requires DICOMs | If only PNGs available, use single-window grayscale (document limitation) |
| CQ500 format differs from RSNA | CQ500Dataset class already handles study-level aggregation |
