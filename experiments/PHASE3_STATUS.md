# Phase 3 ML Experiments — Status Report

**Generated**: 2026-03-20
**Task**: Audit existing ML results and determine what can be generated locally vs on Kaggle

---

## 1. Existing Results Files

### 1.1 RSNA ICH Detection Results
**File**: `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/results/kaggle/model_comparison.json`

**Available Data**:
- **Classical ML baselines**: SVM (AUROC 0.772), LogReg (0.763), RF (0.805)
  - Each has: AUROC, threshold, sensitivity, specificity, confusion matrix, training time
- **ResNet-50**: Per-class AUROCs with bootstrap CIs
  - `any`: 0.973 [0.972, 0.974]
  - `epidural`: 0.952 [0.944, 0.961]
  - `intraparenchymal`: 0.981 [0.980, 0.983]
  - `intraventricular`: 0.991 [0.990, 0.992]
  - `subarachnoid`: 0.960 [0.958, 0.962]
  - `subdural`: 0.961 [0.959, 0.963]
- **CQ500 External Validation**: All 4 models with AUROCs and bootstrap CIs
  - ResNet-50: 0.856 [0.800, 0.907]
  - Classical ML: ~0.5 (failed to generalize)
- **Patient-level aggregation**: 0.978 AUROC (2843 patients)
- **TTA delta**: +0.0019 improvement

**Missing Data**:
- ❌ Per-sample predictions/probabilities (needed for DeLong, calibration)
- ❌ Saved sklearn models (needed for feature importance)
- ❌ Training history (empty arrays in JSON)
- ❌ ROC curve points (FPR/TPR arrays)

### 1.2 ISLES Ischemic Detection Results
**File**: `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/results/ischemic/ischemic_results.json`

**Available Data**:
- **Slice-level**: AUROC 0.776 [0.736, 0.819], confusion matrix
- **Patient-level**: AUROC 0.811 [0.632, 0.949], 38 patients
- **Training history**: 9 epochs of train_loss, val_loss, val_auroc, learning rate
- **Model details**: Unfrozen ResNet-50, dropout 0.3, BCE+pos_weight

**Missing Data**:
- ❌ Per-sample predictions (needed for calibration, DeLong)
- ❌ ROC curve points

### 1.3 Decision Engine Experiments
**Files**:
- `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/results/ablation_full.csv` (150 cases)
- `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/results/agreement.csv` (37 triage cases)
- `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/results/sensitivity.csv` (197 sweep rows)

**Available Data**: ✅ Complete CSV data for local plotting

---

## 2. Existing Figures (All Present)

**Directory**: `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/figures/`

| Figure | Size | Status |
|--------|------|--------|
| `roc_any_ich.pdf` | 27K | ✅ Exists |
| `roc_cq500.pdf` | 16K | ✅ Exists |
| `confusion_matrices.pdf` | 19K | ✅ Exists |
| `training_curves.pdf` | 15K | ✅ Exists |
| `class_distribution.pdf` | 16K | ✅ Exists |
| `ablation_agreement.pdf` | 19K | ✅ Exists |
| `ablation_recommendation_shift.pdf` | 16K | ✅ Exists |
| `agreement_by_race.pdf` | 17K | ✅ Exists |
| `agreement_confusion.pdf` | 15K | ✅ Exists |
| `sensitivity_lvo.pdf` | 16K | ✅ Exists |
| `sensitivity_time.pdf` | 17K | ✅ Exists |
| `sensitivity_transfer.pdf` | 18K | ✅ Exists |

**Total**: 12 figures, all valid PDFs

---

## 3. Model Checkpoints

**Directory**: `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/results/checkpoints/`

| Checkpoint | Size | Purpose |
|------------|------|---------|
| `best_resnet50_ich.pth` | 90M | ICH detection (production) |
| `best_ischemic_resnet50.pth` | 90M | Ischemic detection (best val epoch) |
| `final_ischemic_resnet50.pth` | 90M | Ischemic detection (final epoch) |

**Status**: ✅ All present, can be loaded locally for Grad-CAM generation

---

## 4. What CAN Be Generated Locally

### 4.1 Already Generated (No Action Needed)
- ✅ ROC curves (placeholder with AUROCs)
- ✅ Confusion matrices (from saved confusion arrays)
- ✅ Training curves (ISLES only — RSNA history is empty)
- ✅ Class distribution (from JSON counts)
- ✅ All decision engine figures (ablation, agreement, sensitivity)

### 4.2 Possible with Saved Checkpoints
- ⚠️ **Grad-CAM visualizations**: Can generate if we have access to test images
  - Requires: RSNA test set or CQ500 images (not stored locally)
  - Function: `experiments/ml_training/visualization.py::generate_gradcam()`
  - **Verdict**: CANNOT do locally without images

### 4.3 Impossible Without Per-Sample Data
- ❌ **Calibration curves**: Requires `y_pred_proba` array (not saved)
- ❌ **DeLong test**: Requires per-sample predictions for 2 models
- ❌ **Feature importance**: Requires saved sklearn model objects (`.pkl` files not found)

---

## 5. What MUST Run on Kaggle

### 5.1 Missing RSNA ICH Figures (Critical for Ch6)

#### A. Feature Importance (Classical ML)
- **What**: Bar chart of top 20 handcrafted features (Random Forest)
- **Data needed**: `rf_model.feature_importances_` (56-dim array)
- **Action**: Save `best_rf_model.pkl` in RSNA notebook, load locally OR plot in notebook
- **Estimated GPU time**: 0 min (post-processing only)
- **Notebook cell**: Add after RF training in `RSNA_ICH_Training.ipynb`

#### B. Calibration Curves (All 4 Models)
- **What**: Reliability diagram showing predicted prob vs actual fraction of positives
- **Data needed**: `y_pred_proba` arrays for test set (all 4 models)
- **Action**: Add notebook cell to save predictions, compute calibration + ECE
- **Estimated GPU time**: 0 min (post-processing)
- **Function**: `experiments/ml_training/visualization.py::plot_calibration()`

#### C. Grad-CAM Visualizations
- **What**: Heatmaps overlaid on CT slices (TP/TN/FP/FN examples)
- **Data needed**: Test set images + trained ResNet-50 model
- **Action**: Add notebook cell to load model, select 4 examples, generate Grad-CAM
- **Estimated GPU time**: 2-3 min (model inference + gradient computation)
- **Function**: `experiments/ml_training/visualization.py::generate_gradcam()`

#### D. DeLong Test (ResNet-50 vs RF)
- **What**: Statistical test for significant AUROC difference
- **Data needed**: Per-sample predictions for both models
- **Action**: Add notebook cell using `scipy.stats` or `pROC` equivalent
- **Estimated GPU time**: 0 min (post-processing)
- **Implementation**: Available in `experiments/ml_training/evaluate.py::delong_test()`

### 5.2 Missing Multi-Window Ablation (Critical for Ch6 Analysis)
- **What**: Compare brain-only vs brain+subdural vs brain+subdural+bone
- **Action**: Add 3 training runs with different preprocessing
- **Estimated GPU time**: 3 × 45 min = ~2.5 hours
- **Expected result**: Table + bar chart showing AUROC degradation without multi-window

### 5.3 Missing Architecture Comparison (Critical for Ch6 Analysis)
- **What**: ResNet-50 vs EfficientNet-B4 vs DenseNet-121
- **Action**: Add 2 training runs (ResNet-50 already done)
- **Estimated GPU time**: 2 × 45 min = ~1.5 hours
- **Expected result**: Table + ROC curves showing ResNet-50 is best

### 5.4 ISLES Calibration + Confusion Matrix
- **What**: Same as RSNA calibration, plus detailed confusion matrix
- **Action**: Add cells to `ISLES_Ischemic_Training.ipynb`
- **Estimated GPU time**: 0 min (post-processing)

---

## 6. Recommended Kaggle Run Order

### Priority 1: Missing Figures (No Retraining)
**Notebook**: `RSNA_ICH_Training.ipynb` (v15)

1. **Feature importance** (5 min)
   - Save `best_rf_model.pkl` OR plot directly in notebook
   - Output: `feature_importance.pdf`

2. **Calibration curves** (5 min)
   - Save `y_pred_proba` arrays for all 4 models
   - Compute ECE, plot reliability diagram
   - Output: `calibration.pdf`

3. **Grad-CAM visualizations** (10 min)
   - Load best ResNet-50 checkpoint
   - Select 4 examples (TP/TN/FP/FN from test set)
   - Generate heatmaps with `generate_gradcam()`
   - Output: `gradcam_samples.pdf`

4. **DeLong test** (2 min)
   - Compare ResNet-50 vs RF on test set
   - Output: p-value + CI for AUROC difference
   - Add to JSON results

**Total time**: ~25 min, no GPU training

---

### Priority 2: Multi-Window Ablation
**Notebook**: `RSNA_ICH_Training.ipynb` (v16)

1. Train ResNet-50 with **brain-only** (1 channel)
2. Train ResNet-50 with **brain+subdural** (2 channels)
3. Train ResNet-50 with **brain+subdural+bone** (3 channels, baseline)

**Expected results**:
- Brain-only: ~0.94 AUROC (hypothesis)
- Brain+subdural: ~0.96 AUROC
- All 3 windows: 0.973 AUROC (confirmed)

**Output**:
- Table of AUROCs with CIs
- Bar chart figure
- Saves to `ablation_multiwindow.json`

**Total time**: ~2.5 hours (3 × 45 min training)

---

### Priority 3: Architecture Comparison
**Notebook**: `RSNA_ICH_Training.ipynb` (v17)

1. Train **EfficientNet-B4** (same hyperparameters as ResNet-50)
2. Train **DenseNet-121** (same hyperparameters)
3. Compare all 3 on RSNA test + CQ500

**Expected results**:
- ResNet-50: 0.973 (baseline)
- EfficientNet-B4: ~0.97 (hypothesis: similar)
- DenseNet-121: ~0.96 (hypothesis: slightly worse)

**Output**:
- Comparison table
- Overlaid ROC curves
- Saves to `architecture_comparison.json`

**Total time**: ~1.5 hours (2 × 45 min training)

---

### Priority 4: ISLES Additions
**Notebook**: `ISLES_Ischemic_Training.ipynb` (v11)

1. Add calibration curve (no retraining)
2. Add detailed confusion matrix with class names
3. Add failure analysis (worst FP/FN cases)

**Total time**: ~10 min, no GPU training

---

## 7. Summary

### Data Audit
- ✅ **Summary metrics**: AUROC, confusion matrices, CIs all present
- ✅ **Training history**: ISLES complete, RSNA empty (validation-only run)
- ✅ **Model checkpoints**: All 3 models saved (270M total)
- ❌ **Per-sample predictions**: Not saved (blocks calibration, DeLong)
- ❌ **Feature importance**: sklearn models not saved
- ❌ **ROC curve points**: Not saved (only summary AUROCs)

### Figure Audit
- ✅ **12 figures exist** (all decision engine + basic ML)
- ❌ **4 figures missing** (feature importance, calibration, Grad-CAM, DeLong)
- ❌ **2 analyses missing** (multi-window ablation, architecture comparison)

### Local Generation Capability
- ✅ Can regenerate existing figures from JSON/CSV if needed
- ❌ Cannot generate missing figures without Kaggle runs
- ⚠️ Grad-CAM possible IF we had test images locally (we don't)

### Kaggle Workload
- **Priority 1** (missing figures): ~25 min, no retraining
- **Priority 2** (ablation): ~2.5 hours, 3 training runs
- **Priority 3** (architecture): ~1.5 hours, 2 training runs
- **Priority 4** (ISLES): ~10 min, no retraining

**Total estimated GPU time**: ~4.5 hours

---

## 8. Next Steps

1. ✅ **This report** — done
2. ⏭ **Update RSNA notebook** (Task #1) — add missing cells
3. ⏭ **Update ISLES notebook** (Task #3) — add calibration/failure analysis
4. ⏭ **Run Kaggle notebooks** — execute Priority 1-4 in order
5. ⏭ **Download new figures** — pull PDFs to `experiments/figures/`
6. ⏭ **Update thesis Ch6** — integrate all results

**Blocked until Kaggle runs complete**:
- Ch6 §6.4 (Grad-CAM discussion)
- Ch6 §6.5 (Calibration analysis)
- Ch6 §6.6 (Multi-window ablation)
- Ch6 §6.7 (Architecture comparison)
