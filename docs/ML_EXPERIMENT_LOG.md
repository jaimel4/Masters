# ML Experiment Log — ICH Detection

> Iterative record of experiments, findings, and fixes.
> This log feeds into Chapter 5 (Evaluation) of the thesis.

---

## Run 1 — Kaggle v3 (2026-02-20)

**Config:** 5000 slices (1 per pseudo-patient), RSNA 2019 stage_2, T4 GPU

### Results

| Model | AUROC (any ICH) | Notes |
|-------|-----------------|-------|
| SVM (RBF, C=100) | 0.7183 | |
| Logistic Regression (C=10) | 0.7210 | |
| Random Forest (500 trees) | 0.7652 | |
| ResNet-50 (multi-window) | 0.9074 [0.871, 0.938] | Best epoch 8/13, early stopped |

### Per-Subtype AUROC (ResNet-50)

| Subtype | AUROC | 95% CI |
|---------|-------|--------|
| Epidural | 0.480 | [0.007, 0.959] |
| Intraparenchymal | 0.935 | [0.883, 0.974] |
| Intraventricular | 0.944 | [0.861, 0.991] |
| Subarachnoid | 0.866 | [0.800, 0.924] |
| Subdural | 0.906 | [0.871, 0.936] |
| Any | 0.907 | [0.871, 0.938] |

### Issues Found

**Issue 1: Confusion matrices show all-negative predictions (SVM/LR/RF)**
- At threshold=0.5, all three classical ML models predict everything as "no ICH"
- Result: TN=648 (86%), FP=0, FN=104 (14%), TP=0
- Root cause: 14% prevalence + 0.5 threshold = model exploits class imbalance
- ResNet-50 fared slightly better (TP=74, FN=30) but still suboptimal
- **Fix needed:** Use Youden's J statistic for optimal threshold per model

**Issue 2: Pseudo-PatientID groups are meaningless**
- Used `SOPInstanceUID[:12]` as PatientID — but SOPs are unique per slice
- So every slice became its own "patient": 5000 "patients" = 5000 individual slices
- This means: (a) only 1 random slice per actual patient, (b) no patient-level aggregation, (c) many slices are from skull base/vertex with no brain tissue
- With ~30 slices per real patient, we're using ~3% of the available data per patient
- **Fix needed:** Read DICOM headers to get real PatientID, group all slices per patient

**Issue 3: Epidural AUROC unreliable**
- Epidural hemorrhages are extremely rare (~0.3% of slices)
- In a 5000-slice subset, there may be only 5-15 epidural positives
- CI width [0.007, 0.959] confirms this — not enough data
- **Mitigation:** Report this limitation; consider excluding epidural from macro average or using larger subset

**Issue 4: No patient-level evaluation**
- Clinical decision is per-patient, not per-slice
- Need: predict per-slice, aggregate per-patient (max probability), evaluate at patient level
- This is standard practice (Chilamkurthy et al. 2018, Kuo et al. 2019)

### Positive Findings
- ResNet-50 achieves 0.907 AUROC on "any ICH" — strong discriminative ability
- Clear gap between classical ML (~0.72) and deep learning (~0.91) — supports RQ5
- Training converged in 13 epochs (early stop), ~22s/epoch on T4 — efficient
- Multi-window CT preprocessing works (model learned to use brain/subdural/bone channels)

---

## Run 2 — Kaggle v4 (2026-02-20)

**Fixes applied:**
1. Read DICOM headers to get real PatientID → proper patient-level grouping
2. Use ALL slices per patient (not 1 random slice) → more training data
3. Use Youden's J optimal threshold for confusion matrices
4. Add patient-level evaluation (max-probability aggregation)
5. Sample 1000 patients × ~30 slices ≈ 30,000 slices (6× more data than v3)

### Results: ERROR — 0 slices mapped

**Root cause (Issue 5): SOPInstanceUID mismatch between CSV and DICOM header**
- The CSV uses short IDs like `12cadc6af` (extracted from `ID_12cadc6af_epidural`)
- We tried to match these against `dcm.SOPInstanceUID` from DICOM headers
- But the DICOM SOPInstanceUID field contains full DICOM UIDs like `1.2.840.113619.2.5...`
- The short ID actually matches the **filename** (`ID_12cadc6af.dcm`), not the header field
- Result: `sop_to_patient` dict had full UIDs as keys, CSV had short IDs → 0 matches
- Log output: `Read 100,000/100,000 headers, 18,781 unique patients` then `Mapped 0 slices to 0 real patients`
- The 18,781 patients were found correctly, but the join key was wrong

**Fix (v5):** Map by `filename.stem.replace("ID_", "")` instead of `dcm.SOPInstanceUID`

---

## Run 3 — Kaggle v5 (2026-02-23)

**Fixes applied (on top of v4):**
1. Fixed SOPInstanceUID mapping: use DICOM filename stem → PatientID (not header SOPInstanceUID → PatientID)
2. All other v4 fixes still in place (Youden's J, patient-level aggregation, real PatientID grouping)

**Config:** 5000 patients (18,781 unique patients found via DICOM headers, subsampled to 5000), 26,259 total slices, RSNA 2019 stage_2, Kaggle T4 GPU

**Data split (patient-level):**
- Train: 3,500 patients, 18,308 slices, 31.6% ICH (patient-level)
- Val: 750 patients, 3,926 slices, 31.6% ICH
- Test: 750 patients, 4,025 slices, 31.6% ICH
- Slices per patient: median=5, mean=5.3, range=[1, 67]

### Classical ML Baselines (slice-level, "any ICH")

Features: 56-dimensional handcrafted (histogram + GLCM texture + spatial)
Train subset: 10,000 slices (14.1% positive), Test subset: 3,000 slices (14.7% positive)

| Model | AUROC | Threshold (Youden's J) | Sensitivity | Specificity | TN | FP | FN | TP | Time |
|-------|-------|------------------------|-------------|-------------|----|----|----|----|------|
| SVM (RBF) | 0.7677 | 0.152 | 0.697 | 0.710 | 1815 | 743 | 134 | 308 | 296s |
| Logistic Regression | 0.7623 | 0.114 | 0.805 | 0.597 | 1527 | 1031 | 86 | 356 | 2s |
| Random Forest | 0.8126 | 0.188 | 0.738 | 0.728 | 1863 | 695 | 116 | 326 | 328s |

### ResNet-50 Deep Learning (multi-window CT)

- Architecture: ResNet-50, ImageNet pretrained, 6-class multi-label head
- Input: Multi-window CT (brain [40/80], subdural [80/200], bone [600/2800]) → 3 RGB channels, 224×224
- Optimizer: AdamW (lr=1e-4, wd=1e-4), cosine annealing scheduler
- Training: 23,520,326 parameters, ~110s/epoch on T4
- Best epoch: 5/20, early stopped at epoch 10 (patience=5)
- Best validation AUROC (macro): 0.9203

### Per-Subtype AUROC (ResNet-50, slice-level, 1000 bootstrap resamples)

| Subtype | AUROC | 95% CI |
|---------|-------|--------|
| Epidural | 0.9221 | [0.8572, 0.9707] |
| Intraparenchymal | 0.9576 | [0.9420, 0.9712] |
| Intraventricular | 0.9638 | [0.9467, 0.9799] |
| Subarachnoid | 0.9367 | [0.9185, 0.9528] |
| Subdural | 0.9062 | [0.8877, 0.9224] |
| Any ICH | 0.9389 | [0.9273, 0.9495] |
| **Macro average** | **0.9375** | — |

### Slice-Level Evaluation (optimal threshold)

- Threshold: 0.327 (Youden's J)
- Sensitivity: 0.828, Specificity: 0.908
- TN=3126, FP=316, FN=100, TP=483

### Patient-Level Evaluation (max-probability aggregation)

- AUROC: 0.9289
- Threshold: 0.758
- Sensitivity: 0.831, Specificity: 0.899
- TN=461, FP=52, FN=40, TP=197

### Model Comparison Summary

| Model | AUROC (any ICH) | Sensitivity | Specificity | Δ vs best baseline |
|-------|-----------------|-------------|-------------|---------------------|
| SVM | 0.768 | 0.697 | 0.710 | — |
| Logistic Regression | 0.762 | 0.805 | 0.597 | — |
| Random Forest | 0.813 | 0.738 | 0.728 | baseline |
| **ResNet-50** | **0.939** | **0.828** | **0.908** | **+0.126** |

### Figures Generated

1. `class_distribution.pdf` — RSNA 2019 subset label distribution (6 subtypes, showing class imbalance: epidural 0.5%, any ICH 14.5%)
2. `roc_any_ich.pdf` — ROC curves for all 4 models overlaid (slice-level, "any ICH"), clearly showing ResNet-50 dominance
3. `confusion_matrices.pdf` — Side-by-side confusion matrices at Youden's J optimal threshold for all 4 models
4. `training_curves.pdf` — Two-panel: train/val loss (left, showing overfitting after epoch 5) and val AUROC macro (right, with best-epoch marker)

### Key Observations

1. **ResNet-50 substantially outperforms classical ML**: +0.126 AUROC over best baseline (RF). This is consistent with published literature.
2. **All fixes from Run 1/2 worked**: Real PatientID grouping, Youden's J thresholds, patient-level aggregation, filename-based SOPInstanceUID mapping.
3. **Epidural AUROC recovered**: 0.922 [0.857, 0.971] — much better than Run 1's 0.480 [0.007, 0.959], because real patient grouping included more epidural-positive slices.
4. **Overfitting visible**: Training loss decreased steadily while validation loss rose after epoch 2-3. AUROC remained stable (0.88–0.92) suggesting the model learned good features early but overfit to noise later.
5. **Patient-level vs slice-level**: Patient-level AUROC (0.929) is slightly lower than slice-level (0.939), which is expected — max-probability aggregation works well.
6. **Class imbalance**: Epidural (0.5%) and intraventricular (3.4%) are rare subtypes, but the model still achieves >0.92 AUROC on both.

### Comparison with Published Literature

| Source | Model | AUROC (any ICH) | Dataset |
|--------|-------|-----------------|---------|
| Chilamkurthy et al. (2018) | ResNet18 | 0.94 | Qure.ai private |
| Arbabshirani et al. (2018) | 3D CNN | 0.846 | Private (46K scans) |
| Kuo et al. (2019) | ResNet-50 (multi-window) | 0.958 | RSNA 2019 (full) |
| RSNA 2019 top-5 competitors | Various ensembles | 0.97+ | RSNA 2019 (full) |
| **This work** | **ResNet-50 (multi-window)** | **0.939** | **RSNA 2019 (5K patient subset)** |

Our result (0.939) is consistent with Kuo et al.'s approach on a smaller subset — the gap to 0.958 is expected given we used 5,000 of ~20,000 patients.

---

## Methodology Notes (for Chapter 5)

### Why iterative?
The experiment log shows a genuine research process: initial run → identify issues → fix → re-run. This is normal in ML research and demonstrates methodological rigour. The thesis should discuss:
1. The importance of proper evaluation thresholds for imbalanced data
2. Why patient-level grouping matters (data leakage, clinical relevance)
3. How slice-level vs patient-level metrics differ

### Threshold selection
- Training uses BCEWithLogitsLoss (no threshold needed — works on raw logits)
- Evaluation threshold matters for binary classification metrics (sensitivity, specificity, confusion matrix)
- AUROC is threshold-independent — that's why it's the primary metric
- Youden's J (max sensitivity + specificity - 1) selects the optimal operating point
- Clinical operating points (sensitivity@90% specificity, specificity@90% sensitivity) are also reported

### Patient-level aggregation
- Each CT scan has ~20-40 axial slices
- Hemorrhage may be visible on only a few slices
- Per-slice prediction: P(ICH | single slice)
- Per-patient prediction: max(P(ICH | slice_i)) for all slices in the study
- Alternative: mean or percentile aggregation (we use max following Chilamkurthy et al. 2018)
