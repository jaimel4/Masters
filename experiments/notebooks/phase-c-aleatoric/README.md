# Phase C: Aleatoric Uncertainty Decomposition

## Overview

This directory contains notebooks for Phase C of the uncertainty quantification research (§6.5 PhD roadmap).

**Goal**: Quantify aleatoric (data) uncertainty via heteroscedastic regression with dual heads (mean + log variance).

## Notebooks

### 1. `aleatoric_uncertainty.ipynb` (TRAINING - COMPLETED)
- **Kaggle ID**: `jaimekruger/rsna-ich-aleatoric-uncertainty-decomposition`
- **Status**: Training completed successfully (~4-5 hours)
- **Checkpoint**: `aleatoric_densenet121.pth` (27 MB)
- **Results**:
  - Best val AUROC: 0.9704 (epoch 6)
  - Test any-ICH AUROC: 0.9753
  - Test macro AUROC: 0.9694
- **Issue**: Timed out during MC Dropout passes (completed 5/20)

### 2. `aleatoric-eval.ipynb` (EVAL-ONLY - NEW)
- **Kaggle ID**: `jaimekruger/rsna-ich-aleatoric-eval`
- **Status**: Ready to push
- **Time budget**: ~2-3 hours (no training)
- **Purpose**: Load pre-trained checkpoint, run 20 MC Dropout passes, complete uncertainty decomposition

## Model Architecture

**AleatoricDenseNet121**
- Backbone: DenseNet-121 (pretrained on ImageNet)
- Dual heads:
  - Mean head: Linear(1024, 6) → sigmoid → predicted probabilities
  - Log-variance head: Linear(1024, 6) → clamped [-10, 10] → log(σ²)
- Dropout: 0.5 (enables MC Dropout for epistemic uncertainty estimation)

## Uncertainty Decomposition

**Aleatoric (Data) Uncertainty**
- Captured by heteroscedastic log-variance head
- Represents inherent label noise, ambiguous cases
- `σ_aleatoric = exp(log_var / 2)`

**Epistemic (Model) Uncertainty**
- Estimated via 20 MC Dropout forward passes
- Represents model uncertainty, reducible with more data
- `σ_epistemic = std(MC predictions)`

**Total Uncertainty**
- `σ_total = sqrt(σ_epistemic² + σ_aleatoric²)`

## Outputs

### Figures
1. `uncertainty_decomposition.pdf/png` — 4-panel analysis:
   - (a) Scatter: P(any ICH) vs aleatoric uncertainty
   - (b) Boxplot: aleatoric for correct vs incorrect predictions
   - (c) Bar chart: epistemic vs aleatoric per subtype
   - (d) Histogram: total uncertainty distribution

2. `selective_prediction.pdf/png` — Coverage-accuracy curves:
   - (a) Accuracy vs coverage (abstain on uncertain)
   - (b) AUROC vs coverage

### Data
- `uncertainty_analysis.json` — Quantitative results:
  - Test AUROCs per subtype
  - Mean uncertainty per subtype (epistemic, aleatoric, total)
  - Correct vs incorrect prediction uncertainty
  - Global epistemic/aleatoric fractions

## Usage

### Build Eval Notebook
```bash
python3 build_eval_notebook.py
```

### Push to Kaggle
```bash
kaggle kernels push -p .
```

### Check Status
```bash
kaggle kernels status jaimekruger/rsna-ich-aleatoric-eval
```

### Download Results
```bash
kaggle kernels output jaimekruger/rsna-ich-aleatoric-eval -p ./outputs
```

## Prerequisites

**Kaggle Dataset**: `jaimekruger/rsna-ich-resnet50-checkpoint`
- Must contain `aleatoric_densenet121.pth` (27 MB checkpoint)
- Should contain `rsna_patient_splits.csv` (cached train/val/test split)

**Competition Data**: `rsna-intracranial-hemorrhage-detection`
- Automatically attached via `competition_sources` in metadata

## Next Steps

After eval completes:
1. Download `uncertainty_analysis.json`
2. Document findings in thesis §6.4.3
3. Compare with Phase D deep ensemble results (epistemic-only)
4. Synthesize for thesis: which uncertainty type dominates? Does aleatoric head improve calibration?
