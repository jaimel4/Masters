# Phase D: Deep Ensembles for Epistemic Uncertainty

**Optimized single-seed training notebooks for 12h Kaggle GPU limit**

## Overview

Phase D trains 5 DenseNet-121 models with different random seeds to create a deep ensemble for epistemic uncertainty estimation. Previous attempt trained 3 seeds in one notebook and timed out after 10.3h (seed 42 only).

**Optimizations applied:**
- Mixed precision (AMP) for 2x speedup
- Batch size 128 (was 64)
- Cached patient splits (no DICOM metadata scan)
- Test-time augmentation (horizontal flip)
- Early stopping (patience=4)

**Target runtime:** ~6-7h per seed (fits safely in 12h limit)

## Files

### Build Script
- `build_single_seed_notebook.py` — Generates notebook + metadata for any seed

### Generated Notebooks (ready to push)
- `ensemble-seed-123.ipynb` + `kernel-metadata-seed-123.json`
- `ensemble-seed-456.ipynb` + `kernel-metadata-seed-456.json`
- `ensemble-seed-789.ipynb` + `kernel-metadata-seed-789.json`
- `ensemble-seed-1024.ipynb` + `kernel-metadata-seed-1024.json`

### Legacy
- `deep_ensembles.ipynb` — Original 3-seed attempt (timed out)

## Usage

### Generate notebooks for new seeds
```bash
python3 build_single_seed_notebook.py 123   # or any seed
```

### Push to Kaggle
```bash
cd /Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/phase-d-ensembles

# Push all 4 seeds
kaggle kernels push -p . -m kernel-metadata-seed-123.json
kaggle kernels push -p . -m kernel-metadata-seed-456.json
kaggle kernels push -p . -m kernel-metadata-seed-789.json
kaggle kernels push -p . -m kernel-metadata-seed-1024.json
```

### Check status
```bash
kaggle kernels status jaimekruger/rsna-ich-ensemble-seed-123
kaggle kernels status jaimekruger/rsna-ich-ensemble-seed-456
kaggle kernels status jaimekruger/rsna-ich-ensemble-seed-789
kaggle kernels status jaimekruger/rsna-ich-ensemble-seed-1024
```

## Dependencies

Each notebook requires the Kaggle dataset `jaimekruger/rsna-ich-resnet50-checkpoint` containing:
- `rsna_patient_splits.csv` — Cached ImageId→split mapping (Phase C output)
- `ensemble_seed42.pth` — Already trained seed 42 checkpoint
- `best_densenet121_ich.pth` — Reference model (not used for init)
- `aleatoric_densenet121.pth` — Phase C aleatoric model

**CRITICAL:** Models use ImageNet pretraining (`pretrained=True`) to ensure ensemble diversity. Do NOT initialize from `best_densenet121_ich.pth`.

## Outputs (per seed)

Each notebook produces:
- `ensemble_seed{N}.pth` — Trained model checkpoint (~28 MB)
- `results_seed{N}.json` — Test AUROC with bootstrap CIs + training history
- `roc_seed{N}.pdf` + `.png` — ROC curves for all 6 classes
- `training_seed{N}.pdf` + `.png` — Loss + AUROC curves

## Training Details

- **Architecture:** DenseNet-121 (ImageNet init)
- **Loss:** Focal loss (gamma=2.0, label smoothing=0.1)
- **Optimizer:** AdamW (lr=1e-4, weight_decay=1e-4)
- **Scheduler:** 5% warmup + cosine annealing
- **Max epochs:** 15 (early stop patience=4)
- **Augmentation:** Random horizontal flip, rotation (train only)
- **TTA:** Horizontal flip at test time
- **Mixed precision:** Enabled (AMP)
- **Gradient clipping:** max_norm=1.0

## Seeds

- **42** — Already trained (AUROC 0.9743), checkpoint in dataset
- **123, 456, 789, 1024** — To be trained via these notebooks

Seed 42 result (from previous run):
```
Seed 42 Test AUROC:
  epidural            : 0.9702 [0.9663, 0.9740]
  intraparenchymal    : 0.9745 [0.9717, 0.9773]
  intraventricular    : 0.9823 [0.9792, 0.9851]
  subarachnoid        : 0.9760 [0.9730, 0.9788]
  subdural            : 0.9708 [0.9674, 0.9742]
  any                 : 0.9718 [0.9689, 0.9746]
  Macro               : 0.9743
```

## Phase D Workflow

1. **Push notebooks** — All 4 seeds to Kaggle
2. **Monitor** — Check status after ~7h
3. **Download outputs** — Checkpoints + results JSONs
4. **Upload to dataset** — Update `rsna-ich-resnet50-checkpoint` with all 5 checkpoints
5. **Ensemble inference** — Phase E notebook will load all 5 models
6. **Uncertainty analysis** — Variance of predictions = epistemic uncertainty

## Next Steps (after Phase D completes)

**Phase E:** Ensemble inference notebook
- Load all 5 checkpoints
- Compute mean prediction (final ICH probability)
- Compute prediction variance (epistemic uncertainty)
- Combine with Phase C aleatoric uncertainty
- Total uncertainty = aleatoric + epistemic

**Phase G:** Selective prediction experiments
- Plot AUROC vs coverage curves
- Find confidence thresholds for 90%, 95%, 99% coverage
- Compare single-model confidence vs ensemble variance

**Phase H:** Thesis integration
- Update §6.5 with deep ensemble results
- Add ensemble AUROC table (all seeds + mean)
- Plot epistemic uncertainty distribution
- Discuss diversity vs accuracy tradeoff
