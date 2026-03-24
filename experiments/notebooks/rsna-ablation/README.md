# RSNA Multi-Window Ablation Study

This notebook runs an ablation study to evaluate the contribution of different CT window combinations to ResNet-50 ICH detection performance.

## Window Configurations

1. **Brain only** (1 channel → replicated to 3)
   - Brain window: (40, 80) HU
   - Single channel replicated to fill RGB inputs

2. **Brain + Subdural** (2 channels → padded to 3)
   - Brain window: (40, 80) HU
   - Subdural window: (80, 200) HU
   - Zero-padded third channel

3. **All windows** (3 channels)
   - Brain window: (40, 80) HU
   - Subdural window: (80, 200) HU
   - Bone window: (600, 2800) HU
   - Loaded from previous run checkpoint

## Usage

Push to Kaggle:
```bash
cd /Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/rsna-ablation
kaggle kernels push
```

Check status:
```bash
kaggle kernels status jaimekruger/rsna-ich-window-ablation
```

Download results when complete:
```bash
kaggle kernels output jaimekruger/rsna-ich-window-ablation -p /tmp/rsna-ablation-output/
```

## Expected Runtime

- Brain-only training: ~2.5 hours
- Brain+Subdural training: ~2.5 hours
- Evaluation and plotting: ~30 minutes
- **Total**: ~6-7 hours (well under 12h GPU limit)

## Outputs

1. `best_resnet50_brain_only.pth` - Brain-only model checkpoint
2. `best_resnet50_brain_subdural.pth` - Brain+subdural model checkpoint
3. `ablation_window_results.json` - Per-class and macro AUROC with 95% CIs
4. `ablation_window_roc.pdf` - ROC curves comparing all 3 variants
5. `ablation_window_summary.csv` - Summary table

## Integration with Thesis

After downloading outputs, copy the ROC PDF to thesis figures:
```bash
cp /tmp/rsna-ablation-output/ablation_window_roc.pdf \
   /Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/figures/
```

Results should be integrated into Chapter 6 (Haemorrhagic Detection) to justify the multi-window preprocessing approach.

## Key Features

- Self-contained code (no external imports from `experiments.ml_training.*`)
- Same random seed (42) and patient-level splitting as main RSNA notebook
- Focal loss + MixUp + early stopping
- Test-time augmentation (horizontal flip)
- Bootstrap 95% confidence intervals (1000 resamples)
- 2x3 ROC grid with per-subtype comparisons
