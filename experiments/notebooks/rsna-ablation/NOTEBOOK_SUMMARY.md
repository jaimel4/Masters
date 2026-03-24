# RSNA Multi-Window Ablation Notebook Summary

**Created**: 2026-03-23
**Location**: `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/rsna-ablation/`
**Kaggle ID**: `jaimekruger/rsna-ich-window-ablation`

## Objective

Evaluate the contribution of different CT window combinations to ResNet-50 ICH detection performance. This ablation study justifies the 3-window preprocessing approach used throughout the thesis.

## Methodology

### Window Configurations Tested

| Variant | Windows | Channels | Implementation |
|---------|---------|----------|----------------|
| Brain only | Brain (40,80) | 1 → 3 | Single channel replicated |
| Brain + Subdural | Brain + Subdural (80,200) | 2 → 3 | Zero-pad 3rd channel |
| All windows | Brain + Subdural + Bone (600,2800) | 3 | From previous checkpoint |

### Training Configuration

- **Model**: ResNet-50 (pretrained ImageNet)
- **Loss**: Focal loss (γ=2.0) with class-specific pos_weight
- **Optimizer**: AdamW (lr=5e-5, weight_decay=1e-4)
- **Scheduler**: CosineAnnealingLR
- **Augmentation**: MixUp (α=0.4), horizontal flip
- **Early stopping**: Patience=7, max 30 epochs
- **Batch size**: 32 (train), 64 (val/test)
- **Data split**: 70/15/15 (patient-level, seed=42)

### Evaluation

- Test-time augmentation (horizontal flip averaging)
- Per-class AUROC with bootstrap 95% CIs (1000 resamples)
- Macro AUROC across 6 ICH labels

## Expected Runtime

- **Brain-only training**: ~2.5 hours
- **Brain+Subdural training**: ~2.5 hours
- **Evaluation + plotting**: ~30 minutes
- **Total**: ~6-7 hours (safe margin under 12h GPU limit)

## Outputs

### Checkpoints
1. `best_resnet50_brain_only.pth` (~90 MB)
2. `best_resnet50_brain_subdural.pth` (~90 MB)

### Results
3. `ablation_window_results.json` - Full metrics with CIs
4. `ablation_window_roc.pdf` - 2x3 ROC grid (one per ICH subtype)
5. `ablation_window_summary.csv` - Summary table

## Key Design Decisions

### Self-Contained Code
- **No external imports**: All preprocessing, models, and training functions defined in-notebook
- **Why**: Kaggle kernel sources don't include Python modules, only previous outputs
- **Trade-off**: Some code duplication from main RSNA notebook, but ensures reproducibility

### Ablation Dataset Wrapper
```python
class AblationDataset(Dataset):
    """Wraps RSNADataset to select window channels."""
    def __init__(self, base_dataset, n_channels=3):
        self.n_channels = n_channels

    def __getitem__(self, idx):
        img, label = self.base[idx]
        if self.n_channels == 1:
            img = img[0:1].repeat(3, 1, 1)  # Brain only
        elif self.n_channels == 2:
            img = torch.cat([img[0:2], torch.zeros_like(img[0:1])], dim=0)
        return img, label
```

This wrapper allows training different window configurations without modifying the base dataset or model architecture.

### Loading All-Windows Checkpoint
The 3-window variant uses the checkpoint from the main RSNA run (`best_resnet50_ich.pth`), avoiding redundant 2.5h training. This is accessed via kernel source `jaimekruger/rsna-ich-classical-ml-vs-deep-learning`.

### Patient-Level Splitting
Same splitting logic as main RSNA notebook ensures fair comparison:
- Prevents data leakage (same patient in train/test)
- Reproducible with seed=42
- Preserves class distribution across splits

## Integration Workflow

1. **Push to Kaggle**:
   ```bash
   cd experiments/notebooks/rsna-ablation
   kaggle kernels push
   ```

2. **Monitor**:
   ```bash
   kaggle kernels status jaimekruger/rsna-ich-window-ablation
   ```

3. **Download** (when status = "complete"):
   ```bash
   kaggle kernels output jaimekruger/rsna-ich-window-ablation \
       -p /tmp/rsna-ablation-output/
   ```

4. **Copy to thesis**:
   ```bash
   cp /tmp/rsna-ablation-output/ablation_window_roc.pdf \
       experiments/figures/
   cp /tmp/rsna-ablation-output/ablation_window_results.json \
       experiments/results/
   ```

5. **Integrate into Chapter 6**:
   - Reference figure in §6.4 (Ablation Studies)
   - Cite macro AUROC improvements
   - Discuss per-subtype performance differences

## Expected Results

Based on similar ablation studies in medical imaging:

- **Brain only**: Baseline performance, may struggle with subdural hematomas
- **Brain + Subdural**: Improved subdural detection, modest overall gain
- **All windows**: Best performance, especially for epidural/bone-adjacent bleeds

Hypothesis: Adding bone window improves detection of epidural hemorrhages (adjacent to skull) and helps distinguish hemorrhage from bone artifacts.

## Failure Modes & Mitigations

### 12h GPU Timeout
- **Risk**: Low (~7h expected)
- **Mitigation**: Each training variant saves checkpoint independently. If timeout occurs during evaluation, checkpoints are preserved and evaluation can be re-run.

### OOM Errors
- **Risk**: Low (batch_size=32 for training, same as main run)
- **Mitigation**: Reduce batch size to 24 if needed

### All-Windows Checkpoint Missing
- **Risk**: Medium (depends on kernel source availability)
- **Mitigation**: Notebook checks for checkpoint existence in setup cell. If missing, will fail fast with clear error message.

## Thesis Contribution

This ablation study provides empirical justification for the multi-window preprocessing approach, a key methodological contribution of the thesis. Results will support claims in:

- **Chapter 6 §6.2** (Methodology): Multi-window preprocessing design
- **Chapter 6 §6.4** (Ablation Studies): Quantitative contribution of each window
- **Chapter 11 §11.3** (Limitations): Discussion of computational cost vs. performance trade-offs

## Related Files

- Main RSNA notebook: `experiments/notebooks/rsna-push/RSNA_ICH_Detection.ipynb`
- Training script: `experiments/ml_training/train_deep.py`
- Model definition: `experiments/ml_training/models.py`
- Evaluation utils: `experiments/ml_training/evaluate.py`

## Notes

- This notebook is production-ready for Kaggle execution
- All hyperparameters match the main RSNA run for fair comparison
- Bootstrap CIs provide statistical rigor for result interpretation
- ROC figure format matches other thesis figures (2x3 grid, publication-quality)
