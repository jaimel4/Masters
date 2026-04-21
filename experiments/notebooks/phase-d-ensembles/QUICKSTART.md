# Phase D Quick Start

## TL;DR

```bash
cd /Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/phase-d-ensembles

# Verify notebooks are ready
python3 verify_notebooks.py

# Push all 4 notebooks to Kaggle
./push_all.sh

# Check status (~7h later)
./check_all_status.sh
```

## What This Does

Trains 4 DenseNet-121 models (seeds 123, 456, 789, 1024) on RSNA ICH data for deep ensemble uncertainty estimation. Each notebook:
- Trains in ~6-7h (AMP + batch 128 + cached splits)
- Produces checkpoint (~28 MB) + results JSON + figures
- Evaluates with TTA (horizontal flip)

We already have seed 42 trained (AUROC 0.9743). These 4 complete the 5-model ensemble.

## Key Optimizations

1. **Mixed precision (AMP)** — 2x speedup, no accuracy loss
2. **Batch size 128** — was 64, AMP reduces memory
3. **Cached splits** — no DICOM metadata scan (saves ~1h)
4. **Early stopping** — patience=4, saves epochs
5. **One seed per notebook** — fits in 12h limit

Previous attempt trained 3 seeds in one notebook → timed out at 10.3h (seed 42 only).

## Files Generated

### Core
- `build_single_seed_notebook.py` — Generator script
- `ensemble-seed-{N}.ipynb` — Notebook for seed N
- `kernel-metadata-seed-{N}.json` — Kaggle metadata

### Helpers
- `verify_notebooks.py` — Pre-push validation
- `push_all.sh` — Push all 4 notebooks
- `check_all_status.sh` — Status check
- `README.md` — Full documentation
- `QUICKSTART.md` — This file

## Expected Outputs (per seed)

After each notebook completes on Kaggle:
- `ensemble_seed{N}.pth` — Model checkpoint (~28 MB)
- `results_seed{N}.json` — Test AUROC + CIs + history
- `roc_seed{N}.pdf` + `.png` — ROC curves
- `training_seed{N}.pdf` + `.png` — Training curves

## Next Steps

1. **Monitor notebooks** — Check status after ~7h
2. **Download outputs** — All checkpoints + JSONs
3. **Update dataset** — Upload to `jaimekruger/rsna-ich-resnet50-checkpoint`
4. **Phase E** — Ensemble inference (load 5 models → compute epistemic uncertainty)
5. **Phase G** — Selective prediction experiments
6. **Phase H** — Thesis integration

## Troubleshooting

### CUDA incompatible
Cell 1 auto-fixes by installing PyTorch 2.5.1 cu124.

### Timeout
If a notebook times out before 6h:
1. Check GPU quota: `kaggle kernels status ...`
2. If blocked: wait for quota refresh (30h/week rolling)
3. If P100: slower than T4, may need 8-9h (still fits)

### No cached split
Notebook falls back to DICOM scan (~1h extra). Ensure `rsna_patient_splits.csv` is in the dataset.

### Out of memory
Batch 128 works on T4/P100 with AMP. If OOM:
- Reduce to batch 64 in Cell 5
- Expected time: ~10-12h (may timeout)

## Phase D Summary

| Seed | Status | Val AUROC | Test AUROC | Runtime |
|------|--------|-----------|------------|---------|
| 42   | ✓ Done | 0.9743    | 0.9743     | 10.3h   |
| 123  | Push   | -         | -          | ~6-7h   |
| 456  | Push   | -         | -          | ~6-7h   |
| 789  | Push   | -         | -          | ~6-7h   |
| 1024 | Push   | -         | -          | ~6-7h   |

**Total GPU time:** ~35h (within 30h/week quota if staggered)

## References

- Original notebook: `deep_ensembles.ipynb` (timed out)
- Phase C (aleatoric): `jaimekruger/rsna-ich-aleatoric-uncertainty-decomposition`
- Dataset: `jaimekruger/rsna-ich-resnet50-checkpoint`
