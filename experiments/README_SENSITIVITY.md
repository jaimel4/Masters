# Decision Engine Sensitivity & Ablation Analysis

This directory contains tools for evaluating the stroke decision engine through sensitivity analysis and ablation studies.

## New Modules (Session 15, 2026-04-10)

### 2D Sensitivity Grids (`sensitivity_2d.py`)

Generate interaction heatmaps showing how recommendations change across parameter combinations:

**Grids available:**
- `nihss_time`: NIHSS (0-42) × time since onset (0-24h)
  → 43 × 48 = 2,064 points
- `nihss_age`: NIHSS (0-42) × age (18-100 years)
  → 43 × 83 = 3,569 points
- `time_aspects`: Time (0-24h) × ASPECTS (0-10)
  → 48 × 11 = 528 points

**Usage:**
```bash
# Run all grids (generates CSV + PDF heatmaps)
python experiments/sensitivity_2d.py

# Run specific grid
python experiments/sensitivity_2d.py --grid nihss_time

# Custom output directories
python experiments/sensitivity_2d.py \
  --csv experiments/results/ \
  --pdf experiments/figures/
```

**Output:**
- CSV: One row per grid point with recommendation, confidence, tPA/EVT eligibility
- PDF: Thesis-ready heatmap with discrete colormap (5 recommendation categories)

**Tests:**
- `tests/experiments/test_sensitivity_2d.py` (11 tests)
- Validates dimensions, boundary conditions, determinism, coverage

---

### Ablation with Bootstrap CIs (`ablation_bootstrap.py`)

Extended ablation studies with statistical rigor:

**Features:**
- Bootstrap resampling (1000 iterations) for 95% confidence intervals
- McNemar's test for paired comparison (with/without component)
- Uses full 208-case synthetic set (decision_cases + transfer_cases)

**Ablations:**
- `no_doac`: Clear anticoagulation/DOAC fields
- `no_wake_up`: Replace unknown onset with known onset (2h default)
- `no_ml`: Neutralize LVO probability (0.5), clear ML confidence

**Usage:**
```bash
# Run all ablations with bootstrap
python experiments/ablation_bootstrap.py

# Increase bootstrap iterations
python experiments/ablation_bootstrap.py --n-bootstrap 2000

# Save results
python experiments/ablation_bootstrap.py --csv experiments/results/ablation_bootstrap.csv
```

**Output example:**
```
Ablation Summary (with Bootstrap 95% CIs)
================================================================================
Ablation        N      Agreement    95% CI                      McNemar p
--------------------------------------------------------------------------------
no_doac         208    0.990        [0.971, 1.000]              0.3173
no_wake_up      208    0.995        [0.981, 1.000]              0.1573
no_ml           208    0.188        [0.137, 0.240]              <0.0001
================================================================================
```

**Tests:**
- `tests/experiments/test_ablation_bootstrap.py` (14 tests)
- Validates bootstrap CIs, McNemar test, determinism, ablation functions

---

## Existing Modules

### 1D Sensitivity Analysis (`run_sensitivity.py`)

Single-parameter sweeps across decision/transfer/triage engines:
- Decision engine: time, NIHSS, SBP, LVO probability, ASPECTS
- Transfer engine: transfer time
- Triage engine: RACE score, LAMS score

**Usage:**
```bash
python experiments/run_sensitivity.py
python experiments/run_sensitivity.py --sweep nihss --csv results.csv
```

### Basic Ablation (`run_ablations.py`)

Original ablation without bootstrap CIs:
- Simpler, faster
- Reports agreement percentage only (no confidence intervals)
- Useful for quick iteration

**Usage:**
```bash
python experiments/run_ablations.py --full  # 208-case set
python experiments/run_ablations.py --csv results.csv
```

---

## Test Coverage

All new functionality is tested:
- **1063 total tests** (up from 1024)
- **test_sensitivity_2d.py**: 11 tests
  (dimensions, recommendations, boundaries, consistency, coverage)
- **test_ablation_bootstrap.py**: 14 tests
  (ablation functions, McNemar test, bootstrap CIs, determinism)
- **86% overall coverage** maintained

---

## For Thesis (Chapter 8)

**Figures to generate:**
```bash
# Generate all 3 heatmaps for thesis
python experiments/sensitivity_2d.py --pdf thesis/figures/
# → thesis/figures/sensitivity_2d_nihss_time.pdf
# → thesis/figures/sensitivity_2d_nihss_age.pdf
# → thesis/figures/sensitivity_2d_time_aspects.pdf

# Re-run ablation with bootstrap for updated table
python experiments/ablation_bootstrap.py --csv experiments/results/ablation_bootstrap.csv
```

**Thesis integration:**
- §8.5.3 or §8.5.4: Add subsection "2D Sensitivity Analysis"
- §8.5.x: Update ablation results with bootstrap CIs and McNemar p-values
- Reference figures in text: "Figure X.Y shows decision boundaries across the NIHSS-time interaction space..."

---

## Dependencies

All new code uses only existing dependencies:
- `numpy` (bootstrap resampling)
- `scipy` (McNemar chi-square distribution)
- `matplotlib` (heatmap visualization)
- No new packages added

---

## Notes

- All grids and bootstrap runs are **deterministic** (fixed seeds)
- Bootstrap uses **percentile method** for 95% CIs (2.5th to 97.5th percentile)
- McNemar test uses **continuity correction**: (|n01 - n10| - 1)^2 / (n01 + n10)
- Heatmaps use **discrete colormap** (5 colors for 5 recommendation types)
- CSV output compatible with R/Python analysis scripts
