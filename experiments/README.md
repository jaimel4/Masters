# Experiments — Ablations, Sensitivity, Validation

This folder holds **reproducible experiments** for the Masters thesis: ablation studies, sensitivity analysis, and validation on a case set. See **[docs/THESIS_EXPANSION_PLAN.md](../docs/THESIS_EXPANSION_PLAN.md)** for the full plan and research questions.

## Quick start

```bash
# From project root, with venv activated
python experiments/run_ablations.py
```

Output: summary table (per-ablation agreement %) and optional CSV of per-case comparisons.

## Contents

| File / folder       | Purpose |
|---------------------|--------|
| `cases/build_case_set.py` | Builds a small synthetic case set (varied eligibility, DOAC, wake-up). |
| `run_ablations.py`   | Runs full engine + ablated variants; compares recommendation; prints summary. |
| `run_sensitivity.py`| (Planned) Vary time, NIHSS, SBP, LVO; record recommendation and confidence. |
| `run_validation.py`  | (Planned) Compare engine to reference recommendations on a case set. |

## Ablations implemented

- **no_doac** — Clear anticoagulation/DOAC fields; run engine. “How often does DOAC logic change the recommendation?”
- **no_wake_up** — Clear unknown onset / wake-up; set known onset. “How often does wake-up/unknown-onset logic change it?”
- **no_ml** — Set LVO probability to 0.5 (neutral). “How often does ML input change the recommendation?”

## Adding more cases

Edit `cases/build_case_set.py` to add more `StrokeCase` instances (e.g. from guidelines or synthetic rules). For validation, add a `reference_recommendation` field per case and use it in `run_validation.py`.
