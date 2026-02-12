# Experiments — Ablations, Sensitivity, Validation

This folder holds **reproducible experiments** for the Masters thesis: ablation studies, sensitivity analysis, and validation on a case set. See **[docs/THESIS_EXPANSION_PLAN.md](../docs/THESIS_EXPANSION_PLAN.md)** for the full plan and research questions.

## Quick start

```bash
# From project root, with venv activated
python experiments/run_ablations.py
```

Output: summary table (per-ablation agreement %) and optional CSV of per-case comparisons.

## Contents

| File / folder | Purpose |
|---|---|
| `cases/build_case_set.py` | Original 8 hand-crafted cases (Phase 2). |
| `cases/builders.py` | Timing helpers and base case constructors for synthetic generation. |
| `cases/scenarios/decision_cases.py` | ~120 StrokeCase scenarios for the standard decision engine (10 generators). |
| `cases/scenarios/triage_cases.py` | ~60 TriageCase scenarios for the prehospital triage engine (7 generators). |
| `cases/scenarios/transfer_cases.py` | ~25 StrokeCase scenarios for the transfer decision engine (5 generators). |
| `run_ablations.py` | Runs full engine + ablated variants; compares recommendation; prints summary. |
| `run_sensitivity.py` | (Planned) Vary time, NIHSS, SBP, LVO; record recommendation and confidence. |
| `run_validation.py` | (Planned) Compare engine to reference recommendations on a case set. |

## Synthetic case sets (Phase 3)

208 deterministic synthetic cases spanning the full decision space across all three engines:

### Decision engine cases (~123)

| Generator | Cases | Clinical scenario |
|---|---|---|
| `time_window_cases()` | 15 | Onset 1h–30h; tests tPA (4.5h), EVT (6h), extended (24h) windows |
| `contraindication_cases()` | 15 | ICH, high SBP/DBP, INR, low platelets, surgery, history ICH, glucose |
| `doac_cases()` | 12 | 4 agents × 3 pathways (recent, cleared, reversal) |
| `wake_up_cases()` | 8 | Wake-up, unknown onset, perfusion imaging variants |
| `lvo_cases()` | 15 | M1/M2/ICA/BA, ASPECTS 3–10, probability 0.3–0.9, no CTA |
| `severity_spectrum()` | 10 | NIHSS 0–42 |
| `borderline_cases()` | 12 | SBP 175–184, time 240–269 min, INR 1.5–1.69, NIHSS 6–8 |
| `missing_data_cases()` | 8 | No NIHSS/onset/labs/imaging/LVO, minimal viable |
| `demographics_cases()` | 13 | Age 20–95, 3 center types, mRS 0–4, weight 50–120 kg |
| `target_recommendation_cases()` | 15 | Ground-truth: 3 each for tPA, EVT, bridging, conservative, defer |

### Triage engine cases (~60)

| Generator | Cases | Clinical scenario |
|---|---|---|
| `race_score_spectrum()` | 10 | RACE total 0–9 |
| `lams_score_spectrum()` | 6 | LAMS total 0–5 |
| `fast_combinations()` | 8 | All face/arm/speech combos |
| `degraded_input_cases()` | 10 | Partial scales, missing vitals, minimum data |
| `sa_facility_cases()` | 12 | PHC/district/regional/tertiary × provinces × transfer times |
| `prehospital_timing_cases()` | 8 | 30min–30h, unknown, wake-up |
| `multi_scale_cases()` | 6 | RACE+LAMS agreement/conflict, all three scales |

### Transfer engine cases (~25)

| Generator | Cases | Clinical scenario |
|---|---|---|
| `short_transfer_cases()` | 6 | 15–60 min, early onset |
| `medium_transfer_cases()` | 6 | 75–120 min, various onset |
| `long_transfer_cases()` | 5 | 150–300 min, benefit decay extremes |
| `at_evt_centre_cases()` | 4 | Already at thrombectomy/comprehensive, transfer=0 |
| `time_pressure_cases()` | 4 | Late onset + transfer approaches/exceeds 24h window |

### Usage

```python
from experiments.cases.scenarios.decision_cases import build_decision_case_set
from experiments.cases.scenarios.triage_cases import build_triage_case_set
from experiments.cases.scenarios.transfer_cases import build_transfer_case_set

# Each returns list of (label, case) tuples
decision_cases = build_decision_case_set()  # 123 cases
triage_cases = build_triage_case_set()      # 60 cases
transfer_cases = build_transfer_case_set()  # 25 cases
```

## Ablations implemented

- **no_doac** — Clear anticoagulation/DOAC fields; run engine. "How often does DOAC logic change the recommendation?"
- **no_wake_up** — Clear unknown onset / wake-up; set known onset. "How often does wake-up/unknown-onset logic change it?"
- **no_ml** — Set LVO probability to 0.5 (neutral). "How often does ML input change the recommendation?"

## Adding more cases

Use the builder helpers in `cases/builders.py` for new cases:

```python
from experiments.cases.builders import stroke_case, triage_case, time_ago

# Override any field — sensible defaults for the rest
case = stroke_case(nihss=20, symptom_onset=time_ago(hours=3))
```

For validation, add a `reference_recommendation` field per case and use it in `run_validation.py`.
