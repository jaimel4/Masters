# Thesis Expansion Plan — Masters-Level Research

**Goal:** Expand the Stroke Decision Engine from “working system + documentation” to **Masters-level research** by adding **ablation studies**, **sensitivity analysis**, and **validation on a case set**. This gives you a clear “methods” and “results” story for the thesis.

**Audience:** Your advisor; use this to align on scope and then implement.

---

## 1. What you have now (baseline)

- **Full system:** Decision engine (tPA/EVT eligibility, DOAC, wake-up stroke, benefit estimates, confidence/uncertainty), API, UI, PDF report, DB, SRS, risk analysis, model card.
- **No experiments yet:** No systematic comparison of “with vs without” components, no sensitivity analysis, no quantitative validation on a case set.

To reach **Masters level**, you add **reproducible experiments** that answer research questions and produce tables/figures for the thesis.

---

## 2. Ablation studies (core Masters contribution)

**Idea:** Turn off or simplify parts of the system and measure how often the **recommendation** (and optionally **confidence**) changes. This shows *which components matter* and supports the “methods” narrative.

### 2.1 Clinical-logic ablations

| Ablation | What you change | Research question | Metric |
|----------|-----------------|-------------------|--------|
| **No DOAC** | Evaluate as if no DOAC logic (e.g. treat as warfarin/INR only or ignore anticoagulation for tPA). | How often does DOAC-specific logic change the recommendation? | % cases where recommendation differs vs full engine. |
| **No wake-up / unknown onset** | Treat unknown onset as “known” with a default time (e.g. mid-window). | How often does wake-up/unknown-onset handling change tPA/EVT eligibility? | % cases where eligibility or recommendation differs. |
| **No uncertainty** | Ignore confidence/uncertainty (e.g. always treat as “high” confidence). | How often would we have deferred (low confidence) vs recommended? | % cases with low confidence; agreement when ignoring confidence. |
| **Simpler time window** | Use 3 h instead of 4.5 h for tPA. | Sensitivity to time-window choice. | % cases where tPA eligibility flips. |
| **No benefit estimates** | Recommend by eligibility only (e.g. “tPA if eligible” without utility comparison). | How often does the benefit comparison change the chosen treatment (e.g. tPA vs bridging)? | % cases where recommendation differs vs full engine. |

**Implementation:**
- Add an **experiment runner** (script or notebook) that:
  - Loads a **case set** (synthetic or from fixtures).
  - Runs the **full engine** once per case.
  - For each ablation, runs a **modified engine** (e.g. config flag or thin wrapper that skips DOAC, forces known onset, etc.).
  - Compares outputs (recommendation, confidence_level, eligibility) and writes a **results table** (e.g. CSV or DataFrame): case_id, ablation_name, rec_full, rec_ablation, agree (Y/N), confidence_full, confidence_ablation.
- Summarize: per ablation, **% agreement** with full engine; **which cases** disagree (optional: short case vignettes).

### 2.2 ML ablation (if LVO model is used)

| Ablation | What you change | Research question | Metric |
|----------|-----------------|-------------------|--------|
| **No ML** | Set `lvo_probability = 0.5` (or leave unset and let engine default). | How often does the LVO probability from the model change the EVT recommendation or benefit? | % cases where recommendation or eligibility differs vs with ML. |
| **Different LVO threshold** | Use 0.3 / 0.5 / 0.7 for “LVO detected”. | Sensitivity of EVT eligibility to LVO threshold. | % eligible at each threshold; agreement with full. |

**Implementation:** Same runner; add “no_ml” and “lvo_threshold” ablation modes; compare recommendation and (if stored) `evt_eligibility.eligible` and benefit.

### 2.3 Deliverables (ablations)

- **Code:** `experiments/run_ablations.py` (or Jupyter `experiments/ablations.ipynb`) that runs full + ablated engines on a case set and outputs:
  - Per-case comparison table (case_id, ablation, rec_full, rec_ablation, agree).
  - Summary table: ablation_name, n_cases, n_agree, pct_agree, (optional) n_low_confidence_full.
- **Thesis:** “Methods — Ablation studies” subsection; “Results — Ablation studies” with one table and short commentary; “Discussion” on which components matter most.

---

## 3. Sensitivity analysis

**Idea:** Vary **inputs** (time since onset, NIHSS, SBP, LVO probability) within plausible ranges and record how **recommendation** and **confidence** change. This shows *robustness* and *boundary behavior*.

### 3.1 Parameters and ranges

| Parameter | Plausible range | Step (example) | Outputs to record |
|-----------|-----------------|----------------|-------------------|
| Time since onset (min) | 60–300 (1–5 h) | 30 | recommendation, confidence, tpa_eligible |
| NIHSS | 0–25 | 2 | recommendation, evt_eligible |
| SBP (mmHg) | 140–200 | 10 | recommendation, tpa_eligible |
| LVO probability | 0.2–0.9 | 0.1 | recommendation, evt_eligible, confidence |

### 3.2 Design

- **One-at-a-time:** Fix a “base case”; vary one parameter over its range; record recommendation and confidence at each step.
- **Optional:** 2D sensitivity (e.g. time × NIHSS) on a grid for one or two base cases.

### 3.3 Implementation

- Script or notebook: for each base case (e.g. 2–3 from fixtures), for each parameter, loop over range, call engine, store (parameter, value, recommendation, confidence, tpa_eligible, evt_eligible).
- Output: tables and/or plots (e.g. recommendation vs time_since_onset; confidence vs SBP).

### 3.4 Deliverables (sensitivity)

- **Code:** `experiments/run_sensitivity.py` or section in a notebook.
- **Thesis:** “Methods — Sensitivity analysis”; “Results” with 1–2 figures (e.g. recommendation vs time; confidence vs one critical parameter) and short commentary; “Discussion” on clinical boundaries and robustness.

---

## 4. Validation on a case set

**Idea:** Have a **reference set of cases** with a defined “reference recommendation” (from guidelines or expert rules), and measure **agreement** with the full engine. This gives a **quantitative validation** chapter.

### 4.1 Case set options (no real patient data)

- **Synthetic cases:** Generate 50–200 cases from rules (e.g. “tPA eligible”, “EVT only”, “conservative”) by varying time, NIHSS, BP, ICH, etc., and assign reference recommendation by simple rule (e.g. “tPA if time &lt; 4.5 h and no contraindications”).
- **Literature / guideline cases:** 10–30 “textbook” cases from papers or AHA/ASA examples (manually encoded); reference = author recommendation.
- **Fixtures + hand-labeled:** Extend current test fixtures; you (or advisor) label “expected” recommendation for each; reference = label.

### 4.2 Metrics

- **Recommendation agreement:** % exact match (full engine recommendation = reference).
- **Eligibility agreement:** % agreement on tPA eligible (Y/N), EVT eligible (Y/N).
- **Confusion matrix (optional):** reference vs engine recommendation (e.g. rows = reference, cols = engine).
- **Per-category accuracy:** agreement within “tPA-inclusive” (tPA / bridging) vs “EVT-only” vs “conservative”.

### 4.3 Implementation

- **Case set:** JSON or CSV (or load from DB) with case_id, inputs, and reference_recommendation (and optionally reference_tpa_eligible, reference_evt_eligible).
- **Runner:** For each case, run full engine; compare engine output to reference; compute agreement and summary stats.
- **Output:** Summary table (overall %, per-category %); optional confusion matrix; list of disagreements for discussion.

### 4.4 Deliverables (validation)

- **Code:** `experiments/run_validation.py` + case set file(s) in `experiments/cases/` or `data/`.
- **Thesis:** “Methods — Validation”; “Results — Agreement with reference”; “Discussion” on where the engine disagrees and why (e.g. benefit comparison, uncertainty).

---

## 5. Suggested thesis structure (with expansion)

1. **Introduction** — Motivation, objectives, scope (research/education, no FDA submission).
2. **Background** — Stroke treatment (tPA, EVT), guidelines (AHA/ASA, ECASS III, HERMES, DAWN/DEFUSE), decision support and uncertainty.
3. **Methods**
   - 3.1 System (architecture, eligibility, benefit, confidence) — point to current code/docs.
   - 3.2 Ablation studies (what was ablated, how, case set, metrics).
   - 3.3 Sensitivity analysis (parameters, ranges, outputs).
   - 3.4 Validation (case set, reference definition, metrics).
4. **Results**
   - 4.1 Ablation (table: % agreement per ablation; optional vignettes).
   - 4.2 Sensitivity (figures/tables: recommendation and confidence vs key inputs).
   - 4.3 Validation (agreement %, confusion matrix if used).
5. **Discussion** — Which components matter; robustness; limitations; threat to validity; future work.
6. **Conclusion** — Summary, contribution (architecture + experiments), limitations.
7. **References / Appendices** — SRS, risk analysis, model card; link to repo.

---

## 6. Implementation order (practical)

| Priority | Task | Effort (rough) | Output |
|----------|------|----------------|--------|
| 1 | **Case set** — Define 50–100 synthetic cases (or 20+ from fixtures + labels) with reference recommendation. | 1–2 days | `experiments/cases/` or `data/validation_cases.json`. |
| 2 | **Ablation runner** — Full engine + 3–5 ablated variants (no DOAC, no wake-up, no uncertainty, simpler time, no benefit). Run on case set; output comparison table + summary. | 2–3 days | `experiments/run_ablations.py` + results CSV/table. |
| 3 | **Sensitivity runner** — 1–2 base cases; vary time, NIHSS, SBP, LVO; record recommendation + confidence. | 1–2 days | `experiments/run_sensitivity.py` + plots/tables. |
| 4 | **Validation runner** — Compare full engine to reference on case set; agreement %, optional confusion matrix. | 1 day | `experiments/run_validation.py` + summary. |
| 5 | **Thesis text** — Methods 3.2–3.4, Results 4.1–4.3, Discussion. | Ongoing | Chapters + figures/tables. |

---

## 7. Optional extensions (if time)

- **Explainability:** Add “key criteria that drove this recommendation” (e.g. “time within window”, “LVO present”) in the API/UI; mention in thesis as future work or short subsection.
- **Calibration:** If you ever have outcome data (even synthetic), compare predicted probability_good_outcome to “observed” outcome; calibration curve.
- **Comparison to a simple rule:** Baseline “tPA if time &lt; 4.5 h and no contraindications”; report how often full engine agrees and where it adds (e.g. bridging, confidence, EVT).

---

## 8. Summary

- **Ablation studies** → “Which parts of the system matter?” (DOAC, wake-up, uncertainty, time window, benefit comparison; optional ML).
- **Sensitivity analysis** → “How stable are recommendations when inputs vary?” (time, NIHSS, BP, LVO).
- **Validation on a case set** → “How well does the engine agree with a reference?” (synthetic or literature cases).

Implementing the **case set**, **ablation runner**, **sensitivity runner**, and **validation runner** gives you concrete, reproducible results and a clear Masters-level “methods + results” story. You can then write the thesis around these experiments and the existing system/documentation.

If you want, next step can be: **add `experiments/` with a minimal case set and `run_ablations.py` skeleton** so you can run one ablation (e.g. “no DOAC”) and get a first table.
