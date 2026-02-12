# Masters-Level Directions: Algorithm Ablations & Substantial Work

**Purpose:** Your advisor may mean **ablation of algorithms** (ablating the decision/ML pipeline), and you want options that are **cool** and **a lot of work** so the thesis is clearly Masters-level. This doc reframes ablations as **algorithm** ablations and lists **substantial directions** you can pick from.

**See also:** [THESIS_EXPANSION_PLAN.md](THESIS_EXPANSION_PLAN.md) for the full plan (case-level ablations, sensitivity, validation).

---

## 1. Algorithm ablations (what “ablation of algorithms” usually means)

**“Ablation of algorithms”** = systematically **remove or replace parts of the decision/ML pipeline** and measure how the **output** (recommendation, confidence, eligibility) changes. Standard in ML (ablate layers, heads, inputs) and in decision systems (ablate rules or modules).

### 1.1 Ablating the *decision algorithm* (pipeline components)

Treat the engine as an **algorithm** with clear stages:

| Stage | What it does | Ablation | Research question |
|-------|----------------|----------|-------------------|
| **Eligibility** | tPA/EVT criteria (time, BP, labs, DOAC, wake-up, …) | Run with **eligibility only** (no benefit, no confidence). Recommendation = “tPA if tPA-eligible else EVT if EVT-eligible else conservative.” | How often does **adding benefit comparison** change the recommendation? |
| **Benefit** | Expected utility per treatment (time decay, SICH, LVO, …) | Run with **constant benefit** (e.g. 0.5 for all) or **time-only benefit** (no SICH, no LVO). | How much do **benefit formula details** (time decay, SICH penalty, LVO weight) affect the chosen treatment? |
| **Selection** | Pick best treatment by utility (or eligibility-only rule) | Compare **argmax(benefit)** vs **simple rule** (“tPA if eligible and early; else EVT if eligible”). | How often does **utility-based selection** differ from a simple guideline rule? |
| **Confidence** | Missing data, borderline, uncertainty factors | Run **without confidence** (ignore confidence in output) vs **with**; or ablate **borderline detection** (no borderline penalty). | How often does **confidence/uncertainty** change the effective recommendation (e.g. defer vs treat)? |

**Implementation:** Add **engine modes** or **wrapper variants** (e.g. `DecisionEngine(mode="eligibility_only")` or a separate `AblatedEngine` that skips benefit/confidence). Run full vs each ablated variant on the same case set; report **agreement %** and **recommendation distribution** per variant.

### 1.2 Ablating *individual eligibility criteria* (algorithm sub-components)

Ablate **one criterion at a time** (e.g. ignore time window, or ignore BP, or ignore DOAC) and see how often **tPA eligible**, **EVT eligible**, or **final recommendation** flips. This answers: “Which **algorithm components** (rules) matter most?”

| Ablation | Change | Metric |
|----------|--------|--------|
| No time window | Treat all as “within window” for tPA/EVT | % change in tPA_eligible, evt_eligible, recommendation |
| No BP criterion | Treat all as “BP OK” | % change in tPA_eligible, recommendation |
| No DOAC criterion | Treat DOAC as “no anticoagulation” | % change in tPA_eligible, recommendation |
| No NIHSS/ASPECTS | Treat all as “meets EVT” | % change in evt_eligible, recommendation |
| No wake-up/unknown onset | Treat all as known onset | % change in eligibility, recommendation |

You already have **case-level** ablations (no_doac, no_wake_up, no_ml). Adding **algorithm-level** ablations (eligibility-only, no benefit, constant benefit, simple rule) and **per-criterion** ablations (no time, no BP, …) makes the “algorithm ablation” story complete.

### 1.3 Ablating the *ML model* (if you have or add one)

If you train or use an LVO (or stroke) model:

| Ablation | What you change | Metric |
|----------|-----------------|--------|
| **Backbone** | ResNet18 vs ResNet50 vs EfficientNet | Val accuracy / AUC; downstream recommendation agreement |
| **Preprocessing** | Window (brain vs stroke vs soft-tissue), normalization | Val accuracy; recommendation agreement |
| **Input** | Single slice vs multi-slice vs 3D patch | Val accuracy; recommendation agreement |
| **Threshold** | LVO positive at 0.3 / 0.5 / 0.7 | EVT eligibility rate; recommendation agreement with “full” engine |

This is classic **model ablation** and fits the “ablation of algorithms” phrasing (the algorithm here is the ML model).

---

## 2. Substantial “cool” directions (a lot of work, clearly Masters-level)

Pick **one or two** of these to go deep; they are thesis-sized.

### A. Full algorithm ablation suite (decision pipeline + criteria)

- **What:** Implement **eligibility-only**, **no benefit**, **constant benefit**, **simple rule** variants; add **per-criterion** ablations (no time, no BP, no DOAC, no wake-up, no NIHSS/ASPECTS). Run on **200+ synthetic cases** (generated from distributions).
- **Deliverables:** Tables: agreement % of each ablated variant vs full engine; recommendation distribution per variant; “which criteria matter most” (which single-criterion ablation changes output most often). Figures: heatmap of recommendation by (time, NIHSS) for full vs eligibility-only vs simple rule.
- **Why it’s Masters:** You are **analysing the algorithm** itself (sensitivity of the decision to each component), not just the clinical logic. Clear methods, results, discussion.
- **Rough effort:** 2–4 weeks (engine variants + case generator + runner + tables/figures).

### B. Train an LVO model + model ablations + downstream impact

- **What:** Use a **public dataset** (e.g. RSNA ICH, CQ500, or a stroke/LVO subset) to **train or fine-tune** an LVO (or ICH vs AIS) model. Do **model ablations**: backbone (ResNet18/50), preprocessing (window levels), loss (BCE vs focal), input (single slice vs multi). Report **val metrics** (AUC, sensitivity, specificity). Then **plug the best model** into your engine and run **downstream ablations**: with vs without ML; LVO threshold 0.3 / 0.5 / 0.7; compare recommendation distribution and agreement with “no ML” baseline on a fixed case set.
- **Deliverables:** Model card with architecture and val results; ablation table (val AUC per variant); downstream table (recommendation agreement % vs no-ML; EVT eligibility rate by threshold).
- **Why it’s Masters:** Real **ML pipeline** (data → train → ablate → integrate → evaluate). Algorithm ablations at both **model** and **decision** level.
- **Rough effort:** 4–8 weeks (data pipeline + training + ablations + integration + evaluation).

### C. Large-scale synthetic evaluation + sensitivity

- **What:** Generate **500–1000 synthetic cases** from simple distributions (time, NIHSS, BP, LVO prob, etc.) and optional **reference recommendation** (e.g. from a simple rule). Run **full engine + all ablations** (pipeline + criteria + ML). Report: **recommendation distribution** (e.g. 40% bridging, 30% EVT only, …); **sensitivity** (recommendation vs time, NIHSS, LVO); **agreement** (full vs each ablated variant); **validation** (agreement with reference). Add **2D sensitivity** (e.g. recommendation map over time × NIHSS).
- **Deliverables:** Large result tables; 2–3 figures (sensitivity curves, recommendation map); short statistical summary.
- **Why it’s Masters:** **Scale** and **reproducibility**; you can make claims like “the benefit module changes recommendation in X% of cases” with confidence intervals.
- **Rough effort:** 2–3 weeks (case generator + runners + plots + write-up).

### D. Uncertainty, calibration, or explainability

- **What (pick one or combine):**
  - **Uncertainty:** Sensitivity-based confidence (e.g. perturb inputs slightly; how much does recommendation change?). Or **ensemble** (multiple benefit parametrizations); report variance in recommendation.
  - **Calibration:** If you have or simulate **outcomes** (e.g. good outcome Y/N), compare **predicted** probability_good_outcome to **observed** rate; calibration curve, Brier score.
  - **Explainability:** For each recommendation, output **“key drivers”** (e.g. “tPA eligible: time < 4.5 h, BP OK, no ICH”; “chosen: bridging because benefit(bridging) > benefit(evt_only)”). Implement in API/UI; evaluate with a small user study or case review.
- **Deliverables:** Methods + results (e.g. calibration plot; list of key drivers per case; or sensitivity-based confidence distribution).
- **Why it’s Masters:** **Interpretability** and **trust** are core for clinical decision support; any one of these is a solid chapter.
- **Rough effort:** 2–4 weeks depending on choice (explainability is very doable; calibration needs outcome data or simulation).

---

## 3. Suggested pick (practical)

- **If your advisor said “ablation of algorithms”:** Do **§1** (algorithm ablations: eligibility-only, no benefit, per-criterion ablations) + **§2 A** (full suite on 200+ cases). That’s a clear “we ablated the decision algorithm” story.
- **If you want something that feels like “a lot of work” and is obviously Masters:** Do **§2 B** (train LVO + model ablations + downstream) or **§2 C** (large-scale synthetic + sensitivity + validation).
- **If you want something “cool” and different:** Do **§2 D** (explainability: “why this recommendation”) or **§2 B** (real ML pipeline).

You can **combine** (e.g. A + C: full algorithm ablations on a large synthetic set; or B + part of D: LVO model + explainability of the final recommendation).

---

## 4. One-paragraph summary for your advisor

> “I’m planning to expand the thesis with **algorithm ablations** (ablating the decision pipeline: eligibility-only vs full benefit vs simple rule, and per-criterion ablations like no time window, no BP) plus either **(A)** a full ablation suite on 200+ synthetic cases with heatmaps and ‘which criteria matter most’, or **(B)** training an LVO model on public data with model ablations (backbone, preprocessing) and downstream impact on recommendations, or **(C)** large-scale synthetic evaluation (500+ cases) with sensitivity analysis and recommendation maps. I can also add **(D)** explainability (‘key drivers’ for each recommendation) or calibration if we have outcome data. Which of these directions fits the Masters scope best?”

That gives your advisor a clear choice and shows you’ve thought through “ablation of algorithms” and “a lot of work.”
