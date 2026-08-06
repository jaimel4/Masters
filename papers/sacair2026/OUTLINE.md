# SACAIR 2026 — Paper Plan

> **STATUS:** Planning. The old `main.tex` in this folder is the *rejected/duplicate* Domain-Adaptation
> paper ("Comparing Unsupervised DA Methods…") — it overlaps the accepted AFRICAI paper and **must not
> be submitted**. It will be archived to `_da_draft_archived/` once this plan is approved; the new paper
> becomes `main.tex`.

## Venue facts
- 7th Southern African Conference for AI Research (SACAIR 2026)
- Theme: *"Power, Justice, and the Governance of AI"* — Global South focus
- Tracks fit: **1 (Data-Driven AI)** + **3 (Responsible & Ethical AI)**
- Full paper **12–15 pp** (refs excluded, max 2pp refs); Springer template (llncs)
- **Abstract due 10 Aug · Full paper due 17 Aug** (SAST, strict)

## Title (primary + alternatives)
- **Primary:** *Knowing When to Defer: Uncertainty-Aware Selective Decision Support for Stroke Treatment in Low-Resource Telestroke Networks*
- Alt 1: *When Not to Decide: Propagating Clinical-Input Uncertainty into Abstention for Equitable Telestroke Decision Support*
- Alt 2: *Deferring Responsibly: Uncertainty-Aware Neuro-Symbolic Decision Support for Stroke Care in the Global South*

## Abstract (draft, ~230 words)
Time-critical stroke reperfusion decisions in low- and middle-income settings are increasingly delegated
to clinical decision-support systems operated by non-specialist clinicians, yet these systems typically
emit a single point recommendation that hides how sensitive that recommendation is to noisy, incomplete
inputs. In a district hospital without a neurologist, a confidently-wrong recommendation is more dangerous
than an explicit "I cannot decide — refer." We present a method for **uncertainty-aware selective decision
support** that propagates heterogeneous clinical-input uncertainty — an ML-derived large-vessel-occlusion
(LVO) probability, an uncertain stroke-onset time, and inter-rater variability in ASPECTS and NIHSS —
through a hybrid **neuro-symbolic** stroke-treatment engine that couples machine-learned perception to
decision-theoretic reasoning over modified-Rankin (mRS) outcome utilities. Monte-Carlo forward sampling
yields a **recommendation-stability distribution** that drives principled **abstention** and **three-tier
human-in-the-loop routing** (autonomous triage / clinician review / specialist referral). On 223 synthetic
decision cases and a 195-point sensitivity analysis, abstention concentrates on genuinely ambiguous cases
at guideline boundaries and recovers a known **under-triage failure mode** (moderate-scale presentations
with confirmed occlusion); an ablation shows the machine-learned input drives **79% of recommendations**,
motivating uncertainty-awareness at precisely this junction. We frame deferral as a mechanism for
**accountable, equitable AI in the Global South**: where specialist oversight is scarce, a system that
recognises the limits of its own competence and routes to a human is safer than one that always answers.
We report a **methods evaluation on synthetic and trial-derived data, not clinical validation.**

## Central contribution (one sentence)
A method that propagates heterogeneous clinical-input uncertainty through a hybrid neuro-symbolic
stroke-treatment engine to produce a recommendation-stability signal that drives principled abstention and
human-in-the-loop routing — with an evaluation showing abstention concentrates on ambiguous/boundary cases
and recovers a known failure mode.

## Scope discipline
- **Headline:** the defer/abstention method (§4–6).
- **Background substrate (brief, ≤2pp):** the neuro-symbolic architecture + decision-theory engine.
- **ICH detector:** cited black-box input only (1–2 sentences) → cite AFRICAI paper OR the public GitHub
  repo / thesis / arXiv preprint. **No ICH method, training, AUROC, DA/FL/DP** (that is AFRICAI's paper).
- **IST outcome model:** used as a *validated perception component* (AUROC 0.786, beats PLAN/iScore
  p<0.001); NOT re-presented as a contribution (that content belongs to `switch2026`). Keep thin.
- **Do NOT touch:** ISLES ("segmentation" is actually weak classification, n=38); rule-based
  trajectory/follow-up (not ML).

## Section outline (12–15 pp)
1. **Introduction** (~2pp) — SA stroke-access crisis (0% alteplase audit, ~200 neurologists / 60M, no
   national telestroke network); non-specialist users + degraded/noisy inputs; the gap: point
   recommendations hide sensitivity; thesis of "responsible deferral." Contributions list.
2. **Related Work** (~1.5pp) — clinical DSS for stroke; selective prediction / learn-to-defer / abstention;
   uncertainty quantification in medical AI; decision theory in medicine; gap = uncertainty→abstention in a
   *hybrid* clinical decision system for low-resource settings.
3. **Decision-Support Substrate** (~2pp, brief) — modular neuro-symbolic architecture: ML perception
   (LVO prob, ICH flag [cited], outcome model) → decision-theoretic reasoning (expected utility over mRS,
   transfer-aware benefit). Just enough to make §4 legible.
4. **Method: Uncertainty Propagation & Selective Deferral** (~3.5pp, THE CORE) —
   - input uncertainty models: Beta LVO (method-of-moments), Gaussian onset (±5 min), discrete
     ASPECTS/NIHSS inter-rater (±1);
   - Monte-Carlo forward sampling (N=500) through the engine;
   - recommendation-stability score; benefit-CI overlap;
   - abstention rule (stability < threshold or overlapping benefit CIs);
   - three-tier routing (auto / clinician / specialist); confidence tiers.
5. **Experimental Setup** (~1pp) — 223 synthetic cases (133 decision / 60 triage / 30 transfer); 195-point
   sensitivity sweeps; metrics (stability distribution, abstention rate, boundary concentration,
   failure-mode recovery); honest note on synthetic reference standard.
6. **Results** (~2.5pp) —
   - stability distributions across case categories;
   - abstention concentrates at guideline transition points (link to sensitivity transition values);
   - recovers under-triage failure mode (RACE 2–4 + confirmed LVO);
   - ablation: ML input drives 79.1% of recommendations → why uncertainty there matters;
   - (optional) VOI / which extra test most reduces decision uncertainty.
7. **Discussion: Responsible AI, Equity & Governance** (~1.5pp) — deferral as accountability where
   specialists are absent; who bears risk; degraded-mode honesty; governance framing tied to the theme.
8. **Limitations & Future Work** (~0.75pp) — synthetic-only, no clinician review, single implementation,
   MC forward-sampling (not learned deferral policy), no device/field test; future: prospective validation,
   learned deferral cost, calibration of stability score.
9. **Conclusion** (~0.5pp).

## Asset → section map (what's already built)
- `src/stroke_engine/decision/uncertainty_propagation.py` → §4 (method) + §6 (results) — **already implemented + tested**
- `src/stroke_engine/decision/decision_theory.py` (EU/mRS, VOI, DCA, MDP) → §3 substrate + §6 optional VOI
- `src/stroke_engine/decision/engine.py`, `triage.py`, `transfer.py` → §3 substrate
- synthetic cases + sensitivity/ablation in thesis Ch.8 (`thesis/chapters/08-decision-engines.tex`) → §5–6
- IST outcome model (`experiments/ml_training/`) → §3 (validated component, thin)
- SA framing quotes (`thesis/chapters/01,04,11`) → §1, §7

## Open items (need from author)
- [ ] Status of `switch2026` (submitted/published anywhere?) → controls how much IST detail is safe
- [ ] Status of `mirasol2026` (confirmed dead/rejected?) → free to reuse system framing
- [ ] Approve title + abstract framing
