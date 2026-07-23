# Overall Independent Review — Consolidated Findings

Fan-out of 4 `reviewer` agents (2026-07-22). Findings accumulated here for synthesis. Status: **1 of 4 reviews in** (Ch1–3). Pending: Ch4–6, Ch7–9, Ch10–11+appendices. Plus offline-sim parity finding.

## Ch1–3 (received)

Overall: Ch2–3 technically solid; Ch1 well-argued; headline numbers internally consistent. All citation keys resolve. Six findings:

1. **[HIGH] Conformal-prediction contradiction.** Ch1:71 says Mondrian conformal is "implemented but not experimentally evaluated" (correct — zero conformal results in Ch6/7), but Ch11:405 says UQ "was implemented via MC Dropout, TTA, temperature scaling, and Mondrian conformal prediction" — reads as an overclaim in the conclusion. → Fix Ch11:405 to separate evaluated methods from implemented-only infrastructure. (Confirms/extends earlier V2; the Ch11:405 half was not yet fixed.)

2. **[HIGH] OMeara2024 citation likely does not support the transfer-time claims.** Ch1:9 and Ch5:177 attribute specific figures (Limpopo→Joburg 3–5 h, Eastern Cape→Cape Town >8 h, >200 km) solely to `OMeara2024`, which is a UCT MSc on onset-to-arrival at ONE Western Cape site (Mitchells Plain) — unlikely to contain inter-facility transport times. Underpins RQ2. → **Author decision / verify:** are these the author's own distance÷speed estimates (say so), or is there a real source? Do NOT silently rewrite.

3. **[MEDIUM] Pooling method inconsistency.** Ch2:152 states max-pooling as the thesis-wide patient-level aggregation convention (Ch6 follows it), but Ch7:103/129 uses mean-pooling with no justification. → Add a caveat in Ch2 §2.4.4 or a one-sentence justification in Ch7 (small lesion volume / imbalance / dataset size) cross-referencing §2.4.4.

4. **[LOW] TTA listed as a UQ method in Ch11:405** but Ch2 §2.5 never defines it as one (it's an accuracy technique in Ch6). → Remove TTA from the Ch11 UQ list, or define it as a UQ primitive in Ch2. (Same sentence as finding 1.)

5. **[LOW] SA incidence nuance.** Ch1:7 gives 75k–150k range (both underestimates); Ch4:104 uses only the 75k point estimate. → Optional one-clause reminder in Ch4.

6. **[LOW] vanZyl2021 (Western Cape study) cited for a national claim** (Ch1:9 "district hospitals rarely have CT scanners"). → Soften/scope to Western Cape or note the limitation.

## Ch4–6 (received)

Strong, well-hedged chapters; ~110 citations all resolve; no fabrications; UK spelling consistent. But concrete numeric errors:
1. **[HIGH] HERMES NNT wrong in Table 2.1** (04:55): lists NNT 2.6 for mRS 0–2, but 1/(0.46−0.265)≈5.1; body text (04:39) correctly says NNT 5 for mRS 0–2 (2.6 is the ordinal-shift result). → Fix table to 5.
2. **[HIGH] ResNet-50 AUROC 0.9729 at 06:375** matches no other value (should be 0.900 slice or 0.9779 patient); likely mislabel. → Verify + correct.
3. **[HIGH] Ensemble comparison self-contradiction (06:554):** "0.9730 marginally below single best seed (0.9704)" — 0.9730 > 0.9704 (above, not below); and "averaging cannot exceed the best individual" is an indefensible general claim. → Fix both.
4. **[HIGH] More own-results in Ch5 than F4 fixed** (05:337, 354, **380**, 407): CQ500 0.832, the 0.143 drop, and — note — the ECE 0.031→0.012 that **my F3 edit itself introduced at 05:380**. → Broader Ch5 sweep; soften F3's 05:380 to not state the number.
5. [MED] Slice count inconsistent: 113,734 (§6.5) vs 114,503 (§6.14 UQ), same 2,843 studies. → Reconcile.
6. [MED] Dataset totals don't sum: 752,803 full vs 638,069+113,734=751,803 (off by 1,000). → Fix.
7. [MED] Table 5.9 CQ500 AUROC 0.500 with zero-width CI [0.500,0.500] — implies constant output; explanation conflates below-threshold with zero-variance. → Clarify.
8. [MED] Ovadia2019 over-attributed 4× for a capacity-overfitting causal claim it doesn't make. → Decouple (author's hypothesis vs the narrower cited claim).
9. [MED] Coincidental 0.9779 (ResNet patient-level = FedAvg α=10) — re-check for copy-paste.
10. [LOW] "three-fold gap" (04:128) is actually 3.5×. [LOW] informal register 06:359. [LOW] Table 5.6 caption ambiguity. [LOW] AHA2026 cited ~12× — verify pub details before defence.
Clinical framing sound; other 7 NNTs check out.

## Ch7–9 (received)

Ch7 quantitatively self-consistent (praised); Ch9 candid about unmeasured production metrics; Ch8 weakest — long, good validity framing, but decay-math errors.
1. **[HIGH] tPA/EVT decay narrative vs formulas wrong (§8.1):** "half-life 90 min" but k_tPA=0.004 ⇒ 173 min; "40% loss/hour" but 0.004 ⇒ 21%/hr; EVT "0.46 (19 pts)" but formula B0=25. → Recompute/align.
2. **[HIGH] EVT decay constant 3 values across Ch8:** k=0.002 (standard §8.3.1), k=0.005 (transfer §8.3.5), half-life 120 min (decision theory §8.16.2); plus "1% per minute" is actually 0.5%/min (factor-2 error, twice). **Overlaps Ch10-11 #4** — confirmed cross-reviewer. → Unify vs clinical_parameters.yaml or flag deliberate divergence.
3. **[HIGH] Deployment status contradiction:** Ch8 Table 8.5 "Single-site" vs Ch9 §9.9.5 "not measured in production… local dev only." → Change to "research prototype (not deployed)."
4. [MED] Language coverage "80%" uncited & likely wrong (~60–62% per census). → Cite StatsSA, correct.
5. [MED] iScore used as a headline comparator in Ch8 without definition/citation (defined in Ch5). → Add cross-ref.
6. [MED] RACE→LVO mapping: discrete bands (§8.2.2) vs logistic regression (§8.2.7) give different values. → Clarify one vs the other.
7. [MED] 35 paired triage/decision cases (§8.9.1) relation to the 208-set unclear. → State subset-or-additional. **Overlaps case-count issue.**
8. [MED] Mismatched citations: Gal2016 (dropout paper) for clinical inter-rater variability; Kompa2021 for onset-time imprecision. → Replace with real sources.
9. [LOW] PLAN AUROC 0.87 (Ch5:431) vs 0.83 (Ch8:1028), same ref — specify endpoints. [LOW] power-analysis "Total" row all N/A. [LOW] DOAC 100%-agreement caveat should be in Table 8.2 caption.

---

# STATUS (end of autonomous session)

**DONE & committed** (4a69f71, 22fb6bf, 809753c, b3b69c6): outcome model; FedAvg CI; cross-dataset reframe; all Phase-0 verifications; temp scaling; own-results out of Ch5 (partial→more done); conformal/TTA overclaim; Ch7 reframes; Ch11 PhD trim; Ch4 wording; multiple-comparisons; S5/S10; **4 offline code bugs fixed+verified**; **full reproducibility integration** (ablations 79.1/6.1/4.3, DOAC finding, case counts 208→223, power analysis corrected, App B script+table, dataset slice sum); **T2 benefit-decay maths**; HERMES NNT; EVT threshold; ResNet 0.9729→0.900; language 80→60%; OMeara2024/Kompa2021/Gal2016/Ovadia2019 citations; SAHPRA/IMDRF; iScore/PLAN citations; AHA2026 verified real.

**REMAINING** (for author / next session):
- **RACE→LVO mapping** (§8.2.2 discrete bands vs §8.2.7 logistic): needs a code check to pick the canonical form. Config has discrete bands.
- **§8.1.3 structural**: constants fixed, but the simple-exponential description vs the actual expected-utility (EU-framework) code in engine.py — needs author's call on how to present (simplified model vs EU framework). Line 86's "0.7/0.8 age penalties" claim may also not match engine.py.
- **§6.14 slice count** 114,503 vs §6.5's 113,734 (dual-head UQ model used a different subset) — add a reconciling note.
- **Stale figures**: `ablation_recommendation_shift.pdf` shows old 64/56; no committed generating script — needs regeneration.
- **Layout pass**: 156 overfull hboxes (one 88pt), tables off-page (5.2/6.7/10.1) — mechanical polish, do LAST.
- **de-AI pass** over newly written paragraphs; **rsfs10 font** install for a clean final build; full **reference audit**; **L4** Stellenbosch repo URL (blocked on author).
- PLAN 0.87 vs 0.83 (both endpoint-labelled — left as-is, low priority).

# AUTHORITATIVE RE-RUN NUMBERS (ml-engineer, 2026-07-22) — for T1 integration

**Ablation (163 cases = 133 decision + 30 transfer; triage NOT in ablations):**
- no_ml / LVO removal: **129/163 changed = 79.1%** (agreement 0.209 [0.147,0.270], McNemar p=0.0000). Thesis says 81.1% / 120-of-148.
- no_doac: **7/163 changed = 4.3%** (agreement 0.957 [0.926,0.988], p=1.0). Thesis says "zero disagreements" — **now FALSE; this flips a stated finding.**
- no_wake_up: **10/163 changed = 6.1%** (agreement 0.939 [0.902,0.976], p=0.0736). Thesis says 3.4%.
- Full-engine rec distribution (163): bridging 82 (50.3%), evt_only 47 (28.8%), tpa_only 22 (13.5%), conservative 12 (7.4%).

**Case-set breakdown (current code):** decision **133** (thesis 123), triage **60** (✓), transfer **30** (thesis 25). **TOTAL 223** (thesis 208). Ablation subset (decision+transfer) = 163.

**RSNA dataset:** total 752,803 slices / 18,938 patients (✓). Canonical split (sums correctly): Train 526,663/13,256 + Val 111,637/2,840 + Test **114,503/2,842** = 752,803/18,938. Thesis split sums to 751,803 (off by 1,000). **Subtlety:** thesis §6.5 reports test = **113,734 slices / 2,843 patients** (matches the confusion-matrix/results the AUROCs were computed on), while §6.14 uses 114,503. Canonical split says 114,503/2,842. → needs careful reconciliation, not a blind swap (AUROCs were computed on the 113,734 set).

**Script provenance:** `experiments/decision_engine_evaluation.py` never existed (fabricated in App B). Real scripts: `run_ablations.py`, `ablation_bootstrap.py`, `run_sensitivity.py`, `sensitivity_2d.py`, `run_agreement.py` + case scenario files. **Caveat:** the ablation/agreement/sensitivity PDF figures have NO committed generating script (made ad-hoc) — reproducibility of those figures is weak.

**Code bug fixes (offline sim, VERIFIED safe — 1201 tests pass, 23 failures are pre-existing env/jinja/torch):**
- sw.js DB_VERSION 1→2 (background sync now works: server 0→1, queue drained).
- models.py FAST scale_score 1→None (clinically correct; parity with JS).
- triage.py missing-data double-count removed (confidence parity) + naive/aware datetime fix (real offline bug).
- Offline sim confirmed: (a) offline triage PASS, (b) parity 12/12, (d) IndexedDB PASS, (e) sync PASS. Still a simulation (no real device/browser).

# SYNTHESIS — cross-cutting themes (all 4 reviews + sim)

- **T1 Reproducibility [HIGH, needs re-run + author decision]:** ablation % (thesis 81.1%/120-of-148 vs code 79.1%/163), case counts (208 vs code 199), slice totals off by 1,000, slice count 113,734 vs 114,503, nonexistent script in App B. Numbers don't reproduce from current code.
- **T2 Benefit-decay math [HIGH, confirmed ×2]:** EVT k = 0.002/0.005/half-life-120; tPA 90-min vs k=0.004; "40%/hr"→21%; "1%/min"→0.5%; threshold 5% vs 10%; B0 19 vs 25. Reconcile vs clinical_parameters.yaml.
- **T3 Numeric self-contradictions [HIGH, mostly mechanical]:** HERMES NNT 2.6→5; ResNet 0.9729; ensemble "below best seed"; deployment "Single-site"; language 80%.
- **T4 Own-results in Ch5 [HIGH structural, F4 incomplete]:** 05:337/354/380/407 remain (380 = number MY F3 added). Broader sweep.
- **T5 Conformal/TTA overclaim in Ch11:405 [HIGH mechanical].**
- **T6 Citations [MIXED]:** OMeara2024 (author decision), Ovadia2019 (decouple), Gal2016/Kompa2021 (replace), AHA2026 (verify), iScore/PLAN endpoints (clarify).
- **T7 Real code bugs [HIGH for offline claim]:** background sync broken (sw v1/db v2), JS↔Python parity drift, /spoke/login 500 (env?).
- **T8 MED/LOW polish:** RACE mapping, table N/A rows, captions, DOAC caveat, etc.

## Ch10–11 + appendices (received) — SERIOUS reproducibility issues

Model cards (App C) confirmed consistent with main text (F0 held ✓); citations all resolve; Ch11 limitations section praised as honest. But major factual/reproducibility problems:

1. **[HIGH] Ablation numbers in Ch11 don't reproduce.** Reviewer ran `experiments/run_ablations.py --full` today → **163-case** set, no_ml (LVO) 79.1% (thesis: 81.1%, 120/148), no_doac 4.3% (thesis: "zero"), no_wake_up 6.1% (thesis: 3.4%). Headline ablation figures in §11.1 don't match current code. → **Author decision:** re-run against the code the thesis describes and regenerate, or pin the exact commit. Top examiner-visible risk.
2. **[HIGH] Appendix B cites a nonexistent script** `experiments/decision_engine_evaluation.py` (not in tree or git history). Actual: `run_ablations.py`, `run_sensitivity.py`, etc. → Fix filename (breaks reproducibility claim).
3. **[HIGH] Case-count inconsistency.** Ch11 §11.5.1: 208 = 123 decision + 60 triage + 25 transfer. Appendix B table sums to 208 differently. Code builder → 133/36/30 = 199. None match. → Regenerate both from one authoritative run.
4. **[HIGH] EVT decay constant stated 3 ways:** 0.005/min (Ch10 tab:clinical-config, Ch11 §11.4.2); half-life 90 min ⇒ ~0.0077/min (App A:47); k=0.002 (Ch11 §11.5.12). → Pick one (match clinical_parameters.yaml), fix others.
5. **[HIGH] Min EVT benefit threshold:** App A:48 says 5%; Ch11 uses 0.10 (10%) and the 45-min transition only works with 0.10. → Fix App A to 10% (verify vs yaml).
6. **[MED] App B "ten scenario categories" but table lists nine.**
7. **[MED] SAHPRA (Class A–D) vs IMDRF (Category I–IV) conflation** (Ch10 §10.6.4 vs §10.10 "Category III"). → State the mapping or separate the schemes.
8. **[MED] Max transfer time 240 min (App A:49) vs Ch11 §11.3.2 "480 minutes" discussion** unreconciled. → Note 480 is outside the calibrated model.
9. **[LOW] "six engines" but §10.7 lists only 3 engine files** — add "e.g.".

## Offline sim — FINAL report (real bugs found)

Ran real production files (`triage-engine.js`, `db.js`, `sw.js`) in Node.js with mocks + `fake-indexeddb` against a real FastAPI dev server. **Simulation, NOT real browser/device.** Test harness at `tests/e2e/offline_simulation/` (untracked). Agent also created a `.venv` (none existed) and installed deps.

Measured: (a) client-side triage offline **PASS** (0 network calls, sub-ms in Node — not a phone); (b) JS↔Python parity **FAIL 10/12**; (c) SW offline shell **PARTIAL**; (d) IndexedDB persistence **PASS**; (e) background sync on reconnect **FAIL**.

Three real defects (agent did NOT fix — reported only):
- **[HIGH — real bug] Background sync broken in production.** `sw.js` `openDB()` hardcodes `indexedDB.open('StrokeTriageDB', 1)` but `db.js` uses `DB_VERSION = 2` (confirmed). Opening with a lower version throws `VersionError` every time → queued offline cases never sync. Directly undercuts the thesis's offline-capability claim.
- **[MED — real bug] JS/Python triage parity drift (2/12 cases):** `fast_positive` scale_score JS null vs Python 1 (`triage-engine.js` bestLvoScore vs models.py:706); `minimal_no_data` confidence JS 0.25 vs Python 0.22 (missing-data double-count guard present in JS, maybe not Python). Downstream urgency/destination matched in both.
- **[LOW — likely env-specific] `/spoke/login` 500** (jinja2 template-cache TypeError) breaks app-shell precache; seen with freshly-resolved starlette 1.3.1 + jinja2 3.1.6 in the agent's new venv (no lockfile) — may NOT reproduce in the user's real env. Needs confirmation.

Limitations: no real browser/SW runtime/device/aeroplane-mode/3G/battery; fake-indexeddb is in-memory (not true disk persistence); parity on 12 cases not exhaustive.

**Thesis implication:** the background-sync bug means "offline triage with background sync" is currently NOT functional in production — the Ch11 offline write-up must reflect this honestly (architecture present, but sync has a version-mismatch defect), OR the bug is fixed first.
