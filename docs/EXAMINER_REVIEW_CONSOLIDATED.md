# Consolidated Examiner Review — Action Document

**Generated**: 2026-05-19 (session 39)
**Sources**: Claude Opus 4.7 (claude.ai) + ChatGPT Pro o3 (chatgpt.com)
**Verdict**: Both recommend **Pass with Major Corrections**
**Input**: Full compiled thesis PDF (320 pages, all 11 chapters)

---

## How to Use This Document

Each issue has a status field. Work through them in priority order across sessions:
- `[ ]` = not started
- `[~]` = in progress
- `[x]` = fixed
- `[?]` = needs verification (may be hallucinated by reviewer model)
- `[—]` = won't fix (with rationale)

---

## Priority A — Credibility Killers (fix immediately)

These are errors that would cause an examiner to question the reliability of the entire document.

### A1. §11.6 contradicts Chapter 7 — "absence of ischaemic detection module"
- [x] **Location**: §11.6 (Summary paragraph, p.249)
- **Issue**: States "the absence of an ischaemic stroke detection module, which constitutes the majority stroke subtype in South Africa, are the two most important limitations" — but Chapter 7 IS that module, and Contribution 10 in §11.7 claims it.
- **Both reviewers flagged this.**
- **Fix**: Rewrite to say the ischaemic pipeline exists but has moderate AUROC (0.811) with a very wide CI [0.632, 0.949] on only 38 patients, limiting its clinical applicability. The two real headline limitations are (a) the 0.143 domain-shift gap on ICH, and (b) the absence of any clinical validation.

### A2. Fabricated number: "86.7%" triage accuracy
- [x] **Location**: §11.5.10
- **Issue**: Refers to "the measured triage accuracy (86.7%)" — this number appears nowhere else. §8.10.2 and §11.1 both report 60% (21/35).
- **Both reviewers flagged this.**
- **Fix**: Replace "(86.7%)" with "(60%)" or "(sensitivity 0.75, specificity 0.47)".

### A3. Eleven placeholder figures in Ch9 and Ch10
- [ ] **Location**: Figs 9.2–9.8, 10.2–10.5
- **Issue**: All read "Placeholder — To be replaced with actual screenshot." Body text references them as if they exist.
- **Both reviewers flagged this.**
- **Fix**: Either capture screenshots (blocked on Supabase being paused) or remove figures + associated paragraphs. A thesis cannot be submitted with blank figures.
- **Blocker**: Supabase paused. Options: (a) resume Supabase, (b) run app with SQLite fallback and capture, (c) remove figures.

---

## Priority B — Major Issues (must fix before submission)

### B1. Abstract suppresses ResNet-50's better CQ500 performance
- [x] **Location**: Abstract (pp. ii-iii)
- **Issue**: Reports DenseNet-121 CQ500 AUROC 0.832 as headline result. Doesn't mention ResNet-50 achieved 0.856 despite lower RSNA performance. This is the thesis's central counter-intuitive ML finding and the abstract hides it.
- **Claude flagged this as M2.**
- **Fix**: Add sentence acknowledging the inversion. E.g.: "ResNet-50 achieved the highest external AUROC (0.856) despite the lowest in-distribution performance (0.900), consistent with observations that higher-capacity models may overfit to scanner-specific characteristics."

### B2. FL "99.7% of centralised" — arithmetic is wrong
- [x] **Location**: Abstract, §6.10.5, §11.6
- **Issue**: FedAvg α=0.5 achieved 0.9776; centralised is 0.975. That's +0.3 pp, not -0.3 pp. The "preserved 99.7% of centralised performance" framing implies degradation that didn't happen.
- **Claude flagged this as M5.**
- **Fix**: Clarify which baseline (slice-level 0.975 or patient-level?). Report Δ with correct sign. If FedAvg matched or exceeded centralised, say so.

### B3. Conformal prediction claimed but no results delivered
- [x] **Location**: §1.6 Contribution 7, §2.5.4, §6.8
- **Issue**: "Mondrian conformal prediction" is listed as a contribution but no coverage tables, set-size distributions, class-conditional coverage, or abstention thresholds are reported in the results.
- **GPT flagged this as #3. Claude did not flag (may have missed it).**
- **Verification needed**: Check §6.8 — does it actually contain conformal results? The code exists in `src/stroke_engine/ml/uncertainty.py`. If results are there, GPT hallucinated. If not, must either add results or soften the contribution claim.
- **Fix (if results missing)**: Either (a) run conformal prediction on saved predictions and add a subsection to §6.8, or (b) reword Contribution 7 to "implemented and characterised MC-Dropout ensembles and selective prediction; Mondrian conformal prediction infrastructure is implemented but not experimentally evaluated in this thesis."

### B4. DP-SGD, Top-k compression, secure aggregation listed as contributions but not evaluated
- [x] **Location**: §1.6 Contribution 8
- **Issue**: Contribution 8 claims "Opacus-backed differentially private SGD, Top-k gradient compression with error feedback, and pairwise-masking secure aggregation." Only FedAvg/FedProx/FedBN aggregation was evaluated. DP ran with noise=0.0 only. Compression and SA were implemented but never tested.
- **GPT flagged this as #3.**
- **Fix**: Reword Contribution 8: "A federated-learning implementation (FedAvg, FedProx, FedBN) evaluated under synthetic hospital partitions with Dirichlet non-IID allocation. The infrastructure additionally supports Opacus-backed DP-SGD, Top-k gradient compression, and pairwise-masking secure aggregation; these mechanisms are implemented and unit-tested but not experimentally evaluated in this thesis."

### B5. CORAL "+1.0 pp" has no CI — could be noise on n=322
- [x] **Location**: §6.9, Abstract, §11
- **Issue**: Single-run result on 322 studies. No bootstrap CI reported. The improvement is within plausible noise.
- **Claude flagged this as M11.**
- **Fix**: Either (a) add bootstrap CIs to Table 6.12 (can recompute from saved predictions), or (b) reframe everywhere as "directionally positive but not statistically distinguishable from baseline at this sample size."

### B6. Slice-level vs study-level comparison confounds domain-shift measurement
- [x] **Location**: §6.2.6, Tables 6.4-6.6, §11
- **Issue**: RSNA AUROC is slice-level (752K slices). CQ500 AUROC is study-level (322 studies, max-pooled). Comparing 0.975 (slice) to 0.832 (study) and calling it "0.143 domain shift" confounds aggregation level with actual domain shift. Study-level max-pooling generally inflates AUROC.
- **GPT flagged this as #2.**
- **Fix**: Either (a) compute RSNA patient-level AUROC for a matched comparison, (b) compute CQ500 slice-level AUROC for a matched comparison, or (c) keep current table but clearly label as "mixed-level exploratory comparison" and not use for domain-shift inference claims. Add note: "The magnitude of the observed drop reflects both domain shift and a change in evaluation granularity."

### B7. "Lower bound" for South African domain shift is unjustified
- [x] **Location**: §11.8.5, §6.11
- **Issue**: "A lower bound on expected performance degradation when applied to South African CT data" — but the SA shift could be smaller or larger than US→India. "Lower bound" implies SA shift is guaranteed to be worse, which is unsupported.
- **Claude flagged this as M9.**
- **Fix**: Replace "lower bound" with "proxy estimate" or "single-corpus reference value" throughout.

### B8. RQ4 answer drops FAST from the three-way comparison
- [x] **Location**: §11.8.4 vs §1.4 RQ4
- **Issue**: RQ4 asks about "LAMS, RACE, FAST" but the answer only discusses RACE and LAMS.
- **Claude flagged this as M7.**
- **Fix**: Add paragraph to §11.8.4 explaining that FAST was implemented as a screening fallback only (binary stroke/no-stroke) and was not included in the triage-disposition comparison because it does not produce an LVO probability or severity score.

### B9. "Five" vs "six" decision engines — inconsistent count
- [x] **Location**: Abstract vs Ch8 opening vs Ch10
- **Issue**: Abstract says "five clinical decision engines." Ch8 describes six (Standard, Triage, Transfer, Screening, Follow-up, CHW). Ch10 says five.
- **Both reviewers flagged this.**
- **Fix**: Decide whether CHW screening is engine #6 or a mode of the Screening engine. Use one number consistently everywhere.

### B10. Offline PWA "demonstrated" overstates the evidence
- [x] **Location**: Abstract, §1.6 Contribution 3
- **Issue**: Claims PWA is "demonstrated to produce dispositions consistent with the full-input engine" — true at logic-parity level via Node.js tests, but implies on-device demonstration which was never done.
- **Both reviewers flagged this.**
- **Fix**: "Logic parity verified by automated parity test suite; on-device offline operation on representative hardware not yet tested."

### B11. SAHPRA regulatory classification is wrong
- [x] **Location**: §9.8.4, §10.10.1
- **Issue**: Uses "Class IIa" which is EU MDR terminology. SAHPRA uses Class A-D (per SAHPGL-MD-04 Version 5, Feb 2025).
- **GPT flagged this as #8.**
- **Fix**: Replace with correct SAHPRA class (likely Class C for clinical decision support software). Add mapping table: SAHPRA class, IMDRF SaMD category, FDA CDS status.

### B12. Transfer threshold (45 min) needs explicit caveats
- [x] **Location**: §8.3, §8.16, §11.2-11.4
- **Issue**: Multiple benefit formulations (NNT-based, decay-constant, expected utility) are not reconciled. The 45-min threshold is consequential but based on a simplified model.
- **GPT flagged this as #4.**
- **Fix**: Add sentence: "This threshold is model-consistent under the stated assumptions (Hong and Saver 2009 utilities, Emberson 2014 decay, HERMES estimates); it is not a clinically validated operational threshold and would require prospective confirmation."

---

## Priority C — Medium Issues (should fix, not blocking)

### C1. "Clinical validation tests" terminology
- [x] **Location**: §8.7-8.11, test file names
- **Issue**: Uses "clinical validation" for synthetic case testing against own engine logic. This is "guideline-logic verification," not clinical validation.
- **Fix**: Rename to "guideline-logic verification tests" or "clinical-rule tests" in thesis text.

### C2. Module/endpoint counts inconsistent
- [x] **Location**: Ch9 vs Ch10
- **Issue**: "67 modules and 38 endpoints" vs "57 Python modules and 54 endpoints."
- **Fix**: Run actual counts (`find . -name "*.py" | wc -l`, count FastAPI routes) and use one number everywhere.

### C3. FedBN divergence presented as finding but is untested hypothesis
- [x] **Location**: §6.10.4
- **Issue**: Mechanistic explanation given ("client BN running means encode prevalence...") but no diagnostic check performed (no BN stat inspection, no ablation).
- **Fix**: Add "We hypothesise that..." or "A plausible explanation is..." framing.

### C4. Bridging therapy SICH penalty acknowledged only in §11, not §8
- [x] **Location**: §8.7, §8.8 vs §11.2.2
- **Issue**: The compound SICH risk penalty (weight 0.5) that suppresses bridging recommendations is only acknowledged retrospectively in §11.
- **Fix**: Add one sentence in §8.8 (ablation section) noting this as a known model artefact.

### C5. Cost figures (R30k tPA, R150k EVT) unsourced
- [x] **Location**: §8.16.5 — already cited (UPFS tariffs + Maredza2015)
- **Issue**: Specific ZAR amounts cited but no source given for the tariffs.
- **Fix**: Either cite a source (SA National Health Reference Price List, or state "estimated from...") or label as "illustrative estimates."

### C6. "Clinically appropriate bias toward over-triage"
- [x] **Location**: §11.4.1
- **Issue**: The 10:4 over-triage ratio is an artefact of the synthetic case mix, not evidence of clinical appropriateness.
- **Fix**: "Conservative over-triage bias relative to the full engine on synthetic cases" — acknowledge it reflects case construction, not clinical evaluation.

### C7. TTA +0.0019 reported as standalone improvement
- [x] **Location**: §6.2.3
- **Issue**: Improvement is within bootstrap CI of single-pass result. Should not be reported as a meaningful gain.
- **Fix**: Add "(within the bootstrap CI of single-pass inference)" or remove the number.

### C8. ISLES patient-level CI [0.632, 0.949] — abstract should include it
- [x] **Location**: Abstract, §11.7 Contribution 10
- **Issue**: Reports point estimate 0.811 without the CI. Given CI nearly reaches chance, point estimate alone is uninformative.
- **Fix**: Quote as "0.811 [0.632, 0.949] on 38 test patients" in abstract.

### C9. "Performance ceiling" framing for ISLES Dice comparison
- [x] **Location**: §7.4.2
- **Issue**: "Dice scores provide an upper bound on the information extractable" — Dice and AUROC are not comparable this way.
- **Fix**: Soften to "provide context for the difficulty of the dataset."

### C10. Kaggle stroke-risk screening dataset — unknown provenance
- [x] **Location**: §8.4.2
- **Issue**: Dataset has unknown provenance, no time horizon, only 249 stroke events. Should not be framed as clinically meaningful.
- **Fix**: Frame as "software integration demonstration" or "exploratory ML baseline." Consider moving to appendix.

---

## Priority D — Minor Issues (polish pass)

### D1. Abbreviations used before definition
- [x] Added DAWN, DEFUSE, IMDRF, NINDS to abbreviations list. All others already present. First body-text uses define DIDO inline.

### D2. "Engine" terminology ambiguous
- [—] Won't fix: in context, "the decision engine" always refers to the standard engine when discussing ablation/sensitivity results, and "the system" or "decision engines" (plural) when referring to the whole stack. Adding qualifiers everywhere would reduce readability.

### D3. tPA/alteplase/rt-PA/thrombolysis naming inconsistency
- [—] Won't fix: already handled correctly. Ch4 defines "alteplase (recombinant tissue plasminogen activator, rt-PA)" at first mention. "tPA" used as shorthand in engine logic chapters. "alteplase" used when discussing the drug specifically. "rt-PA" only in NINDS trial context. This follows medical writing convention.

### D4. Section topic sentences are formulaic
- [—] Won't fix: chapter-opening road-map paragraphs are appropriate for thesis navigation. Interior sections don't have this pattern.

### D5. Passive voice obscuring responsibility
- [—] Won't fix: instances found are in limitations sections acknowledging what was NOT done — passive is appropriate there. First-person active voice used throughout for positive claims.

### D6. Figure captions
- [x] Fig 7.3: caption says "Distribution of predicted probabilities" — matches actual content (score distributions). No fix needed.
- [x] Fig 7.6: caption and text both say "Grad-CAM" consistently. No "GradCAM++" found anywhere. Examiner likely read an older version.
- [ ] Figs 6.9, 6.10: too dense, consider enlarging (requires re-rendering).

### D7. Contribution wording: distinguish artefacts from empirical contributions
- [x] §1.6: Added [Artefact], [Empirical study], [Methodology] labels to each contribution.

### D8. "Validated" terminology audit
- [x] "Validated with 71 unit tests" (§8.15.5) conflates test-suite verification with clinical validation. → "verified by..."

### D9. Code/data availability: add immutable identifiers
- [x] Added tagged release note (v1.0-submission) and dataset licence statements to §1.8.

### D10. Dataset licence statement
- [x] Added licence statements for all four datasets in §1.8.2.

### D11. DeLong table should include ML-vs-ML comparisons
- [x] Table already includes ML-vs-LR p-values (RF 0.524, XGBoost 0.889, SVM 0.007). Fixed text that incorrectly stated "not statistically significant (p>0.05)" — SVM vs LR is p=0.007.

### D12. Cover page: "[Working Title]" and "Draft / April 2026"
- [x] Already correct: actual title + "December 2026".

### D13. Abstract needs one sentence on prototype status
- [x] Added to abstract.

---

## Priority E — Verification Needed (may be hallucinated)

These issues were raised by the GPT review but may reflect misreading of the PDF. Verify before acting.

### E1. "Figure 6.5 shows ResNet-50 as 0.973 but text says 0.900"
- [?] Needs PDF compilation to verify. LaTeX figure numbering may differ from what examiner read. ResNet-50 RSNA=0.900 (any-ICH binary) but 0.973 is not used for ResNet anywhere. Likely examiner misread a different model's result in the figure.

### E2. "Table 6.1 confusion matrix counts sum to 5,000 not 113,734"
- [x] Fixed: caption now states "5,000-slice stratified subsample" with explanation.

### E3. "60/20/20 vs 70/15/15 split inconsistency"
- [x] Fixed: Ch1 corrected from 60/20/20 to 70/15/15 (Ch6 is authoritative — matches test set size of 2,843 patients).

### E4. "Logistic Regression 0.837 in table vs 0.844 in Figure 8.1"
- [x] Verified: LR is consistently 0.837 in text, table, and caption. Fig 8.1 in LaTeX is the ablation bar chart, not screening ROC. Examiner confused PDF figure numbering. No fix needed.

### E5. "Figure 7.3 caption doesn't match content"
- [x] Verified: Fig 7.3 caption says "Distribution of predicted probabilities for ischaemic and normal slices" — matches the `isles_distribution.pdf` file. No fix needed.

### E6. Temperature scaling — "applied when ECE > 0.05" vs "not performed for Kaggle validation"
- [x] Verified: Ch2 states the general principle ("applied when ECE > 0.05"). Ch5 explicitly says "Temperature scaling on the CQ500 validation set is identified as future work... the current evaluation reports uncalibrated model outputs." Consistent: rule applies in general, was not applied here because it's future work.

---

## Positive Feedback (examiner appreciates these — preserve them)

Both reviewers explicitly praised:
1. **Limitations section (§11.5)** — "unusually thorough and honest" / "one of the most honest I have read"
2. **No AI-generation tells** — "reads as careful human technical writing" / "very few canonical AI patterns"
3. **Failed approaches section (§7.3)** — "unusually honest and useful"
4. **Engineering scope** — "well above what one typically sees at MSc level"
5. **Design rationale (§8.13)** — "the kind of design-justification an MSc thesis should contain"
6. **South African framing** — "clearly explains why commercial AI workflows don't fit the public-sector problem"
7. **Eligibility threshold table (Table 8.1)** — "exactly the kind of audit-trail summary an examiner appreciates"
8. **"Research only" disclaimers** — properly repeated throughout

---

## Potential Viva Questions (from both reviewers)

1. Of the nine contributions, which two are the strongest *empirical* contributions vs engineering deliverables — and why?
2. If you had to choose DenseNet-121 or ResNet-50 for a South African pilot, would you prioritise RSNA performance, CQ500 external performance, calibration, or computational footprint?
3. Your CORAL +1.0 pp on n=322 with no CIs — what evidence do you have this is real rather than noise?
4. Which single component is the primary MSc contribution: the platform, the ICH model/domain-shift study, or the decision-engine framework?
5. What conclusion would change if a South African CT validation set showed ICH AUROC below 0.75?
6. You selected the epoch-1 ISLES checkpoint via early stopping on 37 patients. What assurance do you have this wasn't a lucky draw?
7. Construct a case where DOAC logic alone changes the recommendation. If you can't, what does the DOAC ablation tell us?
8. What is the minimum physical-device test that would convince you the offline PWA is reliable enough for a pilot?
9. The risk table rates incorrect ML prediction as "Medium severity" but ablation shows LVO drives 81% of recommendations. Reconcile these.
10. What is the closest existing system to your platform, and exactly what does your system do that it does not?
11. Why MC Dropout rather than deep ensembles for the primary uncertainty estimate, given you also ran a 4-seed ensemble?
12. Why retain ResNet-50 for ISLES rather than a smaller architecture or self-supervised pretraining given the severe overfitting?
13. The 2026 AHA/ASA guideline was published 11 months before submission. Why implement 2019 as primary?
14. Which AHA/ASA 2026 recommendations did you deliberately not encode, and why?

---

## Session Tracking

| Session | Items Fixed | Notes |
|---|---|---|
| 39 | — | Document created |
| 40 | — | Supervisor PDF annotations extracted; dual-model examiner review |
| 41 | A1-A2, B1-B12, C1-C10, D1,D6-D13, E2-E6 | 37 fixed, 4 won't-fix (D2-D5), 2 remain (A3 blocked, D6 figs dense) |
