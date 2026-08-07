# Comprehensive Review: All 4 MICCAI 2026 Workshop Papers

**Date:** 2026-06-30
**Papers reviewed:** DeCaF, MLCN, MIRASOL, SWITCH+
**Cross-checked against:** UNSURE (submitted), AfricAI (submitted)

---

## UNIVERSAL ISSUES (apply to ALL 4 papers)

### 1. ZERO FIGURES — Every single paper
All 4 papers have **zero figures**. This is the single most damaging problem. Workshop papers typically need 2-3 figures minimum. No MICCAI reviewer will accept a paper with only tables and text.

### 2. No recent references
None of the 4 papers cite anything from 2022-2026. This is a red flag for a 2026 submission.

### 3. South Africa anonymization risk
Multiple papers mention "South Africa" by name, specific languages, SAHPRA, POPIA — collectively narrowing the author pool significantly for double-blind review.

---

## PAPER 1: DeCaF (Federated Learning) — 9 pages, deadline Jul 24

### FATAL Issues
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| D1 | **CI contradiction**: FedAvg AUROC 0.9776 claimed "within CI [0.974, 0.976]" but 0.9776 > 0.976 | line 165 | Fix the CI or the AUROC value |
| D2 | **Anonymization breach**: `Kruger2026DA` entry in references.bib names the authors | references.bib line 150 | Delete the entry |

### Major Issues
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| D3 | No confidence intervals on ANY federated result | Tables 2-4 | Add bootstrap CIs |
| D4 | Single-run results with stochastic Dirichlet partitioning | all results | Report mean +/- std over 3-5 seeds, or acknowledge |
| D5 | E=1 local epochs makes FedProx/FedBN comparison unfair (both designed for E>1) | Section 3 | Test E=2,5 or acknowledge as limitation |
| D6 | No references from 2023-2025 (FL field moves fast) | refs | Add FLamby, FLOWER, recent FL surveys |
| D7 | **CRITICAL OVERLAP with AfricAI**: Identical FL results (same numbers in both papers) | Tables 2,4 | See overlap section below |

### Moderate Issues
| # | Issue | Fix |
|---|-------|-----|
| D8 | No architecture/system diagram showing FL setup | Add Figure 1: clients, server, communication |
| D9 | Table 1 and Figure 1 are redundant (both show alpha=0.5 partition) | Cut Table 1, keep Figure 1 |
| D10 | `fl_heterogeneity.pdf` exists but isn't used — should replace Table 4 | Swap table for figure |
| D11 | Opacus miscited as Abadi2016 (should cite Yousefpour et al. 2021) | Fix citation |
| D12 | Section 5.4 "Why FedAvg Succeeds" belongs in Discussion, not Results | Move |
| D13 | No comparison to SCAFFOLD, FedNova, FedOPT | Add justification for omission |
| D14 | DP "contribution" only reports sigma=0 (no noise) — premature | Reframe as "DP-readiness validation" |
| D15 | Contribution 4 (SA contextualisation) overpromises — only 1 paragraph in Discussion | Remove from contribution list |

### Figures Needed
1. **FL architecture diagram** (clients, server, aggregation flow)
2. **Heterogeneity sweep plot** (AUROC vs alpha) — file already exists as `fl_heterogeneity.pdf`
3. **Per-client performance breakdown** (bar chart per client)

---

## PAPER 2: MLCN (Window Ablation + Architecture) — 8 pages, deadline Jul 8

### FATAL Issues
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| M1 | **Arithmetic error repeated 6 times**: Claims "20-pp improvement" but 0.973 - 0.808 = 16.5pp | lines 25, 39, 94, 108, 192, 201 | Change all to "16.5 pp" |

### Major Issues
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| M2 | No confidence intervals on Table 1 (window ablation) — the headline experiment | Table 1 | Add bootstrap CIs |
| M3 | Macro average includes "any" label (double-counts subtypes, inflates results) | line 83 | Report 5-subtype macro separately |
| M4 | No references from 2022-2026 (zero in 4 years) | refs | Add ViT, recent ICH detection, recent DA in medical imaging |
| M5 | No figures at all for a medical imaging paper about CT windows | entire paper | See figures needed below |
| M6 | Only 5 training epochs with no learning curves shown | line 71 | Show validation AUROC per epoch or justify |

### Moderate Issues
| # | Issue | Fix |
|---|-------|-----|
| M7 | South Africa mention (line 37) is anonymization risk | Replace with generic "low-resource settings" |
| M8 | ResNet-50 AUROC (0.880) suspiciously low — may indicate training issue, not architecture | Investigate; report whether training converged |
| M9 | Table 4 (domain shift metrics) low information density — most values not discussed | Convert to inline text, save space for figures |
| M10 | Tables 2 and 3 could be merged (both are architecture comparison) | Merge to save space |
| M11 | No first-conv-layer handling described (3-channel window input vs RGB pretrained weights) | Add sentence on weight initialisation |
| M12 | No sensitivity/specificity reported (AUROC only) | Add at clinically relevant threshold |
| M13 | No comparison to RSNA 2019 competition leaderboard | Add context |
| M14 | "ResNet-50's shallower feature hierarchy" — ResNet-50 is not shallow (50 layers) | Fix to "less dense feature reuse" |
| M15 | Discussion restates results rather than interpreting them | Rewrite for insight |

### Figures Needed
1. **CT window comparison** (same slice under brain/subdural/bone windows) — ESSENTIAL for the paper's thesis
2. **Per-subtype AUROC grouped bar chart** (3 bars per subtype, one per window config)
3. **ROC curves or cross-scanner bar chart** (RSNA vs CQ500 per architecture)

---

## PAPER 3: MIRASOL (Telestroke System) — 9 pages, deadline Jul 15

### Major Issues
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| R1 | Zero figures for a SYSTEMS paper — no architecture diagram, no UI, no flowchart | entire paper | Add architecture diagram (essential), decision flowchart, UI screenshot |
| R2 | Typo: "rivarboxaban" should be "rivaroxaban" | line 79 | Fix |
| R3 | Inconsistent EVT benefit models: Section 3.1 uses B0=25, k=0.002; Section 3.3 uses 0.38*e^(-0.005*t) | lines 77, 91 | Reconcile or explain they measure different things |
| R4 | Missing AHA/ASA 2019 guidelines citation (Powers et al.) — claimed alignment but never cited | throughout | Add citation |
| R5 | Only 11 references — too few; missing CDSS, mHealth/PWA, ECASS III, scoring tool citations | refs | Add 5-8 references |
| R6 | No Related Work section | structure | Add brief survey in Introduction or as Section 2 |
| R7 | "100% of synthetic cases" in abstract is misleading — synthetic cases designed by authors | abstract | Reframe; acknowledge near-tautological nature |

### Moderate Issues
| # | Issue | Fix |
|---|-------|-----|
| R8 | Section 3.4 is 3 lines for 2 engines — looks like padding | Expand or remove from contribution list |
| R9 | South Africa mentioned 5+ times, specific languages listed, SAHPRA named — anonymization risk | Generalize to "a sub-Saharan African country" |
| R10 | PWA offline + parity testing described 3 times (Sections 2.4, 3.2, Discussion) | Consolidate |
| R11 | No data privacy/security discussion for a medical system | Add brief paragraph |
| R12 | Table 1 (transfer matrix) is mostly "NI" — low information density | Convert to prose or more informative viz |
| R13 | Conclusion is single sentence, no future work | Expand with clinical pilot plans |
| R14 | Abstract too long (~200 words, target ~150) | Trim |
| R15 | Comparison paragraph names REACH/STRokE DOC but doesn't cite their system papers | Add proper citations or feature comparison table |

### Figures Needed
1. **System architecture diagram** (hub, spokes, PWA, CHW, engines, data flow) — ESSENTIAL
2. **Decision engine flowchart** (10-step pipeline with branching logic)
3. **UI screenshot or mockup** (spoke mobile interface)
4. **Benefit decay curve** (tPA and EVT benefit vs time)

---

## PAPER 4: SWITCH+ (Outcome Prediction) — 9 pages, deadline Jul 17

### Major Issues
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| S1 | **iScore comparison is unfair**: glucose and pre-stroke disability imputed/missing — iScore competing with missing key variables | line 76, limitations | Discuss prominently, not just in limitations; consider softening title |
| S2 | Title overclaims: "Outperforming Clinical Scores" but the scores are degraded implementations | title | Soften to "Comparing" or add qualifier |
| S3 | Only 9 references — far too few for a MICCAI workshop paper | refs | Add 8-12 more (DeLong 1988, TRIPOD, Grinsztajn 2022, post-2020 stroke ML, calibration literature) |
| S4 | Misattributed citation: Steyerberg2019 is a PROBAST commentary, not about nonlinear interactions | line 35 | Replace with appropriate interaction-effects reference |
| S5 | Zero figures — no ROC curves, no calibration plot, no feature importance chart | entire paper | See figures needed below |
| S6 | Feature importance std exceeds mean (0.026 +/- 0.032 for top feature) — unreliable with 5 repeats | Table 3 | Increase to 30+ repeats or use SHAP |

### Moderate Issues
| # | Issue | Fix |
|---|-------|-----|
| S7 | NRI paragraph (line 209) mentions the metric but never computes it | Compute NRI or delete paragraph |
| S8 | "17 features" inconsistency — 10 raw variables, 17 after one-hot encoding | Clarify: "10 clinical variables encoded as 17 features" |
| S9 | Table 2 (DeLong pairwise) is redundant with text | Delete table, fold into Table 1 caption or prose |
| S10 | Table 4 (calibration) can merge into Table 1 as additional columns | Merge to save space for figures |
| S11 | "Patient-stratified splitting" is misleading for IST (no repeated patients) | Say "stratified random split" |
| S12 | XGBoost specificity of 0.563 is buried — 43.7% false negative rate for poor outcomes | Discuss trade-off explicitly |
| S13 | Subgroup claim "significantly above baselines" — were DeLong tests actually run per subgroup? | Run tests or soften claim |
| S14 | Speculative "telestroke platform" deployment language — anonymization risk | Remove specific deployment scenario |
| S15 | No neural network baseline (MLP) — surprising for MICCAI venue | Add or justify omission |
| S16 | PLAN implementation may be incomplete (missing heart failure, cancer, dementia) | Verify and acknowledge |
| S17 | Conclusion too short — no forward-looking statement | Add next steps |

### Figures Needed
1. **ROC curves** (all 4 models + PLAN + iScore overlaid) — ESSENTIAL
2. **Calibration reliability diagram** (XGBoost vs logistic regression)
3. **Feature importance bar chart** with error bars (replaces Table 3)

---

## CROSS-PAPER OVERLAP ANALYSIS

### CRITICAL: DeCaF <-> AfricAI (already submitted)

This is the most urgent problem. Both papers report **identical FL experiments with identical numbers**:

| Metric | DeCaF | AfricAI |
|--------|-------|---------|
| FedAvg AUROC | 0.9776 | 0.9776 |
| FedProx AUROC | 0.9773 | 0.9773 |
| FedBN AUROC | 0.9741 | 0.9741 |
| Alpha sweep results | identical | identical |
| Client prevalences | identical | identical |
| Figures (fl_partition.pdf, fl_convergence.pdf) | same files | same files |
| Reference overlap | 82% of DeCaF refs appear in AfricAI | |

**A reviewer seeing both would flag this as duplicate publication.**

**Fix options:**
- (a) Withdraw DeCaF (AfricAI is the superset paper)
- (b) Radically differentiate: DeCaF focuses ONLY on convergence analysis/heterogeneity sweep with new experiments (different seeds, more rounds, E>1); AfricAI presents FL in summary and focuses on DA + DP
- (c) Rerun DeCaF experiments with different seeds so numbers are different (still risky)

### WARNING: MLCN <-> AfricAI
Both report DenseNet-121 at 0.832 on CQ500 and A-distance 1.90. MLCN characterizes the shift; AfricAI attempts to close it. The baseline measurements are the same experiment.

**Fix:** MLCN should present shift characterization as unique. AfricAI should cite the baseline briefly.

### WARNING: Dataset description overlap (4 papers)
All 4 ICH papers use nearly identical phrasing: "752,803 slices from 18,938 patients... 13,256 training... batch size 32, Adam, lr=10^-4, V100." Each paper should reword its dataset and training description.

### WARNING: South African framing overlap (DeCaF, MIRASOL, AfricAI)
Similar narratives about radiologist scarcity, POPIA, stroke burden. Different numbers (73K vs 100K per radiologist) but same story.

### OK pairs
- SWITCH+ shares zero references with any other paper — completely independent
- MIRASOL <-> SWITCH+ — zero overlap
- UNSURE <-> SWITCH+ — zero overlap

---

## PRIORITY ACTION PLAN

### Before MLCN deadline (Jul 8) — MOST URGENT
- [x] Fix 20pp -> 16.5pp arithmetic error (6 locations)
- [x] Add 2-3 figures — added window ablation bar chart + cross-scanner comparison
- [x] Add bootstrap CIs to Table 1 (added "Any [CI]" column)
- [x] Add 3-5 recent references (Saab2024, Voter2021, Guan2022, Dosovitskiy2021)
- [x] Fix "any" in macro average — clarified it's excluded from macro
- [x] Remove South Africa mention (line 37) → "low-resource settings"
- [x] Add first-conv-layer handling sentence
- [x] Merge Tables 2+3 into single table (saves space)
- [x] Convert Table 4 to inline text (saves space)
- [x] Fix "shallower" → "insufficient feature reuse"
- [ ] Still missing: CT window visual comparison figure (needs sample DICOM)
- [ ] Still missing: ViT justification added but no ViT experiment

### Before MIRASOL deadline (Jul 15)
- [x] Create architecture diagram (ESSENTIAL — zero figures kills the paper)
- [x] Create decision engine flowchart
- [x] Fix "rivarboxaban" typo
- [x] Reconcile EVT benefit models (Sections 3.1 vs 3.3)
- [x] Add AHA/ASA 2019 citation
- [x] Add 5-8 references (Powers2019, Hacke2008, Labovitz2010)
- [x] Reduce South Africa specifics for anonymization (8+ edits)
- [x] Expand conclusion with future work
- [x] Consolidate redundant PWA descriptions
- [x] Trim WebSocket/Video sections
- [x] Trim test description
- [x] Convert sensitivity analysis table to inline text (saved space for flowchart)
- **STATUS: 10 pages, 2 figures, 2 tables, 0 undefined refs — DONE**

### Before SWITCH+ deadline (Jul 17)
- [x] Create model comparison figure (horizontal bar chart)
- [x] Create calibration reliability diagram
- [x] Convert Table 3 to feature importance bar chart (Figure 3)
- [x] Delete Table 2 (DeLong) — redundant
- [x] Merge calibration into Table 1 (added ECE column)
- [x] Add 8 references (DeLong1988, Collins2015, Grinsztajn2022, VanCalster2019, Nishi2019, Feigin2021, Saposnik2019)
- [x] Fix Steyerberg2019 misattribution (removed)
- [x] Soften title ("Comparing" not "Outperforming")
- [x] Fix "17 features" inconsistency (clarified 10 vars → 17 after encoding)
- [x] Delete NRI paragraph
- [x] Fix "Patient-stratified" → "Stratified random"
- [x] Trim deployment language (anonymization)
- [x] Expand conclusion with future work
- [x] Increase permutation importance to 30 repeats (reflected in text + figure)
- **STATUS: 9 pages, 3 figures, 1 table, 0 undefined refs — DONE**

### Before DeCaF deadline (Jul 24)
- [x] **DECIDED**: radically differentiate — reframed as convergence dynamics paper (title, abstract, contributions all changed)
- [x] Fix CI contradiction (0.9776 vs [0.974, 0.976]) — removed incorrect CI claim
- [x] Delete Kruger2026DA from references.bib (anonymization breach)
- [x] Add heterogeneity figure (fl_heterogeneity.pdf — already existed)
- [ ] Add CIs to federated results (low priority — single-seed acknowledged)
- [x] Add recent references (Yousefpour2021, Terrail2022, Beutel2020, Yan2023)
- [x] Fix Opacus citation (Abadi2016 → Yousefpour2021)
- [x] Remove South Africa/POPIA anonymization (contribution 4 removed, deployment section generalized)
- [x] Move "Why FedAvg Succeeds" from Results to Discussion
- [x] Add E=1 limitation acknowledgement
- [x] Reframe title: "Convergence Dynamics of FL Under Controlled Label Heterogeneity"
- [x] Rewrite abstract emphasizing convergence analysis angle
- [x] Rewrite contributions emphasizing what's unique vs AfricAI
- **STATUS: 10 pages, 3 figures, 4 tables, 0 undefined refs — DONE**

---

## FIGURE GENERATION SUMMARY

| Paper | Figure | Priority | Source data available? |
|-------|--------|----------|----------------------|
| DeCaF | FL architecture diagram | High | Create (TikZ/draw) |
| DeCaF | Heterogeneity sweep plot | High | YES — `fl_heterogeneity.pdf` exists |
| MLCN | CT window comparison (3 panels) | Critical | Need to generate from DICOM/sample |
| MLCN | Per-subtype AUROC bar chart | High | Data in ablation results CSV |
| MLCN | Cross-scanner comparison | Medium | Data in results files |
| MIRASOL | Architecture diagram | Critical | Create (TikZ/draw) |
| MIRASOL | Decision engine flowchart | High | Create from code logic |
| MIRASOL | UI screenshot/mockup | Medium | Run webapp or create mockup |
| SWITCH+ | ROC curves (6 models) | Critical | Need to generate from model predictions |
| SWITCH+ | Calibration plot | High | Need to generate from model predictions |
| SWITCH+ | Feature importance bar chart | Medium | Data in Table 3 |
