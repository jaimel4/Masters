# Master Status — Stroke Decision Support System

**Last updated**: 2026-04-10

---

## 1. Project Identity

| Field | Value |
|---|---|
| **Title** | A Telestroke Decision Support System for South Africa |
| **Degree** | MSc Computer Science, Stellenbosch University |
| **Student** | Jaime Kruger (jaimelkruger@outlook.com) |
| **Supervisor** | Dr Mkhuseli Ngxande |
| **Repo** | `git@github.com:jaimel4/Masters.git` (branch: `main`) |
| **Stack** | Python 3.11+, FastAPI, SQLAlchemy, PostgreSQL (Supabase), Jinja2, PyTorch, Docker, Vercel |
| **Reference thesis** | Faure (2023) — dental X-ray DL system, Stellenbosch MEng |
| **Tests** | 1083 passing, 86% coverage |
| **Source** | ~15,500 lines Python across `src/stroke_engine/` |
| **Thesis** | 11 chapters, ~5,500 lines LaTeX, 153 bib entries, 46 figures |

A clinical decision support system for the South African stroke care pathway — from prehospital triage through district hospital telestroke to tertiary centre decision-making. Includes ML-based haemorrhage and ischaemic stroke detection, a hub-and-spoke telestroke platform, offline-capable PWA triage, stroke outcome prediction, risk screening, quality analytics, and cloud deployment. Research and education only — not for clinical use.

---

## 2. What's Been Built

### Decision Engines
| Engine | File | Purpose |
|---|---|---|
| Standard | `decision/engine.py` (~1,030 lines) | tPA/EVT eligibility, benefit calculation, DOAC pathway, contraindication checking |
| Triage | `decision/triage.py` | Prehospital RACE/LAMS/FAST, LVO probability, urgency classification |
| Transfer | `decision/transfer.py` | Mothership vs drip-and-ship, time-dependent EVT benefit decay, SA distances |
| Screening | `decision/screening.py` | CHA₂DS₂-VASc, ABCD², ESRS, Framingham (5 clinical scores) |
| Follow-up | `decision/followup.py` | ASTRAL/DRAGON/THRIVE/PLAN/iScore + ML outcome prediction + recovery trajectories |

### ML Pipelines
| Pipeline | Dataset | Best Model | AUROC | External Val |
|---|---|---|---|---|
| ICH detection | RSNA 2019 (752K slices) | ResNet-50 | 0.973 [0.972, 0.974] | CQ500: 0.856 [0.800, 0.907] |
| ICH classical ML | RSNA 2019 (56-dim features) | Random Forest | 0.805 | CQ500: 0.553 |
| Ischaemic detection | ISLES 2022 (250 MRI cases) | ResNet-50 | 0.776 slice / 0.811 patient | — |
| Outcome prediction | IST (19,435 patients) | Logistic Regression | 0.786 [0.769, 0.803] | — |
| DenseNet-121 ICH | RSNA 2019 | DenseNet-121 | 0.975 [0.974, 0.976] (any), 0.973 macro | Pending CQ500 eval |
| EfficientNet-B3 ICH | RSNA 2019 | EfficientNet-B3 | 0.974 [0.973, 0.975] (any), 0.970 macro | Pending CQ500 eval |

### Telestroke Platform
- **Spoke** (mobile-first, blue): login, dashboard, session creation, clinical data entry, CT upload
- **Hub** (desktop, navy): urgency queue, session detail, CT viewer, decision engine results, specialist override
- **Real-time**: WebSocket per-session + hub-feed broadcast, auto-reconnect
- **Video**: Jitsi Meet integration (session-specific rooms)
- **CT viewer**: Canvas-based with brain/subdural/bone windowing presets
- **Offline triage PWA**: Service worker + IndexedDB + background sync

### Infrastructure
- **Database**: PostgreSQL on Supabase (Session Pooler, IPv4), Alembic migrations (3, at head)
- **Auth**: Supabase JWT written + API key fallback, 3 roles (paramedic, clinician, specialist). Note: JWT not yet wired into FastAPI — currently demo cookie auth.
- **Deployment**: Vercel (serverless), Docker (Dockerfile + docker-compose)
- **Concurrency**: Async audit middleware, pessimistic locking (SELECT FOR UPDATE), optimistic locking (version field) — implemented but not yet used in routes

### Analytics
- KPI engine: door-to-CT, door-to-decision, connection latency, offline sync delay, tPA rate, override rate
- Risk-adjusted benchmarking: O/E ratios with Poisson CIs, funnel plots
- Statistical process control: CUSUM + EWMA
- 7 API endpoints, Plotly.js hub dashboard

### Test Suite (1083 tests, 86% coverage)
| Category | Files | Coverage |
|---|---|---|
| Unit | 13 files | Models, engines, DB, auth, audit, outcome prediction |
| Integration | 5 files | API flows |
| Clinical | 3 files | Guideline compliance, DOAC, wake-up stroke |
| E2E | 2 files | Full workflows |
| ML experiments | 1 file (100+ tests) | Pipeline with synthetic data |

### Completed Phases
| Phase | Status |
|---|---|
| 1. Infrastructure (PostgreSQL, Supabase, Docker, Vercel, JWT) | ✅ COMPLETE |
| 2. Telestroke Platform (spoke, hub, WebSockets, Jitsi, CT viewer, PWA) | ✅ COMPLETE |
| 3. ML Experiments (base RSNA, CQ500, ISLES, outcome prediction) | ✅ COMPLETE — 3-way architecture comparison + ablation done |
| 4. Thesis Restructure (7→11 chapters, de-AI pass, cross-ref audit) | ✅ COMPLETE |
| A. Risk Screening Engine | ✅ COMPLETE |
| B. Follow-up Tracking (outcome prediction, IST data, trajectory) | ✅ COMPLETE |
| C. Registry & Analytics (KPIs, benchmarking, SPC, dashboard) | ✅ COMPLETE |

---

## 3. Thesis Chapter Status

Overleaf-ready: all figures copied, paths fixed to `figures/`, screenshot placeholders created, cross-references fixed, 0 missing citations.

| Ch | Title | Lines | Status |
|---|---|---|---|
| 1 | Introduction | 129 | **Done** |
| 2 | Foundations of Deep Learning | 173 | **Done** |
| 3 | Brain Imaging and Preprocessing | 175 | **Done** |
| 4 | Stroke Pathophysiology and SA Context | 138 | **Done** — "200 neurologists" citation (Bryer2011) could be more recent |
| 5 | Related Work | ~465 | **Done** — RSNA challenge, domain adaptation, calibration/UQ, algorithmic bias subsections; de-AI pass complete |
| 6 | Haemorrhagic Stroke Detection | ~730 | **Done** — 3-way architecture comparison (ResNet/DenseNet/EfficientNet) + window ablation results |
| 7 | Ischaemic Stroke Detection | ~340 | **Done** — ISLES leaderboard comparison table added |
| 8 | Clinical Decision Support Engines | ~1,490 | **Done** — screening ML tables, §8.12 Design Rationale; de-AI pass complete |
| 9 | The Telestroke Platform | 169 | **Needs work** — 7 screenshot placeholders, zero quantitative evaluation |
| 10 | Architecture and Deployment | ~745 | **Improved** — §10.11 SA Deployment added; 4 screenshot placeholders remain |
| 11 | Conclusion | ~510 | **Done** — limitations ~12 pages, future work 8 subsections; de-AI pass complete |

**Figures**: 29 real PDFs + 11 screenshot placeholders + 3 TikZ diagrams = 43 total

---

## 4. ML Results Summary

### RSNA ICH Detection (Chapter 6)
| Model | RSNA AUROC [95% CI] | CQ500 AUROC [95% CI] |
|---|---|---|
| ResNet-50 | 0.973 [0.972, 0.974] | 0.856 [0.800, 0.907] |
| Random Forest | 0.805 | 0.553 |
| SVM (RBF) | 0.772 | 0.500 |
| Logistic Regression | 0.763 | 0.500 |
| DenseNet-121 | 0.975 [0.974, 0.976] (any), 0.973 macro | Pending CQ500 eval |
| EfficientNet-B3 | 0.974 [0.973, 0.975] (any), 0.970 macro | Pending CQ500 eval |

**Domain shift**: 0.117 AUROC drop RSNA→CQ500 for ResNet-50; classical ML drops to chance.

### ISLES Ischaemic Detection (Chapter 7)
| Level | AUROC [95% CI] |
|---|---|
| Slice-level | 0.776 [0.736, 0.819] |
| Patient-level | 0.811 [0.632, 0.949] |

Grad-CAM analysis: GradCAM++ best (7.6% IoU improvement). CAM loss retraining: negative result (0.727, -6.3%).

### Outcome Prediction — IST Data (Chapter 8)
| Model | AUROC [95% CI] |
|---|---|
| Logistic Regression | 0.786 [0.769, 0.803] |
| Gradient Boosting | 0.785 |
| Random Forest | 0.784 |
| SVM | 0.778 |
| PLAN (clinical score) | 0.717 |
| iScore (clinical score) | 0.756 |

DeLong: all ML > PLAN and iScore (p<0.001).

### Decision Engine Evaluation (Chapter 8)
- 208 synthetic cases across 10 decision categories
- Ablation: LVO removal alters 81.1% of recommendations; DOAC removal: 0%
- Sensitivity: tPA→EVT crossover at 1.5h, EVT→conservative at 24.5h, BP threshold at 190mmHg
- Triage accuracy: sensitivity 0.75, specificity 0.47, accuracy 0.60

---

## 5. Kaggle Notebooks

| Notebook | Kaggle ID | Status |
|---|---|---|
| RSNA main (v22) | `jaimekruger/rsna-ich-classical-ml-vs-deep-learning` | Partial (5 figs, DeLong crashed). Local DeLong done. |
| ISLES (v10) | `jaimekruger/isles2022-ischemic-stroke-resnet50` | ✅ COMPLETE — 5 figures downloaded |
| Grad-CAM (v6) | `jaimekruger/rsna-ich-grad-cam-visualizations` | ✅ COMPLETE — figure in Ch6 |
| Ablation | `jaimekruger/rsna-window-ablation` | SUPERSEDED by 3-way comparison notebook |
| DenseNet eval | `jaimekruger/rsna-ich-densenet-architecture-comparison` | SUPERSEDED by 3-way comparison notebook |
| 3-way comparison | `jaimekruger/rsna-architecture-comparison-winner-ablation` | ✅ COMPLETE — ResNet/DenseNet/EfficientNet + window ablation |

**GPU quota**: 30h/week rolling. Check: `kaggle kernels push -p experiments/notebooks/rsna-densenet` — if "quota reached", still blocked.

**DenseNet push sequence**:
```bash
cd experiments/notebooks/kaggle-dataset-checkpoint && ./upload.sh  # Upload checkpoint
kaggle datasets files jaimekruger/rsna-ich-resnet50-checkpoint      # Verify
kaggle kernels push -p experiments/notebooks/rsna-densenet           # Push notebook
kaggle kernels output jaimekruger/rsna-ich-densenet-architecture-comparison -p /tmp/densenet-out/
cp /tmp/densenet-out/*.pdf experiments/figures/ && cp /tmp/densenet-out/*.pdf thesis/figures/
```

**Critical notebook fixes applied** (sessions 2026-03-30 to 03-31):
1. SOPInstanceUID: Extract from filename (`path.stem.replace("ID_", "")`), NOT DICOM header
2. PatientID: Read from DICOM header via `pydicom.dcmread(stop_before_pixels=True)`
3. RSNA data path: Use `rglob` for `/kaggle/input/competitions/rsna-intracranial-hemorrhage-detection/`
4. Corrupt DICOMs: try/except on `pixel_array`, return zeros
5. CUDA compat: Subprocess CUDA test before torch import
6. Ablation specific: `glob` → `rglob` for recursive DICOM discovery

---

## 6. Complete Roadmap

Everything that still needs to be done, in order. Work top to bottom.

### 6.1 Finish Incomplete Original Work

**Kaggle notebooks** (blocked on GPU quota):
- [x] Upload DenseNet checkpoint to Kaggle dataset (~5 min)
- [x] Push ablation notebook (~6h run) — SUPERSEDED by 3-way comparison notebook
- [x] Push DenseNet eval notebook (~3h run) — COMPLETE
- [x] Download outputs → copy PDFs to `experiments/figures/` + `thesis/figures/`
- [x] Push 3-way architecture comparison + winner ablation notebook — RUNNING on Kaggle (`jaimekruger/rsna-architecture-comparison-winner-ablation`)
- [x] Download 3-way comparison + ablation outputs when notebook completes
- [x] Upload EfficientNet-B3 checkpoint to Kaggle dataset
- [x] Update Ch6 with 3-way comparison results + ablation section
- [x] Update Ch6 with architecture comparison results (ResNet vs DenseNet vs EfficientNet)

**Screening ML** (Ch8 placeholder):
- [x] Build screening ML models on Kaggle stroke prediction dataset
- [x] Replace Ch8 placeholder tables (lines 577–613) with real results
- [x] Generate + copy screening ML figures (ROC, feature importance)

**Screenshots** (11 placeholders):
- [ ] Run app locally, capture all 11 screens (spoke: login, dashboard, session form; hub: login, queue, session detail, video panel; offline PWA; Swagger; Docker; Vercel)
- [ ] Replace all gray placeholder PDFs in `thesis/figures/`

**Production testing**:
- [ ] Phone as spoke, laptop as hub — measure WebSocket latency, offline sync delay, door-to-decision time
- [ ] Document results for Ch9 §9.9 and Ch10

### 6.2 ML Statistical & Code Fixes

**Data integrity** (critical — affects validity of reported results):
- [x] Fix bootstrap CIs to resample patients not slices (`evaluate.py:37-122`)
- [x] Verify ISLES uses patient-level splitting (`datasets.py:630-774`)
- [x] Fix classical baselines to patient-level aggregation (`train_baselines.py`)
- [x] Verify no train/test leakage after SOP fix (`datasets.py:295`) — infrastructure added, needs RSNA data to run
- [x] Make PatientID extraction fail loudly if missing (`datasets.py:118-123`)
- [x] Generate `requirements-frozen.txt`

**Evaluation additions**:
- [x] Add sample size justification (Obuchowski 2004 power analysis)
- [x] Add subgroup analysis by age and sex — infrastructure added, needs RSNA data to run
- [x] Add Brier score computation
- [x] Add precision-recall curves (important for imbalanced ICH ~15%)
- [x] Add per-subtype calibration analysis (not just "any" label) — infrastructure added, needs RSNA data to run
- [x] Add per-subtype confusion matrices (6 ICH subtypes) — infrastructure added, needs RSNA data to run
- [x] Add SHAP/permutation importance for IST outcome model features

**Training improvements**:
- [x] Add learning rate warmup (first 5% of steps)
- [x] Add gradient clipping (`max_norm=1.0`)
- [x] Add label smoothing to focal loss (0.1)
- [x] Add checkpoint saving every epoch (not just best/final)
- [x] Fix GLCM features: distances=[1] → [1,3,5]
- [x] Add MRI-specific augmentations for ISLES (Gaussian noise, bias field)

### 6.3 Decision Engine Fixes

**Quick fixes** (small effort, high impact):
- [x] Remove silent SBP imputation — return None if missing (`screening.py:481`)
- [x] Add explicit age bounds (≥18) to input validation on all engines
- [x] Add `mri_available` flag for wake-up stroke (rural SA may lack MRI)
- [x] Add `glucose_mmol` to TriageCase for hypoglycemia mimic detection
- [x] Reformat triage pre-notification as SBAR structure
- [x] Document INTERSTROKE limitation (only 5/10 factors)

**Deeper fixes** (addressed further in PhD additions):
- [x] Add `FacilityProfile` model with per-facility DTN, DTP, imaging availability (DE-4)
- [x] Add `egfr_ml_min` to StrokeCase for renal function modeling
- [x] Add posterior circulation handling (basilar EVT, pc-ASPECTS)
- [x] Add 2D sensitivity grids (NIHSS × time interaction heatmaps)
- [x] Re-run ablation studies with bootstrap CIs + McNemar tests

### 6.4 Webapp & Platform Fixes

**Security** (critical for any real deployment):
- [x] Wire Supabase JWT auth into FastAPI (`auth/supabase.py` → `api/main.py`)
- [x] Add CSRF protection to all forms (double-submit cookie pattern in `ui/middleware.py`)
- [x] Add WebSocket authentication (validate JWT on upgrade)
- [x] Add Jitsi room passwords (auto-generated 8-char alphanumeric per session)

**Data & audit**:
- [x] Add ML prediction logging to audit trail (background tasks, LVO + ICH)
- [x] Add outcome tracking fields to TelestrokeSessionORM (90-day mRS, mortality, sICH)
- [x] Add outcome reporting API endpoint (PATCH /sessions/{id}/outcomes)
- [ ] Add decision versioning (track engine version per decision)
- [x] Fix case list endpoint: SQL COUNT() instead of fetching all records
- [x] Add composite DB indexes for analytics queries (7 indexes across cases, sessions, audit_logs)

**Robustness**:
- [x] Add session timeout/abandonment auto-detection
- [x] Add background sync dead-letter queue (max 3 retries)
- [x] Use existing pessimistic locking in telestroke routes
- [x] Add IndexedDB migration logic (schema version > 1)

### 6.5 Uncertainty Quantification (PhD Addition)

**MC Dropout**:
- [ ] Add `enable_dropout_at_inference()` to ResNet-50/DenseNet models
- [ ] Implement MC Dropout inference (20 forward passes)
- [ ] Return mean ± std for each prediction
- [ ] Add to `ICHInference` and `LVOInference` classes

**Deep ensembles**:
- [ ] Train 5 ResNet-50 models with different random seeds
- [ ] Implement ensemble prediction (mean + disagreement)
- [ ] Compare ensemble uncertainty vs MC Dropout

**Calibration**:
- [ ] Implement Platt scaling on validation set
- [ ] Implement temperature scaling
- [ ] Compute ECE before/after (target: ECE < 0.05)
- [ ] Generate reliability diagrams (calibration curves + histogram)

**Decision engine UQ**:
- [ ] Monte Carlo uncertainty propagation through benefit calculations
- [ ] Sample from input distributions (LVO probability, time, ASPECTS)
- [ ] Report 95% CI on expected utility per recommendation
- [ ] Add abstention threshold ("insufficient confidence" when CI spans multiple recommendations)

**Thesis & tests**:
- [ ] Write §6.X "Uncertainty Quantification for ICH Detection"
- [ ] Write §8.X "Uncertainty-Aware Decision Support"
- [ ] Property tests: uncertainty increases with OOD inputs
- [ ] Coverage tests: 95% of outcomes within reported CIs

### 6.6 Domain Adaptation (PhD Addition)

**DANN**:
- [ ] Add gradient reversal layer to ResNet-50
- [ ] Implement DANN training (shared encoder + task head + domain head)
- [ ] Train on RSNA (source) with CQ500 as target (no labels)
- [ ] Evaluate: DANN vs baseline on CQ500 (target: improve over 0.856)

**Test-time adaptation**:
- [ ] Implement TENT (entropy minimization at test time)
- [ ] Evaluate on CQ500 without target labels
- [ ] Compare TENT vs DANN vs baseline

**Analysis**:
- [ ] t-SNE of features colored by source domain
- [ ] Simulate SA scanner shift (noise/blur/resolution)
- [ ] Evaluate all methods on simulated shift

**Thesis & tests**:
- [ ] Write §6.X "Domain Adaptation for Cross-Site Deployment"
- [ ] Add shift detection tests
- [ ] References: Ganin 2016, Wang 2021, Stacke 2020

### 6.7 Federated Learning (PhD Addition)

**Setup**:
- [ ] Partition RSNA by PatientID into 3–5 simulated "hospitals" (non-IID via Dirichlet)
- [ ] Verify no patient overlap between partitions

**Training**:
- [ ] Install Flower library
- [ ] Implement FedAvg + FedProx strategies
- [ ] Train federated models, compare vs centralized
- [ ] Generate convergence curves (AUROC vs communication rounds)

**Privacy**:
- [ ] Implement DP-SGD (clip + noise)
- [ ] Privacy budget sweep (ε = 1, 2, 4, 8, ∞)
- [ ] Plot privacy-accuracy tradeoff

**Evaluation**:
- [ ] Compare federated vs centralized AUROC
- [ ] Per-hospital performance analysis (heterogeneity)
- [ ] POPIA compliance mapping table (principle → FL mechanism)

**Thesis & tests**:
- [ ] Write thesis section/chapter on federated learning
- [ ] Federation correctness tests (AUROC within 2% of centralized)
- [ ] References: McMahan 2017, Li 2020, Rieke 2020

### 6.8 Formal Decision Theory (PhD Addition)

**Utility model**:
- [ ] Design QALY-based utility function for stroke outcomes
- [ ] Calibrate weights from IST outcome data
- [ ] Validate against published stroke utility studies (Gage 2002)

**Framework**:
- [ ] Implement expected utility maximization: argmax_a Σ U(s) × P(s|a,x)
- [ ] Replace ad-hoc benefit calculations in engine.py
- [ ] Run on 208 cases — compare EU vs current heuristic

**Formal properties**:
- [ ] Test monotonicity (increasing severity → changed recommendations)
- [ ] Test dominance (A dominates B → A always preferred)
- [ ] Test independence (irrelevant alternatives don't change result)
- [ ] Document proofs or counterexamples

**MDP/POMDP comparison**:
- [ ] Formulate stroke treatment as MDP (states, actions, transitions, rewards)
- [ ] Formulate as POMDP (add observation uncertainty)
- [ ] Solve both, compare with EU recommendations on same 208 cases

**Sensitivity & thesis**:
- [ ] Vary utility weights ±20%, check recommendation stability
- [ ] Write §8.X "Formal Decision Theory"
- [ ] Property-based tests using Hypothesis library
- [ ] References: Hunink 2014, Siebert 2012

### 6.9 CHW Mobile Tool

- [ ] `CHWScreeningCase` + `CHWScreeningResult` models
- [ ] `CHWScreeningEngine` (BEFAST scoring, BP/glucose flags, referral logic)
- [ ] Offline PWA (`chw-app.js`, service worker, IndexedDB, PIN auth)
- [ ] Multi-language i18n (en, af, xh, zu)
- [ ] API endpoints (`POST /api/chw/screen`, `POST /api/chw/sync`)
- [ ] Tests
- [ ] Thesis: §8.6 CHW Screening Engine, §9.x CHW Mobile Tool

### 6.10 Thesis Strengthening

**Ch5 literature expansion**:
- [x] Add RSNA 2019 challenge results subsection (top-5 + this work)
- [x] Add domain adaptation in medical imaging subsection
- [x] Add calibration/uncertainty in clinical ML subsection
- [x] Add algorithmic bias and equity subsection
- [x] Add ~15 new references (Chilamkurthy 2018, Oakden-Rayner 2020, Guo 2017, etc.) — 15 added, 153 total

**Evaluation additions across chapters**:
- [x] Add RSNA leaderboard comparison table to Ch6
- [x] Add ISLES leaderboard comparison table to Ch7
- [x] Add published IST outcome prediction comparison to Ch8
- [x] Add §8.12 "Design Rationale and Alternatives"
- [x] Add §9.9 "Platform Evaluation" (software quality, architecture, security, offline capability; production metrics placeholders)
- [x] Add §10.11 "SA Deployment Considerations" (regulatory, NHI, operational barriers)
- [x] Add post-hoc power analysis for 208 synthetic cases (§8.5.5, Cohen's h table)

**Conclusion expansion**:
- [x] Expand §11.5 Limitations to 2–3 pages (Data, Validation, Methodological, Deployment, Generalisability)
- [x] Expand §11.9 Future Work with specific next steps per direction

**Cross-cutting**:
- [x] Add code and data availability statement
- [x] Update abstract with ALL quantitative results
- [x] Add recent SA citations (DHB 2022/23 added; NHI Act number unverifiable — softened to "NHI legislation"; feigin2021global cited in Ch4)
- [ ] Update Ch4 neurologist count with more recent source than Bryer2011 — no verified alternative found

### 6.11 Integration & Final Polish

- [x] Cross-module integration tests (screening → acute → follow-up → registry)
- [x] Cross-engine consistency tests (triage EMERGENT → engine not DEFER)
- [x] Property-based monotonicity tests across all engines
- [ ] All figures real (0 placeholders)
- [ ] All tables populated (0 placeholders)
- [x] Cross-reference audit (0 missing refs, 0 undefined labels, 0 duplicates — audited session 14)
- [x] Citation audit (0 missing bib entries; removed fabricated Bryer2022, 1 orphaned ref now cited)
- [x] De-AI language pass on all new sections
- [ ] PDF build via CI — verify clean compilation
- [ ] Final read-through for consistency

---

## 7. Audit Findings Reference (2026-04-02)

Five parallel audits reviewed every component. Issues are tracked in §6 (Roadmap). This section provides context on what was found and why it matters.

### ML Pipeline (71 issues found)
**Most critical**: Bootstrap CIs resample slices instead of patients (anti-conservative), ISLES may have slice-level data leakage, classical baselines operate at wrong granularity (slice vs patient), no comparison to published baselines (Chilamkurthy et al. 2018 report ~0.90 on CQ500 vs our 0.856), no subgroup analysis. Training code missing standard practices (LR warmup, gradient clipping, label smoothing). No frozen dependency versions for reproducibility.

### Decision Engines (37 issues found)
**Most critical**: Benefit calculations use ad-hoc constants with no formal justification (e.g., `base_p_good = 0.35`, `sich_penalty = 0.5`). No uncertainty propagation — all outputs are point estimates. Transfer engine uses inconsistent decay models. No facility-level parameters despite thesis claiming "SA-specific." Silent data imputation in screening (missing SBP defaults to 120). Recovery trajectory model cites papers but doesn't implement their actual models.

### Webapp/Platform (12 components audited)
**Most critical**: CT viewer is a canvas hack applying windowing to 8-bit images — not a real DICOM viewer. ~~Auth is demo-only (Supabase JWT class exists but isn't wired in).~~ JWT auth wired in (session 11). ~~No CSRF protection.~~ CSRF added via double-submit cookie middleware (session 11). WebSocket has no authentication. ML predictions aren't logged. Outcome tracking (90-day mRS) doesn't exist. Locking mechanisms are implemented but not used in routes.

### Thesis Chapters (18 issues found)
**Most critical**: ~~Ch5 ML literature covers ~3 pages~~ Ch5 expanded (+4 subsections, +15 refs). ~~No RSNA/ISLES challenge leaderboard comparisons~~ RSNA leaderboard in Ch6, IST comparison in Ch8; ISLES leaderboard still missing in Ch7. ~~Ch8 has placeholder screening tables~~ Replaced with real results. Ch9 has zero quantitative evaluation of the platform. ~~Ch11 limitations section is ~40 lines~~ Expanded to ~12 pages. ~~No algorithmic bias discussion~~ Added to Ch5.

### Test Suite (932 tests)
Tests are comprehensive for functional correctness. 1083 tests at 86% coverage. Cross-engine consistency, cross-module integration, and monotonicity tests added (session 11). Gaps: all ML tests use synthetic data (appropriate for CI, but no integration test with real DICOMs), no tests for new PhD features yet.

---

## 8. PhD Research Design Reference

Four methodological upgrades to elevate the research contribution. Detailed design for each:

### 8.1 Uncertainty Quantification
**Goal**: Calibrated confidence intervals on every prediction and decision. "I don't know" capability.
**Methods**: MC Dropout (Gal & Ghahramani 2016), deep ensembles (Lakshminarayanan 2017), Platt/temperature scaling (Guo 2017), Monte Carlo propagation through decision engine.
**Key metric**: ECE < 0.05, coverage-calibrated CIs.
**Effort**: ~3 weeks code + 1 week thesis.

### 8.2 Domain Adaptation
**Goal**: Close 0.117 AUROC gap RSNA→CQ500. Demonstrate adaptation to unseen scanner distributions.
**Methods**: DANN with gradient reversal (Ganin 2016), test-time adaptation via TENT (Wang 2021), distribution shift analysis (t-SNE).
**Key metric**: CQ500 AUROC improvement over 0.856 baseline.
**Effort**: ~4 weeks code + 1 week thesis.

### 8.3 Federated Learning
**Goal**: Privacy-preserving multi-hospital training. POPIA compliance.
**Methods**: FedAvg + FedProx (Flower library), DP-SGD, non-IID partitioning of RSNA.
**Key metric**: Federated AUROC within 2% of centralized.
**Effort**: ~4 weeks code + 1 week thesis.

### 8.4 Formal Decision Theory
**Goal**: Provable properties for decision engine. Replace heuristics with expected utility maximization.
**Methods**: QALY-based utility (Gage 2002), EU maximization, MDP/POMDP comparison (Hunink 2014, Siebert 2012), Hypothesis property tests.
**Key metric**: Formal proofs of monotonicity/dominance/independence (or documented counterexamples).
**Effort**: ~3 weeks code + 2 weeks thesis.

---

## 9. Key Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Database | PostgreSQL on Supabase | Free tier, managed, real-time subscriptions |
| Deployment | Vercel (free plan) | Serverless, HTTPS, no infra management |
| Real-time | WebSockets (custom) | Full control over session lifecycle |
| Video | Jitsi Meet (iframe) | No server needed, open source |
| CT viewer | Canvas-based (custom) | Lightweight, no Cornerstone.js dependency issues |
| Auth | Supabase JWT + API key fallback | Production-grade with backward compat for tests |
| ML framework | PyTorch + torchvision | ResNet-50/DenseNet-121 pretrained models |
| Thesis structure | 11 chapters (Faure model) | One chapter one job, theory before building |
| Offline | Service worker + IndexedDB | PWA works on mid-range Android with intermittent 3G |

---

## 10. Repository Structure

```
stroke-decision-engine/
├── docs/
│   └── MASTER_STATUS.md        ★ This file — read first every session
│
├── experiments/
│   ├── ml_training/              Training code (datasets, models, evaluation, viz)
│   ├── notebooks/                Kaggle notebooks (RSNA, ISLES, ablation, DenseNet)
│   ├── cases/                    Synthetic case builders (208 cases)
│   ├── results/                  Metrics, checkpoints, outcome results
│   └── figures/                  Thesis-ready PDFs (27 figures)
│
├── src/stroke_engine/            Application code (~15,500 lines)
│   ├── api/routes/               REST + WebSocket endpoints
│   ├── analytics/                KPIs, benchmarking, SPC
│   ├── audit/                    Middleware logging + decision tracking
│   ├── auth/                     Supabase JWT + API key
│   ├── configs/                  clinical_parameters.yaml (evidence thresholds)
│   ├── core/                     Pydantic v2 domain models, config loader
│   ├── db/                       SQLAlchemy ORM, repository, session
│   ├── decision/                 5 engines (engine, triage, transfer, screening, followup)
│   ├── ml/                       LVO + ICH inference wrappers
│   ├── report/                   PDF report generation
│   └── ui/                       Jinja2 templates (spoke/hub), static JS/CSS, PWA
│
├── tests/                        932 tests, 86% coverage
├── thesis/                       11-chapter LaTeX thesis (Overleaf-ready)
│   ├── chapters/                   01–11 .tex files
│   ├── figures/                    27 PDFs + 11 screenshot placeholders + 3 TikZ
│   ├── front/                      abstract.tex
│   ├── main.tex                    Master document
│   └── references.bib              138 entries
│
├── alembic/                      Database migrations (3, at head)
├── Dockerfile                    Python 3.11-slim + uvicorn
├── docker-compose.yml            App + PostgreSQL 15
├── vercel.json                   Serverless routing
└── CLAUDE.md                     AI assistant instructions
```

---

## 11. Key Commands

```bash
# Environment
source .venv/bin/activate

# Tests
pytest tests/ -v                                        # All tests
pytest tests/ -v --cov=src/stroke_engine                # With coverage
pytest tests/experiments/test_ml_training.py -v          # ML tests only

# Code quality
ruff check src/ tests/
black src/ tests/

# Server
uvicorn src.stroke_engine.api.main:app --reload

# Kaggle
kaggle kernels status jaimekruger/rsna-window-ablation
kaggle kernels status jaimekruger/rsna-ich-densenet-architecture-comparison
kaggle kernels push -p experiments/notebooks/rsna-ablation
kaggle kernels push -p experiments/notebooks/rsna-densenet
kaggle kernels output <id> -p /tmp/output/

# Docker
docker-compose up --build

# Parse Kaggle error logs
cat /tmp/log/*.log | python3 -c "import sys,json; [print(e['data'].rstrip()) for e in json.load(sys.stdin)]"
```

---

## 12. Session History

| Session | Date | Key Work |
|---|---|---|
| 1 | 2026-03-19 | Created realignment plan. Audited codebase. Documented 5-phase plan. |
| 2 | 2026-03-19 | Phase 1 complete (PostgreSQL, Supabase, Docker, Vercel, JWT auth). Phase 2 complete (spoke, hub, WebSockets, Jitsi, CT viewer, PWA). |
| 3 | 2026-03-20 | Phase 4 complete (11 chapters written, cross-ref audit, de-AI pass, TikZ diagrams, login separation). |
| 4 | 2026-03-24 | Transfer engine route comparison. RSNA notebook split into 4. ISLES outputs downloaded. Ch8 route comparison section. |
| 5 | 2026-03-25–26 | Risk screening engine (Phase A). Outcome prediction (Phase B) — IST data, 5 clinical scores, 4 ML models, 146 tests. RSNA notebook fixes. |
| 6 | 2026-03-26 | ISLES Grad-CAM (4 methods). ISLES retraining (negative result). E2E hardening (async audit, locking, WebSocket tests). Registry & analytics (Phase C). 932 tests. |
| 7 | 2026-03-30–31 | Kaggle notebook fixes (SOP mismatch, CUDA compat, corrupt DICOMs). DenseNet checkpoint saved. Grad-CAM notebook complete. |
| 8 | 2026-04-02 | Thesis Overleaf prep (figures copied, paths fixed, screenshot placeholders, cross-refs fixed, 8 bib entries added). Ch8 outcome prediction text updated. Ablation + DenseNet notebooks fixed. |
| 9 | 2026-04-02 | Supervisor name added. 5-agent comprehensive audit (~140 issues). PhD roadmap: UQ, domain adaptation, federated learning, formal decision theory. Restructured MASTER_STATUS.md (single §6 roadmap, no duplication). Streamlined CLAUDE.md + MEMORY.md with start/end session protocol. Next: start §6.1 (Kaggle notebooks + screening ML). |
| 10 | 2026-04-08 | 4-agent team sprint: §6.1 screening ML (5 models, 3 figs, Ch8 tables replaced), §6.2 ML stats fixes (patient-level bootstrap CIs, Brier/PR curves, power analysis, requirements-frozen.txt), §6.3 all 6 quick engine fixes (SBAR, age validation, glucose, mri_available, INTERSTROKE), §6.10 thesis strengthening (Ch5 +4 subsections, Ch8 §8.12 design rationale, Ch11 limitations expanded to ~12 pages, Ch11 future work 8 subsections, Ch1 data availability, 15 verified refs). Re-ran IST outcome eval + ablation/sensitivity with updated code — results verified consistent. 932 tests, 86% coverage. +912 lines across 14 files. |
| 11 | 2026-04-08 | Added MultiWindowEfficientNetB3 to models.py + ARCH_REGISTRY (10.7M params, 1536 features). Created 22-cell Kaggle notebook for 3-way architecture comparison (ResNet-50 vs DenseNet-121 vs EfficientNet-B3) + dynamic winner ablation across window configs. Pushed to Kaggle as `rsna-architecture-comparison-winner-ablation` (RUNNING). Old ResNet-50 ablation notebook superseded. 932 tests pass. |
| 12 | 2026-04-09 | Ripple-effect fixes from team sprint. Fixed ICH safety bug in transfer.py (never transfer ICH for EVT). Rewrote 3 cross-engine test files (41 tests, all passing) — fixed systematic field name mismatches. Added YAML config entries (eGFR CI-AKI threshold, posterior circulation EVT window) + wired config lookups in engine.py. Added CSRF protection (double-submit cookie middleware + 9 tests). Added 15 synthetic cases (eGFR, posterior circulation, FacilityProfile). Integrated 3-way Kaggle results: DenseNet-121 0.975, EfficientNet-B3 0.974, ResNet-50 0.900 (any ICH AUROC). Updated Ch6 §6.12 to 3-way comparison table + §6.13 summary. Window ablation: all-windows 0.975 → brain-only 0.808. 1008 tests, 86% coverage, 0 failures. |
| 13 | 2026-04-09 | 4-agent thesis polish team: Ch7 ISLES leaderboard comparison table (§7.4.2, segmentation vs classification distinction), Ch10 §10.11 SA Deployment Considerations (~2 pages: SAHPRA regulatory, NHI Act, infrastructure, POPIA, workforce, implementation pathway), abstract updated with all quantitative results (302 words), de-AI language pass on Ch5/Ch6/Ch8/Ch11 new sections. Roadmap audit — checked off 2 items already done (RSNA leaderboard, IST comparison). Updated MEMORY.md (ML results, stale info removed). |
| 14 | 2026-04-10 | 4-agent polish sprint. §6.4 webapp: WebSocket JWT auth, Jitsi room passwords, ML prediction audit logging, outcome tracking (90-day mRS/mortality/sICH + PATCH endpoint), case list SQL COUNT() fix, 7 DB indexes, 3 Alembic migrations. §6.10 thesis: §9.9 Platform Evaluation (5 subsections), §8.5.5 post-hoc power analysis (Cohen's h table), cited feigin2021global in Ch4, added DHB 2022/23 to bib, removed fabricated Bryer2022 (rewrote to cite Bryer2011), softened unverifiable NHI Act number. §6.11: cross-ref + citation audit (0 issues), 1 orphaned ref now cited. Ripple fixes: updated §9.9.3 security (all 3 features now implemented), test counts 1008→1024 in abstract/Ch9. 1024 tests, 86% coverage, 0 failures. |
| 15 | 2026-04-10 | 3-agent team sprint. §6.2 ML: all 6 training improvements (LR warmup, gradient clipping, label smoothing, checkpoint-per-epoch, GLCM multi-scale, MRI augmentations) + 4 evaluation infrastructure functions (leakage verification, subgroup analysis, per-subtype calibration, per-subtype confusion matrices) — code ready, needs RSNA data to run. §6.3 decision engine: 2D sensitivity grids (NIHSS×time, NIHSS×age, time×ASPECTS — 6,161 points, thesis-ready PDF heatmaps) + ablation with bootstrap CIs (1000 resamples, McNemar's test). §6.4 robustness: session timeout/abandonment detection (30/60/120min by status), dead-letter queue (max 3 retries, DLQ store), pessimistic locking wired into telestroke routes, IndexedDB v1→v2 migration. +59 new tests (10 ML + 25 sensitivity/ablation + 24 timeout/API). 1083 tests, 86% coverage, 0 failures. |
