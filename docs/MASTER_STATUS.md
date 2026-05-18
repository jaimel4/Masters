# Master Status — Stroke Decision Support System

**Last updated**: 2026-05-18 (session 38)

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
| **Tests** | 2019 passing, ~90% coverage |
| **Source** | ~19,200 lines Python across `src/stroke_engine/` |
| **Thesis** | 11 chapters, ~5,500 lines LaTeX, 230 bib entries, 46 figures |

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
| DenseNet-121 ICH | RSNA 2019 | DenseNet-121 | 0.975 [0.974, 0.976] (any), 0.973 macro | CQ500: 0.832 [0.782, 0.881] |
| EfficientNet-B3 ICH | RSNA 2019 | EfficientNet-B3 | 0.974 [0.973, 0.975] (any), 0.970 macro | CQ500: 0.833 [0.781, 0.881] |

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
| 6 | Haemorrhagic Stroke Detection | ~702 | **Done** — 3-way architecture comparison + window ablation + §6.14 UQ + §6.15 DA (all 10 methods) + §6.16 FL (FedAvg 0.9776) |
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
| DenseNet-121 | 0.975 [0.974, 0.976] (any), 0.973 macro | 0.832 [0.782, 0.881] |
| EfficientNet-B3 | 0.974 [0.973, 0.975] (any), 0.970 macro | 0.833 [0.781, 0.881] |

**Domain shift**: ResNet-50 drops 0.117 (12.0% relative), DenseNet-121 drops 0.143 (14.7% relative), EfficientNet-B3 drops 0.141 (14.5% relative). Surprising inversion: higher in-distribution models show LARGER domain shift; classical ML drops to chance.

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
| CQ500 eval (v7) | `jaimekruger/cq500-external-validation` | ✅ COMPLETE — DenseNet 0.832, EfficientNet 0.833 CQ500 AUROC |
| Split cache | `jaimekruger/rsna-patient-split-cache` | ✅ COMPLETE — `rsna_patient_splits.csv` (752K rows) pushed to dataset |
| Aleatoric eval | `jaimekruger/rsna-ich-aleatoric-uncertainty-eval` | ✅ COMPLETE (v7) — any 0.9753, macro 0.9694; aleatoric fraction 99.4%; results + figures in repo |
| Ensemble seed 42 | (via main notebook) | ✅ COMPLETE — any 0.9743 |
| Ensemble seed 123 | `jaimekruger/rsna-ich-densenet-seed-123` | ✅ COMPLETE — any 0.9771 [0.9762, 0.9781], macro 0.9746 |
| Ensemble seeds 789/1024 | `jaimekruger/rsna-ich-densenet-seed-{789,1024}` | ✅ COMPLETE — seed 789 best 0.9736 (ep 5), seed 1024 best 0.9744 (ep 4); in Kaggle dataset + lengau |
| Ensemble seed 456 | — | Skipped (Kaggle 500 error on all slug variants; 4-seed ensemble is plan of record) |
| Phase B shift extraction | `jaimekruger/rsna-cq500-shift-features-v2` | ✅ COMPLETE — NPZs in `experiments/notebooks/phase-b-shift/outputs/`; A-distance 1.90, HU JS 0.010 (commit `df01d15`) |
| DANN v4/v5 | `jaimekruger/rsna-cq500-dann-v{4,5}` | ERRORED — v4 on src-tree discovery (fixed), v5 on missing `patient_splits_csv` wiring in Kaggle path. Dropped; CHPC 7262288 is the DANN run of record |

**GPU quota**: 30h/week rolling. Check by trying to push any GPU kernel — if "quota reached", still blocked.

**Kaggle usage policy (2026-05-11):** Kaggle is reserved for eval-only kernels (checkpoint + inference patterns have worked reliably). Kaggle training kernels are NOT in use — every attempted DA training kernel has ERRORed on an integration seam between CHPC-targeted code and Kaggle's data layout. CHPC is the only training platform. See `memory/feedback_kaggle_quota_discipline.md`.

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

### 6.0 Current Work Triage (2026-05-14, session 37)

**✅ ALL DA JOBS COMPLETE. CHPC queue empty.** Full DA comparison table below.

| Job ID | Jobname | Methodology | Status | CQ500 AUROC |
|---|---|---|---|---|
| 7262287 | coral-dn121 | CORAL DN121 v2 | ✅ DONE | **0.842** (+1.0 pp) |
| 7262288 | dann-dn121 | DANN DN121 | ✅ DONE | 0.822 (-1.0 pp) |
| 7262289 | shot-dn121-rt | SHOT retuned (lr=1e-5) | ✅ DONE | 0.795 (-3.7 pp) |
| 7262290 | tent-dn121-rt | TENT retuned (lr=1e-5) | ✅ DONE | 0.832 (0.0 pp) |
| 7262291 | cotta-dn121-rt | CoTTA retuned (lr=1e-5) | ✅ DONE | 0.832 (0.0 pp) |
| 7262292 | ft-dn121-v2 | Finetune DN121 N=all | ✅ DONE | 1.000 (overfit) |
| 7262293 | ft-dn121-n10 | Finetune N=10 | ✅ DONE | 0.742 (-9.0 pp) |
| 7262294 | ft-dn121-n50 | Finetune N=50 | ✅ DONE | 0.767 (-6.5 pp) |
| 7262295 | ft-dn121-n100 | Finetune N=100 | ✅ DONE | 0.795 (-3.7 pp) |
| 7262296 | fl-fedavg-a05 | FL FedAvg, α=0.5 | ❌ FAILED | ValueError: splits CSV lacks ICH columns |

**Domain Adaptation — Final Results Table (DenseNet-121 → CQ500, study-level max-agg):**

| Method | Type | CQ500 AUROC | vs Baseline | RSNA Val AUROC | Notes |
|---|---|---|---|---|---|
| Baseline DN121 | — | 0.832 | — | 0.975 | No adaptation |
| **CORAL** (epoch 6/7) | Unsupervised | **0.842** | **+1.0 pp** | — | First method to beat baseline |
| DANN (epoch 6/7) | Unsupervised | 0.822 | -1.0 pp | — | Slight negative transfer |
| SHOT retuned | Source-free | 0.795 | -3.7 pp | 0.964 (forgetting) | lr=1e-5, 3 epochs |
| TENT retuned | Test-time | 0.832 | 0.0 pp | 0.973 (no forgetting) | lr=1e-5, BN-only |
| CoTTA retuned | Continual TTA | 0.832 | 0.0 pp | 0.973 (no forgetting) | lr=1e-5, 1 epoch, stochastic restore |
| Finetune N=10 | Supervised | 0.742 | -9.0 pp | — | Too few samples |
| Finetune N=50 | Supervised | 0.767 | -6.5 pp | — | Still underfitting |
| Finetune N=100 | Supervised | 0.795 | -3.7 pp | — | Approaching baseline |
| Finetune N=all (322) | Supervised | 1.000 | +16.8 pp | — | Catastrophic overfit (train=eval set) |

**Key findings:**
1. CORAL is the only method that improves over baseline (+1.0 pp). Moment-matching aligns RSNA→CQ500 feature distributions without harming discriminative capacity.
2. Test-time methods (TENT, CoTTA) preserve performance perfectly but do not improve it — the stochastic restoration in CoTTA prevents forgetting but also prevents adaptation on this small target.
3. Source-free methods (SHOT) degrade due to unreliable pseudo-labels on a 322-study target set.
4. Supervised fine-tuning requires >100 labelled CQ500 studies to match baseline; N=all trivially overfits because train=eval.

**FL FedAvg (7272465) RUNNING** — fix committed (`03f706e`), now loads labels from `stage_2_train.csv`. Round 1-3 complete: RSNA val AUROC 0.9767 → 0.9774 → 0.9776. ~100 min/round; will hit 12h walltime around round 5-6 but per-round checkpoints save. 9 more configs queued (7272496-7272504).

**Per-epoch checkpoint guarantee (commits `388424d` + `77a097c`):** every DA + FL script writes `<method>_epoch<NN>.pth` (DA) or `round<NN>.pth` (FL) after each epoch/round. Walltime-kills no longer lose training state.

**🟢 Ready to work on locally:**
- **§6.5 Phase E — 4-seed DN121 ensemble eval** — output from PBS 7261547 pending review.
- **§6.6 DA results chapter** — all numbers now in; ready to write.
- **§6.7 FL** — blocked on FL code fix (splits CSV format).
- **§6.10 Thesis strengthening** — Ch4 neurologist-count citation; cross-reference audit; placeholder figures.
- **§6.11 Figure/table placeholder audit** — 11 screenshot placeholders need real captures.
- **Production telemetry** (§6.1) — phone-as-spoke latency test.

**FL full-sweep commitment:** remaining 10 FL configs (FedProx + FedBN at α=0.5, 4 DP noise levels, 4 Dirichlet α values) blocked until FedAvg code bug is fixed. Driver script: `experiments/fl/pbs/queue_fl_sweep.sh`.

**Dropped paths (do not revisit):**
- **GCS training is NOT a path.** GCP free-tier billing blocks all GPU VMs.
- **Kaggle DANN v4/v5 ERRORed.** Kaggle dropped as DA-training target.
- **Deep ensemble seed 456** — Kaggle 500 errors; 4-seed ensemble is plan of record.

**Priority order:**
1. ~~Wait for CHPC DA jobs~~ → ✅ ALL DONE, metrics pulled
2. ~~Fix FL FedAvg code bug~~ → ✅ FIXED + running (round 3/10, AUROC 0.9776)
3. ~~Write §6.15 DA results section~~ → ✅ WRITTEN (session 38)
4. ~~Write §6.16 FL results section~~ → ✅ WRITTEN (session 38)
5. Write §8.X Uncertainty-Aware Decision Support (code done, thesis text needed)
6. Pull + review ensemble eval PBS 7261547 output
7. Queue FL privacy + heterogeneity sweeps (9 configs already queued: 7272496-7272504)
8. Screenshots (11 placeholders), production telemetry, figures, final de-AI + consistency pass
9. Ch1 "Scope and Completeness" framing paragraph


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

**CQ500 external validation** (blocked on Kaggle GPU or CHPC):
- [x] Run DenseNet-121 on CQ500 dataset — AUROC 0.832 [0.782, 0.881]
- [x] Run EfficientNet-B3 on CQ500 dataset — AUROC 0.833 [0.781, 0.881]
- [x] Update Ch6 results table and §6.12 with CQ500 numbers for all 3 architectures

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
- [x] Add decision versioning (track engine version per decision) — `engine_version` field on result models
- [x] Fix case list endpoint: SQL COUNT() instead of fetching all records
- [x] Add composite DB indexes for analytics queries (7 indexes across cases, sessions, audit_logs)

**Robustness**:
- [x] Add session timeout/abandonment auto-detection
- [x] Add background sync dead-letter queue (max 3 retries)
- [x] Use existing pessimistic locking in telestroke routes
- [x] Add IndexedDB migration logic (schema version > 1)

### 6.5 Uncertainty Quantification (PhD Addition)

**Already done** (from earlier sessions):
- [x] ECE computation function (`evaluate.py:336-393`)
- [x] Per-subtype calibration function (`evaluate.py:727-760`)
- [x] Temperature scaling function (in Kaggle notebook — needs porting to production)
- [x] 4 calibration figures generated (ICH, ISLES, outcome, screening)
- [x] Ch2 §2.6.3 calibration theory written
- [x] Ch6 §6.9 calibration analysis written
- [x] Ch11 §11.9.1 UQ future work section written
- [x] 3 key references in bib (Gal2016, Lakshminarayanan2017, Guo2017)

**Phase A: Literature & References** (research only — no code):
- [x] Read & annotate key UQ papers: Kendall & Gal 2017 (epistemic vs aleatoric), Ovadia 2019 (UQ under dataset shift), Kompa 2021 (communicating uncertainty in medical ML), Angelopoulos & Bates 2021 (conformal prediction intro)
- [x] Find ICH-specific UQ papers: Gamble et al. 2024 (conformal prediction for ICH, arXiv:2401.08058)
- [x] Find selective prediction papers: Geifman & El-Yaniv 2017 (selective classification for DNNs)
- [x] Add ~15-20 verified references to `references.bib` (core UQ + medical imaging UQ + conformal prediction) — 15 new entries added (155→170 total)
- [x] Write literature review subsection (aleatoric vs epistemic taxonomy, methods comparison, medical imaging applications, conformal prediction) — expanded §5.5.14 + new §2.6.4

**Phase B: Core UQ Methods** (local — no GPU needed):
- [x] Create `src/stroke_engine/ml/uncertainty.py`:
  - `enable_mc_dropout(model)` — enable dropout layers while keeping batch norm in eval mode
  - `mc_dropout_predict(model, input, n_samples=20)` — N stochastic forward passes, return mean ± std
  - `tta_predict(model, input, transforms)` — test-time augmentation baseline (5 augmented versions)
- [x] Wire MC Dropout into `ICHInferenceService.predict_with_uncertainty()`
- [x] Wire MC Dropout into `LVOInferenceService.predict_with_uncertainty()`
- [x] Port temperature scaling from Kaggle notebook to `evaluate.py` and production inference
- [x] Implement Mondrian Conformal Prediction for 6 ICH subtypes (distribution-free coverage guarantees)
- [x] Add evaluation metrics: NLL, coverage-accuracy curves, conformal set size

**Phase C: Epistemic vs Aleatoric Decomposition** (may need fine-tuning):
- [x] Add aleatoric uncertainty head to DenseNet-121 (predict μ and σ² per class) — trained 6 epochs (early stop), best val AUROC 0.9704, test any 0.9753 / macro 0.9694
- [x] Decompose total uncertainty = epistemic (MC Dropout/ensemble disagreement) + aleatoric (learned variance) — v7 COMPLETE on Kaggle. Aleatoric fraction 99.4%, epistemic 9.7%; aleatoric 6× higher on incorrect predictions (0.570 vs 0.092); epistemic 8× higher on incorrect (0.061 vs 0.008). Results in `experiments/results/phase-c-aleatoric/uncertainty_analysis.json`.
- [x] Analyse: do high-aleatoric cases correspond to ambiguous/borderline ICH? — YES: incorrect predictions (n=5,928) show mean aleatoric 0.570 vs 0.092 for correct (n=108,575); subarachnoid and subdural subtypes show highest aleatoric uncertainty (0.119, 0.108) consistent with their imaging ambiguity. Figures in `thesis/figures/phase-c-aleatoric/`. §6.X written in Ch6.

**Phase D: Deep Ensembles** (needs Kaggle GPU):
- [~] Train 5 DenseNet-121 models with different random seeds — seed 42 ✅ (0.9743), seed 123 ✅ (any 0.9771, macro 0.9746), seed 456 skipped (Kaggle 500 on slug), seeds 789/1024 created via SDK but errored on CPU fallback — flip `enable_gpu:true` + deterministic CUDA probe, re-push when quota resets. 4-seed ensemble (42/123/789/1024) is plan of record.
- [~] Upload all 5 checkpoints to Kaggle dataset — seeds 42 + 123 uploaded (`rsna-ich-resnet50-checkpoint` dataset); 789/1024 pending re-run
- [ ] Implement ensemble prediction (mean + disagreement score)
- [ ] Ablation: ensemble size (3 vs 5) effect on uncertainty quality

**Phase E: Evaluation & Analysis** (needs trained models + data):
- [ ] In-distribution: ECE, NLL, Brier, reliability diagrams before/after temperature scaling
- [ ] OOD: uncertainty quality on CQ500 (does high uncertainty correlate with errors under domain shift?)
- [ ] Selective prediction: coverage-accuracy curves ("abstain on X% most uncertain → accuracy improves to Y")
- [ ] Per-subtype uncertainty (rare subtypes like EDH should show higher uncertainty)
- [ ] Failure mode characterisation: confidently wrong vs uncertain but correct (2×2 grid)
- [ ] Method comparison table: MC Dropout vs TTA vs Deep Ensembles vs Conformal Prediction
- [ ] MC Dropout ablation: number of passes (10, 20, 50)
- [ ] Computational cost benchmarks (inference time per method — relevant to SA resource constraints)

**Phase F: Decision Engine Integration** (local code):
- [x] Monte Carlo uncertainty propagation through benefit calculations
- [x] Sample from input distributions (LVO probability, time, ASPECTS)
- [x] Report 95% CI on expected utility per recommendation
- [x] Abstention threshold: "insufficient confidence" when CI spans multiple recommendations
- [x] Define confidence tiers for telestroke workflow (>0.95 auto-triage / 0.80–0.95 clinician review / <0.80 specialist referral)
- [x] Challenging case flagging: route high-uncertainty cases to hub specialist

**Phase G: Tests** (87 tests, all passing — `test_uncertainty.py` + `test_uncertainty_propagation.py`):
- [x] MC Dropout: variance > 0, mean in valid range, restores training state
- [x] TTA: variance > 0, custom transforms, includes original prediction
- [x] Temperature Scaling: calibrate reduces NLL, save/load roundtrip, clamping
- [x] Conformal prediction: empirical coverage ≥ nominal coverage, predict_set before calibration raises
- [x] Calibration metrics: NLL/ECE/Brier correct for known inputs, ECE in [0,1]
- [x] Selective prediction: coverage-accuracy curves, accuracy improves with abstention
- [x] Abstention: engine defers when stability < 0.6, overlapping CIs trigger defer
- [x] Confidence tiers: auto_triage ≥ 0.95, clinician_review ≥ 0.80, specialist_referral < 0.80
- [x] Specialist flagging: all three criteria tested (low tier, >2 recs, conservative with active)

**Phase H: Thesis Sections**:
- [x] Write §6.14 "Uncertainty Quantification for ICH Detection" (5 subsections: deterministic performance, aleatoric vs epistemic decomposition, uncertainty as error signal, selective prediction, SA deployment implications) — session 30
- [ ] Write §8.X "Uncertainty-Aware Decision Support" (engine integration + abstention + confidence tiers) — code done (`uncertainty_propagation.py`), thesis text missing
- [x] Update Ch2 background with UQ foundations — §2.5 written (MC-Dropout, deep ensembles, temperature scaling, Mondrian conformal, selective prediction) — session 32
- [x] Update Ch5 related work with UQ literature review — §5.5.14 expanded to 10 paragraphs — session 17
- [ ] Figures: reliability diagrams, coverage-accuracy curves, uncertainty histograms, epistemic vs aleatoric decomposition, conformal set sizes, method comparison table

**Dependencies**: A (now) → B (local) → C (local, may need fine-tuning) → D (Kaggle GPU) → E (needs B+C+D) → F (needs B) → G (alongside B–F) → H (last, needs all results)

### 6.6 Domain Adaptation (PhD Addition)

**Already done** (from earlier sessions):
- [x] Ch5 §5.5.13 literature review covering DANN, fine-tuning, TTA
- [x] CQ500 external validation baseline (ResNet-50: 0.856 AUROC, 0.117 gap from RSNA 0.973)
- [x] 3 key references in bib (Ganin2016, Wang2022, Stacke2021)

**Phase A: Literature & References** (research only):
- [x] Read key DA papers: Long 2015 (DAN), Sun 2016 (Deep CORAL), Tzeng 2017 (ADDA), Liang 2020 (SHOT — source-free DA), Wang 2021 (TENT), Wang 2022 (CoTTA — continual TTA)
- [x] Find medical imaging DA papers: Kamnitsas 2017 (brain lesion DA), Karani 2021 (TTA for medical segmentation), Bateson 2022 (source-free DA for medical segmentation)
- [x] Survey source-free DA literature (SHOT, AdaContrast) — key PhD differentiator vs vanilla DANN
- [x] Add ~10-12 verified references to `references.bib` — 11 added (Long2015, Sun2016, Tzeng2017, Liang2020, Wang2021TENT, Wang2022CoTTA, Kamnitsas2017DA, Chen2022AdaContrast, BenDavid2010, Karani2021, Bateson2022)
- [x] Write literature review subsection (DA taxonomy, source-free vs source-dependent, TTA, medical imaging applications) — expanded §5.5.13 with all methods

**Phase B: Shift Characterisation** (local analysis — needs CQ500 data):
- [x] Kaggle extraction notebook `experiments/notebooks/phase-b-shift/extract_features.ipynb` (8 cells: CUDA guard, path discovery, DenseNet-121 feature hook on `backbone.features`, RSNA stratified 5000-slice sample, CQ500 all-studies sample, NPZ output)
- [x] Local analysis script `experiments/ml_training/analyze_shift.py` (KL, JSD, Wasserstein-1 on HU histograms; label prevalence deltas; A-distance via LR domain classifier; t-SNE; 3 figures + JSON summary) — smoke-tested on synthetic NPZs
- [x] Run extraction on Kaggle — COMPLETE (`rsna-cq500-shift-features-v2`); NPZs in `experiments/notebooks/phase-b-shift/outputs/`
- [x] Quantify RSNA→CQ500 covariate shift: HU Jensen-Shannon = 0.010 (minimal intensity shift — both datasets use the same windowing)
- [x] Quantify label shift: RSNA 50% prevalence vs CQ500 42% — shift is modest at the slice level
- [x] t-SNE/UMAP of features colored by source domain — in `analyze_shift.py` output, committed `df01d15`
- [x] Compute A-distance: 1.90 (high — features are highly separable between domains; confirms shift is in the representation space, not the raw HU distribution)

**Phase C: Adaptation Methods** — all five implementations + PBS scripts committed; GPU runs pending CHPC data:
- [x] Deep CORAL — `src/stroke_engine/ml/da/coral.py` + `experiments/da/coral/run_coral.py` + `pbs/coral.pbs` + 78 tests (commit earlier)
- [x] DANN (Ganin 2015) — gradient reversal layer + domain classifier + lambda ramp — `ml/da/dann.py` + `experiments/da/dann/` + 69 tests (commit `258dd1b`); empirical test asserts in-loop domain accuracy drops to chance under GRL
- [x] SHOT (Liang 2020) — source-free IM loss + multi-label cluster-based pseudo-labelling + frozen classifier head — `ml/da/shot.py` + `experiments/da/shot/` + 71 tests (commit `143e967`); empirical test asserts target entropy drops >20%
- [x] TENT (Wang 2021) — BN-affine-only adaptation + multi-label diversity regulariser — `ml/da/tent.py` + `experiments/da/tent/` + 52 tests (commit `c25202f`); empirical test asserts entropy drops and conv/FC weights are byte-identical
- [x] CoTTA (Wang 2022) — augmentation-averaged teacher EMA + stochastic restoration + full-parameter adaptation — `ml/da/cotta.py` + `experiments/da/cotta/` + 59 tests (commit `749dead`); empirical test asserts no catastrophic forgetting and bounded student drift
- [x] Supervised fine-tuning baseline with varying labelled target samples (10/50/100/all) — COMPLETE (N=10: 0.742, N=50: 0.767, N=100: 0.795, N=all: 1.000 overfit)

**DA results so far (DenseNet-121, CQ500 target, updated session 36):**

Numbers for session 34 entries below are **slice-level AUROC** from the pre-fix evaluator; once the study-level evaluator landed (`evaluate_study_level`, commits `6feb1ec` / `1ebab12`, matches Ch6 external-validation protocol) the baseline DN121 is **0.832** on CQ500, not 0.734. New runs report study-level numbers only.

| Method | Config | CQ500 study-level AUROC | RSNA forgetting | Verdict |
|---|---|---|---|---|
| Baseline (no adaptation) | DN121 RSNA ckpt | 0.832 | 0.973 | reference |
| **CORAL** (epoch 6/7, 7262287) | λ=1.0, 7 ep, `num_workers=4` | **0.842** | (pending) | ✅ **+1.0 pp over baseline** — first method to improve |
| DANN (epoch 6/7, 7262288) | GRL λ-ramp, 7 ep | 0.822 | (pending) | ⚠️ -1.0 pp — slight negative transfer despite domain acc→0.50 |
| SHOT retuned (lr=1e-5, 3 ep) | source-free | 0.795 | (pending) | ~0.04 below baseline — retuning rescued v1's collapse |
| SHOT v1 (lr=1e-3) | slice-level from session 34 | 0.478 | 0.682 | ❌ catastrophic forgetting; retuned version fixes it |
| TENT v1 (lr=1e-3) | slice-level from session 34 | 0.591 | 0.738 | ❌ entropy↓ but AUROC↓; see retuned (queued 7262290) |
| Finetune (Kaggle P100 v3) | N=10, slice-level | 0.764 | — | pre-study-level eval; redo on CHPC (queued 7262293 with `--n-eval 2000`) |
| Finetune (Kaggle P100 v3) | N=50, slice-level | 0.787 | — | queued 7262294 |
| Finetune (Kaggle P100 v3) | N=100, slice-level | 0.805 | — | queued 7262295 |
| TENT retuned | lr=1e-5, single pass | — | — | queued 7262290 |
| CoTTA retuned | lr=1e-5, 1 ep | — | — | queued 7262291 |
| Finetune N=all | lr=1e-4, 10 ep | — | — | queued 7262292 |

Key findings:
1. **CORAL is the only unsupervised method to beat baseline** — moment-matching aligns feature distributions without adversarial instability.
2. **DANN's domain invariance hurts classification** — forcing domain accuracy to chance (0.50) via GRL discards some class-discriminative information. Known negative-transfer risk.
3. **Source-free/TTA methods with default lr=1e-3 catastrophically fail** — drift into confidently-wrong region. Matches Ovadia 2019. Retuning lr×100 rescues SHOT but still below baseline.
4. Both CORAL and DANN walltime-killed mid-eval after epoch 6 — per-epoch checkpoint fix (session 35) saved the weights. Eval recovered via CPU-only PBS serial job (7270344).

**Phase D: Evaluation & Analysis** (needs trained models + data):
- [ ] Method comparison table: baseline vs CORAL vs DANN vs SHOT vs TENT vs CoTTA vs fine-tuning (AUROC, gap-closed %, ECE, inference time)
- [ ] Per-ICH-subtype results before/after adaptation (rare subtypes like EDH should show larger shift)
- [ ] Calibration analysis: ECE and reliability diagrams before/after adaptation
- [ ] Data efficiency curves: how many unlabeled CQ500 samples needed for adaptation?
- [ ] Failure mode analysis: negative transfer (does adaptation on CQ500 hurt RSNA performance?)
- [ ] Computational cost benchmarks (training time, inference time, memory — SA resource constraints)

**Phase E: Simulated SA Scanner Shift** (controlled experiments):
- [ ] Design shift simulation matched to CQ500 empirical shift: Gaussian noise (σ = 10-30 HU), blur (kernel 3-7), HU offset (±50-100), resolution downsample
- [ ] Evaluate all methods on simulated shift
- [ ] Compare simulated vs real CQ500 results (validate simulation realism)

**Phase F: Clinical Impact** (local code):
- [ ] Run 208 synthetic cases through decision engine with baseline (0.856) vs adapted ICH model
- [ ] Report: how many treatment recommendations change with improved ICH detection?
- [ ] Integrate with §6.5 UQ — does adaptation improve or worsen calibration?

**Phase G: Tests**:
- [ ] Shift detection tests (divergence metrics flag known shifts)
- [ ] CORAL/DANN/SHOT produce models with lower A-distance than baseline
- [ ] Adapted model AUROC ≥ baseline on target domain
- [ ] No catastrophic forgetting: adapted model still reasonable on source domain
- [ ] CoTTA weight restoration prevents error accumulation over sequential batches

**Phase H: Thesis Sections**:
- [x] Write §6.15 "Domain Adaptation" (4 subsections: methods, experimental setup, results table, analysis, SA deployment implications) — session 38
- [x] Update Ch5 related work with source-free DA and TTA literature — §5.5.13 rewritten as full taxonomy — session 20
- [ ] Figures: t-SNE before/after, AUROC gap-closed bar chart, data efficiency curves, per-subtype heatmap, reliability diagrams
- [x] Key framing: "First comparison of modern DA methods (CORAL/DANN/SHOT/TENT/CoTTA) for ICH detection" — in §6.15 intro

**Dependencies**: A (now) → B (needs CQ500 data) → C (Kaggle GPU) → D (needs C) → E (parallel with D) → F (needs C) → G (alongside C–F) → H (last)

### 6.7 Federated Learning (PhD Addition)

**Already done** (from earlier sessions):
- [x] 3 key references in bib (McMahan2017, Li2019, Rieke2020)
- [x] Ch5 mentions federated learning in DA context

**Phase A: Literature & References** (research only):
- [x] Read key FL papers: McMahan 2017 (FedAvg), Li 2020 (FedProx), Li 2021 (FedBN — critical for medical imaging), Abadi 2016 (DP-SGD), Kairouz 2021 (FL survey)
- [x] Find medical imaging FL papers: Pati 2022 (FeTS, 71 institutions, Nature Comms), Sheller 2020, Dayan 2021 (EXAM COVID FL, Nature Medicine), Andreux 2020 (siloed FL histopathology)
- [x] Add ~8-10 verified references to `references.bib` — 8 added (Li2020FedProx, Li2021FedBN, Abadi2016, Kairouz2021, Pati2022FeTS, Sheller2020, Dayan2021, Andreux2020; total ~190)
- [x] Write literature review subsection (§5.5.fl: aggregation algorithms, medical imaging applications, privacy mechanisms, research gap) — expanded from 1 paragraph to full subsection with 5 paragraphs
- [x] Key framing: confirmed no published FL for ICH detection — genuine research gap

**Phase B: Data Partitioning & Setup** (local):
- [x] Partition RSNA by PatientID into 5 simulated "hospitals" (non-IID via Dirichlet α=0.5) — `DirichletPartitioner` in `src/stroke_engine/ml/federated.py`
- [x] Verify no patient overlap between partitions — tested in `test_federated.py`
- [x] Add scanner heterogeneity simulation: per-hospital CT protocol variations (HU offset ±50, noise σ 5-30, blur, resolution) — `ScannerHeterogeneitySimulator`
- [x] Implement custom FL simulator (no Flower dependency needed) — `FederatedSimulator` class with client sampling, local training, aggregation

**Phase C: Algorithm Implementation** (code done, Kaggle GPU needed for real training):
- [x] Implement FedAvg (McMahan 2017) — `aggregate_fedavg()`, tested
- [x] Implement FedProx (Li 2020) — `FedProxLoss` proximal regularisation, tested
- [x] Implement FedBN (Li 2021) — `aggregate_fedbn()` excludes BN params, tested with DenseNet-121 naming
- [x] FL CLI entrypoint at `experiments/fl/run_fl.py` (session 34, commit `eb60b46`) — wraps FederatedSimulator, partitions RSNA via DirichletPartitioner, outputs `meta.json`/`history.json`/`metrics.json`/`final.pth`
- [x] CHPC PBS wrapper `experiments/fl/pbs/fl_lengau.pbs` + driver `queue_fl_sweep.sh` (algo/privacy/heterogeneity/all presets)
- [~] Generate convergence curves (AUROC vs communication rounds for each algorithm) — FedAvg α=0.5 queued on CHPC (7262296); FedProx + FedBN queue as slots free. Each round now saves `round<NN>.pth` for walltime-kill recovery (commit `77a097c`).

**Phase D: Privacy** (code done, Kaggle GPU needed for sweep):
- [x] Implement DP-SGD (gradient clipping + calibrated noise) — `DPSGDWrapper` (legacy approximate) + `OpacusDPSGDEngine` (formal per-sample + RDP accountant, session 29)
- [x] Privacy budget computation (advanced composition bound) — `compute_epsilon()`
- [ ] Privacy budget sweep: DP noise ∈ {0.0, 0.5, 1.0, 2.0} — not yet queued this session (queue at cap); will submit via `queue_fl_sweep.sh privacy` as slots free. Opacus RDP accountant translates noise_multiplier → realised ε per client.
- [ ] Plot privacy-accuracy tradeoff (AUROC vs ε, per ICH subtype)
- [ ] Report: "Privacy budget required to maintain AUROC ≥ 0.90" (clinically acceptable threshold)
- [x] Implement secure aggregation baseline (zero-privacy-budget comparison) — `SecureAggregator` pairwise-seeded masks (Bonawitz-simplified), session 29

**Phase E: Communication Efficiency** (needs Kaggle GPU):
- [x] Implement partial client participation (client_fraction parameter in FederatedSimulator)
- [x] Implement top-k gradient compression (k = 1%, 10%, 100%) — `TopKCompressor` with error-feedback residuals + bytes/density telemetry, session 29
- [ ] Report: MB uploaded per client, rounds to convergence

**Phase F: Evaluation & Analysis**:
- [ ] Baselines: centralized (oracle), local-only (no federation), federated IID
- [ ] Algorithm comparison: FedAvg vs FedProx vs FedBN (AUROC, per-subtype, ECE)
- [ ] Heterogeneity sweep: α = 0.1, 0.5, 1.0, ∞ (label imbalance + scanner variation)
- [ ] Fairness analysis: per-hospital AUROC (min/max/std dev, worst-hospital performance)
- [ ] Per-ICH-subtype results (rare subtypes under non-IID — does EDH suffer more?)
- [ ] Convergence: rounds to 95% of final AUROC (efficiency metric)
- [ ] Computational cost: training time, communication overhead per method

**Phase G: POPIA Compliance** (research done, writing deferred):
- [x] POPIA compliance mapping table researched: data localisation → minimisation (§10-12), DP-SGD → security safeguards (§19, partial), SA-only federation → transborder (§72)
- [x] Compared to GDPR-FL literature (Rieke 2020) — FL addresses both GDPR Art.5(1)(c) and POPIA §10-12 data minimisation
- [~] NHI Act implications — NHI Act URL returns 404, provisions unverifiable; softened to general "NHI legislation"
- [ ] Write POPIA mapping table for thesis (deferred to Phase I)

**Phase H: Tests** (51 tests, all passing):
- [x] No patient overlap across partitions (data integrity) — `test_no_patient_overlap`, `test_all_patients_assigned`
- [x] DP noise correctly calibrated (verify gradient norms clipped) — `test_gradient_clipping`, `test_higher_noise_lower_epsilon`
- [x] FedBN local batch norm excluded from aggregation — `test_fedbn_excludes_bn_params`
- [x] Convergence: loss decreases over rounds — `test_loss_decreases_over_rounds`, `test_fedavg_fedprox_fedbn_all_converge`
- [x] FedProx penalty correct — `test_identical_models_zero_loss`, `test_diverged_models_positive_loss`
- [ ] Federation correctness: federated AUROC within 3% of centralized — needs Kaggle training results

**Phase I: Thesis Sections**:
- [x] Write §6.16 "Federated Learning" (5 subsections: methods, experimental setup, results tables, analysis, SA deployment implications) — session 38
- [x] Update Ch5 related work with FL literature — §5.5.fl full subsection (5 paragraphs) — session 21
- [ ] Figures: convergence curves, privacy-accuracy tradeoff, per-hospital AUROC bar chart, heterogeneity heatmap, POPIA mapping table
- [x] Key framing: first FL on ICH, POPIA compliance context — in §6.16 intro + analysis

**Dependencies**: A (now) → B (local) → C (Kaggle GPU) → D+E (parallel with C) → F (needs C+D+E) → G (parallel, research) → H (alongside C–F) → I (last)

### 6.8 Formal Decision Theory (PhD Addition)

**Already done** (from earlier sessions):
- [x] Ad-hoc benefit calculations in engine.py (base_p_good, sich_penalty, etc. — to be replaced)
- [x] 208 synthetic test cases for comparison
- [x] IST outcome model (LR, AUROC 0.786) provides P(outcome|treatment, patient)

**Phase A: Literature & References** (research only): ✅
- [x] Read key decision theory papers: Hunink 2014, Post 2001, Eckman 2015, Vickers & Elkin 2006
- [x] Read MDP/clinical papers: Schaefer 2005 (MDPs in medical decision making)
- [x] Read cost-effectiveness: Sandercock 2004 (IST cost-effectiveness), McMeekin 2015
- [x] Add 12 verified references to `references.bib` (HongSaver2009, Vickers2006, Hunink2014, Post2001, Eckman2015, Sandercock2004, Schaefer2005, McMeekin2015, vonNeumann1944, Puterman1994, WHO2003, Rankin1957)
- [x] Write literature review subsection §2.7 (EU theory, MDPs, CEA, VOI — ~500 words)

**Phase B: Utility Model** (local code): ✅
- [x] Define outcome states based on mRS: MRS IntEnum (0-6) with 7-level granularity
- [x] Implement mRS-based utility weights from Hong & Saver 2009 (published values, Stroke 40:3828-3833)
- [x] Evidence-based transition probabilities: conservative (NINDS/IST), tPA (Emberson 2014 ORs), EVT (HERMES OR 2.49), bridging (IMS-III/EXTEND-IA)

**Phase C: Expected Utility Framework** (local code): ✅
- [x] Implement EU maximisation: ExpectedUtilityCalculator with argmax_a Σ U(s) × P(s|a,x) for 4 actions
- [x] Replace ad-hoc benefit calculations in engine.py with EU-based recommendations (Emberson ORs, exponential EVT decay)
- [x] Implement Decision Curve Analysis (Vickers 2006) — net benefit at different threshold probabilities

**Phase D: Value of Information** (local code): ✅
- [x] Implement Expected Value of Perfect Information (EVPI) for key uncertain inputs
- [x] Calculate VOI for specific clinical decisions: CTA (LVO detection), MRI DWI-FLAIR (onset timing), ASPECTS (tissue viability)
- [x] Report: which additional tests have highest information value for the decision?

**Phase E: Cost-Effectiveness** (local code + research): ✅
- [x] SA-specific cost data in ZAR: tPA (R30k), EVT (R150k), bridging (R170k), conservative (R5k), transfer (R3k + R15/km), ICU (R15k/day)
- [x] QALY calculation from mRS distributions with age-based life expectancy and 3% discount
- [x] ICER calculation with dominance detection
- [x] Cost-effectiveness frontier (non-dominated strategies, extended dominance)
- [x] WTP thresholds: WHO GDP-based (R70k conservative, R130k standard, R210k generous)

**Phase F: MDP Formulation** (local code): ✅
- [x] State space: severity(4) × time(5) × facility(3) × imaging(4) × treatment(5) ≈ 1200 states
- [x] 8 actions: treat_tpa, treat_evt, treat_bridging, conservative, transfer, image_ct, image_cta, wait
- [x] Value iteration with convergence threshold 1e-4, discount 0.99
- [x] Policy comparison: compare_mdp_eu() — MDP captures sequential decisions (image→treat) vs EU single-shot

**Phase G: Formal Properties & Sensitivity**: ✅
- [x] Monotonicity verification (NIHSS, time, LVO probability) with counterexample detection
- [x] Stochastic dominance verification across case grid
- [x] Independence of irrelevant alternatives (IIA) — ~89% empirical (numerical precision effects)
- [x] Sensitivity analysis: 12 parameters varied ±20%, recommendation change tracking
- [x] Tornado diagram data: sorted by EU swing magnitude

**Phase H: Tests**: ✅
- [x] 70 tests: MRS utilities, outcome distributions, transition model, EU calculator, EVPI, VOI, DCA, clinical coherence
- [x] 31 tests: cost-effectiveness (QALY, ICER, frontier, WTP, dominance, edge cases)
- [x] 26 tests: MDP (state space, transitions, value iteration, policy, comparison)
- [x] 26 tests: formal properties (monotonicity, dominance, IIA, sensitivity, tornado)
- [x] Total: 153 dedicated decision theory tests

**Phase I: Thesis Sections**: ✅
- [x] §8.16 "Formal Decision-Theoretic Framework" (~2000 words, 9 subsections: utility model, transitions, EU maximisation, VOI, cost-effectiveness, MDP, formal properties, sensitivity, DCA)
- [x] §2.7 "Decision Theory Foundations" (~500 words, 4 subsections: EU theory, MDPs, CEA, VOI)
- [x] Updated Ch8 Summary to cover full decision-theoretic framework
- [ ] Figures: decision tree diagram, cost-effectiveness frontier, tornado diagram (deferred — need visualizer agent)

### 6.9 CHW Mobile Tool (PhD Addition)

**Already done** (from earlier sessions):
- [x] Offline PWA infrastructure (service worker, IndexedDB, background sync, DLQ) — in main app
- [x] References: Osei2021 (mHealth in LMIC), Mohammed2022 (PWA in Africa), WHO2019CVD
- [x] Glucose mimic detection in TriageCase (§6.3)

**Phase A: Literature & Design Rationale** (research only):
- [x] Review CHW stroke screening evidence: confirmed research gap — no published CHW-specific stroke screening tools (Botha et al. found undertrained, Sylaja 2024 post-stroke only)
- [~] Review SA CHW mHealth literature: Watkins 2018, Leon 2015, Gaziano 2017 could not be verified via web search — existing refs Osei2021, Peer2013 used instead
- [x] Review design methodology: Thomas 2023 (Vinyasa Tool, JMIR) identified for UCD in LMIC mHealth
- [ ] Add ~8-10 verified references to `references.bib` — partial (Thomas 2023 identified, Botha et al. needs full citation)
- [x] Write design requirements specification: FAST over BEFAST for lay workers (paramedic-validated, no evidence CHWs can administer BEFAST)
- [x] Document regulatory pathway: SAHPRA Class IIa (SAHPRA2025 + IMDRF2014 already in bib), community screening may qualify for Class I

**Phase B: Clinical Logic** (local code):
- [x] `CHWScreeningCase` + `CHWScreeningResult` + `CHWReferralTier` + `CHWMimicFlag` Pydantic models — `src/stroke_engine/core/models.py`
- [x] `CHWScreeningEngine` with simplified 3-item FAST — `src/stroke_engine/decision/chw_screening.py`
- [x] Critical vitals: BP (crisis detection >180/110), optional glucose (hypo <3.0 mmol/L)
- [x] Protocol-based referral logic:
  - IMMEDIATE: FAST+ <6h + BP stable → call ambulance
  - URGENT: FAST+ 6-24h OR unknown onset OR BP crisis → same day
  - ROUTINE: recurrent TIA-like episodes → this week
  - SAFETY_NET: uncertain/incomplete → 48h
- [x] Stroke mimic flags: hypoglycaemia, seizure history, Bell's palsy, migraine with aura
- [x] Patient consent workflow (verbal consent logging, warning if missing)
- [x] Exported via `decision/__init__.py` — `CHWScreeningEngine`, `evaluate_chw_screening`

**Phase C: Prototype PWA** (local code):
- [x] Offline PWA template — `src/stroke_engine/ui/templates/chw_screening.html` (standalone, green theme)
- [x] PIN authentication + 15-min session timeout + audit logging — `static/js/chw-app.js`
- [x] Multi-language i18n (en, af, xh, zu) — `static/js/chw-i18n.js` (63 keys × 4 languages)
- [x] IndexedDB storage + sync status indicator — CHWScreeningDB with screenings + auditLog stores
- [x] API endpoints — `POST /api/v1/chw/screen` + `POST /api/v1/chw/sync` in `api/routes/chw.py`
- [x] UI route — `/chw/screen` in `ui/routes.py`

**Phase D: Evaluation Framework** (FUTURE WORK — designed, not executed):
- [x] Design usability evaluation protocol: SUS survey (Brooke 1996), task completion (target 90%), error rate, 5-8 CHWs, 3 simulated scenarios
- [x] Design pilot study: 2 PHC clinics, 6 weeks, primary outcome = proportion presenting <4.5h, sample size 100 screenings
- [x] Cost model: device R2,500, data R99/mo, CHW time R45/hr, total pilot ~R25k, ~R52/screening
- [x] DHIS2 integration plan: REST API push to tracker program, daily batch, POPIA-compliant aggregated data
- [x] Training materials outline: 1-day (6h) programme, 8 modules, competency assessment, monthly refreshers
- [x] All of Phase D explicitly labeled as **FUTURE WORK** — `experiments/chw_evaluation_framework.py`

**Phase E: Tests** (96 tests total, all passing):
- [x] FAST scoring: 71 unit tests — all referral tiers tested with known cases (`tests/unit/test_chw_screening.py`)
- [x] Mimic detection: hypoglycaemia, seizures, Bell's palsy, migraine flagged correctly
- [x] Referral protocol: IMMEDIATE/URGENT/ROUTINE/SAFETY_NET assigned correctly based on timing + vitals + FAST
- [x] Consent: screening produces warning without consent but still completes (does not block)
- [x] API integration: 16 tests for /screen and /sync endpoints (`tests/integration/test_chw_api.py`)
- [x] i18n: 9 tests verifying all 4 languages have identical key sets (`tests/unit/test_chw_i18n.py`)

**Phase F: Thesis Sections**:
- [x] Write §8.15 "Community Health Worker Screening Engine" — evidence gap, FAST over BEFAST rationale (Harbison2003), 4-tier referral, mimic detection, consent, evaluation (87 tests)
- [x] Write §9.8 "Community Health Worker Mobile Tool" — standalone PWA, PIN auth, 4-language i18n, IndexedDB offline+sync, SAHPRA Class IIa classification
- [x] Write §11.9.3 "Future Work: CHW Evaluation and Deployment" — expanded from 1 paragraph to 5 subsections: SUS usability (Brooke1996), pilot study (2 clinics, 6 weeks), cost model (~R52/screening), DHIS2 integration, training programme
- [x] Updated Ch8 Summary: "five engines" → "six engines", added CHW engine sentence
- [x] Updated Ch9 Summary: added CHW mobile tool sentence
- [x] Added 4 references to bib: Harbison2003, Brooke1996, WHO2006STEPS, Sarfo2018
- [ ] Figures: app screenshots, referral flowchart, FAST assessment diagram (deferred — requires running app and screenshot capture)

**Dependencies**: A-F DONE. Figures deferred to §6.10.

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

### 6.10.1 Cross-Chapter Coverage Balance (supervisor feedback, 2026-04-28)

Supervisor (Dr Ngxande) flagged that Ch6 jumps into the ML pipeline without explaining haemorrhagic stroke pathophysiology. Follow-up audit (session 26) found seven coverage gaps where background chapters (Ch2/3/4/5) and methods/results chapters (Ch6–10) are unevenly weighted across the nine system components. Two patterns emerge: (a) **implementation-heavy, background-light** — built and evaluated but Ch2–5 don't set them up (haemorrhagic detection, CHW tool, telestroke platform, outcome prediction); (b) **background-heavy, implementation-light** — reviewed in Ch2/Ch5 but results not yet reported (UQ, DA, FL), which reflects genuinely incomplete work that is still GPU-quota-blocked (see §6.0).

**Background additions (Ch2/Ch4/Ch5 — pure writing, no GPU):**
- [x] Ch4 §4.1.7 — haemorrhagic stroke pathophysiology subsection (session 27): mechanism, RSNA 5-subtype taxonomy, aetiology, ICH score, haematoma expansion, INTERACT2/ATACH-2, STICH/STICH II, ~40% 30-day mortality
- [x] Ch4 §4.2.9 — SA community health worker programme subsection (session 27): WBOT strategy, SSA stroke incidence, SA internet penetration, MomConnect precedent, mHealth feasibility
- [x] Ch5 §5.5.16 — ML outcome prediction subsection with comparison table (session 27): iScore, PLAN, ASTRAL, Heo 2019; integer-score vs ML rationale; IST dataset motivation
- [x] Ch2 §2.7b — distributed-systems primitives subsection (session 27): WebSocket (RFC 6455), PWA (service workers + IndexedDB), WebRTC/Jitsi
- [x] Ch7 — clinical motivation opening (session 27): penumbra concept, DEFUSE-3, DAWN, WAKE-UP
- [x] Ch6 — clinical motivation opening (session 27): cross-references §4.1.7
- [x] references.bib — 22 new entries with DOI/PMID (Hemphill, Greenberg, INTERACT2, ATACH-2, STICH/II, vanAsch, Barron, Schneider, Akinyemi, IST1997, IST3, Saposnik, vanSwieten, Fette, W3C WebSockets/SW/IndexedDB/WebRTC, Jitsi, Astrup, CampbellKhatri2020)

**Methods/results gaps reflecting incomplete work (tracked elsewhere, cross-referenced here):**
- UQ implementation gap (Ch6/Ch7 report TTA + temperature scaling only, not MC dropout / conformal prediction) — code exists (`ml/uncertainty.py`); experiments blocked on §6.5 Phase C+D+E Kaggle GPU quota
- Domain adaptation gap (Ch6 measures shift but no adaptation applied) — blocked on §6.6 Phases C–F (needs Phase B NPZs → GPU training)
- Federated learning gap (no FL results chapter; only Ch5 review) — `federated.py` built; experiments blocked on §6.7 Phases E–F
- CHW field evaluation (no usability/pilot results) — deferred to future work per §6.9 Phase F + §11.9.3

**Framing fix (thesis-wide):**
- [ ] Ch1 — add a short "Scope and Completeness" paragraph distinguishing completed work (detection, decision engines, platform, CHW tool, UQ/DA/FL modules as engineering artefacts) from in-progress experimental validation (MC/conformal results, DA trained models, FL cross-site runs) — so the examiner knows upfront which sections report full results vs. which report design + future experiments

**Dependencies**: Background additions are independent and can proceed now. Results gaps remain gated on GPU quota (§6.0). Do these before §6.11 final polish.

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
kaggle kernels status jaimekruger/rsna-architecture-comparison-winner-ablation
kaggle kernels status jaimekruger/rsna-ich-aleatoric-uncertainty-eval
kaggle kernels push -p experiments/notebooks/phase-c-aleatoric
kaggle kernels push -p experiments/notebooks/phase-b-shift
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
| 16 | 2026-04-13 | PhD roadmap expansion. Researched and validated §6.5–6.9 against current literature standards, then rewrote all 5 sections as detailed phased plans. §6.5 UQ: added TTA, epistemic/aleatoric decomposition, Mondrian conformal prediction, dropped redundant Platt scaling. §6.6 DA: SHOT (source-free) as primary contribution over vanilla DANN, added CoTTA, Deep CORAL, shift characterisation, clinical impact evaluation. §6.7 FL: added FedBN (scanner heterogeneity), fairness analysis, communication efficiency, adjusted privacy sweep. §6.8 Decision Theory: mRS-based utilities (Post 2001), added VOI analysis, cost-effectiveness for SA, dropped POMDP. §6.9 CHW: replaced BEFAST with 3-item FAST, added regulatory pathway, evaluation framework (deferred to future work), protocol-based referral. Each section now has already-done items, lettered phases with dependencies, and thesis framing. No code changes — planning only. |
| 17 | 2026-04-14 | §6.5 Phase A complete (UQ literature & references). Added 15 verified bib entries (155→170): Kendall2017, Ovadia2019, Kompa2021, Angelopoulos2023, Gamble2024, Geifman2017, Naeini2015, Vovk2005, Romano2020, ElYaniv2010, Leibig2017, Blundell2015, Mukhoti2018, Jungo2020, Mehrtash2020. Expanded Ch5 §5.5.14 from 4 to 10 paragraphs: epistemic vs aleatoric taxonomy, UQ under dataset shift (Ovadia benchmark), medical imaging UQ applications, conformal prediction (Vovk→Romano→Gamble), selective prediction/abstention, clinical communication. Added new Ch2 §2.6.4 Uncertainty Decomposition (epistemic vs aleatoric foundations). 1083 tests, 86% coverage. |
| 18 | 2026-04-20 | §6.5 Phase B complete (Core UQ Methods). Created `src/stroke_engine/ml/uncertainty.py` (206 lines): MC Dropout (`enable_mc_dropout`, `mc_dropout_predict`), TTA (`tta_predict` with 5 CT-appropriate augmentations), `TemperatureScaling` (LBFGS optimiser, save/load), `MondrianConformalPredictor` (per-class coverage with finite-sample correction), evaluation metrics (NLL, ECE, Brier, selective prediction curves). Wired `predict_with_uncertainty()` into `ICHInferenceService` and `LVOInferenceService` (lazy imports, try/finally eval restore). Ported temperature scaling to `experiments/ml_training/evaluate.py` with `--calibrate` CLI flag + 21 new tests. CQ500 external validation notebook debugged (7 versions: fixed dataset mount paths, JPEG Lossless codec, CUDA P100 compat) — running on Kaggle v7. 1104 tests, 83% coverage. |
| 19 | 2026-04-20 | §6.5 Phase F complete (MC uncertainty propagation through decision engine: uncertainty_propagation.py, ConfidenceTier/UncertaintyResult models, evaluate_with_uncertainty() method, 54 new tests, 1158 total). CQ500 external validation complete: DenseNet-121 0.832 [0.782, 0.881], EfficientNet-B3 0.833 [0.781, 0.881] — surprising domain shift inversion (higher-capacity models drop more). Ch6 updated with all 3 architectures on CQ500. Figures copied. |
| 20 | 2026-04-20 | §6.6 Phase A complete (DA literature). Added 11 verified refs (Long2015/DAN, Sun2016/CORAL, Tzeng2017/ADDA, Liang2020/SHOT, Wang2021TENT, Wang2022CoTTA, Kamnitsas2017DA, Chen2022AdaContrast, BenDavid2010, Karani2021, Bateson2022). Rewrote §5.5.13 as concise technical survey (~790 words, covers taxonomy: source-dependent → source-free → TTA). De-AI style pass across Ch2, Ch5, Ch6, Ch8 (~36 edits: removed editorial commentary, AI filler, over-explanation, first-person, narrative scaffolding). Established thesis style guide in memory. §6.5 C+D still running on Kaggle. |
| 21 | 2026-04-21 | Kaggle triage: Phase C+D both timed out (12h limit). Pulled salvageable output — Phase C training complete (aleatoric DenseNet-121: any 0.9753, macro 0.9694, checkpoint saved), Phase D seed 42 complete (AUROC 0.9743, checkpoint saved). Analysed bottlenecks and applied speedups: cached patient split CSV (saves 30 min/notebook), AMP mixed precision (~30% faster), batch 128 (was 64). Kept ImageNet init for ensemble diversity. Built 6 notebooks: split-cache (CPU), Phase C eval-only (loads checkpoint, 20 MC passes, no training), 4× Phase D single-seed (123/456/789/1024). Uploaded aleatoric + ensemble_seed42 checkpoints to Kaggle dataset. Pushed split-cache + Phase C eval + seed 123 (max 2 GPU sessions); seeds 456/789/1024 queued. §6.7 Phase A complete: FL literature review — 8 verified refs added (Li2020FedProx, Li2021FedBN, Abadi2016, Kairouz2021, Pati2022FeTS, Sheller2020, Dayan2021, Andreux2020; ~190 total). Expanded Ch5 FL from 1 paragraph to full §5.5.fl subsection (5 paragraphs: aggregation algorithms, medical imaging applications, privacy mechanisms, research gap). Confirmed no published FL for ICH — genuine gap. §6.5 Phase G: 87 UQ tests (uncertainty.py 98% cov, uncertainty_propagation.py 99% cov). §6.7 Phases B-D+G-H: Complete FL module (`federated.py`, 270 lines) — DirichletPartitioner, ScannerHeterogeneitySimulator, FedAvg/FedProx/FedBN aggregation, DP-SGD, FederatedSimulator. 51 FL tests all passing. POPIA compliance researched. Kaggle FL training notebook built. Thesis framing discussed — clinical pathway structure agreed (prehospital→detection→confidence→decision→routing→outcomes). §6.9 Phases A-F complete: CHW screening engine (CHWScreeningEngine, 4-tier FAST-based referral, mimic detection, consent workflow — 71 unit tests). CHW PWA (standalone template, PIN auth, 15-min timeout, IndexedDB, sync indicator, 4-language i18n). API endpoints (POST /api/v1/chw/screen + /sync — 16 integration tests). i18n completeness tests (9 tests, 63 keys × 4 languages). Evaluation framework designed as future work (SUS usability, pilot study, cost model, DHIS2, training materials). CHW stroke screening confirmed as research gap. Phase F thesis sections: §8.15 CHW Screening Engine (~400 words, FAST rationale, 4 tiers, mimic detection, consent, evaluation), §9.8 CHW Mobile Tool (~350 words, PWA architecture, i18n, offline sync, SAHPRA classification), §11.9.3 expanded from 1 paragraph to 5 subsections (SUS study, pilot design, cost model, DHIS2, training). Ch8+Ch9 summaries updated "five→six engines". Added 4 bib entries (Harbison2003, Brooke1996, WHO2006STEPS, Sarfo2018). Figures deferred. 1392 tests, 88% coverage. |
| 22 | 2026-04-21 | §6.8 Formal Decision Theory: ALL 9 PHASES COMPLETE (A-I). Created `decision_theory.py` (~1800 lines): MRS IntEnum + Hong & Saver 2009 utilities, TransitionModel (Emberson 2014 ORs, HERMES OR 2.49, exponential EVT decay), ExpectedUtilityCalculator (EU maximisation, dominance), EVPI/VOI (CTA/MRI/ASPECTS), DCA (Vickers 2006), SA cost-effectiveness (ZAR costs, QALY, ICER, frontier, WTP thresholds), MDP (~1200 states, value iteration, policy comparison with EU), formal properties (monotonicity, dominance, IIA, sensitivity ±20%, tornado diagrams). Replaced ad-hoc benefit calculations in engine.py. Fixed EVT linear decay bug → exponential. 12 new bib entries (HongSaver2009, Vickers2006, Hunink2014, vonNeumann1944, Puterman1994, etc.). Thesis: §8.16 (~2000 words, 9 subsections), §2.7 (~500 words, 4 subsections), Ch8 Summary updated. 153 dedicated decision theory tests (4 test files). 1545 tests, 89% coverage. |
| 23 | 2026-04-21 | Kaggle push: fixed aleatoric eval metadata slug (kernel-metadata.json id mismatch → 409 conflict), pushed v2 successfully. Seed 123 still RUNNING, split cache COMPLETE. Discovered Kaggle CLI v2.0.0 can't create new notebooks via `push` — seeds 456/789/1024 need web UI creation first. |
| 25 | 2026-04-22 | Code review sprint (continuation). 4-agent team triaged 35 findings (4 P0 / 13 P1 / 18 P2) across webapp + ML — consolidated in `docs/CODE_REVIEW_TRIAGE.md`. Spawned parallel fix streams (A: server auth/security/data integrity; B: frontend JS/UI; C: ML; D: verification). Fixes landed: JWT/CSRF hardening, demo_mode gating, specialist-only cleanup endpoint, WebSocket no-dev-fallthrough, pessimistic locking, DPSGDWrapper→ApproximateDPSGDWrapper rename + back-compat alias, FedBN BN-key exclusion, SOP[:6] PatientID audit (Kaggle canonical split already correct). Tests: 26 regressions → 0. Fixed test fixtures to match new security defaults (test_auth_routes demo_mode fixture, test_session_timeout_api specialist header, test_telestroke_websocket API-key fixture + helper). Fixed `is_batch_norm_param` to detect `running_mean`/`running_var`/`num_batches_tracked` suffixes so `nn.Sequential`-indexed BN state is correctly excluded from FedBN aggregation. `aggregate_fedbn` now also skips these buffers defensively and the sim loads with `strict=False`. 1545 tests pass, 89% coverage (unchanged). Thesis + Playwright e2e deferred per user scope. |
| 26 | 2026-04-28 | Supervisor feedback triage. Dr Ngxande flagged Ch6 missing haemorrhagic pathophysiology + asked for restructure with reproducibility detail moved to appendix. Ran cross-chapter coverage audit on Ch1–Ch11 × 9 components — found 7 concrete gaps (2 known, 5 new). Pattern: (a) implementation-heavy / background-light (haemorrhagic detection, CHW, platform, outcome prediction) — need Ch2/Ch4/Ch5 framing; (b) background-heavy / results-light (UQ, DA, FL) — reflects genuinely incomplete GPU-blocked experiments, not oversight. Added §6.10.1 to MASTER_STATUS roadmap with 5 background-fix items (Ch4 haemorrhagic subsection, Ch4 CHW programme, Ch5 outcome prediction, Ch2 distributed-systems, Ch7 clinical intro) + framing fix (Ch1 scope note) + cross-refs to GPU-blocked items. Agreed parallel 10-section template for component chapters (Ch6/7/8/9): motivation → data → methods → training → eval → results → external val → interpretability → limitations → summary. Wrote `docs/THESIS_STRUCTURE_NOTES.md` as companion plan doc. Drafted supervisor overview in Jaime's voice (chapter-by-chapter "what's in it" + "still to do" list). Memory updated: `project_thesis_structure.md` + MEMORY.md index. No code changes, no tests run. |
| 27 | 2026-04-28 | §6.10.1 background gaps CLOSED (5/5 + bonus Ch6 motivation). Wrote: Ch4 §4.1.7 haemorrhagic pathophysiology (ICH subtypes, aetiology, ICH score, haematoma expansion, INTERACT2/ATACH-2, STICH/II, ~40% 30-day mortality); Ch4 §4.2.9 CHW programme (WBOT, SSA stroke incidence, SA internet penetration, MomConnect, mHealth); Ch5 §5.5.16 ML outcome prediction with comparison table (iScore/PLAN/ASTRAL/Heo 2019 + IST motivation); Ch2 §2.7b distributed-systems primitives (WebSocket RFC 6455, PWA service workers + IndexedDB, WebRTC/Jitsi); Ch7 clinical motivation (penumbra, DEFUSE-3, DAWN, WAKE-UP); Ch6 clinical motivation (cross-ref §4.1.7). Appended 22 bib entries, all with DOI or PMID verified — no fabricated refs. Subagent writer team hit per-invocation tool-use caps mid-exploration; switched to direct in-context edits. Fixed pre-existing `\argmax` undefined-control-sequence bug via `\DeclareMathOperator*` in main.tex (also resolves 3 Ch8 uses). Full thesis compile clean: 120 pages, 0 undefined citations. main.tex reverted to Ch6-only for supervisor review. Zero em-dashes / AI-filler in new content (grep-verified). No code changes; 1545 tests, 89% coverage unchanged. |
| 28 | 2026-04-28 | CHPC Lengau onboarding. Confirmed no portal API on users.chpc.ac.za (Django info site only). First SSH login to `lengau.chpc.ac.za` as `jkruger2`; added `Host lengau` alias to `~/.ssh/config`. Mapped cluster environment: PBS Pro scheduler (NOT Slurm — qsub/qstat/qdel), programme code `CSCI1856` required on every `#PBS -P`, active GPU queue `gpu_1` (1×V100, 10 CPU, 12h walltime, max 4 running/10 queued per user), CPU queues `serial/smp/normal/bigmem` open. Storage: `/home/jkruger2` small + `/mnt/lustre/users/jkruger2` (symlink `~/lustre`) on 3.9 PB pool for datasets/envs. Loaded `chpc/python/anaconda/3-2024.10.1` (Python 3.12); pip-installed PyTorch 2.6.0+cu124 + torchvision + scikit-learn/pandas/pydicom/matplotlib/tqdm into user site. Wrote GPU test `~/lustre/jobs/gpu_test.pbs` via heredoc (nano mishap on first attempt — user pasted follow-up commands into editor; resolved via `cat > … <<'EOF'`). **GPU access BLOCKED**: `qsub gpu_test.pbs` returns "Unauthorized Request", `groups` shows only `jkruger2` (not `gpu`) — need Samuel Mathekga to add user to `gpu` Unix group. CPU queue confirmed working (serial job 7222517.sched01 accepted). Drafted email to Samuel (cc Ngxande). New memory: `reference_chpc.md` captures full setup + PBS template + gotchas. No code changes, 1545 tests unchanged. |
| 29 | 2026-04-29 | FL hardening + CORAL implementation + platform module. Audited existing ML code: `federated.py` (724 lines, 97 tests, 98% coverage) already had FedAvg/FedProx/FedBN/Dirichlet/ScannerSim; `uncertainty.py` (634 lines, 99% coverage) already had MC Dropout/TTA/Temperature/Mondrian conformal/ECE. Closed 3 FL gaps: (1) `OpacusDPSGDEngine` for formal per-sample DP-SGD + RDP accountant replacing approximate aggregate-clip (kept as `dp_mode="approximate"` fallback); auto-replaces BN with GroupNorm via `ModuleValidator.fix`; `FederatedSimulator.train_round` records per-client ε in round history. (2) `TopKCompressor` for comms-efficient FL with error-feedback residuals (Karimireddy 2019), `FederatedSimulator(compressor=...)` routes aggregation through delta-space; FedBN incompatible (explicit error). (3) `SecureAggregator` pairwise-seeded-mask cancellation (Bonawitz-simplified, no DH/Shamir/dropout-recovery — documented as MSc-scope placeholder); equivalence test proves masked FedAvg produces numerically-identical global state to plain FedAvg. Added `opacus>=1.4` to `[ml]` extra in pyproject.toml. Built shared platform module `src/stroke_engine/ml/platform.py` (Kaggle/CHPC/local auto-detect via `/kaggle/input`, `PBS_JOBID`, hostname prefix; `STROKE_ENGINE_PLATFORM` env override; `ExperimentPaths` dataclass with 5 canonical dirs + per-field override; `seed_everything` with cuDNN deterministic; `run_metadata` RunMetadata dataclass capturing git SHA + dirty flag + config + paths + GPU name for every run; `find_file`/`find_all` rglob helpers). Built Deep CORAL end-to-end as first DA method: `src/stroke_engine/ml/da/coral.py` (`coral_loss` exact Sun-Saenko 2016 formula with unbiased covariance + 1/(4d²) normalisation; `CORALLoss` nn.Module wrapper; `FeatureHook` context manager walking dotted attribute paths; `CORALTrainer` with warmup schedule, round-robin target cycling, state_dict roundtrip, progress callback, BCE-with-logits source-only cls loss); `src/stroke_engine/ml/da/datasets.py` (`CQ500SliceDataset` flattens studies to slice-level with `return_label` toggle, corrupt-DICOM fallback, `limit_slices_per_study` cap; `PairedDomainIterator` cycles short target loader); `experiments/da/coral/run_coral.py` full platform-agnostic CLI entrypoint (argparse → detect_platform → resolve_paths → seed → load_rsna_checkpoint → build source+target loaders → CORALTrainer → evaluate on RSNA val + CQ500 → dump meta.json + history.json + metrics.json + final.pth). Test-module naming gotcha: `tests/unit/experiments/...` shadows top-level `experiments` package at pytest import time → renamed to `tests/unit/entrypoints/`. Accidentally overwrote `tests/conftest.py` (lost 234 tests via missing `base_case` fixture); restored from HEAD and appended sys.path insert for entrypoint imports. Added 165 new tests total: 13 Opacus DP + 20 TopK + 17 SecureAgg + 36 platform + 36 CORAL core + 22 CQ500 datasets + 20 CORAL entrypoint + sundry integration. Empirically verified CORAL reduces feature covariance divergence vs λ=0 baseline on synthetic shifted data. Kaggle aleatoric-eval: 3 re-pushes today. v3 (from yesterday's `del sys.modules` pattern) failed with "_has_torch_function already has a docstring" — torch C-ext state persists through sys.modules deletion. v4 split cell 1 into two cells: nvidia-smi detection + pip-install in cell 1 (no torch import), fresh torch import in cell 2; uninstalls torchaudio to break the torch==2.10 pin. v4 ran 87 min on GPU, then DataLoader stack-size mismatch — `transforms.Resize(224)` only resizes smallest edge preserving aspect ratio → non-square outputs. v5 uses `transforms.Resize((224, 224))`; RUNNING at session close. Both `aleatoric-eval.ipynb` and `build_eval_notebook.py` patched for both bugs. 1545 → 1710 tests (+165), 89% → 90% coverage. No regressions. Next: CORAL Kaggle notebook generator + PBS script, then DANN. |
| 30 | 2026-05-05 | **Five-method DA implementation complete** + Phase C aleatoric results + thesis §6.14 + GCP/GCS + CHPC auth. DA methods committed with 200+ new tests across 4 commits. (1) DANN (Ganin 2015) — gradient-reversal layer + domain classifier + lambda ramp; 69 tests incl. empirical in-loop domain accuracy drop; commit `258dd1b`. (2) SHOT (Liang 2020) — source-free IM loss + multi-label cluster-based pseudo-labelling + frozen classifier head; fixed three agent-written bugs (NaN in entropy at saturated logits, degenerate-class pseudo-label fallback, wrong classifier head path); 71 tests; commit `143e967`. (3) TENT (Wang 2021) — BN-affine-only adaptation; added multi-label diversity regulariser (pure Bernoulli entropy collapses per-class, documented deviation from Wang); 52 tests incl. conv/FC byte-identical check; commit `c25202f`. (4) CoTTA (Wang 2022) — augmentation-averaged teacher EMA + stochastic restoration + full-parameter adaptation; added optimizer auto-rewire (caller-built optimizer on pre-deepcopy model was no-op on live student); reframed empirical test around forgetting-prevention + bounded-drift instead of entropy reduction; 59 tests; commit `749dead`. Kaggle aleatoric-eval v7 COMPLETE — pulled `uncertainty_analysis.json`, 2 PDFs, 2 PNGs; AUROC any=0.9753 macro=0.9694 on patient-stratified test set (n=114,503 slices); aleatoric 99.4% vs epistemic 9.7%; correct-vs-incorrect uncertainty ratio 6.2× (aleatoric), 7.6× (epistemic); commit `5265340`. Thesis Ch6 §6.14 added "Uncertainty Quantification for ICH Detection" with 5 subsections, 2 tables, 2 figures, 6 verified citations (Kendall2017/Gal2016/Kompa2021/Geifman2017/ElYaniv2010); committed `d66e73f` after de-AI style pass (cut filler openers + meta-commentary). GCP authenticated on `jaimekrugermasters@gmail.com`; project `project-6eccfbbc-d761-4e4c-867` created; $250 budget alert armed on billing account; `stroke-thesis-data-1777893839` bucket in `us-central1`. Kaggle→GCS upload notebook iterated v2..v10 (token embedded in private kernel; mount-path bug at `/kaggle/input/{competitions,datasets}/...`; 900k-file pre-count stall; idempotent `blob.exists()` skip); CQ500 (3.8 GB) + checkpoints (272 MB) uploaded; RSNA upload stuck at 65 GB. CHPC SSH key-auth working; `jkruger2` now in `gpu` group (GPU access unblocked); A100 hardware confirmed; gsutil install hit login-node fd exhaustion ("Too many open files in system") from simultaneous RSNA unzip. RSNA download on lengau: 195 GB zip complete but unzip OOM-killed on login node; resubmitted as PBS serial job (job 7246314, running on cnode0941, 16 GB mem, 8 h walltime). 1710 → 1961 tests (+251), 90% coverage, no regressions. 11 commits pushed to origin. Next: fine-tuning sweep baseline, then CHPC GPU runs once data is in place. |
| 31 | 2026-05-06 | Three-platform training kickoff. Kaggle fine-tune v2 pushed (DenseNet-121 sequential N=10/50/100 on CQ500, P100). CHPC CORAL job 7248867 on V100/gpu2002 with 10 epochs batch 32 (bottleneck: `num_workers=0` → ~100 ms/slice DICOM I/O → expected to hit 12h walltime before finishing 10 epochs; requeue with `num_workers>=4`). RSNA→GCS upload via `~/run_rsna_upload.sh` on lengau login node (chunked rsync with `--no-ignore-symlinks`), bucket climbing past 67 GB of 195 GB. Fixes applied during kickoff: (1) lengau RSNA path double-nested at `~/lustre/data/rsna/rsna-intracranial-hemorrhage-detection/rsna-intracranial-hemorrhage-detection/stage_2_{train,test}{,.csv}` → symlinked canonical names into `~/lustre/data/rsna/` so `RSNAICHDataset(root=paths.rsna_root)` works unchanged; (2) CQ500 layout ships as `Dataset/ICH/<study>/` and `Dataset/Normal/<study>/` but `CQ500SliceDataset` expects `root/<study>/*.dcm` + `root/reads.csv` → generated `reads.csv` (322 studies, 134 ICH / 188 Normal) + symlinked `ICH`, `Normal`, `reads.csv` into `~/lustre/data/cq500/`; (3) `run_coral.py` `split=` bug — `RSNAICHDataset` doesn't accept a `split=` kwarg; fixed by filtering `labels_df` in-place and rebuilding `samples = _build_sample_index()`. Kaggle 409-conflict gotcha on ERROR kernels learned: bumping `id` in kernel-metadata.json to a new slug is the only reliable unblock (stays in ERROR for unknown minutes). Kernel 409 Conflict after ERROR is NOT cleared by waiting; `kaggle kernels push` returns 409 until slug rename. Kaggle dataset `src.zip` auto-extracts with one extra `src/` nesting → notebook must reference `CKPT_ROOT/src/src/stroke_engine/...`. Lengau venv fully rebuilt: `~/lustre/venvs/stroke` with torch 2.6.0+cu124 + `pip install --only-binary=:all:` for numpy/pandas/scikit-learn/pydicom/pylibjpeg (meson-python unavailable as wheel on lengau; must force binary-only resolution). Torch install `nohup` required — 900 MB wheel download gets SIGHUP'd on ssh disconnect. CHPC compute nodes confirmed unable to reach GCS (outbound internet is login-node-only); upload MUST run from login node, and full RSNA (878k files) OOM-kills single-process rsync → chunked approach needed. CHPC A100 vs V100: `gpu_1` queue has mixed hardware; user gets what's available. V100 16 GB fine for DenseNet-121 batch 32 (~9.3 GB used). CORAL I/O errors `[Errno 5] Input/output error` on CQ500 JPEG-Lossless DICOMs are lustre flakiness; dataset `_load_slice` exception handler returns zero tensor so training continues (~290 failures in first 40 min, few %). |
| 33 | 2026-05-06 | DANN v1 push + Kaggle dataset DA-module refresh. Attempted DANN run 1 failed at import: `ModuleNotFoundError: No module named 'stroke_engine.ml.da.dann'` — the bundled `src.zip` on `jaimekruger/rsna-ich-resnet50-checkpoint` was from session 29 and only contained `finetune` + `datasets` DA modules (missing dann/coral/shot/tent/cotta + their `experiments/da/*` entrypoints). Re-staged `experiments/notebooks/kaggle-dataset-checkpoint/src/` with all five DA modules + entrypoints, rebuilt `src.zip` (87 KB, 39 files), pushed a new checkpoint dataset version. First `kaggle datasets version` call with `--dir-mode zip` auto-zipped the `src/` dir to a second `src.zip` that collided with the manual one → dataset rejected (400 on CreateDatasetVersion). Fix: remove raw `src/` dir before `kaggle datasets version` (without `--dir-mode`), then delete the local `src/` staging dir on every rebuild. Dataset version uploaded. Re-pushed DANN kernel as v2 — RUNNING. **CHPC** login node hit fork-exhaustion (per-user PID cap) mid-check: all `ssh` commands returning "fork: retry: Resource temporarily unavailable" → holding off further lengau diagnostics until it clears. GCS upload v3 still parked on rc=137 SIGKILL from session 32, no new progress. CORAL job 7248867 last confirmed Running (~6 h walltime) before fork-exhaustion blocked qstat. Queue order: DANN v2 → ensemble seeds 789 → 1024. No code/test changes. |
| 34b | 2026-05-08 | **FL sweep kickoff + GCS training dropped.** Built `experiments/fl/run_fl.py` (681 lines, commit `eb60b46`): wraps `FederatedSimulator` with DirichletPartitioner, per-round RSNA val eval, optional CQ500 external eval, DP-SGD via Opacus, outputs meta/partition/history/metrics JSON. CHPC PBS wrapper `experiments/fl/pbs/fl_lengau.pbs` takes strategy/alpha/DP_NOISE as `qsub -v` env; driver script `queue_fl_sweep.sh` fans out algo/privacy/heterogeneity presets. Queued 3 FL algo jobs (7255977-9: FedAvg, FedProx, FedBN at α=0.5). Later in session queued 2 more FL privacy jobs (7256306 nm=0.5, 7256307 nm=1.0). Queue now at 10/10 per-user cap. 8 DA/FL jobs from earlier in session (5 DA: CORAL-v2/DANN/SHOT-rt/TENT-rt/finetune-all + 3 FL algo) all still queued. **GCS training path dropped:** GCP free-tier billing disallows all GPU VMs (Vertex CustomJob quota = 0, GCE "non-TPU accelerators unavailable"). Attempted CPU-only feasibility demo on `e2-standard-8` in us-central1-a — VM launched fine, apt/pip installed, CQ500 + checkpoints pulled, but prefetch helper failed: 757/1000 RSNA DICOMs returned "No URLs matched" because RSNA on GCS is split between `rsna/stage_2_train/` (395 GB, ~670k files) and `rsna/rsna-intracranial-hemorrhage-detection/stage_2_train/` (88 GB, ~84k files) due to chunked rsync in session 32. My prefetch targeted the nested path; ImageIds sampled from splits CSV live mostly in the flat path. VM self-flagged FAILED, deleted manually. ~$0.10 credit used on botched test. Also deleted session 30-32's stuck `rsna-uploader-1778145679` n1-standard-8 VM that had been running for 27h (~$10/day). Vertex/GCE FL submitters (`vertex/submit_fl.py`, `submit_fl_gce.py`, `fl-trainer/task.py`) remain on disk uncommitted so nothing pretends to work. **GCS retains value as data backup + sharing hub + results sink**, not as a training platform until billing is upgraded. Full FL sweep (11 configs: 3 algo + 4 privacy + 4 heterogeneity) confirmed — remaining 6 configs queue as slots drain. No code regressions. |
| 35 | 2026-05-11 | **Per-epoch checkpoint fix + CHPC re-queue + Kaggle DA dropped.** Session 34's CORAL v2b (7259890) + DANN (7259891) both walltime-killed at epochs 5/7 and 4/7 with ZERO saved weights — structural bug: `torch.save` only ran after `trainer.train()` + eval. Wrote per-epoch checkpoint saves into all 5 DA scripts (CORAL, DANN, SHOT, CoTTA, finetune) via the existing `progress_cb` hook + into FL's per-round loop (commits `388424d`, `77a097c`). Full audit before lengau deploy: verified torch import + output_dir exists + 0-indexed `log.epoch` + callback filename patterns roundtrip + 152 DA entrypoint tests pass. Rsynced fixed scripts to lengau (non-git repo), qdel'd all 10 stale queued jobs, re-queued 10 fresh (7262287-7262296): CORAL, DANN, SHOT-rt, TENT-rt, CoTTA-rt, finetune N=all/10/50/100, FL FedAvg α=0.5. 2 FL algo configs + 8 privacy/heterogeneity configs deferred until slots free. **Kaggle DANN v4 ERRORed** on src-tree discovery (MEMORY gotcha #14 new variant — single-level `src/` + no zip). Patched `build_notebook_v3.py` cell 3 to probe 3 candidate roots for the `stroke_engine/` package; bumped slug to v5 (gotcha #13 — 409 after ERROR). **Kaggle DANN v5 also ERRORed** later in the pipeline with `ValueError: PatientID column is absent for SOPInstanceUID ...` — Kaggle platform path doesn't wire `rsna_patient_splits.csv` into `RSNAICHDataset` (new MEMORY gotcha #17). **Dropped Kaggle as a DA-training target** — every Kaggle training attempt since session 32 has ERRORed on CHPC-vs-Kaggle integration seams; eval-only patterns remain reliable. Kaggle quota kept in reserve. **Phase B shift extraction confirmed COMPLETE** from session 34 (commit `df01d15`; NPZs in `experiments/notebooks/phase-b-shift/outputs/`; A-distance 1.90, HU JS 0.010) — MASTER_STATUS had been claiming it was blocked. Filled out Stellenbosch 4IR survey (Q16-21, abstract 880 chars, "stroke care continuum" framing). Memory + MASTER_STATUS audited for stale content. 2019 tests pass. No regressions. |
| 34 | 2026-05-08 | **GCS upload finished + DA kickoff wave 2.** GCS bucket now at 513 GiB total (RSNA 547 GB / CQ500 3.8 GB / checkpoints 272 MB) — all three datasets and all six model checkpoints (RN50/DN121/EffB3/aleatoric/seed42/seed123) uploaded successfully. **DA results pulled from CHPC** (session 33 runs completed while off): SHOT DN121 (lr=1e-3, 10 epochs) catastrophic forgetting — RSNA 0.973→0.682, CQ500 0.734→0.525; TENT DN121 (lr=1e-3, single pass) similar failure — RSNA 0.973→0.738, CQ500 0.734→0.591. Diagnosis: source-free/TTA methods with default `lr=1e-3` drift model into confidently-wrong region (entropy decreases but AUROC collapses — Ovadia 2019 pattern on shifted domains). Killed 7 queued jobs that would have repeated the failure (SHOT/TENT/CoTTA × {ResNet, EffB3} + finetune with missing arg). **Revised plan:** stay on DN121-only row; add `--num-workers` arg to all 6 DA entrypoints (CORAL, DANN, SHOT, TENT, CoTTA, finetune — threaded through `build_source_loader`/`build_target_loader`/`build_cq500_loaders`) to fix CORAL's I/O-bound timeout; sync to lengau via `rsync --relative`. **Submitted 5 new CHPC jobs** (queue ID 7255756-60): CORAL-v2 (`num_workers=4`), DANN, SHOT-retuned (lr=1e-5, 3 epochs), TENT-retuned (lr=1e-5), finetune-all. Each will produce a row in the §6.6 DA comparison table. **Ensemble seeds 789 + 1024** — inspected Kaggle logs: both saved best checkpoints before 12h timeout (seed 789 best AUROC 0.9736 at epoch 5; seed 1024 best 0.9744 at epoch 4). Downloaded both `.pth` files, copied into `experiments/notebooks/kaggle-dataset-checkpoint/`, updated dataset metadata, pushed new version of `rsna-ich-resnet50-checkpoint` dataset. 4-seed DN121 ensemble (42/123/789/1024) now data-ready for local inference. Phase B shift extraction push BLOCKED on Kaggle weekly GPU quota. 152 entrypoint tests pass. No regressions. |
| 36 | 2026-05-13 | **CORAL 0.842 + DANN 0.822 results.** Pulled CORAL (7262287) and DANN (7262288) per-epoch checkpoints (epoch 06) + ran CQ500 study-level eval via PBS serial queue (login-node OOM). Fixed `reevaluate_cq500.py` checkpoint key bug (`'model'` key). CORAL +1.0 pp first method to beat baseline. Created SETUP.md, CONTEXT.md, .cursorrules, AGENTS.md for new-laptop transfer. Committed all config + results to GitHub. |
| 37 | 2026-05-14 | **All DA jobs complete, queue empty.** Pulled remaining results: CoTTA 0.832 (zero effect), TENT 0.832, SHOT 0.795, finetune N=10/50/100/all. FL FedAvg failed (ValueError: splits CSV lacks ICH columns — code bug, not cluster issue). Updated §6.0 with complete DA comparison table + key findings. All metrics in `experiments/results/da/lengau/`. |
| 38 | 2026-05-18 | **Thesis audit + DA/FL/UQ sections written.** Systematic reviewer audit across Ch01-11: fixed 16 MAJOR issues (fabricated values, incorrect cross-refs, unverifiable data removed) + 8 MEDIUM issues in second pass. Wrote §6.15 Domain Adaptation (methods/setup/results table/analysis/SA implications), §6.16 Federated Learning (methods/setup/results/analysis/SA implications), both with full results from CHPC runs. Verified and updated MASTER_STATUS roadmap — checked off 10 items that were already complete but unmarked (UQ/DA/FL thesis sections, Ch2/Ch5 literature updates, finetune baseline, decision versioning). Remaining: 11 screenshot placeholders, §8.X uncertainty-aware decision text, Phase D/E GPU-blocked experiments, figures, Ch1 scope framing, final polish. Commits: `3240846`, `1e2f034`. |
| 32 | 2026-05-06 | Ch 1 + Ch 2 rewrite + FT v3 results + GCS upload v2 fix. **Ch 1** rewritten in `thesis/chapters/01-introduction.tex`: new §1.1 Motivation opens on SA context (not ischaemic neuroscience, which duplicates §4.1.1); disease burden now cites vanNiekerk 75k + Maredza 244/100k → >150k extrapolation with data-coverage caveats (single-province bias, no national registry). Added §1.3 Aim and Objectives (6 objectives, covers both ICH + ischaemic). RQs consolidated to 5; RQ5 covers both modalities (NCCT + DWI) across RSNA/CQ500/ISLES + DA + UQ. §1.5 Scope: dropped SAHPRA/FDA sentence + single-researcher/POPIA paragraph per user. §1.6 Contributions: 9 items, no AUROC/test-count numbers, ICH + ischaemic pipelines worded in parallel. §1.7: Figure 1.1 (research-strategy swim-lane) removed per user — linear arrow chain replaced with one-line-per-chapter bullets; `thesis/figures/generated/thesis_structure.py` + `.pdf` kept on disk but not included. §1.8: MIT License line removed, URL inlined as prose, ensembles + aleatoric folded into single Kaggle dataset reference, no AUROC numbers. Cross-refs to other chapters use plain "Chapter~N" not `\ref{ch:...}` so standalone build has zero undefined refs. **Ch 2** restructured in `thesis/chapters/02-deep-learning.tex` per best-practice survey: Ch 2 = primitives used in ≥2 experimental chapters; Ch 5 = literature survey (rule: "X is defined as [eq]" → Ch 2; "Smith 2020 proposed X" → Ch 5). Moved OUT: §2.7 Decision Theory (EU/MDP/CEA/VOI) → saved to `thesis/chapters/_decision-theory-moved.tex` for later §8.1 merge; §2.8 Distributed-Systems Primitives (WebSocket/PWA/WebRTC) → saved to `thesis/chapters/_platform-primitives-moved.tex` for later §9.1 merge. Added: §2.5 Uncertainty Quantification (aleatoric/epistemic, MC-Dropout, deep ensembles, temperature scaling, Mondrian conformal via Vovk2005 + Angelopoulos2021, selective prediction), §2.6 Grad-CAM via Selvaraju2017. Final outline: 2.1 CNNs → 2.2 Architectures → 2.3 Training → 2.4 Evaluation → 2.5 UQ → 2.6 Grad-CAM → 2.7 Summary. DA + FL primitives stay OUT of Ch 2 (single-chapter contributions → will live in Ch 6 background subsections). Bib +2 entries (Angelopoulos2021, Selvaraju2017). **Kaggle fine-tune v3** COMPLETE. v2 ERROR'd after 98 min on `ValueError: Target size (torch.Size([16])) must be the same as input size (torch.Size([16, 6]))` — `CQ500SliceDataset` returned scalar label but DenseNet-121 head outputs 6 logits; BCEWithLogitsLoss requires matching shapes. Fix: added `_BroadcastLabel` wrapper in `experiments/notebooks/da-finetune/build_notebook.py` that expands scalar 0/1 label to 6-D float vector (`.expand(self.k).clone()`); `stratified_cq500_split` already handles both via `lbl.max() > 0.5`. Kernel bumped to `-v3` (v2 stuck in 409 after ERROR per session 31 gotcha). v3 ran 10.5 min on P100. Results: pre-FT CQ500 any-ICH AUROC 0.7589; post-FT N=10 → 0.7635 (+0.46 pp), N=50 → 0.7866 (+2.77 pp), N=100 → 0.8048 (+4.59 pp). Artefacts saved to `experiments/results/da/finetune/v3/`. **RSNA→GCS upload v1 DIED of worker OOM**. Diagnosis: gcloud storage rsync spawns one worker per staging dir; worker loads full listing into memory before copying. At 47,025-file chunk (ID_1*), worker SIGKILL'd (exit code -9, OOM) after listing 32,000 files. Parent rsync stayed alive at 0% CPU/70 MB RSS, bucket flat at 86.5 GB for ~3 h. Smoking gun: `ERROR: Worker process 83666 died silently with exit code -9` in `~/lustre/logs/rsna_login_upload.log`. Fix: new `~/run_rsna_upload_v2.sh` uses 2-char hex prefixes (256 chunks per subdir of ~2–3k files each), `timeout 1800` per chunk, idempotent. 1-char hex chunks (~47k files) deterministically break; 2-char (~3k) is the stable ceiling on login-node shared memory. Running nohup at session close, bucket resuming from 86.5 GB. Main.tex active with Ch1 + Ch2 only; other chapters commented out. No test changes. | Pulled seed 123 results (any 0.9771 [0.9762, 0.9781], macro 0.9746) + checkpoint, uploaded to shared dataset. Diagnosed aleatoric-eval ERROR: CUDA kernel compat false-positive from matmul-only probe on P100+cu128 — replaced with deterministic `get_device_capability(0)[0] < 7` check + conv+relu kernel probe; patched both `aleatoric-eval.ipynb` cell 1 and `build_eval_notebook.py` so rebuild preserves fix. Created seeds 789/1024 via Kaggle SDK `save_kernel` (bypasses quota gate on creation); both ERRORED on CPU fallback — flip `enable_gpu:true` + re-push when quota resets. Seed 456: server 500 on all slug variants, skipped (4-seed ensemble = plan of record). Drafted `docs/CHPC_PROJECT_SUMMARY.md` for cluster registration (~170 GPU-hours across 6 workloads). Started §6.6 Phase B: built `experiments/notebooks/phase-b-shift/build_notebook.py` (generates 8-cell extraction notebook — CUDA guard, DenseNet-121 feature hook on `backbone.features`, RSNA 5000-slice stratified sample, CQ500 all-studies, NPZ output) + `experiments/ml_training/analyze_shift.py` (KL/JSD, Wasserstein-1, label prevalence deltas, A-distance via LR domain classifier, t-SNE, 3 figures + JSON summary). Local script smoke-tested on synthetic NPZs. Kaggle extraction push blocked on weekly GPU quota. Then cleanup pass: deleted 21 stale files + 2 superseded dirs (`rsna-ablation/`, `rsna-densenet/`, backup ipynbs, seed 456 files, LaTeX build artefacts). Updated `.gitignore` for thesis build products. Added §6.0 Current Work Triage block to MASTER_STATUS — splits remaining work into 🟢 ready-locally / 🟡 ready-for-review / 🔴 GPU-blocked. Upgraded Claude Code 2.1.104 (Homebrew) → 2.1.117 (npm global) to unlock Opus 4.7 + xhigh effort; `/ultrareview` confirmed blocked on Bedrock per Anthropic docs. 1545 tests pass, 89% coverage (unchanged). |
