# Thesis Realignment Plan

**Created**: 2026-03-19
**Reference thesis**: Faure, J. (2023). *A Deep Learning System for X-ray Analysis and Patient Diagnosis*. Stellenbosch University, MEng Industrial Engineering. Supervisor: Prof. A.P. Engelbrecht.
**File**: `/Users/jaimekruger/Desktop/Learning/fuare_deep_2023.pdf`

## Why This Plan Exists

Supervisor reviewed Faure's thesis and directed Jaime to use it as a structural reference. Faure's thesis is a dental X-ray deep learning system — completely different domain — but the structure and quality are what we're targeting. Key takeaways from Faure:

1. **One chapter, one job** — each chapter teaches exactly one thing before moving on
2. **Theory before building** — 4 background chapters before any implementation
3. **Component-based implementation** — each system piece gets its own chapter with dataset → training → evaluation
4. **Separate architecture from deployment** — design is one chapter, running it in production is another
5. **Production-grade system** — not a localhost demo, actually deployed and tested

## What Has Been Built (updated 2026-03-26)

- 3 decision engines (standard, triage, transfer) — 932 tests pass, 86% coverage
- **Transfer engine route comparison**: Mothership vs drip-and-ship utility model (Emberson 2014 tPA decay + HERMES EVT decay)
- ICH detection pipeline — ResNet-50 AUROC 0.973 RSNA, 0.856 CQ500
- ISLES ischemic pipeline — 0.811 patient-level AUROC, 5 figures downloaded and integrated into Ch7
  - **Grad-CAM analysis complete**: 4 CAM methods compared (GradCAM, GradCAM++, MultiLayer, EigenCAM), GradCAM++ wins with 7.6% improvement, size-stratified analysis shows low IoU due to small lesions (<5% image area)
  - **Local retraining complete (negative result)**: 384×384 + CAM loss → 0.727 AUROC (worse than baseline 0.776, -6.3%). CAM loss improves spatial attention at cost of classification. Original model retained.
- **Stroke outcome prediction module**: 4 clinical scores (ASTRAL, DRAGON, THRIVE, PLAN, iScore) + 4 ML models (LR 0.786, RF 0.784, GB 0.785, SVM 0.778) trained on real IST data (19,435 patients), recovery trajectory prediction (exponential model + 4 trajectory classes), 146 tests, 5 thesis-ready figures
- **Stroke risk screening engine**: CHA₂DS₂-VASc, ABCD², ESRS, Framingham + risk-stratified follow-up scheduling
- REST API with auth routes, telestroke, triage, decision, imaging, risk-screening, follow-up endpoints
- Spoke frontend (mobile-first, blue) + Hub frontend (desktop, navy) with separate login flows
- WebSocket real-time sync (per-session + hub-feed broadcast) with automatic reconnection and error handling
- Jitsi video consultation integration
- CT image viewer (canvas + windowing presets)
- Offline triage PWA (service worker + IndexedDB + background sync)
- PostgreSQL on Supabase, Alembic migrations, Docker, deployed to Vercel
- JWT auth (Supabase) + API key fallback, 3 roles (paramedic, clinician, specialist)
- **Concurrency control**: Async audit middleware (BackgroundTasks), pessimistic locking (SELECT FOR UPDATE), optimistic locking (version field)
- **Stroke quality registry & analytics (Phase C)**: KPI engine (door-to-CT, door-to-decision, connection latency, offline sync delay, tPA rate, override rate), risk-adjusted benchmarking (O/E ratios with Poisson CIs, funnel plots), CUSUM+EWMA statistical process control, 7 API endpoints, Plotly.js hub dashboard, 148 tests
- Thesis — 11 chapters in LaTeX, 3 TikZ diagrams, ~115 bib entries, PDF builds via GitHub Actions

### Still Missing
- ~~**RSNA Grad-CAM examples**: gradcam_examples.pdf for Ch6~~ ✅ COMPLETE — 4×5 grid (TP/TN/FP/FN), figure added to §6.5.10
- **DenseNet-121 checkpoint saved**: Val AUROC 0.9732 (9 epochs), uploaded to Kaggle dataset. Eval-only notebook restructured, awaiting GPU quota reset.
- **Multi-window ablation**: rsna-ablation notebook fixed (SOP mismatch + corrupt DICOM handling), awaiting GPU quota reset (~6h)
- **Architecture comparison**: rsna-densenet notebook restructured as eval-first (load checkpoints → evaluate → save figures → optional EfficientNet training), awaiting GPU quota reset (~3h guaranteed, ~12h with EfficientNet)
- **Real screenshots**: 11 placeholders in Ch9/Ch10, need actual captures from running system
- **Production testing**: Measure latency, sync delay, offline performance on real devices, document in Ch10
- **Supervisor name**: TBD on title page
- ~~**Phase C (Registry & Analytics)**: Plan approved, not yet built~~ ✅ COMPLETE — KPI engine (6 metrics), risk-adjusted benchmarking (O/E ratios, Poisson CIs, funnel plots), CUSUM+EWMA SPC, 7 API endpoints, Plotly.js dashboard, 148 tests

### Expansion (April–August 2026)
See `docs/EXPANSION_PLAN.md` for full details and checklists. 4 new modules:
1. **Risk Screening Engine** (CHA₂DS₂-VASc, ABCD², ESRS, Framingham) — Phase A ✅ COMPLETE
2. **Post-Stroke Follow-up** (mRS trajectory, secondary prevention, PHQ-9/MoCA + outcome prediction with ASTRAL/DRAGON/THRIVE/PLAN/iScore + ML on IST data) — Phase B ✅ COMPLETE
3. **Registry & Analytics** (KPIs, risk-adjusted benchmarking via IST outcome models, CUSUM/EWMA anomaly detection, funnel plots, DHIS2 export) — Phase C ✅ COMPLETE
4. **CHW Mobile Tool** (BEFAST, offline PWA, multi-language) — Phase D, July

---

## New Chapter Structure (11 Chapters)

Inspired by Faure's approach: theory first, then components, then system, then deployment. Each chapter has one job.

### Ch 1 — Introduction
- **Job**: Set up the problem and tell the reader what to expect
- **Content**: SA stroke crisis, treatment access gap, problem statement, research questions, methodology overview, chapter outline
- **Source**: Current Ch1 (minor edits + add research strategy diagram)
- **New writing**: Research strategy diagram (TikZ), ~200 words additions
- **Status**: [x] Complete (127 lines)

### Ch 2 — Foundations of Deep Learning
- **Job**: Teach the reader ML/DL so they can understand Ch6-7
- **Content**: Neural networks, CNNs (convolution, pooling, fully connected), architectures (ResNet-50, EfficientNet, DenseNet), transfer learning, training (optimizers, schedulers, regularization, augmentation), loss functions (BCE, focal loss), evaluation metrics (AUROC, sensitivity, specificity, bootstrap CIs, DeLong test, McNemar test, ECE)
- **Source**: Extract from current Ch2 §2.4-2.5 + expand architecture descriptions
- **New writing**: ~2000 words expansion (architecture details, focal loss, calibration metrics)
- **Status**: [x] Complete (173 lines)

### Ch 3 — Brain Imaging and Preprocessing
- **Job**: Teach the reader how CT and MRI work so they can understand Ch6-7
- **Content**: CT physics (X-ray attenuation, Hounsfield units, reconstruction), CT windowing (brain window 40/80, subdural 80/200, bone 600/2800), multi-window preprocessing (3-channel stacking), MRI basics (T1, T2, DWI, FLAIR, ADC), DWI-FLAIR mismatch for ischemic stroke, DICOM format, image quality and artefacts
- **Source**: Currently very thin in thesis — mostly new content
- **New writing**: ~3000 words (this is the weakest gap vs Faure, who has a full chapter on imaging)
- **Status**: [x] Complete (175 lines)

### Ch 4 — Stroke Pathophysiology and the South African Context
- **Job**: Teach the reader the clinical domain and why SA needs this system
- **Content**: Ischemic vs hemorrhagic stroke, the ischemic penumbra, tPA (NINDS, ECASS III, WAKE-UP), tenecteplase (AcT, TASTE, ATTEST-2), EVT (HERMES, DAWN, DEFUSE-3), 2026 AHA/ASA guidelines, SA disease burden (75K strokes/year, 0% thrombolysis), structural barriers (4-tier health system, CT access disparity, no telestroke networks), treatment windows and why time matters
- **Source**: Extract from current Ch2 §2.1-2.3 (mostly rearrangement)
- **New writing**: ~500 words transitions/restructuring
- **Status**: [x] Complete (138 lines)

### Ch 5 — Related Work
- **Job**: Review existing systems, identify the gap, justify this thesis
- **Content**: ICH detection literature (Chilamkurthy/CQ500, Kuo multi-window, Lee/Arbabshirani, Titano rapid triage), ischemic stroke detection (ISLES challenges, existing approaches), clinical decision support systems (Brainomix e-Stroke, Viz.ai, RAPID), telestroke networks globally (254 networks in 67 countries, SA has zero), mHealth/PWA in resource-constrained settings (CHT, pneumonia triage Gambia), regulatory landscape (IEC 62304, SAHPRA, POPIA), **gap analysis** synthesizing what's missing
- **Source**: Extract from current Ch2 §2.6-2.11 + refocus as gap analysis
- **New writing**: ~1500 words (sharper gap analysis, better synthesis)
- **Status**: [x] Complete (410 lines)

### Ch 6 — Haemorrhagic Stroke Detection
- **Job**: Present the ICH detection ML pipeline end-to-end with results
- **Content**:
  - RSNA 2019 dataset (18,938 patients, 752K slices, 6 classes: any + 5 subtypes)
  - Multi-window preprocessing (brain/subdural/bone → 3-channel input)
  - Handcrafted feature extraction (56-dim: histogram, GLCM texture, spatial)
  - Classical ML baselines: SVM (RBF kernel), Logistic Regression, Random Forest + GridSearchCV
  - Deep learning: ResNet-50 with transfer learning, AdamW, cosine annealing, early stopping
  - Training details: patient-level splits, class imbalance handling, data augmentation
  - Results on RSNA test set (ResNet-50 0.973, RF 0.805, SVM 0.772, LR 0.763)
  - CQ500 external validation (322 studies: ResNet-50 0.856, classical ML ~0.5)
  - Multi-window ablation results (brain-only vs brain+subdural vs all 3)
  - Architecture comparison (ResNet-50 vs EfficientNet-B4 vs DenseNet-121)
  - Feature importance, calibration curves, Grad-CAM visualizations
  - Domain shift analysis (RSNA→CQ500 AUROC drop)
- **Source**: Extract from Ch4 §4.6 + Ch5 §5.7 + new Kaggle results
- **New writing**: ~2000 words (ablation, architecture comparison, expanded analysis)
- **Kaggle runs needed**: Missing figures (~20min), ablation (~6h), architecture comparison (~12h)
- **Status**: [x] Complete (654 lines) — awaiting RSNA Kaggle figures for final integration

### Ch 7 — Ischaemic Stroke Detection
- **Job**: Present the ischemic stroke detection pipeline end-to-end with results
- **Content**:
  - ISLES 2022 dataset (250 multi-centre MRI cases, DWI sequences)
  - Preprocessing (DWI volume loading, slice selection, normalisation)
  - Training challenges: small dataset, 83% positive prevalence, augmentation failures (why augmentation breaks this dataset), batch norm with frozen layers
  - ResNet-50 training: unfrozen layers, focal loss considerations
  - Results: slice-level AUROC 0.776 [0.736, 0.819], patient-level AUROC 0.811 [0.632, 0.949]
  - Comparison with hemorrhagic pipeline (Ch6) — why ischemic is harder
  - Failure analysis and limitations
- **Source**: Existing ISLES results + expand significantly
- **New writing**: ~3000 words (currently an afterthought, needs full chapter treatment)
- **Status**: [x] Complete (241 lines with 5 figures)

### Ch 8 — Clinical Decision Support Engines
- **Job**: Present the three decision engines with design rationale and evaluation
- **Content**:
  - Standard engine: 10-step pipeline, tPA eligibility (time window, BP, INR, DOAC pathway, platelets, glucose, surgery, ICH history), EVT eligibility (LVO, ASPECTS, time, NIHSS, pre-stroke mRS), benefit calculation (NNT-based utility model, time decay, SICH penalty), recommendation selection, uncertainty quantification
  - Triage engine: RACE/LAMS/FAST scale evaluation, LVO probability estimation, urgency classification, destination recommendation, degraded-input handling
  - Transfer engine: time-dependent EVT benefit decay, DIDO overhead, SA transport distances, transfer threshold identification
  - Clinical configuration: YAML with evidence citations, externalized thresholds
  - Evaluation: 208 synthetic cases (10 decision categories, 7 triage categories, 5 transfer categories), ablation studies (LVO removal → 81.1% change, DOAC removal → 0%), sensitivity analysis (time, BP, LVO probability, ASPECTS, transfer time), triage-to-engine agreement (sensitivity 0.75, specificity 0.47)
- **Source**: Current Ch3 §3.4-3.6 + Ch4 §4.3-4.5 + Ch5 §5.1-5.6
- **New writing**: ~1000 words (transitions, tighter integration)
- **Status**: [x] Complete (906 lines)

### Ch 9 — The Telestroke Platform
- **Job**: Present the telestroke system — both frontends, real-time communication, video, CT viewing, offline triage
- **Content**:
  - Spoke interface: mobile-first responsive design, session initiation, clinical data entry, CT upload, request specialist review
  - Hub interface: specialist dashboard, session queue, patient data review, decision engine results, override workflow with mandatory rationale
  - Real-time communication: Supabase Realtime subscriptions, live session state sync, push notifications
  - Video consultation: Jitsi Meet integration, unique room per session
  - CT image viewer: Cornerstone.js, DICOM upload to Supabase Storage, windowing controls
  - Offline triage PWA: service worker architecture, IndexedDB storage, background sync when connectivity returns, dual-language implementation (Python server + JS client)
  - Session lifecycle: INITIATED → CONNECTED → ASSESSING → DECISION_MADE → COMPLETED
  - Specialist override tracking and audit trail
- **Source**: Current Ch3 §3.7 + Ch4 §4.7-4.10 + **significant new build work**
- **New writing**: ~4000 words (documenting what gets built in Phase 2)
- **Dependencies**: Phase 2 must be complete before this chapter can be written
- **Status**: [x] Complete (118 lines — needs expansion with screenshots)

### Ch 10 — System Architecture and Deployment
- **Job**: Show how everything fits together and how it runs in production
- **Content**:
  - Overall architecture diagram (presentation → business logic → data → configuration layers)
  - Database: PostgreSQL on Supabase, schema design (6 ORM models), Alembic migrations
  - API: FastAPI, REST endpoints, OpenAPI documentation
  - Authentication: Supabase Auth, JWT verification, 3 roles (paramedic, clinician, specialist)
  - Audit trail: middleware logging, decision tracking, specialist override records, POPIA compliance
  - ML integration: how ICH/ischemic probability feeds into decision engines, advisory vs gating
  - Docker containerization: Dockerfile, docker-compose for local dev
  - Cloud deployment: Railway/Render, Supabase backend, HTTPS, environment configuration
  - Production testing: API response times, decision engine latency, offline triage performance, sync reliability
  - Scalability considerations for SA rollout: multiple facilities, concurrent users, network resilience
- **Source**: Current Ch3 §3.1-3.3 + §3.8-3.12 + **new deployment work**
- **New writing**: ~4000 words
- **Dependencies**: Phase 1 must be complete
- **Status**: [x] Complete (618 lines)

### Ch 11 — Conclusion
- **Job**: Interpret results, discuss implications, acknowledge limitations, close the thesis
- **Content**: Discussion of key findings (LVO centrality, utility model behaviour, triage discordance, ML domain shift), SA implications (decision support without CTA, transfer thresholds, triage trade-offs, national guideline gap), comparison with Faure and other related work, limitations (synthetic cases, no clinical validation, domain shift, utility model simplifications), contributions summary (10 contributions), research questions revisited, future work (clinical pilot, SA CT dataset, federated learning, mobile stroke unit integration)
- **Source**: Merge current Ch6 + Ch7
- **New writing**: ~1000 words (updated discussion with new results)
- **Status**: [x] Complete (366 lines)

---

## Phase 1: Infrastructure (Week 1)

**Goal**: Get the app off localhost onto cloud infrastructure that spoke and hub can both access.

### 1.1 — PostgreSQL Migration ✅
- `config.py`: Added Supabase settings (supabase_url, anon_key, service_role_key, jwt_secret)
- `session.py`: Conditional engine creation (SQLite check_same_thread vs PostgreSQL)
- `pyproject.toml`: Added psycopg2-binary, PyJWT[crypto]
- All 509 tests pass with SQLite locally

### 1.2 — Alembic Setup ✅
- `alembic/env.py` points at `stroke_engine.db.models.Base`
- Initial migration: 6 tables (audit_logs, cases, decisions, telestroke_sessions, triage_cases, triage_results)
- Successfully migrated against Supabase PostgreSQL via Session Pooler

### 1.3 — Supabase Project ✅
- Project URL: `https://lzfonwrtddbxamnohwen.supabase.co`
- Connection: Session Pooler (IPv4 compat): `aws-1-eu-west-1.pooler.supabase.com:5432`
- Credentials in `.env` (gitignored)

### 1.4 — Docker ✅
- `Dockerfile`: Python 3.11-slim, uvicorn
- `docker-compose.yml`: app + PostgreSQL 15 on port 5433
- `.dockerignore`: excludes .venv, data/, experiments/results/, .git

### 1.5 — Deploy ✅
- **Platform**: Vercel (free plan, manual deploy per project)
- `api/index.py`: Vercel serverless entry point
- `requirements.txt`: Slim deps (no numpy/torch/reportlab)
- `vercel.json`: rewrites all routes to `/api/index`
- ML and report routes lazy-loaded (gracefully skip when numpy/reportlab unavailable)
- Env vars set via `vercel env add`

### 1.6 — Auth Integration ✅
- `src/stroke_engine/auth/supabase.py`: SupabaseAuth class, CurrentUser dataclass
- `src/stroke_engine/api/dependencies.py`: get_current_user() with dual-mode (JWT + API key fallback)
- 21 new tests (9 JWT + 12 dual-mode auth)
- `tests/conftest.py`: Forces SQLite to prevent .env PostgreSQL leaking into tests

### Phase 1 Checklist
- [x] PostgreSQL works locally via docker-compose
- [x] Alembic migrations run clean (SQLite + Supabase PostgreSQL)
- [x] Supabase project created with auth configured
- [x] App deployed to Vercel with HTTPS
- [x] Auth works: Supabase JWT + API key fallback, 3 roles enforced
- [x] All existing tests still pass (509 passed, 5 skipped)

**Completed**: Session 2 (2026-03-19)

---

## Phase 2: Telestroke Platform (Weeks 2-3)

**Goal**: Two working frontends — spoke doctor on their phone, hub specialist on desktop — connected in real-time with video and CT viewing.

### Phase 2 Checklist
- [x] Spoke frontend built (mobile-first, blue scheme, 3 templates + 4 routes)
- [x] Hub frontend built (desktop, navy scheme, urgency queue, 3 templates + 3 routes)
- [x] Real-time: WebSocket per session + hub-feed broadcast, auto-reconnect
- [x] Video call: Jitsi Meet integration with session-specific rooms
- [x] CT viewer: imaging API + canvas-based viewer with windowing presets
- [x] PWA: icons generated (192/512), manifest fixed
- [x] Hub notifications: Web Notifications API + audio alerts + toast fallback
- [x] Separate login flows: /api/auth/spoke/login + /api/auth/hub/login with role enforcement
- [ ] Full workflow tested on real devices (needs manual testing)

**Completed**: Sessions 2-3 (2026-03-19 to 2026-03-20)

---

## Phase 3: ML Experiments (Week 2, parallel with Phase 2)

**Goal**: Fill all gaps in ML results — missing figures, ablation, architecture comparison. These are Kaggle GPU runs that can happen while platform work proceeds.

### 3.1 — Generate Missing Figures (~20 min GPU)
- **What**: Modify RSNA notebook validation-only mode to produce the 4 skipped analyses
- **Missing outputs**: Feature importance (RF/SVM), calibration curves (before/after temperature scaling), Grad-CAM visualizations, DeLong statistical tests
- **Root cause**: Kaggle v14 ran validation-only (loaded checkpoint), so cells checking `if not VALIDATION_ONLY` were skipped. The `all_results` dict was never created.
- **Fix**: Add cells to parse RSNA test labels, extract features from checkpoint, run inference, build `all_results` dict — all without retraining
- **Notebook**: `experiments/notebooks/RSNA_ICH_Training.ipynb`
- **Push**: `kaggle kernels push -p experiments/notebooks/`
- **Expected outputs**: feature_importance.pdf, calibration_curve.pdf, gradcam_examples.pdf, delong_results.json
- **Status**: [~] v22 completed partially (5 figures produced), but DeLong cell crashed. Local runs completed successfully: calibration.pdf + feature_importance.pdf + delong_comparison.json now in experiments/results/. Ch6 updated with calibration and feature importance figures. Ready for v23 with DeLong fix.
- **Depends on**: This must complete successfully before analysis notebook can use its outputs as kernel source.

### 3.2 — RSNA Analysis Figures (separate notebook, ~2h GPU)
- **What**: Feature importance, calibration curves, Grad-CAM, DeLong tests
- **Notebook**: `experiments/notebooks/rsna-analysis/RSNA_Analysis_Figures.ipynb`
- **Depends on**: Main RSNA notebook (3.1) must complete first — uses its outputs as Kaggle kernel source
- **Expected outputs**: feature_importance.pdf, calibration_curve.pdf, gradcam_examples.pdf, delong_results.json
- **Status**: [ ] Ready to push after 3.1 completes. Audited: DICOM ID_ prefix fixed, CQ500 recursive discovery, None-safe model loading.

### 3.3 — Multi-Window Ablation (~6h GPU)
- **What**: Compare brain-only vs brain+subdural vs all 3 windows
- **Purpose**: Justify the 3-window approach with empirical evidence
- **How**: Train 3 ResNet-50 variants, same hyperparameters, different input channels
- **Notebook**: `experiments/notebooks/rsna-ablation/` (separate notebook)
- **Expected outputs**: ablation_results.json, ablation_roc_comparison.pdf
- **Status**: [ ] Notebook created but not yet pushed to Kaggle

### 3.4 — Architecture Comparison (~8h GPU)
- **What**: Train EfficientNet-B4 and DenseNet-121 alongside ResNet-50
- **Purpose**: Show model selection was informed, not arbitrary (like Faure tested 5 architectures)
- **Notebook**: `experiments/notebooks/rsna-densenet/` (separate notebook)
- **Expected outputs**: architecture_comparison.json, architecture_roc_curves.pdf, architecture_comparison_table.tex
- **Status**: [ ] Notebook created but not yet pushed to Kaggle

### 3.5 — ISLES Ischemic Analysis ✅
- **What**: Expand ISLES results with proper per-class analysis and failure case examination
- **Current results**: slice-level AUROC 0.776, patient-level 0.811
- **Additional analysis needed**:
  - Confusion matrix at optimal threshold
  - Failure case examples (false positives, false negatives)
  - Effect of slice count per volume (8 vs 16 vs 32)
  - Dataset distribution analysis
  - **Grad-CAM interpretability analysis** (added 2026-03-26)
- **Notebook**: `experiments/notebooks/ISLES_Ischemic_Training.ipynb`
- **Status**: [x] Complete — Kaggle run finished, 5 figures downloaded
- **Outputs**: `isles_roc.pdf`, `isles_confusion.pdf`, `isles_calibration.pdf`, `isles_failure_cases.pdf`, `isles_distribution.pdf` → `experiments/figures/`
- **Grad-CAM**: Local experiment complete, 4 methods compared (GradCAM++, GradCAM, MultiLayer, EigenCAM), results in `experiments/results/CAM_COMPARISON_SUMMARY.md` and `isles_gradcam.pdf`

### 3.6 — Generate All Thesis Figures
- **What**: Produce publication-quality PDFs for every figure referenced in thesis
- **Existing figures** (in `experiments/figures/`):
  - [x] roc_any_ich.pdf — RSNA ROC curves
  - [x] roc_cq500.pdf — CQ500 ROC curves
  - [x] confusion_matrices.pdf
  - [x] training_curves.pdf
  - [x] class_distribution.pdf
  - [x] feature_importance.pdf — RF/SVM feature weights (local run complete)
  - [x] calibration.pdf — reliability diagrams (local run complete)
  - [x] isles_gradcam.pdf — GradCAM++ heatmaps (local run complete)
- **Missing figures**:
  - [ ] gradcam_examples.pdf — RSNA ICH Grad-CAM (not yet generated)
  - [ ] ablation_roc.pdf — multi-window comparison (ablation notebook, not yet pushed)
  - [ ] architecture_roc.pdf — ResNet vs EfficientNet vs DenseNet (densenet notebook, not yet pushed)
- **ISLES figures** (complete):
  - [x] isles_roc.pdf — ischemic stroke ROC
  - [x] isles_confusion.pdf — ischemic confusion matrix
  - [x] isles_calibration.pdf — ischemic calibration curve
  - [x] isles_failure_cases.pdf — ischemic failure case analysis
  - [x] isles_distribution.pdf — ischemic dataset distribution
- **Outcome prediction figures** (complete):
  - [x] outcome_roc_comparison.pdf
  - [x] outcome_score_comparison.pdf
  - [x] outcome_calibration.pdf
  - [x] outcome_confusion_matrices.pdf
  - [x] outcome_feature_importance.pdf
- **TikZ diagrams** (complete):
  - [x] system_architecture — TikZ diagram (`thesis/figures/system-architecture.tex`)
  - [x] research_strategy — TikZ diagram (`thesis/figures/research-strategy.tex`)
  - [x] telestroke_hubspoke — TikZ diagram (`thesis/figures/telestroke-hubspoke.tex`)
- **UI screenshots** (placeholders):
  - [ ] telestroke_screenshots/ — spoke and hub UI (need real captures)
- **Status**: [~] Most complete — ISLES done, outcome done, RSNA calibration/feature importance done locally, missing only Grad-CAM examples and ablation/architecture comparison

### 3.7 — Stroke Outcome Prediction (IST data) ✅
- **What**: Clinical prediction scores + ML models for 6-month stroke outcome, trained on real IST data (19,435 patients)
- **Clinical scores**: ASTRAL, DRAGON, THRIVE, PLAN, iScore — all implemented in `src/stroke_engine/decision/followup.py`
- **ML models**: LR (0.786), RF (0.784), GB (0.785), SVM (0.778) — trained via `experiments/ml_training/train_outcome.py`
- **Recovery trajectory**: Exponential model + 4 trajectory classes (fast recovery, moderate plateau, minimal improvement, decline)
- **Evaluation**: DeLong tests (all ML > PLAN p<0.001, all ML > iScore p<0.001), calibration, feature importance
- **Outputs**: 5 thesis-ready PDFs in `experiments/figures/` (outcome_roc_comparison, outcome_score_comparison, outcome_calibration, outcome_confusion_matrices, outcome_feature_importance)
- **Tests**: 146 tests in `tests/unit/test_outcome_prediction.py`
- **Thesis**: Ch8 §8.5 expanded with outcome prediction (scores, ML comparison, trajectory modelling)
- **Status**: [x] Complete

### Phase 3 Checklist
- [~] RSNA main notebook v22 partially complete (5 figures produced, DeLong crashed). Local runs complete: calibration + feature importance + DeLong results now available. Ch6 updated. Ready for v23 with DeLong fix.
- [ ] RSNA analysis notebook ready to push after main completes (supplementary analyses)
- [ ] Multi-window ablation notebook created, not yet pushed (~6h GPU)
- [ ] Architecture comparison notebook created, not yet pushed (~8h GPU)
- [x] ISLES analysis complete — 5 figures downloaded and integrated into Ch7
- [x] ISLES Grad-CAM complete — 4 methods compared, GradCAM++ selected, figure and results summary generated
- [x] ISLES local retraining complete — 384×384 + CAM loss → 0.727 AUROC (negative result: -6.3% vs baseline). Documented classification-localization tradeoff.
- [x] Stroke outcome prediction complete — 5 figures generated, 146 tests, IST data
- [~] All thesis figure PDFs exist in `experiments/figures/` (ISLES + outcome + RSNA calibration/feature importance done, missing only RSNA Grad-CAM and ablation/architecture comparison)

---

## Phase 4: Thesis Restructure (Weeks 3-4)

**Goal**: Reorganize from 7 chapters into 11 chapters. Mostly moving existing content + writing new sections.

### Phase 4 Checklist
- [x] 11 chapter files created, old files archived (duplicates removed from root)
- [x] Content migrated per mapping table
- [x] Ch2 (Deep Learning) and Ch3 (Brain Imaging) written
- [x] Ch7 (Ischaemic) expanded to full chapter
- [x] Ch9 (Telestroke Platform) written with screenshot placeholders
- [x] Ch10 (Architecture & Deployment) written
- [x] Cross-reference audit: 0 broken refs, 0 missing citations
- [x] Bibliography updated (105 entries)
- [x] De-AI pass on Ch2, Ch3, Ch7, Ch9, Ch10
- [x] PDF builds via GitHub Actions

**Completed**: Session 3 (2026-03-20)

---

## Phase 5: Polish and Demo (Week 5)

**Goal**: Screenshots, diagrams, final testing, thesis-ready.

### 5.1 — TikZ Diagrams ✅
- [x] Research strategy diagram (`thesis/figures/research-strategy.tex`) → Ch1
- [x] System architecture diagram (`thesis/figures/system-architecture.tex`) → Ch10
- [x] Telestroke hub-and-spoke diagram (`thesis/figures/telestroke-hubspoke.tex`) → Ch9

### 5.2 — Screenshots for Thesis
- [x] Placeholder figures added (7 in Ch9, 4 in Ch10)
- [ ] Replace placeholders with real screenshots from running system (needs browser + deployed app)

### 5.3 — Production Testing
- [ ] Test with two real devices (phone as spoke, laptop as hub)
- [ ] Measure: API response times, decision engine latency, real-time sync delay, offline triage speed, background sync time
- [ ] Document results for Ch10

### 5.4 — Final Thesis Polish
- [ ] Fill supervisor name on title page (`thesis/main.tex` line 56)
- [x] Cross-reference audit (0 broken refs)
- [x] Citation audit (0 missing citations)
- [x] De-AI pass on Ch2, Ch3, Ch7, Ch9, Ch10
- [ ] PDF build verification (push to trigger CI)

### Phase 5 Checklist
- [x] All TikZ diagrams created
- [x] Screenshot placeholders added
- [ ] Real screenshots captured from deployed system
- [ ] Production testing complete with measured metrics
- [ ] Supervisor name filled in
- [ ] PDF builds clean (no warnings)

---

## Session Tracking

**How to use this in a new session**: Read this file + `MEMORY.md` + `PROGRESS.md`. Check the status markers below to see where we are.

### Overall Progress

| Phase | Status | Notes |
|---|---|---|
| Phase 1: Infrastructure | [x] Complete | PostgreSQL, Alembic, Supabase, Docker, Vercel, JWT auth, concurrency control |
| Phase 2: Telestroke Platform | [x] Complete | Spoke + hub frontends, WebSockets, Jitsi, CT viewer, PWA, notifications, error handling |
| Phase 3: ML Experiments | [~] In progress | ISLES complete (5 figures + Grad-CAM + local retraining negative result documented). Outcome prediction complete (IST data, 146 tests, 5 figures). RSNA: 7 figures done (5 Kaggle + calibration/feature importance local), DeLong done locally. Missing only: RSNA Grad-CAM examples, ablation (~6h GPU), architecture comparison (~8h GPU). |
| Phase 4: Thesis Restructure | [x] Complete | 11 chapters, cross-ref/citation audit clean, de-AI done, Ch6 updated with calibration + feature importance, Ch7 updated with Grad-CAM section |
| Phase 5: Polish and Demo | [~] In progress | TikZ done, placeholders done, login separated, Ch8 route comparison + outcome prediction documented, E2E fixes (UI polish, async audit, session locking, WebSocket tests fixed). Need: real screenshots, production testing, supervisor name, Alembic migration on Supabase |

### Current Session Log
<!-- Update this section at the end of each session -->

**Session 1 (2026-03-19)**: Created this plan. Audited codebase (telestroke, ML, tests). Read Faure reference thesis. Identified all gaps. Documented 5-phase plan with 11-chapter structure. Cleaned up 67 files from repo.

**Session 2 (2026-03-19)**: Completed Phase 1 infrastructure. PostgreSQL migration (dual SQLite/PostgreSQL engine). Alembic with initial 6-table migration, ran against Supabase. Docker (Dockerfile + docker-compose). Supabase JWT auth (SupabaseAuth class + CurrentUser dataclass + dual-mode get_current_user). Deployed to Vercel (free plan) with lazy ML imports to avoid numpy crash. Removed credentials from git (setup_vercel.sh). 509 tests pass.

**Session 2 continued (2026-03-19)**: Completed Phase 2 telestroke platform using 3-agent team (frontend-dev, realtime-dev, media-dev). Built spoke frontend (mobile-first, blue, 3 templates), hub frontend (desktop, navy, urgency queue, 2-column session), WebSocket real-time sync (per-session + hub-feed), Jitsi video consultation, CT image viewer (canvas + windowing), PWA icons + manifest fix, browser notifications with audio alerts. 529 tests pass, 85% coverage, +4,666 lines across 26 files. User noted spoke/hub should have truly separate login flows. Next: Phase 3 (ML experiments) or manual testing.

**Session 3 (2026-03-20)**: Phase 4 complete — 11 chapters written and migrated, cross-ref/citation audit clean (0 broken refs, 0 missing cites), old chapter duplicates removed. De-AI pass on Ch2/Ch3/Ch7/Ch9/Ch10 (~70 edits). 3 TikZ diagrams (research strategy, hub-spoke, system architecture). Spoke/hub login separation (/api/auth/spoke/login, /api/auth/hub/login, role middleware, 13 new tests). Screenshot placeholders (7 in Ch9, 4 in Ch10). Updated REALIGNMENT_PLAN. 542 tests pass, 85% coverage. RSNA Kaggle run still in progress.

**Session 4 (2026-03-24)**: Mothership vs drip-and-ship route comparison implemented in transfer engine (8 files, 8 new tests, committed df2802c). RSNA notebook split into 4: main v19 pushed (self-contained eval, no experiments.ml_training imports), analysis/ablation/densenet notebooks created. ISLES outputs downloaded from Kaggle (5 figure PDFs + results JSON), integrated into Ch7 (figure paths fixed for LaTeX). Ch8 §8.3.5 written documenting route comparison with Emberson/HERMES utility model. Emberson2014 added to references.bib. Analysis notebook audited and CQ500 discovery fixed. 552 tests pass, 82% coverage. RSNA main v19 running on Kaggle.

**Session 5 (2026-03-25 to 2026-03-26)**: Stroke risk screening engine (CHA₂DS₂-VASc, ABCD², ESRS, Framingham) with UI, API, tests, thesis section (committed 5374280). Complete stroke outcome prediction module: IST dataset loader (19,435 patients), 5 clinical scores (ASTRAL, DRAGON, THRIVE, PLAN, iScore) in followup.py, 4 ML models (LR 0.786, RF 0.784, GB 0.785, SVM 0.778) trained on real IST data, recovery trajectory prediction (exponential + 4 classes), DeLong statistical comparison (all ML > clinical scores p<0.001), 5 thesis-ready PDFs, 146 new tests, Ch8 §8.5 expanded (~1500 words). RSNA notebook v20/v21 errored on Kaggle; comprehensive audit found 5 undefined bridge variables causing silent figure skips; v22 pushed with 12 fixes (_NumpyEncoder, bridge variables, name mapping, None guards, ndim handling). RSNA v22 produced 5 figures but DeLong crashed; local fix completed (calibration.pdf + feature_importance.pdf + delong_comparison.json now in results/). Ch6 updated with new figures.

**Session 6 (2026-03-26 continued)**: ISLES Grad-CAM interpretability analysis: 4 CAM methods compared (GradCAM, GradCAM++, MultiLayer, EigenCAM), GradCAM++ wins by 7.6% IoU, size-stratified analysis (small <5%: IoU 0.020, medium 5-15%: IoU 0.100), Spearman rho=0.909 (p<0.0001), isles_gradcam.pdf + CAM_COMPARISON_SUMMARY.md generated, Ch7 §7.5.4 written with 2 tables + figure, de-AI'd. Local ISLES retraining completed: 384×384 + activation CAM loss + CutMix + label smoothing → 0.727 AUROC (worse than baseline 0.776, -6.3%) — negative result documenting classification-localization tradeoff. E2E hardening via 3-agent team: async audit middleware (BackgroundTasks), pessimistic/optimistic locking (version + SELECT FOR UPDATE + Alembic migration), toast notifications + global error handler, dashboard pagination, form loading states, 11 WebSocket integration tests. Fixed WebSocket test hang (wrong enum "thrombolysis_only" → "tpa_only", 422 caused infinite block on receive_json). Fixed hub-feed route shadowed by {session_id} path parameter (moved hub-feed route first). Fixed _find_nifti double-extension bug in datasets.py. Fixed ruff lint errors across 4 files. Cleaned stale files (~100MB: __pycache__, .pytest_cache, .DS_Store, htmlcov, redundant checkpoint). Pre-commit config: excluded experiments/figures/*.pdf from large file check. 4 new bib entries (Zhou 2016, Arun 2021, Saporta 2022, Zhang 2018). 932 tests pass, 86% coverage, committed 348082c and pushed.

---

## Key Decisions Made

1. **Database**: SQLite → PostgreSQL on Supabase (free tier). Migrate to AWS af-south-1 if latency matters.
2. **Deployment**: Docker + Vercel (free plan) with HTTPS.
3. **Real-time**: Supabase Realtime subscriptions (not custom WebSockets).
4. **Video**: Jitsi Meet via iframe (no server infrastructure needed).
5. **CT Viewer**: Cornerstone.js (browser-based, open source).
6. **Auth**: Supabase Auth with JWT + 3 roles (paramedic, clinician, specialist).
7. **Thesis structure**: 11 chapters inspired by Faure's approach (not copied).
8. **University**: Stellenbosch (not Wits). Same as Faure.
9. **Production-grade**: System must be accessible across SA, not localhost demo.

## Key File Paths

| File | Purpose |
|---|---|
| `docs/REALIGNMENT_PLAN.md` | This plan (read first every session) |
| `CLAUDE.md` | Project instructions and architecture |
| `PROGRESS.md` | Session-by-session change log |
| `docs/ML_EXPERIMENT_LOG.md` | ML experiment results |
| `thesis/main.tex` | Thesis master file |
| `thesis/chapters/` | Chapter LaTeX files |
| `thesis/references.bib` | Bibliography (~115 entries) |
| `experiments/notebooks/RSNA_ICH_Training.ipynb` | RSNA Kaggle notebook |
| `experiments/notebooks/ISLES_Ischemic_Training.ipynb` | ISLES Kaggle notebook |
| `experiments/figures/` | Thesis-ready figure PDFs |
| `experiments/results/kaggle/` | ML results and model checkpoints |
| `src/stroke_engine/` | Main application code |
| `src/stroke_engine/core/config.py` | App config (DATABASE_URL lives here) |
| `src/stroke_engine/db/session.py` | Database session (SQLite hack to remove) |
| `src/stroke_engine/api/dependencies.py` | Auth (needs Supabase JWT) |
| `src/stroke_engine/ui/templates/` | UI templates (spoke/hub to add) |
| `src/stroke_engine/ui/static/` | JS, CSS, service worker |
| `/Users/jaimekruger/Desktop/Learning/fuare_deep_2023.pdf` | Faure reference thesis |
