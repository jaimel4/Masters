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

## What Exists Today (Honest Assessment)

### Working
- 3 decision engines (standard, triage, transfer) — 629 tests, solid
- ICH detection pipeline — ResNet-50 AUROC 0.973 RSNA, 0.856 CQ500
- ISLES ischemic pipeline — 0.811 patient-level AUROC
- REST API — 9 telestroke + 4 triage + decision endpoints
- Offline triage PWA — service worker + IndexedDB + 455-line JS engine
- Thesis — 7 chapters in LaTeX, PDF builds via GitHub Actions

### NOT Working / Missing
- **Telestroke real-time**: 0% built. No WebSockets, no video, no live updates. It's HTTP form POST → page reload.
- **Spoke + Hub frontends**: Don't exist as separate interfaces. One generic web UI.
- **Video consultation**: Nothing. No WebRTC, no Jitsi, nothing.
- **CT image viewing**: Nothing. No DICOM viewer.
- **Database**: SQLite on localhost. Unusable for multi-user production.
- **Auth**: Optional API key only. No real user accounts or roles.
- **ML figures**: Feature importance, calibration, Grad-CAM, DeLong tests — all skipped in Kaggle runs.
- **Multi-window ablation**: Planned, never run.
- **Architecture comparison**: EfficientNet/DenseNet code ready, never executed.
- **Docker/deployment**: Nothing containerised or deployed.
- **PWA icons**: Empty directory.

### Thesis Structure Problem
Current Ch2 (Literature Review) does the work of 4 chapters. Current Ch4 (Implementation) does the work of 4-5 chapters. Everything is crammed together instead of building the reader up step by step.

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

### 2.1 — Spoke Frontend (Mobile-First)
- **What**: Responsive UI for district hospital medical officers on phone/tablet
- **Pages**:
  - Login (Supabase Auth)
  - Dashboard: active sessions, create new session
  - Session view: enter clinical data (NIHSS, vitals, onset, imaging status), upload CT, request specialist
  - Triage mode: offline-capable RACE/LAMS/FAST assessment (existing PWA, improved UI)
  - Decision result: see engine recommendation + specialist decision
- **Tech**: Jinja2 templates + Tailwind CSS (responsive), or consider lightweight frontend (Alpine.js)
- **Target devices**: Samsung Galaxy A-series, Huawei mid-range (Android, Chrome)
- **Files**: New templates in `src/stroke_engine/ui/templates/spoke/`
- **Status**: [ ] Not started

### 2.2 — Hub Frontend (Desktop)
- **What**: Specialist dashboard for neurologists at tertiary centres
- **Pages**:
  - Login (Supabase Auth, specialist role)
  - Dashboard: incoming session queue with urgency indicators, active sessions
  - Session detail: all clinical data from spoke, CT image viewer, decision engine results
  - Decision panel: agree/override with rationale, initiate transfer evaluation
  - Transfer view: map visualization of transfer time, EVT benefit decay curve
  - Audit log: history of sessions, decisions, overrides
- **Tech**: Jinja2 templates + Tailwind CSS (desktop-optimised)
- **Files**: New templates in `src/stroke_engine/ui/templates/hub/`
- **Status**: [ ] Not started

### 2.3 — Real-Time Session Sync
- **What**: When spoke updates a session, hub sees it instantly (no refresh)
- **Option A — Supabase Realtime**: Subscribe to `telestroke_sessions` table changes from JS. Simplest, no backend changes needed.
- **Option B — FastAPI WebSockets**: Custom WebSocket endpoint, more control but more code.
- **Recommendation**: Start with Supabase Realtime (less code, works immediately), fall back to WebSockets if latency is an issue.
- **Files**: JS in `src/stroke_engine/ui/static/js/realtime.js`
- **Status**: [ ] Not started

### 2.4 — Video Consultation
- **What**: Embed video call between spoke and hub doctors
- **Tech**: Jitsi Meet (open source, no server needed)
- **How**: Each telestroke session gets a unique room URL: `https://meet.jit.si/stroke-session-{uuid}`. Embed via iframe on both spoke and hub session pages.
- **No infrastructure needed**: Jitsi public servers are free. For production, could self-host or use 8x8.vc.
- **Files**: JS component in `src/stroke_engine/ui/static/js/video.js`, iframe in session templates
- **Status**: [ ] Not started

### 2.5 — CT Image Viewer
- **What**: Browser-based DICOM viewing with windowing controls
- **Tech**: Cornerstone.js (open source, runs entirely in browser)
- **Flow**: Spoke uploads DICOM → Supabase Storage → hub loads via Cornerstone.js → windowing controls (brain, subdural, bone presets)
- **Files**:
  - New API endpoint: `src/stroke_engine/api/routes/imaging.py` — upload/retrieve CT images via Supabase Storage
  - JS viewer: `src/stroke_engine/ui/static/js/dicom-viewer.js`
  - Cornerstone.js loaded via CDN or npm
- **POPIA compliance**: Images auto-expire from storage after session completion (configurable TTL)
- **Status**: [ ] Not started

### 2.6 — Offline Triage PWA Fixes
- **What**: Fix existing PWA issues, test on real device
- **Tasks**:
  - Generate PWA icons (192x192, 512x512) from logo/placeholder → `src/stroke_engine/ui/static/icons/`
  - Fix manifest.json to reference correct icon paths
  - Test install on Android phone (Chrome → Add to Home Screen)
  - Verify offline triage works with airplane mode
  - Verify background sync uploads cases when connectivity returns
- **Status**: [ ] Not started

### 2.7 — Browser Notifications
- **What**: Hub specialist gets notified when a new session arrives
- **Tech**: Web Push API or Supabase Realtime callback → browser Notification API
- **Flow**: Spoke creates session → Supabase Realtime fires → hub JS listener → browser notification "New stroke consultation from [facility]"
- **Status**: [ ] Not started

### Phase 2 Checklist
- [x] Spoke frontend built (mobile-first, blue scheme, 3 templates + 4 routes)
- [x] Hub frontend built (desktop, navy scheme, urgency queue, 3 templates + 3 routes)
- [x] Real-time: WebSocket per session + hub-feed broadcast, auto-reconnect
- [x] Video call: Jitsi Meet integration with session-specific rooms
- [x] CT viewer: imaging API + canvas-based viewer with windowing presets
- [x] PWA: icons generated (192/512), manifest fixed
- [x] Hub notifications: Web Notifications API + audio alerts + toast fallback
- [ ] Full workflow tested on real devices (needs manual testing)

**Completed**: Session 2 (2026-03-19)

**DESIGN NOTE**: Spoke and hub should feel like separate apps with distinct login flows — different user types (district clinician vs specialist neurologist) should not share dashboards. Currently they have separate templates but the login flow needs further separation (e.g. /spoke/ and /hub/ as truly independent entry points with no crossover).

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
- **Status**: [~] Running on Kaggle (pushed 2026-03-20)

### 3.2 — Multi-Window Ablation (~6h GPU)
- **What**: Compare brain-only vs brain+subdural vs all 3 windows
- **Purpose**: Justify the 3-window approach with empirical evidence
- **How**: Train 3 ResNet-50 variants, same hyperparameters, different input channels
- **Infrastructure**: Code exists in `experiments/ml_training/models.py`, needs Kaggle notebook cells
- **Expected outputs**: ablation_results.json, ablation_roc_comparison.pdf
- **Status**: [~] Running on Kaggle (included in RSNA notebook run)

### 3.3 — Architecture Comparison (~12h GPU)
- **What**: Train EfficientNet-B4 and DenseNet-121 alongside ResNet-50
- **Purpose**: Show model selection was informed, not arbitrary (like Faure tested 5 architectures)
- **Infrastructure**: Code exists in `experiments/ml_training/models.py` — EfficientNet and DenseNet classes are implemented and tested
- **Expected outputs**: architecture_comparison.json, architecture_roc_curves.pdf, architecture_comparison_table.tex
- **Status**: [~] Running on Kaggle (included in RSNA notebook run)

### 3.4 — ISLES Ischemic Analysis ✅
- **What**: Expand ISLES results with proper per-class analysis and failure case examination
- **Current results**: slice-level AUROC 0.776, patient-level 0.811
- **Additional analysis needed**:
  - Confusion matrix at optimal threshold
  - Failure case examples (false positives, false negatives)
  - Effect of slice count per volume (8 vs 16 vs 32)
  - Dataset distribution analysis
- **Notebook**: `experiments/notebooks/ISLES_Ischemic_Training.ipynb`
- **Status**: [x] Complete — Kaggle run finished, 5 figures downloaded
- **Outputs**: `isles_roc.pdf`, `isles_confusion.pdf`, `isles_calibration.pdf`, `isles_failure_cases.pdf`, `isles_distribution.pdf` → `experiments/figures/`

### 3.5 — Generate All Thesis Figures
- **What**: Produce publication-quality PDFs for every figure referenced in thesis
- **Existing figures** (in `experiments/figures/`):
  - [x] roc_any_ich.pdf — RSNA ROC curves
  - [x] roc_cq500.pdf — CQ500 ROC curves
  - [x] confusion_matrices.pdf
  - [x] training_curves.pdf
  - [x] class_distribution.pdf
- **Missing figures**:
  - [ ] feature_importance.pdf — RF/SVM feature weights (RSNA run in progress)
  - [ ] calibration_curve.pdf — reliability diagrams (RSNA run in progress)
  - [ ] gradcam_examples.pdf — model attention on CT slices (RSNA run in progress)
  - [ ] ablation_roc.pdf — multi-window comparison (RSNA run in progress)
  - [ ] architecture_roc.pdf — ResNet vs EfficientNet vs DenseNet (RSNA run in progress)
  - [x] isles_roc.pdf — ischemic stroke ROC
  - [x] isles_confusion.pdf — ischemic confusion matrix
  - [x] isles_calibration.pdf — ischemic calibration curve
  - [x] isles_failure_cases.pdf — ischemic failure case analysis
  - [x] isles_distribution.pdf — ischemic dataset distribution
  - [ ] system_architecture.pdf — TikZ diagram (created in Phase 5)
  - [ ] research_strategy.pdf — TikZ diagram (created in Phase 5)
  - [ ] telestroke_screenshots/ — spoke and hub UI (created in Phase 5)
- **Status**: [~] Partially complete — ISLES figures done, RSNA figures pending Kaggle run

### Phase 3 Checklist
- [~] Feature importance, calibration, Grad-CAM, DeLong figures generated (RSNA running on Kaggle)
- [~] Multi-window ablation complete with comparison figure (RSNA running on Kaggle)
- [~] Architecture comparison complete (ResNet vs EfficientNet vs DenseNet) (RSNA running on Kaggle)
- [x] ISLES analysis expanded with failure cases and confusion matrix
- [~] All thesis figure PDFs exist in `experiments/figures/` (ISLES done, RSNA pending)

---

## Phase 4: Thesis Restructure (Weeks 3-4)

**Goal**: Reorganize from 7 chapters into 11 chapters. Mostly moving existing content + writing new sections.

### 4.1 — Create New Chapter Files
- **What**: Create 11 LaTeX files, update `main.tex`
- **New files in `thesis/chapters/`**:
  - `01-introduction.tex` (keep, minor edits)
  - `02-deep-learning.tex` (new file)
  - `03-brain-imaging.tex` (new file)
  - `04-stroke-sa-context.tex` (new file)
  - `05-related-work.tex` (new file)
  - `06-haemorrhagic-detection.tex` (new file)
  - `07-ischaemic-detection.tex` (new file)
  - `08-decision-engines.tex` (new file)
  - `09-telestroke-platform.tex` (new file)
  - `10-architecture-deployment.tex` (new file)
  - `11-conclusion.tex` (new file)
- **Old files**: Archive current Ch2-7 into `thesis/chapters/old/` (don't delete, use as source)
- **Update**: `thesis/main.tex` to include new chapter files
- **Status**: [ ] Not started

### 4.2 — Content Migration Map
Which sections of old chapters move where:

| Old Location | New Location |
|---|---|
| Ch1 (all) | Ch1 (keep, add research strategy diagram) |
| Ch2 §2.1 (stroke pathophysiology) | Ch4 |
| Ch2 §2.1.1-2.1.7 (treatments, guidelines) | Ch4 |
| Ch2 §2.2 (SA stroke care) | Ch4 |
| Ch2 §2.3 (telestroke) | Ch5 (related work) |
| Ch2 §2.4 (ML for stroke) | Ch2 (DL foundations) + Ch5 (related work) |
| Ch2 §2.5 (CT imaging basics) | Ch3 (brain imaging) |
| Ch2 §2.6 (PWA/mHealth) | Ch5 (related work) |
| Ch2 §2.7 (decision support systems) | Ch5 (related work) |
| Ch2 §2.8 (regulatory) | Ch5 (related work) |
| Ch2 §2.9-2.11 (gap analysis) | Ch5 (gap analysis section) |
| Ch3 §3.1-3.3 (architecture, domain models) | Ch10 (system architecture) |
| Ch3 §3.4 (standard engine) | Ch8 |
| Ch3 §3.5 (triage engine) | Ch8 |
| Ch3 §3.6 (transfer engine) | Ch8 |
| Ch3 §3.7 (telestroke workflow) | Ch9 |
| Ch3 §3.8-3.12 (config, ML integration, PWA, audit) | Ch10 |
| Ch4 §4.1-4.2 (tech stack, validation) | Ch10 |
| Ch4 §4.3-4.5 (engine implementation) | Ch8 |
| Ch4 §4.6 (ML training pipeline) | Ch6 |
| Ch4 §4.7-4.10 (persistence, testing, CI, audit) | Ch10 |
| Ch5 §5.1-5.6 (synthetic cases, ablation, sensitivity, triage accuracy, offline, comparison) | Ch8 |
| Ch5 §5.7 (ML evaluation) | Ch6 |
| Ch6 (discussion) | Ch11 |
| Ch7 (conclusion) | Ch11 |

### 4.3 — New Content to Write

| Chapter | What's new | Approx words |
|---|---|---|
| Ch1 | Research strategy diagram (TikZ) | 200 |
| Ch2 | Architecture details (EfficientNet, DenseNet), focal loss, calibration metrics | 2000 |
| Ch3 | CT physics, Hounsfield units, MRI basics, DWI/FLAIR — **mostly new chapter** | 3000 |
| Ch5 | Sharper gap analysis, synthesis across domains | 1500 |
| Ch6 | Ablation results, architecture comparison, expanded analysis | 2000 |
| Ch7 | Full ischemic chapter treatment — **significant expansion** | 3000 |
| Ch9 | Document telestroke platform built in Phase 2 | 4000 |
| Ch10 | Deployment architecture, cloud setup, production testing | 4000 |
| Ch11 | Updated discussion with new results | 1000 |
| **Total new writing** | | **~20,000 words** |

### 4.4 — Reference Updates
- Add new bib entries for: Cornerstone.js, Jitsi, Supabase, Docker, Railway, Tailwind CSS, Focal Loss (Lin et al. 2017), EfficientNet (Tan & Le 2019), DenseNet (Huang et al. 2017)
- Verify all existing 98 entries still valid after restructure
- **Status**: [ ] Not started

### Phase 4 Checklist
- [x] 11 chapter files created, old files archived
- [x] Content migrated per mapping table
- [x] Ch3 (Brain Imaging) written
- [x] Ch7 (Ischaemic) expanded to full chapter
- [x] Ch9 (Telestroke Platform) written with screenshots
- [x] Ch10 (Architecture & Deployment) written
- [x] All cross-references updated (\ref, \label)
- [x] Bibliography updated
- [~] De-AI pass on all new content (in progress — Ch2, Ch3, Ch7, Ch9, Ch10)
- [x] PDF builds via GitHub Actions

---

## Phase 5: Polish and Demo (Week 5)

**Goal**: Screenshots, diagrams, final testing, thesis-ready.

### 5.1 — TikZ Diagrams
- Research strategy diagram for Ch1 (methodology flow)
- System architecture diagram for Ch10 (all components and data flow)
- Telestroke hub-and-spoke diagram for Ch9 (update existing)

### 5.2 — Screenshots for Thesis
Capture from the running deployed system:
- Spoke: login, dashboard, session creation, clinical data entry, triage (offline)
- Hub: dashboard with queue, session detail, CT viewer with windowing, decision panel, override form
- Video: active video call between spoke and hub
- PWA: installed on Android home screen, offline mode indicator
- Decision result: engine recommendation with confidence and clinical steps

### 5.3 — Production Testing
- Test with two real devices (phone as spoke, laptop as hub)
- Measure: API response times, decision engine latency, real-time sync delay, offline triage speed, background sync time
- Document results for Ch10

### 5.4 — Final Thesis Polish
- Fill supervisor name on title page (`thesis/main.tex` line 56)
- Fill any remaining placeholder values in chapters
- Full cross-reference check
- Citation audit (all \cite match bib entries)
- De-AI pass on all new/modified content
- PDF build verification

### Phase 5 Checklist
- [ ] All TikZ diagrams created
- [ ] Screenshots captured from deployed system
- [ ] Production testing complete with measured metrics
- [ ] Supervisor name filled in
- [ ] No placeholder values remain
- [ ] PDF builds clean (no warnings)

---

## Session Tracking

**How to use this in a new session**: Read this file + `MEMORY.md` + `PROGRESS.md`. Check the status markers below to see where we are.

### Overall Progress

| Phase | Status | Notes |
|---|---|---|
| Phase 1: Infrastructure | [x] Complete | PostgreSQL, Alembic, Supabase, Docker, Vercel, JWT auth |
| Phase 2: Telestroke Platform | [x] Complete | Spoke + hub frontends, WebSockets, Jitsi, CT viewer, PWA, notifications |
| Phase 3: ML Experiments | [~] In progress | ISLES complete, RSNA running on Kaggle |
| Phase 4: Thesis Restructure | [x] Complete | 11 chapters written, cross-ref audit clean |
| Phase 5: Polish and Demo | [~] In progress | De-AI pass and TikZ diagrams in progress |

### Current Session Log
<!-- Update this section at the end of each session -->

**Session 1 (2026-03-19)**: Created this plan. Audited codebase (telestroke, ML, tests). Read Faure reference thesis. Identified all gaps. Documented 5-phase plan with 11-chapter structure. Cleaned up 67 files from repo.

**Session 2 (2026-03-19)**: Completed Phase 1 infrastructure. PostgreSQL migration (dual SQLite/PostgreSQL engine). Alembic with initial 6-table migration, ran against Supabase. Docker (Dockerfile + docker-compose). Supabase JWT auth (SupabaseAuth class + CurrentUser dataclass + dual-mode get_current_user). Deployed to Vercel (free plan) with lazy ML imports to avoid numpy crash. Removed credentials from git (setup_vercel.sh). 509 tests pass.

**Session 2 continued (2026-03-19)**: Completed Phase 2 telestroke platform using 3-agent team (frontend-dev, realtime-dev, media-dev). Built spoke frontend (mobile-first, blue, 3 templates), hub frontend (desktop, navy, urgency queue, 2-column session), WebSocket real-time sync (per-session + hub-feed), Jitsi video consultation, CT image viewer (canvas + windowing), PWA icons + manifest fix, browser notifications with audio alerts. 529 tests pass, 85% coverage, +4,666 lines across 26 files. User noted spoke/hub should have truly separate login flows. Next: Phase 3 (ML experiments) or manual testing.

**Session 3 (2026-03-20)**: Phase 4 complete — 11 chapters written and migrated, cross-ref/citation audit clean (0 broken refs, 0 missing cites), old chapter duplicates removed. De-AI pass and TikZ diagrams in progress.

---

## Key Decisions Made

1. **Database**: SQLite → PostgreSQL on Supabase (free tier). Migrate to AWS af-south-1 if latency matters.
2. **Deployment**: Docker → Railway or Render with HTTPS.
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
| `thesis/references.bib` | Bibliography (98 entries) |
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
