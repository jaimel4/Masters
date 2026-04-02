# Master Status — Stroke Decision Support System

**Last updated**: 2026-04-02

---

## 1. Project Identity

| Field | Value |
|---|---|
| **Title** | A Telestroke Decision Support System for South Africa |
| **Degree** | MSc Computer Science, Stellenbosch University |
| **Student** | Jaime Kruger (jaimelkruger@outlook.com) |
| **Supervisor** | TBD (not yet on title page) |
| **Repo** | `git@github.com:jaimel4/Masters.git` (branch: `main`) |
| **Stack** | Python 3.11+, FastAPI, SQLAlchemy, PostgreSQL (Supabase), Jinja2, PyTorch, Docker, Vercel |
| **Reference thesis** | Faure (2023) — dental X-ray DL system, Stellenbosch MEng |
| **Tests** | 932 passing, 86% coverage |
| **Source** | ~15,500 lines Python across `src/stroke_engine/` |
| **Thesis** | 11 chapters, 4,498 lines LaTeX, 138 bib entries, 41 figures |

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
| DenseNet-121 ICH | RSNA 2019 | DenseNet-121 | 0.9732 (val) | Pending eval |

### Telestroke Platform
- **Spoke** (mobile-first, blue): login, dashboard, session creation, clinical data entry, CT upload
- **Hub** (desktop, navy): urgency queue, session detail, CT viewer, decision engine results, specialist override
- **Real-time**: WebSocket per-session + hub-feed broadcast, auto-reconnect
- **Video**: Jitsi Meet integration (session-specific rooms)
- **CT viewer**: Canvas-based with brain/subdural/bone windowing presets
- **Offline triage PWA**: Service worker + IndexedDB + background sync

### Infrastructure
- **Database**: PostgreSQL on Supabase (Session Pooler, IPv4), Alembic migrations (3, at head)
- **Auth**: Supabase JWT + API key fallback, 3 roles (paramedic, clinician, specialist)
- **Deployment**: Vercel (serverless), Docker (Dockerfile + docker-compose)
- **Concurrency**: Async audit middleware, pessimistic locking (SELECT FOR UPDATE), optimistic locking (version field)

### Analytics
- KPI engine: door-to-CT, door-to-decision, connection latency, offline sync delay, tPA rate, override rate
- Risk-adjusted benchmarking: O/E ratios with Poisson CIs, funnel plots
- Statistical process control: CUSUM + EWMA
- 7 API endpoints, Plotly.js hub dashboard

### Test Suite (932 tests, 86% coverage)
| Category | Files | Coverage |
|---|---|---|
| Unit | 13 files | Models, engines, DB, auth, audit, outcome prediction |
| Integration | 5 files | API flows |
| Clinical | 3 files | Guideline compliance, DOAC, wake-up stroke |
| E2E | 2 files | Full workflows |
| ML experiments | 1 file (100+ tests) | Pipeline with synthetic data |

---

## 3. Thesis Chapter Status

Overleaf-ready: all figures copied, paths fixed to `figures/`, screenshot placeholders created, cross-references fixed, 0 missing citations.

| Ch | Title | Lines | Status | Missing |
|---|---|---|---|---|
| 1 | Introduction | 129 | **Done** | — |
| 2 | Foundations of Deep Learning | 173 | **Done** | — |
| 3 | Brain Imaging and Preprocessing | 175 | **Done** | — |
| 4 | Stroke Pathophysiology and SA Context | 138 | **Done** | "200 neurologists" citation could be more recent |
| 5 | Related Work | 410 | **Done** | — |
| 6 | Haemorrhagic Stroke Detection | 679 | **Nearly done** | Ablation + architecture comparison sections need Kaggle outputs |
| 7 | Ischaemic Stroke Detection | 306 | **Done** | — |
| 8 | Clinical Decision Support Engines | 1,305 | **Nearly done** | Screening ML tables placeholder (lines 577–613) |
| 9 | The Telestroke Platform | 169 | **Done** | 7 screenshot placeholders (gray PDFs, need real captures) |
| 10 | Architecture and Deployment | 648 | **Done** | 4 screenshot placeholders, production testing metrics |
| 11 | Conclusion | 366 | **Done** | — |

**Figures**: 27 real PDFs + 11 screenshot placeholders + 3 TikZ diagrams = 41 total

---

## 4. ML Results Summary

### RSNA ICH Detection (Chapter 6)
| Model | RSNA AUROC [95% CI] | CQ500 AUROC [95% CI] |
|---|---|---|
| ResNet-50 | 0.973 [0.972, 0.974] | 0.856 [0.800, 0.907] |
| Random Forest | 0.805 | 0.553 |
| SVM (RBF) | 0.772 | 0.500 |
| Logistic Regression | 0.763 | 0.500 |
| DenseNet-121 | 0.9732 (val) | Pending eval notebook |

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
| ASTRAL (clinical score) | — |
| PLAN (clinical score) | 0.717 |
| iScore (clinical score) | 0.756 |

DeLong: all ML > PLAN and iScore (p<0.001).

### Decision Engine Evaluation (Chapter 8)
- 208 synthetic cases across 10 decision categories
- Ablation: LVO removal alters 81.1% of recommendations; DOAC removal: 0%
- Sensitivity: tPA→EVT crossover at 1.5h, EVT→conservative at 24.5h, BP threshold at 190mmHg
- Triage accuracy: sensitivity 0.75, specificity 0.47, accuracy 0.60

---

## 5. Phase Status

### Realignment Plan (5 Phases)
| Phase | Name | Status |
|---|---|---|
| 1 | Infrastructure (PostgreSQL, Supabase, Docker, Vercel, JWT) | **COMPLETE** |
| 2 | Telestroke Platform (spoke, hub, WebSockets, Jitsi, CT viewer, PWA) | **COMPLETE** |
| 3 | ML Experiments (RSNA, CQ500, ISLES, outcome prediction, figures) | **NEARLY COMPLETE** — ablation + DenseNet notebooks fixed, awaiting GPU |
| 4 | Thesis Restructure (7→11 chapters, de-AI pass, cross-ref audit) | **COMPLETE** |
| 5 | Polish (screenshots, production testing, supervisor name) | **IN PROGRESS** — placeholders created, testing pending |

### Expansion Plan (5 Phases)
| Phase | Name | Status |
|---|---|---|
| A | Risk Screening Engine (CHA₂DS₂-VASc, ABCD², ESRS, Framingham) | **COMPLETE** |
| B | Follow-up Tracking (outcome prediction, IST data, trajectory) | **COMPLETE** |
| C | Registry & Analytics (KPIs, benchmarking, SPC, dashboard) | **COMPLETE** |
| D | CHW Mobile Tool (BEFAST, offline PWA, multi-language) | **NOT STARTED** — planned July 2026 |
| E | Integration & Thesis (cross-module testing, production testing) | **NOT STARTED** — planned August 2026 |

---

## 6. Kaggle Notebooks

| Notebook | Kaggle ID | Status | Action Needed |
|---|---|---|---|
| RSNA main (v22) | `jaimekruger/rsna-ich-classical-ml-vs-deep-learning` | Partial (5 figs, DeLong crashed) | Local DeLong done; v23 ready if needed |
| ISLES (v10) | `jaimekruger/isles2022-ischemic-stroke-resnet50` | **COMPLETE** | 5 figures downloaded |
| Grad-CAM | `jaimekruger/rsna-ich-grad-cam-visualizations` | **COMPLETE** (v6) | Figure in Ch6 |
| Ablation | `jaimekruger/rsna-window-ablation` | Fixed locally | Push: `kaggle kernels push -p experiments/notebooks/rsna-ablation` (~6h) |
| DenseNet eval | `jaimekruger/rsna-ich-densenet-architecture-comparison` | Fixed locally | Upload checkpoint first, then push (~3h) |

### DenseNet Push Sequence
```bash
# 1. Upload checkpoint to Kaggle dataset
cd experiments/notebooks/kaggle-dataset-checkpoint && ./upload.sh

# 2. Verify both checkpoints present
kaggle datasets files jaimekruger/rsna-ich-resnet50-checkpoint

# 3. Push notebook
kaggle kernels push -p experiments/notebooks/rsna-densenet

# 4. Download outputs when complete
kaggle kernels output jaimekruger/rsna-ich-densenet-architecture-comparison -p /tmp/densenet-out/
cp /tmp/densenet-out/*.pdf experiments/figures/ && cp /tmp/densenet-out/*.pdf thesis/figures/
```

### Critical Fixes Applied to Notebooks
1. **SOPInstanceUID**: Extract from filename (`path.stem.replace("ID_", "")`), NOT DICOM header
2. **PatientID**: Read from DICOM header via `pydicom.dcmread(stop_before_pixels=True)`
3. **RSNA data path**: Use `rglob` for `/kaggle/input/competitions/rsna-intracranial-hemorrhage-detection/`
4. **Corrupt DICOMs**: try/except on `pixel_array`, return zeros
5. **CUDA compat**: Subprocess CUDA test before torch import
6. **Ablation specific**: `glob` → `rglob` for recursive DICOM discovery

---

## 7. What's Remaining

### Ready to Do Now
- [ ] Upload DenseNet checkpoint to Kaggle dataset (~5 min)
- [ ] Push ablation notebook when GPU quota available (~6h run)
- [ ] Push DenseNet eval notebook after checkpoint upload (~3h run)
- [ ] Build screening ML models on Kaggle stroke prediction dataset (~4h code + run)
- [ ] Build CHW Mobile Tool — Phase D (BEFAST engine, offline PWA, i18n, API, tests, thesis sections)

### Blocked on Kaggle GPU Quota
- [ ] Ablation notebook run (~6h)
- [ ] DenseNet eval notebook run (~3h)
- [ ] Screening ML training run (TBD)
- **Quota**: 30h/week rolling. Check: try pushing, if "quota reached" → still blocked.

### Blocked on Manual Action
- [ ] Real screenshots — run the app, capture 11 screens (spoke login, dashboard, session form; hub queue, session detail; Jitsi video; offline PWA; Swagger; DB schema; Docker; Vercel)
- [ ] Supervisor name on title page (`thesis/main.tex` line 56)
- [ ] Production testing — phone as spoke, laptop as hub, measure latency/sync/offline

### After Notebook Outputs Available
- [ ] Update Ch6 with ablation results (multi-window comparison section)
- [ ] Update Ch6 with architecture comparison results (ResNet vs DenseNet section)
- [ ] Copy output PDFs to `thesis/figures/`

### Phase D: CHW Mobile Tool (July 2026)
- [ ] `CHWScreeningCase` + `CHWScreeningResult` models
- [ ] `CHWScreeningEngine` (BEFAST scoring, BP/glucose flags, referral logic)
- [ ] Offline PWA (`chw-app.js`, service worker, IndexedDB, PIN auth)
- [ ] Multi-language i18n (en, af, xh, zu)
- [ ] API endpoints (`POST /api/chw/screen`, `POST /api/chw/sync`)
- [ ] Tests
- [ ] Thesis: §8.6 CHW Screening Engine, §9.x CHW Mobile Tool

### Phase E: Integration & Thesis (August 2026)
- [ ] Cross-module integration testing (screening → acute → follow-up → registry)
- [ ] Production testing on real devices with measured metrics
- [ ] Update Ch10 architecture diagram with all modules
- [ ] Stroke care continuum TikZ diagram
- [ ] Update Ch11 conclusion with expanded scope

---

## 8. Key Decisions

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
| University | Stellenbosch (not Wits) | — |

---

## 9. Repository Structure

```
stroke-decision-engine/
├── docs/
│   ├── MASTER_STATUS.md        ★ This file — read first every session
│   ├── REALIGNMENT_PLAN.md       Original 5-phase restructure plan
│   ├── EXPANSION_PLAN.md         4-module expansion plan (A–E)
│   ├── ML_EXPERIMENT_LOG.md      ML experiment results (4 runs)
│   └── ML_RESEARCH_PLAN.md       ML pipeline plan
│
├── experiments/
│   ├── ml_training/              Training code (datasets, models, evaluation, viz)
│   ├── notebooks/                Kaggle notebooks (RSNA, ISLES, ablation, DenseNet)
│   │   ├── rsna-ablation/          Multi-window ablation (fixed, ready to push)
│   │   ├── rsna-densenet/          Architecture comparison (fixed, ready to push)
│   │   └── kaggle-dataset-checkpoint/  Upload script for checkpoints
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

## 10. Key Commands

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

## 11. Known Issues & Warnings

| Issue | Severity | Notes |
|---|---|---|
| Ch8 screening ML tables (lines 577–613) are placeholder | Medium | Needs Kaggle stroke prediction dataset training |
| 11 screenshot placeholders (gray PDFs) | Medium | Need real captures from running system |
| `fig:screening-*` LaTeX warnings | Low | Will resolve when screening ML done |
| DeFilippis2016 bib entry | Low | Epub 2016, published 2017 in EHJ — key says 2016 |
| Supervisor name TBD | Low | One line in `thesis/main.tex:56` |
| Ch4 "200 neurologists" claim | Low | Cites Bryer2011 — may need more recent source |
| Phase D (CHW tool) not started | Planned | Scheduled for July 2026 |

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
| 8 | 2026-04-02 | Thesis Overleaf prep (figures copied, paths fixed, screenshot placeholders, cross-refs fixed, 8 bib entries added). Ch8 outcome prediction text updated. Ablation + DenseNet notebooks fixed. Quality review (3 critical, 9 important, 10 minor). |
