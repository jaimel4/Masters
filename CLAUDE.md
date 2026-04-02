# CLAUDE.md — Project Instructions for AI Assistants

## Project Overview
Stroke Decision Support System — Masters thesis at Stellenbosch University.
Research/education only. NOT for clinical use.

**Thesis title:** A Telestroke Decision Support System for South Africa

## START OF SESSION — Read These First
1. **`docs/MASTER_STATUS.md`** — Single source of truth: what's built, what's remaining, all phases, Kaggle status.
2. **This file** — Architecture, key commands, constraints.

## Current Status (April 2026)

System is substantially complete. 5 decision engines, telestroke platform (spoke + hub), ML pipelines (ICH AUROC 0.973, ISLES 0.811), outcome prediction on real IST data, analytics dashboard. 932 tests, 86% coverage. 11-chapter thesis is Overleaf-ready.

**Remaining:** Kaggle notebooks (ablation + DenseNet, fixed locally, need GPU quota), screening ML, real screenshots, production testing, CHW mobile tool (Phase D, July), supervisor name.

See `docs/MASTER_STATUS.md` for the full breakdown.

## Before Making Changes
1. **Run tests first**: `pytest tests/ -v` — all 932 tests must pass
2. **Read before editing**: Always read a file before modifying it
3. **Check clinical accuracy**: Changes to decision logic must align with AHA/ASA guidelines
4. **Run tests after**: Verify nothing broke

## Do NOT
- Remove clinical disclaimers or "research only" labels
- Change clinical thresholds without evidence citations
- Modify `src/stroke_engine/configs/clinical_parameters.yaml` without updating evidence references
- Delete or overwrite uncommitted work without asking
- Force push or destructive git operations
- Add dependencies without discussing with user first

## Key Commands
```bash
source .venv/bin/activate
pytest tests/ -v                                        # All 932 tests
pytest tests/ -v --cov=src/stroke_engine                # With coverage
pytest tests/experiments/test_ml_training.py -v          # ML tests only
ruff check src/ tests/                                  # Lint
black src/ tests/                                       # Format
uvicorn src.stroke_engine.api.main:app --reload          # Start server
```

## Repository Structure
```
stroke-decision-engine/
├── docs/
│   ├── MASTER_STATUS.md        ★ Read first — consolidated status
│   ├── EXPANSION_PLAN.md         Phase D (CHW tool) spec
│   ├── REALIGNMENT_PLAN.md       Historical phase checklists
│   ├── ML_EXPERIMENT_LOG.md      4 RSNA training runs
│   ├── MASTERS_DIRECTIONS.md     Supervisor's original directions
│   ├── THESIS_PROPOSAL.tex/pdf   Original proposal
│   └── archive/                  Superseded docs
│
├── experiments/
│   ├── ml_training/              Training code (datasets, models, eval, viz)
│   ├── notebooks/                Kaggle notebooks
│   │   ├── RSNA_ICH_Training.ipynb   Main RSNA notebook (v22)
│   │   ├── ISLES_Ischemic_Training.ipynb
│   │   ├── rsna-ablation/            Multi-window ablation (fixed, ready to push)
│   │   ├── rsna-densenet/            Architecture comparison (fixed, ready to push)
│   │   ├── rsna-gradcam/             Grad-CAM visualizations (complete)
│   │   ├── rsna-analysis/            Supplementary analysis
│   │   ├── stroke-outcome/           IST outcome prediction
│   │   └── kaggle-dataset-checkpoint/ Checkpoint upload script
│   ├── cases/                    Synthetic case builders (208 cases)
│   ├── results/                  JSON metrics, checkpoints
│   └── figures/                  27 thesis-ready PDFs
│
├── src/stroke_engine/            15,517 lines
│   ├── api/routes/               REST + WebSocket endpoints
│   ├── analytics/                KPIs, benchmarking, SPC
│   ├── audit/                    Middleware logging + decision tracking
│   ├── auth/                     Supabase JWT + API key auth
│   ├── configs/                  clinical_parameters.yaml (evidence-based)
│   ├── core/                     Pydantic v2 domain models, config
│   ├── db/                       SQLAlchemy ORM, repository, sessions
│   ├── decision/                 5 engines (standard, triage, transfer, screening, followup)
│   ├── ml/                       LVO + ICH inference wrappers
│   ├── report/                   PDF report generation
│   └── ui/                       Jinja2 templates, static JS/CSS, PWA
│
├── tests/                        932 tests, 86% coverage
│   ├── unit/                     Engines, models, DB, auth, audit, outcome
│   ├── integration/              API flows
│   ├── clinical/                 Guideline compliance, DOAC, wake-up stroke
│   ├── e2e/                      Full workflows
│   └── experiments/              ML pipeline (100+ tests, synthetic data)
│
├── thesis/                       Overleaf-ready (4,498 lines, 11 chapters)
│   ├── chapters/                 01-introduction.tex through 11-conclusion.tex
│   ├── figures/                  PDFs + TikZ + screenshots/
│   ├── front/                    abstract.tex
│   ├── main.tex                  Master document
│   └── references.bib            138 entries
│
├── alembic/                      Database migrations (3 applied to Supabase)
├── api/index.py                  Vercel serverless entry point
├── .claude/agents/               13 Claude Code agent definitions
├── .github/workflows/            CI (tests + lint) + thesis PDF build
├── CLAUDE.md                     This file
├── Dockerfile + docker-compose.yml
└── pyproject.toml                Build config (hatchling), dependencies
```

## Architecture

### Decision Support System
- **5 decision engines**: standard tPA/EVT (`decision/engine.py`), prehospital triage (`triage.py`), inter-hospital transfer (`transfer.py`), risk screening (`screening.py`), follow-up/outcome prediction (`followup.py`)
- **Domain models**: `core/models.py` (Pydantic v2) — StrokeCase, DecisionResult, TriageCase, TransferDecision, TelestrokeSession, ScreeningCase, FollowUpAssessment
- **Clinical config**: `configs/clinical_parameters.yaml` — all thresholds with AHA/ASA citations
- **Database**: PostgreSQL on Supabase (SQLite for tests), SQLAlchemy ORM, Alembic migrations
- **Auth**: Supabase JWT + API key fallback, 3 roles (paramedic, clinician, specialist)
- **API**: FastAPI REST + WebSocket endpoints
- **UI**: Spoke (mobile-first, blue) + Hub (desktop, navy), Jinja2 templates, PWA with offline triage

### ML Results
| Pipeline | Best Model | AUROC | External Val |
|---|---|---|---|
| RSNA ICH detection | ResNet-50 | 0.973 | CQ500: 0.856 |
| ISLES ischaemic | ResNet-50 | 0.811 (patient) | — |
| IST outcome prediction | Logistic Regression | 0.786 | — |

### Telestroke Platform
- Spoke + Hub separate frontends with role-based login
- WebSocket real-time sync (per-session + hub-feed broadcast)
- Jitsi video consultation, CT image viewer with windowing
- Offline triage PWA (service worker + IndexedDB + background sync)

### Analytics
- KPI engine (door-to-CT, door-to-decision, tPA rate, override rate)
- Risk-adjusted benchmarking (O/E ratios, Poisson CIs, funnel plots)
- CUSUM + EWMA statistical process control
- Plotly.js hub dashboard

## Kaggle Notebooks
See `docs/MASTER_STATUS.md` §4 for full status and push instructions.

- **RSNA main** (v22): `jaimekruger/rsna-ich-classical-ml-vs-deep-learning`
- **Grad-CAM** (v6, COMPLETE): `jaimekruger/rsna-ich-grad-cam-visualizations`
- **Ablation** (fixed, ready to push): `jaimekruger/rsna-window-ablation`
- **DenseNet** (fixed, ready to push): `jaimekruger/rsna-ich-densenet-architecture-comparison`
- **ISLES** (v10, COMPLETE): `jaimekruger/isles2022-ischemic-stroke-resnet50`

## Git
- **Remote**: SSH (`git@github.com:jaimel4/Masters.git`)
- **Branch**: `main`
- **CI**: GitHub Actions runs tests + lint on push, builds thesis PDF on thesis/** changes
