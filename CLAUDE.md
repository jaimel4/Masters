# CLAUDE.md — Project Instructions for AI Assistants

## Project Overview
Stroke Decision Support System — Masters thesis at Stellenbosch University.
Research/education only. NOT for clinical use.

**Thesis title:** A Telestroke Decision Support System for South Africa

## START OF SESSION — Read These First
1. **`docs/REALIGNMENT_PLAN.md`** — Master plan (11-chapter thesis, 5-phase build). Check phase status.
2. **This file** — Architecture, key commands, constraints.

## Current Priority (March 2026)

**Thesis realignment in progress.** Supervisor directed restructure following Faure (2023) as structural reference (dental X-ray DL system, Stellenbosch MEng). Key changes:

- **7 chapters → 11 chapters** (one chapter, one job; theory before building; component-based)
- **Localhost → production** (SQLite → PostgreSQL on Supabase, Docker, cloud deploy)
- **Telestroke demo needed** (spoke + hub frontends, real-time, video, CT viewer)
- **ML figures missing** (feature importance, calibration, Grad-CAM, ablation, architecture comparison)

See `docs/REALIGNMENT_PLAN.md` for the full 5-phase plan with file paths and checklists.

## Before Making Changes
1. **Run tests first**: `pytest tests/ -v` — all 500+ tests must pass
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
pytest tests/ -v                                        # Run all tests
pytest tests/ -v --cov=src/stroke_engine                # With coverage
pytest tests/experiments/test_ml_training.py -v          # ML tests only
ruff check src/ tests/                                  # Lint
black src/ tests/                                       # Format
uvicorn src.stroke_engine.api.main:app --reload          # Start server
```

## Repository Structure
```
stroke-decision-engine/
├── docs/                   # Plans and reference docs
│   ├── REALIGNMENT_PLAN.md     # ★ Master plan — read first every session
│   ├── ML_EXPERIMENT_LOG.md    # Experiment results (4 runs)
│   ├── ML_RESEARCH_PLAN.md     # ML pipeline plan
│   ├── MASTERS_DIRECTIONS.md   # Supervisor's original directions
│   ├── THESIS_PROPOSAL.tex     # Original proposal
│   └── THESIS_PROPOSAL.pdf
│
├── experiments/            # ML research pipeline
│   ├── ml_training/            # Training code (datasets, models, evaluation, viz)
│   │   ├── configs/default.yaml
│   │   ├── datasets.py         # RSNA/CQ500/ISLES loaders + synthetic
│   │   ├── features.py         # Handcrafted features (56-dim)
│   │   ├── models.py           # ResNet50, EfficientNet, DenseNet, ensemble
│   │   ├── train_baselines.py  # SVM/LR/RF + GridSearchCV
│   │   ├── train_deep.py       # ResNet-50 + focal loss + MixUp
│   │   ├── evaluate.py         # AUROC, bootstrap CIs, DeLong, ECE
│   │   ├── visualization.py    # ROC, confusion, Grad-CAM, calibration
│   │   └── compare_models.py   # Model comparison tables/figures
│   ├── notebooks/              # Kaggle notebooks (RSNA, ISLES)
│   ├── cases/                  # Synthetic case builders (208 cases)
│   ├── results/                # Metrics, checkpoints (90MB model)
│   ├── figures/                # Thesis-ready PDFs (12 figures)
│   ├── run_ablations.py        # Decision engine ablation runner
│   ├── run_agreement.py        # Triage-engine agreement analysis
│   └── run_sensitivity.py      # Sensitivity sweep runner
│
├── src/stroke_engine/      # The application
│   ├── api/                    # FastAPI routes (cases, decisions, telestroke, triage, ML, health)
│   ├── audit/                  # Middleware logging + decision tracking
│   ├── configs/                # clinical_parameters.yaml (evidence-based thresholds)
│   ├── core/                   # Domain models (Pydantic v2), config loader
│   ├── db/                     # SQLAlchemy ORM, repository pattern, session management
│   ├── decision/               # 3 engines: engine.py (standard), triage.py, transfer.py
│   ├── ml/                     # LVO + ICH inference wrappers
│   ├── report/                 # PDF report generation
│   └── ui/                     # Jinja2 templates, static JS/CSS, service worker, PWA
│
├── tests/                  # Test suite (500+ tests)
│   ├── unit/                   # Models, engines, DB, auth, audit (13 files)
│   ├── integration/            # API flows (5 files)
│   ├── clinical/               # Guideline compliance, DOAC, wake-up stroke (3 files)
│   ├── e2e/                    # Full workflows (2 files)
│   └── experiments/            # ML pipeline tests with synthetic data (1 file, 100+ tests)
│
├── thesis/                 # LaTeX thesis (currently 7 chapters, restructuring to 11)
│   ├── chapters/               # Chapter .tex files
│   ├── figures/                # Decision engine figures
│   ├── front/                  # abstract.tex
│   ├── main.tex                # Master document
│   └── references.bib          # 98 verified entries
│
├── .claude/agents/         # 13 Claude Code agent definitions
├── .github/workflows/      # CI (tests + lint) + thesis PDF build
├── CLAUDE.md               # This file
├── README.md
└── pyproject.toml          # Build config (hatchling), dependencies
```

## Architecture

### Decision Support System
- **3 decision engines**: `decision/engine.py` (standard tPA/EVT), `decision/triage.py` (prehospital RACE/LAMS/FAST), `decision/transfer.py` (inter-hospital)
- **Domain models**: `core/models.py` (Pydantic v2) — StrokeCase, DecisionResult, TriageCase, TransferDecision, TelestrokeSession
- **Clinical config**: `src/stroke_engine/configs/clinical_parameters.yaml` — all thresholds with AHA/ASA citations
- **ML inference**: LVO (ResNet) + ICH (trained ResNet-50). Both optional.
- **Database**: SQLite via SQLAlchemy (migrating to PostgreSQL — see REALIGNMENT_PLAN Phase 1)
- **API**: FastAPI with optional API key auth. Routes in `api/routes/`
- **UI**: Jinja2 templates + PWA (offline triage via service worker + IndexedDB)

### ML Results (Complete)
- **RSNA ICH**: ResNet-50 AUROC 0.973, RF 0.805, SVM 0.772, LR 0.763
- **CQ500 external validation**: ResNet-50 0.856, classical ML ~0.5
- **ISLES ischemic**: slice-level 0.776, patient-level 0.811
- **Checkpoint**: `experiments/results/checkpoints/best_resnet50_ich.pth` (90MB)

### What's NOT Built Yet (See REALIGNMENT_PLAN)
- Real-time telestroke (no WebSockets, no video, no live updates)
- Spoke + Hub separate frontends
- CT image viewer
- PostgreSQL / cloud deployment
- Docker containerization
- Real authentication (just optional API key currently)

### Kaggle Notebooks
- **RSNA ICH** (v14): https://www.kaggle.com/code/jaimekruger/rsna-ich-classical-ml-vs-deep-learning
- **ISLES** (v10): https://www.kaggle.com/code/jaimekruger/isles2022-ischemic-stroke-resnet50
- Push: `kaggle kernels push -p experiments/notebooks/`

## Git
- **Remote**: SSH (`git@github.com:jaimel4/Masters.git`)
- **Branch**: `main`
- **CI**: GitHub Actions runs tests + lint on push, builds thesis PDF on thesis/** changes
