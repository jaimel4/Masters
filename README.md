# Stroke Decision Engine

A telestroke decision support system for South Africa. MSc thesis project at Stellenbosch University (Jaime Kruger, supervised by Dr Mkhuseli Ngxande). Research and education only — not for clinical use.

## What This Is

An end-to-end clinical decision support platform for acute stroke:

- **5 Decision engines** — tPA/EVT eligibility, triage, transfer, community screening, follow-up (AHA/ASA 2019 guidelines)
- **ML pipeline** — DenseNet-121 ICH detection (AUROC 0.975), IST outcome prediction, ISLES ischaemic segmentation
- **Domain adaptation** — CORAL, DANN, SHOT, TENT, CoTTA for source→target domain shift
- **Federated learning** — FedAvg, FedProx, FedBN with differential privacy (Opacus DP-SGD)
- **Uncertainty quantification** — MC Dropout, TTA, temperature scaling, conformal prediction
- **Telestroke platform** — Spoke (paramedic mobile) + Hub (specialist desktop) with WebSocket real-time sync
- **PWA offline triage** — Works without connectivity for community health workers
- **Analytics dashboard** — KPIs, SPC charts, benchmarking, door-to-needle tracking

## Quick Start

### Prerequisites

- Python 3.11+
- pip

### Install and run

```bash
git clone git@github.com:jaimel4/Masters.git stroke-decision-engine
cd stroke-decision-engine

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Core (webapp, API, decision engines)
pip install -e ".[dev]"

# Optional: ML inference (PyTorch + model dependencies)
pip install -e ".[ml,viz]"

# Copy and configure environment
cp .env.example .env
# Edit .env — for local demo, just set DEMO_MODE=true (default)

# Start server
uvicorn src.stroke_engine.api.main:app --reload
```

- **Web UI:** http://localhost:8000
- **Spoke (paramedic):** http://localhost:8000/spoke/login
- **Hub (specialist):** http://localhost:8000/hub/login
- **API docs:** http://localhost:8000/docs
- **Health:** http://localhost:8000/health

### Tests

```bash
pytest tests/ -v                                 # All 2019+ tests
pytest tests/ -v --cov=src/stroke_engine         # With coverage (~89%)
pytest tests/unit -v                             # Unit only
pytest tests/integration -v                      # API integration
pytest tests/clinical -v                         # Clinical validation
```

### Linting and formatting

```bash
pre-commit install        # Set up hooks (runs on commit)
ruff check src/ tests/    # Lint
black src/ tests/         # Format
```

## Project Structure

```
stroke-decision-engine/
├── src/stroke_engine/
│   ├── api/            # FastAPI routes (cases, decisions, triage, telestroke, ML, etc.)
│   ├── core/           # Pydantic v2 domain models, config
│   ├── decision/       # 5 engines: engine.py, triage.py, transfer.py, screening.py, followup.py
│   ├── ml/             # ICH detection, DA methods, federated learning, UQ
│   │   ├── da/         # Domain adaptation (CORAL, DANN, SHOT, TENT, CoTTA)
│   │   ├── federated.py  # FL simulation (FedAvg/FedProx/FedBN + DP-SGD)
│   │   └── uncertainty.py # MC Dropout, TTA, conformal, calibration
│   ├── analytics/      # KPIs, benchmarking, SPC
│   ├── audit/          # Audit trail middleware
│   ├── auth/           # JWT + cookie auth
│   ├── db/             # SQLAlchemy ORM, repositories
│   ├── report/         # PDF report generation
│   └── ui/             # Jinja2 templates, PWA, spoke/hub views
├── experiments/
│   ├── da/             # Domain adaptation entrypoints + PBS scripts
│   ├── fl/             # Federated learning entrypoints + PBS scripts
│   ├── figure_scripts/ # Thesis figure generation
│   ├── figures/        # Generated PDF figures
│   ├── cases/          # Synthetic test scenarios
│   └── notebooks/      # Kaggle notebooks + dataset staging
├── thesis/             # LaTeX source (main.tex, 11 chapters, appendices)
├── tests/              # pytest (unit, integration, clinical, experiments)
├── alembic/            # Database migrations (3, at head)
├── docs/               # Thesis proposal, examiner review, status
├── papers/             # Conference paper drafts
└── data/               # Gitignored datasets (IST, screening, CT)
```

## Configuration

### Environment variables

Copy `.env.example` to `.env`. For local development with demo mode (SQLite, no Supabase):

```bash
DEMO_MODE=true
```

For production (Supabase PostgreSQL):
- `DATABASE_URL` — PostgreSQL connection string
- `SUPABASE_URL` — Supabase project URL
- `SUPABASE_ANON_KEY` — Public anon key
- `SUPABASE_SERVICE_ROLE_KEY` — Service role key
- `SECRET_KEY` — Random string for CSRF tokens

### Clinical parameters

All clinical thresholds are in `src/stroke_engine/configs/clinical_parameters.yaml` with AHA/ASA citations. Do not modify without updating evidence references.

## ML Models

Model checkpoints are hosted on Kaggle (not in git):

```bash
pip install kaggle
kaggle datasets download jaimekruger/rsna-ich-resnet50-checkpoint \
  -p experiments/notebooks/kaggle-dataset-checkpoint/ --unzip
```

| Model | Task | Metric |
|-------|------|--------|
| DenseNet-121 | ICH detection (RSNA) | AUROC 0.975 |
| EfficientNet-B3 | ICH detection (RSNA) | AUROC 0.974 |
| ResNet-50 | ICH detection (RSNA) | AUROC 0.900 |
| CORAL (DenseNet-121) | DA → CQ500 | AUROC 0.842 |
| Logistic Regression | IST outcome prediction | AUROC 0.786 |
| U-Net | ISLES ischaemic segmentation | AUROC 0.811 (patient) |

## Data Sources

| Dataset | Purpose | Size | Location |
|---------|---------|------|----------|
| IST trial | Outcome prediction | 4.6 MB | `data/ist/IST_corrected.csv` |
| Stroke prediction | CHW screening | 312 KB | `data/screening/` |
| RSNA ICH 2019 | ICH detection training | 195 GB | CHPC only |
| CQ500 | External validation | 3.8 GB | CHPC only |

## Thesis

LaTeX source is in `thesis/`. Compile with:

```bash
cd thesis && latexmk -pdf main.tex
```

Requires MacTeX (macOS) or TeX Live (Linux). The thesis is also editable on Overleaf.

## API Overview

All API routes are versioned under `/api/v1/`. Full interactive documentation at `/docs` when the server is running.

| Area | Key Endpoints |
|------|--------------|
| Cases | `POST/GET /api/v1/cases/` |
| Decisions | `POST /api/v1/decisions/evaluate` |
| Triage | `POST /api/v1/triage/assess` |
| Telestroke | `POST /api/v1/telestroke/sessions`, WebSocket |
| Screening | `POST /api/v1/screening/assess` |
| ML | `GET /api/v1/ml/status`, `POST /api/v1/ml/predict` |
| Analytics | `GET /api/v1/analytics/kpis` |
| Follow-up | `POST /api/v1/followup/schedule` |

## CHPC (Lengau) Setup

For GPU training (RSNA/CQ500 experiments):

```bash
ssh lengau   # See ~/.ssh/config
cd ~/lustre/code/stroke-decision-engine
source ~/lustre/venvs/stroke/bin/activate
qsub experiments/fl/pbs/fl_lengau.pbs   # Submit FL job
```

Data on Lengau:
- RSNA: `~/lustre/data/rsna/`
- CQ500: `~/lustre/data/cq500/`
- Checkpoints: `~/lustre/checkpoints/`

## Reproducibility

To reproduce all results from scratch:

1. **ICH detection**: Run Kaggle notebooks (`experiments/notebooks/phase-a-baseline/`)
2. **Domain adaptation**: Submit PBS jobs (`experiments/da/*/pbs/`) on CHPC
3. **Federated learning**: Submit PBS jobs (`experiments/fl/pbs/`) on CHPC
4. **UQ analysis**: Run Kaggle notebook (`experiments/notebooks/phase-c-aleatoric/`)
5. **Outcome prediction**: `python experiments/run_sensitivity.py`
6. **Webapp + tests**: `pytest tests/ -v` (no GPU needed)

All trained checkpoints are archived on the Kaggle dataset for direct evaluation without retraining.

## License

MIT. This software is for research and education only. Not FDA-cleared. Must not be used for clinical decision-making without regulatory approval.
