# Stroke Decision Engine

Clinical decision support for acute ischemic stroke: treatment eligibility (tPA, EVT), LVO detection, and guideline-based workflow. Built for a Masters thesis; research/educational use only.

## Features

- **Decision engine** — tPA and EVT eligibility from AHA/ASA 2019 (time, BP, labs, hemorrhage, DOAC, wake-up stroke)
- **LVO detection** — ResNet-based model (transfer learning); optional image upload in UI
- **Web UI** — Case entry, AI analysis, evaluation, and decision view
- **API** — REST API for cases, decisions, and ML inference
- **Persistence** — SQLite; cases and decisions stored with full audit trail
- **Evidence-based** — Thresholds and logic referenced to guidelines (see `configs/clinical_parameters.yaml`)

## Quick Start

### Prerequisites

- Python 3.11+
- pip

### Install and run

```bash
# Clone and enter project
cd stroke-decision-engine

# Create virtual environment (use python3 if python is not 3.11+)
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install package with dev tools
pip install -e ".[dev]"

# Optional: ML (PyTorch) for LVO inference
pip install torch torchvision

# Start server
uvicorn stroke_engine.api.main:app --reload --host 0.0.0.0 --port 8000
```

- **Web UI:** http://localhost:8000
- **API docs:** http://localhost:8000/docs
- **Health:** http://localhost:8000/health

### Tests

```bash
# All tests
pytest -v

# With coverage
pytest --cov=src/stroke_engine --cov-report=html

# Unit only
pytest tests/unit -v

# Integration
pytest tests/integration -v

# Clinical validation
pytest tests/clinical -v
```

Pre-commit (format + lint): `pre-commit run --all-files`

## Project Structure

```
stroke-decision-engine/
├── src/stroke_engine/
│   ├── api/           # FastAPI app, routes (cases, decisions, health, ml)
│   ├── core/          # Pydantic models (StrokeCase, DecisionResult), config
│   ├── decision/      # DecisionEngine (tPA/EVT eligibility, steps)
│   ├── ml/            # LVO detector (ResNet), preprocessing, inference
│   ├── db/            # SQLAlchemy ORM, session, repositories
│   └── ui/            # Jinja2 templates, form routes
├── configs/
│   └── clinical_parameters.yaml   # Thresholds and citations
├── tests/
│   ├── unit/          # Models, engine, ML, DB
│   ├── integration/   # API (cases, decisions, ML, workflow)
│   └── clinical/      # Guideline validation, DOAC, wake-up stroke
├── PROGRESS.md        # Status and session log
└── MASTERS_THESIS_PLAN.md
```

## API Overview

| Area        | Endpoints |
|------------|-----------|
| Health     | `GET /health` |
| Cases      | `POST/GET/PUT/DELETE /api/v1/cases/`, `GET /api/v1/cases/{id}` |
| Decisions  | `POST /api/v1/decisions/evaluate` (body: `{"case_id": "..."}`), `GET /api/v1/decisions/case/{id}/latest` |
| ML         | `GET /api/v1/ml/status`, `POST /api/v1/ml/predict` (file), `POST /api/v1/ml/demo` (body: `{"simulate_lvo": true/false}`) |

Web UI: `/` (home), `/new-case`, `/evaluate/{case_id}`, `/cases`.

## Clinical Logic (summary)

- **tPA:** Time window 4.5 h (ECASS III), BP &lt;185/110, INR, platelets, glucose, no ICH, DOAC handling (48 h rule / reversal / level), wake-up/unknown onset → contraindicated.
- **EVT:** LVO, ASPECTS ≥6, NIHSS, time window 6 h standard / 6–24 h extended (DAWN/DEFUSE) with favorable perfusion imaging when onset unknown or wake-up.
- **References:** AHA/ASA 2019, ECASS III, HERMES, DAWN, DEFUSE 3, RE-VERSE AD, ANNEXA-4. See `configs/clinical_parameters.yaml` for values and citations.

## Documentation

- [PROGRESS.md](PROGRESS.md) — Current status, sprint, session log
- [MASTERS_THESIS_PLAN.md](MASTERS_THESIS_PLAN.md) — Thesis timeline and scope
- [docs/THESIS_EXPANSION_PLAN.md](docs/THESIS_EXPANSION_PLAN.md) — **Masters-level expansion:** ablation studies, sensitivity analysis, validation (research plan + experiments)
- [docs/SRS.md](docs/SRS.md) — Software Requirements Specification
- [docs/RISK_ANALYSIS.md](docs/RISK_ANALYSIS.md) — Risk analysis (intended use, misuse, mitigations)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Architecture overview and benefit/calibration notes
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — LVO detector model card
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) — Development and testing guide
- [experiments/README.md](experiments/README.md) — Ablation runner and case set
- API docs when running: http://localhost:8000/docs

## Development

- **Format:** `black src/ tests/`
- **Lint:** `ruff check src/ tests/`
- **Pre-commit:** `pre-commit install` then hooks run on commit
- **DB:** SQLite by default; delete `stroke_engine.db` to recreate schema after model changes

## License and disclaimer

MIT. This software is for research and education only. It is not FDA-cleared and must not be used for clinical decision-making without appropriate regulatory approval and validation.
