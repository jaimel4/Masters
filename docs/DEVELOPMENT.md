# Development Guide

Notes for developing and testing the Stroke Decision Engine.

## Environment

```bash
cd stroke-decision-engine
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional ML: pip install torch torchvision
```

If pip hits SSL errors on macOS, use:

```bash
pip install -e ".[dev]" --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org
```

## Code Quality

- **Format:** `black src/ tests/`
- **Lint:** `ruff check src/ tests/`
- **Pre-commit:** `pre-commit install` — runs trailing-whitespace, black, ruff on commit
- **Type check:** `mypy src/stroke_engine` (optional; mypy is not in pre-commit by default)

## Testing

| Command | Purpose |
|--------|---------|
| `pytest -v` | All tests |
| `pytest tests/unit -v` | Unit (models, engine, ML, DB) |
| `pytest tests/integration -v` | API (cases, decisions, ML, workflow) |
| `pytest tests/clinical -v` | Guideline validation, DOAC, wake-up stroke |
| `pytest --cov=src/stroke_engine --cov-report=html` | Coverage report in `htmlcov/` |

ML tests use PyTorch; first run may download weights. If tests fail with permission errors on `~/.cache/torch`, run with `pytest ...` outside a restricted sandbox or ensure the cache directory is writable.

## Health & Readiness

- **GET /health** — Liveness: app is running; returns status, version, timestamp.
- **GET /health/ready** — Readiness: checks database (required) and ML service (optional). `ready` is true when the database is reachable; ML can be down and the app is still considered ready for core decision support.

## API Authentication

- By default, API key is **disabled** (`API_KEY_ENABLED=false`). All `/api/v1/*` routes (cases, decisions, ML, report) are then unauthenticated.
- To require an API key: set `API_KEY_ENABLED=true` and either `API_KEY=your-secret` or use `SECRET_KEY` as the expected key. Clients must send **X-API-Key: your-secret** on every request to protected routes. Health and Web UI routes are not protected.

## Error Responses

- All 4xx/5xx responses use the same JSON shape: `{ "error": "...", "detail": "...", "code": "NOT_FOUND" | "VALIDATION_ERROR" | "UNAUTHORIZED" | ... }`. Validation errors (422) also include `"errors": [ { "loc": [...], "msg": "...", "type": "..." } ]`. See `src/stroke_engine/api/schemas.py` (ErrorResponse).

## Database

- Default: SQLite file `stroke_engine.db` (created in project root or as configured).
- Schema is created on app startup via `create_tables()`.
- **Schema changes / migrations:** There is no migration framework (e.g. Alembic) yet. After adding or changing ORM columns in `src/stroke_engine/db/models.py`, **delete `stroke_engine.db`** and restart the app so `create_tables()` recreates tables with the new schema. Back up any data you need before deleting.

## Key Files

- **Clinical thresholds:** `configs/clinical_parameters.yaml` — all values and citations.
- **Decision logic:** `src/stroke_engine/decision/engine.py` — tPA/EVT eligibility, benefit formulas, steps.
- **Domain models:** `src/stroke_engine/core/models.py` — StrokeCase, DecisionResult, etc.
- **API:** `src/stroke_engine/api/routes/` — cases, decisions, health, ml, report.
- **UI:** `src/stroke_engine/ui/templates/` — Jinja2 HTML; routes in `ui/routes.py`.
- **Architecture and model:** `docs/ARCHITECTURE.md`, `docs/MODEL_CARD.md`.

## Adding a New Clinical Criterion

1. Add any new fields to `StrokeCase` in `core/models.py`.
2. Add thresholds to `configs/clinical_parameters.yaml` with source citation.
3. Implement logic in `decision/engine.py` in `_evaluate_tpa_eligibility` or `_evaluate_evt_eligibility`.
4. Add a test in `tests/clinical/` that references the guideline.
5. If the field is persisted, add it to `db/models.py` and `db/repository.py` (create, update, to_domain).
6. Expose in API (`api/routes/cases.py` request models) and UI (`ui/templates/new_case.html`, `ui/routes.py`) if needed.

## CI

GitHub Actions runs on push/PR to `main` (and `develop`): install deps, ruff, black --check, mypy, pytest with coverage. See `.github/workflows/ci.yml`.
