# CLAUDE.md — Project Instructions for AI Assistants

## Project Overview
Stroke Decision Support System — Masters thesis project for South African healthcare context.
Research/education only. NOT for clinical use.

## Before Making Changes
1. **Run tests first**: `pytest tests/ -v` — all 302+ tests must pass
2. **Read before editing**: Always read a file before modifying it
3. **Check clinical accuracy**: Any changes to decision logic must align with AHA/ASA guidelines (see `configs/clinical_parameters.yaml` for evidence sources)
4. **Run tests after**: Verify nothing broke

## Do NOT
- Remove clinical disclaimers or "research only" labels
- Change clinical thresholds without evidence citations
- Modify `configs/clinical_parameters.yaml` without updating evidence references
- Delete or overwrite uncommitted work without asking
- Force push or destructive git operations
- Add dependencies without discussing with user first

## Key Commands
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src/stroke_engine --cov-report=term-missing

# Lint
ruff check src/ tests/

# Format
black src/ tests/

# Start server
uvicorn src.stroke_engine.api.main:app --reload
```

## Architecture
- **3 decision engines**: `decision/engine.py` (standard), `decision/triage.py` (prehospital), `decision/transfer.py` (inter-hospital)
- **Domain models**: `core/models.py` (Pydantic v2) — StrokeCase, DecisionResult, TriageCase, TransferDecision, TelestrokeSession
- **Clinical config**: `configs/clinical_parameters.yaml` — all thresholds evidence-based with AHA/ASA citations
- **ML**: Inference-only (no training). LVO (ResNet) + ICH (3D U-Net). Both optional.
- **Database**: SQLite via SQLAlchemy. Repository pattern in `db/repository.py`
- **API**: FastAPI with optional API key auth. Routes in `api/routes/`
- **UI**: Jinja2 templates + PWA (offline triage via service worker + IndexedDB)

## Current Priority (as of Feb 2026)
- Phase 4 — Thesis writing (Chapters 1, 3, 4, 6, 7 pending)
- See `PROGRESS.md` for full status and session logs
