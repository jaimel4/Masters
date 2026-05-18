# CLAUDE.md — Project Instructions for AI Assistants

## Project Overview
Stroke Decision Support System — MSc thesis at Stellenbosch University.
**Title:** A Telestroke Decision Support System for South Africa
**Supervisor:** Dr Mkhuseli Ngxande
Research/education only. NOT for clinical use.

## Start of Session
1. Read `docs/MASTER_STATUS.md` — single source of truth
2. Go to **§6 Complete Roadmap** — find where we left off (first unchecked item)
3. Check Kaggle notebook statuses if relevant: `kaggle kernels status jaimekruger/rsna-window-ablation`
4. Ask the user what they want to work on, or continue from the roadmap

## End of Session
1. Update `docs/MASTER_STATUS.md` §6 — check off completed items with `[x]`
2. Add a row to §12 Session History with date and summary of work done
3. Commit changes if the user asks

## Before Making Changes
1. **Run tests first**: `pytest tests/ -v` — all 2019+ tests must pass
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
- Suggest checking Zotero or original PDFs (user doesn't use these)
- Fabricate references — every bib entry must be verifiable

## Key Commands
```bash
source .venv/bin/activate
pytest tests/ -v                                        # All 2019+ tests
pytest tests/ -v --cov=src/stroke_engine                # With coverage
pytest tests/experiments/test_ml_training.py -v          # ML tests only
ruff check src/ tests/                                  # Lint
black src/ tests/                                       # Format
uvicorn src.stroke_engine.api.main:app --reload          # Start server
```

## Architecture Quick Reference
- **5 decision engines**: `decision/engine.py` (tPA/EVT), `triage.py`, `transfer.py`, `screening.py`, `followup.py`
- **Domain models**: `core/models.py` (Pydantic v2)
- **Clinical config**: `configs/clinical_parameters.yaml` — all thresholds with AHA/ASA citations
- **Database**: PostgreSQL on Supabase, SQLAlchemy ORM, Alembic migrations (3, at head)
- **Auth**: Supabase JWT written but not yet wired in; demo cookie auth active
- **API**: FastAPI REST + WebSocket
- **UI**: Spoke (mobile, blue) + Hub (desktop, navy), Jinja2, PWA offline triage
- **ML**: DenseNet-121 (ICH AUROC 0.975), ISLES (0.811 patient), IST outcome (0.786)
- **Analytics**: KPIs, benchmarking, SPC, Plotly.js dashboard

## Git
- **Remote**: `git@github.com:jaimel4/Masters.git`
- **Branch**: `main`
- **CI**: GitHub Actions (tests + lint on push, thesis PDF on thesis/** changes)

## Everything Else
See `docs/MASTER_STATUS.md` for:
- Full roadmap with all remaining work (§6)
- Audit findings and context (§7)
- PhD research design (§8)
- Kaggle notebook reference (§5)
- Repository structure (§10)

See `CONTEXT.md` for:
- Accumulated technical gotchas (CHPC, Kaggle, codebase)
- Complete ML results tables
- User preferences and style constraints
- External resource locations and credentials
