# Phase A: Stroke Risk Screening Engine — Progress Tracker

**Started**: 2026-03-24
**Module**: 1 of `EXPANSION_PLAN.md`
**Status**: IN PROGRESS

## Build Order

### Phase A.1 — Backend (Steps 1-5)
- [ ] **Step 1**: Models — enums + ScreeningCase + ScreeningResult in `core/models.py`
- [ ] **Step 2**: Config — screening thresholds in `clinical_parameters.yaml`
- [ ] **Step 3**: Engine — `decision/screening.py` (~300 lines)
- [ ] **Step 4**: Tests — `tests/unit/test_screening_engine.py` (~50 tests)
- [ ] **Step 5**: API — `api/routes/screening.py` + register in `main.py`

### Phase A.2 — ML (Steps 7-8)
- [ ] **Step 7**: Kaggle notebook — `experiments/notebooks/stroke-risk-prediction/`
- [ ] **Step 8**: ML inference integration in `screening.py`

### Phase A.3 — UI (Step 9)
- [ ] **Step 9**: Screening wizard templates + spoke routes

### Phase A.4 — Thesis (Steps 6, 10)
- [ ] **Step 6**: BibTeX entries in `references.bib`
- [ ] **Step 10**: Thesis §8.X in `thesis/chapters/08-decision-engines.tex`

### Phase A.5 — Cleanup (Step 11)
- [ ] **Step 11**: Tick expansion plan checkboxes, run full tests

## Files To Create
- `src/stroke_engine/decision/screening.py`
- `src/stroke_engine/api/routes/screening.py`
- `tests/unit/test_screening_engine.py`
- `experiments/notebooks/stroke-risk-prediction/` (notebook + metadata)
- `src/stroke_engine/ui/templates/spoke/screening.html`
- `src/stroke_engine/ui/templates/spoke/screening_result.html`

## Files To Edit
- `src/stroke_engine/core/models.py` (append ~120 lines)
- `src/stroke_engine/configs/clinical_parameters.yaml` (append ~35 lines)
- `src/stroke_engine/api/main.py` (add 2 lines)
- `src/stroke_engine/ui/routes.py` (add 2 routes)
- `src/stroke_engine/ui/templates/spoke/dashboard.html` (add screening card)
- `thesis/references.bib` (append ~60 lines)
- `thesis/chapters/08-decision-engines.tex` (new §8.X ~200 lines)
- `docs/EXPANSION_PLAN.md` (tick checkboxes)

## Verification Commands
```bash
pytest tests/unit/test_screening_engine.py -v   # New tests pass
pytest tests/ -v                                  # All 544+ tests still pass
ruff check src/ tests/                            # No lint errors
```

## Resume Instructions
If resuming from a new session:
1. Read this file to see what's done
2. Read `CLAUDE.md` and `docs/REALIGNMENT_PLAN.md`
3. Continue from the first unchecked step above
4. Run tests after each step to verify
