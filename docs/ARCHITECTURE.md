# Architecture Overview

**Stroke Decision Engine** — High-level architecture for code and documentation.

---

## 1. System context

```
┌─────────────┐     ┌──────────────────────────────────────────────────┐     ┌─────────────┐
│   Web UI    │────▶│                  FastAPI app                      │────▶│   SQLite    │
│  (Jinja2)   │     │  /health, /api/v1/cases, /decisions, /ml, /report │     │   (ORM)     │
└─────────────┘     └──────────────────────────────────────────────────┘     └─────────────┘
       │                              │
       │                              ├──▶ DecisionEngine (eligibility, benefit, steps)
       │                              ├──▶ LVOInferenceService (optional ML)
       │                              └──▶ ReportLab (PDF)
       │
       └──▶ Same origin; UI posts to API for cases, evaluate, ML, report
```

- **Users** interact via browser (Web UI) or API clients (REST).
- **Persistence:** SQLite by default; cases and decisions stored via SQLAlchemy ORM.
- **Optional:** ML inference (LVO probability); app remains ready when DB is up even if ML is unavailable.

---

## 2. Package layout

| Package       | Role |
|---------------|------|
| `api/`        | FastAPI app, routes (cases, decisions, health, ml, report), dependencies (auth), schemas (errors). |
| `core/`       | Pydantic models (StrokeCase, DecisionResult, eligibility, benefit, steps), Settings, ClinicalConfig. |
| `decision/`   | DecisionEngine: tPA/EVT eligibility, benefit calculations, recommendation, confidence, clinical steps. |
| `ml/`         | LVO detector (ResNet), preprocessing, inference service; optional. |
| `db/`         | SQLAlchemy ORM (CaseORM, DecisionORM), session, repositories (CRUD, decision reconstruction). |
| `report/`     | PDF generation (ReportLab) from case + decision. |
| `ui/`         | Jinja2 templates, form routes (new case, evaluate, decision view). |

Configuration: `configs/clinical_parameters.yaml` (thresholds and citations); environment via `core.config.Settings`.

---

## 3. Data flow (decision path)

1. **Case entry:** Client creates/updates a case (API or UI) → `CaseRepository.create/update` → `CaseORM`.
2. **Evaluate:** Client calls `POST /api/v1/decisions/evaluate` with `case_id` → load case from DB → `DecisionEngine.evaluate(case)` → `DecisionResult` (recommendation, eligibility, confidence, steps) → `DecisionRepository.create` → response.
3. **Retrieve decision:** `GET /api/v1/decisions/{id}` or `GET /api/v1/decisions/case/{case_id}/latest` → load from DB → `DecisionRepository.to_domain(DecisionORM)` → `DecisionResult` → response.
4. **Report:** `GET /api/v1/report/case/{case_id}` → load case (and latest decision if needed) → `generate_decision_pdf(case, decision)` → PDF response.

Eligibility and benefit formulas are in `decision/engine.py`; thresholds come from `ClinicalConfig` / YAML. See [SRS.md](SRS.md) and `configs/clinical_parameters.yaml`.

---

## 4. Benefit and calibration (equations)

Decision engine uses **utility-style benefit estimates** (not calibrated probabilities for external validation). Implemented in `decision/engine.py`:

- **tPA benefit:** Base probability of good outcome, time decay (half-life from config, Emberson et al.), SICH risk (NINDS/SITS-MOST), age modifier; utility = good outcome − penalty × SICH. See `_calculate_tpa_benefit`.
- **EVT benefit:** Base from HERMES, scaled by LVO probability and time penalty (Saver et al.), ASPECTS modifier; SICH ~5%. See `_calculate_evt_benefit`.
- **Bridging:** Combines tPA and EVT benefits (meta-analysis–oriented uplift), combined SICH. See `_calculate_bridging_benefit`.

References and constants: `configs/clinical_parameters.yaml` (e.g. `benefit_decay_half_life_minutes`, `sich_base_rate`, `evt_benefit_loss_per_minute`) and docstrings in `engine.py`. These are for **decision support logic** only; no separate calibration pipeline or external validation is in scope for this repo.

---

## 5. Security and deployment

- **Auth:** Optional API key (`api_key_enabled`, `X-API-Key`); health and UI routes are unauthenticated. See [DEVELOPMENT.md](DEVELOPMENT.md).
- **Errors:** Structured 4xx/5xx with `ErrorResponse` (error, detail, code, optional errors list). See `api/schemas.py`.
- **DB:** Schema created at startup (`create_tables`). After schema changes, delete the DB file and restart to recreate tables (no migrations yet). See [DEVELOPMENT.md](DEVELOPMENT.md).

---

## 6. References

- **Requirements and risk:** [SRS.md](SRS.md), [RISK_ANALYSIS.md](RISK_ANALYSIS.md).
- **Development and testing:** [DEVELOPMENT.md](DEVELOPMENT.md).
- **Clinical config:** `configs/clinical_parameters.yaml`.
- **Model (LVO):** [MODEL_CARD.md](MODEL_CARD.md).
