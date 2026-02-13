# Stroke Decision Engine — Progress Tracker

> **Last Updated**: 2026-02-13
> **Current Phase**: Phase 4 — Thesis Writing (in progress)
> **Next Session Goal**: Final review, demo video, deployment

---

## Thesis Scope (Expanded Feb 2026)

**Title:** Bridging the Gap: A Telestroke Decision Support System with Offline-Capable Mobile Triage for Resource-Constrained Settings in South Africa

The thesis has been expanded from a basic stroke decision engine to a **three-mode system**:
1. **Mobile Triage** — Offline-capable PWA for EMS/PHC using simplified scales (LAMS/RACE/FAST)
2. **Telestroke** — Hub-and-spoke decision support for district hospitals with remote neurologist review
3. **Standard** — Full decision engine for tertiary/academic hospitals (already built)

See `docs/THESIS_PROPOSAL.md` for full proposal.

---

## Quick Status

| Area | Status | Progress |
|------|--------|----------|
| Project Setup | Complete | 100% |
| Core Decision Engine (Standard mode) | Complete | 95% |
| Triage Engine (Mobile mode) | Complete | 95% |
| Transfer Logic | Complete | 95% |
| Telestroke Module | Complete | 95% |
| Mobile PWA (offline) | Complete | 95% |
| Pre-trained ICH Model Integration | Complete | 95% |
| API/Web UI (Standard mode) | Complete | 80% |
| Testing | 354 tests, 87% coverage | 85% |
| Phase 3 Evaluation | Complete | 100% |
| Literature Review (Chapter 2) | Publication-quality draft complete | 95% |
| Thesis Writing | All 7 chapters drafted | 95% |
| Documentation | SRS + risk + architecture + model card | 60% |

**Overall Progress**: ~93% (Phase 3 complete, Phase 4 near completion — all 7 chapters drafted)

---

## What's Been Built

### Project Structure (Complete)
- [x] `src/` layout with `pyproject.toml`
- [x] Package structure: `core/`, `api/`, `decision/`, `ml/`, `db/`, `ui/`
- [x] `.gitignore` configured
- [x] GitHub Actions CI workflow
- [x] Test directory structure

### Core Models (Complete)
- [x] `StrokeCase` - Full patient data model with validation
- [x] `DecisionResult` - Complete decision output with audit trail
- [x] `EligibilityResult`, `Criterion` - Eligibility tracking
- [x] `ClinicalStep` - Behaviour tree steps
- [x] `BenefitEstimate` - Utility calculations

### Configuration (Complete)
- [x] `Settings` - Pydantic settings for environment
- [x] `ClinicalConfig` - Evidence-based clinical parameters
- [x] `clinical_parameters.yaml` - With AHA/ASA citations

### Decision Engine (In Progress)
- [x] Basic `DecisionEngine` class
- [x] tPA eligibility evaluation (time, SBP, DBP, INR, platelets, glucose, surgery, ICH history)
- [x] EVT eligibility evaluation (LVO, ASPECTS, time window, NIHSS, pre-stroke mRS)
- [x] Benefit calculations (basic)
- [x] Clinical step generation
- [x] DOAC-specific anticoagulation handling
- [x] Wake-up stroke / unknown onset handling
- [x] Full uncertainty quantification

### API Layer (Basic)
- [x] FastAPI app with health checks
- [x] Cases CRUD endpoints
- [x] Decision evaluation endpoint
- [x] Report generation endpoint (PDF)
- [x] Authentication (API key via X-API-Key when api_key_enabled=True)
- [x] Database persistence

### Tests (Comprehensive)
- [x] Test fixtures (conftest.py)
- [x] Model validation tests
- [x] Decision engine tests
- [x] API integration tests (22 tests)
- [x] Clinical validation tests (29 tests)
- [x] Uncertainty quantification tests (6 tests)
- [x] API auth tests (5 tests), readiness integration test

---

## Current Phase

### Phase 1: Literature Review & Design (Weeks 1–4) — IN PROGRESS

| Task | Status | Notes |
|------|--------|-------|
| Stroke treatment guidelines review | ✅ Done | AHA/ASA 2019 + **2026**, ESO, DAWN, DEFUSE, TNK |
| Telestroke systems review | ✅ Done | Hub-spoke, AI integration, no SA network |
| Prehospital scales review | ✅ Done | RACE preferred (AUROC 0.81), LAMS (0.80) |
| Mobile health / offline PWA review | ✅ Done | CHT, Gambia PWA, SA device landscape |
| Transfer decision-making review | ✅ Done | 5-6%/hr decline, distance-dependent |
| Pre-trained model survey | ✅ Done | DeepBleed (DSC 0.84), no open LVO model |
| SA stroke care context | ✅ Done | 0% thrombolysis, 80% late, no telestroke |
| Regulatory framework review | ✅ Done | IEC 62304, FDA CDS, SAHPRA Class A-D |
| SA device landscape survey | ✅ Done | 82.5% smartphone, Samsung 48%, 99.5% 3G |
| Design constraints document | ✅ Done | docs/DESIGN_CONSTRAINTS.md |

### Phase 2: Core Development (Weeks 5–14) — IN PROGRESS

| Task | Status | Notes |
|------|--------|-------|
| New data models (triage, transfer, session) | ✅ Done | TriageCase, TriageResult, TelestrokeSession, TransferDecision + enums |
| Triage engine (LAMS/RACE/FAST, degraded inputs) | ✅ Done | RACE/LAMS/FAST with LVO probability curves, degraded input |
| Transfer logic in decision engine | ✅ Done | EVT benefit decay model (HERMES-calibrated), SA transfer distances |
| Triage API routes | ✅ Done | POST /api/v1/triage/evaluate — full request/response schemas |
| Telestroke API routes (session lifecycle) | ✅ Done | 10 endpoints: create, connect, clinical, engine, specialist decision, transfer eval, complete, abandon |
| Transfer engine bug fix (falsy zero) | ✅ Done | Fixed `0 or None` → `is not None` check for transfer_minutes |
| Unit + integration tests (triage, transfer, APIs) | ✅ Done | 90 new tests (236 total), 91% coverage |
| Mobile PWA — manifest, static serving | ✅ Done | manifest.json, FastAPI StaticFiles mount, meta tags |
| Mobile PWA — service worker (offline) | ✅ Done | Cache-first for app shell, network-first for API, background sync |
| Mobile PWA — JS triage engine | ✅ Done | Full Python→JS port: RACE/LAMS/FAST, LVO probability, urgency, all logic |
| Mobile PWA — IndexedDB storage | ✅ Done | triageCases, triageResults, syncQueue stores; offline persistence |
| Mobile PWA — triage UI | ✅ Done | Mobile-first, large touch targets, score selectors, progressive disclosure |
| Mobile PWA — routes + nav | ✅ Done | /triage, /sw.js, /telestroke; nav updated in base.html |
| Pre-trained ICH model integration (DeepBleed) | ✅ Done | 3D U-Net encoder, multi-window CT, NIfTI/DICOM loaders, ICH inference service, API endpoints, 66 new tests |
| Telestroke spoke/hub UI | ✅ Done | 4 templates + 11 UI routes: dashboard, new session, session detail, clinical update |
| Database persistence and sync | ✅ Done | TriageCaseORM/TriageResultORM, batch /sync endpoint, persist flag on /evaluate, service worker batch sync |
| Integration tests + clinical validation | ✅ Done | 336 tests passing, 87% coverage |

### Phase 3: Evaluation (Weeks 15–18) — COMPLETE

| Task | Status | Notes |
|------|--------|-------|
| Synthetic case generation (200+ cases) | ✅ Done | 208 cases: 123 decision, 60 triage, 25 transfer |
| Ablation studies | ✅ Done | 148 cases, 3 ablations: ML 81% impact, DOAC 0%, wake-up 3.4% |
| Sensitivity analysis | ✅ Done | 8 sweeps, 195 data points across 3 engines |
| Triage vs. full engine agreement | ✅ Done | 35 pairs: 75% sensitivity, 47% specificity, 60% accuracy |
| Publication-quality figures | ✅ Done | 7 PDFs: ablation (2), sensitivity (3), agreement (2) |
| Offline PWA testing on devices | ⬜ Pending | Requires physical device testing (noted in Chapter 5) |

### Phase 4: Thesis Writing (Weeks 19–24) — IN PROGRESS

| Task | Status | Notes |
|------|--------|-------|
| Chapter 1: Introduction | ✅ Done | docs/CHAPTER_1_INTRODUCTION.md (~2,100 words, 7 sections) |
| Chapter 2: Literature review | ✅ Done | docs/LITERATURE_REVIEW.md (~10,450 words, 48 references) |
| Chapter 3: System design | ✅ Done | docs/CHAPTER_3_SYSTEM_DESIGN.md (~8,000 words, 13 sections, 8 tables) |
| Chapter 4: Implementation | ✅ Done | docs/CHAPTER_4_IMPLEMENTATION.md (~6,100 words, 9 sections, 8 tables) |
| Chapter 5: Evaluation | ✅ Done | docs/CHAPTER_5_EVALUATION.md (~5,000 words, 6 sections, 5 tables) |
| Chapter 6: Discussion | ✅ Done | docs/CHAPTER_6_DISCUSSION.md (~5,100 words, 6 sections) |
| Chapter 7: Conclusion | ✅ Done | docs/CHAPTER_7_CONCLUSION.md (~2,150 words, 4 sections) |
| Demo video and deployment | ⬜ Pending | Deliverables |

---

## What's Already Built (Pre-Expansion)

**Core decision engine (Standard mode):**
- tPA eligibility (time, SBP, DBP, INR, platelets, glucose, surgery, ICH history)
- EVT eligibility (LVO, ASPECTS, time window, NIHSS, pre-stroke mRS)
- DOAC-specific handling (48h rule, reversal, level check)
- Wake-up stroke / unknown onset
- Uncertainty quantification (borderline criteria, missing data penalties)
- Benefit calculations and clinical step generation

**API & UI:**
- FastAPI with CRUD, decisions (evaluate + GET by ID), ML, reports, auth
- Web UI (case entry, results, PDF download)
- Database persistence (SQLAlchemy ORM)
- 146 tests, 91% coverage

**Documentation:**
- SRS, risk analysis, architecture doc, model card, development guide, README

---

## What Needs to Be Built (Expanded Scope)

**New code (~10 weeks of development):**
1. Triage engine with LAMS/RACE/FAST + degraded-input handling
2. Transfer logic (EVT benefit decay with transport time)
3. Telestroke session management (spoke/hub workflow)
4. Pre-trained ICH model integration (DeepBleed)
5. Mobile PWA (service worker, offline JS engine, IndexedDB, sync)
6. New API routes for triage and telestroke
7. Spoke/hub UI for telestroke

**Research & writing (~14 weeks):**
1. 8-section literature review (Phase 1)
2. 7-chapter thesis (Phase 4)
3. Evaluation: synthetic cases, ablations, sensitivity analysis (Phase 3)

---

## Completed Work Log

### 2026-02-02 — Project Setup Session
- [x] Created new project at `/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/`
- [x] Archived old prototype to `_reference_prototype/`
- [x] Created complete project structure
- [x] Implemented core Pydantic models with validation
- [x] Created FastAPI application with routes
- [x] Built decision engine with eligibility logic
- [x] Added unit tests for models and engine
- [x] Created clinical parameters config with citations

**Key Decisions Made**:
1. Fresh start in new directory (cleaner than refactoring)
2. Pydantic v2 for all data validation
3. Evidence-based config with explicit citations
4. Criterion-based eligibility tracking for auditability

---

## Architecture Decisions Record

### ADR-001: Project Structure
**Status**: Implemented
**Decision**: Use `src/` layout with `stroke_engine` package
**Rationale**: Modern Python best practice, avoids import issues

### ADR-002: Data Validation
**Status**: Implemented
**Decision**: Pydantic v2 for all domain models
**Rationale**: Type safety, automatic validation, good FastAPI integration

### ADR-003: Clinical Configuration
**Status**: Implemented
**Decision**: YAML config with mandatory evidence citations
**Rationale**: Separates clinical values from code, enforces documentation

### ADR-004: Eligibility Tracking
**Status**: Implemented
**Decision**: Track individual criteria with `Criterion` model
**Rationale**: Full audit trail, explainable decisions

---

## Reference: Old Prototype Location

The original prototype is preserved at:
```
/Users/jaimekruger/Desktop/Learning/_reference_prototype/Stroke Decision Engine/
```

Useful files to reference:
- `Model_Pipeline.ipynb` — Training code for ML models
- `stroke_dn/` — Original decision network logic
- `figs/` — Demo images (Grad-CAM, LIME overlays)
- `cases/` — Demo case JSON files

---

## Session Log

### Session 1 — 2026-02-02 (Planning)
- Read and understood entire codebase
- Created planning documents
- Identified improvements needed

### Session 2 — 2026-02-02 (Implementation)
- Created new project structure
- Implemented core models and decision engine
- Set up FastAPI and tests
- Duration: ~45 min

### Session 3 — 2026-02-02 (Setup & Git)
- Set up virtual environment with Python 3.14.2
- Installed all dependencies (workaround for SSL cert issue)
- Ran tests: 30 passing, 74% coverage
- Initialized git and pushed to github.com/jaimel4/Masters

### Session 4 — 2026-02-02 (Pre-commit & Decision Engine)
- Configured pre-commit hooks (black, ruff)
- Added missing tPA criteria: DBP, glucose, recent surgery
- Added missing EVT criteria: NIHSS minimum, pre-stroke mRS
- Added 6 new tests for new criteria
- Tests: 36 passing, 75% coverage

### Session 5 — 2026-02-02 (Database Layer)
- Created SQLAlchemy ORM models (CaseORM, DecisionORM)
- Implemented database session management
- Created repository pattern for data access
- Updated API routes to use database persistence
- Added 10 database tests
- Tests: 46 passing, 72% coverage

### Session 6 — 2026-02-02 (Web UI)
- Built Jinja2 templates with modern CSS styling
- Created case entry form with all clinical fields
- Created decision results page with eligibility breakdown
- Added clinical workflow steps display
- Full demo UI at http://127.0.0.1:8000/

### Session 7 — 2026-02-02 (ML Pipeline + Integration)
- Created LVO detector models (ResNet18/50)
- Built preprocessing pipeline for CT images
- Created inference service with demo support
- Added ML API endpoints (/api/v1/ml/predict, /demo, /status)
- Integrated image upload + AI analysis into UI
- 59 tests passing

### Session 8 — 2026-02-02 (API Integration Tests)
- Added 22 API integration tests
- Tests cover: health, cases CRUD, decisions, ML, validation
- Full end-to-end workflow test
- 81 tests total, 88% coverage

### Session 9 — 2026-02-02 (Clinical Validation Tests)
- Added 29 clinical guideline validation tests
- Tests validate against AHA/ASA 2019 Guidelines
- References: ECASS III, HERMES, DAWN, DEFUSE 3
- Covers tPA criteria, EVT criteria, combined scenarios
- 110 tests total, 89% coverage

### Session 10 — 2026-02-02 (DOAC Handling)
- Added DOAC fields to StrokeCase model
- Implemented DOAC eligibility logic (48h rule, reversal, level check)
- Added clinical config with DOAC thresholds
- Updated UI with DOAC-specific form fields
- Added 13 DOAC tests
- 123 tests total, 89% coverage

### Session 11 — 2026-02-02 (Wake-up Stroke / Unknown Onset)
- Added onset_unknown, wake_up_stroke, favorable_perfusion_imaging to model
- tPA: wake-up/unknown onset contraindicated (AHA/ASA 2019)
- EVT: time from last_known_well; extended 6-24h requires favorable perfusion (DAWN/DEFUSE)
- API/DB/UI: new fields and form controls
- Added 6 clinical tests
- 129 tests total, 89% coverage

### Session 12 — 2026-02-02 (Documentation)
- Updated README: quick start, project structure, API overview, clinical logic summary
- Added docs/DEVELOPMENT.md: environment, code quality, testing, DB, adding criteria, CI
- Documentation progress ~50%

### Session 13 — 2026-02-02 (Report Generation)
- Added report module: generate_decision_pdf (ReportLab)
- PDF: case summary, recommendation, eligibility, clinical steps, warnings, disclaimer
- API: GET /api/v1/report/case/{case_id} returns PDF attachment
- UI: Download PDF button on decision page
- Added 2 integration tests for report endpoint
- 131 tests total, 90% coverage

### Session 14 — 2026-02-02 (Uncertainty Quantification)
- Added _identify_borderline_criteria: SBP/DBP near limits, time near 4.5h, glucose high end, INR, NIHSS 6–8, ASPECTS 6–7
- Refined _calculate_confidence: penalty for borderline values (up to −0.15), missing data penalty unchanged
- _build_uncertainty_factors: explicit "Borderline: …" entries, cap 7 factors
- DecisionResult already exposes confidence, confidence_level, uncertainty_factors (no model change)
- Added 6 tests: missing data lowers confidence, borderline lowers confidence, confidence level mapping, uncertainty factors content
- 137 tests total, 90% coverage

### Session 15 — 2026-02-02 (Readiness & Authentication)
- Readiness: real DB check (check_db_connectivity in db.session), ML check (get_inference_service); ready = database up (ML optional)
- API key auth: api_key / api_key_enabled in Settings; verify_api_key dependency on cases, decisions, ml, report routers; X-API-Key header when enabled
- Added api/dependencies.py (verify_api_key), 5 unit tests for auth, 1 integration test for /health/ready
- 143 tests total, 91% coverage

### Session 16 — 2026-02-02 (Structured Error Handling)
- Added api/schemas.py: ErrorResponse (error, detail, code, errors), ERROR_CODES mapping
- Exception handlers: HTTPException → structured 4xx; RequestValidationError → 422 with errors list; Exception → 500 with code INTERNAL_ERROR
- All 4xx/5xx return same JSON shape for consistent API behaviour
- Added 2 integration tests for error response shape (422, 404)
- Updated PROGRESS "Next Steps" to: Documentation, OpenAPI enrichment, Thesis writing
- 145 tests total, 91% coverage

### Session 17 — 2026-02-02 (SRS and Risk Analysis)
- Created docs/SRS.md: Software Requirements Specification (purpose, scope, intended use, functional requirements FR-1–FR-17, non-functional NFR-1–NFR-10, traceability)
- Created docs/RISK_ANALYSIS.md: intended use, foreseeable misuse, clinical/technical/regulatory risks and mitigations, residual risk, disclaimer
- Updated README Documentation section with links to SRS, RISK_ANALYSIS, DEVELOPMENT
- Updated PROGRESS: Documentation 65%, Next Steps (OpenAPI enrichment, Thesis writing)

### Session 18 — 2026-02-02 (OpenAPI Enrichment & “How Much Left”)
- Added OpenAPI summary and description to all API routes: health (liveness, readiness), cases (create, get, list, update, delete), decisions (evaluate, get by ID, latest for case), ML (predict, demo, status), report (PDF download)
- Added “How Much Is Left” section to PROGRESS: software ~85–90% complete, thesis writing and defense main remaining effort
- Next Steps: thesis writing only

### Session 19 — 2026-02-02 (Complete Code and Documentation)
- **Code:** Implemented GET /decisions/{id}: DecisionORM stores confidence_level, uncertainty_factors; DecisionRepository.create uses decision.decision_id as id; added to_domain(DecisionORM) to reconstruct DecisionResult; route returns stored decision. Added integration test test_get_decision_by_id.
- **Documentation:** docs/MODEL_CARD.md (LVO detector: intended use, architecture, data, limitations, safety); docs/ARCHITECTURE.md (system context, package layout, data flow, benefit/calibration equations, security, schema); DEVELOPMENT.md (schema/migrations note, key files); README (links to ARCHITECTURE, MODEL_CARD).
- Documentation progress 80%; code and documentation complete for thesis scope.

---

### Session 20 — 2026-02-11 (Thesis Proposal & Scope Expansion)
- Created expanded thesis proposal (docs/THESIS_PROPOSAL.md)
- Scope expanded: telestroke hub-and-spoke, mobile offline triage PWA, transfer logic, ICH model
- South Africa contextualised (burden, infrastructure, device landscape)
- Generated PDF proposal with Eisvogel template (docs/THESIS_PROPOSAL.pdf)
- Fixed table overflow issues in PDF (restructured wide tables to description lists)
- Updated PROGRESS.md to track expanded scope

### Session 21 — 2026-02-11 (Phase 1: Literature Review Research)
- Completed research across all 9 literature review sections
- **Major finding:** AHA/ASA 2026 Guidelines published January 2026 — tenecteplase endorsed, EVT expanded (ASPECTS 3+), basilar artery EVT, extended-window thrombolysis 4.5-9h
- Key findings: RACE preferred scale (AUROC 0.81), DeepBleed externally validated (DSC 0.84), no open LVO model, no SA telestroke network, 0% thrombolysis in SA studies
- Compiled all research into docs/LITERATURE_REVIEW.md (working draft, ~3,500 words across 10 sections)
- Updated thesis proposal with 2026 guideline references
- Updated PROGRESS.md with expanded scope tracking

### Session 22 — 2026-02-11 (Literature Review Rewrite)
- Complete rewrite of LITERATURE_REVIEW.md (~10,450 words, 48 references)

### Session 23 — 2026-02-11 (Phase 2 Kickoff: Models, Triage, Transfer)
- Created docs/DESIGN_CONSTRAINTS.md — compiles all research into system requirements
- **New Pydantic models** in core/models.py:
  - Enums: FacilityTier (PHC/district/regional/tertiary), TriageUrgency, TelestrokeSessionStatus, TransferRecommendation
  - Scale models: FASTAssessment, RACEAssessment (0-9), LAMSAssessment (0-5) with score properties and degraded-input support
  - TriageCase — simplified prehospital input with offline/sync fields, GPS, SA province
  - TriageResult — full triage output with LVO probability, urgency, destination, pre-notification
  - TransferDecision — EVT benefit analysis with time decay, SA transfer context
  - TelestrokeSession — full consultation lifecycle (spoke→hub→decision→close) with specialist override tracking
- **Triage engine** (decision/triage.py): RACE/LAMS/FAST evaluation, LVO probability curves, urgency determination, destination routing, thrombolytic guidance, pre-notification messages, confidence scoring, degraded input handling
- **Transfer engine** (decision/transfer.py): HERMES-calibrated EVT benefit decay model, configurable thresholds, SA transfer time awareness, pre-transfer checklist generation
- **Extended clinical_parameters.yaml**: Added triage scales (RACE cutoff 5, LAMS cutoff 4, probability curves), transfer logic (decay 0.005/min, 180min max, DIDO overhead), telestroke params (TNK preferred, NIHSS reliability), 2026 AHA/ASA updates (ASPECTS 3+, basilar EVT, extended thrombolysis)
- All 146 existing tests still pass, 77% coverage (new code not yet tested)
- Complete rewrite of docs/LITERATURE_REVIEW.md from scratch (~10,450 words, 457 lines)
- **Structure:** Proper academic chapter format (Chapter 2) with introduction, 9 sections (2.1–2.9), and synthesis/gaps section
- **All content in continuous academic prose** with inline (Author, Year) citations — no bullet-point dumps
- **Expanded technical depth:** 3D U-Net encoder-decoder architecture explained; ResNet residual connections; PWA service worker lifecycle, caching strategies, IndexedDB; e-Stroke modules (e-ASPECTS, e-CTA, e-CTP) with performance metrics; Viz.ai and RAPID AI comparison
- **SA context strengthened:** Provincial data gaps identified; CT utilisation disparities (21/1000 metro vs 6/1000 rural); specialist maldistribution; 0% thrombolysis; 80% late presentation; no telestroke network
- **Key trials added/expanded:** AcT, TASTE, ATTEST-2 (tenecteplase); HERMES (NNT 2.6); DAWN/DEFUSE-3; RACECAT; WAKE-UP
- **2026 AHA/ASA guideline changes** fully documented (TNK endorsement, ASPECTS 3+ for EVT, basilar EVT, extended-window thrombolysis)
- **Self-critique pass:** All "Defined in" placeholders replaced with proper author citations; weak sources removed (MagicBell, BHF Global); missing references added (NINDS 1995, ESO 2021, U-Net, ResNet, RACECAT, etc.); references alphabetised; garbled characters fixed
- **48 references** in consistent Author-Date format with DOIs where available
- **6 critical gaps identified** in synthesis section with explicit mapping to thesis contributions

### Session 24 — 2026-02-11 (Triage & Telestroke API + Tests)
- **Triage API** (api/routes/triage.py): POST /api/v1/triage/evaluate — accepts RACE/LAMS/FAST, vitals, location/GPS, offline flag; returns TriageResult with LVO probability, urgency, destination, pre-notification, immediate actions
- **Telestroke API** (api/routes/telestroke.py): 10 endpoints for full hub-and-spoke workflow:
  - POST /sessions — spoke initiates
  - GET /sessions/{id}, GET /sessions — retrieve and list (with status filter)
  - PATCH /sessions/{id}/connect — hub specialist joins
  - PATCH /sessions/{id}/clinical — update NIHSS, CT, AI results
  - POST /sessions/{id}/run-engine — auto-run decision engine
  - PATCH /sessions/{id}/specialist-decision — submit/override recommendation (rationale required)
  - POST /sessions/{id}/evaluate-transfer — run transfer benefit model
  - PATCH /sessions/{id}/complete, /abandon — session lifecycle closure
- **Bug fix** in TransferEngine: `transfer_minutes=0` was treated as falsy (→ None); fixed to use `is not None` check
- **90 new tests** across 4 test files:
  - tests/unit/test_triage_engine.py (38 tests): RACE/LAMS/FAST eval, scale priority, urgency, destination, degraded input, confidence, thrombolytic rec, pre-notification, actions
  - tests/unit/test_transfer_engine.py (22 tests): benefit decay, transfer decisions, SA scenarios, unknown data, checklist, facility tracking
  - tests/integration/test_triage_api.py (10 tests): HTTP endpoint validation, response shape, edge cases
  - tests/integration/test_telestroke_api.py (20 tests): full workflow, session lifecycle, specialist override, transfer eval
- **236 total tests passing**, 91% coverage
- Wired both routers into FastAPI app (35 routes total)

### Session 25 — 2026-02-11 (Mobile PWA — Offline Triage)
- **PWA manifest + static serving**: manifest.json with app metadata, StaticFiles mount in FastAPI, meta tags for installability
- **Service worker** (sw.js): Cache-first for app shell, network-first for API, stale-while-revalidate updates, offline fallback page, Background Sync API for queued triage cases
- **Client-side JS triage engine** (triage-engine.js): Complete Python→JS port of TriageEngine — RACE/LAMS/FAST evaluation, LVO probability curves, urgency determination, destination routing, thrombolytic guidance, pre-notification generation, confidence scoring, degraded input handling. IIFE module pattern, ~310 lines
- **IndexedDB storage** (db.js): Three object stores (triageCases, triageResults, syncQueue) with async CRUD, unsynced case tracking, sync queue management, stats. Survives app restarts and power loss
- **Mobile-first triage UI** (triage.html): Standalone PWA page with large touch targets (48px+), score selector buttons for RACE/LAMS, toggle switches for FAST/history, progressive disclosure (collapsible sections), real-time RACE/LAMS total display with LVO cutoff highlighting, SA province dropdown, datetime picker for onset, pre-notification copy-to-clipboard, case history panel from IndexedDB, online/offline indicator
- **App controller** (app.js): Service worker registration, connectivity monitoring, form data collection, evaluation orchestration, result rendering with urgency-colored banner, sync management, case history loading
- **Routes**: /triage (standalone PWA page), /sw.js (root-scope service worker), /telestroke (placeholder), nav updated with Triage + Telestroke links
- All 236 tests pass, 91% coverage, no regressions

### Session 26 — 2026-02-11 (Telestroke Spoke/Hub UI)
- **4 new templates** for the telestroke web interface:
  - `telestroke_dashboard.html`: Session overview with active/completed lists, status badges, override tracking, daily/total counters
  - `telestroke_new.html`: Spoke clinician session initiation form (facility info, CT status, initial NIHSS)
  - `telestroke_session.html`: Main workflow page with visual progress bar (5 steps), facility/clinician info, timeline, clinical data (NIHSS + CT + AI), engine recommendation, transfer analysis with EVT benefit %, specialist decision form with override rationale, treatment actions, session controls
  - `telestroke_clinical.html`: NIHSS update, imaging status, AI results (ICH detection, confidence, volume)
- **11 new UI routes** in routes.py: dashboard, new form, create handler, session detail, connect handler, clinical form, clinical update handler, run engine, specialist decision, transfer eval, complete, abandon
- **Full end-to-end workflow verified**: spoke initiates → hub connects → clinical data shared → engine runs → specialist submits decision → transfer evaluated → session completed
- All 236 tests pass, no regressions

### Session 27 — 2026-02-11 (Pre-trained ICH Model Integration)
- **3D U-Net encoder model** (ml/ich_model.py): DeepBleed-inspired architecture with configurable depth (num_levels), base features, and dropout. ConvBlock3D building blocks (Conv3d→BN→ReLU×2). Encoder path with max pooling. Two heads: classification (global avg pool → FC → sigmoid) and volume estimation (regression). save/load/from_pretrained with metadata. Version tracking.
- **3D volume preprocessing** (ml/volume_preprocessing.py):
  - CT windowing: 5 presets (brain/subdural/blood/bone/soft_tissue) with multi-window stacking (Kuo et al., 2019 technique)
  - Volume resampling: scipy zoom-based isotropic spacing normalisation
  - Crop/pad: center-based spatial standardisation for (D,H,W) or (C,D,H,W)
  - NIfTI loader: nibabel-based with spacing extraction
  - DICOM loader: pydicom-based with HU conversion (RescaleSlope/Intercept)
  - Full pipeline: resample → window → crop/pad → tensor
  - Synthetic volume generator: brain-like HU distribution with optional hemorrhage (basal ganglia placement)
- **ICH inference service** (ml/ich_inference.py): ICHPrediction dataclass (probability, detected, confidence, volume_ml, risk_level with 4 tiers, clinical_severity from Hemphill ICH Score thresholds, ICHSubtype enum). ICHInferenceService class with predict/predict_from_nifti/predict_from_dicom/predict_demo. Singleton pattern with get_ich_service() and predict_ich() convenience function.
- **API integration** (api/routes/ml.py): Added ICH endpoints:
  - POST /api/v1/ml/ich/predict — NIfTI volume upload → ICH detection
  - POST /api/v1/ml/ich/demo — synthetic volume demo
  - GET /api/v1/ml/status — now returns nested LVO + ICH status
- **Updated __init__.py** exports for all new ICH components
- **66 new tests** (302 total, 86% coverage):
  - tests/unit/test_ich_model.py (57 tests): ConvBlock3D, ICHDetector (forward/predict/save/load/from_pretrained/batch), CT windowing, crop/pad, dummy volumes, preprocessing pipeline, ICHPrediction risk/severity, ICHSubtype, ICHInferenceService (demo/raw/spacing/confidence/load), end-to-end pipeline
  - tests/integration/test_ich_api.py (9 tests): ICH demo, NIfTI upload validation, ML status with ICH, existing LVO endpoints unaffected
- Fixed existing test_api.py ML status test for new nested response structure

### Session 28 — 2026-02-12 (Triage Persistence & Offline Sync)
- **ORM models** (db/models.py): TriageCaseORM (JSON columns for RACE/LAMS/FAST scales, location, vitals) and TriageResultORM (full triage output with urgency, LVO, actions)
- **Repositories** (db/repository.py): TriageCaseRepository (create, get, get_all, count, to_domain) and TriageResultRepository (create, get, get_by_case, to_domain) with full JSON round-trip for nested scale objects
- **Triage API endpoints** (api/routes/triage.py):
  - POST /api/v1/triage/sync — batch sync: accepts up to 50 cases, re-evaluates server-side, persists case + result, handles partial failures
  - GET /api/v1/triage/cases — paginated list of persisted triage cases with results
  - GET /api/v1/triage/cases/{id} — single case + result retrieval
  - POST /evaluate: added `persist=true` query param (backwards-compatible, defaults to false)
- **Service worker update** (sw.js): syncTriageCases() now batch POSTs to /api/v1/triage/sync (single request instead of N), falls back to individual /evaluate?persist=true calls if batch fails
- **34 new tests** (336 total, 87% coverage):
  - tests/unit/test_triage_repository.py (19 tests): CRUD, JSON round-trips for all 3 scales, to_domain, pagination, null handling
  - tests/integration/test_triage_sync_api.py (15 tests): batch sync, validation (empty/over limit), case retrieval, persist flag, offline flag
- Phase 2 "Database persistence and sync" marked complete

### Session 29 — 2026-02-12 (Phase 3: Synthetic Case Generation)
- **Builder helpers** (experiments/cases/builders.py): `time_ago()`, `stroke_case()`, `triage_case()`, `race_scores()`, `lams_scores()`, `fast_assessment()` — deterministic, relative-time construction
- **Scenarios package** (experiments/cases/scenarios/): Three generator modules with labelled `(label, case)` tuples for thesis cross-referencing
- **Decision cases** (scenarios/decision_cases.py): 123 cases across 10 generators:
  - time_window (15), contraindication (15), doac (12), wake_up (8), lvo (15), severity_spectrum (10), borderline (12), missing_data (8), demographics (13), target_recommendation (15)
- **Triage cases** (scenarios/triage_cases.py): 60 cases across 7 generators:
  - race_score_spectrum (10), lams_score_spectrum (6), fast_combinations (8), degraded_input (10), sa_facility (12), prehospital_timing (8), multi_scale (6)
- **Transfer cases** (scenarios/transfer_cases.py): 25 cases across 5 generators:
  - short_transfer (6), medium_transfer (6), long_transfer (5), at_evt_centre (4), time_pressure (4)
- **Total**: 208 synthetic cases, all deterministic, unique labels within each set
- **Tests** (tests/unit/test_synthetic_cases.py): 18 new tests — case counts, label uniqueness, Pydantic validation, engine evaluation, case_id uniqueness, target recommendation validation, existing 8 cases backwards compatibility
- **Finding**: Engine utility model structurally favours EVT over bridging (SICH penalty of combined therapy outweighs 5% benefit boost). Bridging candidates always dual-eligible but recommendation resolves to tPA or EVT. Documented in test.
- **354 total tests passing**, 87% coverage, ruff clean
- Updated experiments/cases/__init__.py exports, experiments/README.md, PROGRESS.md

### Session 30 — 2026-02-12 (Phase 3: Ablation + Sensitivity Analysis)
- **Ablation script update** (run_ablations.py): Added `--full` flag, labels, confidence, recommendation distribution, change details
- **Ablation results**: 148 cases × 3 ablations — ML/LVO 81.1% impact (dominant driver), DOAC 0%, wake-up 3.4%
- **Sensitivity analysis** (run_sensitivity.py): 8 parameter sweeps, 195 data points across 3 engines:
  - Decision engine (5 sweeps): time 0.5–30h (tPA→EVT at ~1.5h, EVT→conservative at 24.5h), NIHSS 0–42 (EVT throughout — LVO dominates), SBP 120–230 (tPA lost at 190, EVT unaffected), LVO 0–1.0 (tPA→EVT crossover at 0.6), ASPECTS 0–10 (EVT at ASPECTS≥6)
  - Transfer engine (1 sweep): 0–300 min (treat-and-transfer only at ≤30 min, benefit decays ~1%/min)
  - Triage engine (2 sweeps): RACE 0–9 (LVO suspected at ≥5, emergent), LAMS 0–5 (LVO suspected at ≥4)
- CSV results in experiments/results/
- 354 tests passing, lint clean

### Session 31 — 2026-02-12 (Phase 3: Triage vs Engine Agreement)
- **Agreement script** (run_agreement.py): 35 paired cases (TriageCase + StrokeCase for same patient)
- Confusion matrix: TP=12, FP=10, FN=4, TN=9
- Metrics: sensitivity 0.75, specificity 0.47, PPV 0.55, NPV 0.69, accuracy 0.60
- Over-triage (10 cases): high RACE without LVO on imaging, ICH invisible to triage, low ASPECTS, late presentation
- Under-triage (4 cases): low RACE (2–4) with confirmed LVO — clinically most concerning
- Results saved to experiments/results/agreement.csv

### Session 32 — 2026-02-12 (Phase 3: Publication-Quality Figures)
- **Plot generation** (generate_plots.py): 7 publication-quality PDF figures using matplotlib
- Ablation: ablation_agreement.pdf (grouped bar chart), ablation_recommendation_shift.pdf (distribution comparison)
- Sensitivity: sensitivity_time.pdf (time-dependent transitions), sensitivity_lvo.pdf (LVO probability sweep), sensitivity_transfer.pdf (transfer benefit decay)
- Agreement: agreement_confusion.pdf (confusion matrix heatmap), agreement_by_race.pdf (stratified by RACE score)
- All figures saved to experiments/figures/
- Phase 3 evaluation complete

### Session 33 — 2026-02-12 (Chapter 5: Evaluation)
- **Full chapter draft** (docs/CHAPTER_5_EVALUATION.md): ~5,000 words across 6 sections
- 5.1 Synthetic Case Set: 208-case design rationale, composition, category table
- 5.2 Ablation Studies: 3 ablations with detailed analysis — ML/LVO dominant driver (81.1%)
- 5.3 Sensitivity Analysis: 8 sweeps with transition points, comparison to published thresholds
- 5.4 Triage Accuracy: confusion matrix, over/under-triage analysis, comparison to RACE validation
- 5.5 Offline Capability: planned methodology (pending physical testing)
- 5.6 Comparison with Existing Systems: feature table vs e-Stroke, Viz.ai, manual workflow
- All quantitative claims verified against CSV data; citation style matches literature review
- Phase 4 thesis writing begun

---

## Notes for Next Session

**To activate the environment:**
```bash
cd /Users/jaimekruger/Desktop/Learning/stroke-decision-engine
source .venv/bin/activate
```

**To run tests:**
```bash
pytest -v
```

**To start the server:**
```bash
uvicorn stroke_engine.api.main:app --reload
```

**To regenerate thesis proposal PDF:**
```bash
cd docs && pandoc THESIS_PROPOSAL.md -o THESIS_PROPOSAL.pdf --pdf-engine=tectonic --template=eisvogel
```

**GitHub Repo**: https://github.com/jaimel4/Masters

**Priority**: Phase 4 — All chapters drafted. Remaining: final review, demo video, deployment, offline PWA testing

**Remaining implementation tasks:**
- Offline PWA testing on physical devices — noted as pending in Chapter 5 §5.5

### Session 34 — 2026-02-13 (Chapter 6: Discussion)
- **Full chapter draft** (docs/CHAPTER_6_DISCUSSION.md): ~5,100 words across 6 sections
- 6.1 Summary of Key Findings: three principal result categories (LVO dominance, calibrated transitions, moderate triage accuracy)
- 6.2 Interpretation of Results: centrality of LVO assessment (81.1%), utility model calibration to AHA/ASA thresholds, triage-to-engine discordance analysis with three explanatory factors
- 6.3 Clinical Implications for South Africa: decision support without CTA, transfer threshold at 45 min (105 min with DIDO), over/under-triage trade-offs in resource-constrained EMS, bridging the 15-year guideline gap
- 6.4 Relationship to Existing Literature: comparison with published RACE/LAMS validation, time-benefit alignment with HERMES/Holodinsky, complementary positioning vs commercial systems
- 6.5 Limitations: synthetic case evaluation, utility model simplifications, absence of clinical validation, untested offline capability, scope constraints (single developer, English-only, unvalidated AI models on SA populations)
- 6.6 Summary: bridges to Chapter 7
- All quantitative claims verified against Chapter 5 results; citation style matches existing chapters
- Phase 4: 5 of 7 chapters drafted

### Session 35 — 2026-02-13 (Chapter 7: Conclusion)
- **Full chapter draft** (docs/CHAPTER_7_CONCLUSION.md): ~2,150 words across 4 sections
- 7.1 Summary of Contributions: seven contributions recapped (multi-modal CDS, transfer-aware logic, offline PWA, pre-trained models, telestroke workflow, regulatory docs, evaluation methodology)
- 7.2 Research Questions Revisited: all four RQs addressed with specific findings — RQ1 (three-mode design with degraded-input handling), RQ2 (45-min transfer threshold, DIDO dominance), RQ3 (architectural feasibility demonstrated, empirical testing pending), RQ4 (RACE preferred, sensitivity 0.75, mild-LVO under-triage limitation)
- 7.3 Future Work: clinical validation, pilot deployment, offline device testing, utility model calibration, multilingual interface
- 7.4 Closing Remarks: contextualises contributions within SA structural realities
- Phase 4: 6 of 7 chapters drafted; only Chapter 1 (Introduction) remaining

### Session 36 — 2026-02-13 (Chapter 1: Introduction)
- **Full chapter draft** (docs/CHAPTER_1_INTRODUCTION.md): ~2,100 words across 7 sections
- 1.1 Background: stroke pathophysiology, tPA/EVT evidence, 2026 AHA/ASA update
- 1.2 The South African Stroke Care Crisis: disease burden (75,000/yr, 244/100k rural), treatment access (0% thrombolysis, 80% late), structural barriers (4-tier system, imaging disparity, no telestroke, 15-year guideline gap, transfer distances), mobile opportunity (82.5% smartphone, 99.5% 3G)
- 1.3 Problem Statement: access not treatment is the barrier; three-mode system proposed
- 1.4 Research Questions: RQ1 (multi-modal design), RQ2 (transfer time impact), RQ3 (offline PWA), RQ4 (scale comparison)
- 1.5 Scope and Limitations: research only, no patient data, single developer
- 1.6 Contributions: seven contributions listed
- 1.7 Thesis Structure: chapter-by-chapter roadmap
- **All 7 chapters now drafted** — thesis writing phase near completion
