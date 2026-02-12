# Software Requirements Specification (SRS)

**Stroke Decision Engine**
**Version:** 0.1.0
**Status:** Draft (Masters thesis project)
**Last updated:** 2026-02-02

---

## 1. Purpose and scope

### 1.1 Purpose

This document defines the software requirements for the Stroke Decision Engine, a clinical decision support system (CDSS) for acute ischemic stroke. The system assists clinicians by evaluating treatment eligibility (IV tPA and endovascular thrombectomy) and providing structured recommendations with an audit trail. It is developed as a Masters thesis project with the goal of demonstrating FDA-ready architecture; it is **not** FDA-cleared and must not be used for clinical decision-making without appropriate regulatory approval and validation.

### 1.2 Scope

- **In scope:** Case data entry and persistence, eligibility evaluation (tPA, EVT) per AHA/ASA 2019–oriented logic, optional LVO probability from an ML model, recommendation output with confidence and uncertainty, PDF report generation, REST API, web UI, health/readiness checks, optional API key authentication.
- **Out of scope:** Direct integration with hospital EHR/PACS, real-time monitoring, automated dosing, regulatory submission, deployment to production clinical environments.

### 1.3 Intended use

- **Intended users:** Researchers, educators, and (in a future regulated scenario) clinicians in a controlled setting after validation and approval.
- **Intended use statement:** The system is intended to support evaluation of acute ischemic stroke cases by providing evidence-based eligibility assessment and treatment recommendations. It is for research and education unless and until cleared or approved for clinical use.
- **Indications for use:** Adult acute ischemic stroke presentation; assessment of IV thrombolysis (tPA) and endovascular thrombectomy (EVT) eligibility within guideline-based criteria.

---

## 2. Definitions and references

### 2.1 Definitions

| Term | Definition |
|------|------------|
| tPA | Tissue plasminogen activator (IV thrombolysis) |
| EVT | Endovascular thrombectomy |
| LVO | Large vessel occlusion |
| NIHSS | National Institutes of Health Stroke Scale |
| ASPECTS | Alberta Stroke Program Early CT Score |
| DOAC | Direct oral anticoagulant |
| CDSS | Clinical decision support system |

### 2.2 References

- AHA/ASA 2019 Guidelines for the Early Management of Patients With Acute Ischemic Stroke
- ECASS III (tPA 3–4.5 h)
- HERMES (EVT)
- DAWN / DEFUSE 3 (extended-window EVT)
- RE-VERSE AD, ANNEXA-4 (DOAC reversal)
- Configuration and citations: `configs/clinical_parameters.yaml`

---

## 3. Functional requirements

### 3.1 Case management

| ID | Requirement | Priority | Traceability |
|----|-------------|----------|---------------|
| FR-1 | The system shall allow creation of a case with at minimum center type; optional fields include symptom onset, arrival time, NIHSS, ASPECTS, BP, glucose, INR, platelets, anticoagulation/DOAC details, LVO status, ICH status, age, weight, pre-stroke mRS, wake-up/unknown onset, perfusion imaging. | High | `POST /api/v1/cases/`, Web UI `/new-case` |
| FR-2 | The system shall allow retrieval of a case by ID. | High | `GET /api/v1/cases/{id}` |
| FR-3 | The system shall allow update of an existing case. | High | `PUT /api/v1/cases/{id}` |
| FR-4 | The system shall allow listing and deletion of cases. | Medium | `GET /api/v1/cases/`, `DELETE /api/v1/cases/{id}` |
| FR-5 | The system shall persist cases and decisions to a database with an audit trail. | High | SQLite + ORM, `db/` |

### 3.2 Decision evaluation

| ID | Requirement | Priority | Traceability |
|----|-------------|----------|---------------|
| FR-6 | The system shall evaluate tPA eligibility using configurable, evidence-based criteria (time window, BP, INR, platelets, glucose, ICH, surgery, DOAC rules, wake-up/unknown onset). | High | `decision/engine.py` tPA eligibility |
| FR-7 | The system shall evaluate EVT eligibility using LVO, ASPECTS, time window (standard/extended), NIHSS, pre-stroke mRS, and when applicable perfusion imaging. | High | `decision/engine.py` EVT eligibility |
| FR-8 | The system shall produce a treatment recommendation (tPA only, EVT only, bridging, conservative) with confidence, confidence level, and uncertainty factors. | High | `DecisionResult`, `_select_recommendation`, `_calculate_confidence` |
| FR-9 | The system shall output eligibility results with per-criterion met/required and reasons. | High | `EligibilityResult`, `Criterion` |
| FR-10 | The system shall support evaluation triggered by case ID via API and from the Web UI. | High | `POST /api/v1/decisions/evaluate`, UI evaluate flow |

### 3.3 ML and imaging (optional)

| ID | Requirement | Priority | Traceability |
|----|-------------|----------|---------------|
| FR-11 | The system may provide LVO probability from an optional ML model (e.g. ResNet-based) for CT input. | Medium | `POST /api/v1/ml/predict`, `ml/` |
| FR-12 | The system shall support a demo/simulated prediction when no model file is present. | Low | `POST /api/v1/ml/demo` |
| FR-13 | ML output may be used to pre-fill or inform case data (e.g. LVO probability); core decision logic shall still function without ML. | Medium | UI AI analysis, `lvo_probability` in case |

### 3.4 Reporting and API

| ID | Requirement | Priority | Traceability |
|----|-------------|----------|---------------|
| FR-14 | The system shall generate a PDF report for a case and its decision (summary, recommendation, eligibility, steps, warnings). | Medium | `GET /api/v1/report/case/{id}`, `report/pdf.py` |
| FR-15 | The system shall expose a REST API with structured error responses (error, detail, code) for all 4xx/5xx. | High | `api/schemas.py` ErrorResponse, exception handlers |
| FR-16 | The system shall provide health and readiness endpoints (liveness and dependency checks). | High | `GET /health`, `GET /health/ready` |

### 3.5 Security and access

| ID | Requirement | Priority | Traceability |
|----|-------------|----------|---------------|
| FR-17 | The system shall support optional API key authentication for API routes (X-API-Key); health and Web UI may remain unauthenticated. | Medium | `api/dependencies.py` verify_api_key, Settings `api_key_enabled` |

---

## 4. Non-functional requirements

### 4.1 Performance

| ID | Requirement | Priority |
|----|-------------|----------|
| NFR-1 | Decision evaluation for a single case shall complete in under a few seconds under normal load. | High |
| NFR-2 | API responses shall be returned in a reasonable time; ML inference may be slower and is optional. | Medium |

### 4.2 Security and privacy

| ID | Requirement | Priority |
|----|-------------|----------|
| NFR-3 | No patient identifiers are required by the system; operators are responsible for data handling and de-identification. | High |
| NFR-4 | When enabled, API key shall be required for protected endpoints; key shall not be logged. | Medium |

### 4.3 Auditability and evidence

| ID | Requirement | Priority |
|----|-------------|----------|
| NFR-5 | All clinical thresholds shall be configurable and tied to documented evidence (citation) in configuration. | High |
| NFR-6 | Decision output shall include eligibility details, clinical steps, warnings, and uncertainty factors to support review and audit. | High |

### 4.4 Usability and deployment

| ID | Requirement | Priority |
|----|-------------|----------|
| NFR-7 | The system shall provide a web UI for case entry, evaluation, and viewing decisions and PDF report. | High |
| NFR-8 | The system shall run in a standard Python environment with documented dependencies and optional ML stack. | High |

### 4.5 Reliability and maintainability

| ID | Requirement | Priority |
|----|-------------|----------|
| NFR-9 | Readiness probe shall reflect database connectivity; ML availability may be optional for core readiness. | Medium |
| NFR-10 | Code shall follow project standards (type hints, linting, tests) and clinical logic shall have test coverage. | High |

---

## 5. System context and interfaces

- **Users:** Interact via Web UI or API clients.
- **Data:** Case and decision data stored in SQLite (default); configuration in YAML.
- **External:** No required external services; optional ML model file for LVO inference.
- **Interfaces:** REST API (JSON), Web UI (HTML), PDF download.

---

## 6. Traceability summary

| Requirement type | Count | Implemented |
|------------------|-------|-------------|
| Case management (FR-1–FR-5) | 5 | Yes |
| Decision evaluation (FR-6–FR-10) | 5 | Yes |
| ML/imaging (FR-11–FR-13) | 3 | Yes (optional) |
| Reporting/API (FR-14–FR-16) | 3 | Yes |
| Security (FR-17) | 1 | Yes (optional) |
| Non-functional (NFR-1–NFR-10) | 10 | Addressed in design and tests |

This SRS is maintained as part of the thesis project; for implementation details see the codebase and [PROGRESS.md](../PROGRESS.md).
