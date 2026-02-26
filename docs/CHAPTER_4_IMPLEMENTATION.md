# Chapter 4: Implementation

This chapter describes the concrete implementation of the stroke decision support system whose architecture and design were presented in Chapter 3. Where Chapter 3 addressed what the system does and why particular design choices were made, this chapter addresses how those designs are realised in code — the validation patterns that enforce clinical data integrity, the algorithms that produce treatment recommendations, the formulas that quantify expected benefit, the dual-language approach that maintains parity between server and client triage engines, the error handling and persistence strategies, and the testing and continuous integration practices that ensure correctness.

Sections 4.1 and 4.2 describe the technology stack, project structure, and data validation patterns. Section 4.3 presents the decision engine algorithms, including the benefit calculation formulas with their derivation constants. Section 4.4 describes the dual-language triage engine implementation, and Section 4.5 covers the API layer and error handling. Section 4.6 describes the machine learning training pipeline for ICH detection models. Sections 4.7 through 4.9 address the persistence layer, testing strategy, and continuous integration tooling. Section 4.10 summarises the key implementation patterns and bridges to the evaluation in Chapter 5.

---

## 4.1 Technology Stack and Project Structure

The system is implemented in Python, with a minimum required version of 3.11 and development conducted on Python 3.14. The project follows the `src`-layout convention, where all application code resides under `src/stroke_engine/` and is declared as a build target in `pyproject.toml` using the Hatchling build backend. This layout avoids the accidental import issues associated with flat layouts and is considered current best practice for Python packaging (PyPA, 2024).

Dependencies are organised into five groups to support deployment profiles ranging from a lightweight decision engine to a full research environment. The **core** group contains seventeen packages that provide the web framework (FastAPI, Uvicorn, Jinja2), data validation (Pydantic v2, Pydantic-Settings), persistence (SQLAlchemy 2.0, Alembic), numerical computation (NumPy, Pandas, SciPy), configuration parsing (PyYAML), PDF report generation (ReportLab, WeasyPrint), HTTP client capabilities (httpx), structured logging (structlog), and date utilities (python-dateutil). The **ml** optional group adds nine packages — PyTorch, TorchVision, MONAI, pydicom, SimpleITK, nibabel, OpenCV, Albumentations, and scikit-learn — required for LVO detection and ICH segmentation inference. The **viz** group provides Matplotlib, Seaborn, and Plotly for evaluation figure generation. The **dev** group includes testing and code quality tools: pytest with coverage and async plugins, Black, Ruff, mypy, and pre-commit. The **mlops** group adds MLflow, ONNX, and ONNX Runtime for model lifecycle management.

I made the ML group optional as a deployment pragmatism decision. PyTorch alone exceeds two gigabytes when installed with CUDA support. By isolating ML dependencies behind an optional extra (`pip install stroke-decision-engine[ml]`), the core decision engine, API, and triage functionality can be deployed on resource-constrained hardware — including the low-specification devices common in South African district hospitals — without requiring a GPU-capable environment. The core install command `pip install -e "."` provides the full decision support system; only CT-based inference requires the ML extra.

Table 4.1 summarises the dependency groups.

| Group | Packages | Purpose | Install Command |
|:------|:--------:|:--------|:----------------|
| Core | 17 | Web framework, validation, persistence, PDF, logging | `pip install -e "."` |
| ML | 9 | PyTorch, MONAI, DICOM/NIfTI loaders, image processing | `pip install -e ".[ml]"` |
| Viz | 3 | Matplotlib, Seaborn, Plotly for evaluation plots | `pip install -e ".[viz]"` |
| Dev | 9 | pytest, Black, Ruff, mypy, pre-commit | `pip install -e ".[dev]"` |
| MLOps | 3 | MLflow, ONNX export and runtime | `pip install -e ".[mlops]"` |

*Table 4.1: Dependency groups with package counts, purpose, and install commands. The core group provides full decision support without ML inference.*

The codebase is organised into six packages within `src/stroke_engine/`. The `core/` package contains Pydantic domain models and the clinical configuration loader. The `decision/` package houses the three stateless engines: the standard `DecisionEngine`, the prehospital `TriageEngine`, and the inter-hospital `TransferEngine`. The `api/` package contains the FastAPI application factory, route modules, request and response schemas, and dependency injection functions. The `db/` package provides SQLAlchemy ORM models, the repository classes, and session management. The `ml/` package implements LVO detection (ResNet-based) and ICH segmentation (3D U-Net encoder) with preprocessing pipelines and inference services. The `ui/` package contains Jinja2 templates for the web interface, static assets for the progressive web application, and the client-side JavaScript triage engine.

---

## 4.2 Data Validation with Pydantic v2

Clinical decision support systems must reject invalid inputs before they reach decision logic. The system enforces data integrity at the model boundary using three Pydantic v2 validation mechanisms: field-level constraints, field validators, and model validators.

**Field-level constraints** use Pydantic's `Field()` descriptor to declare clinically reasonable ranges for every numeric input. The NIHSS score is constrained to 0–42, matching the defined range of the National Institutes of Health Stroke Scale. The ASPECTS score is constrained to 0–10, where 10 indicates no early ischaemic changes and 0 indicates diffuse involvement of the entire MCA territory. Systolic blood pressure is constrained to 50–300 mmHg, diastolic to 30–200 mmHg, and heart rate to 30–250 bpm — ranges wide enough to accommodate extreme but physiologically possible values while rejecting data entry errors such as negative numbers or transposed digits. Blood glucose is constrained to 1.0–50.0 mmol/L, INR to 0.5–10.0, and platelet count to 0–1000 × 10⁹/L. LVO probability and model confidence are constrained to the unit interval [0.0, 1.0]. Patient age is constrained to 18–120 years, reflecting the adult-only scope of the system. Each constraint carries a description string that documents the clinical meaning of the field, serving both as API documentation and as a developer reference for the clinical rationale behind the range.

**Field validators** implement single-field logic that goes beyond range checks. The `@field_validator` decorator on the ASPECTS field provides a hook for warning-level annotations: while a low ASPECTS value passes validation (it is a valid clinical observation), the validator marks it as a relative contraindication for EVT. This pattern separates data validity from clinical significance — a value can be valid input but still warrant a clinical warning.

**Model validators** enforce cross-field consistency using the `@model_validator` decorator in `after` mode, which runs after all individual fields have been validated. The `StrokeCase` model enforces temporal ordering: symptom onset must not precede last known well (a logical impossibility, since the patient was neurologically normal at last known well and symptomatic at onset), and arrival time must not precede symptom onset. The `TelestrokeSession` model enforces that connection time follows initiation, decision time follows connection, and completion time follows initiation. These validators prevent temporally inconsistent records from entering the system, which would produce meaningless time-since-onset calculations in the decision engine.

**Computed properties** derive clinically important values from stored fields without redundant storage. The `time_since_onset_minutes` property on `StrokeCase` calculates the elapsed time from symptom onset (or last known well, if onset is unavailable) to the current moment. The `severity` property maps the NIHSS score to a `StrokeSeverity` enum: minor (0–4), moderate (5–15), moderate-severe (16–20), or severe (21–42). The `best_lvo_score` property on `TriageCase` returns the most informative available scale score, prioritising RACE over LAMS over FAST. These properties ensure that derived values are always consistent with their source fields and cannot drift out of synchronisation.

**Enum types** enforce controlled vocabularies throughout the system. Seven enum classes constrain categorical fields to valid values: `StrokeSeverity`, `CenterType` (primary, thrombectomy-capable, comprehensive), `FacilityTier` (PHC, district, regional, tertiary), `TreatmentRecommendation` (tPA only, EVT only, bridging, conservative, defer), `TriageUrgency` (emergent, urgent, routine, observe), `TelestrokeSessionStatus` (six lifecycle states), and `TransferRecommendation` (four transfer outcomes). All enums inherit from both `str` and `Enum`, enabling direct JSON serialisation without custom encoders.

Table 4.2 summarises the validation patterns with representative examples.

| Pattern | Example Field | Constraint | Clinical Purpose |
|:--------|:-------------|:-----------|:-----------------|
| `Field(ge, le)` | `nihss` | 0–42 | Reject scores outside defined NIHSS range |
| `Field(ge, le)` | `sbp_mmhg` | 50–300 | Reject physiologically impossible blood pressure |
| `Field(ge, le)` | `lvo_probability` | 0.0–1.0 | Ensure probability is a valid unit-interval value |
| `@field_validator` | `aspects` | Warning annotation | Flag low ASPECTS as relative EVT contraindication |
| `@model_validator` | `symptom_onset` vs `last_known_well` | Temporal ordering | Prevent logically impossible time sequences |
| `@model_validator` | `connected_at` vs `initiated_at` | Temporal ordering | Enforce telestroke session lifecycle consistency |
| Computed property | `time_since_onset_minutes` | Derived from onset | Ensure time calculation always matches source fields |
| Computed property | `best_lvo_score` | RACE > LAMS > FAST | Automatic selection of most informative scale |
| `str, Enum` | `TreatmentRecommendation` | Controlled vocabulary | Prevent free-text recommendation values |

*Table 4.2: Pydantic validation patterns used in the domain models, with representative fields and clinical purpose.*

---

## 4.3 Decision Engine Algorithms

The `DecisionEngine` class implements the standard mode evaluation described in Chapter 3. Its public `evaluate()` method accepts a `StrokeCase` and returns a `DecisionResult` through a ten-step sequential pipeline. Each step is implemented as a private method, and the engine maintains no mutable state between invocations — a design that ensures thread safety and reproducibility.

### 4.3.1 Pipeline Structure

The ten steps proceed as follows. Step 1 checks for intracranial haemorrhage and, if detected, returns immediately with a conservative recommendation at 0.95 confidence — the ICH early-exit pattern ensures that no subsequent logic can generate a reperfusion recommendation for a haemorrhagic stroke. Step 2 evaluates tPA and EVT eligibility independently, producing an `EligibilityResult` for each treatment. Step 3 calculates expected benefit for each eligible treatment. Step 4 selects the recommendation with the highest expected utility. Step 5 identifies missing critical data. Step 6 identifies borderline criteria (values within 10% of eligibility thresholds). Step 7 computes a composite confidence score and maps it to a qualitative level. Step 8 generates ordered clinical workflow steps. Step 9 checks time criticality. Step 10 generates a human-readable explanation with key factors.

The `DecisionResult` returned from `evaluate()` carries the complete audit trail: recommendation, numeric and qualitative confidence, uncertainty factors, per-criterion eligibility for both tPA and EVT, benefit estimates, clinical steps, warnings, missing data identifiers, referenced guidelines, processing time in milliseconds, and an explanation string.

### 4.3.2 Eligibility Assembly

Eligibility evaluation constructs a list of `Criterion` objects, each recording whether the criterion was met, whether it is required (absolute contraindication) or advisory (relative contraindication), the observed value and threshold, the reason for failure, any action required, and the AHA/ASA guideline reference. Overall eligibility is determined by the conjunction of all required criteria: if every required criterion is met, the patient is eligible; any single unmet required criterion renders the patient ineligible for that treatment.

The **DOAC three-branch decision tree** is a notable implementation detail within tPA eligibility. When the patient is on a direct oral anticoagulant (apixaban, rivaroxaban, dabigatran, or edoxaban), the engine evaluates three conditions in priority order. First, if a reversal agent has been administered (e.g., idarucizumab for dabigatran), tPA is permitted regardless of drug level or timing. Second, if the DOAC level has been measured and confirmed subtherapeutic, tPA is permitted. Third, if the last dose was more than 48 hours ago, tPA is permitted under the assumption of adequate clearance. If none of these conditions is satisfied, the DOAC status is recorded as a contraindication with an action suggesting reversal or level measurement (Seiffge et al., 2017).

The **wake-up stroke short-circuit** addresses patients whose onset time is unknown. If the case is flagged as wake-up stroke or unknown onset, the tPA time window criterion is immediately recorded as unmet — because onset cannot be confirmed within the 4.5-hour window (AHA/ASA 2019). EVT remains available via the extended window pathway (6–24 hours) if perfusion imaging demonstrates salvageable tissue (Nogueira et al., 2018; Albers et al., 2018).

### 4.3.3 Benefit Calculation Formulas

For each eligible treatment, the engine calculates expected utility using a number-needed-to-treat-based model. All constants are derived from published meta-analyses and are documented in the clinical configuration file with evidence citations.

**tPA expected utility** is calculated as:

> *U*<sub>tPA</sub> = max(0, min(1, *p*<sub>good</sub> − *w*<sub>SICH</sub> × *p*<sub>SICH</sub>))

where the probability of good outcome decays exponentially with time:

> *p*<sub>good</sub> = 0.35 × exp(−ln(2) × *t* / 90)

The base probability of 0.35 reflects the absolute good-outcome rate with tPA from the Emberson et al. (2014) meta-analysis. The half-life of 90 minutes captures the rapid decline in tPA benefit with increasing onset-to-treatment time. The SICH probability is:

> *p*<sub>SICH</sub> = 0.062 × *a*

where the base rate of 6.2% is drawn from the Wahlgren et al. (2007) SITS-MOST registry, and *a* is an age modifier of 1.5 for patients over 80 years (reflecting the increased haemorrhagic risk in the elderly) and 1.0 otherwise. The SICH penalty weight *w*<sub>SICH</sub> is 0.5, reflecting the clinical judgement that a symptomatic haemorrhage has approximately twice the disutility of a non-haemorrhagic outcome.

**EVT expected utility** is calculated as:

> *U*<sub>EVT</sub> = max(0, min(1, *p*<sub>good</sub> − *w*<sub>SICH</sub> × *p*<sub>SICH</sub>))

where:

> *p*<sub>good</sub> = 0.46 × *p*<sub>LVO</sub> × (1 − min(0.5, 0.01 × *t*)) × *m*<sub>ASPECTS</sub>

The base probability of 0.46 reflects the 46% functional independence rate in the EVT arm of the HERMES meta-analysis, versus 27% in the control arm (Goyal et al., 2016). The LVO probability *p*<sub>LVO</sub> scales the benefit by the likelihood that a treatable occlusion is present (default 0.5 when unassessed). The time penalty of 0.01 per minute (capped at 0.5) is derived from the Saver et al. (2016) analysis showing approximately one percent of relative benefit lost per minute of delay. The ASPECTS modifier *m*<sub>ASPECTS</sub> is 0.7 when ASPECTS falls below 6 (reflecting reduced benefit with established infarction) and 1.0 otherwise. The procedural SICH rate is 0.05 (5%), consistent with the HERMES pooled analysis.

**Bridging expected utility** (combined tPA and EVT) is calculated as:

> *p*<sub>good</sub> = *p*<sub>good,EVT</sub> × 1.05

> *p*<sub>SICH</sub> = min(0.15, *p*<sub>SICH,tPA</sub> + 0.5 × *p*<sub>SICH,EVT</sub>)

The 5% uplift over EVT alone reflects meta-analytic evidence that bridging therapy provides a modest additional benefit. The combined SICH risk is capped at 15% to prevent unrealistically high risk estimates from compounding two independent haemorrhage probabilities.

Table 4.3 summarises the benefit calculation constants.

| Parameter | Value | Derivation | Source |
|:----------|:------|:-----------|:-------|
| tPA base *p*<sub>good</sub> | 0.35 | Absolute good-outcome rate with tPA | Emberson et al. (2014) |
| tPA benefit half-life | 90 min | Time for tPA benefit to halve | Emberson et al. (2014) |
| SICH base rate | 0.062 | Symptomatic ICH rate in thrombolysed patients | Wahlgren et al. (2007) |
| Age > 80 SICH modifier | 1.5× | Increased haemorrhagic risk in elderly | Wahlgren et al. (2007) |
| SICH penalty weight † | 0.5 | Relative disutility of haemorrhagic complication | Modelling assumption |
| EVT base *p*<sub>good</sub> | 0.46 | Functional independence rate in EVT arm | Goyal et al. (2016) |
| EVT time penalty | 0.01/min | Relative benefit loss per minute of delay | Saver et al. (2016) |
| Low ASPECTS modifier | 0.70 | Benefit reduction when ASPECTS < 6 | HERMES subgroup analysis |
| EVT procedural SICH | 0.05 | Procedural haemorrhage rate | HERMES pooled analysis |
| Bridging uplift | 1.05× | Additional benefit of combined therapy | Meta-analytic estimate |
| Bridging SICH cap † | 0.15 | Maximum combined haemorrhage risk | Modelling assumption |
| Minimum useful utility † | 0.10 | Below this threshold, recommend conservative | Modelling assumption |

*Table 4.3: Benefit calculation constants used in the decision engine, with derivation and evidence source. Three parameters marked with † are modelling assumptions chosen for this thesis rather than values derived from published clinical data: the SICH penalty weight reflects a judgement that symptomatic haemorrhage has approximately twice the disutility of a non-haemorrhagic outcome; the bridging SICH cap prevents unrealistically high compounded risk; and the minimum utility threshold represents the point below which intervention risk outweighs expected benefit. These assumptions are examined in the sensitivity analysis (Chapter 5).*

### 4.3.4 Recommendation Selection

The engine selects the recommendation by computing the argmax over the set of treatment utilities. If both tPA and EVT are eligible, bridging is also evaluated, yielding up to three candidate utilities. The treatment with the highest expected utility is selected. If the highest utility falls below 0.10 — the minimum threshold at which the expected benefit justifies the intervention risks — the engine recommends conservative management. This threshold-based fallback prevents the system from recommending active treatment when the benefit is marginal, aligning with the clinical principle of primum non nocere.

---

## 4.4 Dual-Language Triage Engine

The prehospital triage engine exists in two implementations: a canonical Python version (`decision/triage.py`, 556 lines) and a JavaScript port (`ui/static/js/triage-engine.js`, 456 lines). Two implementations are required because the progressive web application must evaluate triage cases entirely in the browser when operating offline, while the server must provide the same logic for API-based evaluation and for re-evaluation during batch synchronisation of offline cases.

### 4.4.1 Implementation Approach

Both implementations follow the same nine-step evaluation pipeline: (1) determine the best available scale and LVO probability, (2) determine the scale cutoff, (3) assess time since onset, (4) collect missing data warnings, (5) determine urgency and destination, (6) generate a thrombolytic recommendation, (7) generate immediate clinical actions, (8) compose a pre-notification message, and (9) calculate confidence. The Python implementation uses Pydantic models for input and output, while the JavaScript implementation accepts and returns plain objects. The JavaScript version uses the immediately-invoked function expression (IIFE) module pattern and has zero external dependencies, ensuring it can execute in any modern browser without a build step or bundler.

Parity between the two implementations is enforced through three mechanisms. First, both engines share the same default configuration constants: the RACE LVO cutoff of 5, the LAMS LVO cutoff of 4, the LVO probability curves (RACE: 0.05 for scores 0–2, 0.20 for 3–4, 0.55 for 5–6, 0.80 for 7–9; LAMS: 0.05 for 0–1, 0.25 for 2–3, 0.70 for 4–5), and the tPA treatment window of 4.5 hours. Second, functions are named identically or with minimal camelCase adaptation: `_estimate_lvo_probability` maps to `estimateLvoProbability`, `_determine_urgency` maps to `determineUrgency`, `_calculate_confidence` maps to `calculateConfidence`. Third, each function follows the same branching logic and returns the same values for the same inputs, verified through manual cross-checking during development.

### 4.4.2 Confidence Scoring

The confidence scoring algorithm is identical in both implementations. It starts from a base confidence of 0.80 and applies additive adjustments based on data quality. If no assessment scale was completed, confidence decreases by 0.40 — the largest single penalty, reflecting the engine's inability to estimate LVO probability without scale data. If only FAST was used (which cannot discriminate LVO from non-LVO stroke), confidence decreases by 0.15. If RACE or LAMS is present but incomplete (missing one or more components), confidence decreases by 0.10. Each missing data field (age, blood pressure, onset time, anticoagulation status) reduces confidence by 0.03. Unknown onset or wake-up stroke reduces confidence by 0.10, reflecting uncertainty about treatment window eligibility. Conversely, if two or more assessment scales were completed and agree, confidence increases by 0.05. The final score is clamped to the interval [0.1, 1.0] and mapped to a qualitative level: high (≥ 0.7), medium (0.4–0.7), or low (< 0.4).

Table 4.4 summarises the function-level parity mapping between the two implementations.

| Function | Python Name | JavaScript Name | Tested |
|:---------|:------------|:----------------|:------:|
| Best scale selection | `best_lvo_score` (property) | `bestLvoScore` | Yes |
| LVO probability | `_estimate_lvo_probability` | `estimateLvoProbability` | Yes |
| LVO suspected | `_is_lvo_suspected` | `isLvoSuspected` | Yes |
| Stroke suspected | `_is_stroke_suspected` | `isStrokeSuspected` | Yes |
| Urgency | `_determine_urgency` | `determineUrgency` | Yes |
| Destination | `_recommend_destination` | `recommendDestination` | Yes |
| Thrombolytic rec. | `_thrombolytic_recommendation` | `thrombolyticRecommendation` | Yes |
| Immediate actions | `_generate_immediate_actions` | `generateImmediateActions` | Yes |
| Pre-notification | `_generate_pre_notification` | `generatePreNotification` | Yes |
| Confidence | `_calculate_confidence` | `calculateConfidence` | Yes |
| Missing data | `_identify_missing_data` | `identifyMissingData` | Yes |

*Table 4.4: Python–JavaScript parity mapping for the triage engine. All functions follow the same branching logic and return identical results for identical inputs.*

---

## 4.5 API Layer Implementation

The API layer is built with FastAPI and organised into seven route modules, a shared schemas module, and a dependency injection module. The application is created through a factory function (`create_app`) that configures middleware, registers routers, mounts static files, and installs exception handlers.

### 4.5.1 Route Organisation

Seven route modules expose the system's capabilities as REST endpoints. The `health` module provides two unauthenticated endpoints: a liveness check (`/health`) that returns application status and version, and a readiness check (`/health/ready`) that verifies database connectivity and optionally checks ML model availability — the system is considered ready if the database is reachable, regardless of ML status, since ML is optional for core decision support. The `cases` module provides CRUD operations for stroke cases. The `decisions` module exposes case evaluation, decision retrieval by ID, and latest-decision-for-case queries. The `triage` module provides evaluation, batch synchronisation for offline cases, and case listing with results. The `telestroke` module implements the full hub-and-spoke session lifecycle through ten endpoints (create, get, list, connect, clinical update, run engine, specialist decision, transfer evaluation, complete, abandon). The `ml` module provides LVO and ICH inference endpoints with demo modes. The `report` module generates downloadable PDF reports.

Authentication is implemented through an optional API key mechanism. When `api_key_enabled` is set in the application settings, a `verify_api_key` dependency checks for a valid `X-API-Key` header on all protected routes. Health endpoints are deliberately excluded from authentication to support infrastructure monitoring. This design allows the system to operate without authentication during development and testing while supporting API key enforcement in deployed environments.

### 4.5.2 Structured Error Handling

All API errors return a consistent `ErrorResponse` schema containing four fields: `error` (short error type), `detail` (human-readable message), `code` (machine-readable error code), and an optional `errors` list for per-field validation failures. Three exception handlers ensure this uniformity. The `HTTPException` handler maps standard HTTP status codes to error codes using a predefined mapping (400 → `BAD_REQUEST`, 404 → `NOT_FOUND`, etc.). The `RequestValidationError` handler returns a 422 response with `VALIDATION_ERROR` code and the per-field error list from Pydantic. The global `Exception` handler catches unhandled errors, logs them with structlog, and returns a 500 response — in debug mode the exception message is included; in production it is suppressed to avoid leaking internal details.

### 4.5.3 Telestroke State Machine Enforcement

The telestroke module enforces valid session state transitions through explicit status checks at each mutation endpoint. The `connect` endpoint requires status `INITIATED`. The `clinical` endpoint accepts `INITIATED`, `CONNECTED`, or `ASSESSING`. The `specialist-decision` endpoint requires `ASSESSING` or `CONNECTED`. The `complete` and `abandon` endpoints reject sessions already in a terminal state (`COMPLETED` or `ABANDONED`). Invalid transitions return HTTP 409 Conflict with a message identifying the current and expected status. When a specialist disagrees with the engine recommendation, the override rationale field is mandatory — a missing rationale returns HTTP 422 — ensuring that every override is documented for audit trail compliance.

Table 4.5 summarises the API route modules.

| Module | Endpoints | Auth Required | Key Patterns |
|:-------|:---------:|:-------------:|:-------------|
| Health | 2 | No | Liveness and readiness probes; ML optional for readiness |
| Cases | 5 | Yes | CRUD with Pydantic validation; UUID-based identification |
| Decisions | 3 | Yes | Stateless evaluation; decision persistence; latest-for-case |
| Triage | 4 | Yes | Evaluate with optional persist; batch sync; case listing |
| Telestroke | 10 | Yes | State machine transitions; 409 for invalid state; override rationale |
| ML | 5 | Yes | LVO and ICH inference; demo modes; nested status response |
| Report | 1 | Yes | PDF generation and download |

*Table 4.5: API route summary with endpoint counts, authentication requirements, and key implementation patterns.*

---

## 4.6 ML Training Pipeline

While the decision support system uses ML models in inference-only mode during clinical operation (as described in Chapter 3, Section 3.7), the models themselves are trained through a separate experimental pipeline. This section describes the training infrastructure, feature engineering for classical baselines, deep learning architectures (ResNet-50, EfficientNet-B4, DenseNet-121, and ensemble), full-dataset training results, CQ500 external validation methodology and results, and the ischemic stroke detection pipeline. The ICH detection pipeline supports the Phase 2 ablation study (Chapter 5, Section 5.2), which compares deep learning against classical machine learning baselines on the RSNA 2019 dataset [@flanders2020construction] and evaluates cross-dataset generalisation on the CQ500 benchmark [@chilamkurthy2018deep].

### 4.6.1 Dataset Infrastructure

The `RSNAICHDataset` class in `experiments/ml_training/datasets.py` provides the data loading and preprocessing infrastructure for the RSNA 2019 Intracranial Hemorrhage Detection Challenge dataset [@flanders2020construction]. The official release contains 752,803 DICOM CT slices labelled with six binary targets: epidural, intraparenchymal, intraventricular, subarachnoid, subdural haemorrhage, and an "any haemorrhage" meta-label. DICOM header parsing identified 18,938 unique patients by reading `PatientID` fields from individual DICOM files; the label CSV uses short filename-based identifiers (e.g. `ID_12cadc6af`) that must be matched against the DICOM filename stem rather than the `SOPInstanceUID` header field, a mapping discrepancy identified and corrected during iterative pipeline development (Section 4.6.7).

DICOM loading is implemented through pydicom with automatic Hounsfield unit (HU) conversion via the modality LUT and rescale slope/intercept attributes. Three CT window presets are applied to each slice to emphasise different tissue types: the brain window (W:80, L:40) optimises visualisation of grey and white matter, the subdural window (W:200, L:80) emphasises extra-axial collections, and the bone window (W:2800, L:600) reveals fractures and calcifications. Each windowed image is min-max normalised to [0, 1] and stacked into a three-channel tensor, creating a pseudo-RGB representation that provides the ResNet-50 backbone with multi-contrast input analogous to its ImageNet pretraining.

Preprocessing is computationally expensive — loading 21,784 CT volumes and applying three windows to each slice requires approximately four hours on an M1 Pro with eight-core CPU. To avoid repeated preprocessing during hyperparameter search, the dataset implements a disk caching mechanism. On first access, each preprocessed tensor is saved to `experiments/cache/` with a filename encoding the patient ID, slice index, and preprocessing hash. Subsequent accesses load the cached tensor directly, reducing epoch time from four hours to under twelve minutes.

Patient-level stratified splitting divides the dataset into 70% training, 15% validation, and 15% test sets, with all slices from a single patient assigned to the same split. This patient-level separation prevents data leakage: if slices from the same patient appeared in both training and test sets, the model could memorise patient-specific anatomical patterns rather than learning generalisable haemorrhage features. The stratification ensures that the class distribution of the "any haemorrhage" label is preserved across splits, preventing training set imbalance from biasing the learned decision boundary.

### 4.6.2 Feature Engineering for Classical Baselines

Classical machine learning models (SVM, logistic regression, random forest) require fixed-dimensional feature vectors. The `FeatureExtractor` class in `experiments/ml/features.py` computes a 60-dimensional handcrafted feature vector from each CT slice, designed to capture intensity distribution, texture, spatial statistics, and symmetry — clinical indicators of intracranial pathology.

**Intensity histogram features** (32 dimensions) bin the brain-window pixel intensities into a 32-bin histogram over the [0, 1] range and normalise by total pixel count, producing a probability distribution over intensity values. Haemorrhage appears hyperdense (bright) on non-contrast CT, shifting the histogram toward higher bins relative to normal grey and white matter.

**GLCM texture features** (16 dimensions) quantify local spatial structure through the grey-level co-occurrence matrix (Haralick et al., 1973). Four texture metrics — contrast (local intensity variation), correlation (linear grey-tone dependency), energy (uniformity), and homogeneity (diagonal dominance of the GLCM) — are computed at four angles (0°, 45°, 90°, 135°) and averaged, yielding sixteen features. Haemorrhage disrupts the smooth texture of normal brain parenchyma, increasing contrast and decreasing homogeneity.

**Spatial statistics** (12 dimensions) include the x and y centroid coordinates (normalised to [0, 1]), the standard deviations of x and y positions (measures of spatial spread), the ratio of standard deviations (aspect ratio), the skewness and kurtosis of the intensity distribution (asymmetry and tail behaviour), and the mean, standard deviation, minimum, maximum, and median intensities within the brain window. Haemorrhage location, extent, and intensity distribution contribute to spatial feature variation.

All features are computed on the brain-window image after thresholding at 0.05 to exclude background air, bone, and soft tissue outside the cranium. The target label is the binary "any haemorrhage" indicator, collapsing the six-class problem into a screening task: is there any intracranial haemorrhage present?

### 4.6.3 Classical Model Training

Three classical models are trained for comparison with the deep learning approach: support vector machine with radial basis function kernel (SVM-RBF), L2-regularised logistic regression, and random forest. Each model undergoes hyperparameter tuning via exhaustive grid search with five-fold stratified cross-validation on the training set.

**SVM** searches over the regularisation parameter *C* ∈ {0.1, 1, 10, 100} and the RBF kernel width parameter *γ* ∈ {scale, auto, 0.001, 0.01, 0.1}, yielding 20 candidate configurations. The "scale" setting uses 1 / (*n*<sub>features</sub> × *X*.var()) as the gamma value, and "auto" uses 1 / *n*<sub>features</sub>. The best configuration is selected by maximising validation set AUROC.

**Logistic regression** searches over the inverse regularisation strength *C* ∈ {0.001, 0.01, 0.1, 1, 10, 100} with L2 penalty and the liblinear solver, producing six candidates. The liblinear solver is chosen over lbfgs for its efficiency on this moderately sized feature set.

**Random forest** searches over the number of estimators *n* ∈ {50, 100, 200} and maximum tree depth *d* ∈ {10, 20, 30, None}, yielding twelve configurations. Unrestricted depth (`None`) allows trees to expand until all leaves are pure or contain fewer than the minimum samples per leaf (default 1).

All features are standardised using `StandardScaler` fitted on the training set, with the same transformation applied to validation and test sets. Standardisation is critical for SVM and logistic regression, which are sensitive to feature scale, but has minimal effect on the tree-based random forest.

### 4.6.4 Deep Learning Training

The deep learning model uses a ResNet-50 architecture pretrained on ImageNet and adapted for six-class multi-label haemorrhage classification. The final fully-connected layer is replaced with a two-layer head: a dropout layer (p = 0.3) for regularisation followed by a linear layer mapping the 2048-dimensional ResNet feature vector to six logits. Pretraining provides strong feature representations for edge detection, texture, and spatial structure, which transfer effectively to medical imaging despite the domain shift from natural images to CT scans.

The loss function is `BCEWithLogitsLoss`, the numerically stable variant of binary cross-entropy that applies sigmoid internally. Because the dataset is highly imbalanced — haemorrhage prevalence ranges from 2% (epidural) to 15% (intraparenchymal) — each class receives a positive weight inversely proportional to its prevalence, computed as `neg_count / pos_count`. This weighting penalises false negatives for rare classes more heavily, encouraging the model to learn features for minority haemorrhage subtypes rather than defaulting to the majority "no haemorrhage" class.

The optimiser is AdamW (Loshchilov & Hutter, 2019), a variant of Adam with decoupled weight decay, configured with learning rate 1e-4 and weight decay 1e-4. AdamW separates weight decay from the gradient-based update, improving generalisation on vision tasks. The learning rate follows a cosine annealing schedule (`CosineAnnealingLR`) over 20 epochs, starting at 1e-4 and decaying to zero, which encourages exploration early in training and fine-grained optimisation in later epochs.

Early stopping monitors the macro-averaged AUROC across all six classes on the validation set with patience 5 — if validation AUROC does not improve for five consecutive epochs, training terminates and the best checkpoint is restored. Batch size is 32, balancing gradient estimation accuracy with memory constraints on the Apple M1 Pro GPU (10-core, 16 GB unified memory). Training uses the Metal Performance Shaders (MPS) backend, Apple Silicon's GPU acceleration framework for PyTorch.

### 4.6.5 Evaluation Pipeline

Model performance is assessed through four complementary metrics, computed separately for each of the six haemorrhage subtypes and summarised with macro-averaging (equal weight per class) and micro-averaging (equal weight per sample).

**Per-class AUROC** (area under the receiver operating characteristic curve) measures discrimination: the probability that the model ranks a randomly chosen positive case higher than a randomly chosen negative case. AUROC is threshold-independent and robust to class imbalance, making it the primary evaluation metric. Confidence intervals (95%) are computed via stratified bootstrap resampling with 1000 iterations: for each iteration, a bootstrap sample is drawn (with replacement) from the test set, AUROC is computed on the sample, and the 2.5th and 97.5th percentiles of the bootstrap distribution define the confidence interval.

**Sensitivity at 90% specificity** measures the true positive rate when the decision threshold is set to achieve 90% true negative rate. This operating point reflects a clinical screening scenario where false alarms (unnecessary CT angiography, neurosurgical consultation) are tolerable but missed haemorrhages (delayed intervention, worse outcomes) are not. For each class, the threshold yielding specificity ≥ 0.90 is identified, and sensitivity is computed at that threshold.

**Optimal threshold via Youden's J statistic** identifies the threshold that maximises *J* = sensitivity + specificity − 1, the vertical distance from the ROC curve to the chance diagonal. This threshold balances sensitivity and specificity without assuming a particular cost ratio between false positives and false negatives. Youden's index is used only for evaluation; the clinical system does not apply a hard threshold, instead returning continuous probabilities to preserve information for downstream decision logic.

**Grad-CAM visualisation** (Selvaraju et al., 2017) provides post-hoc interpretability by highlighting which regions of the CT slice contributed most to the model's prediction. Grad-CAM computes the gradient of the target class score with respect to the feature maps of the final convolutional layer (`layer4` in ResNet-50), produces a weighted sum of the feature maps using the gradients as coefficients, applies ReLU to retain only positive contributions, and upsamples the resulting activation map to the input image resolution. The heatmap is overlaid on the original CT slice with a perceptually uniform colormap, allowing radiologists and researchers to verify that the model attends to clinically plausible regions (e.g., the subdural space for subdural haemorrhage) rather than spurious correlations (e.g., scanner artifacts, patient positioning).

### 4.6.6 Integration with ICHInferenceService

The trained ResNet-50 model is integrated into the clinical system through the `ICHInferenceService` class in `src/stroke_engine/ml/ich_service.py`. On service initialisation, the `load_trained_model()` method attempts to load weights from `models/ich_resnet50.pth` and instantiate the `MultiWindowICHDetector` model defined in `src/stroke_engine/ml/models.py`. If no weights are available — because the user has not yet run the training pipeline or has installed the system without the ML optional group — the service gracefully falls back to a demo mode that returns fixed probabilities (0.15 for "any haemorrhage", 0.03 for each subtype), allowing the decision engine to execute without ML inference.

The `MultiWindowICHDetector` class wraps the ResNet-50 architecture and preprocessing pipeline, exposing a `predict()` method that accepts a DICOM path or numpy array, applies the three-window preprocessing, runs inference, applies sigmoid to convert logits to probabilities, and returns a dictionary mapping each of the six haemorrhage subtypes and the "any" meta-label to a probability in [0, 1]. The API endpoint at `/ml/ich/detect` forwards requests to this service, enabling web-based ICH detection for cases uploaded through the UI or submitted programmatically.

The separation between training and inference ensures that clinical operation remains lightweight — the full training pipeline (including feature extraction, grid search, and 20-epoch ResNet training) requires approximately eight hours and 12 GB of disk space for cached preprocessed tensors, dependencies available only in the `[mlops]` extra. By contrast, inference requires only PyTorch, pydicom, and the 98 MB model weights file, installable via the `[ml]` extra. This design supports deployment scenarios where a central research institution trains the model once and distributes it to multiple clinical sites, none of which need the full training infrastructure.

---

## 4.7 Repository Pattern and Persistence

The data layer uses the repository pattern to isolate domain models (Pydantic) from persistence models (SQLAlchemy ORM). Five repository classes — `CaseRepository`, `DecisionRepository`, `TelestrokeSessionRepository`, `TriageCaseRepository`, and `TriageResultRepository` — each provide CRUD operations and bidirectional mapping between the two model layers.

### 4.7.1 Domain Mapping

Each repository implements `to_domain()` and `from_domain()` (implicit in the `create` method) conversions. The `to_domain()` method reconstructs a fully validated Pydantic model from an ORM instance, including enum coercion (e.g., converting the stored string `"primary"` back to `CenterType.PRIMARY`) and UUID reconstruction from stored string representations. The `create` method performs the reverse mapping, extracting values from the Pydantic model and assigning them to ORM columns, with enum values stored as their string representations.

### 4.7.2 JSON Column Strategy

Nested Pydantic models that represent variable-length or structurally complex data are serialised to JSON columns rather than normalised into separate relational tables. The `DecisionORM` table stores eligibility criteria (`tpa_criteria`, `evt_criteria`), benefit estimates (`benefits`), clinical steps (`clinical_steps`), warnings, missing data, guidelines referenced, key factors, and uncertainty factors as JSON columns. The `TelestrokeSessionORM` stores the `TransferDecision` as a JSON column. The `TriageCaseORM` stores assessment scales (`race_assessment`, `lams_assessment`, `fast_assessment`) as JSON columns.

This strategy was chosen over full normalisation for three reasons. First, the nested structures are always read and written as complete units — individual criteria or steps are never queried independently. Second, JSON storage preserves the exact Pydantic serialisation format, enabling round-trip fidelity through `model_dump()` on write and `model_validate()` on read. Third, eliminating join tables simplifies the persistence layer for a system where the primary access pattern is whole-case retrieval rather than cross-case analytics.

### 4.7.3 Round-Trip Fidelity

The `to_domain()` methods in `DecisionRepository` and `TriageCaseRepository` reconstruct Pydantic models from JSON columns using `model_validate()`, which performs full type coercion and validation. For example, the eligibility criteria stored as a list of dictionaries are reconstructed as `Criterion` objects, and the assessment scales stored as dictionaries are reconstructed as `RACEAssessment`, `LAMSAssessment`, or `FASTAssessment` objects. This approach ensures that a domain model retrieved from the database is indistinguishable from one created directly — all computed properties, validators, and type annotations function identically.

Session management follows SQLAlchemy 2.0 conventions. The `get_db()` dependency function yields a session within a context manager that automatically rolls back on exception and closes the session after each request. This prevents connection leaks and ensures that failed transactions do not leave the database in an inconsistent state.

Table 4.6 summarises the repository operations.

| Repository | Methods | JSON Columns | Domain Model |
|:-----------|:--------|:-------------|:-------------|
| `CaseRepository` | create, get, get_all, update, delete, to_domain | None | `StrokeCase` |
| `DecisionRepository` | create, get, get_by_case, get_latest_for_case, to_domain | tpa_criteria, evt_criteria, benefits, clinical_steps, warnings, missing_data, guidelines, key_factors, uncertainty_factors | `DecisionResult` |
| `TelestrokeSessionRepository` | create, get, get_all, count, update, delete, to_domain | transfer_decision | `TelestrokeSession` |
| `TriageCaseRepository` | create, get, get_all, count, to_domain | race_assessment, lams_assessment, fast_assessment | `TriageCase` |
| `TriageResultRepository` | create, get, get_by_case, to_domain | warnings, missing_data, immediate_actions | `TriageResult` |

*Table 4.6: Repository operations with JSON column usage and domain model mapping. JSON columns store nested Pydantic models that are always read and written as complete units.*

---

## 4.8 Testing Strategy and Clinical Validation

The test suite comprises 354 tests organised across 18 test files in three tiers, achieving 87% line coverage. The testing strategy emphasises clinical correctness alongside standard software quality — every clinical decision pathway is validated against published guideline thresholds, and test docstrings cite the evidence sources that define expected behaviour. The test suite also validates the safety controls described in Chapter 3, Section 3.12: confidence scoring under missing data, specialist override enforcement with mandatory rationale, input validation for clinically impossible values, and the ICH early-exit pathway that prevents reperfusion recommendations for haemorrhagic stroke.

### 4.8.1 Three-Tier Organisation

**Unit tests** (10 files, approximately 200 tests) validate individual components in isolation. The `test_models.py` suite validates Pydantic field constraints, computed properties, enum serialisation, and model validators — confirming, for example, that a `StrokeCase` with `symptom_onset` before `last_known_well` raises a `ValidationError`. The `test_decision_engine.py` suite exercises the `evaluate()` pipeline with controlled inputs, verifying that ICH triggers the early-exit path, that eligibility criteria are correctly assembled, and that benefit calculations produce expected utilities for known parameter combinations. The `test_triage_engine.py` suite covers all nine evaluation steps with tests for each scale type (RACE, LAMS, FAST), degraded inputs, urgency determination, destination routing, confidence scoring, and pre-notification generation. The `test_transfer_engine.py` suite validates EVT benefit decay, transfer decisions at various distances, and South African transport scenarios. The `test_ich_model.py` suite validates the 3D U-Net architecture, CT windowing, volume preprocessing, and inference pipeline. The `test_triage_repository.py` suite validates JSON round-trip fidelity for all three assessment scale types.

**Integration tests** (5 files, approximately 100 tests) validate end-to-end behaviour through the API layer using FastAPI's `TestClient`. The `test_api.py` suite exercises the full case lifecycle: create a case, evaluate it, retrieve the decision, and verify the response shape. The `test_telestroke_api.py` suite walks through the complete telestroke session workflow — initiation, specialist connection, clinical data update, engine execution, specialist decision with override, transfer evaluation, and session completion — verifying state machine transitions and 409 responses for invalid transitions. The `test_triage_api.py` and `test_triage_sync_api.py` suites validate triage evaluation, batch synchronisation of offline cases, persistence with the `persist` flag, and case retrieval endpoints. The `test_ich_api.py` suite validates ICH inference endpoints and the ML status response.

**Clinical validation tests** (3 files, approximately 54 tests) are organised by clinical scenario rather than by code unit. The `test_guideline_validation.py` suite validates the engine against AHA/ASA 2019 guideline thresholds: tPA eligibility within the 4.5-hour window, EVT eligibility with confirmed LVO and adequate ASPECTS, combined eligibility for bridging therapy, and conservative recommendation when all treatments are contraindicated. The `test_doac_handling.py` suite validates the three-branch DOAC decision tree for all four agents (apixaban, rivaroxaban, dabigatran, edoxaban) across three pathways: recent dose (contraindicated), cleared (> 48 hours, eligible), and reversal given (eligible). The `test_wake_up_stroke.py` suite validates that wake-up and unknown onset cases are correctly excluded from tPA, that EVT remains available with favourable perfusion imaging in the extended window, and that unknown onset without LVO produces a conservative recommendation.

### 4.8.2 Fixture Composition

The test suite uses a fixture composition pattern to reduce boilerplate. A `base_case()` fixture in `conftest.py` provides a fully populated `StrokeCase` with clinically typical values: onset 2 hours ago, arrival 30 minutes ago, NIHSS 12, ASPECTS 8, SBP 160, INR 1.0, platelets 250, age 68, LVO probability 0.75, no anticoagulation, no haemorrhage. Individual tests modify specific fields to create the scenario under test — for example, setting `sbp_mmhg = 195` to test the blood pressure contraindication, or `symptom_onset = datetime.now() - timedelta(hours=6)` to test late presentation. This approach ensures that each test is self-documenting: the reader sees only the field that distinguishes the scenario from the baseline.

### 4.8.3 Synthetic Case Generation

For the Phase 3 evaluation (Chapter 5), a builder pattern was used to generate 208 deterministic synthetic cases. The `stroke_case()` and `triage_case()` builder functions in `experiments/cases/builders.py` provide clinical defaults (age 65, NIHSS 10, ASPECTS 8, onset 2 hours ago) and accept keyword overrides. A `time_ago()` helper generates `datetime` values relative to the current moment, ensuring that time-since-onset calculations are always deterministic regardless of when the tests are executed. Shorthand constructors (`race_scores()`, `lams_scores()`, `fast_assessment()`) simplify scale creation. Ten scenario generator functions produce labelled `(label, case)` tuples across categories including time window, contraindications, DOAC handling, wake-up stroke, LVO imaging, severity spectrum, borderline values, missing data, demographics, and target recommendations — covering 123 decision engine cases, 60 triage cases, and 25 transfer cases.

Table 4.7 summarises the test coverage by category.

| Category | Files | Tests | Focus |
|:---------|:-----:|:-----:|:------|
| Unit — models | 1 | ~30 | Field constraints, validators, computed properties, enums |
| Unit — decision engine | 1 | ~35 | Pipeline steps, eligibility, benefit calculations, confidence |
| Unit — triage engine | 1 | ~38 | Scale evaluation, urgency, destination, degraded input |
| Unit — transfer engine | 1 | ~22 | Benefit decay, transfer decisions, SA scenarios |
| Unit — ICH model | 1 | ~57 | 3D U-Net, CT windowing, preprocessing, inference |
| Unit — repository | 1 | ~19 | JSON round-trips, CRUD, to_domain fidelity |
| Unit — other | 4 | ~20 | Auth, database, ML pipeline, synthetic case validation |
| Integration — API | 5 | ~100 | End-to-end workflows, HTTP status codes, response shapes |
| Clinical validation | 3 | ~54 | Guideline thresholds, DOAC pathways, wake-up stroke |
| **Total** | **18** | **354** | **87% line coverage** |

*Table 4.7: Test coverage by category, with file counts, approximate test counts, and focus areas.*

---

## 4.8 Continuous Integration and Code Quality

The project enforces code quality through two complementary mechanisms: pre-commit hooks that provide immediate developer feedback during local development, and a GitHub Actions CI pipeline that serves as the enforcement gate for all changes merged to the main branch.

### 4.8.1 CI Pipeline

The GitHub Actions workflow defines two jobs triggered on pushes to the `main` and `develop` branches and on pull requests targeting `main`. The **test** job runs on a matrix of Python 3.11 and 3.12, ensuring compatibility across the minimum supported version range. Development was conducted on Python 3.14, but CI targets 3.11 and 3.12 because these are the versions most likely available on deployment hardware; no Python 3.14-specific language features are used in the codebase. It installs the project with development dependencies, runs Ruff for linting, runs mypy for type checking, executes the full pytest suite with coverage reporting, and uploads coverage data to Codecov. The **lint** job runs independently on Python 3.11 and checks formatting with Black (`--check` mode, which fails on any unformatted file) and linting with Ruff. The two-job design allows formatting and linting failures to be detected quickly without waiting for the full test suite.

### 4.8.2 Pre-Commit Hooks

Pre-commit hooks are configured across three repositories. The `pre-commit-hooks` repository provides seven general-purpose checks: trailing whitespace removal, end-of-file fixing, YAML and JSON syntax validation, large file detection (threshold 1000 KB to prevent accidental commits of model weights or CT volumes), merge conflict marker detection, and private key detection. The Black hook enforces code formatting with a 100-character line length. The Ruff hook runs linting with automatic fixing enabled (`--fix`), applying safe corrections for import sorting, unused imports, and style violations before the commit is created.

### 4.8.3 Code Quality Tools

**Black** enforces consistent formatting with a 100-character line length and Python 3.11 target version. The 100-character limit, wider than the 79-character PEP 8 default, was chosen to accommodate the verbose field names common in clinical domain models (e.g., `favorable_perfusion_imaging`, `last_anticoagulant_dose_hours`) without excessive line wrapping.

**Ruff** is configured with eight rule categories: pycodestyle errors (`E`) and warnings (`W`), pyflakes (`F`), isort import sorting (`I`), flake8-bugbear (`B`), flake8-comprehensions (`C4`), pyupgrade (`UP`), and flake8-simplify (`SIM`). The `E501` line-length rule is disabled (delegated to Black), and `B008` (function calls in default arguments) is disabled to permit FastAPI's `Depends()` and `Query()` patterns.

**mypy** is configured in strict mode with `disallow_untyped_defs`, `warn_return_any`, and `warn_unused_ignores` enabled. The Pydantic mypy plugin is activated to support model field inference. Third-party ML libraries (MONAI, SimpleITK, pydicom, OpenCV, Albumentations) are excluded from import checking since they lack type stubs.

Table 4.8 summarises the code quality configuration.

| Tool | Purpose | Key Settings | Enforcement Point |
|:-----|:--------|:-------------|:------------------|
| Black | Code formatting | 100-char lines, Python 3.11 target | Pre-commit hook + CI lint job |
| Ruff | Linting (8 rule categories) | E, W, F, I, B, C4, UP, SIM; auto-fix enabled | Pre-commit hook + CI test job |
| mypy | Static type checking | Strict mode, Pydantic plugin, ML libs excluded | CI test job |
| Pre-commit | Local developer feedback | 7 general checks + Black + Ruff | Git pre-commit hook |
| GitHub Actions | CI enforcement | 2 jobs: test (matrix 3.11/3.12) + lint | Push to main/develop, PRs to main |

*Table 4.8: Code quality configuration with tools, key settings, and enforcement points. Pre-commit provides developer feedback; CI provides enforcement.*

---

## 4.9 Summary

This chapter has described the implementation of the stroke decision support system across eight areas: technology stack, data validation, decision algorithms, dual-language triage, API design, persistence, testing, and continuous integration.

In my implementation, several patterns recur throughout the system. **Boundary validation** through Pydantic v2 ensures that invalid clinical data is rejected before it reaches decision logic, with field constraints, field validators, and model validators operating at three levels of granularity. **Stateless engine design** ensures that each evaluation is independent and reproducible — no mutable state persists between calls, and all inputs are explicitly provided through the case object. **Utility maximisation** provides a principled framework for treatment selection, with benefit formulas grounded in published meta-analyses (Emberson et al., 2014; Goyal et al., 2016; Saver et al., 2016) and a conservative fallback when expected utility is insufficient to justify intervention risk. **Dual-language parity** between the Python and JavaScript triage engines enables offline operation in the progressive web application while maintaining algorithmic equivalence with the server-side implementation. **Repository isolation** decouples domain models from persistence concerns, with JSON column storage providing round-trip fidelity for complex nested structures through Pydantic's serialisation and validation capabilities. **Evidence-cited testing** organises clinical validation tests by clinical scenario with guideline references in test docstrings, ensuring that every decision pathway is traceable to its evidence basis.

The system currently comprises 354 tests achieving 87% line coverage, with clinical validation tests covering all guideline-critical pathways including DOAC handling, wake-up stroke, and extended-window EVT. The CI pipeline enforces formatting, linting, type checking, and test passage across two Python versions for every change.

Chapter 5 evaluates this implementation through ablation studies, sensitivity analysis, and triage-to-engine agreement measurement using a synthetic case set of 208 deterministic cases.
