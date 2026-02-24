# Chapter 3: System Design

This chapter describes the architecture and design of a three-mode stroke decision support system intended for the South African healthcare context. The system addresses the gaps identified in Chapter 2 — the absence of telestroke networks, near-zero thrombolysis rates, prolonged inter-hospital transfers, and intermittent connectivity in rural areas — through three complementary operating modes: a standard decision engine for tertiary hospitals, a prehospital triage engine for emergency medical services and primary health clinics, and a telestroke module for hub-and-spoke remote consultation.

The chapter proceeds as follows. Section 3.1 derives the system requirements from the literature review findings, and Section 3.2 presents the overall system architecture. Section 3.3 describes the domain models that underpin all three modes. Sections 3.4 through 3.6 detail the three decision engines (standard, prehospital triage, and inter-hospital transfer), and Section 3.7 describes the telestroke consultation workflow. The supporting infrastructure is covered in Sections 3.8 through 3.11: clinical configuration, machine learning integration, the progressive web application for offline triage, and data persistence with audit trail. Section 3.12 discusses risk mitigation, ethical considerations, and safety controls. Section 3.13 summarises the chapter and bridges to the implementation details in Chapter 4.

---

## 3.1 Requirements and Design Rationale

The literature review in Chapter 2 identified several structural barriers to effective stroke care in South Africa. Thrombolysis rates remain at effectively zero percent in published studies (Khalema, Goldstein and Lucas, 2018; Bryer and Wasserman, 2013). Approximately eighty percent of stroke patients present beyond the treatment window (Khalema, Goldstein and Lucas, 2018). No telestroke network exists in the country (Tunkl et al., 2025). Inter-hospital transfers by road ambulance range from thirty minutes in urban settings to over eight hours in remote rural areas (O'Meara, 2024). Connectivity is intermittent: while 99.5% of the population has 3G coverage, network reliability in rural areas is inconsistent and electricity supply is erratic (GSMA, 2024; DataReportal, 2025).

These findings motivated five core design requirements that I derived from the literature review. First, the system must support three distinct operating modes — standard hospital-based evaluation, prehospital triage, and telestroke consultation — each tailored to the personnel, equipment, and connectivity available at different tiers of the South African health system. Second, the prehospital triage mode must function fully offline, enabling use by emergency medical services and primary health clinic staff in areas without reliable connectivity. Third, all clinical thresholds must be evidence-based, externally configurable, and traceable to published guidelines, particularly the AHA/ASA 2019 and 2026 guidelines (AHA/ASA, 2019). Fourth, every engine must handle degraded inputs gracefully, producing useful output even when clinical data is incomplete — a common reality at South African district hospitals where laboratory services and advanced imaging may be unavailable. Fifth, the system must maintain a complete audit trail of all decisions, including specialist overrides, to support regulatory traceability and clinical governance.

Table 3.1 summarises the three operating modes, their intended contexts, input requirements, outputs, and connectivity assumptions.

| Mode | Context | Typical Users | Key Inputs | Key Outputs | Connectivity |
|:---|:---|:---|:---|:---|:---|
| Standard | Tertiary / academic hospital | Stroke physicians, registrars | Full clinical + labs + imaging + ML outputs | Treatment recommendation, eligibility, benefit estimates, clinical steps | Online |
| Prehospital Triage | EMS, PHC clinic, community | Paramedics, nurses, CHWs | FAST/RACE/LAMS scales, vitals, onset time | Urgency level, destination, LVO probability, pre-notification message | Offline-capable |
| Telestroke | District hospital + remote hub | Medical officers (spoke), neurologists (hub) | Clinical data + CT + AI analysis via session | Treatment recommendation + transfer decision + specialist override | Online required |

*Table 3.1: Three operating modes of the stroke decision support system, with context, inputs, outputs, and connectivity requirements.*

The requirements were formally documented in a Software Requirements Specification following IEC 62304 conventions, comprising 17 functional requirements and 10 non-functional requirements with full traceability to the codebase.

---

## 3.2 System Architecture Overview

The system follows a layered architecture with four principal layers: presentation, business logic, data, and configuration. This separation ensures that clinical decision logic remains independent of interface concerns, that the same engines can be invoked from multiple interfaces (REST API, web UI, progressive web application), and that clinical parameters can be updated without modifying application code.

The **presentation layer** comprises three interfaces. A REST API built with FastAPI exposes all system capabilities as JSON endpoints, including case management, decision evaluation, triage, telestroke session management, machine learning inference, and PDF report generation. A server-rendered web interface built with Jinja2 templates provides forms for case entry, decision review, and telestroke session management. A progressive web application serves the offline triage tool as a standalone mobile-first interface with its own client-side decision engine.

The **business logic layer** contains three decision engines. The `DecisionEngine` evaluates treatment eligibility and generates recommendations for the standard mode. The `TriageEngine` evaluates prehospital stroke scales and produces urgency and destination recommendations for the triage mode. The `TransferEngine` models time-dependent EVT benefit decay and generates inter-hospital transfer recommendations. These engines are stateless: each receives a case object as input and returns a result object as output, with no side effects.

The **data layer** uses SQLAlchemy ORM models mapped to a SQLite database. A repository pattern provides the interface between domain models (Pydantic) and persistence models (SQLAlchemy), with bidirectional mapping via `to_domain()` and `from_domain()` methods. Five ORM models persist cases, decisions, telestroke sessions, triage cases, and triage results.

The **configuration layer** externalises all clinical thresholds into a YAML file (`clinical_parameters.yaml`) where every entry carries a mandatory evidence citation, an AHA/ASA evidence classification level, and optional clinical notes. This design ensures that guideline updates — such as the 2026 AHA/ASA expansion of ASPECTS thresholds from 6 to 3 for EVT eligibility — can be applied by modifying configuration rather than code.

The technology stack comprises Python 3.14, FastAPI for the API framework, Pydantic v2 for data validation, SQLAlchemy 2.0 for persistence, SQLite for the database, PyTorch for optional machine learning inference, Jinja2 for server-rendered templates, and vanilla JavaScript for the client-side triage engine and progressive web application. The codebase is organised into six packages: `core/` (domain models and configuration), `decision/` (three engines), `api/` (routes, schemas, dependencies), `db/` (ORM models and repositories), `ml/` (LVO and ICH inference), and `ui/` (templates and static assets).

---

## 3.3 Domain Models

The domain model layer defines the data structures that flow between system components. All models use Pydantic v2 for validation and serialization, with clinical parameters constrained to evidence-based ranges.

The **standard mode** centres on two principal models. `StrokeCase` represents a complete stroke case with over thirty validated fields spanning timing (symptom onset, last known well, onset unknown, wake-up stroke, perfusion imaging status), clinical assessment (NIHSS 0–42, ASPECTS 0–10, pre-stroke mRS 0–5), vitals and laboratory values (blood pressure, INR, platelet count, glucose), medical history (anticoagulation, DOAC-specific fields, surgery, ICH history), demographics (age, weight), logistics (centre type, transfer time), and machine learning outputs (LVO probability, ICH detection). A model validator enforces temporal consistency. `DecisionResult` captures the complete engine output: treatment recommendation (an enum of `tpa_only`, `evt_only`, `bridging`, `conservative`, or `defer`), confidence score and level, uncertainty factors, per-criterion eligibility results for tPA and EVT, benefit estimates, ordered clinical steps, warnings, missing data identifiers, referenced guidelines, and a human-readable explanation.

Supporting models include `Criterion` (a single eligibility criterion with met/required flags, observed value, threshold, reason, and guideline reference), `EligibilityResult` (aggregated eligibility for a treatment type), `ClinicalStep` (an ordered workflow step with category and urgency), and `BenefitEstimate` (expected utility, probability of good outcome, SICH probability, time penalty, and confidence interval).

The **triage mode** uses `TriageCase`, a simplified input model for prehospital settings. It captures demographics, timing, three assessment scales (`FASTAssessment`, `RACEAssessment`, `LAMSAssessment`), basic vitals, simplified medical history (a single "on blood thinners" question), and location context including GPS coordinates, South African province, facility tier, and estimated transfer time. The `RACEAssessment` model validates five components (facial palsy, arm motor, leg motor, gaze deviation, aphasia/agnosia) with a maximum total of 9. The `LAMSAssessment` validates three components (facial droop, arm drift, grip strength) with a maximum of 5. Both expose computed properties for total score and components assessed, and support partial scores for degraded-input evaluation. `TriageResult` captures the triage engine output: stroke and LVO suspected, LVO probability, urgency level, recommended destination, thrombolytic recommendation, scale used, treatment window status, confidence, warnings, missing data, immediate actions, and a pre-notification message.

The **telestroke mode** adds `TelestrokeSession`, which models the consultation lifecycle through six states: `INITIATED`, `CONNECTED`, `ASSESSING`, `DECISION_MADE`, `COMPLETED`, and `ABANDONED`. The session captures spoke and hub facility information, clinical data (NIHSS, CT status, AI results), the engine's recommendation, the specialist's recommendation (which may differ), an override rationale field mandatory when the specialist disagrees, treatment actions taken, and session duration. A `was_overridden` computed property supports audit trail analysis. `TransferDecision` captures the transfer engine output: recommendation (transfer for EVT, treat and transfer, treat in place, or not indicated), rationale, EVT benefit at origin versus after transfer, benefit reduction percentage, and a pre-transfer checklist.

Enum types enforce controlled vocabularies throughout the system: `StrokeSeverity` (minor through severe, mapped to NIHSS ranges), `CenterType` (primary, thrombectomy-capable, comprehensive), `FacilityTier` (PHC, district, regional, tertiary — matching the South African four-tier public health system), `TreatmentRecommendation`, `TriageUrgency`, `TelestrokeSessionStatus`, and `TransferRecommendation`.

---

## 3.4 Standard Decision Engine

The standard decision engine is the most comprehensive of the three engines, designed for use in tertiary and academic hospitals where full clinical data, laboratory results, and imaging are available. It accepts a `StrokeCase` as input and produces a `DecisionResult` containing a treatment recommendation, eligibility assessments, benefit estimates, clinical workflow steps, and uncertainty quantification. The engine follows a ten-step evaluation pipeline executed sequentially for each case.

**Step 1: Absolute contraindication check.** The engine first checks for intracranial haemorrhage. If ICH is detected, the engine immediately returns a conservative management recommendation with high confidence, as haemorrhage is an absolute contraindication to all reperfusion therapy. This early-exit design prevents any subsequent eligibility logic from generating an inappropriate thrombolysis or thrombectomy recommendation for a haemorrhagic stroke.

**Step 2: Eligibility evaluation.** The engine evaluates eligibility for two reperfusion therapies in parallel: intravenous thrombolysis (tPA) and endovascular thrombectomy (EVT). Each evaluation produces an `EligibilityResult` containing a list of individually assessed `Criterion` objects, each recording whether the criterion was met, whether it is required (absolute) or advisory (relative), the observed value and threshold, the reason for failure if unmet, any action required, and the guideline reference.

For tPA eligibility, the engine evaluates the following criteria. The **time window** requires onset within 4.5 hours (ECASS III; AHA/ASA 2019). Wake-up stroke and unknown onset cases are excluded. **Blood pressure** must be below 185/110 mmHg (AHA/ASA 2019, Table 6). **Coagulation status** is assessed through INR (≤ 1.7 for warfarin patients) and a dedicated DOAC pathway. The DOAC pathway evaluates four agents (apixaban, rivaroxaban, dabigatran, edoxaban) through a three-branch decision: tPA is permitted if a reversal agent has been administered, if the DOAC level is confirmed subtherapeutic, or if the last dose was more than 48 hours ago with normal renal function (Seiffge et al., 2017). **Platelet count** must be at least 100 × 10⁹/L. **Glucose** is evaluated against a minimum of 2.8 mmol/L (hypoglycaemia may mimic stroke) and maximum of 22.2 mmol/L. **Recent major surgery** within 14 days and **ICH history** are absolute contraindications.

For EVT eligibility, the engine evaluates five criteria. **Large vessel occlusion** must be present, assessed from a binary detection flag, an LVO probability threshold of 0.5, or flagged as requiring CTA if neither is available. **ASPECTS** must meet a minimum threshold (6 per HERMES; the 2026 guidelines lower this to 3). The **time window** has two tiers: standard (≤ 6 hours) and extended (6–24 hours with favourable perfusion imaging; Nogueira et al., 2018; Albers et al., 2018). **NIHSS** of at least 6 is a relative criterion. **Pre-stroke mRS** of 0–2 is likewise relative, with pre-existing disability reducing expected benefit.

Overall eligibility for each treatment is determined by the conjunction of all required (absolute) criteria. If all required criteria are met, the patient is eligible; any single unmet required criterion renders the patient ineligible for that treatment.

**Step 3: Benefit calculation.** For each eligible treatment, the engine calculates expected utility using a number-needed-to-treat-based model. The tPA calculation starts from a base good-outcome probability of 0.35, applies exponential time decay (half-life 90 minutes; Emberson et al., 2014), and subtracts a SICH penalty (base rate 6.2%, increased 1.5× for patients over 80). The EVT calculation starts from 0.46 (HERMES: 46% vs 27% functional independence), scales by LVO probability, applies a time penalty of ~1% per minute (Saver et al., 2016), and reduces benefit by 30% when ASPECTS falls below 6. Bridging benefit is modelled as a 5% uplift over EVT alone, with combined SICH risk.

**Step 4: Recommendation selection.** The engine selects the treatment with the highest expected utility. If both tPA and EVT are eligible, bridging therapy is also evaluated. If the highest utility falls below 0.1, the engine recommends conservative management, as the expected benefit does not justify the risks of intervention. The recommendation hierarchy is: EVT or bridging (highest utility) > tPA only > conservative > defer.

**Steps 5–7: Uncertainty quantification.** The engine identifies missing critical data (onset time, NIHSS, ASPECTS, LVO status, INR for anticoagulated patients, perfusion imaging for extended-window candidates) and borderline criteria (values within 10% of thresholds, such as SBP 175–184, time 240–270 minutes, INR 1.5–1.7). A composite confidence score starts from 0.70, increases with data completeness (+0.05 per critical field), decreases with missing data (−0.05 per item, capped at 0.25) and borderline values (−0.04 per factor, capped at 0.15). Confidence maps to high (≥ 0.8), medium (0.5–0.8), or low (< 0.5).

**Steps 8–10: Clinical output generation.** The engine generates ordered clinical workflow steps appropriate to the recommendation, checks time criticality (flagging cases beyond 3 hours from onset), and produces a human-readable explanation with key factors.

Table 3.2 summarises the key eligibility thresholds implemented in the engine.

| Criterion | Threshold | Treatment | Source | Evidence Level |
|:---|:---|:---|:---|:---|
| Time from onset | ≤ 4.5 hours | tPA | ECASS III; AHA/ASA 2019 | Class I, Level B-R |
| Systolic BP | < 185 mmHg | tPA | AHA/ASA 2019, Table 6 | Class I, Level B-NR |
| Diastolic BP | < 110 mmHg | tPA | AHA/ASA 2019, Table 6 | Class I, Level B-NR |
| INR (on warfarin) | ≤ 1.7 | tPA | AHA/ASA 2019, Table 6 | Class III, Level C-EO |
| DOAC last dose | > 48 hours | tPA | AHA/ASA 2019; Seiffge et al., 2017 | Class IIb, Level C-LD |
| Platelet count | ≥ 100 × 10⁹/L | tPA | AHA/ASA 2019 | Class III, Level C-EO |
| Glucose minimum | ≥ 2.8 mmol/L | tPA | AHA/ASA 2019 | Class III, Level C-EO |
| EVT time window (standard) | ≤ 6 hours | EVT | MR CLEAN; HERMES | Class I, Level A |
| EVT time window (extended) | 6–24 hours + perfusion | EVT | DAWN; DEFUSE 3 | Class I, Level A |
| ASPECTS minimum | ≥ 6 (HERMES) / ≥ 3 (2026) | EVT | HERMES; AHA/ASA 2026 | Class I, Level A |
| NIHSS minimum | ≥ 6 | EVT | HERMES | Class IIa, Level B-R |

*Table 3.2: Key eligibility thresholds in the standard decision engine, with evidence sources and classification levels.*

---

## 3.5 Prehospital Triage Engine

The prehospital triage engine addresses a different operational context from the standard engine. It is designed for use by emergency medical services personnel, primary health clinic nurses, and community health workers who lack access to laboratory results, advanced imaging, or specialist consultation. The engine accepts a `TriageCase` — which may contain as little as a single stroke scale assessment and an onset time — and produces a `TriageResult` with urgency classification, destination recommendation, LVO probability estimate, and immediate clinical actions.

### 3.5.1 Scale Evaluation and Priority

The engine supports three prehospital stroke assessment scales, applied in a priority order determined by their diagnostic accuracy for large vessel occlusion.

The **Rapid Arterial oCclusion Evaluation (RACE)** scale is the preferred instrument, with an AUROC of 0.83 for anterior-circulation LVO (Perez de la Ossa et al., 2014; Duvekot et al., 2021). It assesses five neurological domains — facial palsy, arm motor function, leg motor function, gaze deviation, and aphasia/agnosia — producing a score from 0 to 9. LVO is suspected at a cutoff of 5 or above (sensitivity 0.85, specificity 0.68, negative predictive value 0.94).

The **Los Angeles Motor Scale (LAMS)** is the secondary instrument, with an AUROC of 0.79 (Nazliel et al., 2008; Duvekot et al., 2021). It assesses three motor domains — facial droop, arm drift, and grip strength — producing a score from 0 to 5. LVO is suspected at a cutoff of 4 or above (sensitivity 0.65–0.81, specificity 0.83–0.89).

The **Face Arm Speech Time (FAST)** assessment serves as a screening tool only. It has high sensitivity for any stroke but poor specificity for LVO, and is therefore used to determine whether stroke is suspected but not to guide destination routing.

The scale priority logic selects the most informative available scale: if a complete RACE score is available, it is used; otherwise LAMS is used if complete; otherwise FAST is used if any component was assessed. If no scale data is available, the engine flags this as missing data and reduces confidence accordingly.

### 3.5.2 LVO Probability Estimation

Rather than applying a binary cutoff, the engine maps each scale score to a continuous LVO probability using empirical probability curves derived from validation studies. For RACE, the mapping is: scores 0–2 yield probability 0.05, scores 3–4 yield 0.20, scores 5–6 yield 0.55, and scores 7–9 yield 0.80. For LAMS: scores 0–1 yield 0.05, scores 2–3 yield 0.25, and scores 4–5 yield 0.70. A FAST-positive result yields a fixed LVO probability of 0.15, reflecting the scale's low LVO discrimination. This continuous probability representation provides more clinical information than a binary classification and supports downstream decision-making about destination selection.

Table 3.3 summarises the characteristics of the three prehospital scales.

| Characteristic | RACE | LAMS | FAST |
|:---|:---|:---|:---|
| Score range | 0–9 | 0–5 | Binary (positive/negative) |
| Components | 5 (facial, arm, leg, gaze, aphasia) | 3 (facial, arm drift, grip) | 3 (face, arm, speech) |
| AUROC for LVO | 0.81 | 0.80 | Not validated for LVO |
| LVO cutoff | ≥ 5 | ≥ 4 | N/A |
| Sensitivity at cutoff | 0.85 | 0.65–0.81 | N/A |
| Specificity at cutoff | 0.68 | 0.83–0.89 | N/A |
| Primary use | LVO detection and routing | LVO detection and routing | Stroke screening only |
| Validation context | European, urban EMS | North American, hospital | Population-level campaigns |

*Table 3.3: Comparison of prehospital stroke assessment scales supported by the triage engine.*

### 3.5.3 Urgency Determination and Destination Routing

The engine determines urgency based on the combination of stroke suspicion, LVO suspicion, and treatment window status. Four urgency levels are defined: **emergent** (LVO suspected and within or possibly within the treatment window — requires immediate transfer to an EVT-capable centre), **urgent** (stroke suspected and within the treatment window, or LVO suspected with unknown window — requires urgent transfer to the nearest stroke centre), **routine** (stroke suspected but outside the treatment window — standard referral pathway), and **observe** (no stroke suspected — monitor at current facility).

Destination routing depends on urgency and estimated transfer time. For emergent cases, the engine recommends direct transport to an EVT-capable centre if the transfer time is 180 minutes or less; if the EVT centre is too distant, it recommends the nearest stroke centre for thrombolysis. This threshold reflects the HERMES finding that EVT benefit diminishes substantially beyond three hours of additional delay (Saver et al., 2016). For urgent cases, the nearest stroke centre with CT and thrombolysis capability is recommended. For routine cases, the nearest hospital with CT capability is sufficient.

### 3.5.4 Degraded Input Handling and Pre-Notification

A critical design feature of the triage engine is its ability to operate with incomplete data. The engine functions with any single scale assessment plus an onset time. When the onset time is unknown (wake-up stroke or unwitnessed), the engine adjusts urgency upward (treating window status as unknown rather than expired) and generates a warning that advanced imaging will be needed to determine eligibility. When vital signs are missing, the engine proceeds without blood pressure-based guidance but flags the gap. When no scale data is available at all, the engine reduces confidence substantially (by 0.40) and recommends clinical judgement.

The engine generates a structured pre-notification message for the receiving hospital, formatted as a single text string suitable for radio or telephone communication. The message includes the patient's age and sex, whether LVO or stroke is suspected, the scale used and score, time since onset, blood pressure, anticoagulation status, and estimated time of arrival.

### 3.5.5 Dual Implementation

The triage engine exists in two identical implementations: a Python server-side version and a JavaScript client-side version. Both implementations use the same configuration values, the same LVO probability curves, the same urgency determination logic, and the same confidence calculation. This dual implementation enables the progressive web application to evaluate triage cases entirely offline using the JavaScript engine, while the server-side Python engine processes cases during online evaluation and batch synchronisation. The requirement for logic parity between the two implementations was a deliberate design decision: any modification to the Python triage engine must be mirrored in the JavaScript version to ensure that offline and online evaluations produce identical results for the same input.

---

## 3.6 Transfer Decision Engine

The transfer decision engine addresses a problem that is particularly acute in South Africa: determining whether a patient at a district or regional hospital should be transferred to a distant EVT-capable tertiary centre, given that the transfer itself consumes time during which the benefit of thrombectomy is decaying. The engine uses a time-dependent benefit decay model calibrated to the HERMES meta-analysis (Goyal et al., 2016; Saver et al., 2016) and parameterised for realistic South African transport durations (Holodinsky et al., 2018).

### 3.6.1 EVT Benefit Decay Model

The core of the transfer engine is an exponential decay function that models the expected utility of EVT as a function of time from symptom onset. The baseline benefit at time zero is set at 0.38, derived from the HERMES meta-analysis (NNT 2.6 corresponds to approximately 38% absolute benefit). The decay rate is 0.005 per minute, producing an approximately 1% reduction in relative benefit per minute of delay. The function is:

> benefit(t) = 0.38 × exp(−0.005 × t)

where *t* is the time from symptom onset in minutes. This produces a benefit curve that diminishes from 0.38 at onset to approximately 0.10 at 270 minutes and approaches zero beyond 440 minutes — consistent with the HERMES finding that EVT benefit persists up to approximately 7.3 hours.

### 3.6.2 Transfer Recommendation Logic

The engine calculates four time components: the current time since onset, the door-in-door-out (DIDO) overhead at the spoke facility (default 60 minutes, per Holodinsky et al., 2018), the estimated transport duration, and a door-to-puncture time at the receiving centre (45 minutes). The total onset-to-puncture time if transferred is the sum of these components.

The engine then compares EVT benefit at the current time (as if EVT were available immediately) with EVT benefit at the estimated onset-to-puncture time after transfer. The transfer recommendation follows three decision paths. If the post-transfer benefit exceeds the minimum threshold (default 0.10), transfer is recommended with the rationale "treat and transfer" — administer thrombolysis at the spoke and transfer for EVT. If the patient is already at an EVT-capable facility, the recommendation is "treat in place." If the post-transfer benefit falls below the threshold — or if the estimated onset-to-puncture time exceeds the 24-hour extended EVT window — transfer is not indicated, and the engine recommends treating at the current facility.

### 3.6.3 South African Transfer Context

The engine is parameterised for the South African context, where transfer times vary dramatically: urban-to-tertiary transfers may take 30 minutes, peri-urban 90 minutes, rural 240 minutes, and remote areas 480 minutes or more. The maximum useful transfer time is set at 180 minutes, beyond which EVT benefit is typically marginal. Transfers exceeding this threshold generate a warning but are not automatically excluded, allowing clinical judgement to override in cases where benefit may still be meaningful.

Table 3.4 illustrates how the transfer recommendation varies with time since onset and estimated transfer duration.

| Time Since Onset | Transfer 30 min | Transfer 90 min | Transfer 180 min | Transfer 300 min |
|:---|:---|:---|:---|:---|
| 60 min (1 h) | Treat and transfer | Treat and transfer | Not indicated | Not indicated |
| 120 min (2 h) | Treat and transfer | Not indicated | Not indicated | Not indicated |
| 180 min (3 h) | Not indicated | Not indicated | Not indicated | Not indicated |
| 360 min (6 h) | Not indicated | Not indicated | Not indicated | Not indicated |

*Table 3.4: Transfer decision matrix showing how the recommendation changes with onset time and transfer duration. Total onset-to-puncture time is calculated as: time since onset + DIDO overhead (60 min) + transfer duration + door-to-puncture at receiving centre (45 min). "Not indicated" results from post-transfer EVT benefit falling below the 0.10 utility threshold. For example, at 60 minutes post-onset with a 90-minute transfer, total onset-to-puncture is 255 minutes, yielding a post-transfer benefit of 0.106 — marginally above the threshold.*

### 3.6.4 Pre-Transfer Checklist

When transfer is recommended, the engine generates a structured pre-transfer checklist covering: confirming receiving facility acceptance, administering thrombolysis if eligible (tenecteplase 0.25 mg/kg IV bolus preferred for its single-bolus advantage in drip-and-ship settings), securing IV access, documenting NIHSS, transmitting CT images, preparing transfer documentation, maintaining NPO status, monitoring blood pressure, ensuring airway management equipment, and pre-notifying the receiving facility. For anticoagulated patients, documentation of anticoagulation status and last dose time is inserted into the checklist.

---

## 3.7 Telestroke Workflow

The telestroke module implements a hub-and-spoke consultation model in which a clinician at a spoke facility (district or regional hospital) initiates a remote consultation with a neurologist at a hub facility (tertiary academic centre). No telestroke network currently exists in South Africa (Tunkl et al., 2025). The module demonstrates how such a network could integrate with algorithmic decision support.

### 3.7.1 Session Lifecycle

A telestroke session progresses through a defined lifecycle of six states. In the **INITIATED** state, a spoke clinician creates a session linked to a stroke case, providing facility information, clinician identity, and whether CT imaging is available and transmitted. The session transitions to **CONNECTED** when the hub specialist joins, recording the specialist's identity and the connection timestamp. During the **ASSESSING** state, clinical data is updated iteratively — the NIHSS may be performed jointly via video, CT results may be shared, and AI analysis results (ICH detection probability, volume, confidence) may become available. At any point during assessment, the decision engine can be invoked to generate an automated recommendation. The session transitions to **DECISION_MADE** when the specialist submits their treatment recommendation. The session is formally closed as **COMPLETED** (recording session duration) or marked as **ABANDONED** if connectivity is lost or the patient is transferred elsewhere before a decision is reached.

### 3.7.2 API Endpoints

The telestroke workflow is implemented through ten API endpoints that enforce the lifecycle state machine. State transitions are validated: a specialist cannot connect to an already-completed session, clinical data cannot be updated after a decision has been made, and a session cannot be completed twice. The endpoints are: create session, retrieve session, list sessions (with status filtering and pagination), connect specialist, update clinical data, run decision engine, submit specialist decision, evaluate transfer, complete session, and abandon session. All mutations are logged with timestamps for audit trail compliance.

### 3.7.3 Engine Integration and Specialist Override

The telestroke module integrates both the standard decision engine and the transfer engine. When invoked, the decision engine constructs a `StrokeCase` from the session's clinical data and generates a treatment recommendation with confidence. The transfer engine can then evaluate whether inter-hospital transfer for EVT is beneficial, given the spoke facility's tier and estimated transport duration to the nearest EVT-capable centre.

A central design principle is that the specialist always has the final say. The specialist's recommendation may agree with or override the engine's recommendation. When the specialist disagrees with the engine, a rationale field becomes mandatory — the API enforces this with a 422 validation error if an override is submitted without a rationale. Override events are logged at the warning level for audit trail visibility, including both the engine's recommendation and the specialist's recommendation with rationale. The `was_overridden` property on the session model enables systematic analysis of agreement and disagreement patterns, as explored in the evaluation (Chapter 5).

### 3.7.4 Thrombolytic Selection

Following the 2026 AHA/ASA guideline endorsement of tenecteplase alongside alteplase for IV thrombolysis, the telestroke module defaults to tenecteplase (0.25 mg/kg IV bolus, maximum 25 mg) as the recommended thrombolytic at spoke sites. The single-bolus administration of tenecteplase is particularly advantageous in resource-constrained and drip-and-ship settings, where the 60-minute infusion protocol required for alteplase (0.9 mg/kg) may be difficult to manage during patient transfer (AHA/ASA, 2026; Menon et al., 2023). The system records which thrombolytic agent was administered and whether thrombolysis was given, supporting audit of treatment patterns.

---

## 3.8 Clinical Configuration

All clinical thresholds, scale parameters, and transfer logic constants are externalised into a YAML configuration file (`clinical_parameters.yaml`). This design separates clinical knowledge from application code, enabling guideline updates without code modification, version-controlled tracking of threshold changes, and regulatory traceability from each threshold to its evidence source.

### 3.8.1 Configuration Structure

The configuration file is organised into four sections corresponding to the major clinical domains. The **tPA eligibility** section defines time window, blood pressure limits, INR maximum, platelet minimum, glucose range, DOAC-specific parameters (safe hours, agent types, reversal agents), and surgery contraindication period. The **EVT eligibility** section defines standard and extended time windows, ASPECTS minimum, and NIHSS minimum. The **triage scales** section defines RACE and LAMS cutoffs, maximum scores, LVO probability curves, and FAST stroke probability. The **transfer logic** section defines EVT benefit decay rate, maximum useful transfer time, minimum benefit threshold for transfer, DIDO overhead, and South African transfer time estimates by route category.

### 3.8.2 Mandatory Evidence Fields

Every threshold entry in the configuration file carries three mandatory fields beyond the value itself: a `source` field citing the originating trial or guideline (e.g., "ECASS III Trial (Hacke et al. NEJM 2008); AHA/ASA 2019 Guidelines"), an `evidence_level` field using the AHA/ASA classification system (e.g., "Class I, Level B-R"), and a `notes` field providing clinical context (e.g., "Extended from 3h based on ECASS III"). This structure was adopted to satisfy the traceability requirements of IEC 62304 and to ensure that any future guideline update is accompanied by an explicit evidence citation.

### 3.8.3 2026 Guideline Updates

The configuration includes a dedicated section documenting the 2026 AHA/ASA guideline updates. The engine's decision logic currently uses the HERMES-derived ASPECTS threshold of 6 for EVT eligibility (Section 3.4), while the 2026 expansion to ASPECTS 3 is documented in the configuration for future integration. Tenecteplase is referenced as the preferred thrombolytic in the pre-transfer checklist (Section 3.7.4), reflecting the 2026 endorsement. Other 2026 updates are documented in the configuration for reference but are not yet implemented in the decision logic: ASPECTS 3–5 eligibility in the standard 6-hour window, ASPECTS 3–5 in the 6–24-hour extended window with imaging selection, basilar artery EVT within 24 hours for NIHSS ≥ 10, and extended thrombolysis to 4.5–9 hours with DWI-FLAIR mismatch. These updates require additional imaging data inputs and clinical validation before integration.

Table 3.5 shows representative entries from the clinical configuration.

| Parameter | Value | Source | Evidence Level |
|:---|:---|:---|:---|
| tPA time window | 4.5 hours | ECASS III (Hacke et al., 2008); AHA/ASA 2019 | Class I, Level B-R |
| SICH base rate | 6.2% | NINDS 1995; SITS-MOST (Wahlgren et al., 2007) | — |
| EVT benefit decay | 0.005/min | Saver et al., 2016 (HERMES) | Class I, Level A |
| RACE LVO cutoff | ≥ 5 | Perez de la Ossa et al., 2014; Duvekot et al., 2021 | Class IIa, Level B-R |
| DIDO overhead | 60 min | Holodinsky et al., 2018; Wang et al., 2025 | — |
| Tenecteplase dose | 0.25 mg/kg bolus | AHA/ASA 2026; AcT (Menon et al., 2023) | — |

*Table 3.5: Representative entries from the clinical configuration file, showing the mandatory source and evidence level fields.*

---

## 3.9 Machine Learning Integration

The system integrates two neural network architectures for CT-based stroke imaging analysis: an LVO detector for identifying large vessel occlusion from CT angiography and an ICH detector for identifying intracranial haemorrhage from non-contrast CT. Both models follow an inference-only design: no training code is included in the system, and all outputs are advisory — they inform the decision engine's reasoning but never override clinical criteria.

### 3.9.1 LVO Detection

The LVO detector uses a residual network backbone (He et al., 2016) in two variants: a ResNet-18 (small, 11 million parameters) and a ResNet-50 (large, 25 million parameters), both initialised from ImageNet pre-trained weights. The backbone's final fully connected layer is replaced with a custom classification head consisting of dropout, a linear projection from the backbone's feature dimension (512 for ResNet-18, 2048 for ResNet-50) to 256, ReLU activation, a second dropout layer, a linear projection from 256 to 1, and a sigmoid activation producing a probability in [0, 1]. Input is a single 2D image (or CT slice) resized and normalised to 3 × 224 × 224 pixels. The output is an `LVOPrediction` dataclass containing the probability, a binary detection flag based on a configurable threshold (default 0.5), model confidence (scaled distance from 0.5), model version identifier, and a derived risk level (low below 0.3, medium 0.3–0.7, high above 0.7). The inference service manages model loading, preprocessing, and prediction, and is accessed as a singleton via a factory function. A demo mode generates synthetic predictions when no trained weights are available, enabling end-to-end testing of the integration pipeline.

### 3.9.2 ICH Detection

The ICH detector uses a 3D U-Net encoder architecture inspired by DeepBleed (Sharrock et al., 2020), which achieved a Dice similarity coefficient of 0.84 on non-contrast CT haemorrhage segmentation. The architecture comprises a configurable number of encoder levels (default 4), each consisting of a `ConvBlock3D` (two successive 3 × 3 × 3 convolutions with batch normalisation and ReLU), followed by 3D max pooling for spatial downsampling. The bottleneck features are processed by two output heads: a classification head (global average pooling → flatten → dropout → linear → ReLU → dropout → linear → sigmoid) that produces an ICH probability, and a volume estimation head (global average pooling → flatten → linear → ReLU → linear → ReLU) that produces an estimated haemorrhage volume in millilitres. Input is a 3D volume tensor of shape (batch, channels, depth, height, width), with default dimensions of 32 × 128 × 128 voxels.

CT preprocessing employs a multi-window technique (Kuo et al., 2019) in which the raw Hounsfield unit volume is windowed three times — brain window (centre 40, width 80), subdural window (centre 75, width 215), and blood window (centre 32, width 8) — and the three normalised volumes are stacked as input channels. This provides the model with three tissue-contrast views simultaneously. The preprocessing pipeline supports NIfTI and DICOM input formats, with automatic voxel spacing resampling and centre-based crop-or-pad to the target dimensions.

The output is an `ICHPrediction` dataclass containing the probability, binary detection, confidence, estimated volume, risk level (four tiers: low below 0.2, medium 0.2–0.5, high 0.5–0.8, critical above 0.8), ICH subtype (when classifiable), model version, and clinical severity classification based on the Hemphill ICH Score volume thresholds (small below 10 mL, moderate 10–30 mL, large 30–60 mL, massive above 60 mL).

The system implements a dual-model design for ICH detection, with two complementary approaches that address different aspects of haemorrhage analysis. The first model is the 3D U-Net encoder described above, which performs volumetric segmentation and volume estimation across the full CT stack. The second model is a 2D ResNet-50 classifier trained on the RSNA 2019 Intracranial Hemorrhage Detection dataset and validated on the CQ500 dataset, which performs slice-level ICH classification using the same transfer learning approach as the LVO detector. ResNet-50 was selected for its proven performance on medical imaging tasks (Ker et al., 2018), computational tractability on single-GPU systems, and direct comparability with published RSNA 2019 baselines (Islam & Haque, 2020; Li et al., 2021). When trained weights are available for both models, the system provides both slice-level ICH probability (from the 2D ResNet-50) and volumetric segmentation with volume estimation (from the 3D U-Net). When weights are unavailable, both models fall back to demo mode with synthetic predictions, maintaining backwards compatibility with the inference pipeline. This dual-model architecture enables the system to leverage different representational strengths: the 2D model benefits from large-scale supervised training on diverse data (25,000+ CT scans in RSNA 2019), while the 3D model captures spatial relationships across the axial dimension for precise volume quantification.

### 3.9.3 Graceful Degradation and Limitations

Both ML components are strictly optional. If model weights are not available, the system operates entirely on clinical data: LVO status is determined from CTA reports or clinical suspicion, and ICH status is determined from CT reports. The decision engine does not require ML outputs to produce a recommendation. When ML outputs are provided, they are incorporated as additional evidence alongside clinical data but do not override eligibility criteria.

Neither model has been validated on South African patient populations, and this limitation is documented in the model card, flagged in all API responses, and noted in every clinical disclaimer. The models are included to demonstrate the architectural integration pattern for AI-assisted imaging analysis and to support future validation studies with local data.

---

## 3.10 Progressive Web Application

The progressive web application (PWA) provides the offline-capable interface for the prehospital triage mode, designed for the device landscape identified in Chapter 2: mid-range Android smartphones (Samsung A-series, 2–4 GB RAM) with 3G baseline connectivity (DataReportal, 2025). The PWA functions completely offline after an initial load, stores case data locally, and synchronises when connectivity returns.

### 3.10.1 Service Worker

The service worker implements a dual caching strategy. For the app shell (HTML, CSS, JavaScript), a **cache-first** strategy serves from local cache and updates in the background via stale-while-revalidate. For API requests, a **network-first** strategy attempts the network and falls back to cached responses. POST triage evaluations are not intercepted because they are handled entirely by the client-side JavaScript engine.

The app shell comprises four files pre-cached on installation: the triage page, the JavaScript triage engine, the IndexedDB wrapper, and the application controller (~2–3 MB total). Each triage case generates approximately 5–10 KB of data, enabling storage of thousands of cases within typical device storage limits. On activation, the service worker claims all clients immediately and deletes stale caches from previous versions. An offline fallback page is served when a resource is neither cached nor reachable.

### 3.10.2 Client-Side Triage Engine

The JavaScript triage engine is a complete port of the Python `TriageEngine`, implemented as an immediately-invoked function expression (IIFE) module. It mirrors the Python implementation exactly: the same configuration values (RACE cutoff 5, LAMS cutoff 4, LVO probability curves), the same scale priority logic (RACE > LAMS > FAST), the same urgency determination, destination routing, confidence calculation (base 0.80 with penalties for missing data and inferior scales), and pre-notification format. The engine operates with zero network dependency. A version string in every evaluation result enables auditing of which engine version produced a given recommendation.

### 3.10.3 IndexedDB Storage

Offline case data is stored in IndexedDB, a transactional client-side database that persists across browser sessions and survives application restarts and power loss. The database (`StrokeTriageDB`, version 1) contains three object stores.

Table 3.6 describes the IndexedDB schema.

| Object Store | Key | Indexed Fields | Purpose |
|:---|:---|:---|:---|
| `triageCases` | `case_id` (string, UUID) | `synced` (boolean), `created_at` (ISO timestamp) | Stores complete triage case input data with sync status |
| `triageResults` | `case_id` (string, UUID) | `synced` (boolean) | Stores triage evaluation results keyed to their case |
| `syncQueue` | `id` (auto-increment integer) | `created_at` (ISO timestamp) | Queues cases pending upload; entries removed after successful sync |

*Table 3.6: IndexedDB schema for offline triage case storage. Each store supports full CRUD operations via the TriageDB wrapper module.*

Each triage case is saved with a UUID (generated via `crypto.randomUUID()`), a sync flag (initially false), a creation timestamp, and a flag indicating whether the case was created offline. Results are stored separately, keyed by the same case ID. When a case is evaluated offline, both the case and the result are saved to their respective stores, and an entry is added to the sync queue.

### 3.10.4 Background Synchronisation

When connectivity returns, the Background Sync API triggers a batch upload. The sync handler reads all `syncQueue` entries, constructs a batch payload, and POSTs it to `/api/v1/triage/sync` (accepting up to 50 cases per request). The server re-evaluates each case, persists both case and result, and returns per-case sync status. Successfully synced entries are removed from the queue and marked accordingly. If the batch endpoint fails, the handler falls back to individual POST requests to `/api/v1/triage/evaluate?persist=true`, ensuring eventual consistency. After sync completion, the service worker notifies open clients via `postMessage`, enabling the UI to update sync status indicators.

---

## 3.11 Data Persistence and Audit Trail

All system interactions — standard engine decisions, triage evaluations, and telestroke sessions — are persisted to a SQLite database via SQLAlchemy ORM models. The persistence layer follows the repository pattern, which decouples the domain model layer (Pydantic) from the storage layer (SQLAlchemy) through explicit mapping functions.

### 3.11.1 ORM Models

Five ORM models correspond to the five principal domain objects. `CaseORM` stores the full `StrokeCase` input data, including all timing, clinical, laboratory, imaging, and ML fields. `DecisionORM` stores the `DecisionResult` output, including the treatment recommendation, confidence level, uncertainty factors (as a JSON column), and processing metadata. `TelestrokeSessionORM` stores the telestroke session lifecycle, including state transitions, specialist decisions, override rationale, treatment actions, and session duration. `TriageCaseORM` stores triage case input data with JSON columns for the three assessment scales (RACE, LAMS, FAST) and location data. `TriageResultORM` stores the triage evaluation output with JSON columns for warnings, missing data, and immediate actions.

### 3.11.2 Repository Pattern

Each ORM model has a corresponding repository class that provides four standard operations (create, get by ID, list with pagination, count) plus a `to_domain()` method that reconstructs the Pydantic domain model from the ORM record. The `to_domain()` methods handle the round-trip conversion of JSON columns back into their structured Pydantic types — for example, converting a stored JSON array of scale components back into a `RACEAssessment` object with validated score ranges. A `from_domain()` class method on each ORM model handles the reverse direction, converting a Pydantic model into an ORM record for persistence.

### 3.11.3 Audit Trail Fields

Every ORM model includes audit-relevant fields: a unique identifier (UUID), creation timestamp, and update timestamp. Decision records additionally store the engine version, processing time, and confidence metrics. Telestroke sessions record the specialist's recommendation alongside the engine's recommendation, with the override rationale field providing a textual audit trail when the two diverge. Triage records include a flag indicating whether the evaluation was performed offline and whether it has been synchronised to the server. These fields collectively support regulatory traceability requirements, enabling a complete reconstruction of the clinical reasoning pathway for any case.

Table 3.7 summarises the core database tables.

| Table | Key Fields | Relationships | Purpose |
|:---|:---|:---|:---|
| `cases` | id (UUID), nihss, sbp, lvo_probability, onset_time | One-to-many → decisions | Store complete stroke case input |
| `decisions` | id (UUID), recommendation, confidence, engine_version | Many-to-one → cases | Store engine output and audit trail |
| `telestroke_sessions` | id (UUID), status, engine_recommendation, specialist_recommendation, override_rationale | References case | Store consultation lifecycle |
| `triage_cases` | id (UUID), race (JSON), lams (JSON), fast (JSON), urgency | One-to-one → triage_results | Store prehospital triage input |
| `triage_results` | id (UUID), lvo_probability, urgency, destination, confidence | One-to-one → triage_cases | Store triage evaluation output |

*Table 3.7: Core database tables with key fields, relationships, and purpose.*

---

## 3.12 Risk Mitigation and Safety Controls

The system incorporates risk mitigation strategies at both the clinical and technical levels. A formal risk analysis was conducted following IEC 62304 conventions, identifying foreseeable misuse scenarios and defining controls for each.

### 3.12.1 Clinical Risk Controls

The primary clinical risk is that a clinician might rely on the system's recommendation without exercising independent clinical judgement. Four controls address this risk. First, every engine output includes a **confidence score and uncertainty factors** that explicitly communicate the system's own assessment of its reliability. Cases with missing data or borderline values receive lower confidence and additional warnings. Second, every output includes **disclaimers** stating that the system is for research and education only and that all treatment decisions must be made by qualified clinicians. Third, the system produces **ordered clinical workflow steps** that guide the clinician through a structured evaluation rather than presenting a single take-it-or-leave-it recommendation. Fourth, in the telestroke mode, the **specialist override mechanism** ensures that a human expert always has the final authority, and the system enforces documentation of override rationale.

A secondary clinical risk is inappropriate thrombolysis or thrombectomy due to incorrect data entry. The system mitigates this through Pydantic validation (clinical ranges enforced: NIHSS 0–42, ASPECTS 0–10, SBP 0–400 mmHg, INR 0–20), mandatory field validation for critical inputs, and explicit flagging of missing data that would affect eligibility determination.

### 3.12.2 Technical Risk Controls

Technical risks include system unavailability, data corruption, and unauthorised access. The API includes liveness and readiness health check endpoints — the liveness check confirms the application is running, while the readiness check verifies database connectivity and optionally ML model availability. All API responses follow a structured error format with consistent error codes, enabling downstream systems to handle failures programmatically. Optional API key authentication can be enabled via the `X-API-Key` header, protecting clinical endpoints from unauthorised access. Database operations use SQLAlchemy's transaction management, with automatic rollback on failure.

### 3.12.3 Ethical and Data Protection Considerations

The ethical dimensions of AI-assisted clinical decision support, discussed in Chapter 2 (Section 2.8.6), informed several design choices. The advisory-only positioning of ML outputs addresses the risk of algorithmic bias: because the pre-trained models were not validated on South African populations, they supplement but never override clinical criteria. The specialist override mechanism in the telestroke module ensures that a human clinician retains final authority, addressing the transparency and accountability concerns that arise when automated recommendations influence treatment. The confidence scoring system makes the system's own uncertainty explicit, supporting informed rather than blind reliance on algorithmic output.

Because the current deployment uses only synthetic data, the Protection of Personal Information Act (POPIA) requirements for processing special personal information (Section 26) are not directly triggered. However, the data persistence layer was designed with awareness that a clinical deployment would need to address consent, purpose limitation, and secure storage requirements. The repository pattern's centralised data access, the audit trail, and the API authentication layer provide the architectural foundation for POPIA compliance in a future clinical setting.

### 3.12.4 Regulatory Context

The system was designed with awareness of the regulatory frameworks applicable to clinical decision support software in South Africa, including IEC 62304:2006 (medical device software lifecycle), the FDA's 2022 guidance on Clinical Decision Support software, and the SAHPRA classification framework (Class A through D). The documentation set — comprising the Software Requirements Specification, risk analysis, architecture document, model card, and audit trail — was structured to align with IEC 62304 lifecycle documentation requirements. The system's "research and education only" designation positions it outside medical device regulations, but the documentation was prepared to the standard expected for regulatory clearance.

Table 3.8 summarises the principal risks and their mitigations.

| Risk | Severity | Mitigation | Implementation |
|:---|:---|:---|:---|
| Over-reliance on algorithmic recommendation | High | Confidence scoring, disclaimers, specialist override | Uncertainty quantification in all outputs; override rationale required |
| Incorrect data entry leading to wrong recommendation | High | Input validation, range constraints, missing data flagging | Pydantic validators on all clinical fields; warnings for missing critical data |
| ML model produces incorrect LVO/ICH prediction | Medium | Advisory-only outputs, not validated on SA populations | ML outputs supplement but never override clinical criteria; population disclaimer |
| System unavailability during acute stroke | High | Offline triage capability, graceful ML degradation | PWA with local engine; engine operates without ML inputs |
| Data loss during offline operation | Medium | IndexedDB persistence, background sync with retry | ACID-compliant local storage; batch sync with individual fallback |
| Unauthorised access to clinical data | Medium | API key authentication, no patient identifiers in demo | Optional API key; synthetic data only in current deployment |
| Guideline update not reflected in thresholds | Medium | Externalised YAML with mandatory evidence citations | Configuration change triggers version increment; evidence field required |

*Table 3.8: Principal risks, severity ratings, mitigation strategies, and their implementation in the system.*

---

## 3.13 Summary

This chapter has described the design of a three-mode stroke decision support system that addresses five core requirements derived from the South African stroke care context: multi-modal operation across healthcare tiers, offline capability for areas with intermittent connectivity, evidence-based thresholds traceable to published guidelines, graceful degradation under incomplete data, and a complete audit trail for clinical governance.

In my design, five principles underpin the system. **Evidence-based transparency**: every clinical threshold is externally configured with a mandatory citation to its source guideline or trial, and every engine output includes the criteria that informed the recommendation. **Degraded input handling**: each engine produces useful output even when clinical data is incomplete, with confidence scoring that explicitly communicates the impact of missing data on recommendation reliability. **Offline-first triage**: the prehospital triage mode functions entirely without network connectivity through a client-side JavaScript engine and IndexedDB storage, synchronising with the server when connectivity returns. **Human override always available**: the telestroke mode enforces specialist authority over algorithmic recommendations, with mandatory rationale capture when the specialist disagrees with the engine. **Three-mode continuum**: the system provides a coherent decision support pathway from prehospital triage through district-level telestroke consultation to tertiary-level comprehensive evaluation, with each mode adapted to the resources and expertise available at its tier.

Chapter 4 describes the implementation of this design, including the specific algorithms, data structures, and integration patterns used. Chapter 5 presents the evaluation, including ablation studies that quantify the contribution of individual engine components and sensitivity analyses that characterise the response of each engine to parameter variation.
