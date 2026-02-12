# Risk Analysis

**Stroke Decision Engine**
**Version:** 0.1.0
**Status:** Draft (Masters thesis project)
**Last updated:** 2026-02-02

---

## 1. Purpose and scope

This document identifies and analyzes risks associated with the Stroke Decision Engine when used as intended (research and education) and in foreseeable misuse. It supports regulatory-style documentation for the thesis and is **not** a substitute for a formal risk management file required for regulatory submission.

**Intended use:** Support evaluation of acute ischemic stroke cases by providing evidence-based eligibility assessment and treatment recommendations. For research and education unless and until cleared or approved for clinical use.

**Scope of risk analysis:** Clinical, technical, and regulatory risks; mitigations; residual risk and disclaimers.

---

## 2. Intended use and foreseeable misuse

### 2.1 Intended use

- Use by researchers and educators to study decision support logic and workflow.
- Use in a controlled setting (e.g. lab, training) with synthetic or de-identified data.
- Use as a reference implementation for evidence-based thresholds and eligibility criteria (AHA/ASA 2019–oriented).

### 2.2 Foreseeable misuse

- **Use for actual clinical decision-making** without regulatory clearance and validation.
- **Reliance on recommendations** without clinician judgment and without confirming data accuracy.
- **Use with real patient data** without appropriate consent, de-identification, and data governance.
- **Use of ML output** (LVO probability) as sole basis for treatment when model is not validated for the deployment population.
- **Ignoring uncertainty factors** (missing data, borderline values) when the system reports low confidence.

---

## 3. Risk identification and analysis

### 3.1 Clinical risks

| Risk ID | Hazard | Cause | Severity | Likelihood | Mitigation |
|---------|--------|--------|----------|------------|------------|
| C-1 | Wrong or delayed treatment decision | Incorrect eligibility logic, outdated thresholds, or bug | High | Low (research use) | Evidence-based config with citations; comprehensive clinical validation tests; disclaimer and intended-use statement |
| C-2 | Over-reliance on recommendation | User treats output as definitive without clinical judgment | High | Medium | Confidence and uncertainty factors in output; documentation that system is decision *support*, not replacement for clinician |
| C-3 | Harm from missing or wrong input data | Incomplete or erroneous case data (e.g. wrong onset time, labs) | High | Medium | Missing-data identification; uncertainty factors; validation of inputs; user responsibility for data accuracy |
| C-4 | ML-based error (e.g. wrong LVO probability) | Model not validated for population; wrong or poor-quality image | Medium | Medium | ML optional; demo mode when no model; UI/API present LVO as probability and risk level; not sole criterion for EVT |

### 3.2 Technical risks

| Risk ID | Hazard | Cause | Severity | Likelihood | Mitigation |
|---------|--------|--------|----------|------------|------------|
| T-1 | Unavailability (downtime) | Server failure, DB failure, misconfiguration | Low | Low | Readiness checks (DB, optional ML); standard deployment and monitoring practices |
| T-2 | Data loss or corruption | DB failure, bug in persistence | Medium | Low | SQLite with standard backup; audit trail in schema; no migrations yet—document re-create procedure |
| T-3 | Unauthorized access to API | API key disabled or weak key | Low | Low | Optional API key; documentation to enable and use strong key in non-public environments |
| T-4 | Incorrect or inconsistent error handling | Bug in exception handling or client assumptions | Low | Low | Structured error responses (error, detail, code); tests for 4xx/5xx shape |

### 3.3 Regulatory and compliance risks

| Risk ID | Hazard | Cause | Severity | Likelihood | Mitigation |
|---------|--------|--------|----------|------------|------------|
| R-1 | Use in clinical care without clearance | Deployment in production without FDA/regulatory path | High | Mitigated by scope | Intended-use statement; disclaimer in README and UI; “research/education only” unless approved |
| R-2 | Lack of traceability for clinical logic | Changes to thresholds or logic without documentation | Medium | Low | Config-driven thresholds with citations; SRS and PROGRESS; tests tied to guidelines |

---

## 4. Risk control measures (summary)

- **Intended use and disclaimer:** Clearly state research/education only; not for clinical use without regulatory approval and validation.
- **Evidence-based design:** All clinical thresholds in config with citations; logic aligned to AHA/ASA 2019 and referenced trials.
- **Uncertainty and confidence:** Output includes confidence level and uncertainty factors; low confidence signals need for caution and human judgment.
- **Missing data:** System identifies missing critical data and reflects it in uncertainty; user responsible for data completeness and accuracy.
- **ML optional:** Core decision support does not depend on ML; LVO probability is supportive only and not sole basis for EVT.
- **Testing:** Unit, integration, and clinical validation tests; guideline-based test cases.
- **Documentation:** SRS, risk analysis, development guide, and PROGRESS for traceability and maintenance.
- **Security:** Optional API key for protected routes; no patient identifiers required by design; operator responsible for data handling.

---

## 5. Residual risk and disclaimer

**Residual risk:** Even with the above controls, use of the system (including in research or training) may carry residual risk if input data is wrong, logic is misapplied, or the system is used outside its intended use. The primary residual risk is **use for actual clinical decision-making without regulatory clearance and validation**, which is explicitly out of scope and must be avoided.

**Disclaimer:** This software is for research and education only. It is not FDA-cleared and must not be used for clinical decision-making without appropriate regulatory approval and validation. The developers assume no liability for any use or misuse of the system. Operators and users are responsible for compliance with applicable law, institutional policy, and data protection requirements.

---

## 6. Review and updates

This risk analysis should be reviewed when:

- Intended use or user population changes.
- New features (e.g. new clinical criteria, ML models) are introduced.
- Significant incidents or near-misses occur.
- Preparation for any regulatory or institutional submission.

For current project status and changes, see [PROGRESS.md](../PROGRESS.md).
