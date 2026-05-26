# Pass 5 of 5: Chapters 9, 10, 11 + Final Examiner's Verdict

## PART A: Chapter Reviews

---

## Chapter 9: The Telestroke Platform (pp. 189-205)

### Purpose
To describe the implementation of the hub-and-spoke telestroke consultation platform, including its interfaces, real-time communication architecture, CT image viewer, offline triage capability, community health worker tool, and platform evaluation metrics.

### Core Claims

1. **The platform implements a complete hub-and-spoke telestroke workflow** with role-specific interfaces, real-time WebSocket communication, and a structured session lifecycle (INITIATED -> CONNECTED -> ASSESSING -> DECISION_MADE -> COMPLETED).

2. **The WebSocket architecture provides reliable real-time synchronisation** with exponential backoff reconnection (1, 2, 4, 8s capped at 30s), HTTP polling fallback, per-session rooms, and hub-feed broadcast channels.

3. **The specialist override mechanism enforces accountability** through mandatory rationale documentation when the specialist disagrees with the engine's recommendation, creating an auditable record of human-AI disagreement.

4. **The offline PWA enables prehospital triage without connectivity** via service worker caching, a client-side JavaScript triage engine mirroring the Python implementation, IndexedDB persistence, and Background Sync API.

5. **The platform achieves high software quality** with 2,019 tests at 90% coverage across 70 modules, 11 packages, 19,200 LOC, and 55 API endpoints.

### Per-Claim Assessment

**Claim 1: Hub-and-spoke workflow — SUPPORTED**

The chapter presents concrete evidence: screenshots of both interfaces (Figures 9.2-9.6), the six-state session lifecycle, JSON message protocol with type/data fields, and clear description of the ConnectionManager class. The spoke interface (blue theme, mobile-first) and hub interface (navy theme, urgency queue with red/amber/green coding) are differentiated by role. The session workflow from initiation through clinical data entry, specialist review, override, and completion is described with sufficient implementation detail.

However, the state machine has only 5 states shown in Figure 9.1 (missing ASSESSING from the text description elsewhere). The ABANDONED state is mentioned in the domain models (Section 10.1.2) but not in the Figure 9.1 lifecycle diagram — minor inconsistency.

**Claim 2: WebSocket reliability — PARTIALLY SUPPORTED**

The exponential backoff, HTTP polling fallback, and two-channel architecture (per-session + hub-feed) are well described. The reconnection strategy requests current session state from the server on reconnect, addressing the stale-state problem. JWT authentication on WebSocket upgrade (close code 1008 for invalid tokens) is a good security detail.

Weaknesses: No discussion of message ordering guarantees. What happens if messages arrive out of order during reconnection? No conflict resolution strategy for simultaneous edits (spoke clinician and hub specialist both updating clinical data). No mention of message acknowledgement or delivery confirmation. The claim of "ensuring updates made during disconnection are not lost" (p. 197) is architecturally described but never tested under realistic network conditions — the thesis admits this explicitly in Section 9.9.5.

**Claim 3: Specialist override mechanism — SUPPORTED**

Section 9.3.2 states: "When the specialist's recommendation differs from the engine's recommendation, the interface requires a mandatory rationale field before submission." The `was_overridden` computed property on `TransferDecision` (Section 10.1.2) supports audit trail analysis. The override is referenced in the telestroke session ORM model with `specialist_recommendation` alongside `engine_recommendation`.

The mechanism is tested (it exists in the 2,019-test suite) but the thesis never reports how often overrides occur in any evaluation scenario, because no clinician actually used the system. The override is architecturally sound but clinically unevaluated.

**Claim 4: Offline PWA — PARTIALLY SUPPORTED**

The technical architecture is well described: service worker with dual caching strategy (cache-first for shell, network-first for API), IndexedDB schema (Table 10.3 with three object stores), Background Sync API, client-side JavaScript triage engine compiled from the same `clinical_parameters.yaml`. Ten integration tests in `test_pwa.py` verify the offline components.

Critical weakness explicitly acknowledged (Section 9.9.4, p. 204): "the current implementation does not support offline CT image upload or full decision engine execution, only the lightweight triage engine (RACE/LAMS/FAST scoring) operates offline." More critically, Section 9.9.5 and Section 11.5.4 state that empirical testing on physical devices has NOT been completed. The offline capability is verified through automated tests in a development environment only. This is a significant gap for a system whose primary value proposition is offline operation in resource-constrained settings.

**Claim 5: Software quality metrics — SUPPORTED WITH CAVEATS**

The numbers are concrete: 2,019 tests, 90% coverage, 70 modules, 55 endpoints, ~110s runtime. The test composition is broken down (47 unit, 7 integration, 3 clinical, 2 e2e, 3 property-based modules). The property-based tests are a strength (cross-engine consistency, monotonicity).

Caveats: The 47 unit test modules vs. 7 integration modules suggests the suite is heavily weighted toward unit tests. Coverage alone does not indicate meaningful testing — a unit test that exercises code paths without asserting clinical correctness contributes to coverage without validating behaviour. The e2e tests (only 2 modules) are thin for a platform with 55 endpoints and multiple user workflows. No load testing, no performance testing, no security penetration testing is reported.

### Specific Scrutiny

**Hub-and-spoke concreteness (endpoints, message protocols, state machine):**

The chapter provides moderate concreteness. The WebSocket protocol is described (JSON with `type` and `data` fields, four message categories: clinical update, engine result, specialist decision, status change). The ConnectionManager class and its two channel types are named. However, the actual endpoint URLs are not enumerated in Chapter 9 (they appear in Chapter 10's API surface description: 12 telestroke session endpoints). The state transitions are described but not formalised — there is no transition diagram showing which states can transition to which, or what events trigger each transition. Can a session go from CONNECTED back to INITIATED? Can DECISION_MADE transition to ASSESSING if the specialist wants to revise? These edge cases are not addressed.

**WebSocket failure modes:**

Exponential backoff and HTTP polling fallback are described. Server-side state resynchronisation on reconnect is mentioned. However:
- No discussion of split-brain scenarios (what if both spoke and hub are disconnected, make changes, then reconnect?)
- No message queue or delivery guarantee mechanism described
- No handling of the "thundering herd" problem (many clients reconnecting simultaneously after server restart)
- The WebSocket scalability limitation is acknowledged (in-memory connection registry, would need Redis Pub/Sub for horizontal scaling) — honest but limiting

**Specialist override implementation and testing:**

Implemented: mandatory rationale field, `was_overridden` computed property, audit trail in database. Tested: exists within the test suite (the override mechanism is part of the telestroke session workflow). NOT evaluated with actual specialists — no data on override frequency, override reasons, or whether the mechanism is usable under time pressure.

**User evaluation:**

Explicitly absent. Section 9.9.5 lists five production performance metrics (WebSocket latency, offline sync delay, door-to-decision time, CT viewer responsiveness, video consultation quality) as "not been measured in a production deployment and are left as placeholders for future evaluation." No System Usability Scale, no task completion study, no think-aloud protocol, no heuristic evaluation. The platform has never been used by a clinician in any capacity. This is the chapter's most significant limitation.

### Viva Questions

1. "Your platform has never been used by a single clinician. The 2,019 tests verify that your code works as intended, but how do you know the interface is usable under the time pressure of acute stroke, where every minute of delay costs 1.9 million neurons? What evidence do you have that a medical officer at a district hospital could complete a telestroke consultation in under 30 minutes using your system?"

2. "You describe WebSocket reconnection with exponential backoff, but what happens to clinical data entered by the spoke clinician during a disconnection that the hub specialist also modifies? You have no conflict resolution strategy described. In a real telestroke consultation where both parties are actively working, how do you prevent data loss or inconsistency?"

3. "The offline triage capability — your primary differentiator from commercial systems — has only been tested through automated tests in a development environment. You target Samsung Galaxy A-series with 2-4 GB RAM on intermittent 3G. Have you verified that your service worker + IndexedDB approach works reliably on these devices? What happens when the device runs out of storage, or the browser kills the service worker to conserve memory?"

4. "Section 9.8.4 classifies the CHW screening tool as SAHPRA Class C (IMDRF Category II). But the CHW tool provides a referral tier (IMMEDIATE/URGENT/ROUTINE/SAFETY_NET) that directly influences patient routing. If a CHW in a rural area follows an incorrect ROUTINE recommendation and the patient has a large-vessel occlusion, what liability framework protects the CHW, and how does your 'research only' disclaimer hold up when the tool is deployed on their phone?"

---

## Chapter 10: System Architecture and Deployment (pp. 206-228)

### Purpose
To describe the technical architecture, infrastructure, and deployment strategy of the stroke decision support system, covering the layered design, clinical configuration management, ML integration, PWA implementation, data persistence, risk mitigation, technology stack, database deployment, and South African deployment considerations.

### Core Claims

1. **The five-layer architecture separates concerns effectively** (presentation, API, business logic, data, configuration), enabling independent development, testing, and deployment of each layer.

2. **The clinical configuration system provides regulatory traceability** through a YAML file where every threshold carries mandatory source citations, evidence levels, and clinical notes, supporting IEC 62304 requirements.

3. **The data model and persistence layer support clinical audit requirements** with UUID-keyed records, creation/update timestamps, engine version tracking, and an immutable audit log.

4. **The system addresses South African deployment constraints** through offline-capable PWA architecture, low-bandwidth design (<500 KB), graceful ML degradation, and awareness of SAHPRA regulatory requirements, POPIA compliance, NHI interoperability, and load-shedding resilience.

5. **The testing and CI pipeline provides confidence in clinical logic correctness** through 2,019 tests with boundary-condition parameterisation, GitHub Actions enforcement, and coverage thresholds (≥80% core, ≥60% UI).

### Per-Claim Assessment

**Claim 1: Five-layer architecture — SUPPORTED**

Figure 10.1 illustrates the five layers clearly. The separation is demonstrated through concrete evidence: Pydantic domain models are distinct from SQLAlchemy ORM models with explicit `to_domain()`/`from_domain()` mapping; clinical configuration is externalised into YAML rather than hardcoded; the six decision engines are stateless (input case → output result, no side effects); the presentation layer supports three interfaces (REST API, web UI, PWA) sharing the same business logic. The 11-package codebase structure (core, decision, configs, api, db, ml, ui, analytics, audit, auth, report) maps directly to architectural layers.

This is textbook clean architecture, well executed for a research prototype.

**Claim 2: Clinical configuration traceability — STRONGLY SUPPORTED**

Table 10.2 shows representative entries with source citations (e.g., "ECASS III Hacke et al. (2008); AHA/ASA 2019" for the tPA time window). Section 10.2.2 describes three mandatory fields: `source`, `evidence_level` (AHA/ASA classification), and `notes`. The 2026 guideline updates (Section 10.2.3) are documented in the configuration but explicitly NOT implemented in decision logic without corresponding validation — a disciplined design choice.

This is one of the strongest engineering contributions in the thesis. The configuration-as-documentation approach satisfies regulatory traceability requirements while maintaining code stability.

**Claim 3: Audit trail and data persistence — SUPPORTED**

Figure 10.3 shows the database schema (6 tables with relationships). Table 10.4 lists key fields. The ORM models include UUID primary keys, creation/update timestamps, engine version, and confidence metrics. The repository pattern decouples domain logic from storage. Telestroke sessions store both `engine_recommendation` and `specialist_recommendation` with override rationale.

The audit middleware (Section 9.9.3) logs all API requests with user identity, endpoint, HTTP method, status code, and execution time. ML inference results are logged with model name, version, confidence score, and processing time.

However, the audit log is append-only but not cryptographically immutable (no hash chain, no tamper detection). For IEC 62304 "prepared to the standard" this is acceptable; for actual regulatory submission it would not be.

**Claim 4: South African deployment considerations — SUPPORTED (design-level)**

Section 10.10 is impressively thorough: regulatory framework (SAHPRA Class C SaMD, IMDRF Category III risk), NHI interoperability (FHIR resource mapping as future work), infrastructure constraints (load shedding, 3G connectivity, <500 KB bundle), data governance (POPIA requirements with gap analysis), workforce and training (neurologist scarcity quantified: 1 per 400,000 in underserved provinces), and a phased implementation pathway (pilot → clinical validation → regulatory submission → provincial → national).

The weakness is that these are all architectural awareness, not empirical validation. No deployment has occurred. No POPIA impact assessment has been conducted. No FHIR mapping exists. The regulatory pathway is described but not initiated. This is appropriate for an MSc but limits the claim to "designed with awareness of" rather than "addresses."

**Claim 5: Testing and CI — SUPPORTED**

Concrete details: pytest with parameterisation for boundary conditions (tPA window at 270, 271 minutes), FastAPI TestClient for integration tests, in-memory SQLite for test isolation, GitHub Actions with Ruff/Black/Mypy/coverage enforcement, pre-commit hooks. Clinical scenario tests validate end-to-end decision-making against standard-of-care expectations.

The composition is reasonable: decision logic tests verify clinical correctness (boundary conditions for every threshold), integration tests verify API flows (authentication, authorisation, request validation), property-based tests verify invariants (monotonicity, cross-engine consistency). This is not inflated by trivial tests.

### Specific Scrutiny

**Offline PWA on real device:**

Not tested. The thesis explicitly acknowledges this (Section 11.5.4). The PWA is verified through 10 integration tests in `test_pwa.py` covering service worker installation, cache population, offline case storage, background sync triggering, and conflict resolution. But physical device testing on target hardware (Samsung Galaxy A-series, 2-4 GB RAM, intermittent 3G) has not been completed. This was identified as a limitation in both Chapter 9 and Chapter 11.

**FastAPI + Supabase data model:**

Well presented. Figure 10.3 provides the full schema diagram (6 tables with relationships and key constraints). Table 10.4 lists key fields per table. The dual-mode operation (SQLite for dev, PostgreSQL for production) is explained. Alembic manages 6 migrations at head. The repository pattern with `to_domain()`/`from_domain()` mapping is clean.

**Auth quality:**

Reasonable for a research prototype:
- JWT via Supabase with role claims (paramedic, clinician, specialist)
- CSRF double-submit cookie with 9 tests
- Role-based access control (spoke clinician cannot invoke hub-only endpoints)
- Pydantic input validation (malformed requests → 422)
- Audit logging of all requests
- API key authentication for programmatic access
- WebSocket connections authenticated via JWT query parameter

NOT medical-grade: no MFA, no session revocation beyond token expiry, no field-level encryption, no HIPAA-equivalent access logging, no break-glass mechanism for emergency access. The thesis does not claim medical-grade auth; it claims "designed with awareness of" regulatory requirements.

**2,019 tests composition:**

Breakdown by category: 47 unit modules, 7 integration modules, 3 clinical logic modules, 2 end-to-end modules, 3 property-based modules. The composition is meaningful:
- Decision logic: boundary-condition parameterisation for every clinical threshold
- Clinical: guideline compliance verification for tPA/EVT eligibility, DOAC pathways, wake-up stroke
- Integration: full API flows including auth, WebSocket, image upload
- Property-based: cross-engine consistency, monotonicity invariants
- E2E: prehospital triage with offline sync, full telestroke spoke-to-hub workflow

This is NOT inflated. However, the absence of load tests, security tests, and performance tests means the suite validates correctness but not operational readiness.

### Viva Questions

1. "Your configuration file carries mandatory evidence citations for each threshold. But Section 10.2.3 documents that the 2026 AHA/ASA guidelines lower the ASPECTS threshold from 6 to 3 for EVT eligibility. You've documented this but not implemented it. If a patient presents with ASPECTS 4, your system would declare them EVT-ineligible despite the 2026 guidelines saying otherwise. How do you handle the ethical tension between engineering conservatism (not implementing without additional imaging safeguards) and the clinical imperative of the most current evidence?"

2. "Table 10.5 identifies 'system unavailability during acute stroke' as a High-severity risk, mitigated by offline triage capability. But offline triage only provides RACE/LAMS/FAST routing — it cannot perform the tPA eligibility assessment, contraindication checking, or transfer decision-making that constitute the system's primary value. Is your risk mitigation actually effective, or does it mitigate a different, lesser problem?"

3. "You describe a repository pattern with explicit `to_domain()`/`from_domain()` mapping between Pydantic and SQLAlchemy models. For a single-developer research project, why not use Pydantic models directly with an ORM? The added complexity of the mapping layer introduces potential for bugs in the translation. What drove this architectural decision, and can you point to a specific case where it prevented an error?"

4. "Section 10.10.4 discusses POPIA compliance but acknowledges your production database is on Supabase — a cloud service with servers potentially outside South Africa. POPIA Section 72 restricts cross-border transfer of personal information. How do you reconcile designing for POPIA compliance while using a hosting provider that may violate it?"

---

## Chapter 11: Conclusion (pp. 229-268)

### Purpose
To interpret evaluation results from Chapter 8 in the South African clinical context, discuss limitations honestly, summarise ten contributions, answer the five research questions with evidence, identify eight directions for future work, and outline a PhD extension pathway.

### Core Claims

1. **LVO assessment is the dominant driver of the decision engine's output** (81.1% recommendation change on removal), reflecting the structural reality that the highest-impact intervention requires the most resource-intensive diagnostic pathway.

2. **The system's transition points are calibrated to published clinical evidence** (tPA-to-EVT at 1.5h, EVT-to-conservative at 24.5h, BP threshold at 190 mmHg, ASPECTS at 6, LVO probability crossover at 0.6, transfer threshold at 45 minutes).

3. **The ICH detection model achieves clinically meaningful cross-domain performance** (DenseNet-121 AUROC 0.832 on CQ500 vs 0.975 on RSNA), with the 0.143 drop quantifying expected domain-shift degradation for South African deployment.

4. **All five research questions receive substantive answers**, though RQ3 (offline PWA reliability) and RQ5 (domain adaptation) receive partial answers due to incomplete empirical testing and single-run DA experiments respectively.

5. **The absence of clinical validation is the most fundamental limitation** — no clinician reviewed recommendations, no comparison with expert decisions, no outcome data, placing the system at TRL 3-4.

### Per-Claim Assessment

**Claim 1: LVO dominance — STRONGLY SUPPORTED**

The ablation study data is unambiguous: removing LVO inputs altered 81.1% of 148 recommendations (120 cases). All shifts were toward more conservative treatment. DOAC removal produced zero disagreements; wake-up stroke removal altered only 3.4%. The interpretation is clinically sound: without CTA (unavailable at most South African district hospitals), the engine operates in degraded mode producing only tPA-or-conservative recommendations. This is framed as both a limitation and an honest reflection of evidence-based medicine — EVT requires imaging confirmation.

**Claim 2: Calibration to evidence — SUPPORTED**

Each transition point is traced to a specific clinical trial or guideline:
- tPA-to-EVT at 1.5h: HERMES time-to-treatment analysis (Saver et al. 2016)
- EVT window at 24.5h: DAWN (Nogueira et al. 2018) and DEFUSE-3 (Albers et al. 2018)
- BP at 190 mmHg: AHA/ASA 2019 (Powers et al. 2019) contraindication threshold
- ASPECTS at 6: HERMES (Goyal et al. 2016), explicitly not the 2026 expansion to 3
- Transfer threshold at 45 min: derived from HERMES decay + configured DIDO overhead

The ASPECTS threshold choice is particularly well defended: adopting ASPECTS 3 without implementing perfusion-imaging safeguards would risk recommending EVT for patients with large infarct cores.

**Claim 3: Cross-domain ICH performance — SUPPORTED**

AUROC 0.975 [0.974, 0.976] on RSNA, 0.832 [0.782, 0.881] on CQ500. The 0.143 drop is contextualised against Chilamkurthy et al. (2018) who achieved 0.94 on CQ500 by training on Indian data — the 0.108 gap is attributed to training provenance (US vs India) rather than architectural limitation. Classical models collapsed entirely (SVM 0.500, LR 0.500, RF 0.553).

The chapter honestly notes that South African domain shift would likely exceed the RSNA-to-CQ500 shift due to older scanners, different patient demographics, and HIV co-infection affecting CT appearance.

**Claim 4: Research questions answered — PARTIALLY SUPPORTED**

- RQ1 (multi-modal design): Fully answered with evidence from sensitivity analysis and triage-to-engine agreement.
- RQ2 (transfer time impact): Fully answered with quantitative sensitivity analysis and SA transport distance mapping.
- RQ3 (offline PWA reliability): Partially answered — "demonstrates architectural feasibility but not empirical reliability" (p. 258). Honest about the gap.
- RQ4 (prehospital scale comparison): Fully answered with sensitivity analysis data for both RACE and LAMS, recommendation for RACE.
- RQ5 (ICH detection, DA, UQ): Answered with results but single-run DA experiments and no CIs limit the DA component.

The honesty about RQ3's partial answer is commendable. The compound nature of RQ5 (flagged in Pass 3) is again evident — it encompasses ICH detection, external validation, domain adaptation, federated learning, uncertainty quantification, and ensemble evaluation. This is at least three research questions compressed into one.

**Claim 5: Absence of clinical validation as primary limitation — STRONGLY SUPPORTED**

Section 11.5.3 is unflinching: "No clinician reviewed the engine's recommendations during this evaluation. No comparison was made between the system's output and the treatment decisions that would have been made by an experienced stroke physician... This absence of clinical validation is the most severe limitation of the work." Section 11.5.9 elaborates with a three-stage validation pathway (expert panel, retrospective comparison, prospective outcome assessment) and explains why each was infeasible within an 18-month MSc.

The TRL 3-4 assessment (proof of concept validated in laboratory environment) is accurate and appropriately modest.

### Specific Scrutiny

**Research questions answered with evidence or evasive?**

Not evasive. Each RQ is restated in italics (Sections 11.8.1-11.8.5), then answered with specific results and page references. RQ1 cites sensitivity transition points and triage-to-engine agreement data. RQ2 cites transfer sensitivity analysis with specific minute thresholds and urban/peri-urban/rural mapping. RQ3 is explicitly marked as partially answered. RQ4 cites RACE/LAMS cutoffs, LVO probability curves, and sensitivity data. RQ5 cites AUROC figures, DA results, FL results, and UQ methods.

The answers are appropriately scoped. The candidate does not claim more than the evidence supports.

**Limitations honest and substantive?**

Exceptionally so. Sections 11.5.1-11.5.12 cover twelve distinct limitations across 10 pages:
1. Synthetic case evaluation (no real patient data)
2. Utility model simplifications (point estimates, no uncertainty propagation, SICH penalty artefact)
3. Absence of clinical validation (most severe)
4. Offline capability not empirically tested
5. Scope limitations (single developer, no regulatory submission, English-only)
6. ML model limitations (US training data, slice-level not volumetric, no ViT, no radiologist review)
7. POPIA compliance gaps
8. Geographic and demographic representativeness
9. No prospective clinical testing
10. Methodological limitations (synthetic cases, no clinician input)
11. Deployment barriers (connectivity, hardware, training, regulatory)
12. Generalisability concerns (domain shift, population differences, healthcare system differences)

This is among the most honest limitations sections I have seen in an MSc thesis. The candidate actively identifies limitations that an examiner would raise and addresses them pre-emptively.

**Future work concrete or vague?**

Highly concrete. Section 11.9 presents eight prioritised directions with:
- Specific study designs (SUS study with 5-8 CHWs, pre-post observational study over 6 weeks)
- Sample size calculations (600 patients for 80% power, 12 clusters per arm for CHW trial)
- Cost models (R52 per screening, R150,000 GPU server capital cost)
- Timelines (PhD work packages: 12 months, 18 months, 24 months)
- Named institutions (Groote Schuur, Chris Hani Baragwanath, Inkosi Albert Luthuli)
- Funding sources (NIH R01, Wellcome Trust, SAMRC)

Section 11.9.8 synthesises everything into a structured PhD plan with three work packages. This is not hand-waving about "future work"; it is a concrete research proposal.

**Overclaiming — conclusion vs. evidence:**

The closing remarks (Section 11.10) are notably restrained: "The system presented in this thesis does not solve these structural problems. No software can substitute for CT scanners, neurologists, ambulances, or updated national guidelines." The final sentence: "The work presented here provides the technical foundation and evaluation framework upon which such validation can be built."

I found no sentence in Chapter 11 that contradicts earlier admissions. The bridging therapy artefact (identified in Section 11.2.2) is acknowledged as a model limitation requiring calibration. The offline capability claim is always qualified with "architectural feasibility" not "demonstrated reliability." The DA results are presented as characterising the gap rather than solving it.

One minor overclaim: Section 11.7 lists "ten contributions" but Contribution 9 (integration of ICH model into decision engine) overlaps substantially with Contribution 4 (systematic ML comparison leading to DenseNet-121 selection). The integration itself is fairly thin — the model outputs an advisory probability that the engine optionally incorporates. Calling this a distinct contribution is generous.

### Viva Questions

1. "You claim the system is at TRL 3-4 and that clinical validation is the critical next step. But your ten contributions include items like 'regulatory-style documentation' (Contribution 6) and 'evaluation methodology' (Contribution 7). If the system has never been validated clinically, aren't these contributions premature? You've prepared documentation for a regulatory process that may never happen for a system that may not work in practice."

2. "Section 11.5.12 raises a profound question: whether AHA/ASA guideline thresholds derived from NINDS, ECASS, and HERMES trials (enrolling predominantly older, white, European/North American patients) apply to the South African stroke population with younger median age, higher ICH proportion, and HIV co-infection. If these thresholds don't generalise, your entire decision engine produces potentially inappropriate recommendations. How would you validate threshold applicability before deployment?"

3. "Your future work section proposes a cluster-randomised trial requiring 600 patients, 10-15 district hospitals, and 18 months of follow-up. This is a multi-million Rand undertaking. Given that your system has never been used by a single clinician, isn't a randomised trial premature? What intermediate validation steps would you conduct first, and what result would make you abandon the trial entirely?"

4. "You report that CORAL improved CQ500 AUROC by 1.0 percentage point (0.832 to 0.842), while DANN, SHOT, TENT, and CoTTA all performed at or below baseline. But these are single-run experiments with no confidence intervals. How confident are you that the CORAL improvement is real rather than a lucky random seed? What would a three-seed repeat showing CORAL at 0.830 mean for your domain adaptation narrative?"

5. "The bridging therapy artefact (Section 11.2.2) means your utility model structurally disadvantages the treatment strategy that clinical evidence most strongly supports for eligible patients. You acknowledge it's a 'model artefact' and that the SICH penalty weight (0.5) is a 'calibration parameter set based on clinical judgement.' If the engine systematically under-recommends the evidence-based treatment, what is the clinical consequence, and why didn't you fix it?"

---

## PART B: Final Examiner's Verdict

### Overall Rating: **PASS WITH MINOR CORRECTIONS**

### Justification

This thesis presents a substantial, technically competent, and clinically well-motivated body of work. The candidate has designed, implemented, and evaluated a multi-mode stroke decision support system spanning prehospital triage, in-hospital decision-making, telestroke consultation, and community health worker screening. The breadth is exceptional for an MSc: 19,200 lines of production code, 2,019 tests, three deep learning architectures trained on 752,803 DICOM slices, five domain-adaptation methods, federated learning with differential privacy, and a decision-theoretic framework with expected utility, VOI, and DCA. The writing is clear, the limitations are honest (sometimes brutally so), and the system design reflects genuine engagement with the South African healthcare context.

The thesis does not achieve clinical validation — no patient was triaged, no clinician used the system, no outcome was measured. This is clearly acknowledged and justified by scope constraints. The synthetic evaluation methodology is rigorous within its limitations: parameterised boundary-condition testing, sensitivity analysis confirming calibration to published evidence, and triage-to-engine agreement quantifying the relationship between simplified and full assessments.

The ML evaluation is methodologically sound for the ICH detection component (proper patient-level splitting, bootstrap CIs, external validation on CQ500). The domain adaptation and federated learning components are weaker: single-run experiments without confidence intervals, claims of "statistically indistinguishable" performance for FL without formal hypothesis testing, and the DA narrative hanging on a 1.0 pp CORAL improvement that may not be statistically significant.

The corrections required are minor because: (a) the candidate already identifies most limitations an examiner would raise; (b) the core engineering contribution is sound; (c) the clinical motivation and contextual awareness are strong; (d) no fundamental methodological error undermines the primary conclusions. The corrections address statistical rigour, internal consistency, and precision of claims rather than structural revision.

---

### Top 5 Issues the Candidate MUST Fix

**1. DA single-run results: add confidence intervals or explicit statistical caveat (Ch6/Ch11)**

*What:* All five DA methods (CORAL, DANN, SHOT, TENT, CoTTA) report single-run AUROC without confidence intervals, random seed sensitivity analysis, or statistical comparison to baseline.

*Where:* Section 6.2.6 (DA results table), Section 11.8.5 (RQ5 answer), Section 11.6 (summary claiming CORAL achieved "the only improvement").

*Exact fix:* Add a paragraph to Section 6.2.6 stating: "All domain adaptation results are single-run experiments (seed=42). Bootstrap confidence intervals for the CQ500 study-level evaluation (n=322 studies) yield wide intervals (approximately ±0.05 based on the external validation CI width). The 1.0 pp improvement from CORAL and the 1.0 pp degradation from DANN are both within the expected sampling variability. These results characterise relative method behaviour but do not establish statistically significant differences from the unadapted baseline." Remove any language implying CORAL's improvement is confirmed rather than observed.

**2. FL "statistically indistinguishable" claim: qualify or test formally (Ch6/Ch11)**

*What:* FedAvg AUROC 0.9776 is described as "within the centralised CI [0.974, 0.976]" and characterised as "statistically indistinguishable." But the centralised CI was computed on a different test set partition, and no formal equivalence test or paired comparison was conducted.

*Where:* Section 6.2.10 (FL results), Section 11.8.5 (RQ5 answer).

*Exact fix:* Replace "statistically indistinguishable" with "numerically similar" or "within the magnitude of the centralised model's confidence interval." Add a footnote: "A formal statistical comparison would require evaluating both models on an identical held-out set with a paired test (e.g., DeLong's test for AUROC), which was not conducted due to the simulated nature of the federated partitions."

**3. DP-SGD privacy budget: report (epsilon, delta) formally (Ch6/Ch11)**

*What:* The DP-SGD results mention epsilon ≈ 4.63 but the full privacy accounting (delta, number of rounds, subsampling rate, composition theorem used) is not presented in a standard format.

*Where:* Section 6.2.10 (DP results), Section 11.9.2 (future work on FL).

*Exact fix:* Add a table or paragraph stating: "Under Rényi Differential Privacy accounting (Mironov 2017) with noise multiplier σ=0.5, clipping norm C=1.0, subsampling rate q=B/N, and T=5 communication rounds of E local epochs each, the total privacy cost is (ε=4.63, δ=10⁻⁵). The dominant privacy cost arises from the required BatchNorm→GroupNorm conversion rather than the noise mechanism itself." If the exact accounting was not performed with a formal privacy library, state this explicitly as a limitation.

**4. Contribution count: reconcile "ten" in Ch11 with "nine" in Ch1 (Ch1/Ch11)**

*What:* Chapter 1 lists 9 contributions. Chapter 11 (Section 11.7) lists 10 contributions. Pass 1 flagged this inconsistency.

*Where:* Section 1.5 (contributions list), Section 11.7 (summary of contributions).

*Exact fix:* Align both lists. Either add the tenth contribution (ischaemic stroke pipeline, ISLES) to Chapter 1, or merge Contributions 4 (ML comparison) and 9 (integration into decision engine) in Chapter 11, since integration is a natural consequence of comparison rather than an independent contribution.

**5. RQ3 answer: explicitly state "partially answered" in the research questions section of Ch1 or Ch11 summary**

*What:* RQ3 asks whether a PWA "can provide reliable stroke triage on devices and connectivity profiles typical of South African healthcare workers." The answer in Section 11.8.3 is "demonstrates architectural feasibility but not empirical reliability" — a partial answer. However, this partial status should be reflected wherever the research questions are summarised (abstract, Ch1, Ch11 summary).

*Where:* Abstract, Section 1.4 (research questions), Section 11.6 (summary).

*Exact fix:* In Section 11.6 or the abstract, add one sentence: "RQ3 receives a partial answer: the architecture supports offline triage, but reliability on representative devices remains empirically unvalidated." This prevents the reader from inferring full answer status from the research question's presence.

---

### Top 5 Issues That Would Significantly Strengthen (Not Blockers)

1. **Three-seed repeat for CORAL and DANN**: Even running three seeds and reporting mean ± std would move the DA narrative from "observed" to "reproducible." If infeasible, acknowledge in limitations that single-seed results are preliminary.

2. **Bridging therapy artefact: quantify frequency and propose fix**: Report what proportion of the 208 evaluation cases are dual-eligible (tPA + EVT) and how many receive bridging recommendations under the current model vs. what clinical guidelines would recommend. Propose a concrete fix (e.g., separate SICH penalty for combination therapy, or a bridging-preference weight).

3. **Add a simple conflict resolution description for WebSocket**: Even a "last-write-wins with server timestamp" strategy documented in one paragraph would address the examiner concern about concurrent edits during telestroke sessions.

4. **PWA: report Lighthouse audit scores**: Running a Lighthouse audit on the deployed PWA (even in development) would provide objective metrics for PWA quality (performance score, accessibility score, PWA checklist compliance) without requiring physical device testing.

5. **Triage accuracy: acknowledge n=35 limitation more prominently**: The 60% accuracy, 0.75 sensitivity, 0.47 specificity are based on only 35 paired cases (synthetic). These should carry a caveat about the small sample size and constructed case distribution wherever cited. The over-triage and under-triage counts (10 and 4 respectively) are too small for percentage-based conclusions.

---

### Top 3 Genuine Strengths to Preserve

1. **Exceptional honesty in limitations**: Sections 11.5.1-11.5.12 (twelve distinct limitations across 10 pages) represent the most comprehensive self-critique I have encountered in an MSc thesis. The candidate identifies weaknesses before the examiner can, explains why they exist (scope, resources, access), and proposes specific remediations. This demonstrates mature scientific thinking and should not be shortened or softened.

2. **Clinical configuration with mandatory evidence citations**: The externalised YAML with source, evidence_level, and notes fields for every threshold is a genuinely novel engineering contribution for stroke decision support. It achieves regulatory traceability, enables guideline evolution without code changes, and supports the 15-year guideline gap narrative. This pattern deserves emphasis as a transferable design principle.

3. **South African contextualisation throughout**: The thesis is not a generic decision support system with "South Africa" added as context. The LVO ablation study's interpretation through the CTA access gap, the transfer engine calibrated to O'Meara (2024) distance estimates, the CHW tool designed for load-shedding environments, the POPIA analysis, the workforce scarcity framing (1 neurologist per 400,000) — these reflect genuine engagement with the deployment context. This contextualisation elevates the work from a technical exercise to applied research.

---

### 10 Toughest Viva Questions (Ranked)

**1. "Your decision engine has never been validated against a single real clinical decision. What evidence do you have that its recommendations are clinically appropriate rather than merely internally consistent with your implementation of the guidelines?"**

*Why this is hard:* It challenges the fundamental validity of the entire evaluation. Internal consistency (the engine does what the code says) is necessary but not sufficient for clinical appropriateness. A system can perfectly implement misunderstood guidelines.

*Specific evidence:* Section 11.5.3 (p. 243), Section 11.5.9 (pp. 248-249). The candidate acknowledges TRL 3-4 status.

*Wrong answer changes rating:* If the candidate claims the synthetic evaluation demonstrates clinical validity, the rating drops to major corrections.

**2. "CORAL improved CQ500 AUROC by 1.0 percentage point in a single run without confidence intervals. The baseline CI is [0.782, 0.881] — a 10 pp wide interval. How can you claim any DA method works when your effect size is an order of magnitude smaller than your measurement uncertainty?"**

*Why this is hard:* It challenges the entire DA narrative (Chapter 6 Section 6.2.6, Chapter 11 Section 11.8.5). The CORAL result may be within noise.

*Specific evidence:* CQ500 baseline CI width (p. 255-256), single-run DA results (Section 6.2.6).

*Wrong answer changes rating:* If the candidate insists CORAL "works" without acknowledging the statistical limitation, it suggests lack of rigour.

**3. "The bridging therapy artefact means your utility model systematically under-recommends the evidence-based treatment for dual-eligible patients. You identified this artefact but didn't fix it. Why did you submit a thesis with a known systematic error in the decision engine?"**

*Why this is hard:* It challenges the candidate's engineering judgement. The artefact is acknowledged (Section 11.2.2, p. 231-232) but not corrected.

*Specific evidence:* Section 11.2.2, Section 8.1.5 (the SICH penalty weight = 0.5).

*Wrong answer changes rating:* If the candidate cannot explain why the fix was non-trivial (requires clinical outcome data for calibration), or dismisses the clinical significance, it reveals shallow understanding of the decision-theoretic framework.

**4. "You describe your system as designed for South African district hospitals, but all your ML models were trained on US/European data, your clinical thresholds come from NINDS/ECASS/HERMES trials enrolling predominantly older white patients, and HIV co-infection — affecting 19% of South African stroke-age adults — is not modelled at all. In what meaningful sense is this system 'for South Africa' rather than a generic system with South African framing?"**

*Why this is hard:* It challenges the thesis title and framing. The SA-specific components are the transfer engine, offline capability, and clinical awareness — but the core science (ML models, clinical thresholds) is entirely imported.

*Specific evidence:* Section 11.5.8 (pp. 247-248), Section 11.5.12 (pp. 252-253).

*Wrong answer changes rating:* If the candidate claims the system accounts for SA population differences when it demonstrably doesn't, credibility is damaged.

**5. "Section 1.5 claims nine contributions and Section 11.7 claims ten. Your RQ5 combines ICH detection, domain adaptation, federated learning, and uncertainty quantification into a single research question. The contribution list includes both 'systematic ML comparison' and 'integration of ICH model into decision engine' as separate contributions. Is this thesis doing too many things superficially rather than fewer things deeply?"**

*Why this is hard:* It challenges scope management. The breadth is impressive but invites the question of whether depth was sacrificed.

*Specific evidence:* Chapter 1 Section 1.5, Chapter 11 Section 11.7, RQ5 (Section 1.4).

*Wrong answer changes rating:* If the candidate cannot articulate which components represent depth (ICH detection, decision engine evaluation) vs. breadth (FL, DA, CHW tool), it suggests insufficient reflection on the research contribution.

**6. "Your federated learning experiments partition a single dataset (RSNA) using Dirichlet allocation across five simulated sites. Real multi-site training involves different scanners, different labelling protocols, different class distributions, and different institutional workflows. How much of your FL result would survive contact with actual multi-hospital data?"**

*Why this is hard:* It challenges the ecological validity of the FL experiments. Simulated heterogeneity (label distribution) is the easiest form; real heterogeneity includes feature-level shift.

*Specific evidence:* Section 6.2.10 (FL results), Section 11.9.2 (acknowledging synthetic partitions).

*Wrong answer changes rating:* If the candidate claims FL results generalise to real multi-site deployment without qualification, it shows misunderstanding of the experimental limitations.

**7. "The triage engine achieved sensitivity 0.75 and specificity 0.47 on 35 synthetic cases. You describe this as 'moderate diagnostic performance' with a 'clinically preferable' over-triage bias. But sensitivity 0.75 means 25% of patients who need urgent transfer are missed. In a population where the consequence of missed LVO is permanent disability, is 0.75 sensitivity acceptable, and how does this compare to the published RACE sensitivity of 0.85?"**

*Why this is hard:* It challenges whether the triage performance is clinically adequate. The candidate discusses this (Section 11.2.3) but must defend the clinical acceptability.

*Specific evidence:* Section 8.10 (triage accuracy), Section 11.2.3 (pp. 232), Section 11.4.1 (pp. 238-239).

*Wrong answer changes rating:* If the candidate claims 0.75 is adequate without contextualising against published performance or acknowledging the synthetic case distribution, it shows poor clinical awareness.

**8. "Your entire evaluation uses synthetic cases — parameterised builder functions that produce internally consistent, guideline-aligned clinical variables. Real clinical data includes measurement noise (NIHSS kappa 0.66-0.77), temporal variation (BP fluctuating during assessment), missing data (onset time unknown in 25% of cases), and implausible combinations that suggest atypical aetiologies. How confident are you that your sensitivity analysis results and transition points would hold with real patient data?"**

*Why this is hard:* Section 11.5.10 acknowledges this (pp. 249-250) but the candidate must defend the methodology's validity despite the limitation.

*Specific evidence:* Section 11.5.1 (pp. 242), Section 11.5.10 (pp. 249-250).

*Wrong answer changes rating:* If the candidate claims synthetic evaluation is equivalent to clinical evaluation, the rating changes.

**9. "You propose a PhD extension with a cluster-randomised trial costing millions of Rand and taking 54 months across three work packages. Your primary outcome is thrombolysis rate increase from 5% to 15%. But your system cannot administer thrombolysis — it can only recommend it. What is your theory of change for how a software recommendation translates to a medical officer actually giving tPA, particularly when they may lack the confidence, training, or institutional support to do so?"**

*Why this is hard:* It probes implementation science understanding. The gap between "system recommends tPA" and "patient receives tPA" involves human, organisational, and systemic factors the thesis does not address.

*Specific evidence:* Section 11.9.4 (pp. 263-264), Section 11.9.8 (pp. 266-267).

*Wrong answer changes rating:* Unlikely to change rating, but a weak answer suggests the PhD proposal is aspirational rather than grounded.

**10. "Table 10.5 identifies seven risks with mitigations. But you have no empirical evidence that any mitigation is effective. For example, 'confidence scoring and specialist override' mitigates over-reliance, but you haven't tested whether clinicians actually attend to confidence scores or whether override rates are appropriate. Isn't your risk analysis purely theoretical?"**

*Why this is hard:* It challenges the IEC 62304-aligned documentation as potentially superficial compliance rather than substantive risk management.

*Specific evidence:* Section 10.6 (pp. 216-217), Table 10.5 (p. 217).

*Wrong answer changes rating:* Unlikely to change rating alone, but combined with other architectural-without-empirical questions, could suggest a pattern.

---

### Candidate's Likely Defence Strategy

**Must-Fix 1 (DA single-run results):**

*Best defence:* "The CQ500 evaluation set contains only 322 studies. With bootstrap resampling, the baseline CI is already [0.782, 0.881]. I acknowledge that the 1.0 pp CORAL improvement is within sampling variability. The contribution is not proving CORAL works, but establishing an experimental framework comparing five unsupervised DA methods on a clinically relevant domain shift. The finding that moment-matching outperforms adversarial and entropy-based approaches provides direction for future work with larger target datasets."

*Examiner follow-up:* "If you acknowledge the result may be noise, why did you report it without that caveat in the thesis text? And why didn't you run three seeds — a trivial computational cost compared to the training itself?"

**Must-Fix 2 (FL "statistically indistinguishable"):**

*Best defence:* "The FedAvg AUROC of 0.9776 falls numerically within the centralised model's bootstrap CI of [0.974, 0.976]. I use 'statistically indistinguishable' informally to mean 'no detectable performance gap at this sample size.' I agree the term implies a formal test that was not conducted. I will revise to 'numerically similar' and note the absence of a paired comparison."

*Examiner follow-up:* "The centralised CI was computed on the full test set. The FL model was evaluated on what subset? Were these the same patients? If not, the CI comparison is invalid — you're comparing confidence intervals from different populations."

**Must-Fix 3 (DP-SGD privacy budget):**

*Best defence:* "The privacy accounting uses Opacus's built-in RDP accountant. With σ=0.5 over 5 rounds of local training, the total cost is (ε=4.63, δ=10⁻⁵). I acknowledge this should be reported in standard format. The key finding is that the dominant privacy cost is not noise injection (only 1.5 pp from σ=0.5 to σ=2.0) but the required BatchNorm-to-GroupNorm architectural conversion (~20 pp drop from the centralised BatchNorm model)."

*Examiner follow-up:* "ε=4.63 is a relatively loose privacy guarantee. Apple's differential privacy implementations use ε≤8 per day, Google uses ε≤1 for individual records. What threat model does ε=4.63 protect against, and is this meaningful for medical imaging where a single CT scan may be identifiable?"

**Must-Fix 4 (Contribution count mismatch):**

*Best defence:* "The tenth contribution — the ischaemic stroke detection pipeline on ISLES 2022 — was added during the final write-up of Chapter 7. I failed to update the Chapter 1 list. The ISLES pipeline is a legitimate but modest contribution (baseline feasibility with AUROC 0.811 patient-level). I will add it to Chapter 1 for consistency."

*Examiner follow-up:* "Fair enough. But can you justify ten separate contributions for an MSc? Contributions 4 (ML comparison) and 9 (integration into decision engine) feel like one contribution: you trained models and used the best one. Similarly, Contribution 6 (regulatory documentation) is a byproduct of good engineering practice, not an independent research contribution."

**Must-Fix 5 (RQ3 partial answer):**

*Best defence:* "RQ3 asks about reliability on representative devices. The thesis demonstrates that the technical architecture supports offline operation — the PWA passes all browser-level criteria, the JavaScript engine produces identical outputs to the Python implementation, and background sync correctly defers and batches uploads. What remains unvalidated is reliability under real-world conditions: intermittent connectivity, battery constraints, browser memory pressure. I will add an explicit 'partially answered' qualifier wherever RQ3 is summarised."

*Examiner follow-up:* "If you knew from the start that you couldn't test on physical devices, why did you frame RQ3 around 'reliability' rather than 'feasibility'? The word 'reliable' implies empirical evidence of consistent operation."

---

### Summary Assessment

This is a strong MSc thesis that combines genuine technical depth (the decision engine, the ICH model evaluation, the clinical configuration system) with exceptional contextual awareness (South African healthcare constraints, regulatory frameworks, deployment barriers). The candidate demonstrates the ability to design complex systems, conduct systematic evaluation, engage critically with limitations, and identify concrete paths forward.

The primary weaknesses — absence of clinical validation, single-run DA experiments, and untested offline capability — are all honestly acknowledged. The corrections required are matters of precision and consistency rather than fundamental revision. The candidate is well prepared for a viva: the depth of self-criticism throughout the thesis leaves relatively few angles for examiners to exploit that haven't already been addressed.

The work represents a genuine contribution at the intersection of clinical decision support, medical imaging AI, and health systems engineering for resource-constrained settings. It provides a technical foundation and evaluation framework that could support the clinical validation studies necessary for real-world deployment.
