---
title: "Bridging the Gap: A Telestroke Decision Support System with Offline-Capable Mobile Triage for Resource-Constrained Settings in South Africa"
subtitle: "Masters Thesis Proposal"
author: "Jaime Kruger"
date: "February 2026"
titlepage: true
titlepage-color: "1a3c5e"
titlepage-text-color: "ffffff"
titlepage-rule-color: "ffffff"
titlepage-rule-height: 2
toc: true
toc-title: "Table of Contents"
colorlinks: true
fontsize: 11pt
geometry: margin=2.5cm
header-includes:
  - \usepackage{booktabs}
  - \usepackage{longtable}
  - \usepackage{array}
  - \usepackage{calc}
  - \usepackage{etoolbox}
  - \AtBeginEnvironment{longtable}{\small}
  - \renewcommand{\arraystretch}{1.3}
  - \setlength{\LTpre}{6pt}
  - \setlength{\LTpost}{6pt}
header-left: "Thesis Proposal"
header-right: "J. Kruger"
footer-left: "Masters in Computer Science"
---

## 1. Problem Statement

Stroke is a leading cause of death and disability worldwide, and South Africa faces a particularly acute crisis. The crude stroke incidence in rural South Africa is 244 per 100,000 person-years, with an estimated 33,500 strokes annually in rural populations alone (Maredza et al., BMC Neurology, 2015). Stroke mortality in rural areas reaches 114 per 100,000 person-years, with years of life lost comprising 91% of the disease burden. Treatment is profoundly time-sensitive: every 15-minute delay in reperfusion costs approximately 1.8 million neurons (Saver, 2006).

Two proven interventions exist -- IV thrombolysis (tPA, within 4.5 hours) and endovascular thrombectomy (EVT, within 6-24 hours for selected patients) -- but in South Africa, access to these treatments is catastrophically limited.

**The core problem is not the treatments; it is access to them.**

### The South African Context

- **Near-zero thrombolysis rates:** In a study of 232 stroke patients at a Johannesburg tertiary hospital, **0% received thrombolysis**. 81.3% of patients presented beyond the 4.5-hour treatment window, with a median time to ED presentation of **33 hours** (SAJR, 2014). Only 3.9% of patients received a CT scan within one hour of arrival.
- **Rural areas carry a disproportionate burden:** With just 20% of the national population, rural South Africa carries **at least half** of the country's stroke burden (Global Health Now, 2022). Most rural and district hospitals **lack CT scanners entirely**, preventing timely diagnosis and ruling out any possibility of thrombolysis.
- **No established telestroke networks:** While a 2024 global survey identified 254 telestroke networks across 67 countries, high-income countries concentrate 69% of them. South Africa lacks a formalised national telestroke network, and 30% of countries globally have no telestroke service at all (PMC, 2024).
- **Delayed presentation and fragmented pathways:** In one district hospital study, **80% of stroke patients presented late**, with a median delay of 24 hours from onset to arrival -- far exceeding the 4.5-hour window (UCT, 2023). Complex referral pathways, ambulance shortages (competing with trauma and obstetric emergencies), and low health literacy on stroke symptoms all contribute.
- **Specialist scarcity:** Neurologists are concentrated in major urban centres (Cape Town, Johannesburg, Bloemfontein, Gqeberha). Community hospitals rely on general practitioners and medical officers who may see stroke infrequently.

### The Opportunity

Despite these challenges, South Africa has a strong mobile infrastructure foundation:

- **82.5% smartphone penetration** nationally (Ubuy, 2024), with Samsung (48% market share) and Huawei (22%) dominating -- both Android-based, PWA-compatible.
- **99.5% 3G coverage** and **78% 4G coverage** nationally (Digital Development, 2024), though rural and informal settlement coverage is patchy.
- Growing adoption of mobile health tools, though barriers remain: unreliable connectivity, erratic power supply, high data costs, and digital literacy gaps (PLOS ONE, 2023; JMIR, 2024).

**No existing system addresses the full pathway** -- from prehospital triage with minimal inputs and intermittent connectivity, through community hospital decision-making with remote specialist support, to transfer optimisation that accounts for South Africa's long transport distances. This thesis proposes to build one.

### Broader Applicability

While grounded in the South African context, the system architecture addresses challenges common to resource-constrained settings globally -- rural areas in Sub-Saharan Africa, South and Southeast Asia, Latin America, and underserved rural regions in high-income countries. The design principles (offline-first, degraded-input triage, transfer-aware decisions) are transferable.

---

## 2. Research Questions

1. **RQ1:** How can a clinical decision support system be designed to operate across the stroke care continuum -- from prehospital triage with degraded inputs to in-hospital telestroke decision-making -- while maintaining evidence-based recommendations appropriate to the South African healthcare context?
2. **RQ2:** What is the impact of incorporating transfer time into treatment benefit calculations on the recommended treatment pathway for patients presenting at district and regional hospitals in South Africa, where transfer distances to tertiary centres can exceed 200 km?
3. **RQ3:** Can a Progressive Web Application (PWA) with offline-first architecture provide reliable stroke triage on devices and connectivity profiles typical of South African healthcare workers (Android smartphones, intermittent 3G/4G, data cost constraints)?
4. **RQ4:** How do simplified prehospital stroke scales (LAMS, RACE) compare in their downstream effect on triage disposition when integrated into an automated decision system, and which is most practical for South African emergency medical services?

---

## 3. Literature Review

The following areas require systematic review before and during implementation. Each section lists the key questions to answer, starting references, and how findings feed into the system design.

### 3.1 Stroke Treatment Guidelines and Decision Logic

**Questions to answer:**
- What are the current AHA/ASA (2019 and **2026**) and ESO (2021) guidelines for tPA and EVT eligibility?
- How do the 2026 guidelines expand EVT eligibility (lower ASPECTS thresholds, basilar artery, tenecteplase)?
- How do DAWN and DEFUSE-3 criteria define extended-window EVT eligibility?
- What evidence supports bridging therapy (tPA + EVT) vs. direct EVT?
- How is Tenecteplase (TNK) now endorsed as an alternative to alteplase?

**Key finding:** The AHA/ASA published updated guidelines in **January 2026** with significant changes: tenecteplase endorsed alongside alteplase, EVT expanded to ASPECTS 3+ (down from 6+), basilar artery EVT within 24 hours, and extended-window thrombolysis at 4.5--9 hours with imaging mismatch. These updates directly affect the decision engine eligibility criteria.

**Starting references:**
- AHA/ASA 2026 Guidelines (Stroke, January 2026) -- **newly published**
- AHA/ASA 2019 Guidelines (Powers et al., Stroke 2019)
- ECASS III (Hacke et al., NEJM 2008)
- DAWN Trial (Nogueira et al., NEJM 2018)
- DEFUSE-3 (Albers et al., NEJM 2018)
- EXTEND-IA TNK (Campbell et al., NEJM 2018)

**Feeds into:** Decision engine eligibility rules, benefit calculations, clinical parameter configuration.

### 3.2 Telestroke Systems and Remote Consultation

**Questions to answer:**
- What telestroke architectures exist (hub-and-spoke, network, ambulance-based)?
- What are documented outcomes of telestroke vs. no telestroke in community hospitals?
- What structured data exchange happens between spoke and hub?
- What are the failure modes and quality gaps in existing telestroke networks?
- **What is the current state of telestroke in South Africa?** Are there any pilot programmes? What infrastructure exists?
- How have other LMICs (India, Brazil, Nigeria) implemented telestroke, and what lessons apply to SA?

**Starting references:**
- Telemedicine networks for acute stroke: global coverage, gaps, opportunities (PMC, 2024)
- Application of Telemedicine in the Ambulance for Stroke Patients: systematic review (Cambridge, 2023)
- Feasibility and reliability of ambulance-based telestroke (Frontiers in Stroke, 2024)
- e-Stroke AI decision support in NHS (Frontiers in Neurology, 2024): showed 62-minute reduction in door-in-door-out time
- Towards universal health coverage for people with stroke in South Africa: a scoping review (BMJ Open, 2021)

**Feeds into:** Telestroke session model, spoke/hub UI design, transfer workflow.

### 3.3 Prehospital Stroke Scales

**Questions to answer:**
- What simplified scales exist (LAMS, RACE, FAST, CPSS, VAN, NIHSS-abbreviated)?
- What are their validated sensitivity/specificity for LVO detection?
- Which scale is most practical for paramedics and non-specialist clinicians?
- How do cutoff choices affect triage accuracy?

**Key data found so far:**
- **LAMS (>=4):** Sensitivity 0.65, Specificity 0.83, AUC 0.83 (meta-analysis, 2023). Earlier studies: sensitivity 0.81, specificity 0.89, AUC 0.854 (Nazliel et al., Stroke 2008).
- **RACE (>=5):** Sensitivity 0.85, Specificity 0.68, NPV 0.94, AUC 0.82 (Perez de la Ossa et al., Stroke 2014). Validated by US EMS in PREDICT study.

**Feeds into:** Triage engine scale inputs, LVO suspicion thresholds, clinical parameter configuration.

### 3.4 Mobile Health and Offline-First Architecture in South Africa

**Questions to answer:**
- What PWA/offline-first approaches have been deployed in healthcare, specifically in South Africa and Sub-Saharan Africa?
- What are the technical constraints imposed by the South African device landscape?
- What is the typical device profile of a South African paramedic, district hospital nurse, or community health worker?
- How have existing systems handled offline data sync, conflict resolution, and data cost minimisation?
- What are the specific connectivity patterns in SA rural areas (intermittent 3G vs. periodic Wi-Fi at clinics)?

**Key findings so far:**
- **South Africa: 82.5% smartphone penetration** nationally; Samsung (48%) and Huawei (22%) dominate -- both Android, PWA-compatible. 99.5% 3G coverage, 78% 4G (Digital Development, 2024).
- **But:** 47.9% of trial participants in Soweto were "hard to reach" by phone (JMIR, 2024). Rural connectivity is patchy, and 75% of hard-to-reach participants had changed their number at least twice.
- **Barriers:** High data costs, erratic power, digital literacy gaps (PLOS ONE Ghana 2023; JMIR Ethiopia 2024; BMC Health Services SA 2024).
- PWA with offline ML inference deployed for pneumonia triage in The Gambia (Frontiers in Public Health, 2021) -- neural network runs entirely in-browser after initial download. This precedent demonstrates the feasibility of offline clinical decision support on mobile devices in African healthcare settings.
- Community Health Toolkit (CHT): open-source offline-first PWA platform for community health workers in LMICs.
- **Design implications for SA:** App must work on mid-range Android (Samsung A-series, Huawei Y-series), minimise data usage (cache everything, sync only structured data not images), handle intermittent connectivity gracefully, and be usable with basic digital literacy.

**Feeds into:** PWA architecture, service worker design, JS triage engine, progressive disclosure UI, data cost optimisation.

### 3.5 Pre-Trained Medical Imaging Models

**Questions to answer:**
- What open-source, pre-trained models exist for ICH detection and LVO detection from CT?
- What are their validated performance metrics?
- Can they be integrated without retraining (inference only)?
- What preprocessing is required (DICOM handling, windowing)?

**Models identified so far:**
- **DeepBleed** (github.com/msharrock/deepbleed): 3D ICH segmentation, externally validated (medRxiv 2023), Docker support, pre-trained weights available. MIT-like license.
- **RSNA_ICH_DL** (github.com/juansecas/RSNA_ICH_DL): Multi-class ICH classification (5 subtypes), 92.1% sensitivity, trained on 25,000+ CT studies.
- **ICHdetection** (github.com/miguelaltuve/ICHdetection): ResNet-based ICH detection with published validation.
- **hemorrhage-detection** (github.com/JormaGorns/hemorrhage-detection): RNN+CNN approach, 94% recall.
- **MONAI Model Zoo**: 31+ pre-trained medical imaging models; brain MRI models available, CT-specific stroke models limited but framework supports easy integration.

**Decision:** Use DeepBleed (most validated, external validation published) for ICH detection. For LVO, no single off-the-shelf model exists; integrate LVO suspicion from clinical scales (LAMS/RACE) rather than imaging-based LVO detection. If an LVO model becomes available, the architecture supports plugging it in.

**Feeds into:** ML integration layer, model card documentation.

### 3.6 Stroke Care in South Africa (Context Chapter)

**Questions to answer:**
- What is the current stroke burden in South Africa (incidence, mortality, DALYs) by province and urban/rural?
- What is the structure of stroke care delivery (primary health clinics, district hospitals, regional hospitals, tertiary/academic centres)?
- Which SA hospitals currently offer thrombolysis? Which offer thrombectomy?
- What are the South African Stroke Society (SASS) guidelines, and how do they differ from AHA/ASA?
- What is the role of community health workers (CHWs) and Emergency Medical Services (EMS) in stroke?
- What policy initiatives exist (National Health Insurance, NHI) and how might they affect stroke care?

**Starting references:**
- Disease burden of stroke in rural SA: incidence, mortality, DALYs (Maredza et al., BMC Neurology, 2015): crude incidence 244/100k, mortality 114/100k in Agincourt
- Access to health care for people with stroke in SA: qualitative community perspectives (BMC Health Services Research, 2022)
- Towards universal health coverage for stroke in SA: scoping review (BMJ Open, 2021): 69.4% of studies in urban areas; significant rural research gap
- Shortfall in stroke care: ischaemic stroke care practices in a SA metropole (SAMJ, 2021)
- Early outcomes of thrombolysis in a SA tertiary centre (SAMJ, 2012)
- 0% thrombolysis rate in Johannesburg study; 81.3% presented beyond 4.5h window; median presentation 33 hours (SAJR, 2014)
- South African ischaemic stroke guideline (SAMJ, 2010)
- Strapped for Time and Resources: Fighting Stroke in Rural SA (Global Health Now, 2022)

**Feeds into:** Problem statement, system requirements (what's realistic at district vs. regional vs. tertiary level), UI design (what inputs are available at each level).

### 3.7 Regulatory and Safety Framework

**Questions to answer:**
- How is clinical decision support software classified (FDA, EU MDR, IMDRF/SaMD)?
- What does IEC 62304 require for medical device software lifecycle?
- What risk classification applies to a triage/recommendation tool?
- What documentation is needed for "FDA-ready architecture"?

**Starting references:**
- IMDRF SaMD WG/N81 (2024): Medical Device Software Considerations for Device and Risk Characterization
- IEC 62304:2006+A1:2015: Medical device software lifecycle
- EU MDCG 2019-11 (revised 2025): Qualification and classification of software
- FDA: Clinical Decision Support Software guidance (2022)

**Feeds into:** SRS, risk analysis, architecture decisions, documentation structure.

### 3.8 Transfer Decision-Making in Stroke Networks

**Questions to answer:**
- How is "drip-and-ship" (tPA at primary, transfer for EVT) compared to "mothership" (direct to comprehensive)?
- What is the evidence for benefit decay with transfer time?
- How do existing systems calculate whether transfer is worthwhile?
- What transfer time thresholds make EVT benefit negligible?
- **What are typical transfer distances and times in the South African context?** (e.g., Limpopo/Eastern Cape district hospital to Johannesburg/Cape Town tertiary centre)
- How does ambulance availability and road infrastructure in SA affect realistic transfer times?

**Starting references:**
- RACECAT trial (direct mothership vs. drip-and-ship)
- Holodinsky et al. (Stroke 2018): Modelling benefit of EVT with transfer time
- Milne et al. (Stroke 2020): Optimal routing decision models
- Strapped for Time and Resources: Fighting Stroke in Rural South Africa (Global Health Now, 2022)
- Access to acute stroke care: a description of stroke patients' journey to a district hospital (UCT, 2023)

**SA-specific considerations:** Transfer times in SA are often 2-4 hours by road ambulance from rural areas. Ambulance services compete with trauma and obstetric emergencies. The system must model these realistically -- a 3-hour transfer may render EVT benefit negligible, changing the recommendation to "tPA only if available."

**Feeds into:** Transfer logic in decision engine, transfer time penalty curve, clinical parameter configuration.

---

## 4. Proposed System Architecture

The platform is organised into three layers:

**Presentation Layer** -- Three mode-specific interfaces: (1) a mobile PWA for offline triage using simplified stroke scales; (2) a spoke/hub web interface for telestroke consultations; and (3) a standard web interface for comprehensive stroke centres.

**Decision Layer** -- A shared core decision engine providing tPA/EVT eligibility evaluation, benefit-risk calculations, transfer logic, triage logic, uncertainty quantification, and clinical step generation.

**Infrastructure Layer** -- FastAPI web framework, SQLite/PostgreSQL database, pre-trained ML model inference, service worker for offline capability, and evidence-based clinical parameter configuration.

### 4.1 Three Modes of Operation

**Mode 1 -- Mobile Triage**

- **Users:** EMS paramedic, primary health clinic nurse, community health worker
- **SA setting:** Ambulance in Limpopo, PHC in Eastern Cape, community setting
- **Inputs:** Simplified scale (LAMS/RACE/FAST), basic vitals, time since onset
- **Connectivity:** Offline or intermittent 3G
- **Output:** Triage disposition -- bypass to tertiary, nearest district hospital, or monitor

**Mode 2 -- Telestroke**

- **Users:** District/regional hospital medical officer + remote neurologist
- **SA setting:** District hospital (e.g., Mthatha) consulting tertiary centre (e.g., Groote Schuur, Charlotte Maxeke)
- **Inputs:** Clinical data, CT if available (many district hospitals lack CT)
- **Connectivity:** Online (required for hub consult; can fall back to phone)
- **Output:** Treatment recommendation, transfer decision, and hub review

**Mode 3 -- Standard**

- **Users:** Stroke team at comprehensive centre
- **SA setting:** Tertiary/academic hospital (Groote Schuur, Tygerberg, Charlotte Maxeke, Inkosi Albert Luthuli)
- **Inputs:** Full data including CT/CTA and labs
- **Connectivity:** Online
- **Output:** Full recommendation with benefit estimates

### 4.2 Key Technical Components

- **Triage engine** (Python + mirrored in JS for offline): Simplified decision logic using prehospital scales
- **Transfer logic**: Adjusts EVT benefit based on transport time; determines drip-and-ship vs. direct transfer
- **Pre-trained ICH model integration**: DeepBleed or RSNA_ICH_DL for hemorrhage detection (inference only, no training)
- **Progressive Web App**: Service worker, manifest, IndexedDB for offline case queue
- **Telestroke session management**: Spoke creates session, hub reviews, approves/overrides, finalises

---

## 5. Methodology

### 5.1 Software Engineering Methodology

- **Architecture**: Layered (API / decision / data), following IEC 62304 principles
- **Development**: Iterative, test-driven; pytest with clinical validation tests
- **Configuration**: All clinical parameters in YAML with evidence citations; no hardcoded thresholds
- **Documentation**: SRS, risk analysis, architecture doc, model card (regulatory-style)

### 5.2 Clinical Logic Validation

- **Unit tests**: Every eligibility criterion, every benefit calculation, every triage disposition
- **Scenario-based validation**: 50-200 synthetic cases spanning the clinical spectrum (straightforward tPA, EVT-only, bridging, conservative, transfer candidates, wake-up stroke, DOAC, degraded-input triage)
- **Ablation studies**: Systematically remove components (transfer logic, triage scales, uncertainty) and measure impact on recommendations
- **Sensitivity analysis**: Vary key inputs (time, NIHSS, transfer time, LAMS score) and observe recommendation stability

### 5.3 Triage Validation

- Compare LAMS vs. RACE vs. FAST for triage disposition agreement with full engine (simulated: run triage on degraded inputs, then full engine on complete inputs; measure agreement)
- Measure data quality impact: how much does adding vitals or age improve triage accuracy vs. scale-only?

### 5.4 Transfer Logic Validation

- Simulate primary-centre cases with varying transfer times (15, 30, 60, 90, 120 min)
- Measure: at what transfer time does the engine switch from "transfer for EVT" to "tPA only"?
- Compare against published models (Holodinsky et al., 2018)

### 5.5 Offline Capability Evaluation

- Test PWA offline reliability: install on device, disable network, run triage cases
- Measure sync correctness: create cases offline, reconnect, verify all cases synced without data loss
- Test on representative devices (low-end Android, mid-range, iOS) and browsers

---

## 6. Pre-Trained Model Integration Strategy

Rather than training models from scratch (which requires large, curated clinical cohorts), this project integrates **existing, validated, open-source models** for inference only.

### 6.1 Hemorrhage Detection

**DeepBleed** (github.com/msharrock/deepbleed)

- **Function:** 3D ICH segmentation from non-contrast CT
- **Validation:** Externally validated (medRxiv 2023)
- **Integration:** Docker or direct Python inference; output is ICH detected (yes/no) plus volume estimate

**RSNA\_ICH\_DL** (github.com/juansecas/RSNA\_ICH\_DL)

- **Function:** Multi-class ICH classification (5 subtypes)
- **Validation:** 92.1% sensitivity on RSNA dataset
- **Integration:** Alternative if DeepBleed is too resource-heavy; output is ICH subtype plus probability

**Decision engine integration**: If ICH detected with high probability, contraindicate thrombolysis and branch to hemorrhagic pathway. If uncertain, flag for human review.

### 6.2 LVO Detection

No single off-the-shelf LVO detection model with published validation and open weights exists at the time of writing. Strategy:

1. **Primary**: Use clinical scales (LAMS/RACE) for LVO suspicion in triage and telestroke modes
2. **Secondary**: If CTA is available, the system accepts manual LVO input or LVO probability from any external model
3. **Future**: Architecture supports plugging in an LVO model when one becomes publicly available (ONNX or PyTorch interface defined)

### 6.3 Integration Architecture

The imaging pipeline follows a four-stage process: (1) CT DICOM input is preprocessed with appropriate windowing and normalisation; (2) the pre-trained model (DeepBleed or RSNA_ICH_DL) performs inference; (3) structured outputs are produced (hemorrhage detected, probability, subtype); and (4) these outputs feed into the decision engine as a contraindication check.

All model outputs are treated as **advisory inputs** to the decision engine, not autonomous decisions. The system always flags model-derived inputs with a confidence indicator and recommends human verification.

---

## 7. Research Components and Timeline

### Phase 1: Literature Review and Design (Weeks 1--4)

| Research Task | Output | Duration |
|:------------------------------|:--------------------------|:---------|
| Stroke guidelines (AHA, ESO, DAWN, DEFUSE) | Lit review section; clinical parameters | 1 week |
| Telestroke systems and architectures | Lit review section; design requirements | 1 week |
| Prehospital scales (LAMS, RACE, FAST) | Lit review section; scale cutoffs | 0.5 weeks |
| Mobile health and offline PWA | Lit review section; PWA design | 0.5 weeks |
| Transfer decision-making models | Lit review section; penalty curve | 0.5 weeks |
| Pre-trained model survey (ICH, LVO) | Model card; integration plan | 0.5 weeks |
| Regulatory framework (IEC 62304, SaMD) | Risk analysis; SRS alignment | Ongoing |
| SA device landscape and connectivity | Design constraints document | 0.5 weeks |

### Phase 2: Core Development (Weeks 5--14)

| Task | Output | Duration |
|:-------------------------------------|:------------------------|:---------|
| Data models (triage, transfer, session) | Domain models module | 1 week |
| Triage engine (scales, degraded inputs) | Triage decision module | 1.5 weeks |
| Transfer logic in decision engine | Updated decision engine | 1.5 weeks |
| Pre-trained ICH model integration | ML inference module | 2 weeks |
| Triage API + mobile PWA + offline JS | API routes, PWA assets | 2.5 weeks |
| Telestroke API + spoke/hub UI | API routes, web templates | 2 weeks |
| Database persistence and sync | Data persistence layer | 1 week |
| Integration tests + clinical validation | Test suite | Ongoing |

### Phase 3: Evaluation (Weeks 15--18)

| Task | Output | Duration |
|:--------------------------------------|:--------------------------|:---------|
| Synthetic case generation (200+ cases) | Case dataset | 0.5 weeks |
| Ablation studies (component removal) | Results tables, figures | 1 week |
| Sensitivity analysis (key parameters) | Plots, sensitivity curves | 1 week |
| Triage vs. full engine agreement | Agreement metrics | 0.5 weeks |
| Offline PWA testing on devices | Test report | 0.5 weeks |

### Phase 4: Thesis Writing (Weeks 19--24)

| Task | Output | Duration |
|:--------------------------------------|:--------------|:---------|
| Introduction and problem statement | Chapter 1 | 0.5 weeks |
| Literature review | Chapter 2 | 1.5 weeks |
| System design and architecture | Chapter 3 | 1 week |
| Implementation | Chapter 4 | 1 week |
| Evaluation and results | Chapter 5 | 1 week |
| Discussion and conclusion | Chapters 6--7 | 1 week |
| Demo video and deployment | Deliverables | Ongoing |

---

## 8. Proposed Thesis Structure

1. **Introduction** -- Motivation (stroke burden, time-sensitivity, access disparities), problem statement, research questions, scope (research/education, not FDA-cleared), contributions
2. **Literature Review**
   - 2.1 Stroke pathophysiology and treatment (tPA, EVT, bridging, TNK)
   - 2.2 Clinical guidelines (AHA/ASA, ESO, SA Stroke Guidelines, DAWN/DEFUSE)
   - 2.3 Stroke care in South Africa (burden, infrastructure, district vs. tertiary, barriers)
   - 2.4 Telestroke systems (hub-and-spoke, outcomes, gaps, AI integration, LMIC experience)
   - 2.5 Prehospital stroke scales (LAMS, RACE, FAST -- validation, comparison, EMS applicability)
   - 2.6 Transfer decision-making (drip-and-ship vs. mothership, time-benefit models, SA distances)
   - 2.7 Mobile health in resource-constrained settings (PWA, offline-first, SA device landscape, data costs)
   - 2.8 Pre-trained models for stroke imaging (ICH detection, LVO detection, generalisability concerns)
   - 2.9 Clinical decision support software regulation (IEC 62304, SaMD, FDA CDS, SAHPRA)
3. **System Design and Architecture**
   - 3.1 Requirements (SRS summary, intended use)
   - 3.2 Architecture overview (three modes, layered design)
   - 3.3 Decision engine design (eligibility, benefit, transfer logic, triage logic)
   - 3.4 Pre-trained model integration (DeepBleed, inference pipeline)
   - 3.5 Telestroke workflow (spoke/hub, session lifecycle)
   - 3.6 Mobile triage PWA (offline-first, service worker, JS engine, sync)
   - 3.7 Risk analysis and safety controls
4. **Implementation**
   - 4.1 Technology stack and project structure
   - 4.2 Clinical parameters and evidence traceability
   - 4.3 Core decision engine implementation
   - 4.4 Triage engine and simplified scales
   - 4.5 Transfer logic and benefit adjustment
   - 4.6 Pre-trained model integration
   - 4.7 API, database, and telestroke session management
   - 4.8 Mobile PWA and offline capability
   - 4.9 Testing strategy (unit, integration, clinical validation)
5. **Evaluation**
   - 5.1 Synthetic case set
   - 5.2 Ablation studies (what components matter)
   - 5.3 Sensitivity analysis (transfer time, scale cutoffs, time)
   - 5.4 Triage accuracy (simplified vs. full engine agreement)
   - 5.5 Offline capability assessment
   - 5.6 Comparison with existing systems (e-Stroke, manual workflow)
6. **Discussion**
   - 6.1 Key findings
   - 6.2 Clinical implications for South African stroke care
   - 6.3 Applicability to other resource-constrained settings
   - 6.4 Limitations (no real patient data, synthetic validation, no user study, model generalisability)
   - 6.5 Threats to validity
   - 6.6 Future work (pilot at a SA district hospital, user study with SA clinicians/paramedics, SAHPRA regulatory pathway, integration with SA EMS dispatch, NHI alignment)
7. **Conclusion** -- Summary of contributions, answer to research questions
8. **References**
9. **Appendices** -- SRS, risk analysis, model card, clinical parameters with citations, API documentation

---

## 9. Expected Contributions

1. **A multi-modal clinical decision support system designed for the South African stroke care context** -- operating across the care continuum from prehospital triage (EMS, PHC) through district hospital telestroke to tertiary centre, with evidence-based logic and full audit trail.
2. **Transfer-aware decision logic for South African distances** -- incorporating realistic transport times (often 2-4+ hours) into treatment benefit calculations, supporting the critical "tPA here and transfer?" vs. "tPA only" decision at district hospitals.
3. **An offline-capable mobile triage tool** (PWA) designed for the South African device landscape (mid-range Android, intermittent 3G, data cost sensitivity) -- demonstrated to produce triage dispositions consistent with full-input evaluation.
4. **Integration of pre-trained open-source models** (ICH detection) into a clinical decision pipeline without requiring model training or large curated datasets -- addressing the reality that SA-specific imaging datasets are scarce.
5. **A telestroke session workflow** (spoke data entry at district hospital, engine-assisted recommendation, remote neurologist review and override at tertiary centre) that structures the remote consultation process -- relevant to building a future SA telestroke network.
6. **Regulatory-style documentation** (SRS, risk analysis, model card, architecture) demonstrating FDA/SAHPRA-ready software engineering practices per IEC 62304.
7. **A contextualised analysis of stroke care technology for resource-constrained settings** -- literature review and system design grounded in SA epidemiology, infrastructure, and health system realities, with broader applicability to LMICs.

---

## 10. Limitations and Scope

- **No real patient data**: All validation uses synthetic cases and published South African and international statistics. No IRB/ethics approval is sought; no patient data is collected.
- **No clinical deployment**: The system is for research and education. It is not SAHPRA-registered or FDA-cleared and must not be used for clinical decisions.
- **No user study**: Expert clinician evaluation (e.g., SA emergency physicians, neurologists, paramedics) is out of scope but is a strong candidate for future work.
- **Pre-trained models used as-is**: No retraining or fine-tuning. Model performance depends on the original training data (predominantly Western populations) and may not generalise to South African populations without further validation -- this is explicitly acknowledged as a limitation.
- **Simplified triage**: The mobile triage mode intentionally trades completeness for accessibility. It is a screening/routing tool, not a diagnostic tool.
- **Connectivity assumptions**: While designed for offline use, initial installation and periodic sync require some connectivity. The system does not solve the fundamental infrastructure gap (no CT, no ambulance).

---

## 11. Tools and Technologies

| Component | Technology | Rationale |
|:-------------|:------------------------------|:-------------------------------|
| Language | Python 3.11+ | FastAPI, PyTorch, MONAI ecosystem |
| Web framework | FastAPI | Async, auto-docs, Pydantic |
| Frontend | Jinja2 + vanilla JS | Lightweight, offline-capable |
| PWA | Service Worker, IndexedDB | Offline-first, no app store |
| Database | SQLite (dev) / PostgreSQL (prod) | Simple and portable |
| ML inference | PyTorch + MONAI | Pre-trained model compatibility |
| Testing | pytest, Hypothesis | Clinical logic verification |
| CI/CD | GitHub Actions | Automated tests and linting |
| Documentation | Markdown, OpenAPI | Version-controlled |

---

## 12. References (Starting Bibliography)

### Stroke Treatment and Guidelines
- AHA/ASA. "2026 Guideline for the Early Management of Patients With Acute Ischemic Stroke." *Stroke*. 2026. (Tenecteplase endorsed, EVT expanded to ASPECTS 3+, basilar artery EVT, extended-window thrombolysis)
- Powers WJ, et al. "Guidelines for the Early Management of Patients With Acute Ischemic Stroke." *Stroke*. 2019;50:e344-e418.
- Hacke W, et al. "Thrombolysis with alteplase 3 to 4.5 hours after acute ischemic stroke (ECASS III)." *NEJM*. 2008;359:1317-1329.
- Nogueira RG, et al. "Thrombectomy 6 to 24 hours after stroke with a mismatch between deficit and infarct (DAWN)." *NEJM*. 2018;378:11-21.
- Albers GW, et al. "Thrombectomy for stroke at 6 to 16 hours with selection by perfusion imaging (DEFUSE-3)." *NEJM*. 2018;378:708-718.
- Saver JL. "Time is brain -- quantified." *Stroke*. 2006;37:263-266.

### Telestroke
- Telemedicine networks for acute stroke: global coverage, gaps, opportunities. *PMC*. 2024.
- Application of Telemedicine in the Ambulance for Stroke Patients: systematic review. *Prehospital and Disaster Medicine*. 2023.
- Feasibility and reliability of ambulance-based telestroke. *Frontiers in Stroke*. 2024.
- e-Stroke AI decision support in NHS acute stroke centres. *Frontiers in Neurology*. 2024.

### Prehospital Scales
- Nazliel B, et al. "A brief prehospital stroke severity scale identifies ischemic stroke patients harboring persisting large arterial occlusions." *Stroke*. 2008;39:2264-2267. (LAMS)
- Perez de la Ossa N, et al. "Design and validation of a prehospital stroke scale to predict large arterial occlusion: the RACE scale." *Stroke*. 2014;45:87-91.
- LAMS meta-analysis. *Iranian Journal of Emergency Medicine*. 2023.

### Transfer Decision-Making
- Holodinsky JK, et al. "Drip and ship versus direct to comprehensive stroke centre." *Stroke*. 2018.
- Milne MSW, et al. "Optimal stroke patient routing decision models." *Stroke*. 2020.
- RACECAT trial. *NEJM*. 2022.

### Mobile Health and PWA
- PWA for pneumonia triage in The Gambia. *Frontiers in Public Health*. 2021.
- Healthcare workers' perspectives on mHealth in Ghana. *PLOS ONE*. 2023.
- mHealth barriers and enablers in Ethiopia. *JMIR*. 2024.
- GSMA Mobile Economy Sub-Saharan Africa. 2024.
- Community Health Toolkit (CHT). docs.communityhealthtoolkit.org.

### Pre-Trained Models
- DeepBleed: 3D ICH segmentation. github.com/msharrock/deepbleed. External validation: medRxiv 2023.
- RSNA ICH Detection (juansecas/RSNA_ICH_DL). 92.1% sensitivity.

### Regulatory
- IMDRF SaMD WG/N81 (2024). Medical Device Software Considerations.
- IEC 62304:2006+A1:2015. Medical device software lifecycle.
- FDA Clinical Decision Support Software guidance (2022).

### South Africa -- Stroke Care and Context
- Maredza M, et al. "Disease burden of stroke in rural South Africa: an estimate of incidence, mortality and disability adjusted life years." *BMC Neurology*. 2015;15:311. (Agincourt: incidence 244/100k, mortality 114/100k)
- Bryer A, et al. "South African ischaemic stroke guideline, 2010." *SAMJ*. 2011;101(1).
- Wasserman S, et al. "Towards universal health coverage for people with stroke in South Africa: a scoping review." *BMJ Open*. 2021;11:e049988.
- Rhoda A, et al. "Access to health care for people with stroke in South Africa: qualitative study of community perspectives." *BMC Health Services Research*. 2022;22:903.
- "Strapped for Time and Resources: Fighting Stroke in Rural South Africa." *Global Health Now*. 2022.
- Joubert J, et al. "Access to acute stroke care: stroke patients' journey to a district hospital." UCT Open Access. 2023. (80% presented late; median 24h delay)
- 0% thrombolysis rate in Johannesburg study; 81.3% beyond 4.5h; median 33h presentation. *SAJR*. 2014.
- "Shortfall in stroke care: ischaemic stroke care practices in a South African metropole." *SAMJ*. 2021.

### South Africa -- Mobile Health and Connectivity
- Smartphone penetration 82.5%; Samsung 48%, Huawei 22%. *Ubuy Research*. 2024.
- 99.5% 3G, 78% 4G coverage nationally. *Digital Development*. 2024.
- Mobile technology use in clinical research in SA: 47.9% hard to reach. *JMIR Formative Research*. 2024.
- Barriers and enablers for digital-linked diagnostics in SA. *BMC Health Services Research*. 2024.
- GSMA Mobile Economy Sub-Saharan Africa. 2024.

### Disparities (International)
- CDC. Disparities in Timely Access to Certified Stroke Care. 2025. (49M Americans beyond 60-min drive)
- Treatment Delays for AIS in Rural Arkansas ED. *PMC*. 2023.
