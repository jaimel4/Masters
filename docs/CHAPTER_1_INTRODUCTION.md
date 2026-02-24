# Chapter 1: Introduction

## 1.1 Background

Acute ischaemic stroke results from the sudden occlusion of a cerebral artery, producing a core of irreversibly damaged tissue surrounded by a penumbra of salvageable brain. The rate of neuronal loss is severe: approximately 1.9 million neurons are destroyed per minute of untreated large-vessel occlusion (Saver, 2006). Two proven reperfusion therapies exist. Intravenous thrombolysis with alteplase, established by the NINDS trial (National Institute of Neurological Disorders and Stroke rt-PA Stroke Study Group, 1995) and extended to 4.5 hours by the ECASS III trial (Hacke et al., 2008), dissolves the occluding clot pharmacologically. Endovascular thrombectomy (EVT), validated by five landmark trials in 2015 and pooled in the HERMES meta-analysis (Goyal et al., 2016), mechanically retrieves the clot from the cerebral artery with a number needed to treat (NNT) of 2.6 for reduced disability — one of the most effective treatments in acute medicine.

The evidence base continues to expand. The DAWN (Nogueira et al., 2018) and DEFUSE-3 (Albers et al., 2018) trials extended EVT eligibility to 24 hours using imaging-guided patient selection. In January 2026, the AHA/ASA published updated guidelines endorsing tenecteplase alongside alteplase, expanding EVT eligibility to ASPECTS scores of 3 or above, and recommending EVT for basilar artery occlusion (AHA/ASA, 2026).

The clinical evidence is robust and continues to strengthen. The barrier to improved stroke outcomes is not the treatments themselves — it is access to them.

---

## 1.2 The South African Stroke Care Crisis

South Africa faces a stroke care crisis characterised by high disease burden, near-complete absence of acute treatment, and structural barriers at every level of the health system.

### 1.2.1 Disease Burden

Approximately 75,000 South Africans experience a stroke each year (van Niekerk et al., 2021). In rural Mpumalanga province, the crude stroke incidence is 244 per 100,000 person-years, with stroke mortality of 114 per 100,000 person-years and 564,000 disability-adjusted life years (DALYs) attributable to stroke nationally (Maredza et al., 2015). Cerebrovascular disease ranks among the ten leading natural causes of death in every South African province (Statistics South Africa, 2025) and is the third leading cause of death among South African adults (Connor et al., 2022). Years of life lost comprise 91% of the rural stroke disease burden, reflecting a pattern of premature death rather than chronic disability.

### 1.2.2 Treatment Access

The most striking feature of South African stroke care is the near-complete absence of acute reperfusion therapy. In a retrospective review of 232 consecutive stroke patients at a Johannesburg tertiary hospital, 0% received intravenous thrombolysis (Khalema, Goldstein and Lucas, 2018). Of these patients, 81.3% presented beyond the 4.5-hour treatment window, with a median onset-to-arrival time of 33 hours. At a district hospital in the Western Cape, 80% of stroke patients presented late, with a median onset-to-arrival time of 24 hours (O'Meara, 2024). Pre-hospital delay — driven by low community awareness, lack of emergency transport, and complex referral pathways — was identified as the primary limiting factor.

### 1.2.3 Structural Barriers

South Africa's public health system operates on a four-tier model. Primary health clinics have no diagnostic imaging and no capacity for thrombolysis. District hospitals — the first point of hospital contact for most communities — mostly lack CT scanners and are staffed by medical officers rather than specialists. Regional hospitals may have CT capability but limited specialist access. Only a small number of tertiary and academic hospitals, concentrated in Cape Town, Johannesburg, and Durban, offer the full range of stroke diagnostics and specialist care, including endovascular thrombectomy (van Zyl et al., 2021).

The distribution of imaging equipment reinforces the urban-rural divide. Metropolitan areas have a CT utilisation rate of 21 studies per 1,000 population compared with 6 per 1,000 in rural areas (van Zyl et al., 2021). Neurologists are concentrated in a small number of urban tertiary centres, and the specialist-to-population ratio for neurology in the public sector is critically low (South African National Department of Health, 2023). For most district hospitals, the nearest neurologist is several hours away by road.

No telestroke network operates in South Africa. A global analysis identified 254 telestroke networks across 67 countries, but South Africa is not among them (Tunkl et al., 2025). The most recent South African stroke guideline was published in 2010 (Bryer et al., 2011), predating the entire EVT evidence base, the extended-window trials, the tenecteplase trials, and the 2026 AHA/ASA guideline update. This 15-year guideline gap means that clinicians at district hospitals — who may encounter stroke infrequently and lack specialist training — must navigate modern acute stroke care without a current national clinical framework.

Inter-hospital transfers by road ambulance range from approximately 30 minutes in urban settings to over 8 hours in remote rural areas (O'Meara, 2024). Ambulance services operate under severe resource constraints, competing with trauma, obstetric, and other medical emergencies. For many patients, the transfer time to a thrombectomy-capable centre exceeds the window in which EVT provides meaningful benefit.

### 1.2.4 The Opportunity

Despite these barriers, South Africa has a mobile infrastructure foundation that can support technology-enabled interventions. Smartphone penetration has reached 82.5% nationally, with Samsung (48%) and Huawei (22%) dominating — both Android-based and PWA-compatible (DataReportal, 2025; GSMA, 2024). Network coverage stands at 99.5% for 3G and 78% for 4G nationally (Digital Development, 2024), though rural coverage is less reliable than aggregate figures suggest. Progressive web application (PWA) technology enables offline-capable clinical tools that function on mid-range devices without requiring native app store distribution (MDN Web Docs, 2025), and precedent deployments in African healthcare settings — including a PWA for pneumonia triage in The Gambia (Anya et al., 2021) and the Community Health Toolkit for community health workers (Community Health Toolkit, 2025) — demonstrate the feasibility of offline clinical decision support on mobile devices.

No existing system addresses the full South African stroke care pathway. Commercial AI platforms such as Brainomix e-Stroke and Viz.ai require hospital-based CT angiography and cloud connectivity — resources unavailable at most South African facilities. No tool provides offline-capable triage for prehospital settings, integrates with a telestroke workflow for district hospitals, and incorporates transfer decision logic appropriate for South African distances.

---

## 1.3 Problem Statement

South African stroke patients die or suffer permanent disability not because effective treatments do not exist, but because the health system cannot deliver those treatments to the patients who need them. The barriers are structural: geographic distance from specialist centres, absence of telestroke infrastructure, outdated national guidelines, limited diagnostic imaging at district hospitals, and constrained ambulance resources. A clinical decision support system designed for this context must operate across the stroke care continuum — from the ambulance to the district hospital to the tertiary centre — and must function under the constraints that define the South African healthcare environment: degraded inputs, intermittent connectivity, long transfer distances, and non-specialist clinical users.

In this thesis, I present the design, implementation, and evaluation of such a system: a three-mode stroke decision support platform comprising a standard decision engine for tertiary hospitals, a prehospital triage engine delivered as an offline-capable progressive web application, and a telestroke module for hub-and-spoke remote consultation between district hospitals and specialist centres.

---

## 1.4 Research Questions

Four research questions guide this work.

**RQ1:** How can a clinical decision support system be designed to operate across the stroke care continuum — from prehospital triage with degraded inputs to in-hospital telestroke decision-making — while maintaining evidence-based recommendations appropriate to the South African healthcare context?

**RQ2:** What is the impact of incorporating transfer time into treatment benefit calculations on the recommended treatment pathway for patients presenting at district and regional hospitals in South Africa, where transfer distances to tertiary centres can exceed 200 km?

**RQ3:** Can a Progressive Web Application with offline-first architecture provide reliable stroke triage on devices and connectivity profiles typical of South African healthcare workers (Android smartphones, intermittent 3G/4G, data cost constraints)?

**RQ4:** How do simplified prehospital stroke scales (LAMS, RACE) compare in their downstream effect on triage disposition when integrated into an automated decision system, and which is most practical for South African emergency medical services?

**RQ5:** How do classical machine learning approaches compare with deep convolutional neural networks for automated intracranial haemorrhage detection on non-contrast CT, and what detection accuracy is achievable when a model trained on a public benchmark dataset is integrated into a clinical decision support system?

---

## 1.5 Scope and Limitations

The system is developed for **research and educational purposes only**. It is not registered with SAHPRA, the FDA, or any other regulatory authority, and must not be used to make treatment decisions for real patients. All evaluation uses synthetic cases; no real patient data was collected or used, and no ethics approval was required.

The system encodes treatment guidelines and clinical thresholds from published international evidence, primarily the AHA/ASA 2019 and 2026 guidelines. It does not constitute an updated South African stroke guideline, nor is it intended to replace the clinical judgement of treating physicians. All recommendations are advisory and must be verified by a qualified clinician before any clinical action is taken.

The AI models integrated into the system are optional, advisory components. The ICH detection model was trained on the RSNA 2019 Intracranial Hemorrhage Detection Challenge dataset, externally validated on the CQ500 dataset, and integrated into the decision engine with characterised performance metrics. The ethical dimensions of AI-assisted clinical decision support — including algorithmic bias, equity of access, and the transparency obligations that arise when automated recommendations influence treatment — are discussed in Chapter 2. Because the system processes no real patient data, the Protection of Personal Information Act (POPIA) compliance requirements are not directly triggered, but the architectural provisions for data protection that would apply in a clinical deployment are noted in the system design.

I developed the project as a single researcher for a masters thesis. No multi-site development, peer code review by a clinical informatics team, or user study with clinicians was conducted. These limitations are discussed in detail in Chapter 6 and addressed as future work in Chapter 7.

---

## 1.6 Contributions

This thesis makes seven contributions.

1. **A multi-modal clinical decision support system** designed for the South African stroke care context, operating across the care continuum from prehospital triage through district hospital telestroke to tertiary centre decision support, with evidence-based logic and a complete audit trail.

2. **Transfer-aware decision logic** that incorporates realistic South African transport times into EVT benefit calculations, supporting the critical decision at district hospitals of whether to treat in place or transfer for thrombectomy.

3. **An offline-capable mobile triage tool** built as a Progressive Web Application for the South African device landscape (mid-range Android, intermittent 3G), demonstrated to produce triage dispositions consistent with full-input evaluation.

4. **A systematic comparison of classical machine learning and deep learning approaches** for automated ICH detection on the RSNA 2019 benchmark dataset, demonstrating the performance characteristics of handcrafted-feature classifiers (SVM, logistic regression, random forest) versus a transfer-learned ResNet-50 with multi-window CT input, and establishing the accuracy achievable by a single-GPU training pipeline on a standard benchmark.

5. **A telestroke session workflow** that structures the remote consultation process between district hospitals (spokes) and tertiary centres (hubs), including specialist override with mandatory rationale documentation.

6. **Regulatory-style documentation** following IEC 62304 principles, including a Software Requirements Specification, risk analysis, architecture documentation, and model card, demonstrating the engineering practices necessary for eventual regulatory review.

7. **A systematic evaluation methodology** comprising 208 synthetic cases, ablation studies, sensitivity analyses, and triage-to-engine agreement analysis that characterises the system's behaviour and identifies its principal strengths and limitations.

8. **External validation of the trained ICH detection model** on the CQ500 dataset (491 CT scans from a different institution and scanner population), quantifying the generalisability gap and providing evidence for the domain shift discussion relevant to South African deployment.

9. **Integration of the best-performing trained model** into the existing decision engine, replacing the inference-only stub with a model whose sensitivity, specificity, and failure modes are characterised, and measurement of the downstream impact on decision engine recommendations through re-running the ablation study with real ICH detection versus the previous stub.

---

## 1.7 Thesis Structure

The remainder of this thesis is organised as follows.

**Chapter 2: Literature Review** reviews the clinical foundations of acute stroke treatment, the South African stroke care landscape, telestroke network architectures and implementation science frameworks for technology adoption, prehospital stroke scales, transfer decision-making models, progressive web application technology, pre-trained deep learning models for stroke imaging, the regulatory frameworks governing clinical decision support software, evaluation methodology for clinical decision support systems, and the ethical considerations surrounding AI-assisted clinical tools. The chapter synthesises the evidence base and identifies three thematic categories of critical gaps — infrastructure and guideline deficits, validation deficits, and system integration deficits — that motivate and frame the system design.

**Chapter 3: System Design** describes the architecture of the three-mode system, deriving requirements from the literature review findings and presenting the domain models, decision engines, telestroke workflow, clinical configuration layer, machine learning integration, progressive web application design, data persistence, and safety controls.

**Chapter 4: Implementation** details the concrete realisation of the system design in code, covering data validation patterns, decision engine algorithms with benefit calculation formulas, the dual-language triage engine (Python and JavaScript), the machine learning training pipeline for ICH detection (preprocessing, augmentation, training loop, hyperparameter tuning), the API layer, the repository pattern for persistence, the testing strategy, and continuous integration practices.

**Chapter 5: Evaluation** presents the results of a structured evaluation using 208 synthetic cases across four stages: case set construction and characterisation, ablation studies that isolate the contribution of individual engine components, sensitivity analysis that maps the response of each engine to continuous parameter variation, and triage-to-engine agreement analysis. The chapter also includes ICH model evaluation on the RSNA 2019 test set and external validation on CQ500, offline capability assessment, and a feature comparison with existing commercial systems.

**Chapter 6: Discussion** interprets the evaluation results in the context of the literature, discusses clinical implications for South Africa — including decision support without CT angiography, transfer thresholds, triage trade-offs, and the bridging of the guideline gap — and addresses the limitations of the work.

**Chapter 7: Conclusion** summarises the contributions, revisits each research question with the findings from the evaluation, identifies directions for future work, and offers closing remarks.
