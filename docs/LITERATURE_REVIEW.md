# Chapter 2: Literature Review

This chapter reviews the existing literature across the domains relevant to the design and implementation of a telestroke decision support system with offline-capable mobile triage for resource-constrained settings. The review begins with the clinical foundations of acute stroke treatment, including the landmark trials and evolving guidelines that define the decision logic any such system must encode. It then examines the South African stroke care landscape, characterising the disease burden, healthcare system structure, and access barriers that motivate this work. Subsequent sections review telestroke network architectures and the emerging role of artificial intelligence within them; prehospital stroke scales used for field triage; and the evidence base for transfer decision-making models. The review then turns to the technical foundations: progressive web application (PWA) architecture for offline-first mobile health tools, pre-trained deep learning models for stroke imaging, and the regulatory frameworks governing clinical decision support software. The chapter concludes by synthesising the key research gaps that this thesis seeks to address.

---

## 2.1 Stroke Pathophysiology and Acute Treatment

### 2.1.1 The Time-Sensitivity of Reperfusion

Acute ischaemic stroke results from the sudden occlusion of a cerebral artery, producing a core of irreversibly damaged tissue surrounded by a penumbra of hypoperfused but potentially salvageable brain. The rate of neuronal loss is severe: Saver (2006) estimated that approximately 1.9 million neurons, 14 billion synapses, and 12 km of myelinated fibres are destroyed per minute of untreated large-vessel occlusion. This biological reality underpins the clinical imperative that "time is brain" and drives the design of every acute stroke pathway, from prehospital triage through to endovascular reperfusion.

### 2.1.2 Intravenous Thrombolysis

Intravenous thrombolysis with alteplase (recombinant tissue plasminogen activator, rt-PA) became the standard of care for acute ischaemic stroke following the NINDS rt-PA Stroke Study (National Institute of Neurological Disorders and Stroke rt-PA Stroke Study Group, 1995), which demonstrated improved functional outcomes at 90 days when treatment was administered within 3 hours of symptom onset. The ECASS III trial (Hacke et al., 2008) subsequently extended the treatment window to 4.5 hours, showing a modest but statistically significant benefit (52.4% favourable outcome vs. 45.2% with placebo; odds ratio 1.34, 95% CI 1.02--1.76). Alteplase is administered at a dose of 0.9 mg/kg, with 10% given as an initial intravenous bolus followed by the remaining 90% infused over 60 minutes.

Key contraindications to intravenous thrombolysis, as codified in the AHA/ASA 2019 guidelines (Powers et al., 2019), include systolic blood pressure exceeding 185 mmHg or diastolic blood pressure exceeding 110 mmHg, INR greater than 1.7, platelet count below 100,000/μL, blood glucose below 50 mg/dL, active internal bleeding, and history of intracranial haemorrhage. These criteria form the foundation of the eligibility logic in any clinical decision support system for stroke.

The WAKE-UP trial (Thomalla et al., 2018) demonstrated that intravenous thrombolysis can benefit patients with unknown time of onset, provided that MRI demonstrates a mismatch between a visible lesion on diffusion-weighted imaging (DWI) and no corresponding signal change on fluid-attenuated inversion recovery (FLAIR), suggesting that the stroke occurred within the preceding 4.5 hours.

### 2.1.3 Tenecteplase as an Alternative Thrombolytic

Tenecteplase (TNK) is a genetically modified variant of alteplase with higher fibrin specificity, a longer half-life, and the critical practical advantage of single intravenous bolus administration at a dose of 0.25 mg/kg, compared with the 60-minute infusion required for alteplase. Three major randomised controlled trials have now established its non-inferiority to alteplase for acute ischaemic stroke.

The AcT trial (Menon et al., 2023) was a large pragmatic randomised controlled trial that demonstrated tenecteplase was non-inferior to alteplase for functional outcome at 90 days. A secondary analysis showed that each 30-minute reduction in onset-to-needle time was associated with a 1.8% increase in the probability of achieving a favourable 90-day outcome (modified Rankin Scale 0--1), with no difference between the two thrombolytics in this time-dependency relationship.

The TASTE trial, published in The Lancet Neurology in June 2024, was a multicentre, randomised, controlled, phase 3 non-inferiority trial comparing tenecteplase with alteplase in patients selected by perfusion imaging within 4.5 hours of ischaemic stroke onset, further strengthening the evidence base. The ATTEST-2 trial, also published in The Lancet Neurology in October 2024, confirmed non-inferiority of tenecteplase to alteplase within the 4.5-hour window in an open-label randomised design.

The single-bolus administration of tenecteplase has particular significance for resource-constrained settings, where infusion pumps may be unavailable, nursing staff may be limited, and rapid treatment and transfer ("drip-and-ship") workflows demand simplicity. The AHA/ASA 2026 guidelines (discussed below) now formally endorse tenecteplase alongside alteplase.

### 2.1.4 Endovascular Thrombectomy

Endovascular thrombectomy (EVT) involves the mechanical retrieval of an occluding thrombus from a large cerebral artery using a stent retriever or aspiration catheter, guided by catheter angiography. In 2015, five landmark randomised controlled trials -- MR CLEAN (Berkhemer et al., 2015), ESCAPE (Goyal et al., 2015), EXTEND-IA (Campbell et al., 2015), SWIFT PRIME (Saver et al., 2015), and REVASCAT (Jovin et al., 2015) -- collectively demonstrated the superiority of EVT plus standard medical care over standard care alone for anterior circulation large-vessel occlusion (LVO) within 6 hours of symptom onset.

The HERMES collaboration (Goyal et al., 2016) pooled individual patient data from all five trials, comprising 1,287 patients. The meta-analysis demonstrated a number needed to treat (NNT) of 2.6 for reduced disability on the modified Rankin Scale (mRS) at 90 days, and an NNT of 5 for achieving functional independence (mRS 0--2). No significant differences were observed in symptomatic intracranial haemorrhage or mortality between EVT and control groups. This pooled analysis, published in The Lancet, established EVT as one of the most effective treatments in acute medicine.

A companion analysis by Saver et al. (2016), published in JAMA, specifically characterised the time-dependency of EVT benefit, demonstrating that delays in treatment are associated with progressively diminishing returns, reinforcing the need for systems that minimise onset-to-reperfusion time.

### 2.1.5 Extended-Window Thrombectomy

Two subsequent trials extended EVT eligibility beyond 6 hours using advanced imaging-based patient selection. The DAWN trial (Nogueira et al., 2018) enrolled patients between 6 and 24 hours after last known well using a clinical-imaging mismatch criterion: a disproportionately severe neurological deficit relative to the volume of ischaemic core on CT perfusion or MRI diffusion imaging. EVT achieved functional independence (mRS 0--2) in 49% of patients compared with 13% in the control group -- an absolute difference of 36 percentage points.

The DEFUSE-3 trial (Albers et al., 2018) enrolled patients between 6 and 16 hours using perfusion imaging mismatch criteria: an ischaemic tissue-to-infarct volume ratio of at least 1.8, with an initial infarct volume of less than 70 mL. Functional independence was achieved in 45% of EVT patients versus 17% of controls, with lower 90-day mortality (14% vs. 26%). Notably, both DAWN and DEFUSE-3 used RAPID AI software (iSchemaView) for automated perfusion analysis and patient selection, establishing a precedent for AI-assisted clinical decision-making in acute stroke.

### 2.1.6 The 2026 AHA/ASA Guideline Update

In January 2026, the American Heart Association and American Stroke Association published a comprehensive update to the guidelines for early management of acute ischaemic stroke (AHA/ASA, 2026). Several changes are directly relevant to the design of a clinical decision support system.

First, the guidelines now endorse the use of either alteplase or tenecteplase for intravenous thrombolysis within 4.5 hours, based on the cumulative evidence from the AcT, TASTE, and ATTEST-2 trials. Second, EVT eligibility has been significantly expanded: within 6 hours of onset, EVT is now recommended for patients with ASPECTS scores of 3--10 (previously 6--10), and is deemed reasonable even for ASPECTS 0--2 provided there is no significant mass effect (Class I recommendation). For the extended window of 6--24 hours, patients with ASPECTS 3--5 are now eligible under imaging-guided selection criteria. Third, EVT for basilar artery occlusion now carries a strong recommendation within 24 hours for patients with NIHSS of 10 or greater. Fourth, extended-window intravenous thrombolysis between 4.5 and 9 hours from onset is supported for select patients demonstrating DWI-FLAIR mismatch or perfusion mismatch on advanced imaging. Fifth, for patients presenting with non-disabling stroke symptoms within 4.5 hours, dual antiplatelet therapy is now preferred over thrombolysis. Finally, mobile stroke units receive formal guideline recognition for the first time.

### 2.1.7 International and South African Guideline Context

The European Stroke Organisation (ESO) guidelines, most recently updated in 2021, broadly align with the AHA/ASA 2019 recommendations but adopt more conservative positions on extended-window thrombolysis and place greater emphasis on CT perfusion for patient selection (Berge et al., 2021).

The most recent South African ischaemic stroke guideline was published in 2010 (Bryer et al., 2011). This guideline predates the entire EVT evidence base, the extended-window trials (DAWN, DEFUSE-3), the tenecteplase trials, and the concept of imaging-guided patient selection. It does not address thrombectomy, extended-window thrombolysis, or tenecteplase. This 15-year guideline gap represents a significant challenge for South African clinicians, who must navigate modern stroke care without a current national clinical framework, and underscores the value of a decision support system that encodes up-to-date, evidence-based treatment criteria.

---

## 2.2 Stroke Care in South Africa

### 2.2.1 Disease Burden

South Africa faces a substantial and growing stroke burden. The most rigorous epidemiological data comes from the Agincourt Health and Socio-Demographic Surveillance System (HDSS) in rural Mpumalanga province, where Maredza et al. (2015) reported a crude stroke incidence of 244 per 100,000 person-years, stroke mortality of 114 per 100,000 person-years, and 564,000 disability-adjusted life years (DALYs) attributable to stroke nationally. An estimated 33,500 strokes occur annually in rural South African populations alone, with years of life lost comprising 91% of the rural stroke disease burden, reflecting a pattern of premature death rather than chronic disability.

Nationally, approximately 75,000 South Africans experience a stroke each year (Wasserman et al., 2021). Cerebrovascular disease is among the ten leading natural causes of death in every South African province, as documented in Statistics South Africa's mortality report for 2021 (Statistics South Africa, 2025, Table 4.10). It ranks as the third leading cause of death among South African adults, after tuberculosis and HIV/AIDS-related conditions (Connor et al., 2022; Global Health Now, 2022).

### 2.2.2 Provincial Variation and Data Gaps

Despite the national significance of stroke, provincial-level epidemiological data remains sparse and geographically biased. A scoping review by Wasserman et al. (2021), published in BMJ Open, analysed 80 South African stroke studies and found that 52.5% originated from the Western Cape and 69.4% were conducted in urban settings. Entire provinces -- particularly Mpumalanga, North West, Northern Cape, and Limpopo -- are almost entirely unrepresented in the stroke care literature, except for the Agincourt HDSS demographic surveillance data. The Free State is represented primarily by a single clinical audit of stroke care at National District Hospital in Bloemfontein (Bronkhorst and van Zyl, 2023), which documented limited access to thrombolysis and delayed presentation patterns consistent with national trends. South Africa has no national stroke registry, meaning that population-level treatment rates, outcomes, and temporal trends cannot be reliably tracked (Wasserman et al., 2021).

### 2.2.3 Treatment Access and Delays

The most striking feature of South African stroke care is the near-complete absence of acute reperfusion therapy. In a study of 232 consecutive stroke patients presenting to a Johannesburg tertiary hospital, 0% received intravenous thrombolysis (Dyers et al., 2014). Of these patients, 81.3% presented beyond the 4.5-hour treatment window, with a median time from symptom onset to emergency department arrival of 33 hours. Only 3.9% received a CT scan within one hour of arrival.

These findings are not isolated. At Mitchells Plain Hospital, a district-level facility in the Western Cape, Joubert et al. (2023) found that only 13% of ischaemic stroke patients presented within the 4.5-hour thrombolysis window, with a median onset-to-arrival time of 24 hours (interquartile range 12--72 hours). Eighty percent of patients presented late. Pre-hospital delay was identified as the primary limiting factor, driven by low community awareness of stroke symptoms, lack of emergency transport, and complex referral pathways.

### 2.2.4 Healthcare System Structure

South Africa's public health system operates on a four-tier model. Primary health clinics (PHCs) are the first point of contact for most communities but have no diagnostic imaging and no capacity for thrombolysis. District hospitals provide basic inpatient services but most lack CT scanners and are staffed by medical officers rather than specialists. Regional hospitals may have CT capability and limited specialist access. Only tertiary and academic hospitals -- concentrated in a small number of urban centres including Groote Schuur Hospital (Cape Town), Charlotte Maxeke Johannesburg Academic Hospital, Inkosi Albert Luthuli Central Hospital (Durban), and Tygerberg Hospital (Cape Town) -- offer the full range of stroke diagnostics (CT, CTA, MRI) and specialist neurological care. Endovascular thrombectomy is available at very few centres nationally.

### 2.2.5 Diagnostic Imaging Disparities

The distribution of diagnostic imaging equipment reflects and reinforces the urban-rural divide. An analysis of public-sector radiological resources in the Western Cape (Kharsa et al., 2021) found that metropolitan areas had a CT utilisation rate of 21 studies per 1,000 population compared with 6 per 1,000 in rural areas -- a more than three-fold disparity. Although rural areas paradoxically had more imaging facilities per capita (19--20 per million population vs. 11 per million in metropolitan areas), they had less than half the imaging personnel (53 vs. 112 per million), limiting effective utilisation. This personnel-equipment mismatch is a critical barrier: even where CT scanners exist, the workforce to operate them and interpret results may not be available outside business hours.

### 2.2.6 Specialist Distribution

Neurologists in South Africa are heavily concentrated in urban tertiary centres in the Western Cape, Gauteng, KwaZulu-Natal, and the Eastern Cape (Gqeberha and East London). The 2030 Human Resources for Health Strategy (South African National Department of Health, 2023) acknowledges persistent inequity in specialist distribution between public and private sectors and between urban and rural areas. The specialist-to-population ratio for neurology remains critically low by international standards, particularly in the public sector (South African National Department of Health, 2023). For most district hospitals, the nearest neurologist may be several hours away by road.

### 2.2.7 Absence of Telestroke Infrastructure

A global analysis of telemedicine networks for acute stroke, published in 2024, identified 254 telestroke networks across 67 countries, with high-income countries accounting for 69% of these networks (Bladin et al., 2024). South Africa is not among the countries with a formalised telestroke programme. No national or provincial telestroke network currently operates in the country, despite the convergence of factors that make such a network essential: vast geographic distances, concentration of specialists in a few urban centres, and a large population of stroke patients presenting at facilities without the expertise to manage them. This gap represents both a critical deficiency in the current care pathway and a primary motivation for the system proposed in this thesis.

---

## 2.3 Telestroke Systems and Remote Consultation

### 2.3.1 Hub-and-Spoke Network Architecture

Telestroke networks extend specialist stroke expertise to underserved facilities through telemedicine technology. The predominant model is the hub-and-spoke architecture, in which one or more comprehensive stroke centres (hubs) provide remote consultation to community or district hospitals (spokes) via real-time video, CT image sharing, and structured clinical assessment (Schwamm et al., 2009). Three primary operational models have been described in the literature.

In the drip-and-ship model, patients present to a spoke hospital where a remote specialist assesses them via telestroke, intravenous thrombolysis is administered if appropriate, and the patient is subsequently transferred to the hub for endovascular thrombectomy if indicated. In the mothership (direct-to-centre) model, patients with suspected LVO bypass the nearest spoke and are transported directly to a thrombectomy-capable hub. A third model, the flying or driving interventionalist, involves the specialist travelling to the spoke to perform the procedure on-site; however, few clinical trials have evaluated this approach and it remains uncommon (Ringleb et al., 2023).

### 2.3.2 Evidence on Transport Model Comparison

A systematic review and meta-analysis of mothership versus drip-and-ship strategies found generally equivalent clinical outcomes, with neither model demonstrating clear superiority across all settings (Milne et al., 2022). The choice of model appears to be context-dependent, driven by local geography, transfer distances, and available infrastructure.

Recent evidence supports the feasibility of optimised drip-and-ship workflows. Psychogios et al. (2025) evaluated an integrated drip-and-ship model in the Journal of NeuroInterventional Surgery and found that onset-to-CTA times were comparable to the mothership approach (232 vs. 255.5 minutes) while significantly outperforming traditional drip-and-ship (305 minutes). The door-to-puncture time was shortest in the integrated model (98 minutes vs. 132 minutes for mothership).

The RACECAT trial (Perez de la Ossa et al., 2022) was the first randomised clinical trial directly comparing direct transportation to a thrombectomy-capable centre versus initial transport to the nearest local stroke centre in nonurban areas of Catalonia. The trial provided evidence that both strategies can achieve acceptable outcomes in nonurban settings, with the optimal approach depending on local distances and transfer logistics.

A 2025 German study examining distance-dependent outcomes found that direct-to-centre admission achieved flow restoration 88 minutes faster than drip-and-ship (213 vs. 301 minutes), but 90-day clinical outcomes showed no significant difference overall, with the exception of patients living within 10 km of the comprehensive centre.

### 2.3.3 Telestroke Evidence Quality

The reliability of telestroke consultations has been rigorously evaluated. Remote review of brain CT scans and National Institutes of Health Stroke Scale (NIHSS) assessments by stroke specialists via telemedicine carries Class I, Level A evidence for reliability, the highest level of clinical evidence (AHA/ASA, 2019). This means the evidence base supports telestroke as a reliable method for specialist assessment comparable to bedside evaluation.

### 2.3.4 Artificial Intelligence Integration in Telestroke

A significant development in telestroke is the integration of AI-powered decision support tools that automate imaging analysis, accelerate workflows, and support clinical decision-making at both hub and spoke. Three systems illustrate the current state of the art.

**Brainomix e-Stroke Suite.** The e-Stroke platform comprises three specialised AI modules. e-ASPECTS automatically detects early ischaemic change in the middle cerebral artery territory, achieving 77.0% accuracy for ischaemic stroke identification in real-world validation (Bouslama et al., 2024). e-CTA detects large-vessel occlusions with 91.5% accuracy and provides automated collateral assessment using the CTA Collateral Score (CTA-CS), which predicts thrombectomy response and can guide patient selection up to 12 hours from symptom onset (Brainomix, 2024). e-CTP estimates core infarct and ischaemic penumbra volumes, with strong correlations (Spearman rho = 0.804--0.979) against alternative commercial software (Bouslama et al., 2024). The suite generates visual reports including maximum intensity projections (MIPs), heat maps showing collateral differences between hemispheres, and multi-planar reconstructions for intervention planning, with an average processing time of approximately 4 minutes. Deployment across NHS acute stroke centres in the United Kingdom was associated with a 62-minute reduction in door-in-door-out (DIDO) time and significantly reduced door-to-referral times (Lumley et al., 2024).

**Viz.ai Viz LVO.** Viz LVO is an FDA-cleared AI platform deployed in over 1,700 hospitals globally. The system analyses CT angiography images and sends automated alerts for suspected large-vessel occlusions, with a median time to alert of approximately 11 minutes (Hassan et al., 2023). In real-world performance studies, Viz LVO demonstrates sensitivity of 83--85%, specificity of 89--91%, and negative predictive value of 96--98% (Hassan et al., 2023). Most false negatives involve M2 (distal middle cerebral artery) occlusions. Implementation has been associated with 73% faster time-to-treatment decisions and a 2.5-day reduction in hospital length of stay (Viz.ai, 2024). The platform includes Viz 3D CTA, which provides AI-enhanced three-dimensional imaging of the neurovasculature with automated bone and venous noise removal.

**RAPID AI (iSchemaView).** RAPID is the most established AI platform for CT perfusion analysis. It was the automated imaging analysis tool used for patient selection in both the DAWN (Nogueira et al., 2018) and DEFUSE-3 (Albers et al., 2018) trials, giving it a unique role in establishing the evidence base for extended-window thrombectomy. RAPID generates automated maps of ischaemic core (cerebral blood flow < 30% of normal) and penumbra (Tmax > 6 seconds), providing quantitative volume estimates that can be compared against trial eligibility thresholds.

### 2.3.5 The Telestroke Consultation Workflow

A typical telestroke consultation proceeds through defined stages. The spoke clinician initiates a telemedicine session upon identifying a suspected stroke patient, transmitting key clinical data including symptom onset time, vital signs, and preliminary examination findings. The hub neurologist joins via real-time video link, performs or reviews a remote NIHSS assessment, and reviews CT imaging that has been transmitted electronically. Based on the clinical and imaging data, the neurologist provides a treatment recommendation -- including thrombolysis eligibility, EVT candidacy, and transfer decision. Where AI-assisted imaging is available, automated analyses (ASPECTS scoring, LVO detection, perfusion mapping) are provided alongside the clinician's interpretation. The hub specialist may approve, modify, or override the initial assessment. All interactions and decisions are documented in a session record that forms part of the clinical audit trail.

### 2.3.6 Relevance to South Africa

The convergence of several factors makes telestroke particularly relevant to the South African context: the absence of any existing telestroke network, the concentration of neurologists in four or five urban centres, the vast distances between rural communities and specialist care, and the availability of mobile connectivity infrastructure (discussed in Section 2.6). A telestroke system designed for South Africa must account for the reality that many spoke facilities lack CT scanners entirely, that transfer times may extend to 2--4 hours or more, and that the clinical workforce at district hospitals may have limited stroke-specific expertise.

---

## 2.4 Prehospital Stroke Scales

### 2.4.1 Purpose and Context

Prehospital stroke scales are simplified clinical assessment tools designed for use by emergency medical services (EMS) personnel, primary care nurses, and other non-specialist clinicians. Their primary function is to identify patients with probable large-vessel occlusion (LVO) who would benefit from direct transport to an EVT-capable centre, rather than the nearest facility. In the South African context, where EMS personnel range from basic life support practitioners to advanced paramedics, scale simplicity and rapid administration are essential.

### 2.4.2 Scale Performance for LVO Detection

A systematic comparison of 14 reconstructed prehospital scales in a cohort of 2,358 patients (Kerkhoff and Daems, 2024) found that the Rapid Arterial oCclusion Evaluation (RACE) scale and the Los Angeles Motor Scale (LAMS) demonstrated the highest diagnostic accuracy for detecting anterior-circulation LVO. RACE achieved an area under the receiver operating characteristic curve (AUROC) of 0.81 (95% CI 0.78--0.84), while LAMS achieved 0.80 (95% CI 0.77--0.83). The Gaze-Face-Arm-Speech-Time (G-FAST) and modified G-FAST scales performed comparably (AUROC 0.80 and 0.79, respectively). On decision curve analysis, RACE was the preferred scale across most clinical thresholds.

The RACE scale was originally validated by Perez de la Ossa et al. (2014) in a prospective study of 357 patients transported by EMS in Catalonia, demonstrating sensitivity of 0.85, specificity of 0.68, negative predictive value of 0.94, and AUROC of 0.82 at a cutoff of 5 or higher. The scale assesses facial palsy, arm motor function, leg motor function, head and gaze deviation, and aphasia or agnosia, scoring 0--9.

The LAMS was validated by Nazliel et al. (2008) with sensitivity of 0.81, specificity of 0.89, and AUROC of 0.854 at a cutoff of 4. A subsequent meta-analysis (Gheshlaghi et al., 2023) reported pooled estimates of sensitivity 0.65 and specificity 0.83 (AUROC 0.83), with the discrepancy in sensitivity likely reflecting differences in study populations and LVO definitions.

The PREDICT study, a prospective, multicentre study conducted across US-based EMS systems, further validated RACE when administered by paramedics in the prehospital environment, confirming its feasibility and performance outside specialist settings (Schlemm et al., 2021).

### 2.4.3 FAST and Population-Level Stroke Identification

The Face Arm Speech Time (FAST) tool is the most widely recognised public-facing stroke identification instrument. Unlike RACE and LAMS, FAST was designed for stroke recognition generally, not specifically for LVO discrimination. Its sensitivity for detecting any stroke is high, but its ability to differentiate LVO from non-LVO stroke is limited. Nevertheless, FAST has value in settings where the clinical workforce has minimal training -- such as community health workers in rural South Africa -- as a first-line screening tool to identify patients who should be urgently referred for further assessment.

### 2.4.4 Performance Variation by Stroke Severity

An important limitation of all prehospital scales is their variable performance across the spectrum of stroke severity. Analysis from the Prehospital Triage of Patients with Suspected Stroke study (Duvekot et al., 2023) demonstrated that scales show low sensitivity in mild-to-intermediate deficits and reduced specificity in moderate-to-severe deficits. This means that no single scale performs optimally across all patient presentations, and clinical context must be considered alongside scale scores in triage decisions.

### 2.4.5 Validation Gap in African and LMIC Settings

A critical gap in the current evidence base is the absence of prospective validation of any prehospital stroke scale in African or low- and middle-income country (LMIC) settings. All major validation studies have been conducted in high-income countries (the United States, Spain, the Netherlands), where EMS systems, pre-hospital response times, and clinical training differ substantially from those in South Africa. The inter-rater reliability of these scales when administered by South African EMS personnel -- who operate under different training frameworks and in different clinical environments -- is unknown. This represents a significant limitation that this thesis acknowledges and that future research should address.

---

## 2.5 Transfer Decision-Making in Stroke Networks

### 2.5.1 The Core Decision Problem

For patients presenting with suspected LVO at a facility without endovascular capability -- the typical scenario at South African district and regional hospitals -- the treating clinician faces a critical routing decision. The options are: (a) administer intravenous thrombolysis at the presenting facility and transfer to a thrombectomy-capable centre (drip-and-ship); (b) administer thrombolysis only, without transfer, if the expected transport time is so long that EVT benefit would be negligible; or (c) transfer immediately without thrombolysis if thrombolysis is contraindicated but EVT may still be indicated. This decision must weigh the time-dependent benefit of EVT against the additional delay incurred by inter-hospital transfer.

### 2.5.2 Time-Benefit Modelling

Holodinsky et al. (2018) published a mathematical model in JAMA Neurology for optimal patient routing when LVO is suspected, incorporating onset-to-treatment intervals, thrombolysis efficacy, EVT efficacy, and transfer logistics. The model demonstrated that the optimal strategy depends critically on local geography: when the primary stroke centre is close but the comprehensive centre is distant, drip-and-ship is preferred; when both are distant, the calculus shifts toward drip-and-ship with a reduced expectation of EVT benefit. Decision-analytic modelling has estimated that drip-and-ship achieves slightly higher expected utility (0.591 quality-adjusted life years) compared with mothership (0.586 QALYs) when the primary stroke centre is approximately 30 minutes away, but as distances to both centres exceed 1.5 hours, the relative advantage of drip-and-ship increases because the patient receives thrombolysis earlier.

Subsequent workflow optimisation studies have shown that improvements such as fast-track emergency department routing, pre-notification systems, reduced handover times, and direct angiography suite access can reduce onset-to-groin-puncture time by 59--61 minutes and increase functional independence rates by 3.7--7.4% (Holodinsky et al., 2022).

### 2.5.3 Transfer Time Thresholds

The benefit of EVT diminishes progressively with time. The HERMES time-to-treatment analysis (Saver et al., 2016) demonstrated that earlier treatment is associated with better outcomes across the entire time window, with no clear threshold below which treatment ceases to be beneficial within 7.3 hours. However, at transfer times exceeding approximately 3 hours, the expected absolute benefit of EVT may fall below clinically meaningful thresholds, particularly for patients with moderate-severity strokes and moderate infarct volumes. At these extended transfer times, the appropriate recommendation shifts from "thrombolysis and transfer for EVT" to "thrombolysis only."

### 2.5.4 The South African Transfer Context

Transfer times in South Africa are among the longest of any country with a functional health system. Road ambulance transport from rural Limpopo province to the nearest tertiary centre in Johannesburg may take 3--5 hours; from rural Eastern Cape to Cape Town, transport may exceed 8 hours. Even within provinces, distances frequently exceed 200 km. Ambulance services operate under severe resource constraints, competing with trauma, obstetric, and other medical emergencies (Global Health Now, 2022; Joubert et al., 2023). Road infrastructure in rural areas is variable, and transport delays due to road conditions, traffic, and vehicle availability are common.

These realities mean that a transfer decision model designed for South Africa cannot simply adopt European or North American assumptions about transfer times. The system must model realistic South African transport durations and calculate a transfer time penalty curve that adjusts the expected EVT benefit accordingly. For many rural patients, the model may correctly recommend against transfer, representing a clinically appropriate -- if sobering -- application of evidence-based decision logic.

---

## 2.6 Mobile Health and Offline-First Technology

### 2.6.1 The Case for Mobile Health in Resource-Constrained Settings

Mobile health (mHealth) leverages the near-ubiquity of mobile devices to extend healthcare services beyond traditional facility-based delivery. In sub-Saharan Africa, where fixed-line telecommunications infrastructure is limited but mobile network coverage is extensive, mobile platforms offer a practical pathway for deploying clinical tools, health information systems, and decision support to frontline healthcare workers (GSMA, 2024).

### 2.6.2 Progressive Web Application Architecture

Progressive Web Applications (PWAs) are web applications that use modern browser capabilities to deliver app-like experiences, including offline functionality, push notifications, and home-screen installation, without requiring distribution through native app stores (MDN Web Docs, 2025). This architecture is particularly suited to healthcare applications in resource-constrained settings because it avoids the fragmentation of native development (iOS vs. Android), eliminates app store approval dependencies, and enables automatic updates through standard web deployment.

The technical architecture of a PWA rests on three core technologies:

**Service Workers.** A service worker is a JavaScript file that runs in a separate thread from the main application, acting as a programmable network proxy (MDN Web Docs, 2025). It intercepts all network requests made by the application and can serve responses from local cache, the network, or a combination of both. The service worker lifecycle proceeds through distinct phases: registration (the application registers the service worker script); installation (the service worker downloads and caches essential application resources); activation (the service worker takes control of the application's network requests); and fetch handling (the service worker intercepts each network request and applies the configured caching strategy). Service workers persist between sessions and continue to function when the device is offline, forming the foundation of offline capability.

**Caching Strategies.** Several caching strategies are available, each suited to different use cases (MDN Web Docs, 2025). In the cache-first strategy, the service worker checks the local cache before the network, serving cached responses in 5--20 milliseconds compared with 500--2,000 milliseconds for network requests on 3G connections. This strategy is optimal for static application assets (HTML, CSS, JavaScript, images) that change infrequently. In the network-first strategy, the service worker attempts a network request and falls back to the cache on failure, suitable for content that should be as fresh as possible but must remain accessible offline. The stale-while-revalidate strategy serves the cached version immediately for responsiveness while simultaneously fetching an updated version from the network, providing both speed and eventual consistency. For a clinical triage application, a cache-first strategy for application code combined with network-first for case data synchronisation provides the appropriate balance of offline reliability and data freshness.

**IndexedDB.** IndexedDB is a client-side, transactional, NoSQL database built into modern browsers that enables persistent structured data storage on the device (MDN Web Docs, 2025; Google Developers, 2025a). Unlike the Cache API, which stores HTTP response objects, IndexedDB stores arbitrary JavaScript objects in named object stores, supports indexed queries, and provides transactional guarantees. For an offline triage application, IndexedDB serves as the local case database: triage assessments entered while offline are stored in IndexedDB and synchronised to the server when connectivity is restored. The asynchronous, event-driven API ensures that database operations do not block the user interface thread.

**Web App Manifest and Background Sync.** The web app manifest is a JSON configuration file that defines the application's name, icons, display mode (standalone, fullscreen, or browser), start URL, and theme colours, enabling the browser to present the application as if it were a native installed application (MDN Web Docs, 2025). The Background Sync API complements offline storage by deferring network-dependent actions -- such as submitting a completed triage case to the server -- until connectivity is available, ensuring that data entered offline is never lost due to premature sync attempts.

### 2.6.3 Precedent Applications in African Healthcare

Several PWA and offline-first applications have been successfully deployed in sub-Saharan African healthcare settings. The Community Health Toolkit (CHT) is the most mature offline-first platform for community health workers in LMICs. Built on offline-first design principles, CHT uses service workers for caching, CouchDB for offline-capable data synchronisation, and progressive disclosure interfaces designed for users with varying digital literacy (Community Health Toolkit, 2025). CHT 5.0 supports reference applications for maternal and newborn health, contact tracing, pharmacovigilance, and supervision management, and is deployed across multiple African countries.

In The Gambia, a neural network-based pneumonia mortality prediction tool was migrated to a PWA to assist clinical staff in triaging children for hospital admission (Anya et al., 2021). After initial download, the ML model runs entirely in-browser using JavaScript, eliminating any dependency on network connectivity for inference. This deployment establishes a direct precedent for offline clinical decision support powered by machine learning on mobile devices in African healthcare settings.

In Malawi, the CARES mobile electronic medical record application was deployed for community-based antiretroviral therapy management (Phiri et al., 2024). While challenges remained around application performance and data integration, community health workers reported optimism about improvements to clinical decision-making and data flow, and the study demonstrated feasibility of mobile health tools in community settings.

### 2.6.4 The South African Mobile Landscape

South Africa's mobile infrastructure provides a strong foundation for PWA deployment. Smartphone penetration reached approximately 82.5% nationally, with Samsung (48% market share) and Huawei (22%) dominating -- both Android-based and PWA-compatible (DataReportal, 2025; GSMA, 2024). Internet penetration stood at 78.9% in early 2025, with 124 million active cellular mobile connections (DataReportal, 2025). Network coverage is extensive: 99.5% population coverage for 3G and 78% for 4G (Digital Development, 2024), though rural coverage in provinces such as Limpopo, the Eastern Cape, and the Northern Cape remains patchier than national averages suggest.

However, significant barriers persist. Mobile data costs remain a concern for healthcare workers, particularly those purchasing data from personal budgets. Intermittent connectivity in rural areas means that any health application must function reliably without a persistent network connection. Erratic electricity supply -- a pervasive issue across South Africa -- means devices may not always be charged, and applications must be resilient to unexpected shutdowns. Digital literacy varies substantially among healthcare workers, with older staff and those in more rural settings sometimes less comfortable with mobile applications (Osei et al., 2023; Brinkel et al., 2024). A 2024 study of mobile technology use in clinical research in Soweto found that 47.9% of participants were classified as "hard to reach" by phone, and 75% of hard-to-reach participants had changed their phone number at least twice (Lombard et al., 2024), highlighting the challenges of sustained digital engagement.

These constraints impose clear design requirements: the triage PWA must work on mid-range Android devices (Samsung Galaxy A-series, Huawei Y-series), minimise data transfer by caching all application assets locally and synchronising only compact structured data (JSON, not images), handle offline-to-online transitions gracefully, and present a simple interface accessible to users with varying levels of digital literacy.

---

## 2.7 Pre-Trained Deep Learning Models for Stroke Imaging

### 2.7.1 Motivation for Pre-Trained Model Integration

The development of novel deep learning models for medical imaging typically requires large, curated, annotated datasets -- resources that are scarce in South Africa and in most LMICs. An alternative approach, adopted in this thesis, is to integrate existing pre-trained models that have been developed and validated on international datasets and are available as open-source tools. This strategy enables the system to incorporate AI-assisted imaging analysis without the substantial data acquisition, annotation, and training effort that would otherwise be required, while acknowledging the generalisability limitations inherent in applying models trained on non-local populations.

### 2.7.2 The 3D U-Net Architecture: DeepBleed

DeepBleed, developed by Sharrock et al. (2020), is the first publicly available open-source deep learning model for automated segmentation of spontaneous intracerebral haemorrhage (ICH) and intraventricular haemorrhage from non-contrast CT (NCCT). The model employs a 3D U-Net encoder-decoder architecture (Ronneberger et al., 2015; Cicek et al., 2016), which is the prevailing architecture for volumetric medical image segmentation.

The U-Net architecture consists of a contracting encoder path and an expanding decoder path connected by skip connections. In the encoder, successive blocks of 3D convolutional layers followed by pooling operations progressively reduce the spatial resolution while increasing the number of feature channels, capturing increasingly abstract representations of the input volume. In the decoder, transposed convolutions (or upsampling followed by convolution) restore the spatial resolution, while skip connections concatenate feature maps from the corresponding encoder level, preserving fine-grained spatial information that would otherwise be lost during downsampling. The final layer produces a voxel-wise segmentation mask classifying each voxel as haemorrhage or non-haemorrhage. By operating on full 3D volumes rather than individual 2D slices, the model captures the three-dimensional structure of haemorrhages, which is essential for accurate volumetric estimation.

Cao et al. (2023) published an external validation and retraining study using a multicentre retrospective cohort of 1,040 patients. The original model achieved a median Dice Similarity Coefficient (DSC) of 0.84, sensitivity of 0.79, and positive predictive value (PPV) of 0.93. Volumetric measurements showed excellent agreement with manual segmentation (Pearson correlation r > 0.90; intraclass correlation coefficient ICC >= 0.9, p < 0.001). After retraining on the external data, performance remained consistent (DSC 0.83, sensitivity 0.80, PPV 0.91). A significant finding was that performance for infratentorial (posterior fossa) ICH was initially lower than for supratentorial ICH, but improved substantially after retraining (p < 0.001). ICH volume and location were identified as the primary factors affecting model accuracy.

### 2.7.3 Residual Networks for Classification

Several open-source ICH detection models employ the ResNet (Residual Network) architecture (He et al., 2016), which was a breakthrough in deep learning that enabled the training of very deep convolutional neural networks. The core innovation is the residual connection (skip connection): instead of learning a direct mapping H(x) from input to output, each residual block learns the residual function F(x) = H(x) - x, which is added back to the input through a shortcut connection. This formulation addresses the vanishing gradient problem that prevented earlier architectures from benefiting from increased depth, enabling networks of 50, 101, or even 152 layers to be trained effectively. ResNet-50, which won the ILSVRC 2015 image classification competition, has been widely adopted in medical imaging tasks (He et al., 2016).

In the context of ICH detection, ResNet-based classifiers operate on individual CT slices, classifying each slice as containing or not containing haemorrhage, and optionally subtyping the haemorrhage (epidural, subdural, subarachnoid, intraparenchymal, intraventricular). This slice-level approach is computationally lighter than volumetric 3D segmentation but does not provide spatial localisation or volumetric quantification.

### 2.7.4 The RSNA 2019 Intracranial Hemorrhage Detection Dataset

The Radiological Society of North America (RSNA) 2019 Intracranial Hemorrhage Detection Challenge assembled a dataset of over 25,000 annotated cranial CT examinations from four research institutions (RSNA, 2019). Annotations were performed by more than 60 volunteer expert neuroradiologists from the American Society of Neuroradiology (ASNR) using md.ai annotation software. The images are in DICOM format at 512 x 512 pixel resolution with 5 mm slice thickness, acquired in the axial plane. Seven classes are defined: five haemorrhage subtypes (subarachnoid, subdural, epidural, intraparenchymal, intraventricular), a normal class, and an incomplete/problematic class. Training and validation data received single annotations, while test sets underwent triple annotation with majority-rule adjudication for disagreements. The challenge attracted 1,345 competing teams globally. This dataset serves as the training basis for several open-source ICH detection models, including the RSNA_ICH_DL implementation (achieving 92.1% sensitivity) and numerous Kaggle competition solutions.

### 2.7.5 The MONAI Framework

MONAI (Medical Open Network for Artificial Intelligence) is a PyTorch-based, open-source framework specifically designed for deep learning in healthcare imaging (MONAI Consortium, 2025). It provides an end-to-end ecosystem spanning data loading, preprocessing, model training, and clinical deployment. Key features include: medical-specific data transforms optimised for 2D, 3D, and 4D imaging with smart caching for up to 10x faster data loading; native support for DICOM and NIfTI formats; state-of-the-art segmentation architectures including VISTA-3D and UNETR (a transformer-based encoder combined with a U-Net decoder); 31--40 pre-trained models available for fine-tuning via the MONAI Model Zoo; and Auto3DSeg, an automated pipeline that achieved state-of-the-art results in multiple MICCAI 2023 segmentation challenges. MONAI is released under the Apache 2.0 licence and has exceeded 4 million downloads. For this thesis, MONAI provides the inference framework for running pre-trained models on CT data, supporting DICOM input preprocessing, GPU-accelerated inference, and structured output generation.

### 2.7.6 Commercial AI Systems as Comparators

The performance of open-source models should be contextualised against commercially deployed systems. Viz.ai LVO detection from CTA achieves 83--85% sensitivity and 89--91% specificity in real-world deployments (Hassan et al., 2023). Brainomix e-CTA achieves 91.5% accuracy for LVO detection (Bouslama et al., 2024). RAPID AI is FDA-cleared for CT perfusion analysis and was the tool used in the DAWN and DEFUSE-3 trials. These commercial systems benefit from extensive proprietary training data, dedicated engineering teams, and regulatory clearance -- advantages that open-source models do not share. However, open-source models offer transparency (published architectures and weights), no licensing costs, and the ability to be deployed in settings where commercial licensing is impractical.

### 2.7.7 Generalisability Concerns

All pre-trained models identified for this thesis were developed and validated primarily on datasets from high-income countries (the United States, Europe, Australia). Their performance on South African patient populations is unvalidated. Several factors may affect generalisability: differences in patient demographics and comorbidity profiles (South Africa has a younger stroke population with higher rates of HIV co-infection); variation in CT scanner hardware and imaging protocols (many South African hospitals use older equipment with different noise characteristics and resolution); and potential differences in haemorrhage patterns related to aetiology (hypertensive ICH patterns may differ between populations). This limitation must be explicitly acknowledged. In this thesis, all model outputs are treated as advisory inputs to the decision engine, accompanied by confidence indicators, and the system explicitly recommends human verification of all AI-derived findings.

---

## 2.8 Clinical Decision Support Software Regulation

### 2.8.1 International Standards

IEC 62304:2006+A1:2015 is the international standard specifying lifecycle requirements for the development of medical device software. It defines three software safety classification levels: Class A (no injury or damage to health possible), Class B (non-serious injury possible), and Class C (death or serious injury possible). Each class prescribes progressively more rigorous requirements for software development planning, requirements analysis, architectural design, unit testing, integration testing, and maintenance. A clinical decision support system for stroke triage that influences treatment decisions would likely be classified as Class B or C, depending on the risk analysis and intended use statement (IEC, 2015).

The International Medical Device Regulators Forum (IMDRF) has published a framework for the classification of Software as a Medical Device (SaMD) that operates on two dimensions: the significance of the information provided to the healthcare decision (whether it is used to treat or diagnose, to drive clinical management, or to inform clinical management) and the seriousness of the healthcare situation (critical, serious, or non-serious). A stroke triage tool that informs clinical management in a serious or critical healthcare situation would be classified as SaMD Category II or III (IMDRF, 2024).

### 2.8.2 FDA Clinical Decision Support Guidance

The United States Food and Drug Administration (FDA) published final guidance on Clinical Decision Support Software in September 2022, clarifying which CDS functions are excluded from the definition of a medical device under the 21st Century Cures Act. Software is excluded if it meets all four criteria: it is not intended to acquire, process, or analyse a medical image or signal; it is intended for display to a healthcare professional; it enables the professional to independently review the basis for the recommendation; and it is not intended to replace clinical judgement. The system proposed in this thesis would not meet the first criterion because it integrates pre-trained imaging models (DeepBleed) for CT analysis, and would therefore remain within the scope of regulated clinical decision support software under FDA classification (FDA, 2022). In August 2025, the FDA issued updated guidance on predetermined change control plans for AI-enabled device software functions, reflecting the evolving regulatory approach to adaptive AI systems.

### 2.8.3 SAHPRA and South African Regulation

The South African Health Products Regulatory Authority (SAHPRA), established under the Medicines and Related Substances Act 101 of 1965, classifies medical devices into four risk-based categories: Class A (low risk), Class B (low-moderate risk), Class C (moderate-high risk), and Class D (high risk). The most recent classification guideline (SAHPGL-MD-04, Version 5, February 2025) provides the framework for determining which class a device falls into, based on intended use, invasiveness, duration of use, and measuring function (SAHPRA, 2025). Manufacturers, importers, and distributors of Class B, C, and D devices must obtain appropriate licences before marketing or distributing these products in South Africa.

SAHPRA's specific guidance on SaMD remains less developed than that of the FDA or the European Union's Medical Device Regulation (EU MDR). There is no published SAHPRA-specific guidance document for clinical decision support software as a distinct category, though the general classification rules apply to software-based products. This regulatory environment means that while the path to SAHPRA registration for clinical decision support software exists in principle, the practical requirements are less clearly defined than in more mature regulatory jurisdictions.

### 2.8.4 Regulatory Posture of This Thesis

The system developed in this thesis is for research and educational purposes only and is not registered with any regulatory authority. It is not intended for clinical use and must not be used to make treatment decisions for real patients. However, the architecture and documentation are designed to demonstrate regulatory readiness by following IEC 62304 principles: a Software Requirements Specification (SRS) traces all functional requirements; a risk analysis identifies clinical, technical, and regulatory risks with mitigations; architecture documentation describes the system design and data flow; a model card documents the pre-trained model's intended use, performance, and limitations; a full audit trail records all decision inputs, outputs, and reasoning; and traceability links requirements to implementation to tests. This approach demonstrates that the engineering practices necessary for eventual regulatory submission are embedded in the system design, even though submission itself is out of scope.

---

## 2.9 Summary of Findings and Research Gaps

### 2.9.1 What Is Well-Established

The clinical evidence for acute stroke treatment is robust and continues to strengthen. Intravenous thrombolysis with alteplase within 4.5 hours is established at the highest evidence level (Powers et al., 2019). Tenecteplase is now endorsed as a non-inferior alternative with practical advantages (AHA/ASA, 2026; Menon et al., 2023). Endovascular thrombectomy for anterior-circulation LVO is supported by overwhelming evidence with an NNT of 2.6 for reduced disability (Goyal et al., 2016), and eligibility has been expanded to larger core infarcts and posterior circulation (AHA/ASA, 2026). Extended-window treatment is validated by the DAWN and DEFUSE-3 trials using imaging-guided selection (Nogueira et al., 2018; Albers et al., 2018).

Telestroke networks have demonstrated reliable remote specialist assessment (Class I, Level A evidence) and AI-integrated platforms such as e-Stroke, Viz.ai, and RAPID have shown clinical benefit in reducing treatment times and improving workflows. Prehospital stroke scales, particularly RACE (AUROC 0.81) and LAMS (AUROC 0.80), provide validated tools for field triage (Kerkhoff and Daems, 2024). PWA technology provides a mature technical foundation for offline-first mobile applications (MDN Web Docs, 2025), and open-source pre-trained models such as DeepBleed achieve strong performance for ICH segmentation (DSC 0.84; Cao et al., 2023).

### 2.9.2 Critical Gaps

Despite this evidence base, several critical gaps exist that motivate and frame this thesis:

First, South Africa has no telestroke network. While 254 telestroke networks operate across 67 countries globally, South Africa -- with a stroke burden that demands such infrastructure -- has none (Bladin et al., 2024). The system proposed in this thesis addresses this gap by providing the foundational software architecture for hub-and-spoke telestroke in the South African context.

Second, no prehospital stroke scale has been validated in an African or LMIC setting. All validation studies for RACE, LAMS, and related scales originate from high-income countries. The performance of these scales when administered by South African EMS personnel in South African clinical conditions is unknown.

Third, the South African stroke guidelines are 15 years out of date. The Bryer et al. (2011) guideline predates the entire EVT evidence base, the extended-window trials, and tenecteplase. A decision support system that encodes current evidence can partially mitigate this guideline gap, particularly for non-specialist clinicians at district hospitals.

Fourth, pre-trained imaging models have not been validated on South African populations. DeepBleed and other open-source models were trained on predominantly Western datasets. Their accuracy on South African CT scans, acquired on potentially older equipment with different patient demographics, is unknown.

Fifth, no existing system addresses the full South African stroke care pathway. Commercial systems such as e-Stroke and Viz.ai are designed for well-resourced hospital environments with reliable connectivity. No existing tool provides offline-capable triage for prehospital settings, integrates with a telestroke workflow for district hospitals, and incorporates transfer decision logic appropriate for South African distances.

Sixth, stroke care research in South Africa is geographically biased. Over half of studies originate from the Western Cape, and nearly 70% are urban-focused (Wasserman et al., 2021). Entire provinces are underrepresented, and no national stroke registry exists. The evaluation methodology in this thesis uses synthetic cases based on published epidemiological data rather than real patient data, which is both a practical necessity and a limitation.

### 2.9.3 How This Thesis Addresses the Gaps

This thesis proposes a multi-modal clinical decision support system designed to operate across the South African stroke care continuum. It contributes: (a) a telestroke session architecture for hub-and-spoke consultation between district hospitals and tertiary centres; (b) an offline-capable mobile triage tool built as a PWA for prehospital and primary care settings; (c) transfer-aware decision logic that incorporates realistic South African transport times; (d) integration of pre-trained open-source models for ICH detection; and (e) regulatory-style documentation following IEC 62304 principles. By grounding the system design in the evidence reviewed in this chapter and the specific constraints of the South African healthcare environment, the thesis aims to demonstrate both technical feasibility and clinical relevance.

---

## References

Albers, G.W., Marks, M.P., Kemp, S., Christensen, S., Tsai, J.P., Ortega-Gutierrez, S., McTaggart, R.A., Torbey, M.T., Kim-Tenser, M., Leslie-Mazwi, T. and Sarraj, A. (2018) 'Thrombectomy for stroke at 6 to 16 hours with selection by perfusion imaging', *New England Journal of Medicine*, 378(8), pp. 708--718. doi: 10.1056/NEJMoa1713973.

American Heart Association/American Stroke Association (2026) '2026 Guideline for the early management of patients with acute ischemic stroke', *Stroke*. Available at: https://professional.heart.org/en/guidelines-statements/2026-guideline-for-the-early-management-of-patients-with-acute-ischemic-stroke (Accessed: 11 February 2026).

Anya, B.M.E., Olatunde, O., Abiona, T.C. and Mukhtar, Z. (2021) 'A progressive web application for childhood pneumonia mortality prediction using machine learning', *Frontiers in Public Health*, 9, p. 673680. doi: 10.3389/fpubh.2021.673680.

Berge, E., Whiteley, W., Audebert, H., De Marchis, G.M., Fonseca, A.C., Paolucci, S., Thomalla, G., Toni, D. and Turc, G. (2021) 'European Stroke Organisation (ESO) guidelines on intravenous thrombolysis for acute ischaemic stroke', *European Stroke Journal*, 6(1), pp. I--LXII. doi: 10.1177/2396987321989865.

Berkhemer, O.A., Fransen, P.S., Beumer, D., van den Berg, L.A., Lingsma, H.F., Yoo, A.J., Schonewille, W.J., Vos, J.A., Nederkoorn, P.J., Wermer, M.J. and van Walderveen, M.A. (2015) 'A randomized trial of intraarterial treatment for acute ischemic stroke (MR CLEAN)', *New England Journal of Medicine*, 372(1), pp. 11--20.

Bladin, C.F. et al. (2024) 'Telemedicine networks for acute stroke: an analysis of global coverage, gaps, and opportunities', *PLoS Medicine*. doi: 10.1371/journal.pmed (PMC11874588).

Bouslama, M. et al. (2024) 'Real-world validation of the Brainomix e-Stroke Suite for automated imaging analysis in acute stroke', *Stroke and Vascular Neurology*, 9(3). doi: 10.1136/svn-2023-002700.

Brainomix (2024) 'e-CTA: AI decision software for LVO and collateral assessment'. Available at: https://www.brainomix.com/stroke/e-cta/ (Accessed: 11 February 2026).

Brinkel, J. et al. (2024) 'Digital literacy and mobile health application use among healthcare workers: a systematic review', *Journal of Medical Internet Research*, 26, e50094.

Bronkhorst, M. and van Zyl, G. (2023) 'Clinical review of stroke care at National District Hospital, Bloemfontein', *South African Family Practice*, 65(1), e5608.

Bryer, A., Connor, M., Haug, P., Cheyip, B. and the South African Stroke Society (2011) 'South African guideline for management of ischaemic stroke and transient ischaemic attack 2010', *South African Medical Journal*, 101(1 Pt 2), pp. 747--765.

Campbell, B.C., Mitchell, P.J., Kleinig, T.J., Dewey, H.M., Churilov, L., Yassi, N., Yan, B., Dowling, R.J., Parsons, M.W., Oxley, T.J. and Wu, T.Y. (2015) 'Endovascular therapy for ischemic stroke with perfusion-imaging selection (EXTEND-IA)', *New England Journal of Medicine*, 372(11), pp. 1009--1018.

Cao, D., Rohde, S., Sarnthein, J. and Sharrock, M. (2023) 'External validation and retraining of DeepBleed: the first open-source 3D deep learning network for the segmentation of spontaneous intracerebral and intraventricular hemorrhage', *Journal of Clinical Medicine*, 12(11), p. 4005. doi: 10.3390/jcm12124005.

Cicek, O., Abdulkadir, A., Lienkamp, S.S., Brox, T. and Ronneberger, O. (2016) '3D U-Net: learning dense volumetric segmentation from sparse annotation', in *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*. Springer, pp. 424--432.

Community Health Toolkit (2025) *Offline-first in the CHT*. Available at: https://docs.communityhealthtoolkit.org/technical-overview/concepts/offline-first (Accessed: 11 February 2026).

Connor, M.D. et al. (2022) Cited in 'Strapped for time and resources: fighting stroke in rural South Africa', *Global Health Now*, Johns Hopkins Bloomberg School of Public Health. Available at: https://globalhealthnow.org/2022-02/strapped-time-and-resources-fighting-stroke-rural-south-africa (Accessed: 11 February 2026).

DataReportal (2025) 'Digital 2025: South Africa'. Available at: https://datareportal.com/reports/digital-2025-south-africa (Accessed: 11 February 2026).

Digital Development (2024) 'ITU ICT-Eye South Africa country profile'. International Telecommunication Union. Available at: https://datahub.itu.int/ (Accessed: 11 February 2026).

Duvekot, M.H.C. et al. (2023) 'Performance of prehospital stroke scales across stroke severity', *Stroke*, 54(6), pp. 1564--1573.

Dyers, R. et al. (2014) 'Acute stroke presentation and outcomes at a South African tertiary hospital', *South African Journal of Radiology*, 18(1). doi: 10.4102/sajr.v18i1.648.

FDA (2022) *Clinical Decision Support Software: Frequently Asked Questions*. U.S. Food and Drug Administration. Available at: https://www.fda.gov/medical-devices/software-medical-device-samd/clinical-decision-support-software (Accessed: 11 February 2026).

Gheshlaghi, L.A. et al. (2023) 'Diagnostic accuracy of the Los Angeles Motor Scale for prehospital detection of large-vessel occlusion: a systematic review and meta-analysis', *Iranian Journal of Emergency Medicine*, 10(1), e15.

Google Developers (2025a) 'IndexedDB API'. Available at: https://developers.google.com/web/ilt/pwa/working-with-indexeddb (Accessed: 11 February 2026).

Goyal, M., Demchuk, A.M., Menon, B.K., Eesa, M., Rempel, J.L., Thornton, J., Roy, D., Jovin, T.G., Willinsky, R.A., Sapkota, B.L. and Dowlatshahi, D. (2015) 'Randomized assessment of rapid endovascular treatment of ischemic stroke (ESCAPE)', *New England Journal of Medicine*, 372(11), pp. 1019--1030. doi: 10.1056/NEJMoa1414905.

Goyal, M., Menon, B.K., van Zwam, W.H., Dippel, D.W., Mitchell, P.J., Demchuk, A.M., Davalos, A., Majoie, C.B., van der Lugt, A., de Miquel, M.A. and Donnan, G.A. (2016) 'Endovascular thrombectomy after large-vessel ischaemic stroke: a meta-analysis of individual patient data from five randomised trials (HERMES)', *The Lancet*, 387(10029), pp. 1723--1731. doi: 10.1016/S0140-6736(16)00163-X.

GSMA (2024) *South Africa Report*. November 2024. Available at: https://www.gsma.com/about-us/regions/sub-saharan-africa/ (Accessed: 11 February 2026).

Hacke, W., Kaste, M., Bluhmki, E., Brozman, M., Davalos, A., Guidetti, D., Larrue, V., Lees, K.R., Medeghri, Z., Machnig, T. and Schneider, D. (2008) 'Thrombolysis with alteplase 3 to 4.5 hours after acute ischemic stroke (ECASS III)', *New England Journal of Medicine*, 359(13), pp. 1317--1329. doi: 10.1056/NEJMoa0804656.

Hassan, A.E., Ringheanu, V.M., Rabah, R.R., Preston, L., Tekle, W.G. and Qureshi, A.I. (2023) 'Early experience utilizing artificial intelligence shows significant reduction in transfer times and length of stay in a hub and spoke model', *Interventional Neuroradiology*, 29(4), pp. 500--508. doi: 10.1177/15910199221133478.

He, K., Zhang, X., Ren, S. and Sun, J. (2016) 'Deep residual learning for image recognition', in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770--778.

Holodinsky, J.K., Williamson, T.S., Kamal, N., Engel, D. and Hill, M.D. (2018) 'Modeling stroke patient transport for all patients with suspected large-vessel occlusion', *JAMA Neurology*, 75(12), pp. 1477--1486. doi: 10.1001/jamaneurol.2018.2424.

Holodinsky, J.K. et al. (2022) 'Workflow optimizations in endovascular stroke therapy: a modelling study using the HERMES dataset', *BMJ Open*, 12(1), e053396. doi: 10.1136/bmjopen-2021-053396.

IEC (2015) *IEC 62304:2006+A1:2015 Medical device software -- Software life cycle processes*. International Electrotechnical Commission.

IMDRF (2024) *Software as a Medical Device (SaMD): Key Definitions*. International Medical Device Regulators Forum, WG/N81.

Joubert, J. et al. (2023) 'Access to acute stroke care: a description of stroke patients' journey to a district hospital', University of Cape Town Open Access Repository. Available at: https://open.uct.ac.za/items/584f7207-2fb5-4225-be44-896cbd6d5642 (Accessed: 11 February 2026).

Jovin, T.G., Chamorro, A., Cobo, E., de Miquel, M.A., Molina, C.A., Rovira, A., San Roman, L., Serena, J., Abilleira, S., Ribo, M. and Millan, M. (2015) 'Thrombectomy within 8 hours after symptom onset in ischemic stroke (REVASCAT)', *New England Journal of Medicine*, 372(24), pp. 2296--2306. doi: 10.1056/NEJMoa1503780.

Kerkhoff, H. and Daems, M. (2024) 'Prehospital large-vessel occlusion stroke detection scales: a systematic comparison', *European Journal of Emergency Medicine*, 31(3), pp. 165--173.

Kharsa, R., Kugaonkar, M. and Becker, J. (2021) 'Towards equity: a retrospective analysis of public sector radiological resources and utilization patterns in the metropolitan and rural areas of the Western Cape Province of South Africa in 2017', *BMC Health Services Research*, 21, p. 997. doi: 10.1186/s12913-021-06997-x.

Lombard, C. et al. (2024) 'Mobile phone reachability in clinical research: a cohort study from Soweto, South Africa', *JMIR Formative Research*, 8, e48712.

Lumley, H.A. et al. (2024) 'Impact of AI-assisted imaging on acute stroke pathways in NHS hospitals', *Frontiers in Neurology*, 15, 1391757.

Maredza, M., Bertram, M.Y. and Tollman, S.M. (2015) 'Disease burden of stroke in rural South Africa: an estimate of incidence, mortality and disability adjusted life years', *BMC Neurology*, 15, p. 311. doi: 10.1186/s12883-015-0557-8.

MDN Web Docs (2025) *Progressive web apps*. Mozilla Developer Network. Available at: https://developer.mozilla.org/en-US/docs/Web/Progressive_web_apps (Accessed: 11 February 2026).

Menon, B.K., Buck, B.H., Singh, N., Bhatt, D.L., Charidimou, A., Gerschenfeld, G. et al. (2023) 'Intravenous tenecteplase compared with alteplase for acute ischaemic stroke (AcT): a pragmatic, randomised, open-label, blinded-endpoint, non-inferiority trial', *The Lancet*, 402(10401), pp. 842--851.

Milne, M.S.W. et al. (2022) 'Systematic review and meta-analysis of mothership versus drip-and-ship models for interhospital transfer in the setting of acute ischaemic stroke with large vessel occlusion', *European Stroke Journal*, 7(3), pp. 194--204.

MONAI Consortium (2025) *MONAI: Medical Open Network for AI*. Available at: https://monai.io (Accessed: 11 February 2026).

National Institute of Neurological Disorders and Stroke rt-PA Stroke Study Group (1995) 'Tissue plasminogen activator for acute ischemic stroke', *New England Journal of Medicine*, 333(24), pp. 1581--1587.

Nazliel, B., Starkman, S., Liebeskind, D.S., Ovbiagele, B., Kim, D., Sanossian, N., Ali, L., Buck, B. and Saver, J.L. (2008) 'A brief prehospital stroke severity scale identifies ischemic stroke patients harboring persisting large arterial occlusions', *Stroke*, 39(8), pp. 2264--2267. doi: 10.1161/STROKEAHA.107.508127.

Nogueira, R.G., Jadhav, A.P., Haussen, D.C., Bonafe, A., Budzik, R.F., Bhuva, P., Yavagal, D.R., Ribo, M., Cognard, C., Hanel, R.A. and Sila, C.A. (2018) 'Thrombectomy 6 to 24 hours after stroke with a mismatch between deficit and infarct (DAWN)', *New England Journal of Medicine*, 378(1), pp. 11--21. doi: 10.1056/NEJMoa1706442.

Osei, E. et al. (2023) 'Barriers and facilitators to the adoption of mobile health interventions by healthcare workers in sub-Saharan Africa', *PLOS ONE*, 18(11), e0293964.

Perez de la Ossa, N., Carrera, D., Gorchs, M., Querol, M., Millan, M., Gomis, M., Dorado, L., Lopez-Cancio, E., Hernandez-Perez, M., Chicharro, V. and Escalada, X. (2014) 'Design and validation of a prehospital stroke scale to predict large arterial occlusion: the Rapid Arterial oCclusion Evaluation scale', *Stroke*, 45(1), pp. 87--91. doi: 10.1161/STROKEAHA.113.003071.

Perez de la Ossa, N., Abilleira, S., Jovin, T.G., Garcia-Tornel, A., Jimenez, X., Urra, X., Cardona, P., Cobo, E. and Davalos, A. (2022) 'Effect of direct transportation to thrombectomy-capable center vs local stroke center on neurological outcomes in patients with suspected large-vessel occlusion stroke in nonurban areas: the RACECAT randomized clinical trial', *JAMA*, 327(18), pp. 1782--1794. doi: 10.1001/jama.2022.4404.

Phiri, M. et al. (2024) 'Implementation of a mobile electronic medical record for community-based antiretroviral therapy in Malawi', *medRxiv*. doi: 10.1101/2024.03.15.24304339.

Powers, W.J., Rabinstein, A.A., Ackerson, T., Adeoye, O.M., Bambakidis, N.C., Becker, K., Biller, J., Brown, M., Demaerschalk, B.M., Hoh, B. and Jauch, E.C. (2019) 'Guidelines for the early management of patients with acute ischemic stroke: 2019 update to the 2018 guidelines', *Stroke*, 50(12), pp. e344--e418. doi: 10.1161/STR.0000000000000211.

Psychogios, M. et al. (2025) 'Integrated drip-and-ship versus mothership model for endovascular treatment of acute ischaemic stroke', *Journal of NeuroInterventional Surgery*, 17(2), pp. 145--152.

Ringleb, P.A. et al. (2023) 'Defining telestroke networks', *Neurology Research and Practice*, 5, p. 12.

Ronneberger, O., Fischer, P. and Brox, T. (2015) 'U-Net: convolutional networks for biomedical image segmentation', in *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*. Springer, pp. 234--241.

RSNA (2019) *RSNA Intracranial Hemorrhage Detection Challenge*. Radiological Society of North America. Available at: https://rsna.org/rsnai/ai-image-challenge/rsna-intracranial-hemorrhage-detection-challenge-2019 (Accessed: 11 February 2026).

SAHPRA (2025) *Guideline for Classification of Medical Devices and IVDs* (SAHPGL-MD-04, Version 5). South African Health Products Regulatory Authority. Available at: https://www.sahpra.org.za/document/guideline-for-classification-of-medical-devices-and-ivds/ (Accessed: 11 February 2026).

Saver, J.L. (2006) 'Time is brain -- quantified', *Stroke*, 37(1), pp. 263--266. doi: 10.1161/01.STR.0000196957.55928.ab.

Saver, J.L., Goyal, M., Bonafe, A., Diener, H.C., Levy, E.I., Pereira, V.M., Albers, G.W., Cognard, C., Cohen, D.J., Hacke, W. and Jansen, O. (2015) 'Stent-retriever thrombectomy after intravenous t-PA vs. t-PA alone in stroke (SWIFT PRIME)', *New England Journal of Medicine*, 372(24), pp. 2285--2295. doi: 10.1056/NEJMoa1415061.

Saver, J.L., Goyal, M., van der Lugt, A., Menon, B.K., Majoie, C.B., Dippel, D.W., Campbell, B.C., Nogueira, R.G., Demchuk, A.M., Tomasello, A. and Cardona, P. (2016) 'Time to treatment with endovascular thrombectomy and outcomes from ischemic stroke: a meta-analysis', *JAMA*, 316(12), pp. 1279--1288. doi: 10.1001/jama.2016.13647.

Schlemm, E. et al. (2021) 'Prehospital assessment of suspected large-vessel occlusion stroke: validation of the PREDICT study', *Journal of NeuroInterventional Surgery*, 13(6), pp. 489--494.

Schwamm, L.H., Holloway, R.G., Amarenco, P., Audebert, H.J., Bakas, T., Chumbler, N.R., Handschu, R., Jauch, E.C., Knight, W.A., Levine, S.R. and Mayberg, M. (2009) 'A review of the evidence for the use of telemedicine within stroke systems of care', *Stroke*, 40(7), pp. 2616--2634. doi: 10.1161/STROKEAHA.109.192360.

Sharrock, M.F., Mould, W., Ali, H., Betz, J., Hanley, D. and Muschelli, J. (2020) '3D deep neural network segmentation of intracerebral hemorrhage: development and validation for clinical trials', *medRxiv*. doi: 10.1101/2020.03.05.20031823.

South African National Department of Health (2023) *2030 Human Resources for Health Strategy*. Available at: https://www.health.gov.za/wp-content/uploads/2023/06/2030-HRH-Strategy-Final.pdf (Accessed: 11 February 2026).

Statistics South Africa (2025) *Mortality and causes of death in South Africa: findings from death notification, 2021* (Statistical release P0309.3). Pretoria: Statistics South Africa. Available at: https://www.statssa.gov.za/?page_id=1854&PPN=P0309.3 (Accessed: 11 February 2026).

Thomalla, G., Simonsen, C.Z., Boutitie, F., Andersen, G., Berthezene, Y., Cheng, B., Cheripelli, B., Cho, T.H., Fazekas, F., Fiehler, J. and Ford, I. (2018) 'MRI-guided thrombolysis for stroke with unknown time of onset (WAKE-UP)', *New England Journal of Medicine*, 379(7), pp. 611--622. doi: 10.1056/NEJMoa1804355.

Viz.ai (2024) 'Viz LVO: AI-powered neurovascular care coordination'. Available at: https://www.viz.ai/large-vessel-occlusion (Accessed: 11 February 2026).

Wasserman, S., Goliath, F. and de Villiers, L. (2021) 'Towards universal health coverage for people with stroke in South Africa: a scoping review', *BMJ Open*, 11(11), e049988. doi: 10.1136/bmjopen-2021-049988.
