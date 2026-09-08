# Supervisor comments — Ngxande, round 2 (received 8 September 2026)

Source: `Thesis_Kruger_condensed_2026-08-17.pdf` (annotated copy in ~/Downloads).

**55 annotations total** — 44 highlights, 11 sticky notes.

Supervisor's instruction: attend to the comments, then do a full proofread pass for flow, 
then have a critical reader proof it, then he does a final run before discussion.


## Themes

| Theme | Count | What he wants |
|---|---|---|
| Condense clinical | 11 | Too much clinical detail — cut back, keep the CS content |
| Clarity | 10 | Unclear phrasing or missing justification |
| Long sentence | 8 | Break into shorter sentences, one point each |
| Structure | 7 | Merge, move, retitle or delete the section |
| Citation | 6 | Add a citation (or footnote the source) |
| Expand ML fundamentals | 6 | Explain what it is and why it matters before the specifics |
| Abbreviation | 4 | Full name on first use + link to acronym list |
| Other | 3 | One-off items |


## Chapter 1 — Introduction


### [1] p.1 — Long sentence  
*highlight, PDF page 27*

> **This sentence is long try to shorten it.**

Highlighted: Estimates of annual incident events range from approximately 75,000 in administrative sources (van Niekerk et al. 2021) to more than 150,000 when the rural incidence of 244 per 100,000 person-years observed in the Agincourt surveillance system (Maredza et al. 2015) is extrapolated to the national population.

- [ ] actioned


### [2] p.1 — Other  
*highlight, PDF page 27*

> **Before this, how were or are these incidences captured and reported? what is the turn around time?**

Highlighted: An opportunity exists on the mobile side to bring the decision- making that these treatments require closer to the patient. Smartphone penetration reaches 82.5% nationally (DataReportal 2025, GSMA 2024), 3G population coverage is 99.5%, and 4G population coverage is approximately 78% (International Telecommunication Union 2024). Progressive web applications can deliver offline-capable clinical tools on mid-range Android devices without app-store distribution (MDN Web Docs 2025), and previous deployments in African primary care demonstrate feasibility for triage-style workflows (Mohammed et al. 2022, Community Health Toolkit 2025).

- [ ] actioned


### [3] p.1 — Citation  
*highlight, PDF page 27*

> **Cite**

Highlighted: are unknown.

- [ ] actioned


### [4] p.1 — Other  
*note, PDF page 27*

> **Try to represent this as mobile technology offers opportunity... but once you have stated how these are done as in now.**

Near: Intravenous thrombolysis and endovascular thrombectomy are among the most effective acute treatments in medicine, and their benefit decays with every minute of delay (Emberson et al. 2014, Saver et al

- [ ] actioned


### [5] p.1 — Other  
*note, PDF page 27*

> **You need to have an acknowledgement page and include CHPC there**

Near: Chapter 1

- [ ] actioned


### [6] p.2 — Abbreviation  
*highlight, PDF page 28*

> **This is the first appearance of this abbreviation; it should give the full name and you can use abbreviation throughout.**

Highlighted: CT,

- [ ] actioned


### [7] p.2 — Abbreviation  
*highlight, PDF page 28*

> **also this one**

Highlighted: MRI

- [ ] actioned


### [8] p.2 — Long sentence  
*highlight, PDF page 28*

> **This sentence is long**

Highlighted: A patient who reaches a district hospital is therefore assessed by a generalist without imaging or specialist support, and the only decision available is whether to transfer by road ambulance, a journey that ranges from under an hour in metropolitan areas to eight hours or more in remote districts.

- [ ] actioned


### [9] p.2 — Citation  
*highlight, PDF page 28*

> **citation is needed here**

Highlighted: The reason lies in how acute stroke care is currently delivered.

- [ ] actioned


### [10] p.2 — Abbreviation  
*highlight, PDF page 28*

> **full name and abbreviation are needed. Also, you must have hyperlinks to acronym section.**

Highlighted: AI

- [ ] actioned


### [11] p.2 — Citation  
*highlight, PDF page 28*

> **cite or have their cite on the footenote.**

Highlighted: Brainomix and Viz.ai

- [ ] actioned


### [12] p.2 — Clarity  
*highlight, PDF page 28*

> **this is unclear to me, and also how this would be solved.**

Highlighted: Transfer-blind treatment logic.

- [ ] actioned


### [13] p.3 — Clarity  
*highlight, PDF page 29*

> **not sure if you have phrased this correct**

Highlighted: Tools that assume infrastructure the setting lacks.

- [ ] actioned


### [14] p.3 — Clarity  
*highlight, PDF page 29*

> **will this not need specialists to be present so they can suggest what needs to be in the guidelines?**

Highlighted: An outdated national guideline and no validated local decision logic. The 2011 South African guideline predates thrombectomy, and no auditable, documented encoding of current guideline logic exists for local use.

- [ ] actioned


### [15] p.3 — Long sentence  
*highlight, PDF page 29*

> **this sentence is long try to break it into two.**

Highlighted: The aim of this work is the design, implementation, and characterisation of a three-mode stroke decision-support platform for the South African public health system, comprising a standard engine for tertiary-hospital decisions, a prehospital triage engine delivered as an offline-capable progressive web application, and a telestroke module for hub-and-spoke consultation between district hospitals and specialist centres.

- [ ] actioned


### [16] p.3 — Long sentence  
*highlight, PDF page 29*

> **this explanation is long**

Highlighted: Implement rule- based tPA/EVT, triage, transfer, screening and follow-up engines that encode AHA/ASA 2019 logic, with selected elements of the 2026 update where applicable to the resource- constrained context, each recommendation carrying a complete audit trail. The con- servative 2019 thresholds are retained as defaults because the 2026 expansions require perfusion-imaging selection unavailable at most district hospitals.

- [ ] actioned


### [17] p.4 — Clarity  
*highlight, PDF page 30*

> **This question is brad and can be narrowed down**

Highlighted: RQ5.

- [ ] actioned


### [18] p.5 — Long sentence  
*note, PDF page 31*

> **Please fix these long sentences and break them down, having one point per sentence.**

Near: tection pipeline trained on the RSNA 2019 benchmark, compared against classical machine- learning baselines and three CNN architectures, and externally validated on CQ500 (322 stud- ies, India), estab

- [ ] actioned



## Chapter 2 — Fundamentals and Related Work


### [19] p.9 — Long sentence  
*highlight, PDF page 35*

> **long sentence**

Highlighted: Chapter 1 framed the problem as one of access: the treatments exist, but the specialists, scanners and specialist-read imaging needed to select patients for them are concentrated in a few tertiary centres, while most South African stroke patients first present to a district hospital staffed by generalists. Tw

- [ ] actioned


### [20] p.9 — Clarity  
*highlight, PDF page 35*

> **For both, what?**

Highlighted: This chapter assembles the background for both.

- [ ] actioned


### [21] p.10 — Long sentence  
*highlight, PDF page 36*

> **long sentence**

Highlighted: Convolutional layers with learned filters and pool- ing were combined into an end-to-end trainable network by LeCun et al. (1998), whose LeNet-5 read handwritten digits at scale, but the approach remained a niche until GPU training on the 1.2-million-image ImageNet benchmark (Russakovsky et al. 2015) allowed Krizhevsky et al. (2012) to train an eight-layer network (AlexNet) that halved the previous error rate.

- [ ] actioned


### [22] p.10 — Citation  
*highlight, PDF page 36*

> **cite**

Highlighted: Net- works pretrained on ImageNet transfer well to radiology despite the domain gap, which is what makes training on a few thousand CT slices practical.

- [ ] actioned


### [23] p.10 — Citation  
*note, PDF page 36*

> **did you design this architecture? if taken from somewhere, cite it.**

Near: input CT slice 224 × 224 × 3 convolution + ReLU pooling convolution + ReLU pooling fully connected ˆp sigmoid output

- [ ] actioned


### [24] p.12 — Clarity  
*note, PDF page 38*

> **also state what these variables represent as you have done with Phi**

Near: EfficientNet (Tan & Le 2019) applies compound scaling to depth, width, and resolution simul- taneously: depth : d = αφ, width : w = β φ, resolution : r = γφ (2.2) subject to α · β 2 · γ2 ≈2, with φ a 

- [ ] actioned


### [25] p.12 — Expand ML fundamentals  
*highlight, PDF page 38*

> **I would add a few sentences on the fundamentals of neural net training, their importance, and how they are done in general, and then you can go to specifics as you have done. Here you can also state how data is loaded, etc.... then you have your transfer learning. As is, it's not connecting, and the models are first trained from scratch on huge datasets then fine-tuned for a specific task.**

Highlighted: Training Deep Networks

- [ ] actioned


### [26] p.13 — Expand ML fundamentals  
*highlight, PDF page 39*

> **also for this one, what is it, and what is the purpose (here you can have the mathematical formulas) of having it in your network? Then you move to the medical domain.**

Highlighted: Optimisers

- [ ] actioned


### [27] p.14 — Expand ML fundamentals  
*highlight, PDF page 40*

> **what is its purpose also.**

Highlighted: ral-network training.

- [ ] actioned


### [28] p.14 — Expand ML fundamentals  
*highlight, PDF page 40*

> **what is the importance of it, and when should it be applied?**

Highlighted: Data Augmentation

- [ ] actioned


### [29] p.14 — Expand ML fundamentals  
*highlight, PDF page 40*

> **Why do you need regularisation for your network and what is early stopping.**

Highlighted: Regularisation and Early Stopping

- [ ] actioned


### [30] p.14 — Expand ML fundamentals  
*highlight, PDF page 40*

> **is this a sort of svm or a neural net? because if you say "classifier," the reader will not fully understand.**

Highlighted: classifiers

- [ ] actioned


### [31] p.18 — Long sentence  
*highlight, PDF page 44*

> **Long sentence**

Highlighted: Acute blood (+50 to +70 HU) is denser than brain parenchyma (+20 to +40 HU) and far less dense than bone (+500 to +1000 HU), so haemorrhage appears as a bright region on NCCT; the margin over grey matter is only 10–40 HU, however, and small bleeds can be hidden by partial-volume effects, beam hardening near the skull base or the lower attenuation of anaemic blood.

- [ ] actioned


### [32] p.18 — Clarity  
*highlight, PDF page 44*

> **what are these three settings? You can say, "In neuroradiology, there are three window settings mostly used, which are the brain window,.........."**

Highlighted: Three settings are standard in neuroradiology.

- [ ] actioned


### [33] p.18 — Structure  
*highlight, PDF page 44*

> **this can be 1 sentence and be added to section 2.2 and not be a stand alone**

Highlighted: 2.2.1 Computed Tomography for Stroke Imaging

- [ ] actioned


### [34] p.21 — Condense clinical  
*highlight, PDF page 47*

> **Try to condense this section as it is mode clinical trial details**

Highlighted: Reperfusion Therap

- [ ] actioned


### [35] p.22 — Condense clinical  
*highlight, PDF page 48*

> **I am unsure if we need this section, as most of the things are stated in chapter 1, and we do not need much information. Seems like some repetition to me.**

Highlighted: Stroke Care in South Africa

- [ ] actioned


### [36] p.24 — Citation  
*note, PDF page 50*

> **is this figure created by you? If not, cite**

Near: p (Spoke A) District Hospital (Spoke B) p (Spoke C) Ambulance arrival Ambulance arrival Bypass spoke tPA administered Suspected LVO Figure 2.2: Hub-and-spoke telestroke architecture showing the two do

- [ ] actioned


### [37] p.24 — Condense clinical  
*highlight, PDF page 50*

> **most of the information is clinical here, and i would try to reduce this section.**

Highlighted: Telestroke Systems and Remote Consultation

- [ ] actioned


### [38] p.25 — Condense clinical  
*note, PDF page 51*

> **You could try and reduce this content and focus on traditional methods used and compared to AI methods.**

Near: that selected patients in the extended-window trials (Nogueira et al. 2018, Albers et al. 2018). All three assume hospital-based CT angiography or perfusion imaging and continuous cloud connectivity. 

- [ ] actioned


### [39] p.26 — Condense clinical  
*note, PDF page 52*

> **also here, what the reader is looking for is what works done, using which methods, and what the results were. so reduce also this section to those.**

Near: p ( )i , p y, motor, leg motor, gaze deviation and aphasia or agnosia, on a 0–9 range, with a cutoff of ≥5 for probable LVO; in its original validation it achieved sensitivity 0.85, specificity 0.68 a

- [ ] actioned


### [40] p.27 — Condense clinical  
*note, PDF page 53*

> **condense this section as there is too much clinical information**

Near: y g g g unknown. South African transfers are among the longest anywhere with a functioning health system: rural Limpopo to Johannesburg is an estimated 3–5 hours by road ambulance, rural Eastern Cape 

- [ ] actioned


### [41] p.28 — Condense clinical  
*highlight, PDF page 54*

> **This is a kind of literature review a reader is looking for, so you can discard the above sections that are under literature review and make 1 section of their combined idea.**

Highlighted: 2.4.5 Machine Learning for Stroke Imaging

- [ ] actioned


### [42] p.30 — Abbreviation  
*highlight, PDF page 56*

> **machine learning or AI? need to be consistent.**

Highlighted: AI

- [ ] actioned


### [43] p.36 — Condense clinical  
*highlight, PDF page 62*

> **not sure you need this section, it is also linked to an expert in the medical domain and a reader would ask if anyone was consulted on this?**

Highlighted: 2.4.6 Clinical Decision Support Software Regulation

- [ ] actioned


### [44] p.36 — Condense clinical  
*highlight, PDF page 62*

> **US regulatory details, not relevant to South Africa. i would suggest cutting it down a bit.**

Highlighted: The FDA’s 2026 clinical decision support guidance (U.S. Food and Drug Administration 2026) excludes

- [ ] actioned


### [45] p.38 — Condense clinical  
*highlight, PDF page 64*

> **this can be in the discussion chapter**

Highlighted: How This Thesis Addresses the Gaps

- [ ] actioned



## Chapter 3 — Haemorrhagic Stroke Detection


### [46] p.40 — Structure  
*highlight, PDF page 66*

> **Do you have a diagram of this pipeline? It would give a good representation, and then you discuss the diagram.**

Highlighted: ML Training Pipeline

- [ ] actioned


### [47] p.41 — Clarity  
*note, PDF page 67*

> **The reader would be interested in how these models were modified from their original designs to suit your task.**

Near: Three classical baselines (SVM, Logistic Regression, Random Forest) were trained using scikit- learn with grid-search hyperparameter tuning over 5-fold cross-validation, optimising AUROC to account fo

- [ ] actioned


### [48] p.41 — Clarity  
*highlight, PDF page 67*

> **what about the classifiers? how were they trained?**

Highlighted: Training Procedure

- [ ] actioned


### [49] p.42 — Structure  
*highlight, PDF page 68*

> **As you mentioned above, this dataset was given without explanation and i think the loading step of dataset can be just summarized here, and you remove section 3.1.1**

Highlighted: The RSNA 2019 Intracranial Haemorrhage Detection Challenge dataset (Flanders et al. 2020) provided the primary training and evaluation corpus. The full dataset contains 18,938 unique CT studies comprising 752,803 individual axial slices, annotated for six haemorrhage subtypes: epidural, intraparenchymal, intraventricular, subarachnoid, subdural, and any haemorrhage (a binary label indicating the presence of at least one subtype).

- [ ] actioned



## Chapter 4 — Ischaemic Stroke Detection


### [50] p.79 — Clarity  
*highlight, PDF page 105*

> **You have to justify this channel 3**

Highlighted: 3 (DWI × ADC product): The element-wise product of the normalised DWI and ADC values, included empirically as an additional contrast signal. No prior work specifically validates this combination; ablation of input channels was not performed.

- [ ] actioned


### [51] p.81 — Structure  
*highlight, PDF page 107*

> **One or two sentences introduce this section are needed.**

Highlighted: 4.4 Results

- [ ] actioned


### [52] p.84 — Structure  
*highlight, PDF page 110*

> **have a better subsection title or absorb this section to the previous one**

Highlighted: 4.4.4 Figures

- [ ] actioned


### [53] p.84 — Structure  
*highlight, PDF page 110*

> **intro needed**

Highlighted: 4.5 Analysis and Lessons Learned

- [ ] actioned


### [54] p.92 — Structure  
*note, PDF page 118*

> **try to remove this page as it has nothing**

Near: healthcare environment.

- [ ] actioned



## Chapter 6 — Platform Implementation and Deployment


### [55] p.173 — Condense clinical  
*highlight, PDF page 199*

> **This section can be reduced, and it's not core CS content.**

Highlighted: South African Deployment Considerations

- [ ] actioned
