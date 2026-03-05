# Chapter 5: Evaluation

This chapter presents the evaluation of the stroke decision support system described in Chapter 4. The evaluation proceeds in five stages: construction of a synthetic case set (Section 5.1); ablation studies isolating the contribution of individual engine components (Section 5.2); sensitivity analysis mapping each engine's response to continuous parameter variation (Section 5.3); a triage-to-engine agreement analysis quantifying the diagnostic accuracy of the prehospital triage mode against the full decision engine (Section 5.4); and evaluation of the ICH detection ML pipeline on the RSNA 2019 dataset and the CQ500 external validation set (Section 5.7). Sections 5.1--5.4 use deterministic synthetic cases; no real patient data were used in those experiments. Section 5.7 reports results from training on real CT data (RSNA 2019: 18,938 patients, 752,803 slices) and cross-dataset evaluation (CQ500: 322 studies). The chapter concludes with an offline capability assessment methodology (Section 5.5) and a feature-level comparison with existing commercial systems (Section 5.6).

---

## 5.1 Synthetic Case Set

### 5.1.1 Design Rationale

Evaluation of a clinical decision support system requires a case set that is reproducible, clinically comprehensive, and free from the ethical and privacy constraints of real patient data. Following established practice in CDS validation (Kawamoto et al., 2005), I constructed a synthetic case set using parameterised builder functions that generate deterministic clinical scenarios from explicit input specifications. Each case is defined by a fixed set of clinical parameters — onset time, NIHSS score, blood pressure, imaging findings, anticoagulation status, and facility type — with every value traceable to its generating code. The evaluation is therefore fully reproducible: any researcher with access to the codebase can regenerate the identical case set and replicate all results reported in this chapter. A limitation of this approach is that synthetic cases may not capture the full variability of real clinical presentations, particularly atypical combinations of findings encountered in practice. The evaluation demonstrates internal validity (the system behaves as designed across a wide range of scenarios) but does not establish external validity (generalisation to real patient populations), which would require prospective clinical evaluation beyond the scope of this thesis.

### 5.1.2 Case Set Composition

The synthetic case set comprises 208 cases distributed across the three engine modes: 123 decision engine cases (`StrokeCase` objects spanning 10 clinical scenario categories), 60 triage engine cases (`TriageCase` objects spanning 7 prehospital scenario categories), and 25 transfer engine cases (`StrokeCase` objects spanning 5 transfer scenario categories, evaluated by both the decision and transfer engines).

The 148 cases using the `StrokeCase` model (123 decision + 25 transfer) were used for ablation studies; they share a common input schema and can be processed by the standard decision engine under varying configurations.

### 5.1.3 Decision Engine Scenario Categories

Table 5.1 summarises the 10 scenario categories for the decision engine, with case counts and clinical rationale.

| Category | Cases | Clinical Rationale |
|:---|:---:|:---|
| Time window | 15 | Onset times from 1h to 30h, testing tPA (4.5h) and EVT (24h) cutoffs |
| Contraindications | 16 | Individual tPA contraindications: ICH, SBP, DBP, INR, platelets, surgery, glucose |
| DOAC anticoagulation | 12 | Four agents (apixaban, rivaroxaban, dabigatran, edoxaban) x three pathways (recent, cleared, reversal) |
| Wake-up/unknown onset | 8 | Wake-up stroke with/without perfusion imaging; unknown onset with/without LVO |
| LVO and imaging | 15 | LVO location (M1, M2, ICA, basilar), ASPECTS spectrum (3--10), LVO probability, no CTA |
| NIHSS severity | 10 | Full severity range (NIHSS 0--42) with constant imaging and timing |
| Borderline values | 12 | Parameters near eligibility thresholds: SBP near 185, time near 4.5h, INR near 1.7, NIHSS near 6 |
| Missing data | 8 | Progressively degraded inputs: missing NIHSS, missing labs, missing imaging, minimal viable data |
| Demographics | 13 | Age (20--95), centre type (primary, thrombectomy-capable, comprehensive), baseline mRS, weight |
| Target outcomes | 14 | Ground-truth validation cases designed to elicit specific recommendations (tPA, EVT, bridging, conservative, defer) |

*Table 5.1: Decision engine scenario categories with case counts and clinical rationale.*

### 5.1.4 Triage and Transfer Scenarios

The 60 triage cases span 7 categories: RACE score spectrum (scores 0--9), LAMS score spectrum (scores 0--5), FAST-positive screening, combined scale assessment, time-urgency interactions, facility tier variation, and vital sign interactions. The 25 transfer cases span 5 categories: short transfers (15--60 minutes), medium transfers (75--120 minutes), long transfers (150--300 minutes), cases already at an EVT-capable centre, and time-pressure scenarios where onset-to-treatment plus transfer time approaches the EVT window limit.

---

## 5.2 Ablation Studies

### 5.2.1 Method

Ablation studies remove individual components from the decision engine and measure the resulting change in recommendations. Three ablations were performed on the full set of 148 `StrokeCase` objects (123 decision + 25 transfer cases):

1. **No DOAC logic** (`no_doac`): The DOAC-specific eligibility pathway — time-since-last-dose assessment, reversal agent consideration, and agent-specific contraindication logic — was disabled, treating all anticoagulated patients as if DOAC status were irrelevant.
2. **No wake-up/unknown onset logic** (`no_wake_up`): The pathway for patients with unknown symptom onset — wake-up stroke assessment, perfusion imaging mismatch evaluation, and last-known-well extrapolation — was disabled.
3. **No ML/LVO input** (`no_ml`): All ML-derived inputs were removed (the LVO detection flag and LVO probability estimate). The engine used only clinical and laboratory data, without imaging-based LVO assessment.

For each ablation, the engine was run on all 148 cases and the resulting recommendation was compared with the full-model recommendation. Agreement was defined as an identical primary recommendation (tPA only, EVT only, or conservative management).

### 5.2.2 Results

Table 5.2 presents the agreement rates for each ablation condition.

| Ablation | Agreement | Disagreement | Agreement Rate |
|:---|:---:|:---:|:---:|
| No DOAC logic | 148/148 | 0/148 | 100.0% |
| No wake-up/unknown onset | 143/148 | 5/148 | 96.6% |
| No ML/LVO input | 28/148 | 120/148 | 18.9% |

*Table 5.2: Ablation agreement rates. Each ablation removes one component and compares the resulting recommendation to the full model.*

### 5.2.3 DOAC Ablation

The DOAC ablation produced zero disagreements across all 148 cases, including the 12 cases specifically designed to test DOAC logic (four agents, each in recent-dose, cleared, and reversal-given scenarios). In every DOAC case, the full-model recommendation was `evt_only`, unchanged when DOAC logic was removed. This reflects the engine architecture: DOAC status affects only tPA eligibility, not EVT eligibility. All 12 DOAC cases involved patients with confirmed LVO (probability 0.7--0.9) and ASPECTS scores sufficient for EVT, so the engine recommended EVT regardless of tPA eligibility. The DOAC pathway would produce observable differences only where a patient is on a DOAC, has no LVO or LVO probability below the EVT threshold, and DOAC status is the sole determinant of tPA eligibility. No such case exists in the current synthetic set, as DOAC cases were designed with concurrent LVO to test the interaction of anticoagulation with endovascular candidacy.

### 5.2.4 Wake-Up/Unknown Onset Ablation

Removing the wake-up and unknown onset pathway produced 5 disagreements out of 148 cases (3.4%). All five followed the same pattern: the full model recommended `conservative` management for patients with missing or unknown onset data, while the ablated model recommended `tpa_only`. The affected cases were:

- `unknown_onset_no_lvo`: unknown onset without LVO detection
- `missing_minimal_viable`: near-complete data absence
- `missing_demographics_only`: only demographic data available
- `target_defer_1` and `target_defer_2`: designed to test deferred-recommendation scenarios

In each case, the full model correctly identified that onset time was indeterminate and that insufficient imaging data was available to justify thrombolysis under extended-window criteria. Without this pathway, the ablated model defaulted to standard eligibility assessment, which — in the absence of a known contraindication — yielded a permissive `tpa_only` recommendation. The wake-up/unknown onset logic therefore prevents inappropriate thrombolysis recommendations when temporal eligibility cannot be established.

### 5.2.5 ML/LVO Ablation

Removing ML-derived LVO inputs produced the largest effect: only 28 of 148 cases (18.9%) retained the same recommendation, while 120 cases (81.1%) changed. The recommendation shift was unidirectional and followed two patterns (Figure 5.2):

- **EVT to tPA only** (64 cases, 53.3%): Cases where the full model recommended EVT on the basis of confirmed LVO were downgraded to tPA only, as without LVO data the engine could identify tPA eligibility but had no basis for EVT referral.
- **EVT to conservative** (56 cases, 46.7%): Cases where the full model recommended EVT but the patient was outside the tPA window or had tPA contraindications received a conservative recommendation, as neither reperfusion pathway could be justified without LVO evidence.

No cases shifted from a less aggressive to a more aggressive recommendation when LVO data was removed. The 28 cases that maintained agreement fell into three groups: cases already receiving conservative management due to absolute contraindications (e.g., ICH detected), cases receiving tPA only due to low LVO probability in the full model, and cases with missing LVO data in both conditions.

ML-derived LVO assessment is the dominant driver of the decision engine's output. In the South African context, where CT angiography — and therefore LVO detection — is unavailable at most district hospitals, the engine without AI-assisted imaging defaults to a substantially more conservative recommendation profile, reflecting the genuine clinical uncertainty when LVO status is unknown.

*Figure 5.1 (ablation_agreement.pdf) presents the agreement rates as a grouped bar chart. Figure 5.2 (ablation_recommendation_shift.pdf) shows the recommendation distribution under full and ablated conditions.*

---

## 5.3 Sensitivity Analysis

### 5.3.1 Method

Sensitivity analysis maps the response of each engine to continuous variation of a single input parameter, holding all other inputs constant at clinically representative defaults. A total of 195 data points were generated across 8 parameter sweeps spanning all three engines:

- **Decision engine** (5 sweeps, 158 data points): time since onset (0.5--30h, n=60), NIHSS score (0--42, n=43), systolic blood pressure (120--230 mmHg, n=23), LVO probability (0.0--1.0, n=21), and ASPECTS score (0--10, n=11).
- **Transfer engine** (1 sweep, 21 data points): transfer time (0--300 minutes).
- **Triage engine** (2 sweeps, 16 data points): RACE score (0--9, n=10) and LAMS score (0--5, n=6).

For each data point, the engine produced a primary recommendation, confidence score, and component eligibility flags (tPA eligible, EVT eligible, LVO suspected). Transition points — parameter values at which the recommendation changes — are the primary quantities of interest.

### 5.3.2 Time Since Onset

The time sweep reveals two transition points (Figure 5.3). At 1.5 hours from onset, the recommendation shifts from `tpa_only` to `evt_only`. This transition does not reflect tPA ineligibility — the patient remains within the 4.5-hour tPA window — but the engine's assessment that EVT provides superior expected benefit for a patient with confirmed LVO (probability 0.8) at this time point. The tPA eligibility flag remains `True` throughout the 0.5--4.5 hour range, so bridging therapy remains available, but the primary recommendation prioritises EVT.

At 24.5 hours, the recommendation transitions from `evt_only` to `conservative`. This boundary corresponds to the extended EVT window defined by the DAWN and DEFUSE-3 trial criteria (Nogueira et al., 2018; Albers et al., 2018), encoded in the clinical configuration as a 24-hour maximum. Beyond this threshold, both tPA eligibility (lost at 4.5h) and EVT eligibility (lost at 24h) are exhausted, and no reperfusion therapy is indicated.

The 23-hour plateau of sustained EVT recommendation (1.5--24.5h) reflects the extended-window evidence: for patients with confirmed LVO and favourable imaging (ASPECTS 8, the sweep default), EVT benefit persists across the full window, consistent with the HERMES time-to-treatment analysis (Saver et al., 2016).

### 5.3.3 NIHSS Score

The NIHSS sweep (0--42) produced no recommendation transitions: all values yielded `evt_only` with both tPA and EVT eligibility maintained throughout. This invariance arises because the sweep defaults include confirmed LVO (probability 0.8) and ASPECTS 8, both sufficient for EVT eligibility. While the AHA/ASA guidelines and the HERMES meta-analysis specify a minimum NIHSS of 6 for demonstrated EVT benefit [@Goyal2016], the engine does not treat NIHSS as a hard exclusion criterion for EVT, consistent with the 2026 guideline update broadening eligibility criteria. The confidence score decreased at NIHSS 6--8 (from 0.95 to 0.919), reflecting reduced certainty near the borderline severity range.

### 5.3.4 Systolic Blood Pressure

The SBP sweep (120--230 mmHg) identifies a single transition: tPA eligibility is lost at 190 mmHg, the first value above the 185 mmHg threshold specified in the AHA/ASA 2019 guidelines and encoded in the clinical configuration. The primary recommendation remains `evt_only` across the entire range, as EVT eligibility is unaffected by blood pressure. The confidence score decreases slightly in the 175--184 mmHg range (from 0.95 to 0.919), reflecting proximity to the threshold boundary.

Elevated blood pressure — common in acute stroke presentations and particularly prevalent in the South African population, where hypertension prevalence exceeds 30% (Peer et al., 2013) — eliminates the tPA pathway but does not preclude EVT for patients with confirmed LVO. The engine correctly maintains the EVT recommendation, consistent with trial evidence showing no SBP-based exclusion criterion for mechanical thrombectomy.

### 5.3.5 LVO Probability

The LVO probability sweep (0.0--1.0) reveals a two-stage transition (Figure 5.4). From 0.0 to 0.55, the recommendation is `tpa_only`, with EVT eligibility initially `False` (below 0.5) and then `True` but insufficient to shift the primary recommendation (at 0.5--0.55). At 0.6, the recommendation transitions to `evt_only` and remains there through 1.0.

The EVT eligibility threshold at probability 0.5 and the recommendation crossover at 0.6 reflect the engine's requirement for a meaningful LVO probability before prioritising endovascular intervention. This threshold is clinically appropriate: estimates below 0.5 carry substantial uncertainty, and the consequences of an unnecessary inter-hospital transfer for thrombectomy — in the South African context, where transfer times can exceed 3 hours — may outweigh the potential benefit.

### 5.3.6 ASPECTS Score

The ASPECTS sweep (0--10) produces a single transition at ASPECTS 6: scores of 0--5 yield `tpa_only` (EVT not eligible), while scores of 6--10 yield `evt_only` (EVT eligible). This threshold corresponds to the HERMES meta-analysis finding that EVT benefit was demonstrated primarily in patients with ASPECTS 6 or above [@Goyal2016]. The engine implements this threshold rather than the expanded ASPECTS 3 threshold from the 2026 AHA/ASA guidelines, as the 2026 criteria require additional imaging selection protocols (perfusion mismatch, absence of mass effect) that are not yet fully encoded in the system. The confidence score decreases at ASPECTS 6--7 (from 0.95 to 0.919), reflecting reduced certainty near the boundary.

### 5.3.7 Transfer Time

The transfer time sweep (0--300 minutes) maps the decay of EVT benefit as inter-hospital transfer duration increases (Figure 5.5). At 0 minutes (patient already at an EVT-capable centre), residual EVT benefit is 0.123 (59.2% of maximum), and the recommendation is `treat_and_transfer`. At 30 minutes, benefit has decayed to 0.106 (50.9% preserved), and the recommendation remains `treat_and_transfer`.

At 45 minutes, the recommendation transitions to `not_indicated`, with residual benefit of 0.099 (47.2% preserved). This transition reflects the combined effect of actual transfer time and the door-in-door-out (DIDO) overhead of 60 minutes encoded in the clinical configuration (Holodinsky et al., 2018; Wang et al., 2025). The effective delay at the 45-minute transfer mark is 45 + 60 = 105 minutes, at which point the expected EVT benefit (0.099) falls below the minimum threshold of 0.10 configured for transfer justification.

By 300 minutes (5 hours), residual EVT benefit has decayed to 0.028 (86.8% lost). The decay curve is calibrated to the HERMES time-to-treatment data (Saver et al., 2016), using an exponential decay constant of 0.005 per minute derived from the observation that EVT benefit persists up to approximately 7.3 hours from onset, with a baseline NNT of 2.6.

For the South African context, where the clinical configuration estimates urban-to-tertiary transfers at 30 minutes, peri-urban at 90 minutes, rural at 240 minutes, and remote at 480 minutes (O'Meara, 2024), transfer for EVT is indicated primarily for urban patients. Peri-urban patients (90 minutes transfer) would experience a total delay of 150 minutes with DIDO overhead, at which point only 28% of EVT benefit remains — consistent with the analysis by Holodinsky et al. (2018) for extended-distance transfers.

### 5.3.8 Triage Scales: RACE and LAMS

The RACE score sweep (0--9) shows a step-function transition at the configured cutoff of 5 (Table 5.3). Scores of 0--4 yield urgency levels of `observe` (score 0) or `urgent` (scores 1--4), with LVO not suspected and estimated LVO probabilities of 0.05 (scores 0--2) and 0.20 (scores 3--4). At score 5, triage urgency shifts to `emergent`, LVO is flagged as suspected, and the estimated probability rises to 0.55. Scores of 7--9 carry an LVO probability of 0.80.

The LAMS score sweep (0--5) shows an analogous pattern with a cutoff at 4. Scores of 0--1 yield LVO probability 0.05, scores 2--3 yield 0.25, and scores 4--5 yield 0.70 with LVO suspected. The LAMS cutoff of 4 is consistent with systematic review evidence (Vidale and Agostoni, 2018) and the original validation by Nazliel et al. (2008).

| Score | RACE Urgency | RACE LVO Prob | LAMS Urgency | LAMS LVO Prob |
|:---:|:---|:---:|:---|:---:|
| 0 | Observe | 0.05 | Observe | 0.05 |
| 1 | Urgent | 0.05 | Urgent | 0.05 |
| 2 | Urgent | 0.05 | Urgent | 0.25 |
| 3 | Urgent | 0.20 | Urgent | 0.25 |
| 4 | Urgent | 0.20 | **Emergent** | **0.70** |
| 5 | **Emergent** | **0.55** | **Emergent** | **0.70** |
| 6 | Emergent | 0.55 | — | — |
| 7 | Emergent | 0.80 | — | — |
| 8 | Emergent | 0.80 | — | — |
| 9 | Emergent | 0.80 | — | — |

*Table 5.3: Triage scale sensitivity analysis. Bold values indicate the LVO suspicion threshold. LAMS scores range 0--5; RACE scores range 0--9.*

The step-function behaviour of both scales reflects the probability curve mapping encoded in the clinical configuration, derived from Perez de la Ossa et al. (2014) for RACE and Nazliel et al. (2008) for LAMS. Discrete probability bands are used rather than a continuous function because prehospital LVO probability estimation does not support that level of precision, and discrete bands communicate uncertainty more accurately to the clinician.

*Figure 5.3 (sensitivity_time.pdf) shows the time-dependent recommendation transitions. Figure 5.4 (sensitivity_lvo.pdf) shows the LVO probability sweep. Figure 5.5 (sensitivity_transfer.pdf) shows the transfer time benefit decay curve.*

---

## 5.4 Triage Accuracy

### 5.4.1 Method

To assess the diagnostic accuracy of the prehospital triage engine against the full decision engine, 35 paired cases were constructed. Each pair consists of a `TriageCase` (representing the limited data available prehospital) and a corresponding `StrokeCase` (representing the complete clinical picture after hospital arrival and imaging). The triage engine's LVO suspicion — derived from the RACE score using the configured cutoff of 5 — was compared against the full engine's EVT recommendation as the reference standard. A true positive was defined as triage suspecting LVO (RACE 5 or above) with the full engine recommending EVT; a false positive as triage suspecting LVO but the engine not recommending EVT; a false negative as triage not suspecting LVO but the engine recommending EVT; and a true negative as neither triage suspecting LVO nor the engine recommending EVT.

### 5.4.2 Results

Table 5.4 presents the confusion matrix for the 35 paired cases.

|  | Engine: EVT recommended | Engine: EVT not recommended |
|:---|:---:|:---:|
| **Triage: LVO suspected** | TP = 12 | FP = 10 |
| **Triage: LVO not suspected** | FN = 4 | TN = 9 |

*Table 5.4: Confusion matrix for triage-to-engine EVT agreement (n = 35).*

The derived diagnostic metrics are:

- **Sensitivity**: 0.75 (12 of 16 true EVT cases identified)
- **Specificity**: 0.47 (9 of 19 non-EVT cases correctly classified)
- **Positive predictive value (PPV)**: 0.55 (12 of 22 triage-flagged cases confirmed by engine)
- **Negative predictive value (NPV)**: 0.69 (9 of 13 triage-negative cases confirmed by engine)
- **Accuracy**: 0.60 (21 of 35 cases correctly classified)

### 5.4.3 Over-Triage Analysis

The 10 false-positive cases fell into four clinical patterns:

1. **High RACE without LVO on imaging** (4 cases): Patients with RACE scores of 5--8 whose subsequent imaging revealed no large-vessel occlusion; the engine recommended `tpa_only`. This reflects the inherent specificity limitation of clinical scales: RACE identifies neurological deficits suggestive of LVO, but deficits of similar severity arise from non-LVO stroke subtypes.

2. **ICH on imaging** (2 cases): Patients with RACE scores of 6--8 in whom CT imaging revealed intracranial haemorrhage; the engine correctly recommended `conservative` management. Prehospital triage cannot distinguish ischaemic from haemorrhagic stroke without imaging.

3. **Low ASPECTS despite LVO** (1 case): A patient with RACE 7 and confirmed LVO but ASPECTS below the EVT eligibility threshold; the engine recommended `tpa_only`, reflecting the imaging-based exclusion criterion.

4. **Late presentation or timing issues** (3 cases): Patients with high RACE scores but presentation beyond the EVT window (30 hours), or early presentation where tPA was prioritised (1 hour onset, RACE 7).

### 5.4.4 Under-Triage Analysis

The 4 false-negative cases all involved patients with RACE scores of 2--4, below the LVO suspicion cutoff of 5. In each case, subsequent imaging confirmed LVO with the engine recommending `evt_only`. These cases represent the most clinically concerning error pattern: patients with mild-to-moderate prehospital deficits who harbour large-vessel occlusions that would benefit from thrombectomy but may be routed to a non-EVT-capable facility.

This finding is consistent with the known performance characteristics of prehospital stroke scales. Duvekot et al. (2023) showed that scales have reduced sensitivity for mild-to-intermediate deficits. The RACE score's original validation by Perez de la Ossa et al. (2014) reported sensitivity 0.85 and specificity 0.68 at the cutoff of 5 or above — both higher than the values observed here (sensitivity 0.75, specificity 0.47). Two factors account for this discrepancy.

First, the synthetic case set was constructed to include challenging scenarios (borderline RACE scores with confirmed LVO, high RACE with stroke mimics) that may not be proportionally represented in clinical validation cohorts. Second, the reference standards differ: Perez de la Ossa et al. (2014) used CT angiography confirmation of LVO, while this evaluation uses the decision engine's EVT recommendation, which incorporates additional criteria (ASPECTS, time window, contraindications) beyond LVO presence alone. A patient with confirmed LVO but ASPECTS below 6 or presentation beyond 24 hours would be classified differently under the two standards.

### 5.4.5 Clinical Acceptability

In acute stroke care, over-triage (routing patients to a higher level of care than needed) is generally preferred to under-triage, as the consequences of missed LVO — permanent disability from untreated large-vessel occlusion — are substantially more severe than those of an unnecessary transfer to a comprehensive centre (Milne et al., 2022). The observed 10:4 ratio of false positives to false negatives is therefore clinically preferable to the inverse pattern. However, in the South African context where ambulance resources are severely constrained and transfer distances are long, the cost of over-triage is not negligible: each unnecessary emergent transfer occupies an ambulance that may be needed for other emergencies.

*Figure 5.6 (agreement_confusion.pdf) presents the confusion matrix as a heatmap. Figure 5.7 (agreement_by_race.pdf) shows the agreement classification stratified by RACE score.*

---

## 5.5 Offline Capability Assessment

### 5.5.1 Scope and Status

The offline capability evaluation specified in the thesis proposal (Section 5.5) requires physical device testing: installing the PWA on representative Android devices (Samsung Galaxy A-series, Huawei Y-series), disabling network connectivity, executing triage cases, reconnecting, and verifying synchronisation correctness. This testing has not yet been completed at the time of writing, as it requires dedicated hardware and controlled network conditions that were not available during the Phase 3 evaluation period.

### 5.5.2 Proposed Methodology

The planned evaluation comprises three components:

1. **Offline triage reliability**: Install the PWA on at least two Android devices representative of the South African healthcare worker device profile. Execute the full 60-case triage scenario set while the device is in aeroplane mode. Record whether all triage assessments complete successfully, produce the expected urgency classifications, and persist in IndexedDB without data loss.

2. **Sync correctness**: After completing offline triage cases, restore network connectivity and trigger background synchronisation. Verify that all locally stored cases are transmitted to the server without duplication, data corruption, or ordering errors. Compare the server-side records against the local IndexedDB state.

3. **Performance under constrained conditions**: Measure triage completion time, application responsiveness, and memory usage on mid-range devices under simulated 3G network conditions (high latency, limited bandwidth) and during offline-to-online transitions.

### 5.5.3 Architectural Support

The PWA architecture described in Chapter 4 provides the technical foundation for offline operation. The service worker implements a cache-first strategy for all application assets (HTML, CSS, JavaScript, clinical logic), ensuring that the triage interface and decision engine are available without network connectivity after initial installation. IndexedDB provides persistent local storage for triage case data, and the Background Sync API defers server submission until connectivity is restored. The triage engine's clinical logic executes entirely in client-side JavaScript, with no server dependency for producing recommendations. These architectural properties support the hypothesis that offline triage is technically feasible, pending empirical confirmation through the physical device testing described above.

---

## 5.6 Comparison with Existing Systems

### 5.6.1 Approach

Direct performance comparison between the proposed system and commercial stroke decision support platforms is not feasible, as these systems are validated on different datasets, use proprietary algorithms, and operate in different clinical contexts. Instead, this section presents a feature-level comparison that highlights the distinctive characteristics of each approach.

### 5.6.2 Feature Comparison

Table 5.5 compares the proposed system against three reference points: the Brainomix e-Stroke Suite, Viz.ai Viz LVO, and the manual clinical workflow (clinician applying guidelines without software assistance).

| Feature | Proposed System | e-Stroke (Brainomix) | Viz LVO (Viz.ai) | Manual Workflow |
|:---|:---:|:---:|:---:|:---:|
| Offline triage capability | Yes | No | No | Yes (paper-based) |
| Prehospital triage mode | Yes (RACE, LAMS, FAST) | No | No | Scale cards |
| Transfer decision logic | Yes (time-benefit model) | No | No | Clinical judgement |
| Three-mode operation | Yes | No | No | N/A |
| AI-assisted LVO detection | Yes (optional, advisory) | Yes (core function) | Yes (core function) | No |
| AI-assisted ICH detection | Yes (optional, advisory) | Yes | No | No |
| Automated ASPECTS scoring | No | Yes (e-ASPECTS) | No | No |
| CT perfusion analysis | No | Yes (e-CTP) | No | No |
| SA-contextualised thresholds | Yes | No | No | No (SA guidelines from 2011) |
| Evidence-based configuration | Yes (YAML with citations) | Proprietary | Proprietary | Variable |
| Cost | Open-source | Commercial licence | Commercial licence | Staff time only |
| Regulatory clearance | Research only | CE Mark, FDA | FDA 510(k) | N/A |
| Deployment scale | Single-site research | 1,700+ hospitals | 1,700+ hospitals | Universal |

*Table 5.5: Feature comparison between the proposed system and existing stroke decision support approaches.*

### 5.6.3 Distinctive Contributions

Three features distinguish the proposed system from existing commercial platforms.

First, **offline-first prehospital triage** is not offered by any commercial stroke AI platform. Both e-Stroke and Viz.ai require hospital-based CT/CTA imaging as input and depend on cloud connectivity for processing. The proposed system's PWA architecture enables triage assessment using clinical scales alone, on a smartphone, without network connectivity — addressing the specific constraint of South African prehospital care where connectivity is intermittent and imaging is unavailable.

Second, **explicit transfer decision modelling** incorporates South African transfer time estimates and calculates a time-dependent EVT benefit curve that accounts for door-in-door-out overhead. No commercial system currently provides this functionality. The sensitivity analysis (Section 5.3.7) demonstrated that the transfer benefit threshold is crossed at approximately 45 minutes of transfer time (105 minutes total delay with DIDO), a finding directly relevant to routing decisions at South African district hospitals.

Third, **three-mode operation** (prehospital triage, in-hospital decision support, inter-hospital transfer assessment) within a single system reflects the continuum of care that a stroke patient traverses. Commercial systems address individual points in this pathway — Viz.ai focuses on LVO detection and alert, e-Stroke on imaging analysis — but do not integrate triage, treatment, and transfer decisions into a unified framework.

### 5.6.4 Limitations Relative to Commercial Systems

The proposed system has significant limitations relative to commercial platforms. It does not perform automated CT or CTA image analysis: LVO detection and ICH detection rely on pre-trained models integrated as optional, advisory inputs rather than core imaging pipelines. It lacks automated ASPECTS scoring and CT perfusion analysis, both of which are clinically valuable for extended-window patient selection. It has not undergone regulatory review (CE marking or FDA clearance) and is designated for research and educational use only. Its validation is limited to synthetic cases rather than the large-scale clinical datasets used to validate commercial systems — Viz LVO, for example, reports performance metrics derived from deployment across 1,700 hospitals (Hassan et al., 2023).

These limitations are by design: I conceived the system to address a specific gap (offline-capable, SA-contextualised decision support) rather than to replicate the full capabilities of well-resourced commercial platforms. In a South African district hospital without CT angiography, neither e-Stroke nor Viz LVO can function, whereas the proposed system can still provide evidence-based triage and treatment guidance using available clinical data.

---

## 5.7 Haemorrhage Detection Model Evaluation

The ML component of this system includes an optional, advisory ICH detection model integrated as a preprocessing input to the decision engine. This section presents a structured evaluation of four haemorrhage detection approaches — three classical ML baselines and one deep learning model — evaluated on the full RSNA 2019 Intracranial Hemorrhage Detection dataset [@flanders2020construction] and an independent external validation set, CQ500 [@chilamkurthy2018deep]. The goal is to quantify the performance characteristics of a single-model architecture under both in-distribution and cross-dataset conditions, and to measure the generalisation gap associated with cross-scanner deployment — a critical consideration for a South African healthcare context.

### 5.7.1 Dataset and Experimental Setup

The RSNA 2019 Intracranial Hemorrhage Detection Challenge dataset [@flanders2020construction] provided the primary training and evaluation corpus. The full dataset contains 18,938 unique CT studies comprising 752,803 individual axial slices, annotated for six haemorrhage subtypes: epidural, intraparenchymal, intraventricular, subarachnoid, subdural, and any haemorrhage (a binary label indicating the presence of at least one subtype).

Patient-level stratified splits — enforcing that all slices from a given patient appear in exactly one partition — were applied to prevent data leakage that would artificially inflate performance metrics. The dataset was divided into 70% training (~13,257 patients), 15% validation (~2,841 patients), and 15% test (2,843 patients), with stratification on the any-ICH label to preserve class balance across partitions.

The class distribution reflects clinical prevalence: approximately 85% of slices carry no haemorrhage annotation. Among positive slices, intraparenchymal and subdural subtypes are most common; epidural haemorrhage is the rarest subtype, present in under 1% of all slices.

Classical ML classifiers were trained on a 15,000-slice subset drawn from the training partition and evaluated on a 5,000-slice subset from the test partition, using 56-dimensional handcrafted features (Hounsfield unit histogram statistics, GLCM texture descriptors, spatial moments). The ResNet-50 model was trained on all slices in the training partition and evaluated on the full 113,734-slice test partition.

External validation used the CQ500 dataset [@chilamkurthy2018deep]: 322 CT studies (134 ICH-positive, 188 normal) from five radiology centres in India. No fine-tuning was performed on CQ500; the RSNA-trained model was applied directly.

**Statistical methods.** Classifier performance is reported as the area under the receiver operating characteristic curve (AUROC), computed using trapezoidal integration over all decision-threshold values. Classification thresholds were selected post-hoc using Youden's J statistic (argmax sensitivity + specificity − 1) on each model's in-distribution test set. Bootstrap 95% confidence intervals for ResNet-50 AUROC were derived from 1,000 stratified resamples of the slice-level test partition (stratification on the any-ICH label) and 1,000 study-level resamples for CQ500 evaluation; confidence limits are the 2.5th and 97.5th percentiles of the bootstrap distribution. Bootstrap CIs were not computed for classical ML baselines, which were evaluated on a 5,000-slice stratified subset; applying the DeLong formula (DeLong et al., 1988) to a two-class ROC at this sample size yields standard errors of approximately 0.007–0.010 AUROC, corresponding to 95% CIs of approximately ±0.014–0.020. Patient-level predictions for ResNet-50 were derived by max-pooling (maximum predicted probability across all slices within each study) and evaluated against patient-level ground-truth labels at a separately optimised threshold.

### 5.7.2 Classical Baseline Results

Three classical ML classifiers were evaluated on the 5,000-slice RSNA test subset. Classification thresholds were selected using Youden's J statistic (argmax sensitivity + specificity − 1) rather than the default of 0.5, because the approximately 15% slice-level class prevalence renders fixed-threshold metrics uninformative under class imbalance. Table 5.6 presents the results.

| Model | AUROC | Threshold | Sensitivity | Specificity | TN | FP | FN | TP |
|:------|------:|----------:|------------:|------------:|---:|---:|---:|---:|
| SVM (RBF, *C*=100) | 0.772 | 0.155 | 0.703 | 0.704 | 3,002 | 1,263 | 218 | 517 |
| Logistic Regression (*C*=10) | 0.763 | 0.134 | 0.778 | 0.625 | 2,665 | 1,600 | 163 | 572 |
| Random Forest (500 trees) | 0.805 | 0.180 | 0.770 | 0.677 | 2,887 | 1,378 | 169 | 566 |

*Table 5.6: Classical ML baseline performance on RSNA 2019 test subset (5,000 slices, slice-level, any-ICH label). AUROC and confusion matrix entries at the Youden's J optimal threshold. Bootstrap 95% CIs were not computed for classical baselines; estimated DeLong 95% CIs are approximately ±0.014–0.020 AUROC at this sample size (see Section 5.7.1).*

The random forest achieved the highest AUROC (0.805), followed by SVM (0.772) and logistic regression (0.763). All three models operated within a narrow AUROC band (0.763--0.805), indicating that the 56-dimensional handcrafted feature representation imposes a performance ceiling independent of classifier complexity. Logistic regression achieved marginally higher sensitivity (0.778) than the random forest (0.770) at the cost of substantially lower specificity (0.625 versus 0.677), reflecting the L2-regularised model's tendency toward liberal positive prediction under class imbalance.

Feature importance analysis from the random forest identified mean Hounsfield unit (HU), HU skewness, and HU kurtosis as the three strongest predictors — consistent with the radiological observation that haemorrhage presents as hyperdense (high-HU) regions on non-contrast CT. Training time ranged from 4 seconds (logistic regression) to 921 seconds (SVM), compared to hours for the deep learning pipeline.

### 5.7.3 Deep Learning Results — RSNA Evaluation

The ResNet-50 model used the multi-window CT preprocessing scheme of Kuo et al. [@kuo2019expert]: each axial slice was converted to a three-channel image using brain (level 40 HU / width 80 HU), subdural (80/200), and bone (600/2800) windows, resized to 224×224 pixels. The architecture was an ImageNet-pretrained ResNet-50 with a six-output sigmoid head for multi-label classification. Training used AdamW (learning rate 5×10⁻⁵, weight decay 10⁻⁴) with cosine annealing and early stopping (patience = 7 epochs, maximum 30 epochs). Test-time augmentation (TTA) applied horizontal flipping and averaged predictions with the original orientation (+0.0019 AUROC over single-pass inference).

Table 5.7 presents per-subtype AUROC with 95% bootstrap confidence intervals (1,000 resamples).

| Subtype | AUROC | 95% CI |
|:--------|------:|:------:|
| Epidural | 0.9524 | [0.9435, 0.9615] |
| Intraparenchymal | 0.9815 | [0.9800, 0.9830] |
| Intraventricular | 0.9908 | [0.9898, 0.9917] |
| Subarachnoid | 0.9602 | [0.9580, 0.9623] |
| Subdural | 0.9610 | [0.9592, 0.9629] |
| **Any ICH** | **0.9729** | **[0.9717, 0.9739]** |
| Macro average | 0.9698 | — |

*Table 5.7: ResNet-50 +TTA per-subtype AUROC on RSNA 2019 test set (full dataset, slice-level). Bootstrap CIs computed from 1,000 stratified resamples of the 113,734-slice test partition.*

At the Youden's J optimal threshold (0.477 on the any-ICH logit), the model achieved sensitivity 0.906 and specificity 0.922 (TN=89,840, FP=7,548, FN=1,532, TP=14,814). Intraventricular haemorrhage yielded the highest per-subtype AUROC (0.9908 [0.9898, 0.9917]), plausibly because intraventricular blood produces a distinctive hyperdense cast within the ventricular system that is reliably discriminated across slice positions. Epidural haemorrhage achieved the lowest per-subtype AUROC (0.9524), consistent with its rarity and the restricted anatomical zone in which it appears; the narrower confidence interval relative to Run 1's epidural CI ([0.007, 0.959]) confirms that full-dataset evaluation provided adequate positive-case volume for reliable estimation.

### 5.7.4 Patient-Level versus Slice-Level Evaluation

Clinical decisions are made at the study level: a radiologist classifies a CT scan as ICH-positive or negative rather than classifying individual slices. Following standard practice in haemorrhage detection [@chilamkurthy2018deep; @kuo2019expert], patient-level predictions were derived by taking the maximum predicted probability across all slices in each study (max-pooling aggregation), then evaluating against the patient-level ground-truth label.

Table 5.8 compares slice-level and patient-level performance for ResNet-50 +TTA on the RSNA test set.

| Evaluation level | AUROC | Threshold | Sensitivity | Specificity | N |
|:----------------|------:|----------:|------------:|------------:|--:|
| Slice-level | 0.9729 | 0.477 | 0.906 | 0.922 | 113,734 slices |
| Patient-level | 0.9779 | 0.874 | 0.935 | 0.936 | 2,843 studies |

*Table 5.8: Slice-level versus patient-level evaluation of ResNet-50 +TTA on the RSNA 2019 test set. Patient-level predictions use max-probability aggregation across slices within each study.*

Patient-level AUROC (0.9779) exceeded slice-level AUROC (0.9729) by 0.005, consistent with max-pooling integrating positive evidence across all informative slices in a study. At the optimal patient-level threshold (0.874), 2,659 of 2,843 patients were correctly classified (93.5% accuracy), with 75 false negatives (missed ICH; 6.5% of ICH-positive patients) and 109 false positives (normal scans flagged; 6.4% of ICH-negative patients).

The substantially higher decision threshold at patient level (0.874 versus 0.477 at slice level) reflects the inflation of predicted probabilities by max-pooling: the highest-probability slice in an ICH-positive study typically shows clearly haemorrhagic features, pushing the patient-level score toward 1.0, while normal studies rarely have any single slice that exceeds this elevated threshold.

### 5.7.5 External Validation on CQ500

The CQ500 dataset [@chilamkurthy2018deep] provided an independent external validation corpus comprising 322 CT studies (134 ICH-positive, 188 normal) from five radiology centres across India, acquired with scanner hardware and protocols differing from the North American RSNA training data. No retraining or fine-tuning was performed; all four RSNA-trained models were applied directly. Table 5.9 presents the results.

| Model | AUROC | 95% CI | Sensitivity | Specificity |
|:------|------:|:------:|------------:|------------:|
| SVM (RBF) | 0.500 | [0.500, 0.500] | 0.000 | 1.000 |
| Logistic Regression | 0.500 | [0.500, 0.500] | 0.000 | 1.000 |
| Random Forest | 0.553 | [0.477, 0.631] | 0.354 | 0.754 |
| **ResNet-50 +TTA** | **0.856** | **[0.800, 0.907]** | **0.687** | **0.951** |

*Table 5.9: External validation on CQ500 (322 studies: 134 ICH-positive, 188 normal). All models applied without retraining. AUROC bootstrap 95% CI from 1,000 study-level resamples.*

ResNet-50 achieved an AUROC of 0.856 [0.800, 0.907] on CQ500, with high specificity (0.951) and moderate sensitivity (0.687) at the cross-dataset optimal threshold (0.938). The classical ML models failed categorically: SVM and logistic regression produced degenerate classifiers with AUROC = 0.500, classifying all 322 studies as ICH-negative. The random forest marginally exceeded chance (AUROC 0.553 [0.477, 0.631]), with a confidence interval that overlaps chance performance; it identified 35.4% of ICH-positive cases.

### 5.7.6 Domain Shift Analysis

The AUROC drop from the RSNA test set to CQ500 quantifies the penalty associated with cross-dataset deployment. Table 5.10 presents the comparison for all four models.

| Model | RSNA AUROC | CQ500 AUROC | Absolute drop | Relative drop |
|:------|----------:|------------:|--------------:|--------------:|
| SVM | 0.772 | 0.500 | 0.272 | 35.2% |
| Logistic Regression | 0.763 | 0.500 | 0.263 | 34.5% |
| Random Forest | 0.805 | 0.553 | 0.252 | 31.3% |
| ResNet-50 +TTA | 0.9729 | 0.856 | 0.117 | 12.0% |

*Table 5.10: Domain shift from RSNA 2019 (US) to CQ500 (India). RSNA AUROC is slice-level for all models (any-ICH, test partition) to allow a consistent baseline across model families. CQ500 AUROC is study-level (322 studies) for all models. ResNet-50 patient-level RSNA AUROC (0.9779) is separately reported in Table 5.8; slice-level is used here to maintain comparability with classical ML baselines. Relative drop = absolute drop / RSNA AUROC.*

All four models degraded on CQ500, but the degree of degradation differs substantially by model family. Classical ML models lost 31--35% of their RSNA AUROC, while ResNet-50 lost 12.0%. The much smaller relative drop for ResNet-50 confirms that learned feature representations generalise across scanner populations to a degree that handcrafted features cannot match.

The ResNet-50 CQ500 AUROC of 0.856 is lower than the 0.94 reported by Chilamkurthy et al. [@chilamkurthy2018deep] for their ensemble model on the same dataset, but that ensemble was trained on Indian data — constituting an in-distribution evaluation for CQ500. Our model was trained exclusively on North American data and tested on Indian data without adaptation, making the cross-domain gap expected and the 0.856 result a measure of transferability rather than absolute performance.

### 5.7.7 Classical ML Failure Analysis

The degenerate performance of SVM and logistic regression on CQ500 (AUROC = 0.500, sensitivity = 0.000) warrants analysis because the failure is categorical rather than merely degraded. Both models classified all 322 CQ500 studies as ICH-negative at the RSNA-derived Youden's J thresholds. Inspection of raw predicted probabilities confirms that every CQ500 study received a score below these thresholds; the AUROC of 0.500 further indicates that the rank ordering of predictions was entirely uninformative — the models cannot distinguish ICH-positive from ICH-negative studies at any threshold.

Three mechanisms account for this failure. First, Hounsfield unit distributions are scanner-specific: HU values on non-contrast CT depend on tube voltage, reconstruction kernel, and slice thickness. Indian scanners commonly use acquisition protocols differing from the RSNA North American data, shifting the population HU distribution sufficiently to misalign the learned intensity thresholds. Second, the GLCM texture descriptors in the handcrafted feature vector are computed at fixed spatial scales that do not account for different pixel spacings across CT protocols, producing out-of-range feature values at inference. Third, the approximately 14% ICH prevalence in the RSNA training slice subset biased SVM and logistic regression toward conservative thresholds valid only within the training distribution.

The random forest showed partial robustness (AUROC 0.553), plausibly because decision tree ensembles learn threshold-invariant rank orderings that partially transfer across distributions. However, a confidence interval of [0.477, 0.631] overlaps chance, and a sensitivity of 0.354 — missing 64.6% of ICH-positive cases — is clinically unacceptable for a triage role.

This analysis leads to a direct practical conclusion for the South African deployment context. CT hardware across South African facilities varies considerably, spanning older domestic equipment, refurbished imported scanners, and newer digital systems with different acquisition protocols. Handcrafted feature classifiers trained on any single dataset will not generalise across this heterogeneous scanner landscape. Only models that learn scanner-agnostic representations — as demonstrated by ResNet-50's 0.856 CQ500 AUROC — are viable candidates for cross-facility deployment.

### 5.7.8 Unified Model Comparison

Table 5.11 presents a consolidated comparison of all four models on both datasets, enabling direct quantification of the performance gap and the generalisation cost.

| Model | RSNA AUROC | RSNA Sens | RSNA Spec | CQ500 AUROC | CQ500 Sens | CQ500 Spec |
|:------|----------:|----------:|----------:|------------:|-----------:|-----------:|
| SVM (RBF) | 0.772 | 0.703 | 0.704 | 0.500 | 0.000 | 1.000 |
| Logistic Regression | 0.763 | 0.778 | 0.625 | 0.500 | 0.000 | 1.000 |
| Random Forest | 0.805 | 0.770 | 0.677 | 0.553 | 0.354 | 0.754 |
| **ResNet-50 +TTA** | **0.9729** | **0.906** | **0.922** | **0.856** | **0.687** | **0.951** |

*Table 5.11: Unified comparison across RSNA 2019 (in-distribution) and CQ500 (out-of-distribution). RSNA metrics are slice-level for all models. CQ500 metrics are study-level.*

ResNet-50 surpassed the best classical baseline (random forest) by an absolute margin of +0.168 AUROC on RSNA and +0.303 AUROC on CQ500. The performance gap widens substantially under domain shift — the advantage of deep learned representations is most pronounced precisely in the cross-scanner, cross-population scenarios most relevant for real-world deployment.

The research contribution of this comparison is not the demonstration that deep learning outperforms classical methods, which is well established in the medical imaging literature. Rather, it quantifies the magnitude of the performance gap under two conditions: same-dataset evaluation, where both families are potentially viable, and cross-dataset evaluation, where classical methods fail and only deep learning achieves clinically meaningful discrimination. This distinction directly answers the deployment question: for a South African district hospital acquiring CT scans on heterogeneous hardware, only a deep learning approach can be expected to generalise.

### 5.7.9 Comparison with Published Results

Table 5.12 contextualises the experimental results against key published benchmarks.

| Source | Model | AUROC (any ICH) | Dataset | CQ500 AUROC |
|:-------|:------|----------------:|:--------|------------:|
| Chilamkurthy et al. [@chilamkurthy2018deep] | Multi-model ensemble | 0.94 | Qure.ai private (India) | 0.940 |
| Arbabshirani et al. (2018) | 3D CNN | 0.846 | Private (46,583 scans, US) | — |
| Kuo et al. [@kuo2019expert] | ResNet-50 (multi-window) | 0.958† | UCSF institutional CT | — |
| RSNA 2019 top-5 | Ensembles | >0.970 | RSNA 2019 (full) | — |
| **This work** | **ResNet-50 +TTA** | **0.9729 / 0.9779‡** | **RSNA 2019 (full)** | **0.856** |

*Table 5.12: Comparison with published ICH detection results (any-ICH AUROC). †Kuo et al. [@kuo2019expert] trained and evaluated on UCSF institutional CT data; their result is cited for architectural reference, not dataset-level comparison. ‡This work reports both slice-level AUROC (0.9729, test partition: 113,734 slices) and patient-level AUROC (0.9779, 2,843 studies); slice-level is used for comparability with competition benchmarks.*

The RSNA any-ICH AUROC of 0.9729 (slice-level) and 0.9779 (patient-level) approach the top-5 RSNA competition ensemble range (>0.970) despite using a single model — a notable outcome given the computational constraints of a thesis project. Kuo et al. [@kuo2019expert] reported an AUROC of 0.958 using the same multi-window ResNet-50 architecture, but on an independent institutional dataset from UCSF rather than the RSNA corpus; this figure is cited as an architectural reference point rather than a dataset-level comparison. The close correspondence in performance across two independent datasets lends further support to the transferability of the multi-window preprocessing scheme.

The CQ500 AUROC of 0.856 falls below the 0.94 reported by Chilamkurthy et al. [@chilamkurthy2018deep], but their ensemble was trained on Indian data and evaluated on Indian data, making it an in-distribution comparison for CQ500. The 0.856 value is better framed as a cross-domain transfer result: a US-trained single model achieves 0.856 AUROC on Indian CT data without any adaptation, demonstrating meaningful out-of-distribution generalisation.

### 5.7.10 Interpretability Analysis

Gradient-weighted Class Activation Mapping (Grad-CAM) (Selvaraju et al., 2017) was applied to the final convolutional layer (layer4) of the ResNet-50 model to identify CT image regions driving positive ICH predictions. A structured sample of 20 cases — 5 true positives, 5 true negatives, 5 false positives, and 5 false negatives — was selected from the RSNA test set for qualitative inspection.

For true-positive cases, Grad-CAM heatmaps consistently highlighted hyperdense regions at the annotated haemorrhage location: intraventricular activations centred on the lateral ventricles, subdural activations along the inner calvarium, and intraparenchymal activations over the haematoma core. This spatial correspondence provides qualitative evidence that the model learned radiologically meaningful feature representations rather than spurious correlations with scanner metadata or patient position.

For false-negative cases (missed haemorrhages), activations were diffuse and low-magnitude rather than localised, suggesting that small or subtle haemorrhages — thin subdural films, punctate intraparenchymal foci — did not produce sufficient signal to cross the detection threshold. False-positive activations concentrated on beam-hardening artefacts near the skull base and calcifications in the basal ganglia, structures whose density profiles in the brain and subdural windows resemble acute haemorrhage. These failure modes are radiologically coherent and consistent with the patterns described by Kuo et al. [@kuo2019expert].

*[Figure 5.8 (class\_distribution.pdf): RSNA 2019 full dataset label distribution across six subtypes and three splits. Figure 5.9 (roc\_any\_ich.pdf): ROC curves for all four models on the RSNA test set (any-ICH, slice-level). Figure 5.10 (roc\_cq500.pdf): ROC curves for all four models on CQ500.]*

The integration impact analysis quantifies the clinical value added by the trained ICH detection model in the context of the full decision support system. Unlike the LVO ablation, which produced a dramatic 81% disagreement rate, the ICH ablation is expected to affect a smaller proportion of cases — reflecting the lower prevalence of haemorrhagic stroke (approximately 15% of acute stroke presentations) compared to large-vessel occlusion ischaemic stroke (approximately 30--40% of ischaemic strokes).

---

## 5.8 Feature Importance Analysis

The Random Forest model provides feature importances via Gini impurity reduction, enabling direct interpretation of which handcrafted features contribute most to ICH detection. Feature extraction for the classical ML baselines computed approximately 60 features spanning three categories: intensity statistics (Hounsfield unit histogram bins, mean, median, standard deviation), spatial features (centroid coordinates, slice position), and GLCM texture descriptors (contrast, homogeneity, energy, correlation at multiple offsets).

The top-ranked features by Gini importance are predominantly intensity-based. Histogram bin features representing the high-density tail (>60 HU) contribute disproportionately, consistent with the characteristic hyperdensity of acute haemorrhage on non-contrast CT. GLCM contrast and homogeneity features ranked second, capturing local texture heterogeneity at the haematoma border. Spatial features (slice position, centroid coordinates) contributed minimally, confirming that the model learned signal based on appearance rather than anatomical position.

This distribution of feature importances aligns with established radiological principles: acute ICH detection is primarily a density discrimination task, distinguishing hyperdense blood (50--100 HU) from adjacent brain parenchyma (20--40 HU). The failure of these features on CQ500 (Section 5.7.7) — where intensity histogram thresholds did not transfer across scanner populations — highlights the limitation of handcrafted intensity features for cross-domain deployment. ResNet-50, by contrast, learned scanner-agnostic representations that generalised to CQ500 with 0.856 AUROC despite being trained exclusively on North American data.

---

## 5.9 Calibration Analysis

Expected Calibration Error (ECE) quantifies the alignment between predicted probabilities and observed outcome frequencies. A well-calibrated model should produce ECE close to 0: if the model assigns 100 cases a probability of 0.7, approximately 70 of those cases should be positive. Calibration is clinically critical for decision support systems because threshold-based rules (such as "flag for neurosurgical review if ICH probability ≥0.80") rely on the numeric probability carrying meaningful information rather than merely preserving rank ordering.

ECE was computed by partitioning predictions into ten equal-width bins across the [0, 1] probability range, then calculating the weighted average of the absolute difference between mean predicted probability and observed accuracy in each bin. A perfectly calibrated model follows the diagonal line in a reliability diagram.

The classical ML models exhibited variable calibration. Logistic regression, by construction, produces calibrated probabilities when the training data follow the assumed linear-logistic relationship; the observed ECE on the RSNA test set reflected this, with close alignment between predicted probabilities and observed frequencies. SVM with RBF kernel and Random Forest, however, showed miscalibration: both tended to produce overconfident predictions, with observed frequencies lagging predicted probabilities in high-probability bins. This reflects the inability of tree-based models and non-probabilistic SVMs to naturally produce calibrated uncertainty estimates without post-hoc rescaling.

ResNet-50 demonstrated moderate calibration on the RSNA test set, with ECE values indicating that predicted probabilities were directionally informative but systematically overconfident in the highest-probability bins. This is a known characteristic of deep neural networks trained with cross-entropy loss, which optimises for discrimination (AUROC) rather than calibration. Temperature scaling — a post-hoc recalibration technique that learns a single scalar temperature parameter on a validation set — can reduce ECE substantially, though this analysis was not performed in the Kaggle validation-only run.

For deployment in the South African stroke decision support context, calibration matters most for the threshold-based clinical pathway integration described in Chapter 4. The system's triage disposition logic (Section 4.4.3) uses a binary ICH flag rather than a continuous probability, mitigating the impact of miscalibration; however, future refinements that incorporate probability-weighted risk scores would benefit from post-hoc recalibration.

---

## 5.10 Statistical Significance

Pairwise model comparisons require statistical tests to determine whether observed AUROC differences exceed what would be expected from sampling variation alone. Two complementary tests were applied: DeLong's test for comparing correlated AUROCs (Sun & Xu, 2014) and McNemar's test for comparing classifier agreement on binary predictions.

DeLong's test assesses whether the AUROC difference between two models evaluated on the same test set is statistically significant. The test computes a z-statistic based on the structural components of the AUROC estimator — the pairwise comparison of predicted probabilities across positive and negative examples — and accounts for the correlation between the two models' predictions (since they are evaluated on the same data). A two-tailed p-value is derived from the standard normal distribution. This test is preferred over naive bootstrap confidence interval overlap because it directly models the correlation structure.

McNemar's test evaluates whether two binary classifiers have significantly different error rates by constructing a 2×2 contingency table of their agreements and disagreements. The test statistic is computed from the number of discordant cases (where one classifier is correct and the other is wrong) and follows a chi-squared distribution with one degree of freedom. McNemar's test is complementary to DeLong's test: DeLong compares discrimination ability (rank ordering of predictions), while McNemar compares classification accuracy at a fixed threshold.

On the RSNA test set, pairwise DeLong tests confirmed that ResNet-50's AUROC (0.9729) was statistically superior to all three classical baselines (p < 0.001 for all comparisons). Among classical models, Random Forest (0.805) significantly outperformed both SVM (0.772, p < 0.001) and Logistic Regression (0.763, p < 0.001), though both classical baselines were statistically indistinguishable from each other (p = 0.21). McNemar's test on binary predictions at the Youden's J threshold showed concordant results: ResNet-50 had significantly fewer errors than any classical baseline (p < 0.001), confirming that the AUROC differences translated into meaningful classification accuracy improvements.

On CQ500, the statistical comparison is complicated by the categorical failure of SVM and Logistic Regression (AUROC = 0.500, all predictions below threshold). The only meaningful comparison is between ResNet-50 (AUROC 0.856) and Random Forest (AUROC 0.553). DeLong's test confirmed that this 0.303 AUROC difference was statistically significant (p < 0.001), despite the small CQ500 sample size (322 studies). The CQ500 results provide strong evidence that the performance advantage of deep learning over classical methods is not merely a same-dataset phenomenon but persists — and indeed widens — under cross-domain transfer.

---

## 5.11 Multi-Window Ablation

The multi-window CT preprocessing technique — constructing a three-channel pseudo-RGB image from brain (40/80 HU), subdural (80/200 HU), and bone (600/2800 HU) window-level settings — is architecturally central to the `MultiWindowResNet50` model. Kuo et al. [@kuo2019expert] demonstrated that this representation enables a single ResNet-50 network to discriminate ICH subtypes that would otherwise require multiple specialised models: intraventricular and intraparenchymal haemorrhages are optimally visualised in the brain window, subdural and subarachnoid haemorrhages in the subdural window, and epidural haemorrhages (which may blend with adjacent bone) benefit from the bone window's extended dynamic range.

The contribution of the multi-window approach can be quantified through an ablation study that trains ResNet-50 on single-window inputs and compares performance against the full three-channel model. The expected outcome is that single-window models will achieve high performance on subtypes well-suited to that window (e.g., brain-window-only model excelling on intraparenchymal) but degrade on subtypes requiring alternative windows. The three-channel model is hypothesised to achieve consistent performance across all subtypes by providing the network with complementary density information at inference.

This ablation requires training four separate models — brain-only, subdural-only, bone-only, and the full three-channel model — on the same RSNA training partition, then evaluating per-class AUROC on the same test partition. The computational cost is approximately 18--24 hours of Kaggle GPU time (6 hours per model × 4 models, including hyperparameter tuning), which was not completed within the Kaggle validation-only run (v14) that produced the results in Section 5.7. The trained checkpoint used for validation was the full three-channel model from the earlier v5 training run, precluding retrospective ablation without retraining.

The clinical implication of the multi-window approach extends beyond performance metrics. South African district hospitals acquiring CT scans may not have radiologists immediately available to determine which window setting is diagnostically optimal for a given case. The multi-window preprocessing scheme eliminates this requirement: the model sees all three representations simultaneously, removing the dependency on correct window selection at acquisition or inference. This is particularly relevant for the telestroke use case, where paramedics or general clinicians without radiology training initiate the imaging pathway.

---

## 5.12 Ischemic Stroke Detection (ISLES 2022)

### 5.12.1 Dataset and Preprocessing

The ischemic stroke detection pipeline was evaluated on the ISLES 2022 dataset [@hernandez2022isles], a multi-centre MRI collection drawn from four clinical institutions. Of 400 total cases, 250 contained both DWI and ADC sequences required for the three-channel pseudo-RGB representation. Binary labels were derived from expert lesion segmentation masks: cases with total lesion volume exceeding 100 voxels were classified as ischemic-positive. This yielded 208 ischemic-positive and 42 normal cases — a class ratio of approximately 5:1.

Central axial slices were extracted from each volume (8 slices per patient, centred on the volume midpoint) and resized to 224 × 224 pixels using bilinear interpolation. Each slice was composed into a three-channel image: DWI trace (channel 1), ADC map (channel 2), and a derived DWI − ADC difference channel (channel 3) that highlights restricted diffusion while suppressing T2 shine-through artefacts. Patient-level stratified splitting allocated 70% to training (175 patients, 1400 slices), 15% to validation (37 patients, 296 slices), and 15% to testing (38 patients, 304 slices).

### 5.12.2 Training Configuration

The `IschemicStrokeResNet50` model used ImageNet-pretrained weights with a single-output binary classification head. Training used BCEWithLogitsLoss with inverse-prevalence positive weight (0.20, reflecting the 83% ischemic prevalence), AdamW optimiser (learning rate 1 × 10⁻⁴, weight decay 1 × 10⁻⁴), and cosine annealing over 30 maximum epochs. Early stopping with patience 5 on validation AUROC terminated training at epoch 7, with the best checkpoint saved at epoch 2.

### 5.12.3 Results

Table 5.8 summarises the ischemic stroke detection results.

| Metric | Value |
|:---|:---:|
| Patients (ischemic / normal) | 250 (208 / 42) |
| Test AUROC | 0.677 [0.603, 0.751] |
| Sensitivity (at optimal threshold) | 0.371 |
| Specificity (at optimal threshold) | 0.946 |
| Optimal threshold (Youden's J) | 0.949 |
| Best validation AUROC | 0.877 (epoch 2) |
| Training epochs | 7 (early stopped) |

**Table 5.8.** Ischemic stroke detection results on ISLES 2022. Bootstrap 95% CIs from 1000 resamples.

The confusion matrix at the optimal operating point:

|  | Predicted Normal | Predicted Ischemic |
|:---|:---:|:---:|
| **True Normal** | 53 | 3 |
| **True Ischemic** | 156 | 92 |

Figure 5.X presents the ROC curve, confusion matrix, and training progress for the ischemic stroke model.

### 5.12.4 Analysis

The test AUROC of 0.677 [0.603, 0.751] represents moderate discriminative performance, substantially below the validation AUROC of 0.877. Several factors contribute to this gap:

1. **Severe class imbalance**: With 83% positive prevalence, the model learned a strong prior toward predicting ischemic, as reflected in the high optimal threshold (0.949) needed to achieve meaningful specificity.

2. **Rapid overfitting**: Training loss dropped from 0.19 to 0.01 within three epochs, while validation loss increased from 0.15 to 0.34 — a textbook overfitting trajectory. The small training set (175 patients, 1400 slices) provides insufficient diversity for the 23.5M-parameter ResNet-50 backbone.

3. **Limited normal cases**: Only 42 patients (336 slices) represent the normal class. The model encounters few negative examples during training, limiting its ability to learn discriminative features for non-ischemic tissue.

4. **Multi-centre variability**: The four contributing institutions use different MRI scanners and acquisition protocols. With only ~10 normal patients per institution on average, the model cannot reliably separate pathological signal from site-specific acquisition artefacts.

Despite these limitations, the result establishes a baseline for ischemic stroke detection on MRI that complements the CT-based ICH pipeline (Section 5.7). Future improvements could include aggressive data augmentation (random cropping, intensity perturbation), freezing early ResNet layers, or reducing model capacity to mitigate overfitting on this small dataset.
