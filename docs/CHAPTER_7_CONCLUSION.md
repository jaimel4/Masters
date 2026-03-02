# Chapter 7: Conclusion

This chapter summarises the contributions of the work (Section 7.1), revisits each research question posed in the thesis proposal (Section 7.2), identifies directions for future work (Section 7.3), and offers closing remarks (Section 7.4).

---

## 7.1 Summary of Contributions

In this thesis, I presented the design, implementation, and evaluation of a three-mode stroke decision support system intended for the South African healthcare context. The system operates across the stroke care continuum — from prehospital triage with degraded inputs and no connectivity, through district hospital telestroke consultation with remote specialist review, to comprehensive in-hospital decision support at tertiary centres — addressing a care pathway for which no integrated software solution previously existed.

Ten contributions were made.

First, a **multi-modal clinical decision support system** was developed that encodes current AHA/ASA 2019 guideline criteria for tPA eligibility, EVT eligibility, and treatment selection, with selected elements of the 2026 AHA/ASA update documented in the configuration for future integration. The system operates in three modes (standard, prehospital triage, and telestroke), each tailored to the personnel, equipment, and connectivity available at different tiers of the South African health system. All clinical thresholds are externalised in a YAML configuration file with mandatory evidence citations, enabling guideline updates without code changes.

Second, **transfer-aware decision logic** was implemented that incorporates realistic South African transport times into EVT benefit calculations. The transfer engine models time-dependent benefit decay calibrated to the HERMES meta-analysis (Saver et al., 2016) and accounts for door-in-door-out overhead. The sensitivity analysis identified a transfer threshold at approximately 45 minutes (105 minutes total with DIDO), beyond which EVT benefit falls below the configured minimum — a finding with direct routing implications for urban, peri-urban, and rural South African facilities.

Third, an **offline-capable mobile triage tool** was built as a Progressive Web Application using service workers for asset caching, IndexedDB for persistent local storage, and a client-side JavaScript triage engine that mirrors the server-side Python implementation. The PWA enables stroke triage assessment on mid-range Android devices without network connectivity, with background synchronisation when connectivity is restored.

Fourth, a **systematic comparison of classical machine learning and deep learning approaches** for intracranial haemorrhage detection was conducted on the RSNA 2019 Intracranial Hemorrhage Detection dataset \cite{RSNA2019}, comprising 18,938 patients and 752,803 DICOM slices. Classical baselines (support vector machine, logistic regression, random forest) trained on 56-dimensional handcrafted features and a transfer-learned ResNet-50 convolutional neural network with multi-window CT preprocessing were evaluated using patient-level AUROC with 1,000-resample bootstrap confidence intervals, with statistical significance assessed through DeLong's test for AUROC comparisons and McNemar's test for classification accuracy differences. Model calibration was quantified using Expected Calibration Error before and after temperature scaling. ResNet-50 achieved an AUROC of 0.973 [0.972, 0.974] on the RSNA test split, compared with 0.805, 0.772, and 0.763 for random forest, SVM, and logistic regression respectively — a margin of +0.168 AUROC over the best classical baseline. The best-performing model was integrated into the decision engine as an optional, advisory input for ICH probability estimation, replacing the previous stub implementation.

Fifth, a **telestroke session workflow** was implemented that structures the remote consultation process between a spoke facility (district hospital) and a hub facility (tertiary centre). The workflow supports session initiation, specialist connection, clinical data sharing, engine-assisted recommendation generation, specialist review with override capability, transfer evaluation, and session completion — all with a complete audit trail that satisfies POPIA accountability requirements. The audit subsystem logs every decision engine evaluation, ML inference call, and specialist override to an immutable database table, with API middleware automatically capturing request metadata and response times. Data protection was implemented through CT image non-persistence (only derived outputs are stored), role-based access control, and minimal data collection in the offline triage mode.

Sixth, **regulatory-style documentation** was prepared following IEC 62304 principles, including a Software Requirements Specification, risk analysis, architecture documentation, and a model card for the pre-trained imaging models. While no regulatory submission was made, these artefacts demonstrate the engineering practices necessary for eventual regulatory review.

Seventh, the **evaluation methodology** — comprising 208 synthetic cases, three ablation studies, eight sensitivity sweeps, and a triage-to-engine agreement analysis — provided a systematic characterisation of the system's behaviour. The evaluation identified LVO assessment as the dominant driver of recommendations (81.1% impact), confirmed calibration of transition points to published clinical thresholds, and quantified the triage engine's diagnostic accuracy (sensitivity 0.75, specificity 0.47) with a clinically preferable over-triage bias.

Eighth, **external validation of the ICH detection model** was conducted on the CQ500 dataset \cite{chilamkurthy2018deep}, comprising 322 studies (134 ICH-positive, 188 normal) acquired at institutions in India — a population and scanner distribution distinct from the RSNA 2019 training data. ResNet-50 achieved an AUROC of 0.856 [0.800, 0.907] on CQ500, compared with near-chance performance by all three classical models (SVM: 0.500, LR: 0.500, RF: 0.553). The 0.117 AUROC drop from RSNA (0.973) to CQ500 (0.856) quantifies the domain shift between the US training distribution and an international, lower-resource deployment context, establishing a benchmark for the expected performance degradation when the model is applied to South African CT data.

Ninth, **integration of the trained ICH detection model** into the decision engine enabled measurement of the downstream impact of automated imaging analysis on clinical recommendations. By comparing recommendations generated with and without the ICH probability estimate, the evaluation quantified how imaging model errors (false positives, false negatives) propagate through the decision pipeline and affect treatment pathways, informing the design of human-in-the-loop review mechanisms.

Tenth, an **ischemic stroke detection pipeline** was implemented to complement the haemorrhagic detection capability, addressing the majority stroke subtype (85% of cases). The pipeline targets the ISLES 2022 challenge dataset for automated lesion segmentation from diffusion-weighted imaging, with a U-Net architecture prepared for training. While the ICH model addresses the exclusion criterion for thrombolysis, the ischemic pipeline provides positive confirmation of ischaemic injury, supporting both treatment selection and prognostic outcome prediction.

---

## 7.2 Research Questions Revisited

### 7.2.1 RQ1: Multi-Modal Design Across the Stroke Care Continuum

*How can a clinical decision support system be designed to operate across the stroke care continuum — from prehospital triage with degraded inputs to in-hospital telestroke decision-making — while maintaining evidence-based recommendations appropriate to the South African healthcare context?*

The system addresses this question through a layered architecture with three stateless decision engines sharing a common clinical configuration layer. The standard decision engine evaluates full clinical data against AHA/ASA guideline criteria and produces treatment recommendations with benefit estimates. The triage engine accepts simplified prehospital inputs (RACE, LAMS, or FAST scale scores, basic vitals, and onset time) and produces urgency classifications with LVO probability estimates. The transfer engine models time-dependent EVT benefit decay and produces transfer recommendations that account for South African transport distances.

The central design principle is **degraded-input handling**: each engine produces useful output when clinical data is incomplete, flagging missing fields as uncertainty factors and reducing confidence rather than refusing to operate. This addresses the South African reality where district hospitals may lack laboratory results, imaging, or specialist assessment at the time of initial evaluation.

The evaluation confirmed clinically coherent outputs across all three modes. Sensitivity analysis showed that transition points align with published thresholds, and the triage-to-engine agreement analysis showed that the simplified triage mode produces routing recommendations directionally consistent with the full engine's output, albeit with the inherent limitations of scale-based assessment discussed in Chapter 6.

### 7.2.2 RQ2: Transfer Time Impact on Treatment Recommendations

*What is the impact of incorporating transfer time into treatment benefit calculations on the recommended treatment pathway for patients presenting at district and regional hospitals in South Africa, where transfer distances to tertiary centres can exceed 200 km?*

The transfer sensitivity analysis provided a direct answer. EVT benefit decays exponentially with transfer time, crossing the configured minimum benefit threshold at approximately 45 minutes of transfer time. When the 60-minute door-in-door-out overhead is included, the total delay at this threshold is 105 minutes, at which point residual EVT benefit drops to 0.099 (47.2% of maximum preserved).

Applied to South African transfer estimates (O'Meara, 2024), this means: urban transfers (~30 minutes) remain within the benefit threshold and transfer for EVT is indicated; peri-urban transfers (~90 minutes) exceed the threshold with only 28% of benefit preserved, favouring treat-in-place with thrombolysis; and rural transfers (~240 minutes) place the patient far beyond any meaningful EVT benefit window. The DIDO overhead of 60 minutes was identified as the dominant modifiable factor in the transfer time budget, suggesting that process optimisation at the spoke facility may yield greater benefit than efforts to reduce physical transport time.

This finding replaces ad hoc judgement about transfer with a quantitative framework calibrated to the HERMES time-to-treatment data and parameterised for South African distances.

### 7.2.3 RQ3: Offline PWA Reliability

*Can a Progressive Web Application with offline-first architecture provide reliable stroke triage on devices and connectivity profiles typical of South African healthcare workers?*

The system demonstrates architectural feasibility but not empirical reliability. The PWA implements the technical requirements for offline operation: a service worker with cache-first strategy for application assets, IndexedDB for persistent local storage, a client-side JavaScript triage engine that executes without server dependency, and the Background Sync API for deferred data submission. The JavaScript triage engine mirrors the Python server-side implementation, ensuring parity between online and offline assessments.

As acknowledged in Chapter 5 (Section 5.5) and Chapter 6 (Section 6.5.4), empirical testing on physical devices — Samsung Galaxy A-series and Huawei Y-series smartphones under aeroplane mode, intermittent 3G, and battery constraints — has not been completed. The planned methodology is documented but results are not yet available. This research question therefore receives a partial answer: the technical architecture supports offline triage, but reliability on representative South African devices remains unvalidated.

### 7.2.4 RQ4: Prehospital Scale Comparison

*How do simplified prehospital stroke scales (LAMS, RACE) compare in their downstream effect on triage disposition when integrated into an automated decision system, and which is most practical for South African emergency medical services?*

The sensitivity analysis characterised both scales. RACE (scored 0–9) transitions to LVO-suspected status at a cutoff of 5, with LVO probability rising from 0.05 (scores 0–2) to 0.55 (scores 5–6) and 0.80 (scores 7–9). LAMS (scored 0–5) transitions at a cutoff of 4, with LVO probability rising from 0.05 (scores 0–1) to 0.70 (scores 4–5). Both scales produce step-function transitions consistent with the published validation data (Perez de la Ossa et al., 2014; Nazliel et al., 2008).

The triage-to-engine agreement analysis, conducted using RACE as the primary scale, found sensitivity of 0.75 and specificity of 0.47. The four under-triage cases all involved patients with RACE scores of 2–4 — below the LVO suspicion cutoff — who harboured confirmed LVO, consistent with the findings of Duvekot et al. (2023) regarding reduced sensitivity for mild-to-moderate deficits.

RACE is the more practical choice for South African EMS for three reasons: it has the higher AUROC in comparative studies (0.83 vs 0.79 per Duvekot et al., 2021); its 0–9 scoring range provides finer granularity than LAMS (0–5); and it includes head and gaze deviation assessment, which adds sensitivity for posterior circulation events. However, both scales share the fundamental limitation that mild-to-moderate LVO presentations may score below the suspicion cutoff, and neither scale can substitute for imaging-based LVO confirmation.

### 7.2.5 RQ5: Classical vs Deep Learning for ICH Detection

*How do classical machine learning approaches compare with deep convolutional neural networks for automated intracranial haemorrhage detection on non-contrast CT, and what detection accuracy is achievable when a model trained on a public benchmark dataset is integrated into a clinical decision support system?*

The systematic comparison of classical machine learning baselines (SVM, logistic regression, random forest) and a transfer-learned ResNet-50 \cite{kuo2019expert} on the full RSNA 2019 dataset \cite{RSNA2019} (18,938 patients, 752,803 slices) produced a clear hierarchy of performance. On the RSNA test split, ResNet-50 achieved an AUROC of 0.973 [0.972, 0.974], compared with 0.805 (random forest), 0.772 (SVM), and 0.763 (logistic regression). At the Youden's J optimal threshold (0.477), ResNet-50 achieved sensitivity of 0.906 and specificity of 0.922 at slice level, and sensitivity of 0.935 and specificity of 0.936 at patient level (AUROC 0.978). The +0.168 AUROC margin over the best classical baseline confirms that handcrafted radiomics features (56-dimensional histograms, GLCM texture, spatial statistics) are insufficient for reliable ICH detection; spatial, morphological, and density patterns captured by end-to-end learned representations are necessary.

External validation on the CQ500 dataset \cite{chilamkurthy2018deep} (322 studies from Indian institutions) quantified the domain shift between the US-sourced training distribution and an international, lower-resource context. ResNet-50 retained an AUROC of 0.856 [0.800, 0.907], while all three classical models failed to generalise (SVM and LR: AUROC 0.500; RF: 0.553 [0.477, 0.631]). The learned features of the CNN captured ICH-relevant patterns — blood density on CT, morphology, and location — that transfer across scanner makes and patient populations; handcrafted intensity statistics are scanner-specific and do not. The 0.117 AUROC drop from RSNA to CQ500 establishes a lower bound on the expected performance degradation when the model is applied to South African CT data acquired under different acquisition protocols. Integration of the ResNet-50 checkpoint into the decision engine provided an advisory ICH probability estimate for cases where CT imaging is available, as documented in Chapter 5.

---

## 7.3 Future Work

Eight directions for future work follow from the findings and limitations discussed in Chapter 6.

**Clinical validation.** The most pressing next step is expert clinician review of the system's recommendations. This should proceed in two stages: first, a retrospective panel review in which experienced stroke physicians assess the appropriateness of engine recommendations for a representative sample of synthetic cases; and second, a comparison against retrospective treatment decisions from a South African stroke centre, measuring agreement between the engine's recommendations and the decisions made by treating clinicians. These studies would provide the clinical validation that is currently absent and would inform calibration of the utility model parameters.

**Pilot deployment at a South African facility.** A controlled pilot deployment at a district hospital — ideally one with an established referral pathway to a tertiary stroke centre — would provide real-world data on usability, workflow integration, clinician acceptance, and the practical challenges of operating clinical decision support in the South African healthcare environment. The pilot should include structured observation of clinician interactions with the system, measurement of time-to-decision, and qualitative feedback from medical officers and nursing staff.

**Offline PWA testing on physical devices.** The empirical offline testing described in Chapter 5 (Section 5.5) should be completed on representative Android devices under realistic conditions: aeroplane mode operation, intermittent 3G connectivity, background synchronisation after reconnection, and performance on devices with limited memory and storage. This testing is needed to substantiate the architectural claim that offline triage is reliable on the devices available to South African healthcare workers.

**Utility model calibration.** The benefit calculation constants — including the SICH penalty weight of 0.5 and the bridging therapy increment — should be calibrated against clinical outcome data. This requires access to a dataset of stroke treatment decisions and outcomes, ideally from a South African institution, to determine whether the model's recommendations align with observed treatment benefits. The bridging therapy artefact identified in Chapter 6 (Section 6.2.2) should be addressed through this calibration.

**Ethical and equity evaluation.** The ethical dimensions of AI-assisted clinical decision support — algorithmic bias, equity of access across facility tiers, and the transparency of automated recommendations — were addressed architecturally in the system design (Chapter 3, Section 3.12.3) but have not been empirically evaluated. Future work should assess whether the system's recommendations exhibit systematic bias across patient demographics (age, sex, comorbidity profiles prevalent in the South African population), and whether the degraded-input mode at under-resourced facilities produces equitable recommendation quality relative to the full-input mode at tertiary centres.

**Multilingual interface.** Localisation of the triage interface into isiZulu, isiXhosa, Afrikaans, and Sesotho — the most widely spoken South African languages among healthcare workers — would reduce usability barriers and support broader deployment. This should be informed by user research with the target clinician population to ensure accurate translation of clinical terminology and usability across language versions.

**Fine-tuning on South African CT data.** The ICH detection model was trained on the RSNA 2019 dataset, which comprises scans from US institutions. Fine-tuning on South African CT scans — acquired on the scanner models and patient demographics characteristic of the local context — would reduce the domain shift quantified by the CQ500 external validation. This requires a data-sharing agreement with a South African stroke centre and ethical clearance for a retrospective imaging study.

**Expanded architecture comparison.** The current model comparison covers three classical classifiers and one CNN architecture (ResNet-50). Future work should evaluate EfficientNet, Vision Transformers, and ensemble methods on the same dataset to determine whether more complex architectures yield meaningful performance gains in the single-GPU setting relevant to resource-constrained deployment.

---

## 7.4 Closing Remarks

South Africa faces a stroke care crisis characterised by near-zero thrombolysis rates, 80% late presentation, no telestroke infrastructure, a 15-year guideline gap, and vast geographic distances between patients and specialist care. The system presented in this thesis does not solve these structural problems — no software can substitute for CT scanners, neurologists, ambulances, or updated national guidelines. What it offers is a structured, evidence-based framework that makes current clinical knowledge accessible at points in the care pathway where it is absent: in the ambulance, at the district hospital, and during remote consultation.

The evaluation showed that the system produces clinically coherent recommendations, that its transition points are calibrated to published evidence, and that its three-mode design addresses the constraints of the South African healthcare environment. It also showed, with equal clarity, the limitations: the dominance of LVO assessment means the system's greatest potential impact requires imaging that most facilities lack; the triage engine cannot reliably detect all LVO cases through clinical scales alone; and the absence of clinical validation means the recommendations have not been tested against real-world clinical judgement or patient outcomes.

These limitations are not incidental — they reflect the structural realities of stroke care in a resource-constrained setting. The gap between what evidence-based stroke care requires and what the South African health system can currently provide is the central challenge this thesis sought to characterise, quantify, and partially address. The system is designated for research and educational use only, and clinical validation remains a prerequisite for any deployment beyond this scope. The work presented here provides the technical foundation and evaluation framework upon which such validation can be built.
