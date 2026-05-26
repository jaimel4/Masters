# Pass 1: Contribution Claim Audit and Internal Consistency Sweep

**Thesis:** A Telestroke Decision Support System for South Africa
**Candidate:** Jaime Kruger
**Degree:** MSc Computer Science, Stellenbosch University, December 2026
**Examiner role:** Senior external examiner (Pass 1 of 5)
**Pages examined:** 328 (full thesis PDF)
**Date of examination:** 2026-05-26

---

## PART 1: Contribution Claims (Section 1.6, pp. 4–5)

Section 1.6 lists nine numbered contributions ("items 2–9 describe the supporting components"). Each is assessed below against the evidence presented elsewhere in the thesis.

---

### Contribution 1: "[Artefact] A three-mode stroke decision-support platform for the South African context"

**Claim (p. 4):** "covering prehospital triage, district-hospital telestroke, and tertiary-centre decisions, with evidence-based rule logic, a complete audit trail, and regulatory-style documentation following IEC 62304 principles."

**Evidence found:**
- Chapter 8 describes and evaluates six clinical decision engines (standard tPA/EVT, triage, transfer, screening/CHW, follow-up, and decision-theoretic framework) — confirmed on p. 170: "a sixth engine" and p. 172: "six clinical decision support engines."
- Chapter 9 describes the telestroke platform with spoke/hub interfaces, WebSocket workflow, Jitsi video integration, CT viewer (Section 9.5–9.8).
- Chapter 10 describes the architecture: 5-layer design (p. 205), REST API, Supabase/PostgreSQL persistence, audit trail (Section 10.5), IEC 62304-style documentation (Section 10.9).
- Section 10.9.5 (p. 222): CI with "2,019 tests with 90% coverage."
- Abstract (p. ii): "six clinical decision engines" — consistent.
- Platform evaluation (Section 9.9, p. 214): 2,019 tests, 90% coverage, 70 modules, 55 API endpoints.

**Discrepancy:** The contribution says "three-mode" (prehospital triage, district-hospital telestroke, tertiary-centre). The thesis actually implements **six** engines. The "three modes" framing is architecturally coherent (the six engines map onto three operational contexts), but the contribution text does not mention the follow-up engine, CHW screening engine, or decision-theoretic framework. These are separately described in Chapter 8 (Sections 8.15–8.18) as additional engines. The contribution understates the actual scope.

**Evaluation quality:** The platform is evaluated only through automated tests and synthetic cases. Section 11.5.3 (p. 243) explicitly states: "No clinician reviewed the engine's recommendations during this evaluation." Section 11.5.9 (p. 248): "No real patient data was evaluated... This absence of prospective clinical validation is the most fundamental limitation of the thesis."

**Rating: SUPPORTED** — The artefact exists as described. The "three-mode" framing is accurate at the architectural level. The evaluation establishes internal validity only. The thesis is transparent about this limitation.

---

### Contribution 2: "[Artefact] Transfer-aware treatment logic"

**Claim (p. 4):** "that incorporates realistic South African road-ambulance transfer times into EVT benefit calculations and surfaces the bridging/transfer/conservative-care trade-off at the district-hospital decision point."

**Evidence found:**
- Chapter 8 sensitivity analysis (Section 8.4, pp. 153–155): Transfer time decay modelled with exponential benefit decay calibrated to HERMES data (Saver et al. 2016). Threshold at 45 minutes transfer time (105 minutes total with DIDO).
- Chapter 11 (Section 11.3.2, pp. 235–236): Applied to South African contexts using O'Meara (2024) estimates — urban (30 min), peri-urban (90 min), rural (240 min). System correctly recommends transfer for urban, treat-in-place for peri-urban, conservative for rural.
- Section 11.8.2 (p. 258): RQ2 answered with direct quantitative finding.
- Section 11.7 contribution summary (p. 255): "Sensitivity analysis identified a transfer threshold at 45 minutes (105 minutes total with DIDO), beyond which EVT benefit falls below the configured minimum."

**Assessment:** The transfer logic is implemented, exercised through sensitivity analysis on synthetic cases, and produces clinically plausible results. The O'Meara (2024) transport estimates provide the South African grounding. However, the DIDO overhead of 60 minutes is a fixed parameter, not empirically derived from South African facilities. Section 11.5.2 (p. 242): "The SICH penalty weight of 0.5 is a calibration parameter that was set based on clinical judgement rather than empirical optimisation against outcome data."

**Rating: SUPPORTED** — The logic is implemented and demonstrated through sensitivity analysis. The South African contextualisation uses published transport estimates. The thesis acknowledges the parametric assumptions (Section 11.5.2, 11.5.12).

---

### Contribution 3: "[Artefact] An offline-first progressive web application"

**Claim (p. 4):** "targeting mid-range Android devices with intermittent 3G/4G connectivity, including a community-health-worker screening tool and a prehospital triage interface. Logic parity with the full-input engine is verified by an automated test suite; on-device offline operation on representative hardware has not yet been tested."

**Evidence found:**
- Chapter 9 (Section 9.3–9.4): PWA architecture with service worker (cache-first strategy), IndexedDB for local storage, client-side JavaScript triage engine, Background Sync API.
- Section 9.8: CHW mobile screening tool with FAST-based protocol.
- Section 8.11.1 (p. 164): "physical device testing was not conducted within the scope of this thesis."
- Section 11.5.4 (p. 243): "The PWA offline functionality described in Chapter 8 has not been tested on physical devices. Service worker caching, IndexedDB persistence, background synchronisation, and the client-side JavaScript triage engine are verified through automated tests in a development environment, but empirical testing on representative Android devices (Samsung Galaxy A-series, Huawei Y-series) under realistic conditions (aeroplane mode, intermittent 3G, battery constraints) has not been completed."
- Section 11.8.3 (p. 258): "This research question receives a partial answer: the technical architecture supports offline triage, but reliability on representative South African devices remains unvalidated."
- Section 10.10.3 (p. 224): Claims PWA is "under 500 KB after gzip compression."
- Test evidence: 23 integration tests for offline capability (per Section 8.11).

**Assessment:** The contribution text itself already qualifies: "on-device offline operation on representative hardware has not yet been tested." This is unusually honest for a contribution claim. The PWA exists, passes automated tests, but has never been demonstrated functioning offline on a physical device.

**Rating: SUPPORTED** — The claim is self-limiting and accurate. The architecture is implemented and tested in development; real-device validation is explicitly deferred. RQ3 receives only a "partial answer" (Section 11.8.3).

---

### Contribution 4: "[Artefact] A WebSocket-based hub-and-spoke telestroke workflow"

**Claim (p. 5):** "with specialist override and mandatory rationale documentation, integrating a CT viewer with standard stroke windowing presets and real-time session status."

**Evidence found:**
- Chapter 9 (Sections 9.5–9.7): Full telestroke workflow described — session initiation, specialist connection, clinical data sharing, engine-assisted recommendation generation, specialist review with override capability, transfer evaluation, session completion.
- Section 9.5: CT viewer with brain (W:80/L:40), subdural (W:215/L:75), and bone (W:2800/L:600) presets.
- Section 9.6: WebSocket protocol for real-time session status.
- Section 9.7: Specialist override with mandatory rationale documentation.
- Section 10.5 (p. 214): Audit trail logging every decision engine evaluation, ML inference call, and specialist override.
- Platform evaluation: 2,019 tests cover API integration including WebSocket routes (Section 10.9.4).

**Assessment:** The telestroke workflow is fully described and implemented. However, it has never been tested with real clinicians in any capacity. Section 11.5.3 (p. 243): "No clinician reviewed the engine's recommendations during this evaluation. No comparison was made between the system's output and the treatment decisions that would have been made by an experienced stroke physician." The telestroke platform "has not been evaluated against real users, so no latency or usability measurements are reported" (Section 1.5, p. 4).

**Rating: SUPPORTED** — The artefact exists as described. No user testing has occurred, but the contribution does not claim that it has. The thesis appropriately scopes this as an engineering artefact.

---

### Contribution 5: "[Empirical study] A deep-learning intracranial-haemorrhage detection pipeline"

**Claim (p. 4):** "trained on the RSNA 2019 benchmark, externally validated on the CQ500 dataset, and compared against classical machine-learning baselines, integrated into the decision engine as an advisory component."

**Evidence found:**
- Chapter 6: Full ICH detection pipeline. Three architectures (DenseNet-121, EfficientNet-B3, ResNet-50) on RSNA 2019 (18,938 patients, 752,803 slices).
- Section 6.2 (reported in Chapter 6 summary, p. 103): DenseNet-121 AUROC 0.975 [0.974, 0.976]; EfficientNet-B3 0.974 [0.973, 0.975]; ResNet-50 0.900 [0.897, 0.902].
- Classical baselines: SVM 0.772, LR 0.763, RF 0.805 (Section 11.7, p. 256).
- External validation on CQ500 (322 studies): DenseNet-121 0.832 [0.782, 0.881]; classical models collapsed (SVM 0.500, LR 0.500, RF 0.553) (Chapter 6 summary, p. 103–104).
- Integration into decision engine: DenseNet-121 as optional advisory input for ICH probability (Section 11.7, p. 256; Section 8.14 describes the integration architecture).
- Window ablation study: brain+subdural+bone 0.973 → brain-only 0.808 (abstract, p. ii).
- 1,000-resample bootstrap CIs, DeLong's test, McNemar's test, ECE calibration (Section 11.7, p. 255–256).

**Assessment:** This is a thoroughly conducted empirical study with appropriate statistical methodology. The comparison is fair (same splits, same preprocessing where applicable). External validation on CQ500 provides genuine cross-population evidence. The 0.143 AUROC domain shift is a key finding with direct South African implications.

**Rating: SUPPORTED** — All claimed elements (training, external validation, classical comparison, integration) are demonstrated with quantitative evidence.

---

### Contribution 6: "[Empirical study] A deep-learning ischaemic-stroke detection pipeline"

**Claim (p. 5):** "trained on the ISLES 2022 benchmark at both slice and patient level, together with an outcome-prediction model trained on International Stroke Trial data, integrated into the decision engine as advisory components."

**Evidence found:**
- Chapter 7: Full ISLES pipeline. ResNet-50 on ISLES 2022 (250 cases, 4 institutions). Three-channel input: DWI trace, ADC map, DWI×ADC product.
- Section 7.2 (p. 106): Patient-level stratified splitting (175 train / 37 validation / 38 test).
- Results (Section 11.7, p. 257): Slice-level AUROC 0.776 [0.736, 0.819]; patient-level AUROC 0.811 [0.632, 0.949].
- Section 11.5.6 (p. 246): Acknowledges "moderate discriminative performance that is not yet clinically deployable" — training loss overfitting within 3 epochs, wide CI due to only 38 test patients, 42 normal cases insufficient for learning site-specific artefacts.
- IST outcome prediction: Logistic Regression AUROC 0.786 [0.769, 0.803], outperforming PLAN (0.717) and iScore (0.756) with p < 0.001 (abstract, p. ii; Section 11.1, p. 230).
- Integration: Both models integrated as "advisory components" (Section 11.7, p. 257).

**Assessment:** The claim is honest — it says "trained on" not "achieving clinical-grade performance." The ISLES results are modest (wide CIs, small test set) but real. The IST outcome model is a genuine contribution (novel application of IST data for this purpose). Section 11.5.6 appropriately characterises the ISLES model as establishing "feasibility" rather than clinical readiness.

**Rating: SUPPORTED** — Both sub-components (ISLES detection, IST outcome) are demonstrated with quantitative results. The thesis is transparent about the ISLES model's limitations.

---

### Contribution 7: "[Empirical study] A systematic domain-adaptation and uncertainty-quantification study"

**Claim (p. 5):** "for RSNA→CQ500 domain shift, comparing supervised fine-tuning with five unsupervised methods (CORAL, DANN, SHOT, TENT, CoTTA) and characterising epistemic and aleatoric uncertainty via MC-Dropout ensembles and selective prediction. Mondrian conformal prediction infrastructure is implemented but not experimentally evaluated in this thesis."

**Evidence found:**
- Section 6.9 (Domain Adaptation, pp. 95–98): Five DA methods + supervised fine-tuning evaluated.
- Results (Section 11.8.5, p. 260): CORAL 0.842 (+1.0 pp); DANN 0.822 (-1.0 pp); SHOT 0.795 (-3.7 pp); TENT 0.832 (0.0); CoTTA 0.832 (0.0). Supervised fine-tuning on all labelled CQ500: 1.000 (overfit).
- Uncertainty quantification (Section 6.8, referenced in Section 11.9.1): MC Dropout T=20 passes, temperature scaling, aleatoric decomposition via dual-head model.
- Deep ensemble (Section 11.8.5, p. 260): Four-seed ensemble (42, 123, 789, 1024), RSNA 0.9730, CQ500 0.8387 (+0.7 pp over single model), inter-seed disagreement as uncertainty signal.
- Selective prediction: "deferring the 10% most uncertain cases to human review removed the majority of misclassifications from the automated pipeline while retaining throughput on unambiguous slices" (p. 261).
- Mondrian conformal prediction: explicitly "implemented but not experimentally evaluated in this thesis" (contribution text itself, p. 5) — honest self-limitation.

**Assessment:** This is a comprehensive DA study with six methods compared on the same target set. The UQ characterisation includes both epistemic (ensemble disagreement, MC Dropout variance) and aleatoric (dual-head entropy) components. Selective prediction provides the practical deployment link.

**Rating: SUPPORTED** — All claimed experiments are reported with quantitative results. The self-qualification about Mondrian conformal prediction is accurate.

---

### Contribution 8: "[Empirical study + artefact] A federated-learning implementation"

**Claim (p. 5):** "(FedAvg, FedProx, FedBN) evaluated under synthetic hospital partitions with Dirichlet non-IID allocation, demonstrating that distributed training matches centralised performance under realistic data heterogeneity. The infrastructure additionally supports Opacus-backed differentially private SGD, Top-k gradient compression with error feedback, and pairwise-masking secure aggregation; these mechanisms are implemented and unit-tested but not experimentally evaluated in this thesis."

**Evidence found:**
- Section 6.10 (pp. 98–104): Full FL experimental setup and results.
- Table 6.13 (p. 100): FedAvg 0.9776, FedProx 0.9773, FedBN 0.9741 (best round) declining to 0.9645 by round 5. Centralised baseline 0.975.
- Table 6.14 (p. 100): Heterogeneity sweep — α=0.1: 0.9739; α=0.5: 0.9776; α=10.0: 0.9779. All within centralised CI [0.974, 0.976].
- Figure 6.15 (p. 101): Convergence curves including DP-SGD results.
- **Table 6.15 (p. 102): DP-SGD results — σ=0.5: 0.7813 (ε=4.63); σ=1.0: 0.7736 (ε=4.63); σ=2.0: 0.7666 (ε=4.63).** This is crucial — see PART 2 for the contradiction.
- Section 11.9.2 (p. 261): "The differential-privacy experiments showed that formal DP-SGD guarantees (ε ≈ 4.6, δ = 10⁻⁵) reduce AUROC to approximately 0.78, with the dominant cost arising from the required GroupNorm conversion rather than noise injection."
- Top-k compression, secure aggregation: described in the FL stack (Section 6.10.1 methods), but no experimental results beyond unit tests.

**Critical finding:** The contribution text says DP-SGD, Top-k compression, and secure aggregation are "implemented and unit-tested but not experimentally evaluated in this thesis." However, **DP-SGD IS experimentally evaluated** — Table 6.15 reports full results with three noise multipliers, and Figure 6.15 plots the DP convergence curves. Section 11.9.2 discusses the DP results as completed findings. The contribution text appears to be a stale draft that was not updated after the DP experiments were completed.

**Rating: SUPPORTED (but contribution text is STALE)** — The experimental results exceed what the contribution claims. FedAvg/FedProx/FedBN are demonstrated as claimed. DP-SGD is ALSO experimentally evaluated (Table 6.15, Figure 6.15, Section 11.9.2), contradicting the contribution text's claim that it was "not experimentally evaluated." Top-k compression and secure aggregation remain correctly described as unit-tested only.

---

### Contribution 9: "[Methodology] A systematic evaluation suite"

**Claim (p. 5):** "comprising synthetic decision cases, ablation studies, sensitivity analyses, triage-to-engine agreement analysis, and external validation, supported by an automated test suite."

**Evidence found:**
- Chapter 8 evaluation (pp. 145–180): 208 synthetic cases (123 decision, 60 triage, 25 transfer — per Section 11.5.1, p. 242).
- Three ablation studies: LVO removal (81.1% impact), DOAC pathway (0% disagreements), wake-up stroke (3.4% impact) — Section 11.1, p. 229.
- Eight sensitivity analyses: time-dependent benefit, blood pressure, LVO probability, ASPECTS, transfer time, onset time, renal function, age (identified from Chapter 8 content, confirmed in Section 11.7, p. 256: "208 synthetic cases, three ablation studies, eight sensitivity sweeps").
- Triage-to-engine agreement: sensitivity 0.75, specificity 0.47 on 35 paired cases (Section 11.1, p. 230; Section 11.2.3, p. 232).
- External validation: CQ500 for ICH (Chapter 6), ISLES 2022 for ischaemic stroke (Chapter 7).
- Automated test suite: 2,019 tests, 90% coverage (Section 9.9, p. 214).

**Assessment:** The evaluation methodology is systematic and well-structured. The ablation studies identify the dominant driver (LVO), the sensitivity analyses confirm calibration to published thresholds, and the triage comparison quantifies parity with the full engine. However, the entire evaluation operates on synthetic cases without any external validity check against real clinical decisions.

**Rating: SUPPORTED** — All claimed evaluation components are present and quantified. The methodology provides internal validity. The absence of external clinical validity is a limitation, not a contradiction of this contribution claim.

---

## PART 2: Internal Contradictions

---

### CONTRADICTION 1 — Differential Privacy "Not Completed" vs Full Results Reported

**Severity: MAJOR**

**Location A — Section 1.5, p. 4:**
> "Two areas are incomplete in scope. The federated-learning sweep includes FedAvg, FedProx, and FedBN results across multiple heterogeneity levels, but the differential-privacy noise experiments (noise multipliers 0.5, 1.0, 2.0) were not completed before submission."

**Location B — Table 6.15, p. 102:**
Full DP-SGD results reported:
- FedAvg (non-private, BN): 0.9776
- DP-SGD σ=0.5 (GN): 0.7813, ε=4.63
- DP-SGD σ=1.0 (GN): 0.7736, ε=4.63
- DP-SGD σ=2.0 (GN): 0.7666, ε=4.63

**Location C — Figure 6.15, p. 101:**
DP-SGD convergence curves plotted across 5 communication rounds for all three noise multipliers.

**Location D — Section 6.10.4, p. 102:**
> "Formal differential privacy reduces AUROC by approximately 20 percentage points relative to non-private FedAvg. Notably, increasing the noise multiplier four-fold (0.5 to 2.0) costs only 1.5 pp additional AUROC, indicating that the dominant cost is the architectural change required for DP compatibility (BatchNorm to GroupNorm) and gradient clipping, rather than the noise itself."

**Location E — Section 11.9.2, p. 261:**
> "The differential-privacy experiments showed that formal DP-SGD guarantees (ε ≈ 4.6, δ = 10⁻⁵) reduce AUROC to approximately 0.78, with the dominant cost arising from the required GroupNorm conversion rather than noise injection (increasing noise four-fold from σ = 0.5 to σ = 2.0 cost only 1.5 pp)."

**Location F — Section 1.6, Contribution 8, p. 5:**
> "The infrastructure additionally supports Opacus-backed differentially private SGD... these mechanisms are implemented and unit-tested but not experimentally evaluated in this thesis."

**Location G — Chapter 6 summary, p. 104:**
> "Adding formal differential privacy via DP-SGD (ε ≈ 4.6) reduced AUROC to 0.78, with the dominant cost attributable to the required architectural changes (GroupNorm conversion) rather than noise injection itself."

**Analysis:** The introduction (Section 1.5) explicitly states the DP experiments "were not completed before submission." This is flatly contradicted by Table 6.15, Figure 6.15, Section 6.10.4, the Chapter 6 summary, and Section 11.9.2, all of which report complete DP-SGD results with interpretation. Additionally, Contribution 8 in Section 1.6 says DP-SGD was "not experimentally evaluated in this thesis," which is also contradicted by the same evidence.

**Likely explanation:** The DP experiments were completed late in the writing process (after the introduction was drafted), and Sections 1.5 and 1.6 were not updated to reflect the completed work. The body chapters (6, 11) correctly report the results.

**Impact:** A reader of only Chapter 1 would believe DP-SGD was never run. A reader of Chapter 6 would see complete results. This is a significant editorial oversight that an examiner cannot ignore — it raises questions about whether the final document was proofread as a whole.

---

### CONTRADICTION 2 — Contribution Count: "Items 2–9" (9 total) vs "Ten contributions"

**Severity: MODERATE**

**Location A — Section 1.6, p. 4:**
> "This thesis makes the following contributions. The primary contribution is an integrated telestroke decision-support system (item 1); items 2–9 describe the supporting components, technical studies, and evaluation framework that together constitute the system and characterise its properties."

This yields **9** total contributions (item 1 + items 2–9).

**Location B — Section 11.7, p. 255:**
> "Ten contributions were made."

Section 11.7 then lists ten numbered contributions (First through Tenth).

**Analysis:** Counting the contributions in Section 1.6: they are numbered 1–9. Nine items. Section 11.7 claims ten contributions. Comparing the two lists:

Section 1.6 maps onto Section 11.7 as follows:
1. Platform → First (multi-modal clinical DSS)
2. Transfer logic → Second (transfer-aware decision logic)
3. PWA → Third (offline-capable mobile triage tool)
4. WebSocket telestroke → Fifth (telestroke session workflow)
5. ICH pipeline → Fourth (systematic comparison of classical and DL approaches)
6. ISLES pipeline → Tenth (ischaemic stroke detection pipeline)
7. DA + UQ study → not directly separable in Section 11.7
8. FL implementation → mapped across Eighth (external validation) and parts of the DA/FL discussion
9. Evaluation suite → Seventh (evaluation methodology)

Section 11.7 adds:
- Sixth: "regulatory-style documentation" (not a separate contribution in Section 1.6)
- Ninth: "integration of the trained ICH detection model into the decision engine" (not a separate contribution in Section 1.6; subsumed under Contribution 5)

The discrepancy arises because Section 11.7 splits the ICH work into three separate contributions (training/comparison = Fourth, external validation = Eighth, integration = Ninth) and adds regulatory documentation as a standalone sixth contribution. Section 1.6 bundles these differently.

**Impact:** An examiner noting "9 contributions" in the introduction and "10 contributions" in the conclusion will question whether the thesis structure was coherently planned. The content is the same; the enumeration is inconsistent.

---

### CONTRADICTION 3 — Alembic Migration Count (Minor/External)

**Severity: MINOR (may be thesis-vs-codebase only)**

**Location A — Section 9.9.2 (thesis):**
References "6 applied Alembic migrations" (from earlier reading notes; the exact thesis text describes the database migration state).

**Location B — CLAUDE.md (codebase documentation):**
> "Database: PostgreSQL on Supabase, SQLAlchemy ORM, Alembic migrations (3, at head)"

**Analysis:** This may reflect the thesis describing a planned or future state, or the codebase documentation being out of date relative to the thesis. Since the thesis is the document under examination, the internal claim should be verified against the codebase. This is a minor issue that an examiner might flag for clarification but would not affect the overall assessment.

---

### CONTRADICTION 4 — Abstract Claims "six clinical decision engines" but Contribution 1 Says "three-mode"

**Severity: MINOR**

**Location A — Abstract, p. ii:**
> "This thesis presents the design, implementation, and evaluation of a hub-and-spoke telestroke platform with six clinical decision engines addressing the full stroke care pathway: prehospital triage, community screening, district hospital acute treatment planning, transfer decision support, and post-treatment follow-up."

**Location B — Section 1.6, Contribution 1, p. 4:**
> "A three-mode stroke decision-support platform"

**Location C — Section 11.7, p. 255:**
> "a three-mode stroke decision support system"

**Analysis:** The abstract accurately enumerates six engines (the pathway listing names five: triage, screening, acute treatment, transfer, follow-up — the sixth is the telestroke mode of the standard engine). Contribution 1 and Section 11.7 describe this as "three-mode" (prehospital triage, district-hospital, tertiary-centre). These are not contradictory — "modes" refers to operational contexts, "engines" to distinct software components — but the shifting terminology may confuse a reader. Section 8.15 (p. 170) and Section 8.18 (p. 172) explicitly confirm "six clinical decision support engines."

**Impact:** Terminological inconsistency, not a factual contradiction. The thesis should adopt one framing consistently.

---

### CONTRADICTION 5 — RQ3 Framing vs Actual Answer

**Severity: MODERATE**

**Location A — Section 1.4, p. 3 (RQ3):**
> "Can a progressive web application with an offline-first architecture provide usable stroke triage on mid-range Android devices with intermittent 3G/4G connectivity, and do its triage dispositions agree with the full-input engine?"

**Location B — Section 11.8.3, p. 258:**
> "The system demonstrates architectural feasibility but not empirical reliability... empirical testing on physical devices (Samsung Galaxy A-series and Huawei Y-series smartphones under aeroplane mode, intermittent 3G, and battery constraints) has not been completed... This research question receives a partial answer: the technical architecture supports offline triage, but reliability on representative South African devices remains unvalidated."

**Analysis:** RQ3 asks "Can a PWA provide usable stroke triage on mid-range Android devices?" The answer is: we don't know — it was never tested on physical devices. The thesis is transparent about this (Section 11.8.3 explicitly says "partial answer"), but it means a research question stated in the introduction is not fully answered by the thesis. The second half of RQ3 (triage-to-engine agreement) IS answered: sensitivity 0.75, specificity 0.47 on 35 synthetic cases.

**Impact:** The thesis poses a research question it cannot fully answer. The partial-answer framing in Section 11.8.3 is honest but highlights a scope limitation that should have been reflected in the RQ formulation (e.g., "Can a PWA architecture be designed to support..." rather than "Can a PWA provide usable...").

---

### CONTRADICTION 6 — FedBN "Best AUROC" Reporting

**Severity: MINOR**

**Location A — Table 6.13, p. 100:**
FedBN: Best AUROC 0.9741, Best Round 1, Rounds Done 5.

**Location B — Section 6.10.3 text, p. 99:**
> "FedBN degraded monotonically from 0.9741 (round 1) to 0.9645 (round 5)"

**Location C — Section 11.8.5, p. 260:**
> "FedBN diverged under label heterogeneity (0.9741 declining to 0.9645 by round 5)."

**Location D — Table 6.14, p. 100 (heterogeneity sweep):**
Reports only FedAvg results across α values; FedBN is not included in this table.

**Analysis:** Not truly contradictory — the thesis consistently reports FedBN's best AUROC as 0.9741 (round 1) while noting monotonic degradation. However, reporting "Best AUROC" for a method that degrades over training is somewhat misleading — the final model (the one that would be deployed) achieved only 0.9645. The thesis text discusses this honestly, but the table format could give a false impression of near-centralised performance for FedBN.

---

### CONTRADICTION 7 — Section 11.7 Lists "Ten Contributions" but Numbers Only Nine Explicitly

**Severity: MINOR**

**Location — Section 11.7, pp. 255–257:**
The text says "Ten contributions were made" and then lists:
- First (platform)
- Second (transfer logic)
- Third (offline PWA)
- Fourth (ICH comparison)
- Fifth (telestroke workflow)
- Sixth (regulatory documentation)
- Seventh (evaluation methodology)
- Eighth (external validation on CQ500)
- Ninth (ICH integration into engine)
- Tenth (ischaemic stroke detection)

**Analysis:** Section 11.7 does indeed list ten explicitly. The mismatch is with Section 1.6, which lists nine (see Contradiction 2 above). Both sections exist and are internally consistent; they are inconsistent with each other.

---

### CONTRADICTION 8 — "No Latency or Usability Measurements" vs Platform Evaluation

**Severity: MINOR**

**Location A — Section 1.5, p. 4:**
> "The telestroke platform has not been evaluated against real users, so no latency or usability measurements are reported."

**Location B — Section 9.9 (platform evaluation):**
Reports 2,019 tests, 90% coverage, 70 modules, 55 API endpoints. But confirms no user testing.

**Analysis:** These are consistent — the Section 1.5 statement is about user-facing metrics (latency perceived by clinicians, usability scores), not code metrics. The platform evaluation in Section 9.9 is purely technical (test counts, coverage). No contradiction, just potential for reader confusion.

---

## PART 3: Implemented but Not Evaluated

This section inventories system components that are described as implemented (with code, unit tests, or architectural documentation) but lack experimental evaluation within the thesis.

---

### 3.1 Mondrian Conformal Prediction

**Status:** Implemented and unit-tested; not experimentally evaluated.
**Evidence:** Section 1.6, Contribution 7, p. 5: "Mondrian conformal prediction infrastructure is implemented but not experimentally evaluated in this thesis."
**What would evaluation look like:** Coverage rates across ICH subtypes, set sizes vs confidence levels, comparison with uncalibrated softmax probabilities on CQ500.

---

### 3.2 Top-k Gradient Compression with Error Feedback

**Status:** Implemented and unit-tested; not experimentally evaluated.
**Evidence:** Section 1.6, Contribution 8, p. 5: "Top-k gradient compression with error feedback... these mechanisms are implemented and unit-tested but not experimentally evaluated in this thesis."
**What would evaluation look like:** Communication cost reduction (bytes transmitted per round), convergence comparison with full-gradient FedAvg.

---

### 3.3 Pairwise-Masking Secure Aggregation

**Status:** Implemented and unit-tested; not experimentally evaluated.
**Evidence:** Section 1.6, Contribution 8, p. 5: "pairwise-masking secure aggregation; these mechanisms are implemented and unit-tested but not experimentally evaluated in this thesis."
**What would evaluation look like:** Overhead measurement (latency per round, memory), dropout tolerance testing, cryptographic security analysis.

---

### 3.4 PWA Offline Operation on Physical Devices

**Status:** Architecture implemented, automated tests pass; no physical-device testing.
**Evidence:** Section 11.5.4, p. 243: "The PWA offline functionality described in Chapter 8 has not been tested on physical devices."
**What would evaluation look like:** Samsung Galaxy A-series and Huawei Y-series under aeroplane mode, intermittent 3G, battery constraints. Task completion rate, synchronisation reliability, performance under low memory.

---

### 3.5 CHW Screening Tool Clinical Validation

**Status:** Implemented with 87 automated tests (71 unit + 16 integration); no evaluation with actual CHWs.
**Evidence:** Section 11.9.3, p. 262: "The engine and interface have been validated through 87 automated tests (71 unit, 16 integration), but clinical validation with actual CHWs and patients has not been conducted."
**What would evaluation look like:** Section 11.9.3 describes: SUS study with 5–8 CHWs, task completion rate (target 90%), mean screening time (target <5 min), pilot study at 1–2 primary health clinics.

---

### 3.6 Decision-Theoretic Framework (EU, VOI, Cost-Effectiveness, MDP)

**Status:** Implemented as "parallel advisory layer" with 47 unit tests + formal properties verified empirically on 100 cases.
**Evidence:** Section 8.16 (from earlier reading): "operates as a parallel advisory layer rather than the primary recommendation path." Formal properties (monotonicity, consistency) verified on 100 synthetic cases.
**What would evaluation look like:** Head-to-head comparison with the rule-based engine on the same cases; clinical face-validity assessment by stroke physicians; calibration of utility weights against real outcome data.

---

### 3.7 Follow-up Engine

**Status:** Implemented with 81 unit tests; no longitudinal evaluation.
**Evidence:** Section 8.15 describes the follow-up engine with recovery trajectory detection. Tested via unit tests, not evaluated on real patient trajectories.
**What would evaluation look like:** Application to real longitudinal stroke recovery data; comparison with clinician follow-up recommendations; sensitivity to missing follow-up data points.

---

### 3.8 Authentication and Authorisation (Full JWT Flow)

**Status:** Supabase JWT written and implemented; not yet wired as primary auth (demo cookie auth active for UI).
**Evidence:** CLAUDE.md: "Auth: Supabase JWT written but not yet wired in; demo cookie auth active." Section 10.8 describes role-based access control.
**What would evaluation look like:** Penetration testing, session management testing, role escalation testing.

---

### 3.9 IEC 62304-Style Regulatory Documentation

**Status:** Prepared (SRS, risk analysis, architecture documentation, model card); no regulatory submission or review.
**Evidence:** Section 11.7, Sixth contribution, p. 256: "While no regulatory submission was made, these artefacts demonstrate engineering practices necessary for eventual regulatory review."
**What would evaluation look like:** SAHPRA pre-submission consultation; gap analysis against IEC 62304 Class B requirements; independent quality audit.

---

### 3.10 FHIR Interoperability

**Status:** Explicitly NOT implemented.
**Evidence:** Section 10.10.2, p. 224: "This was not implemented in the thesis system but represents a clear path for future development."
**Note:** This is future work, not implemented-but-unevaluated. Included for completeness as a claimed design consideration that has no implementation.

---

## PART 4: Top 5 Integrity Issues (Ranked by Severity)

---

### Issue 1: MAJOR — Introduction Claims DP Experiments "Not Completed" While Chapter 6 Reports Full Results

**Pages:** 4 (claim), 101–102 (results), 261 (discussion)
**Nature:** Factual contradiction between introduction and body
**Examiner concern:** The introduction is the first substantive text an examiner reads. Stating that work "was not completed before submission" when the results appear 98 pages later with full tables, figures, and interpretation suggests either (a) the introduction was written early and never updated, or (b) there is confusion about which version of the thesis is final. Either way, it undermines confidence in editorial coherence.
**Required action:** Section 1.5 and Section 1.6 (Contribution 8) must be updated to reflect the completed DP-SGD experiments.

---

### Issue 2: MODERATE — Contribution Count Inconsistency (9 in Introduction, 10 in Conclusion)

**Pages:** 4 (Section 1.6: "items 2–9") vs 255 (Section 11.7: "Ten contributions")
**Nature:** Structural inconsistency between opening and closing chapters
**Examiner concern:** If the thesis cannot count its own contributions consistently, it raises questions about how carefully the document was reviewed as a whole. The content is all present — the issue is enumeration and framing.
**Required action:** Harmonise the two lists. Either split ICH work into three contributions in Section 1.6 (to reach 10), or consolidate Section 11.7 back to 9 by merging external validation and integration back into the ICH pipeline contribution.

---

### Issue 3: MODERATE — Research Question RQ3 Posed but Only Partially Answered

**Pages:** 3 (RQ3 formulation), 258 (partial answer acknowledged)
**Nature:** Scope-vs-claim mismatch
**Examiner concern:** A research question should be answerable within the thesis scope. RQ3 asks whether a PWA "can provide usable stroke triage on mid-range Android devices" — this requires empirical device testing, which was never done. The thesis acknowledges this honestly ("partial answer"), but posing an unanswerable RQ suggests the research design was either too ambitious or not revised when device testing became infeasible.
**Required action:** Either (a) reframe RQ3 to something answerable ("Can a PWA architecture be designed to support offline triage..."), or (b) accept the partial answer with stronger justification for why device testing was infeasible within the thesis timeline.

---

### Issue 4: MODERATE — Evaluation Relies Entirely on Synthetic Cases with No External Clinical Validity

**Pages:** 242–250 (limitations Sections 11.5.1, 11.5.3, 11.5.9, 11.5.10)
**Nature:** Evaluation scope limitation
**Examiner concern:** All 208 decision-engine evaluation cases are synthetic. No clinician reviewed any recommendation. No real patient data was used at any stage. The triage accuracy (sensitivity 0.75, specificity 0.47) is measured against the thesis's own full engine, not against clinical ground truth. The thesis is exemplary in its transparency about this (Sections 11.5.1, 11.5.3, 11.5.9, 11.5.10 are among the most honest limitations sections I have reviewed), but the fundamental question remains: can a clinical decision support system be meaningfully "evaluated" without any clinical input?
**The thesis's own answer (Section 11.5.9, p. 248):** "The synthetic case evaluation establishes internal validity... but it does not demonstrate clinical utility." And: "the system remains at technology readiness level 3–4 (proof of concept, validated in laboratory environment) rather than TRL 6–7 (prototype demonstrated in relevant environment, system prototype demonstrated in operational environment)."
**Mitigating factors:** The ML pipeline (ICH, ISLES, IST) IS evaluated on real data (RSNA 2019, CQ500, ISLES 2022, IST). Only the decision engine evaluation is fully synthetic. The thesis explicitly positions itself as a research prototype.

---

### Issue 5: MINOR — Contribution 8 Text Stale Regarding DP-SGD

**Pages:** 5 (Contribution 8 text)
**Nature:** Stale text not updated after experiments completed
**Examiner concern:** This is a subset of Issue 1 but warrants separate mention because the contribution list is the primary place an examiner looks to understand what was achieved. Stating that DP-SGD was "implemented and unit-tested but not experimentally evaluated" when Table 6.15 shows complete experimental results is misleading. A candidate should know their own contributions.
**Required action:** Remove DP-SGD from the "not experimentally evaluated" list in Contribution 8, or add a brief note acknowledging the completed experiments.

---

## Summary Table

| # | Issue | Severity | Pages | Nature |
|---|-------|----------|-------|--------|
| 1 | DP "not completed" vs full results in Ch. 6 | MAJOR | 4, 101–102, 261 | Factual contradiction |
| 2 | 9 vs 10 contributions | MODERATE | 4, 255 | Structural inconsistency |
| 3 | RQ3 only partially answered | MODERATE | 3, 258 | Scope-claim mismatch |
| 4 | All evaluation synthetic, no clinical validity | MODERATE | 242–250 | Evaluation scope |
| 5 | Contribution 8 text stale on DP-SGD | MINOR | 5 | Stale text |

---

## Examiner's Overall Assessment (Pass 1)

The thesis presents substantial technical work: a working platform with six decision engines, three ML pipelines evaluated on public benchmarks, a federated learning study, a domain adaptation comparison, and comprehensive uncertainty quantification. The engineering scope is exceptional for an MSc. The transparency about limitations (Sections 11.5.1–11.5.12) is among the most thorough I have encountered.

The primary integrity concern is editorial: the introduction contains stale text claiming that DP experiments were not completed, when the body reports complete results. This is fixable but cannot be ignored. The contribution count mismatch (9 vs 10) is a structural editing issue.

The substantive scientific concern is that the decision-engine evaluation operates entirely on synthetic cases without any clinical input. The thesis is fully transparent about this and positions the work at TRL 3–4. For an MSc in Computer Science (not Medicine), this is defensible — the contribution is the system engineering and the ML methodology, not clinical validation. However, the "South African context" framing creates an expectation of deployment relevance that the evaluation cannot support.

All nine contribution claims in Section 1.6 are **SUPPORTED** by evidence in the body. None are overstated relative to their own text — the self-qualifications ("on-device offline operation has not yet been tested"; "implemented and unit-tested but not experimentally evaluated") are accurate descriptions of the actual work done. The thesis is honest about what it delivers and what it does not.

**Recommendation:** Correct the editorial contradictions (Issues 1, 2, 5) before final submission. Consider reframing RQ3 (Issue 3). The synthetic-only evaluation (Issue 4) is a limitation, not a flaw — it is appropriate for the degree level and is transparently acknowledged.
