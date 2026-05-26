# Pass 2: Cross-Cutting Technical Dimensions

## Dimension 1: Statistical Rigour

### Finding

The thesis applies appropriate statistical methodology for primary results (bootstrap CIs, DeLong's test) but lacks formal hypothesis testing for domain adaptation claims and uses CI overlap as a proxy for equivalence in federated learning without reporting a proper equivalence test.

### Evidence

**Appropriate use (Chapter 6, ICH detection):**
- p.82: "Bootstrap 95% confidence intervals (1,000 iterations) are reported for all AUROC values"
- p.82: DeLong's test used for architecture comparison (DenseNet vs EfficientNet p=0.31, vs ResNet p<0.001)
- p.82: CQ500 external validation reports CIs: 0.832 [0.782, 0.881] for DenseNet-121

**Domain adaptation (Chapter 6, Section 6.8):**
- p.97-98: CORAL reported as "+1.0 percentage points" improvement (0.842 vs 0.832 baseline)
- p.98: "the improvement is not statistically distinguishable from the baseline given the confidence interval width"
- No formal paired test (e.g., DeLong or McNemar) applied to DA method comparisons despite having the same test set predictions
- All DA results are single-run with no confidence intervals or variance estimates

**Federated learning (Chapter 6, Section 6.9):**
- p.103: "The best FedAvg round achieved 0.9776 — within the centralised model's confidence interval [0.974, 0.976]"
- p.103: CI overlap used as evidence for "matching" centralised performance — no formal equivalence test (e.g., TOST with pre-specified margin)
- p.104: DP-SGD results reported without CIs: σ=0.5 → 0.7813, σ=1.0 → 0.7736, σ=2.0 → 0.7666

**ISLES (Chapter 6, Section 6.7):**
- p.94: Patient-level AUROC 0.811 [0.632, 0.949] — CI spans 0.317, crossing the chance line is barely avoided
- n=38 test patients acknowledged as small but no power analysis provided

**IST (Chapter 7):**
- p.118: Logistic Regression AUROC 0.786 [0.769, 0.803] with bootstrap CIs
- No comparison with published IST risk models or adjustment for the dataset being 30 years old (1991-1996 recruitment)

### Why It Matters

An external examiner will expect that claims of improvement or equivalence are backed by formal hypothesis tests, not informal CI overlap arguments. The DA results are the thesis's headline contribution for bridging the domain gap, yet the sole positive result (CORAL +1.0pp on n=322) has no paired statistical test and could easily be within noise. Similarly, "FL matches centralised" is a strong claim that requires a pre-specified equivalence margin and a TOST or similar procedure — CI overlap is a necessary but not sufficient condition.

### Required Fix

1. **DA methods**: Apply DeLong's test (already implemented for architecture comparison) to each DA method vs. baseline on CQ500. Report p-values. Alternatively, run 5-10 seeds and report mean ± std. Acknowledge in text that single-run DA results cannot support claims of improvement.
2. **FL equivalence**: Either (a) apply a formal equivalence test with pre-specified margin (e.g., TOST with δ=0.01) or (b) soften language from "matches" to "point estimate falls within the centralised CI, though formal equivalence was not tested."
3. **ISLES**: Add one sentence noting that n=38 provides approximately 80% power to detect an effect of X (compute this) and that the wide CI limits interpretability.
4. **IST**: Note that no adjustment is made for temporal confounding (1991-1996 treatment protocols vs. modern standards).

### Severity

**MAJOR** — The CORAL and FL claims are central contributions; without formal tests the examiner cannot distinguish signal from noise.

---

## Dimension 2: External Validity and LMIC Framing

### Finding

The thesis makes a compelling case for the South African gap (0% thrombolysis, no telestroke network, 200 neurologists for 62M people) but all training data originates from US, Indian, or European populations, and no SA-specific validation exists — the honest acknowledgement of this limitation is extensive but the framing occasionally slips into language that implies SA-readiness.

### Evidence

**Strong LMIC justification (Chapter 4):**
- p.29: "approximately 75,000 strokes occur annually in South Africa"
- p.30: "not a single patient received thrombolysis at this major academic medical centre during the 24-month study" (Komolafe study at Johannesburg tertiary)
- p.30: "81.3% of ischaemic stroke patients arrived beyond the 4.5-hour thrombolysis window"
- p.31: "approximately 200 practising neurologists for a population of approximately 62 million" (1:310,000 ratio vs 1:25,000 in US)
- p.31: "254 telestroke networks operate globally... South Africa has no telestroke network"

**Proxy data acknowledged (Chapter 11):**
- p.247-248 (Section 11.5.8): Explicit discussion of scanner differences (Siemens Somatom/Philips Brilliance in SA vs modern multi-detector in RSNA), population differences (median age 61 vs 68-72, ICH 29% vs 15-20%, HIV 19%), healthcare system delays
- p.248: "The absence of South African CT imaging data for model training and validation represents the most significant constraint on external validity claims"
- p.252-253 (Section 11.5.12): "Clinical decision thresholds in this system derive from randomised controlled trials conducted primarily in high-income settings"

**Occasional framing slippage:**
- p.189 (Chapter 9 opening): "addresses the unique challenges of stroke care delivery in South Africa" — but no SA-specific component has been validated with SA clinicians or patients
- p.206 (Chapter 10): "five design requirements derived from the South African clinical context" — requirements derived from SA literature, but implementation validated only on US/Indian data
- p.259 (Section 11.8.4): "RACE is preferred over LAMS for the South African context" — this is a reasonable inference from scale properties, but "preferred" implies a validated recommendation

**No SA data pathway:**
- No ethics approval for SA clinical data mentioned
- No collaboration with SA stroke units documented
- Future work (p.261-263) describes a 10-15 hospital trial but this is entirely aspirational

### Why It Matters

The thesis title is "A Telestroke Decision Support System **for South Africa**." An examiner will ask: what makes this "for South Africa" beyond parameterising transport times? The answer is the CHW screening pathway, the offline PWA, and the SA-specific clinical context analysis — but no component has been validated in SA. The thesis mostly handles this honestly, but a few sentences overstate readiness. The mismatch between the title's promise and the validation evidence is the kind of tension examiners probe.

### Required Fix

1. **Add a paragraph in Chapter 11** (or strengthen existing text) explicitly distinguishing between "designed for SA" (architecture choices, transport parameterisation, CHW pathway) and "validated in SA" (nothing yet). A sentence like: "The system is designed for the South African context but validated only on proxy populations; SA-specific validation remains the critical next step."
2. **Soften three or four specific sentences** that imply SA-readiness without qualification (examples above from p.189, p.206, p.259).
3. **No structural change needed** — the honest discussion in Sections 11.5.8 and 11.5.12 is genuinely strong. This is about removing residual overstatement, not adding new content.

### Severity

**MODERATE** — The thesis mostly self-corrects in Chapter 11, but an examiner reading linearly will encounter the overstatements first. The title-to-validation gap is inherent to the project scope and is handled better than most MSc theses, but residual language cleanup is needed.

---

## Dimension 3: Synthetic Evaluation Honesty

### Finding

The 208 synthetic evaluation cases establish internal consistency (the engines produce outputs conforming to their own rules) but cannot establish clinical correctness; the thesis acknowledges this distinction clearly in the limitations but the evaluation chapter itself occasionally conflates "correct" with "consistent."

### Evidence

**Case composition (Chapter 8):**
- 208 total cases: 123 decision engine cases + 60 triage cases + 25 transfer cases
- Cases are programmatically generated from clinical parameter ranges
- No external clinician reviewed case specifications or expected outputs

**Honest acknowledgement (Chapter 11, Section 11.5.10):**
- p.249-250: "The synthetic evaluation cases were designed to test logical consistency rather than clinical accuracy"
- p.250: "no clinician reviewed the synthetic case specifications for clinical plausibility"
- p.250: "measurement noise is absent from synthetic cases — real clinical data contains inter-observer variability"
- p.250: "the distribution of synthetic cases does not represent clinical prevalence"

**Language in evaluation chapter itself (Chapter 8):**
- p.185-186: "Formal verification demonstrated that 73% of cases exhibited strict stochastic dominance" — this is about internal consistency, but "formal verification" implies a stronger claim
- p.186: "Decision curve analysis demonstrated net benefit above treat-all and treat-none" — DCA on synthetic cases with known labels is circular (the system generated cases where treatment is beneficial, then confirms it recommends treatment)
- p.185: "IIA was maintained in 100% of tested cases" — good software property, but tested on cases the system was designed to handle

**Circularity concern:**
- The clinical thresholds in `clinical_parameters.yaml` define both (a) what the engine recommends and (b) what the synthetic cases expect as correct. Testing that the engine produces expected outputs given expected inputs validates code correctness, not clinical correctness.
- This is explicitly acknowledged in limitations but NOT flagged in Chapter 8 where results are presented.

### Why It Matters

An examiner may ask: "You report 100% IIA compliance, 73% stochastic dominance, positive DCA — but all against synthetic cases you designed. What does this actually prove?" The answer (code correctness + logical consistency) is valid but modest. If the evaluation chapter doesn't clearly distinguish this from clinical validation, the examiner will push hard on what appears to be a circular methodology.

### Required Fix

1. **Add 2-3 sentences at the start of Chapter 8's results section** explicitly stating: "The following results demonstrate internal logical consistency — that the system's outputs conform to its clinical rule base. They do not constitute clinical validation, which would require prospective testing with real patient data and clinician adjudication."
2. **Qualify the DCA subsection**: Note that DCA on synthetic cases with deterministic labels demonstrates the framework's implementation, not clinical net benefit — the latter requires empirical outcome data.
3. **No structural change needed** — the limitation is already well-handled in Chapter 11; the fix is about Chapter 8 not creating expectations that Chapter 11 must deflate.

### Severity

**MODERATE** — The circularity is inherent to a proof-of-concept MSc (no access to prospective data), and the thesis is more honest about it than most. But a brief framing paragraph in Chapter 8 would preempt a predictable examiner question.

---

## Dimension 4: Clinical Safety and Regulatory Positioning

### Finding

The thesis demonstrates genuine engagement with IEC 62304 and SAHPRA regulatory classification (unusual and commendable for an MSc) but stops short of a formal hazard analysis with probability/severity matrices, and the risk mitigations (confidence scoring, specialist override, disclaimers) are described but not validated.

### Evidence

**Regulatory engagement (Chapter 10):**
- p.207: "SRS following IEC 62304 (17 functional + 10 non-functional requirements)"
- p.211: "Mandatory evidence fields — source, evidence_level, notes; 'This structure satisfies the traceability requirements of IEC 62304'"
- p.216: "A formal risk analysis was conducted following IEC 62304 conventions"
- p.217: Table 10.5 lists 7 principal risks with severity and mitigation
- p.222-223 (Section 10.10.1): IMDRF Risk Category III identified ("driving" clinical decision in "critical" situation); "no regulatory submission has been made"

**Risk mitigations described but not tested:**
- p.216 (Section 10.6.1): Clinical risk controls — confidence scoring, disclaimers, ordered workflow, specialist override
- p.243-244 (Section 11.5.5): "their effectiveness in practice remains untested"
- Confidence scoring is described (Section 8.17: auto_triage ≥0.95, clinician_review 0.80-0.95, specialist_referral <0.80) but no data on whether these thresholds actually filter unsafe decisions
- No false-negative analysis: what happens when the system is confident but wrong?

**ML failure mode coverage:**
- p.212 (Section 10.3.3): "Neither model has been validated on South African patient populations, and this limitation is documented in the model card"
- UQ stack provides MC Dropout uncertainty estimates, but selective prediction thresholds are optimised on RSNA — transfer to SA scanners is unknown
- No systematic failure mode analysis (e.g., what if CT is motion-degraded? What if patient is post-craniectomy? What if prior stroke mimics new ICH?)

**IEC 62304 completeness:**
- Software safety classification described but formal FMEA (Failure Mode and Effects Analysis) not present
- Traceability matrix (requirements → implementation → tests) claimed but not shown
- No software maintenance plan or anomaly reporting procedure (expected for Class C)

### Why It Matters

The regulatory engagement is a genuine differentiator for this thesis and shows maturity beyond typical MSc work. However, an examiner with clinical informatics background will note that IEC 62304 Class C requires formal hazard analysis with risk estimation (probability × severity matrices), not just a list of risks with mitigations. The thesis does the right thing by positioning as TRL 3-4 and "research only," but the gap between claiming "IEC 62304 conventions" and actually producing IEC 62304 deliverables could draw criticism.

### Required Fix

1. **Clarify the scope of IEC 62304 engagement**: Add one sentence like "The development followed IEC 62304 conventions for documentation and risk identification; full Class C compliance (including formal FMEA, traceability matrices, and maintenance planning) is deferred to the productionisation phase described in Section 11.9.4."
2. **No need to add FMEA** — this is an MSc, not a regulatory submission. The fix is about accurately scoping what was done.
3. **Consider adding one paragraph** on ML-specific failure modes (motion artifact, post-surgical anatomy, contrast timing) even if only to say "these require SA-specific testing."

### Severity

**MINOR** — The regulatory positioning is already more sophisticated than expected for an MSc. The fix is cosmetic scoping language, not substantive rework.

---

## Dimension 5: Reproducibility

### Finding

The thesis provides sufficient detail for reproducing primary experiments (architectures, hyperparameters, seeds, data splits) and uses a platform module that records git SHAs, but environment versioning (exact library versions, CUDA toolkit) and some secondary experiment configurations are incompletely specified.

### Evidence

**Well-specified (Chapter 6):**
- p.82: Architecture details — DenseNet-121, EfficientNet-B3, ResNet-50 with specific head modifications
- p.82: Training hyperparameters — lr=1e-4, batch size=32, epochs=7, Adam optimizer, BCEWithLogitsLoss
- p.82: Seeds documented: 42 (primary), 123/789/1024 (ensemble)
- p.82: Data split: patient-level stratified 80/10/10 using `rsna_patient_splits.csv`
- p.94: ISLES: 5-fold cross-validation, specific augmentation pipeline listed
- Platform module records git SHA, timestamp, hardware in run metadata

**Partially specified:**
- Window preprocessing (brain/subdural/bone) described qualitatively but exact HU ranges not in thesis text (in code only)
- DA hyperparameters: CORAL λ mentioned in results but full hyperparameter table for all 5 DA methods not provided (lr, epochs, λ/α per method)
- FL: learning rate, local epochs, communication rounds mentioned in text but no consolidated hyperparameter table
- DP-SGD: clip norm, lot size, and σ values provided but noise multiplier schedule not detailed

**Environment:**
- PyTorch version mentioned as "2.x" in places, not pinned precisely in thesis
- CUDA toolkit version not specified (cu124 used on CHPC, cu128 default on Kaggle — this mattered for reproducibility)
- No `requirements.txt` snapshot or Docker image referenced in thesis
- `pyproject.toml` exists in repo but thesis doesn't reference it as the reproducibility artifact

**Seeds and variance:**
- Primary ICH results use 4-seed ensemble — good practice
- DA results are single-run — acknowledged as limitation but reader cannot reproduce variance
- FL results are single-run per configuration
- ISLES uses 5-fold CV — appropriate for n=250

### Why It Matters

Reproducibility is a growing concern in ML research. The thesis is above average for MSc work (seeds, patient-level splits, platform metadata) but below the standard of top ML venues (no environment lockfile, no hyperparameter tables for secondary experiments, single-run DA/FL). An examiner familiar with ML reproducibility checklists (e.g., Joelle Pineau's ML Reproducibility Checklist) will note the gaps in secondary experiments.

### Required Fix

1. **Add a consolidated hyperparameter table** for DA methods (Appendix is fine): columns = method, learning rate, epochs, batch size, method-specific hyperparameters (λ for CORAL, α for DANN reversal schedule, etc.)
2. **Add a consolidated hyperparameter table** for FL experiments: communication rounds, local epochs, learning rate, Dirichlet α, DP parameters.
3. **Reference the repository's `pyproject.toml`** as the environment specification and mention key versions (PyTorch 2.6.0, CUDA 12.4, Python 3.11).
4. **Acknowledge single-run limitation** for DA/FL explicitly in methodology (not just implied in results).

### Severity

**MODERATE** — Primary results are well-specified; secondary experiments need hyperparameter tables. This is an appendix-level fix, not structural.

---

## Dimension 6: Domain Adaptation Methodology

### Finding

All five DA methods plus a supervised fine-tuning baseline are evaluated on CQ500, making this a comprehensive comparison; however, all results are single-run without variance estimates, the sole positive result (CORAL +1.0pp) is within noise by the thesis's own admission, and there is no discussion of hyperparameter selection methodology or potential leakage from the target test set.

### Evidence

**Comprehensive coverage (Chapter 6, Section 6.8):**
- Six methods evaluated: CORAL (0.842), DANN (0.822), SHOT (0.795), TENT (0.832), CoTTA (0.832), Finetune (N=10: 0.742, N=50: 0.767, N=100: 0.795, N=all: 1.000)
- Baseline: 0.832 [0.782, 0.881]
- Methods span source-dependent (CORAL, DANN), source-free (SHOT), and test-time (TENT, CoTTA) — methodologically sound categorisation

**Single positive result:**
- p.98: CORAL "the only method to improve over the unadapted baseline" at +1.0pp
- p.98: "the improvement is not statistically distinguishable from the baseline given the confidence interval width"
- Honest — but this means the entire DA contribution section has no statistically significant positive result

**Hyperparameter selection — potential leakage:**
- SHOT described as "retuned" (0.795) — retuned on what? If target test set used for hyperparameter selection, this is leakage
- TENT described as "retuned" (0.832) — same concern
- CoTTA described as "retuned" (0.832) — same concern
- No mention of a target validation split separate from the target test set
- CQ500 has 322 studies total — if all 322 used for both adaptation AND evaluation, source-free methods have seen the test distribution

**Methodological gaps:**
- No variance estimates (multiple seeds or bootstrap) for any DA method
- No learning curves showing adaptation progression (epochs vs. AUROC)
- DANN negative result (-1.0pp) not investigated — was the domain classifier converging? Was the reversal gradient schedule appropriate?
- Finetune N=all achieving 1.000 AUROC is flagged as overfitting but not analysed (322 studies is small — what's the effective sample size at study level?)
- No discussion of what features are being adapted (layer depth, feature dimensionality, domain gap magnitude)

**Comparison fairness:**
- Different methods use different amounts of information (CORAL/DANN see source+target, SHOT sees source model+target, TENT/CoTTA see only test batches)
- This is acknowledged implicitly by categorisation but no explicit discussion of whether the comparison is fair given these different assumptions

### Why It Matters

Domain adaptation is positioned as addressing the key limitation (US training data → SA deployment). If no method produces a statistically significant improvement, the honest conclusion is "DA does not help for this specific domain shift at this sample size" — which is a valid finding but undermines the narrative. The hyperparameter leakage concern is more serious: if "retuned" methods used the full CQ500 for both adaptation and evaluation, the results are biased and the examiner will flag this immediately.

### Required Fix

1. **Clarify hyperparameter selection protocol**: State explicitly whether a target validation split was held out, or whether all 322 CQ500 studies were used for both adaptation and evaluation. If no holdout: acknowledge this as a limitation and note that test-time methods (TENT, CoTTA) and source-free methods (SHOT) may have inflated results.
2. **Add variance estimates**: At minimum, run CORAL with 3-5 seeds and report mean ± std. If not feasible, acknowledge as limitation.
3. **Frame the conclusion appropriately**: The finding that DA provides minimal benefit on a 322-study shift is itself publishable and interesting. Frame as "the 14.7% domain shift on CQ500 is not well-addressed by standard DA methods at this sample size" rather than highlighting the lone +1.0pp.
4. **Investigate DANN failure**: One sentence on whether the domain classifier achieved >50% accuracy (sanity check for adversarial methods).

### Severity

**MAJOR** — Hyperparameter leakage concern is potentially BLOCKING if no target validation split exists. The examiner will ask "how did you tune SHOT/TENT/CoTTA without contaminating the test set?" and the answer must be clear.

---

## Dimension 7: Federated Learning Methodology

### Finding

The FL implementation is ambitious for an MSc (FedAvg/FedProx/FedBN, DP-SGD, Dirichlet partitioning, compression) but is entirely simulated on a single dataset with 5 partitions, which limits ecological validity; the "matches centralised" claim uses informal CI overlap rather than formal equivalence testing; and the DP-SGD privacy-utility tradeoff is underexplored.

### Evidence

**Implementation scope (Chapter 6, Section 6.9):**
- 5 simulated clients using Dirichlet partitioning (α=0.1, 0.5, 1.0, 10.0)
- FedAvg 0.9776 (5/10 rounds), FedProx 0.9773 (5 rounds), FedBN 0.9741→0.9645 (degrades)
- DP-SGD: σ=0.5 → 0.7813, σ=1.0 → 0.7736, σ=2.0 → 0.7666 (ε=4.63 at σ=0.5)
- p.103: "falls within the centralised model's confidence interval [0.974, 0.976]"
- Highly non-IID acknowledged: prevalence 9.7%–96.6% across partitions

**5 partitions — is this sufficient?**
- Real SA federated scenario described in future work: "10-15 hospitals" (Section 11.9.2)
- 5 partitions is standard in FL literature (FedAvg paper used 100 but also reported 5/10)
- With 5 partitions, each client has ~752K/5 = ~150K images — much larger than a real hospital would have
- No sensitivity analysis on number of partitions (would results hold with 10 or 20 smaller clients?)

**Equivalence claim:**
- "matches centralised" based solely on point estimate 0.9776 falling within CI [0.974, 0.976]
- No formal equivalence test (TOST, Bayesian equivalence, or similar)
- No FL-specific CI reported (would need multiple FL runs with different random seeds/partition assignments)
- The CI is for the centralised model — what is the variance of the FL model across different partitioning seeds?

**DP-SGD analysis:**
- ~20pp drop from non-private (0.9776) to σ=0.5 (0.7813) — substantial
- Root cause identified as BN→GN conversion (architectural, not inherent to DP)
- ε=4.63 reported but no discussion of whether this is a meaningful privacy guarantee (ε>1 is generally considered weak)
- δ not explicitly reported in thesis text (required for (ε,δ)-DP interpretation)
- No comparison with non-private GN model to isolate DP noise cost from GN architectural cost

**Simulation realism:**
- All partitions see RSNA data (same scanner distribution, same demographics)
- Real FL would involve different hospitals with different scanners → different domain shifts per client
- Communication overhead, stragglers, client dropout not simulated
- No mention of how long a real deployment would take (rounds × client training time)

### Why It Matters

FL is positioned as addressing the privacy concern for multi-site deployment. The simulation demonstrates algorithmic feasibility (FedAvg converges, DP has a cost) but cannot demonstrate the primary claimed benefit (training across sites without sharing data) because all data comes from one source. The "matches centralised" language is too strong for what the evidence supports. The DP analysis is incomplete — the reader cannot tell whether ε=4.63 provides meaningful privacy or whether the utility cost is inherent to DP or an artifact of the BN→GN conversion.

### Required Fix

1. **Soften equivalence language**: "The FL point estimate (0.9776) falls within the centralised model's CI, suggesting comparable performance, though formal equivalence testing with multiple FL runs was not conducted."
2. **Report FL variance**: If possible, run FedAvg with 3 different Dirichlet partition seeds. If not, acknowledge as limitation.
3. **Isolate GN cost from DP cost**: Report a non-private model trained with GroupNorm (without DP noise). This reveals whether the 20pp drop is architectural (GN replacing BN) or privacy-related (noise injection).
4. **Discuss ε=4.63 in context**: Note that ε>1 provides limited formal privacy guarantees by information-theoretic standards, and state δ explicitly.
5. **Acknowledge simulation limitations**: One paragraph on what real-world FL would additionally require (communication cost, heterogeneous scanners, client dropout, secure aggregation overhead).

### Severity

**MAJOR** — The FL section overclaims based on simulation evidence. The fixes are primarily language adjustments and one additional experiment (non-private GN baseline) that would substantially strengthen the contribution.

---

## Dimension 8: Software Engineering as MSc Contribution

### Finding

The thesis successfully positions a large engineering artefact (70 modules, 19,200 LOC, 2,019 tests) as academic work by embedding it within a clinical decision-theoretic framework and demonstrating methodological rigour in evaluation; however, the contribution framing occasionally reads as a feature list rather than articulating what generalizable knowledge the engineering work produces.

### Evidence

**Scale and quality indicators (Chapter 9-10):**
- p.202: 2,019 automated tests, 90% coverage, ~110s runtime
- p.202-203: 70 modules, 11 packages, 19,200 LOC, 55 API endpoints, 13 route modules
- p.207: 17 functional + 10 non-functional requirements following IEC 62304
- p.222: GitHub Actions CI with coverage thresholds (≥80% core, ≥60% UI)
- p.217: Formal risk analysis (Table 10.5)

**Research framing (Chapter 8 + 11):**
- p.186-187: Decision-theoretic framework — expected utility, MDP formulation, VOI, DCA
- p.185-186: Formal properties — monotonicity, stochastic dominance, IIA
- p.255-256 (Section 11.7): 10 contributions listed, mixing engineering ("multi-modal CDS," "offline PWA") with research ("systematic ML comparison," "evaluation methodology")

**TRL positioning:**
- p.187-188: TRL 3-4 explicitly stated — proof of concept validated in lab
- This is appropriate and honest

**Where it reads as feature list:**
- p.255-256: The 10 contributions list includes items like "ICH model integration" and "ISLES pipeline" that are integration tasks, not research contributions
- p.202-203: The platform metrics (LOC, endpoints, modules) are presented without contextualizing what design decisions were non-obvious or transferable
- No explicit "design science" or similar SE research methodology invoked to position the engineering work as knowledge contribution

**What IS the knowledge contribution?**
- The decision-theoretic framework (EU + MDP + VOI + DCA) applied to telestroke is genuinely novel
- The SA-specific architecture decisions (offline triage, CHW pathway, progressive enhancement) encode domain knowledge
- The IEC 62304 engagement demonstrates a methodology for academic ML systems
- These are buried among the feature-level descriptions

### Why It Matters

An MSc examiner will ask: "Is this a thesis or a project report?" The answer depends on whether the candidate can articulate generalizable design knowledge beyond "I built a system." The thesis does this in places (decision-theoretic framework, formal properties analysis, IEC 62304 alignment) but the contribution summary mixes these with routine integration tasks. A clearer hierarchy would strengthen the academic positioning.

### Required Fix

1. **Restructure the contribution list** (Section 11.7): Separate into "Research contributions" (decision-theoretic framework, evaluation methodology, DA/FL findings, SA requirements analysis) and "Engineering contributions" (platform implementation, IEC 62304 documentation, test infrastructure). Lead with research.
2. **Add one paragraph** articulating what generalizable design knowledge emerges (e.g., "The combination of offline PWA, progressive clinical workflows, and ML confidence tiering represents a transferable pattern for LMIC clinical decision support beyond stroke").
3. **This is a framing fix**, not a content fix. The work is solid; the presentation undersells the research dimension.

### Severity

**MINOR** — The examiner will likely probe this verbally but won't block on it. The TRL 3-4 positioning and decision-theoretic framework already distinguish this from a pure project report.

---

## Dimension 9: Equity, Bias, and Subgroup Analysis

### Finding

The thesis acknowledges the fundamental equity concern (US-trained model deployed in SA) at length in discussion but performs no subgroup analysis by demographics (age, sex, ICH subtype prevalence) on available data, missing an opportunity to characterize where the model may fail disproportionately.

### Evidence

**Equity discussion (Chapter 11):**
- p.243-244 (Section 11.5.5): "algorithmic bias acknowledged, advisory-only positioning, specialist override, confidence scoring"
- p.247-248 (Section 11.5.8): Population differences — "median age 61 vs 68-72, ICH 29% vs 15-20%, HIV 19%"
- p.248: Scanner differences between SA facilities and RSNA training set
- p.252-253 (Section 11.5.12): "Clinical decision thresholds... derive from randomised controlled trials conducted primarily in high-income settings"

**Available subgroup data NOT analysed:**
- RSNA dataset includes patient age and sex (available in metadata)
- ICH subtypes (epidural, subdural, subarachnoid, intraparenchymal, intraventricular) have different demographic distributions
- CQ500 has Indian demographic distribution — could compare performance on younger vs. older patients as proxy for SA demographics
- No stratified AUROC by: age group, sex, ICH subtype, or scan slice count
- IST dataset includes demographics — no subgroup analysis reported

**HIV considerations:**
- p.247-248: "HIV 19%" in SA stroke population mentioned
- HIV-associated stroke has different aetiology (vasculopathy, opportunistic CNS infections)
- Decision engine has no HIV-specific logic
- This is acknowledged but not quantified (how many SA stroke patients would the decision logic misclassify due to HIV-related atypical presentation?)

**Mitigations described:**
- Advisory-only positioning (cannot harm if clinician overrides)
- Confidence scoring (uncertainty flagging)
- Specialist override requirement
- But: "their effectiveness in practice remains untested" (p.244)

### Why It Matters

An examiner concerned with responsible AI will note that the thesis discusses equity qualitatively but doesn't exploit available quantitative opportunities. The RSNA and IST datasets have demographic fields — a stratified analysis showing (for example) that AUROC is stable across age quintiles would strengthen the equity argument, while finding disparities would identify where deployment is risky. Either finding is useful; the absence of the analysis is a gap.

### Required Fix

1. **Add stratified AUROC analysis** on RSNA test set: by age quartile and by sex. This is computationally trivial (the predictions already exist). Report in an appendix table.
2. **Add stratified analysis on CQ500** if demographic data is available (it may not be at study level).
3. **Add one paragraph** acknowledging that HIV-related stroke requires different clinical logic and is not addressed by the current decision engine.
4. **Frame as limitation rather than failure**: "Subgroup analysis on the available proxy populations (RSNA, IST) would provide preliminary evidence for or against demographic disparities; this analysis is deferred to future work." This is honest and actionable.

### Severity

**MODERATE** — The qualitative discussion is strong, but the absence of any quantitative subgroup analysis when the data supports it is a missed opportunity that an equity-focused examiner will notice.

---

## Dimension 10: Literature Engagement

### Finding

The literature review (Chapters 4-5) demonstrates critical engagement rather than mere description — it identifies validation gaps, notes where evidence is untested in LMIC settings, and positions the thesis contribution relative to commercial systems. Citation currency is good (references through 2024-2025). However, engagement with competing academic decision support systems beyond commercial products is thin, and some methodological literature (DA, FL) relies heavily on the original method papers without engaging the subsequent replication/failure literature.

### Evidence

**Critical engagement (Chapter 5):**
- p.35-36 (Section 5.1.3): "Class I Level A but untested in resource-limited settings" — identifies the evidence gap the thesis addresses
- p.36 (Section 5.1.4): Critical notes on Brainomix, Viz.ai, RAPID AI — not just listing but evaluating suitability for SA
- p.37 (Section 5.1.6): "The clinical literature alone cannot answer whether clinicians will adopt such a system" — reflexive positioning
- p.39 (Section 5.2.5): "No prehospital stroke scale has been prospectively validated in an African or LMIC setting" — precise identification of gap
- p.43-47 (Section 5.5): ML for imaging discussion distinguishes classical (0.75-0.85) from DL (0.92-0.96) with evaluation methodology concerns

**Citation currency:**
- References include 2024-2025 publications (verified from reference list)
- RSNA 2019 challenge, ISLES 2022, CQ500 2018 — appropriate landmark datasets
- SA stroke epidemiology from 2019-2023 sources
- FL literature includes Flower framework (2022), DP-SGD (Abadi et al. 2016 + subsequent)

**Gaps in engagement:**

*DA literature:*
- Original method papers cited (Sun & Saenko 2016 for CORAL, Ganin et al. 2016 for DANN, Liang et al. 2020 for SHOT, Wang et al. 2021 for TENT/CoTTA)
- Missing: medical imaging DA surveys (e.g., Guan & Liu 2022 "Domain adaptation for medical image analysis"), negative results papers, and the substantial literature on when DA fails
- No engagement with the finding that DA often fails to help for small domain shifts (relevant given CORAL +1.0pp)

*FL literature:*
- FedAvg (McMahan 2017), FedProx (Li et al. 2020), DP-SGD (Abadi 2016) cited
- Missing: FL for medical imaging specifically (e.g., Sheller et al. 2020 brain tumour segmentation, Roth et al. 2020 multi-institutional), which would contextualize the 5-partition simulation
- Missing: FL fairness literature (e.g., Li et al. 2020 "Fair Resource Allocation in Federated Learning")

*Competing academic systems:*
- Commercial systems discussed (Brainomix, Viz.ai, RAPID)
- Academic CDS systems for stroke less well-covered — e.g., StrokeViewer (Nico Lab), DeepStroke (MIT), various Chinese systems
- Decision support systems beyond stroke (broader CDS literature for design patterns) minimally engaged

**Methodological positioning:**
- Good: DCA (Vickers & Elkin 2006), VOI (Claxton 1999), formal decision theory references
- Good: IEC 62304 standard properly cited and applied
- Gap: No engagement with "design science research" methodology (Hevner 2004, Peffers 2007) which would strengthen the SE-as-research positioning (Dimension 8)

### Why It Matters

An examiner expects to see: (1) awareness of what's been tried before in the specific problem space, (2) critical assessment of methodological limitations in the literature being built upon, and (3) positioning of contributions against the closest competitors. The thesis does (1) and (3) well for the clinical literature but less well for the ML methodology literature. The DA and FL sections build directly on method papers without discussing the known failure modes documented in subsequent literature.

### Required Fix

1. **Add 2-3 DA survey/failure citations** in Chapter 5 or Chapter 6's methodology section. Note that DA is known to sometimes fail for small shifts or when source/target overlap is already high.
2. **Add 1-2 FL-for-medical-imaging citations** to contextualize the simulation approach (Sheller et al. 2020 or similar).
3. **Consider adding design science methodology reference** (Hevner 2004) to Chapter 3 methodology section — this positions the SE contribution academically.
4. **These are citation additions**, not structural changes. Estimated: 5-8 new references, 3-4 additional paragraphs.

### Severity

**MINOR** — The literature engagement is above average for MSc level. The gaps are in secondary methodology areas, not the core clinical or ML literature. An examiner may note the absence but won't block on it.

---

## Top 10 Cross-Cutting Issues Ranked by Severity

| Rank | Dimension | Issue | Severity |
|------|-----------|-------|----------|
| 1 | 6 (DA methodology) | Hyperparameter selection protocol for SHOT/TENT/CoTTA unclear — potential target test-set leakage. If no held-out target validation set exists, all "retuned" results are contaminated. | MAJOR (borderline BLOCKING) |
| 2 | 1 (Statistical rigour) | CORAL +1.0pp and FL "matches centralised" claims lack formal hypothesis tests. The thesis's central DA finding rests on a point estimate within noise. | MAJOR |
| 3 | 7 (FL methodology) | "Matches centralised" claim uses informal CI overlap; DP-SGD 20pp drop not decomposed into architectural (GN) vs. privacy (noise) components; ε=4.63 not contextualised as weak guarantee. | MAJOR |
| 4 | 6 (DA methodology) | All DA results are single-run with no variance estimates. Cannot distinguish signal from noise for any method. | MAJOR |
| 5 | 9 (Equity/bias) | No quantitative subgroup analysis despite available demographic data in RSNA and IST datasets. Qualitative discussion strong but quantitative evidence absent. | MODERATE |
| 6 | 5 (Reproducibility) | DA and FL hyperparameter tables missing from thesis. Secondary experiments not fully specified for independent replication. | MODERATE |
| 7 | 3 (Synthetic evaluation) | Chapter 8 presents formal verification results without upfront caveat that these demonstrate internal consistency only. Circularity is acknowledged in Ch 11 but not where results appear. | MODERATE |
| 8 | 2 (External validity) | Three or four sentences in Chapters 9-10 imply SA-readiness beyond what validation evidence supports. Title-to-validation tension inherent but residual overstatement exists. | MODERATE |
| 9 | 10 (Literature) | DA/FL methodology sections cite only original method papers without engaging replication/failure literature. Missing medical-imaging-specific FL references. | MINOR |
| 10 | 8 (SE contribution) | Contribution list mixes routine integration tasks with genuine research contributions. Framing undersells the decision-theoretic framework as the core academic novelty. | MINOR |

### Summary Assessment

The thesis demonstrates unusual maturity for MSc work — it acknowledges nearly every limitation identified above somewhere in Chapter 11, uses formal methods (DCA, VOI, formal properties) beyond typical scope, and engages with regulatory frameworks. The primary weaknesses cluster around **statistical support for the DA and FL headline claims**: single-run results, informal equivalence arguments, and unclear hyperparameter selection protocols. These are not fatal — the honest language already in the thesis limits the damage — but an examiner will ask pointed questions about whether CORAL +1.0pp and FL 0.9776 are signal or noise. The fixes are achievable: formal tests on existing predictions, hyperparameter protocol clarification, one additional experiment (non-private GN baseline), and language adjustments. No structural rewrite is required.
