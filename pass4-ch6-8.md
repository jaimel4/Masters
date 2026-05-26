# Pass 4 of 5 — External Examiner Review: Chapters 6, 7, 8

## Scope
Chapters 6 (Haemorrhagic Stroke Detection), 7 (Ischaemic Stroke Detection), 8 (Clinical Decision Support Engines). These chapters carry the technical weight of the thesis — highest scrutiny applied.

---

## Chapter 6: Haemorrhagic Stroke Detection

### Purpose
To develop and evaluate deep learning models for intracranial haemorrhage detection from CT scans, including domain adaptation, federated learning, differential privacy, and uncertainty quantification as deployment-readiness extensions.

### Core Claims

1. **DenseNet-121 achieves 0.975 AUROC [0.974, 0.976] for any-ICH detection on RSNA**, outperforming ResNet-50 (0.900) and matching EfficientNet-B3 (0.974) under identical training conditions.
2. **Domain shift to CQ500 is quantified honestly** — DenseNet-121 drops to 0.832 [0.782, 0.881], a 14.7% relative decrease, with higher-capacity models dropping more.
3. **CORAL is the only DA method to exceed baseline** (+1.0 pp to 0.842), while DANN/SHOT/TENT/CoTTA either harm or have no effect.
4. **Federated learning preserves centralised performance** — FedAvg 0.9776 falls within the centralised CI [0.974, 0.976], even under non-IID partitioning (α=0.5).
5. **DP-SGD imposes ~20 pp cost dominated by BN→GN conversion**, not noise itself (σ=0.5→0.7813, σ=1.0→0.7736, σ=2.0→0.7666).

### Per-Claim Assessment

#### Claim 1: DenseNet-121 AUROC 0.975 — SUPPORTED

- **Page refs**: pp.101–107 (Tables 6.1–6.9, Figures 6.1–6.5)
- **Stats reported**: Bootstrap 95% CI [0.974, 0.976]. Per-subtype AUROCs reported (Table 6.2). Patient-level aggregation reported separately (Table 6.3).
- **Comparison fairness**: Same preprocessing (3-channel multi-window), same augmentation pipeline, same epochs, same optimiser (Adam), same learning rate schedule, same train/val/test split (patient-level). ResNet-50 uses 50 layers vs DenseNet-121's 121 layers — parameter counts differ but this is a legitimate architecture comparison, not a rigged one.
- **Negatives reported**: ResNet-50's relatively poor performance (0.900) is reported without excuse. The thesis does not cherry-pick only the best model — all three are presented with full results.
- **Verification**: Classical baselines (Table 6.1: logistic regression, random forest, SVM on handcrafted features) establish a floor. Published literature comparison (Table 6.7) contextualises the result within the field.
- **Minor concern**: The three architectures represent only one family (CNNs). No Vision Transformer baseline is included. This is acknowledged implicitly but not discussed as a limitation.

#### Claim 2: Domain shift quantified honestly — SUPPORTED WITH CAVEATS

- **Page refs**: pp.108–112 (Tables 6.5–6.6, Figure 6.6)
- **Stats reported**: CIs for all three models on CQ500. Drop quantified in both absolute and relative terms. Domain shift bar chart (Figure 6.6) visualises the comparison.
- **Comparison fairness**: RSNA evaluation is slice-level; CQ500 is study-level (max-aggregation across slices per patient). The thesis acknowledges this confound explicitly (p.74 and Table 6.5 caption) but does not re-evaluate RSNA at study-level to make the comparison truly apples-to-apples. This is the single most important methodological caveat in the chapter.
- **"Higher-capacity overfits to scanner" narrative**: The thesis reports the inversion (ResNet-50 CQ500: 0.856 > DenseNet-121 CQ500: 0.832) and offers the explanation that higher-capacity models learn scanner-specific features. This is plausible but not experimentally verified — no feature-space analysis (e.g., t-SNE coloured by scanner) or gradient-based attribution comparing what each model relies on. The explanation is presented as interpretive, not proven.
- **Negatives reported**: The CIs overlap substantially (DenseNet 0.782–0.881 vs ResNet 0.800–0.907), which the thesis does not emphasise. A reader might conclude the inversion is not statistically significant.

#### Claim 3: CORAL is the only DA method to exceed baseline — SUPPORTED WITH LIMITATIONS

- **Page refs**: pp.113–115 (Table 6.12, Figure 6.14 t-SNE)
- **Stats reported**: All five methods reported with numbers: CORAL 0.842 (+1.0 pp), DANN 0.822 (-1.0 pp), SHOT 0.795 (-3.7 pp), TENT 0.832 (0.0 pp), CoTTA 0.832 (0.0 pp). Finetune experiments also reported (N=10/50/100/all).
- **Negatives reported**: SHOT's severe degradation and finetune-all's overfitting (1.000) are reported without spin.
- **Critical limitation**: All DA results are single-run without confidence intervals. Table 6.12 caption acknowledges this. Given that the improvements are ≤1.0 pp and the baseline CI spans ~10 pp (0.782–0.881), it is impossible to determine whether CORAL's improvement is real or noise. This is a significant weakness that the thesis partially acknowledges but does not resolve.
- **Missing**: No hyperparameter sensitivity analysis for any DA method. CORAL λ=1.0 is used — was this tuned? If so, on what validation set?

#### Claim 4: FL preserves centralised performance — SUPPORTED

- **Page refs**: pp.115–118 (Tables 6.13–6.14, Figure 6.15)
- **Stats reported**: FedAvg 0.9776 (5/10 rounds, walltime-killed), FedProx 0.9773, FedBN 0.9741→0.9645 (degrading). Convergence curves shown. Heterogeneity sensitivity across α values (0.1, 0.5, 1.0, 10.0) reported in Table 6.14.
- **Comparison fairness**: The FL simulation partitions a single dataset (RSNA) into synthetic hospitals using Dirichlet allocation. This is standard practice for FL research but is NOT the same as genuine multi-site data with different scanners, protocols, and populations. The thesis acknowledges this (p.103, limitations section).
- **Negatives reported**: FedBN's degradation is reported and explained (BN key exclusion interacts poorly with non-IID statistics). The 5/10 rounds walltime constraint is disclosed — convergence was incomplete.
- **Statistical rigour**: FedAvg 0.9776 vs centralised 0.975 [0.974, 0.976] — the FL result falls within the CI, supporting "statistically indistinguishable." However, the FL result itself has no CI (single run).

#### Claim 5: DP-SGD cost dominated by BN→GN — PARTIALLY SUPPORTED

- **Page refs**: pp.118–120 (Table 6.15, Figure 6.16)
- **Stats reported**: Three noise multipliers (σ=0.5, 1.0, 2.0) with results (0.7813, 0.7736, 0.7666). The ~20 pp drop from centralised is attributed to BN→GN conversion.
- **Evidence for attribution**: The thesis compares DP-SGD with clip-only (no noise, σ=0) at 0.9776 — same as FedAvg baseline. This demonstrates that clipping alone doesn't hurt. However, the GN conversion was applied in ALL DP runs, so the comparison is not clean. A proper ablation would be: (a) GN without noise, (b) GN with noise. The clip-only result uses BN, not GN, so it conflates two variables.
- **Missing**: No formal privacy accounting (ε, δ) is reported for the noise multipliers. The thesis mentions "privacy cost" but does not compute (ε, δ) via Rényi DP or the moments accountant. This is a significant gap for a section claiming to study differential privacy.

### Methodological Scrutiny

#### Train/Val/Test Contamination
- **Patient-level splitting confirmed** (p.66): all slices from one patient appear in exactly one split. This prevents data leakage at the most obvious level.
- **RSNA competition data**: The test labels are public (stage_2_train.csv includes all labels). The thesis uses this correctly — training on the full labelled set and testing on a held-out patient-level split, not on the original competition test set (which has no labels).
- **CQ500 as external validation**: Completely independent dataset, different country, different scanners. Proper external validation.

#### Selection Bias
- **Architecture selection**: Only three architectures tested. No justification for why these three specifically (beyond popularity). Vision Transformers, which dominate recent medical imaging literature, are absent.
- **DA method selection**: Five methods chosen represent a reasonable spread (moment-matching, adversarial, source-free, test-time). Missing: StyleTransfer approaches, self-training, curriculum adaptation.

#### Cherry-Picked Metrics
- **Not observed**: The thesis reports AUROC (primary), per-subtype AUROC, sensitivity/specificity at operating points, calibration (ECE, reliability diagrams), and NLL. This is a comprehensive metric suite.
- **One concern**: Window ablation (Table 6.8) only reports macro-AUROC, not per-subtype. A reader cannot verify whether the three-window advantage is uniform or driven by one subtype (e.g., subdural haemorrhages might benefit disproportionately from the subdural window).

#### Weak Baselines
- **Classical baselines** (Table 6.1): Logistic regression, random forest, SVM on HoG/LBP/intensity features. These are genuine classical methods, not strawmen.
- **Published literature comparison** (Table 6.7): Includes CheXNet (Rajpurkar et al.), PhysicianNet (Titano et al.), and others with comparable or higher results. The thesis acknowledges that direct comparison is difficult due to different test sets.
- **DA baseline**: Baseline is the trained DenseNet-121 applied directly to CQ500 without adaptation. This is the correct no-adaptation baseline.

#### Multiple Comparisons
- **No correction applied**: Three architecture comparisons, five DA methods, three FL strategies, three DP noise levels — at least 14 statistical comparisons without Bonferroni or FDR correction. Given that most results have overlapping CIs anyway, this is more of a reporting gap than a result-changing issue.

#### Missing Ablations
- **Window ablation present** (Table 6.8): brain-only → brain+subdural → all three windows. Well-structured.
- **Missing**: Learning rate sensitivity, batch size sensitivity, augmentation ablation (which augmentations matter?), training duration ablation (is 0.975 still improving at epoch end?).
- **DA missing**: No CORAL λ sweep, no DANN λ ramp schedule comparison, no SHOT hyperparameter sensitivity.

### Viva Questions

1. "Your domain shift comparison mixes slice-level RSNA with study-level CQ500 evaluation. You acknowledge this confound. Why did you not re-evaluate RSNA at study-level to provide a clean comparison? Would you expect the apparent domain shift to shrink or grow?"

2. "CORAL improves by 1.0 pp on a single run against a baseline with a 10 pp confidence interval. How can you claim this is a meaningful improvement? What would you need to demonstrate statistical significance?"

3. "You report DP-SGD costs ~20 pp but attribute this to BN→GN conversion. Your evidence is that clip-only (with BN) preserves performance. But you never ran GN-without-noise as a control. How do you know the cost isn't from reduced capacity of GroupNorm interacting with the data distribution, independent of privacy?"

4. "The 'higher-capacity models overfit to scanner features' explanation for domain shift inversion is compelling but unverified. What experiment would confirm or refute this? Have you considered Grad-CAM comparisons between ResNet-50 and DenseNet-121 on the same CQ500 images?"

5. "Your FL experiments partition one dataset into synthetic hospitals. A real deployment would face different scanners, slice thicknesses, reconstruction kernels, and patient demographics simultaneously. To what extent do Dirichlet label-skew partitions capture these real-world heterogeneities?"

6. "You report no formal privacy budget (ε, δ) for your DP-SGD experiments. An examiner from the privacy community would ask: at σ=0.5 with your batch size and epochs, what is the actual privacy guarantee? Is this meaningful privacy or theatre?"

7. "EfficientNet-B3 and DenseNet-121 achieve near-identical AUROC (0.974 vs 0.975). How did you choose DenseNet-121 as the primary model for all downstream experiments? Was this decision made before or after seeing CQ500 results?"

---

## Chapter 7: Ischaemic Stroke Detection

### Purpose
To develop a DWI/ADC-based deep learning model for ischaemic lesion detection (binary classification, not segmentation) using the ISLES 2022 dataset, including honest reporting of failed approaches and methodological limitations.

### Core Claims

1. **Patient-level AUROC of 0.811 [0.632, 0.949]** for ischaemic lesion detection using a DenseNet-121 adapted to DWI/ADC input.
2. **Three failed approaches (augmentation, frozen layers, focal loss) are reported** as substantive negative results informing the final methodology.
3. **The task is explicitly framed as classification (not segmentation)**, with comparison to ISLES 2022 challenge methods acknowledged as imperfect due to differing tasks.
4. **Grad-CAM localisation provides qualitative evidence** of the model attending to lesion regions (2.4× activation ratio inside vs outside lesion, IoU 0.027).

### Per-Claim Assessment

#### Claim 1: Patient-level AUROC 0.811 — SUPPORTED BUT HONESTLY WEAK

- **Page refs**: pp.121–126 (Tables 7.1–7.2, Figures 7.2–7.5)
- **Stats reported**: Slice-level 0.776, patient-level 0.811 with bootstrap CI [0.632, 0.949]. The CI spans 0.317 — effectively uninformative for clinical deployment.
- **Comparison fairness**: The thesis explicitly states this is classification while ISLES methods do segmentation. Table 7.2 notes this difference. No claim is made that the model outperforms segmentation approaches.
- **Negatives reported honestly**: The wide CI is presented without spin. The thesis states (p.125): "the confidence interval reflects the small test set (n=38 patients) rather than model instability."
- **Dataset limitation**: n=250 patients total, 38 in test set. This is acknowledged as a fundamental limitation. The thesis does not inflate the contribution — it frames this as a "feasibility demonstration" rather than a deployment-ready system.

#### Claim 2: Failed approaches reported — SUPPORTED AND COMMENDABLE

- **Page refs**: pp.122–124 (§7.3.1–7.3.3)
- **Content assessment**:
  - Augmentation (§7.3.1): Aggressive augmentation harmed performance — specific augmentations named, results quantified.
  - Frozen layers (§7.3.2): Transfer learning from ImageNet with frozen early layers underperformed full fine-tuning — makes sense given domain difference (natural images → brain MRI).
  - Focal loss with pos_weight (§7.3.3): Attempted to address class imbalance, degraded calibration without improving discrimination.
- **Substantive or padding?**: These are genuinely informative negative results. Each describes a reasonable hypothesis, the experiment, and why it failed. A reviewer reading only successful results would not understand why the final methodology was chosen. This is good scientific practice, not padding.

#### Claim 3: Classification vs segmentation framing — SUPPORTED

- **Page refs**: pp.124–125 (§7.4.2, Table 7.2)
- **Assessment**: The thesis states clearly that ISLES challenge participants solve a segmentation task (Dice score primary metric) while this work does binary classification. The comparison in Table 7.2 is presented as contextual, not as evidence of superiority. This is honest framing.
- **One concern**: The thesis could more explicitly discuss WHY classification was chosen over segmentation. The implicit answer (simpler model for a decision support system that only needs presence/absence) is reasonable but should be stated.

#### Claim 4: Grad-CAM localisation — PARTIALLY SUPPORTED

- **Page refs**: pp.125–126 (Figures 7.4–7.5)
- **Stats reported**: IoU 0.027 (very low), but inside/outside activation ratio 2.4×.
- **Assessment**: IoU 0.027 means the model's attention overlaps almost not at all with ground-truth lesion masks when measured as a segmentation metric. The 2.4× ratio is more meaningful — the model attends preferentially to lesion regions even if not precisely.
- **Honest framing**: The thesis does NOT claim the model segments lesions. The Grad-CAM is presented as "qualitative evidence of attention" not as localisation performance. This is appropriate.
- **Concern**: On a classification task, Grad-CAM highlighting the lesion is expected (that's where the signal is). The more interesting question — does the model attend to non-lesion regions for negative cases? — is not reported.

### Methodological Scrutiny

#### Train/Val/Test Contamination
- **ISLES 2022 provides official splits**: The thesis uses the challenge's provided split (presumably). Patient-level splitting is implicit in the challenge design. No contamination concern.

#### Selection Bias
- **Single architecture**: Only DenseNet-121 tested for ischaemic detection. No ResNet-50 or EfficientNet-B3 comparison (unlike Chapter 6). Justified by saying "best-performing architecture from Chapter 6" but DenseNet-121 was best on ICH specifically — ischaemic lesions have different imaging characteristics.
- **Single dataset**: Only ISLES 2022. Other DWI datasets exist (e.g., ATLAS for chronic lesions, institutional datasets in literature).

#### Cherry-Picked Metrics
- **Not observed**: Reports both slice-level and patient-level AUROC, sensitivity, specificity, and provides confusion matrices.

#### Weak Baselines
- **Missing**: No classical baseline (e.g., ADC thresholding, which is the standard clinical approach — ADC < 620 × 10⁻⁶ mm²/s is used clinically to identify acute ischaemic core). This would be the most natural baseline and its absence is notable.

#### Multiple Comparisons
- **Not applicable**: Only one model reported for the final approach. The failed approaches constitute a sequential model development narrative, not parallel comparisons.

### Viva Questions

1. "Your CI spans 0.317 (0.632–0.949). A hostile reading would say you cannot distinguish your model from a coin flip at the lower bound. What sample size would you need for a CI width of ≤0.05, and is such a dataset publicly available?"

2. "ADC thresholding (< 620 × 10⁻⁶ mm²/s) is the standard clinical method for identifying acute ischaemic core. Why did you not include this as a baseline? It would directly contextualise your DL model's added value."

3. "You chose classification over segmentation. But your decision support system (Chapter 8) needs to know lesion volume for ASPECTS scoring and treatment decisions. How does a binary classifier serve the downstream clinical need?"

4. "Your preprocessing creates a 3-channel input from DWI, ADC, and their product. What is the clinical/physical rationale for the product channel? Is there prior work supporting this, or is it empirical?"

5. "You tested only DenseNet-121 here, chosen because it performed best on ICH (Chapter 6). But ICH and ischaemic stroke have fundamentally different imaging signatures. How do you justify architecture transfer between these tasks?"

6. "The Grad-CAM IoU of 0.027 is essentially random overlap. You interpret the 2.4× inside/outside ratio as meaningful. At what ratio would you conclude the model is NOT attending to the lesion?"

---

## Chapter 8: Clinical Decision Support Engines

### Purpose
To develop a comprehensive clinical decision support system comprising six engines (standard, triage, transfer, screening, follow-up, CHW) that implement evidence-based stroke care pathways with expected utility decision theory, evaluated via synthetic cases, sensitivity analysis, and parity testing.

### Core Claims

1. **Six engines collectively cover the full stroke care pathway** from community screening through acute treatment to post-stroke follow-up.
2. **The standard engine implements AHA/ASA 2019 eligibility criteria** with benefit-decay modelling from HERMES/Emberson meta-analyses.
3. **Benefit-decay models are sourced from clinical evidence**: tPA half-life 90 min (Emberson et al. 2014), EVT 0.5%/min (HERMES/Saver et al. 2016).
4. **Evaluation via 208 synthetic cases, sensitivity analysis (195 data points), and ablation studies** demonstrates system behaviour aligns with clinical reasoning.
5. **Offline PWA capability enables deployment in connectivity-limited South African settings**, tested via 23 integration tests (not physical device testing).

### Per-Claim Assessment

#### Claim 1: Six engines cover full pathway — SUPPORTED

- **Page refs**: pp.128–160 (entire chapter)
- **Engines verified**:
  1. Standard engine (§8.2): tPA/EVT eligibility, contraindication checking, benefit calculation — ~15 pages of substantive content.
  2. Triage engine (§8.3): RACE, LAMS, FAST scoring; severity estimation; urgency classification — ~4 pages.
  3. Transfer engine (§8.4): Drip-and-ship vs mothership utility comparison, travel time modelling — ~5 pages.
  4. Screening engine (§8.5): CHA₂DS₂-VASc, ABCD², ESRS, Framingham, INTERSTROKE; ML component with 5 models — ~6 pages.
  5. Follow-up engine (§8.6): mRS trajectory, PHQ-9, MoCA, Berg Balance, medication compliance — ~4 pages.
  6. CHW screening engine (§8.7): Community health worker pathway, offline capability — ~3 pages.
- **Assessment**: All six engines have substantive content. None are stubs. The standard engine has the most depth; the CHW engine has the least but is still functional.

#### Claim 2: AHA/ASA 2019 criteria implemented — SUPPORTED

- **Page refs**: pp.130–135 (Table 8.1, §8.2.3–8.2.5)
- **Evidence**: Table 8.1 lists eligibility thresholds (age, time window, BP, glucose, platelets, INR) with AHA/ASA 2019 citations for each. The thesis traces each criterion to Powers et al. 2019 (AHA/ASA guidelines).
- **Verification**: Spot-checked several criteria:
  - tPA time window 4.5h: Correct (AHA/ASA Class I).
  - EVT time window 24h (with perfusion imaging): Correct (DAWN/DEFUSE 3 extension, AHA/ASA 2019).
  - SBP > 185 mmHg contraindication for tPA: Correct.
  - INR > 1.7 contraindication: Correct.
- **Concern**: The thesis implements posterior circulation EVT to 24h — this is more aggressive than most guidelines (some centres limit to 12h for posterior). The thesis cites this from clinical_parameters.yaml with a specific reference but the evidence base is thinner here.

#### Claim 3: Benefit-decay models properly sourced — SUPPORTED

- **Page refs**: pp.136–139 (Equations 8.1–8.5, §8.4)
- **tPA half-life 90 min**: Sourced to Emberson et al. 2014 (Lancet, individual patient meta-analysis of 6,756 patients). This is the definitive source. Correct.
- **EVT decay 0.5%/min**: Sourced to Saver et al. 2016 (JAMA) and HERMES meta-analysis. The "0.5% per minute" figure is widely cited in the literature from the HERMES collaboration's time-to-treatment analysis.
- **Mathematical implementation**: Exponential decay for tPA, linear decay for EVT. The functional forms are reasonable approximations of the published data.
- **Transport times 30–240 min**: The thesis states these represent South African distances. Cited? Partially — references SA Health Department data for inter-facility transfer times. Not independently verified but plausible for SA geography.

#### Claim 4: Evaluation via synthetic cases — PARTIALLY SUPPORTED (CIRCULARITY CONCERN)

- **Page refs**: pp.148–157 (Tables 8.7–8.11, §8.7–8.8)
- **208 cases**: 123 decision + 60 triage + 25 transfer cases across 10 scenario categories (Table 8.7). Power analysis reported (Table 8.8).
- **Circularity**: The synthetic cases were written by the same author who wrote the engine logic. The thesis acknowledges this (p.149): "cases represent internal validity — the engine produces expected outputs for defined scenarios." This is confirmatory testing, not independent validation.
- **Ablation studies** (Table 8.9): DOAC 100% agreement, wake-up 96.6%, ML/LVO 18.9%. The ML/LVO low agreement is notable — when ML uncertainty is high, the engine frequently defers. This is reported honestly.
- **Sensitivity analysis**: 195 data points across 8 parameter sweeps. Transition points identified (time 1.5h/24.5h, SBP 190, LVO 0.6, ASPECTS 6, transfer 45 min). These align with known clinical thresholds.
- **Triage accuracy**: Table 8.11 shows confusion matrix (n=35 paired cases), sensitivity 0.75, specificity 0.47. The low specificity (over-triage) is reported honestly — the system errs on the side of caution.

#### Claim 5: Offline PWA capability — PARTIALLY SUPPORTED

- **Page refs**: pp.155–158 (§8.2.10, §8.7)
- **What's claimed**: Service worker caches all assets, IndexedDB stores offline assessments, sync on reconnect.
- **How tested**: 23 integration tests verify the architectural components (service worker registration, IndexedDB operations, sync logic).
- **What's NOT done**: Physical testing on a device with network disabled (p.158: "Physical device testing under actual connectivity constraints remains future work"). The thesis is honest about this limitation.
- **Python-JavaScript parity testing**: Described in §8.2.10. Clinical scoring algorithms implemented in both Python (server) and JavaScript (offline). Parity verified via Node.js subprocess with 0.001 tolerance. Scope appears limited to scoring functions, not the full decision pipeline.
- **Assessment**: The architecture is sound but untested in realistic conditions. This is a clear future-work gap that the thesis acknowledges.

### Methodological Scrutiny

#### Synthetic Case Circularity
- **Primary concern**: Author writes engine rules → author writes test cases → engine passes tests. This is unit testing, not validation. An examiner would expect at least one of: (a) cases written by a clinician, (b) cases derived from real patient records, (c) cases deliberately designed to break the system (adversarial testing).
- **Mitigation in thesis**: The ablation studies and sensitivity analyses partially address this — they explore parameter space systematically rather than testing pre-selected "passing" cases. The ML/LVO 18.9% agreement shows the system DOES produce unexpected outputs in some scenarios.

#### Bridging Therapy Artefact
- **Acknowledged** (p.151): "Bridging therapy (tPA + EVT) is never recommended due to compounding SICH risk penalties." The expected utility framework penalises bleeding risk from tPA, which then carries forward into EVT assessment. In reality, bridging therapy is standard of care for eligible patients.
- **Impact**: This is a known design limitation, not a bug. The thesis frames it as a conservative design choice. An examiner might argue this undermines the system's clinical validity for the most important patient subgroup (LVO patients eligible for both therapies).

#### ML Risk Screening Comparison
- **Table 8.5**: Reports 5 ML models for screening (logistic regression, random forest, gradient boosting, SVM, neural network) on Kaggle stroke prediction dataset.
- **Missing**: No comparison with validated clinical scores (PLAN, iScore, ASTRAL) on the same test set. The thesis mentions these scores (p.162) in the context of outcome prediction but does not benchmark against them for screening. Different tasks, arguably, but the reader may expect it.

#### "Transition Points Aligned to Published Evidence"
- **Time transitions** (1.5h, 24.5h): 4.5h tPA window and extended EVT window are well-established. The 1.5h transition (where benefit becomes uncertain) aligns with Emberson's finding that benefit is maximal in first 90 min.
- **SBP 190**: Above 185 mmHg, tPA is contraindicated (AHA/ASA). The 190 transition point is slightly above the guideline threshold — reasonable given the system uses a soft boundary.
- **ASPECTS 6**: Below 6, EVT benefit is debated (HERMES subgroup analysis). Verified.
- **LVO probability 0.6**: No specific published threshold exists — this is a design choice. The thesis should acknowledge this is arbitrary.
- **Transfer time 45 min**: Below 45 min, direct transfer is preferred. This aligns roughly with modelling from Holodinsky et al. 2017 (Stroke), who found break-even at ~45-60 min depending on centre volumes. Reasonable.

#### Comparison with Commercial Systems
- **Table 8.12**: Feature matrix comparing with Brainomix e-Stroke, Viz.ai LVO, and manual (no AI). Presents this thesis system as more comprehensive in scope.
- **Fairness concern**: Commercial systems have regulatory approval, validation on thousands of patients, and prospective clinical trials. This is a research prototype validated on synthetic cases. The comparison is useful for feature coverage but potentially misleading for capability/reliability.

### Viva Questions

1. "Bridging therapy is standard of care for LVO patients eligible for tPA. Your system never recommends it due to compounding SICH penalties. How would you fix this, and does this limitation undermine the system's utility for the highest-acuity patients?"

2. "Your synthetic cases were written by the same person who wrote the engine logic. How would you design an independent validation? What would clinician-written adversarial cases look like for this system?"

3. "The triage-to-engine agreement has specificity of 0.47 (n=35). This means the triage engine sends many patients to the full engine unnecessarily. In a resource-limited SA setting, what is the cost of this over-triage, and is it acceptable?"

4. "You compare your system's features with Brainomix and Viz.ai in Table 8.12. Those systems have undergone prospective clinical validation on thousands of patients and have regulatory approval. What would it take to move your system from this synthetic-case validation to a level where the comparison becomes meaningful?"

5. "The LVO probability threshold of 0.6 — where does this come from? Is there published evidence for this cutoff, or is it a design parameter you chose? How sensitive is the system's overall behaviour to this value?"

6. "Your offline PWA is tested only architecturally (23 integration tests). In a real SA clinic with intermittent connectivity, what failure modes might emerge that integration tests cannot catch? (Examples: partial sync corruption, stale clinical parameters, conflicting assessments from offline and online modes.)"

7. "The benefit-decay models assume continuous functions (exponential for tPA, linear for EVT). Real clinical benefit likely has step-functions (e.g., complete recanalization vs partial vs none). How does this continuous approximation affect the system's recommendations in edge cases near time thresholds?"

8. "Python-JavaScript parity is tested with 0.001 tolerance on scoring functions. But clinical decisions depend on thresholds (e.g., CHA₂DS₂-VASc ≥ 2 triggers anticoagulation). A 0.001 difference at a threshold boundary could flip a recommendation. Have you tested boundary cases specifically?"

---

## Cross-Chapter Assessment

### Single Most Important Issue Across Chapters 6–8

**The domain adaptation results (§6.9) are single-run without confidence intervals, making it impossible to determine whether any DA method produces a statistically meaningful improvement over baseline.** The best result (CORAL, +1.0 pp) is dwarfed by the baseline's own uncertainty (CI width ~10 pp on CQ500). This means the primary deployment-readiness contribution of the chapter — showing that domain adaptation can help — is not actually demonstrated with statistical rigour. The thesis acknowledges this but does not sufficiently emphasise that the DA section's conclusions are therefore provisional.

This matters because:
- Domain shift is positioned as a central challenge (rightly so)
- DA is presented as the solution pathway
- But the evidence does not support the conclusion that any DA method reliably helps

### Top 5 Fixes Required

1. **Report formal privacy budget (ε, δ) for DP-SGD experiments** (§6.10). Without this, the DP section is incomplete — noise multipliers are meaningless without knowing what privacy guarantee they provide. Compute using Rényi DP accountant with your actual batch size, sample rate, and epochs.

2. **Add a GN-without-noise control** to the DP-SGD ablation. Currently: (a) BN with clip-only = 0.9776, (b) GN + clip + noise = ~0.78. Missing: GN + clip + no noise. This single experiment would confirm whether the ~20 pp cost is truly from GN conversion (as claimed) or partially from noise.

3. **Include an ADC thresholding baseline in Chapter 7.** The clinical standard for ischaemic core identification is ADC < 620 × 10⁻⁶ mm²/s. Without this baseline, the reader cannot assess whether the DL model adds value over the approach any neuroradiologist uses daily.

4. **Acknowledge the bridging therapy limitation more prominently in Chapter 8** and either (a) implement a fix (e.g., sequential utility calculation where tPA benefit for LVO patients accounts for the bridge-to-EVT pathway) or (b) add it as a named limitation in the discussion chapter with specific impact analysis (what fraction of real-world patients would be affected?).

5. **Add statistical context to DA results**: Either run multiple seeds and report CIs, or explicitly state that single-run DA results should be interpreted as pilot/feasibility findings rather than conclusive evidence. Add a sentence quantifying: "Given the baseline CI of [0.782, 0.881], detecting a 1 pp improvement requires N≈X runs per method."

### Top 3 Genuine Technical Strengths to Preserve

1. **Comprehensive negative results reporting.** Chapter 7's failed approaches (§7.3.1–7.3.3), Chapter 6's DA methods that harmed performance (DANN, SHOT), Chapter 8's bridging therapy artefact, and the honest framing of CQ500 domain shift throughout — these demonstrate scientific maturity. Many theses bury failures; this one structures them as informative contributions. The FL DP-SGD section's identification of BN→GN as the dominant cost (even if incompletely ablated) is also a useful negative finding.

2. **The multi-window CT preprocessing pipeline with ablation evidence.** The three-channel approach (brain W80/L40, subdural W200/L80, bone W2800/L600) is well-motivated clinically and supported by a clean ablation study (0.808 → 0.859 → 0.973). This is not novel (prior work used similar approaches) but the thesis provides the cleanest ablation evidence I've seen quantifying each window's marginal contribution.

3. **The expected utility decision framework in Chapter 8.** Rather than building a lookup-table system (if-then rules on guideline criteria), the thesis implements proper decision theory — benefit-decay functions, SICH risk weighting, time-dependent utility calculations, sensitivity analysis, and operating-point exploration. The sensitivity analysis with 195 data points across 8 parameter sweeps and identifiable transition points demonstrates that the system behaves predictably and interpretably. The fact that transition points align with published clinical thresholds (without being hard-coded to them) validates the mathematical framework.

---

## Summary Statistics

| Chapter | Pages | Tables | Figures | Claims Supported | Claims Partial | Claims Unsupported |
|---------|-------|--------|---------|-----------------|----------------|-------------------|
| 6       | ~35   | 15     | 16      | 3               | 2              | 0                 |
| 7       | ~14   | 2      | 5       | 3               | 1              | 0                 |
| 8       | ~50   | 12     | 8+      | 3               | 2              | 0                 |

**Overall assessment**: These chapters represent solid experimental work with honest reporting of limitations. No fabrication, no egregious spin, no unsupported claims. The weaknesses are primarily about depth (single-run DA, missing ablations, incomplete DP accounting) rather than integrity. The thesis consistently acknowledges its own limitations, which is the mark of careful scholarship.
