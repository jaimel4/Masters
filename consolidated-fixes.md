# Consolidated Fixes — All Issues from External Examiner Review

All issues extracted from pass1-claims.md, pass2-crosscutting.md, pass3-ch1-5.md, pass4-ch6-8.md, and pass5-ch9-11-verdict.md. Deduplicated where the same issue appears in multiple passes. Grouped by thesis location (chapter), sorted by severity within each group.

---

## Cross-Cutting Issues (span multiple chapters)

### MAJOR

**CC-1. DA single-run results with no confidence intervals — cannot claim statistical significance**
- **Sources**: pass2 §1 (statistical rigour), pass4 §6 Claim 3, pass5 must-fix #1
- **Location**: Ch6 §6.9 (Table 6.12), Ch11 §11.7 Contribution 6
- **Problem**: CORAL +1.0 pp against a baseline CI of [0.782, 0.881] (width ~10 pp). Single-run results are indistinguishable from noise. Thesis acknowledges but conclusions still imply DA "works."
- **Fix required**: (a) Add bootstrap CIs to all DA results in Table 6.12 if raw predictions are saved (they are — `reevaluate_cq500.py` outputs per-study scores). (b) Add explicit caveat sentence in §6.9 discussion: "Given the baseline CI width of 0.099, detecting a 1 pp improvement with 95% power requires approximately N≈50 independent runs per method; the single-run results reported here should be interpreted as pilot findings, not conclusive evidence." (c) In Ch11 §11.7 Contribution 6, change language from "CORAL improves" to "CORAL shows the largest point improvement (+1.0 pp) though the single-run design cannot establish statistical significance."
- **Effort**: SMALL (text changes + bootstrap CIs from saved predictions ~30 min)

**CC-2. FL "statistically indistinguishable" language overstates evidence**
- **Sources**: pass2 §3 (FL overclaims), pass4 §6 Claim 4, pass5 must-fix #2
- **Location**: Ch6 §6.8 discussion, Ch11 §11.7 Contribution 7, abstract
- **Problem**: FedAvg 0.9776 has no CI itself (single run). Saying it "falls within the centralised CI" is correct but calling it "statistically indistinguishable" implies a formal hypothesis test was conducted. It wasn't.
- **Fix required**: Replace all instances of "statistically indistinguishable" with "the FedAvg result (0.9776) falls within the centralised model's bootstrap CI [0.974, 0.976], suggesting comparable performance, though the FL result itself lacks a confidence interval due to its single-run design." In abstract/conclusion, use: "FedAvg achieved 0.9776 AUROC, within the centralised CI, indicating minimal accuracy loss from federation."
- **Effort**: SMALL (find-and-replace + rewrite 3-4 sentences, ~20 min)

**CC-3. DP-SGD missing formal privacy budget (ε, δ)**
- **Sources**: pass2 §1 (statistical rigour), pass4 §6 Claim 5, pass5 must-fix #3
- **Location**: Ch6 §6.10, Ch11 §11.7 Contribution 8
- **Problem**: Noise multipliers σ=0.5/1.0/2.0 reported without computing (ε, δ) via moments accountant. Without ε, the reader cannot judge whether the privacy guarantee is meaningful.
- **Fix required**: Add a sentence or table computing ε using Rényi DP accountant (opacus.accountants.RDPAccountant) for your actual parameters: batch_size, sample_rate (batch/dataset), epochs, δ=1/n. If you already have ε=4.63 (from memory), report it: "At σ=0.5 with [batch_size], [epochs] epochs, and δ=1/n, the Rényi DP accountant yields ε≈4.63 — a moderate privacy guarantee." Add this to Table 6.15 or as a new Table 6.16.
- **Effort**: SMALL (computation already done per memory; write 1 paragraph + extend table, ~20 min)

**CC-4. Contribution count mismatch (9 vs 10)**
- **Sources**: pass1 §inconsistency, pass3 Ch1, pass5 must-fix #4
- **Location**: Ch1 §1.4 (says "ten"), Ch11 §11.7 (lists 9), abstract
- **Problem**: Ch1 says "ten key contributions" but Ch11 §11.7 enumerates exactly 9. One or the other is wrong.
- **Fix required**: Count the actual contributions in §11.7. If there are 9, change Ch1 §1.4 from "ten" to "nine." If one was accidentally merged/omitted in Ch11, restore it. Ensure abstract matches.
- **Effort**: TRIVIAL (count, change one word, ~5 min)

**CC-5. RQ3 only partially answered — not explicitly acknowledged**
- **Sources**: pass1 §RQ3, pass2 §3 (FL overclaims), pass5 must-fix #5
- **Location**: Ch11 §11.8 (RQ answers section)
- **Problem**: RQ3 asks about FL + DA + privacy for deployment. FL is fully answered, DA is partially answered (single-run), privacy is incomplete (no ε reported). The thesis answers as if fully addressed.
- **Fix required**: In §11.8 RQ3 answer, add: "The domain adaptation results (single-run, no CIs) and privacy analysis (formal ε not computed during training) represent feasibility demonstrations rather than deployment-ready evidence. A definitive answer to RQ3 requires multi-seed DA experiments and formal privacy accounting, which remain future work."
- **Effort**: SMALL (add 2 sentences, ~10 min)

**CC-6. DA hyperparameter selection potentially leaks test information**
- **Sources**: pass2 §1 (ranked #1 most severe cross-cutting issue)
- **Location**: Ch6 §6.9 (all DA methods)
- **Problem**: If CORAL λ=1.0 or other DA hyperparameters were tuned by evaluating on CQ500, that constitutes test-set leakage. The thesis does not describe a validation protocol for DA hyperparameter selection.
- **Fix required**: Add a sentence in §6.9 methodology clarifying how hyperparameters were chosen: "CORAL λ=1.0 was selected based on [the original paper's recommended default / a source-domain validation split / CQ500 dev subset]. No hyperparameter tuning was performed on the final CQ500 evaluation set." If tuning DID use CQ500, acknowledge this: "Hyperparameters were selected using the same CQ500 data used for evaluation, constituting a form of indirect test-set access that may inflate reported performance."
- **Effort**: TRIVIAL (add 1-2 sentences clarifying the protocol, ~5 min)

**CC-7. Synthetic evaluation circularity**
- **Sources**: pass2 §7, pass4 Ch8 §circularity
- **Location**: Ch8 §8.7-8.8, Ch11 §11.5 (limitations)
- **Problem**: Same author wrote engine logic and test cases. 208 cases are confirmatory testing, not independent validation. This undermines the strength of "208 cases" as an evaluation claim.
- **Fix required**: (a) In §8.7 or §8.8 introductory paragraph, add: "These synthetic cases constitute internal consistency verification — confirming the engine produces expected outputs for defined scenarios. Independent clinical validation with real patient data or clinician-authored test cases has not been performed." (b) Ensure Ch11 §11.5 limitations explicitly names this as a limitation. (c) Remove or soften any language that implies the 208 cases constitute clinical validation.
- **Effort**: SMALL (reword ~3 passages, ~20 min)

**CC-8. External validity overstatement — SA deployment claims without SA data**
- **Sources**: pass2 §8
- **Location**: Ch11 §11.3 (clinical implications), Ch11 §11.7 Contribution 9, abstract
- **Problem**: System validated on US (RSNA), Indian (CQ500), and European (ISLES) data only. SA-specific claims (CT protocol variability, connectivity, transport times) are design-level, not evidence-level.
- **Fix required**: Wherever "South African deployment" is discussed as a contribution, qualify: "The system architecture and clinical pathways are designed for SA constraints (connectivity, transport distances, workforce distribution), but image-level validation uses non-SA data. Performance on South African CT scanners and patient populations has not been empirically assessed."
- **Effort**: SMALL (add qualifier to 3-4 passages, ~15 min)

### MODERATE

**CC-9. Equity and subgroup analysis absent**
- **Sources**: pass2 §5
- **Location**: Ch6, Ch8, Ch11
- **Problem**: No demographic breakdown of model performance. RSNA has no demographic metadata, but this should be acknowledged as a gap. CQ500 might have age/sex — not explored.
- **Fix required**: Add to Ch11 §11.5 limitations: "No demographic subgroup analysis was performed. RSNA provides no patient demographics beyond age. CQ500 provides limited metadata. The absence of subgroup performance data (by age, sex, or scanner manufacturer) means differential model performance across populations remains unquantified — a prerequisite for equitable deployment."
- **Effort**: TRIVIAL (add 1 paragraph to limitations, ~10 min)

**CC-10. Reproducibility gaps — hardware specs, random seeds, training times**
- **Sources**: pass2 §6
- **Location**: Ch6 methodology, appendices
- **Problem**: Thesis may not fully specify: GPU model for each experiment, wall-clock training time, exact library versions, random seed for non-ensemble experiments. Some of this is in code but not in thesis text.
- **Fix required**: Add a "Reproducibility" subsection or appendix table with: hardware (V100 16GB CHPC / P100 Kaggle), PyTorch version (2.6.0+cu124), training time per model, seeds used for non-ensemble experiments (if not seed=42 everywhere). Reference the GitHub repo commit SHA for exact code state.
- **Effort**: SMALL (gather info from code/memory, write 1 table, ~30 min)

**CC-11. Literature gaps — recent 2024-2025 telestroke and DA papers**
- **Sources**: pass2 §9
- **Location**: Ch2 (literature review), Ch6 DA discussion
- **Problem**: Examiner may notice absence of very recent work (2024-2025) in telestroke deployment, DA for medical imaging, or FL in healthcare. Thesis was likely written with 2023-era literature.
- **Fix required**: Add 3-5 recent references where they strengthen or contextualise existing discussion: (a) any 2024 telestroke deployment papers for SA/Africa; (b) 2024 DA benchmark papers showing single-run DA instability (supporting the thesis's own acknowledgment); (c) 2024 FL healthcare papers for updated comparison.
- **Effort**: MEDIUM (literature search + integration, ~2-3 hours)

**CC-12. Software engineering contribution framing — undersold**
- **Sources**: pass2 §10
- **Location**: Ch10, Ch11 §11.7 Contributions 3-5
- **Problem**: 19,200 LOC, 55 API endpoints, 2,019 tests, CI/CD — this represents substantial engineering. But it's framed as "engineering contribution" without explicitly connecting to the research contribution. The SE work enables reproducibility and extensibility — these are research values.
- **Fix required**: In Ch11 discussion or Contribution 3/4/5, add one sentence: "The engineering infrastructure (2,019 tests at 90% coverage, CI/CD pipeline, comprehensive API) serves a research function: it enables reproducible evaluation, systematic sensitivity analysis, and ensures that future researchers can extend individual engines independently."
- **Effort**: TRIVIAL (add 1-2 sentences, ~5 min)

---

## Front/Back Matter (Abstract, Declaration, References, Appendices)

### MODERATE

**FM-1. Abstract must match final contribution count**
- **Sources**: pass1 (contribution mismatch), pass5 must-fix #4
- **Location**: Abstract
- **Problem**: If abstract says "ten contributions" but Ch11 lists 9, abstract is wrong.
- **Fix required**: After fixing CC-4, update abstract to match.
- **Effort**: TRIVIAL (change one number, ~2 min)

### MINOR

**FM-2. Reference completeness check**
- **Sources**: pass2 §6 (reproducibility)
- **Location**: references.bib
- **Problem**: All references must be verifiable (per CLAUDE.md constraint). Spot-check needed to ensure no orphaned citations or missing DOIs in final bibliography.
- **Fix required**: Run `biber --tool references.bib` or a script to check all entries have either DOI, URL, or PMID. Flag any without.
- **Effort**: SMALL (automated check + fix any gaps, ~20 min)

---

## Chapter 1: Introduction

### MODERATE

**C1-1. RQ5 is a compound question (3 questions in 1)**
- **Sources**: pass3 Ch1
- **Location**: Ch1 §1.3 (research questions)
- **Problem**: RQ5 bundles offline capability + CHW screening + follow-up into one question. Each requires different evidence to answer.
- **Fix required**: Either (a) split into RQ5a/5b/5c, or (b) add a sentence acknowledging the compound nature: "RQ5 is deliberately broad, encompassing three deployment aspects that share a common design philosophy (offline-first, task-shifted) and are answered collectively in Chapters 8–9." Option (b) is lower-risk for a submitted thesis.
- **Effort**: SMALL (option b: add 1 sentence, ~5 min; option a: renumber throughout, ~1 hour)

**C1-2. Nine contributions may be too many for MSc — risk of examiner pushback**
- **Sources**: pass3 Ch1
- **Location**: Ch1 §1.4
- **Problem**: MSc theses typically claim 3-5 contributions. Nine invites scrutiny on whether each is genuinely novel.
- **Fix required**: Add a framing sentence: "These nine contributions span the system's breadth rather than depth in any single area — collectively they constitute the system-level contribution of integrating multiple ML and clinical decision components into a cohesive telestroke platform." This pre-empts the "too many" objection without reducing the count.
- **Effort**: TRIVIAL (add 1 sentence, ~5 min)

### MINOR

**C1-3. DP stated as "not completed" in one place, "completed" in another**
- **Sources**: pass1 §Contribution 8
- **Location**: Ch1 or early chapter mentioning DP status vs Ch6 §6.10 which reports results
- **Problem**: An earlier section (possibly from a draft stage) may still say DP was not completed, contradicting Ch6 which reports full DP-SGD results with three noise levels.
- **Fix required**: Search thesis for any instance of DP being described as "not completed" or "future work" and remove/update. Ch6 §6.10 IS the DP work — it's done.
- **Effort**: TRIVIAL (search-and-fix, ~5 min)

---

## Chapter 2: Literature Review

### MODERATE

**C2-1. Missing bridge paragraph on threshold selection between clinical background and ML**
- **Sources**: pass3 Ch2
- **Location**: Ch2 transition between clinical background and ML methodology sections
- **Problem**: Reader jumps from clinical context to ML without understanding WHY specific clinical thresholds (time windows, BP limits, ASPECTS) become classification boundaries or regression targets.
- **Fix required**: Add a 3-4 sentence bridge paragraph: "The clinical thresholds established above — 4.5-hour tPA window, 24-hour EVT window with perfusion imaging, ASPECTS ≥ 6 — become the decision boundaries that the ML-assisted system must respect. The detection models (Chapters 6-7) provide inputs to these decisions; the engines (Chapter 8) encode the thresholds as parameterised rules. This separation allows clinical evidence to update independently of model performance."
- **Effort**: SMALL (write and insert 1 paragraph, ~15 min)

### MINOR

**C2-2. MONAI subsection doesn't belong in literature review**
- **Sources**: pass3 Ch2
- **Location**: Ch2 (wherever MONAI is discussed in its own subsection)
- **Problem**: MONAI is an implementation tool, not a research contribution or theoretical framework. A dedicated subsection reads like padding. Libraries belong in methodology.
- **Fix required**: Either (a) move to Ch6 methodology as a brief mention ("implemented using MONAI transforms for..."), or (b) reduce to a single sentence within the ML frameworks discussion: "MONAI (Cardoso et al., 2022) provides medical-imaging-specific transforms and data loaders used in our preprocessing pipeline (Chapter 6)."
- **Effort**: SMALL (move or condense 1 subsection, ~15 min)

---

## Chapter 3: Methodology

### MINOR

**C3-1. MRI section serves no purpose**
- **Sources**: pass3 Ch3
- **Location**: Ch3 (MRI methodology section)
- **Problem**: The thesis uses CT for haemorrhage (Ch6) and DWI/ADC for ischaemia (Ch7). If there's a standalone MRI section in methodology that doesn't directly feed into any experiment, it's padding.
- **Fix required**: (a) If the section covers DWI/ADC preprocessing that feeds Ch7, rename it "DWI/ADC Preprocessing" and explicitly link to Ch7. (b) If it covers general MRI physics with no downstream use, cut it or reduce to 2-3 sentences within the Ch7 introduction.
- **Effort**: SMALL (restructure or cut 1 section, ~20 min)

---

## Chapter 4: (No issues raised)

No specific issues were raised for Chapter 4 across any of the five passes.

---

## Chapter 5: (No issues raised)

No specific issues were raised for Chapter 5 across any of the five passes.

---

## Chapter 6: Haemorrhagic Stroke Detection

### MAJOR

**C6-1. DA single-run results — need CIs or explicit downgrade of claims**
- **Deduplicated into CC-1** (see Cross-Cutting). Listed here for chapter-location reference.

**C6-2. DP-SGD missing formal privacy budget**
- **Deduplicated into CC-3** (see Cross-Cutting). Listed here for chapter-location reference.

**C6-3. FL "statistically indistinguishable" language**
- **Deduplicated into CC-2** (see Cross-Cutting). Listed here for chapter-location reference.

### MODERATE

**C6-4. Missing GN-without-noise ablation control for DP-SGD**
- **Sources**: pass4 Ch6 Claim 5, pass4 §Top 5 Fixes #2
- **Location**: Ch6 §6.10 (DP-SGD section)
- **Problem**: Thesis claims ~20 pp cost is "dominated by BN→GN conversion." Evidence: clip-only (BN) = 0.9776. But GN + clip + no noise was never run. Cannot isolate GN cost from noise cost.
- **Fix required**: Either (a) run the experiment (GN + clip + σ=0, report AUROC — this definitively proves or disproves the claim), or (b) soften language: "We hypothesise the ~20 pp cost is primarily from BN→GN conversion, as noise variation (σ=0.5 to 2.0) produces only 1.5 pp additional degradation. However, a GN-without-noise control was not run, so this attribution remains indirect." Option (b) is feasible without new compute.
- **Effort**: TRIVIAL for option (b) (reword 2 sentences, ~5 min) / EXPERIMENT for option (a)

**C6-5. No Vision Transformer baseline**
- **Sources**: pass4 Ch6 Claim 1 (minor concern)
- **Location**: Ch6 §6.3 (architecture selection)
- **Problem**: Three CNN architectures tested. ViTs dominate recent medical imaging literature. Absence is notable.
- **Fix required**: Add to Ch6 discussion or Ch11 limitations: "Only convolutional architectures were evaluated. Vision Transformers (e.g., ViT, Swin Transformer) have shown competitive or superior performance on medical imaging tasks since 2021. Their exclusion limits the generalisability of the architecture comparison — future work should include transformer-based baselines."
- **Effort**: TRIVIAL (add 2 sentences, ~5 min)

**C6-6. Domain shift comparison mixes slice-level (RSNA) with study-level (CQ500)**
- **Sources**: pass4 Ch6 Claim 2
- **Location**: Ch6 §6.7, Table 6.5
- **Problem**: RSNA evaluation is slice-level; CQ500 is study-level (max-aggregation). Not apples-to-apples. The domain shift magnitude might be partly an artefact of different aggregation levels.
- **Fix required**: Add explicit acknowledgment in the domain shift discussion: "The RSNA AUROC (0.975) is computed at slice-level while CQ500 (0.832) is study-level via max-aggregation, following the external validation protocol of [citation]. Study-level aggregation typically increases AUROC for prevalence detection tasks. A direct comparison requires re-evaluating RSNA at study-level — this was not performed, so the 14.7% drop is an upper bound on scanner-induced domain shift."
- **Effort**: SMALL (add 1 paragraph, ~10 min)

**C6-7. DA hyperparameter leakage risk**
- **Deduplicated into CC-6** (see Cross-Cutting). Listed here for chapter-location reference.

**C6-8. Multiple comparisons — no correction applied**
- **Sources**: pass4 Ch6 §multiple comparisons
- **Location**: Ch6 (all comparison tables)
- **Problem**: 14+ statistical comparisons (3 architectures, 5 DA methods, 3 FL, 3 DP) without Bonferroni/FDR.
- **Fix required**: Add a sentence in the methodology or results: "Multiple comparisons across architectures, DA methods, and FL configurations were not corrected for multiplicity. Given the exploratory nature of this work and the overlapping confidence intervals, no individual comparison is presented as a confirmatory hypothesis test."
- **Effort**: TRIVIAL (add 1 sentence, ~5 min)

**C6-9. Window ablation only reports macro-AUROC, not per-subtype**
- **Sources**: pass4 Ch6 §cherry-picked metrics
- **Location**: Ch6 Table 6.8
- **Problem**: Reader cannot verify whether three-window advantage is uniform or driven by one subtype (e.g., subdural haemorrhages benefiting from subdural window).
- **Fix required**: Either (a) add per-subtype rows to Table 6.8 (if data available), or (b) add a sentence: "Per-subtype window ablation results are not reported due to computational constraints; the macro-AUROC improvement from 0.808 (brain-only) to 0.973 (all windows) is averaged across all six subtypes."
- **Effort**: TRIVIAL for (b) (~5 min) / MEDIUM for (a) if re-evaluation needed

**C6-10. "Higher-capacity overfits to scanner" explanation is unverified**
- **Sources**: pass4 Ch6 Claim 2
- **Location**: Ch6 §6.7 domain shift discussion
- **Problem**: ResNet-50 CQ500: 0.856 > DenseNet-121 CQ500: 0.832. The capacity-overfit explanation is plausible but not verified (no t-SNE, no Grad-CAM comparison between architectures).
- **Fix required**: Soften the language: "One plausible explanation is that higher-capacity models learn scanner-specific features from RSNA that do not transfer to CQ500's different acquisition protocols. However, this interpretation is speculative — a feature-space analysis (e.g., t-SNE coloured by scanner) or gradient-based attribution comparison was not performed."
- **Effort**: TRIVIAL (reword 2 sentences, ~5 min)

**C6-11. CQ500 CIs overlap — domain shift inversion may not be significant**
- **Sources**: pass4 Ch6 Claim 2
- **Location**: Ch6 §6.7
- **Problem**: DenseNet CQ500 CI [0.782, 0.881] overlaps with ResNet CQ500 CI [0.800, 0.907]. The "inversion" (ResNet > DenseNet on CQ500) may not be statistically significant.
- **Fix required**: Add: "The CQ500 confidence intervals overlap substantially (DenseNet [0.782, 0.881] vs ResNet [0.800, 0.907]), so the apparent inversion — where the lower-capacity model generalises better — cannot be confirmed as statistically significant from this sample."
- **Effort**: TRIVIAL (add 1 sentence, ~5 min)

### MINOR

**C6-12. Missing DA hyperparameter sensitivity analysis**
- **Sources**: pass4 Ch6 §missing ablations
- **Location**: Ch6 §6.9
- **Problem**: No CORAL λ sweep, no DANN λ ramp comparison, no SHOT hyperparameter sensitivity. Reader cannot judge robustness of DA results to hyperparameter choice.
- **Fix required**: Add to limitations: "No hyperparameter sensitivity analysis was performed for DA methods. The CORAL λ=1.0 follows the original paper's recommendation; DANN's gradient reversal schedule follows Ganin et al. (2016). The sensitivity of DA outcomes to these choices is unexplored."
- **Effort**: TRIVIAL (add 2 sentences to limitations, ~5 min)

**C6-13. Missing learning rate / batch size / augmentation ablations**
- **Sources**: pass4 Ch6 §missing ablations
- **Location**: Ch6 methodology
- **Problem**: Only window ablation is present. No LR, batch size, augmentation, or training duration ablations.
- **Fix required**: Add to limitations or methodology: "Hyperparameter sensitivity for learning rate, batch size, and augmentation strategy was not systematically studied. The selected values (lr=1e-4, batch_size=32, standard geometric augmentation) follow common practice in medical imaging literature."
- **Effort**: TRIVIAL (add 1-2 sentences, ~5 min)

**C6-14. No justification for why these three specific architectures**
- **Sources**: pass4 Ch6 §selection bias
- **Location**: Ch6 §6.3 (architecture selection)
- **Problem**: ResNet-50, DenseNet-121, EfficientNet-B3 chosen without explicit rationale beyond popularity.
- **Fix required**: Add: "These three architectures were selected to represent distinct CNN design philosophies: residual connections (ResNet-50), dense connections with feature reuse (DenseNet-121), and compound scaling (EfficientNet-B3). All have established baselines in medical imaging literature and pre-trained ImageNet weights available in torchvision."
- **Effort**: TRIVIAL (add 2 sentences, ~5 min)

**C6-15. FL Dirichlet partitioning doesn't capture real multi-site heterogeneity**
- **Sources**: pass4 Ch6 Claim 4
- **Location**: Ch6 §6.8
- **Problem**: Dirichlet label-skew simulation ≠ real scanner/protocol/demographic heterogeneity.
- **Fix required**: Already partially acknowledged. Ensure §6.8 or Ch11 limitations contains: "The simulated non-IID partitioning captures label distribution heterogeneity but not the full spectrum of real-world heterogeneity: different CT scanners, reconstruction kernels, slice thicknesses, and patient demographics. The FL results thus demonstrate algorithmic robustness to label skew specifically."
- **Effort**: TRIVIAL (verify existing acknowledgment is explicit enough, add if not, ~5 min)

---

## Chapter 7: Ischaemic Stroke Detection

### MODERATE

**C7-1. Missing ADC thresholding baseline**
- **Sources**: pass4 Ch7 §weak baselines, pass4 §Top 5 Fixes #3
- **Location**: Ch7 §7.4 (results/comparison)
- **Problem**: ADC < 620 × 10⁻⁶ mm²/s is the clinical standard for ischaemic core identification. Without this baseline, reader cannot assess DL model's added value over what neuroradiologists do daily.
- **Fix required**: Either (a) implement the baseline (threshold ADC maps at 620, compute patient-level AUROC on same test set — this is trivial code: `(adc < 620).any()` per patient), or (b) add discussion: "A natural baseline — binary thresholding of ADC maps at 620 × 10⁻⁶ mm²/s — was not evaluated. This standard clinical approach identifies diffusion-restricted tissue and would contextualise the DL model's added value. Its omission is a limitation."
- **Effort**: SMALL for option (b) (~10 min) / MEDIUM for option (a) (need ISLES data access, ~2 hours)

**C7-2. Wide CI (0.632-0.949) makes claims very weak**
- **Sources**: pass4 Ch7 Claim 1
- **Location**: Ch7 §7.4, Ch11 §11.7
- **Problem**: CI spans 0.317 — lower bound (0.632) is near chance for a binary task. The thesis frames this as "feasibility demonstration" which is appropriate, but ensure no stronger claims leak in elsewhere.
- **Fix required**: Verify that Ch11 contributions and abstract do NOT claim "high performance" or "accurate detection" for ischaemic stroke. Use: "feasibility-level performance (AUROC 0.811 [0.632, 0.949], n=38 test patients)" whenever referencing this result outside Ch7.
- **Effort**: TRIVIAL (search for any overclaims, ~10 min)

**C7-3. Single architecture — no comparison for ischaemic task**
- **Sources**: pass4 Ch7 §selection bias
- **Location**: Ch7 §7.2 (methodology)
- **Problem**: Only DenseNet-121 tested. Justified as "best from Ch6" but ICH and ischaemic stroke have different imaging signatures.
- **Fix required**: Add: "Only DenseNet-121 was evaluated for ischaemic detection, selected as the best-performing architecture from Chapter 6. However, haemorrhagic and ischaemic lesions present different imaging signatures (hyperdense vs diffusion-restricted), so architecture transfer is not guaranteed optimal. Multi-architecture comparison remains future work."
- **Effort**: TRIVIAL (add 2 sentences, ~5 min)

### MINOR

**C7-4. Classification vs segmentation choice not explicitly justified**
- **Sources**: pass4 Ch7 Claim 3
- **Location**: Ch7 §7.1 or §7.2
- **Problem**: Why classification rather than segmentation? The decision support system might need lesion volume (for ASPECTS), which requires segmentation.
- **Fix required**: Add: "Binary classification (presence/absence) was chosen over segmentation because the decision support engines (Chapter 8) require only a lesion-detected probability, not a voxel-level mask. Volumetric assessment (e.g., for ASPECTS estimation) would require segmentation and remains future work."
- **Effort**: TRIVIAL (add 2 sentences, ~5 min)

**C7-5. DWI/ADC/product 3-channel input — limited justification for product channel**
- **Sources**: pass4 Ch7 viva Q4
- **Location**: Ch7 §7.2 (preprocessing)
- **Problem**: The product channel (DWI × ADC) lacks clear clinical or physical rationale.
- **Fix required**: Add: "The third channel (element-wise product of DWI and ADC) was included empirically as an additional contrast signal; no prior work specifically validates this combination. Ablation of input channels was not performed."
- **Effort**: TRIVIAL (add 1 sentence, ~5 min)

**C7-6. Grad-CAM IoU 0.027 interpretation**
- **Sources**: pass4 Ch7 Claim 4
- **Location**: Ch7 §7.4 (Grad-CAM results)
- **Problem**: IoU 0.027 is effectively no overlap. The 2.4× ratio is more meaningful but not standard.
- **Fix required**: Ensure existing text doesn't overinterpret: "The IoU of 0.027 indicates minimal spatial overlap between Grad-CAM activations and ground-truth lesion masks — expected for a classification model not trained with spatial objectives. The 2.4× inside/outside activation ratio indicates preferential attention to lesion regions in a statistical sense, not precise localisation."
- **Effort**: TRIVIAL (verify/strengthen existing caveat, ~5 min)

---

## Chapter 8: Clinical Decision Support Engines

### MODERATE

**C8-1. Bridging therapy never recommended — known design limitation**
- **Sources**: pass4 Ch8 §bridging artefact, pass5 nice-to-have #2
- **Location**: Ch8 §8.2 (standard engine), Ch11 §11.5 (limitations)
- **Problem**: tPA + EVT (bridging therapy) is standard of care for LVO patients, but the engine never recommends it due to compounding SICH risk penalties. This undermines utility for the highest-acuity patients.
- **Fix required**: (a) In Ch8, ensure the existing acknowledgment is prominent (not buried in a paragraph): "Bridging therapy limitation: The current expected utility formulation compounds SICH risk from tPA into the EVT assessment, resulting in bridging therapy never being recommended. In clinical practice, bridging is standard of care for LVO patients within the tPA window." (b) In Ch11 §11.5, list as a named limitation with impact: "Approximately X% of acute stroke patients presenting within the tPA window with confirmed LVO would receive bridging therapy in practice — these patients receive suboptimal recommendations from the current system."
- **Effort**: SMALL (ensure prominent acknowledgment + add Ch11 limitation entry, ~20 min)

**C8-2. Synthetic case circularity**
- **Deduplicated into CC-7** (see Cross-Cutting). Listed here for chapter reference.

**C8-3. Triage specificity 0.47 (n=35) — very limited sample**
- **Sources**: pass4 Ch8 Claim 4, pass5 nice-to-have #5
- **Location**: Ch8 Table 8.11, Ch11 limitations
- **Problem**: Low specificity means over-triage; n=35 means the estimate is unreliable. CIs on specificity with n=35 would be very wide.
- **Fix required**: Add: "The triage-to-engine agreement specificity of 0.47 (n=35 paired cases) has a 95% Wilson CI of approximately [0.30, 0.65], too wide for reliable conclusions about over-triage rates. The low specificity (favouring sensitivity over specificity) is a deliberate conservative design choice — in acute stroke, missed cases have higher cost than unnecessary escalation."
- **Effort**: SMALL (compute Wilson CI, add 2 sentences, ~10 min)

**C8-4. LVO probability threshold 0.6 — no published evidence**
- **Sources**: pass4 Ch8 §transition points
- **Location**: Ch8 sensitivity analysis discussion
- **Problem**: The 0.6 threshold for LVO probability is a design choice, not evidence-based. Reader needs to know this.
- **Fix required**: Add: "The LVO probability threshold of 0.6 is a system design parameter, not derived from published evidence. No published ROC analysis establishes an optimal operating point for LVO probability in treatment decisions. Sensitivity analysis (Figure 8.X) demonstrates system behaviour across the full [0, 1] range."
- **Effort**: TRIVIAL (add 2 sentences, ~5 min)

**C8-5. Commercial system comparison (Table 8.12) potentially misleading**
- **Sources**: pass4 Ch8 §comparison
- **Location**: Ch8 Table 8.12
- **Problem**: Brainomix/Viz.ai have regulatory approval and prospective validation on thousands of patients. This system has synthetic-case validation only. Feature comparison without acknowledging this asymmetry is misleading.
- **Fix required**: Add a table footnote or preceding sentence: "This comparison addresses feature coverage only. Commercial systems listed have regulatory approval (CE mark, FDA clearance) and prospective clinical validation, which this research prototype has not undergone."
- **Effort**: TRIVIAL (add 1 sentence or footnote, ~5 min)

**C8-6. Offline PWA tested only architecturally, not on physical devices**
- **Sources**: pass4 Ch8 Claim 5, pass5 nice-to-have #4
- **Location**: Ch8 §8.2.10 / §8.7
- **Problem**: 23 integration tests verify code paths but not real-world offline behaviour (partial sync, stale parameters, conflict resolution).
- **Fix required**: Ensure the limitation is clearly stated (it already is per pass4): "Physical device testing under actual connectivity constraints (e.g., simulated 2G networks, airplane mode cycling, multi-device concurrent offline use) has not been performed." If this sentence already exists, no change needed — just verify it's in Ch11 limitations too.
- **Effort**: TRIVIAL (verify existing caveat is in both Ch8 and Ch11, ~5 min)

### MINOR

**C8-7. Python-JavaScript parity at 0.001 tolerance — boundary cases**
- **Sources**: pass4 Ch8 viva Q8
- **Location**: Ch8 §8.2.10 (parity testing)
- **Problem**: Clinical decisions depend on thresholds (e.g., CHA₂DS₂-VASc ≥ 2). A 0.001 floating-point difference at a boundary could flip a recommendation.
- **Fix required**: Add: "Boundary-case testing (values within 0.001 of a clinical threshold) was not specifically isolated. In practice, all tested scoring functions produce integer outputs (CHA₂DS₂-VASc, ABCD²), where floating-point tolerance is not a concern. Continuous scores (benefit calculations) do not have hard thresholds in the offline implementation."
- **Effort**: TRIVIAL (add 2 sentences, ~5 min)

**C8-8. ML risk screening — no comparison with validated clinical scores**
- **Sources**: pass4 Ch8 §ML risk screening
- **Location**: Ch8 §8.5 (screening engine), Table 8.5
- **Problem**: Five ML models compared to each other but not to validated clinical scores (PLAN, iScore, ASTRAL) on same test set. Different tasks arguably, but gap is notable.
- **Fix required**: Add: "The ML screening models were evaluated on the Kaggle stroke prediction dataset for risk stratification. Comparison with validated clinical prognostic scores (PLAN, iScore, ASTRAL) was not performed — these scores are designed for post-event outcome prediction rather than pre-event screening, making direct comparison methodologically inappropriate. Nevertheless, future work could benchmark both approaches on a common cohort."
- **Effort**: TRIVIAL (add 2 sentences, ~5 min)

**C8-9. Benefit-decay continuous approximation vs step-function reality**
- **Sources**: pass4 Ch8 viva Q7
- **Location**: Ch8 §8.4 (equations 8.1-8.5)
- **Problem**: Real clinical benefit has discontinuities (complete vs partial recanalization). Continuous decay is an approximation.
- **Fix required**: Add: "The benefit-decay functions (exponential for tPA, linear for EVT) approximate meta-analytic averages across patient populations. Individual patient outcomes are discrete (recanalization success/failure) rather than continuous; the smooth functions represent expected benefit over the population."
- **Effort**: TRIVIAL (add 2 sentences, ~5 min)

---

## Chapter 9: Telestroke Platform

### MODERATE

**C9-1. WebSocket conflict resolution for concurrent sessions not addressed**
- **Sources**: pass5 nice-to-have #3
- **Location**: Ch9 §9.3 or §9.4 (WebSocket architecture)
- **Problem**: What happens when a hub clinician has two spoke cases with conflicting priority updates simultaneously? No conflict resolution protocol described.
- **Fix required**: Add brief acknowledgment: "The current WebSocket architecture does not implement conflict resolution for concurrent session updates. In a multi-user hub scenario, last-write-wins semantics apply. Operational locking or CRDT-based conflict resolution would be required for production deployment with multiple concurrent hub clinicians."
- **Effort**: TRIVIAL (add 2-3 sentences, ~5 min)

### MINOR

**C9-2. No load testing or scalability assessment**
- **Sources**: pass5 Ch9 review
- **Location**: Ch9
- **Problem**: Platform described without evidence of how many concurrent sessions it can handle.
- **Fix required**: Either add: "Load testing was not performed. The WebSocket architecture (asyncio-based) theoretically supports hundreds of concurrent connections, but empirical limits depend on message frequency and server resources — unexplored in this work." Or if this is already covered, verify.
- **Effort**: TRIVIAL (add 1-2 sentences, ~5 min)

---

## Chapter 10: System Architecture

### MODERATE

**C10-1. Lighthouse audit would strengthen PWA claims**
- **Sources**: pass5 nice-to-have #4
- **Location**: Ch10 (PWA section) or appendix
- **Problem**: PWA capabilities claimed but no Lighthouse score reported. This is standard evidence for PWA quality.
- **Fix required**: Either (a) run `lighthouse` on the deployed/local app, include the score (Performance, Accessibility, Best Practices, PWA badge), or (b) acknowledge: "A formal Lighthouse audit was not performed. The PWA implementation includes manifest.json, service worker with offline caching, and responsive design, but has not been benchmarked against Google's PWA criteria."
- **Effort**: SMALL for option (a) (~30 min including screenshot) / TRIVIAL for option (b) (~5 min)

### MINOR

**C10-2. 19,200 LOC / 2,019 tests — impressive but needs context**
- **Sources**: pass5 Ch10 review
- **Location**: Ch10 §10.2 (testing section)
- **Problem**: Raw numbers don't convey quality without context (what's covered, what's not).
- **Fix required**: Ensure the existing testing section mentions: coverage % (90%), which modules have lowest coverage, and whether tests are unit/integration/e2e. If already present, no change needed.
- **Effort**: TRIVIAL (verify existing content, ~5 min)

---

## Chapter 11: Conclusion

### MAJOR

**C11-1. Contribution 8 (DP-SGD) text may be stale**
- **Sources**: pass1 §Contribution 8
- **Location**: Ch11 §11.7, Contribution 8
- **Problem**: If Contribution 8's text still references DP as "in progress" or uses old framing inconsistent with the actual Ch6 §6.10 results, it needs updating.
- **Fix required**: Verify Contribution 8 text in §11.7 accurately describes the completed work: three noise levels (σ=0.5/1.0/2.0), ~20 pp cost dominated by BN→GN, formal ε reporting (once CC-3 is fixed). Remove any "future work" or "planned" language if present.
- **Effort**: TRIVIAL (verify and update if needed, ~10 min)

### MODERATE

**C11-2. Limitations section should explicitly name the top issues raised here**
- **Sources**: pass5 verdict
- **Location**: Ch11 §11.5
- **Problem**: The limitations section should contain explicit entries for: single-run DA, no formal ε reported, synthetic evaluation circularity, no SA patient data, bridging therapy artefact. Some may already be there — verify completeness.
- **Fix required**: Cross-check §11.5 subsections against this consolidated list. Ensure each MAJOR cross-cutting issue (CC-1 through CC-8) is represented in the limitations section. Add any missing ones.
- **Effort**: SMALL (read §11.5, add any missing limitations, ~20 min)

### MINOR

**C11-3. Future work should prioritise the must-fix items that couldn't be addressed**
- **Sources**: pass5 verdict
- **Location**: Ch11 §11.9
- **Problem**: If items like "three-seed DA repeat" or "GN-without-noise control" are left undone, they should appear in future work with specific framing.
- **Fix required**: Verify §11.9 includes: multi-seed DA with CIs, GN ablation for DP attribution, ADC thresholding baseline, clinician-authored test cases, physical PWA device testing. Add any missing.
- **Effort**: TRIVIAL (verify and add bullet points if missing, ~10 min)

---

## WORK PLAN

### Phase 1: BLOCKING and MAJOR issues (do first, in dependency order)

These issues could fail a thesis examination or draw major corrections requests. Fix all before any other work.

| # | Issue | Depends on | Effort |
|---|-------|-----------|--------|
| 1 | CC-4: Fix contribution count (9 vs 10) | — | TRIVIAL |
| 2 | CC-3: Add formal ε, δ for DP-SGD | — | SMALL |
| 3 | CC-1: Add CIs to DA results + downgrade claims | — | SMALL |
| 4 | CC-2: Replace "statistically indistinguishable" language | — | SMALL |
| 5 | CC-5: Acknowledge RQ3 partial answer | CC-1, CC-3 | SMALL |
| 6 | CC-6: Clarify DA hyperparameter selection protocol | — | TRIVIAL |
| 7 | C11-1: Update Contribution 8 text if stale | CC-3 | TRIVIAL |
| 8 | FM-1: Update abstract contribution count | CC-4 | TRIVIAL |

**Estimated total Phase 1**: ~2 hours

### Phase 2: MODERATE issues grouped by chapter (do second)

Work chapter-by-chapter to maintain flow. Within each chapter, work top-to-bottom.

#### Cross-cutting (apply while editing relevant chapters)
| # | Issue | Effort |
|---|-------|--------|
| 9 | CC-7: Synthetic evaluation circularity caveat | SMALL |
| 10 | CC-8: External validity qualifier (no SA data) | SMALL |
| 11 | CC-9: Equity/subgroup gap in limitations | TRIVIAL |
| 12 | CC-10: Reproducibility table/appendix | SMALL |
| 13 | CC-12: SE contribution framing | TRIVIAL |

#### Chapter 1
| # | Issue | Effort |
|---|-------|--------|
| 14 | C1-1: RQ5 compound question acknowledgment | SMALL |
| 15 | C1-2: Nine contributions framing sentence | TRIVIAL |

#### Chapter 2
| # | Issue | Effort |
|---|-------|--------|
| 16 | C2-1: Bridge paragraph (clinical → ML thresholds) | SMALL |

#### Chapter 3
| # | Issue | Effort |
|---|-------|--------|
| 17 | C3-1: MRI section cleanup | SMALL |

#### Chapter 6
| # | Issue | Effort |
|---|-------|--------|
| 18 | C6-4: GN-without-noise soften language (option b) | TRIVIAL |
| 19 | C6-5: ViT baseline limitation noted | TRIVIAL |
| 20 | C6-6: Slice-level vs study-level comparison caveat | SMALL |
| 21 | C6-8: Multiple comparisons caveat | TRIVIAL |
| 22 | C6-9: Window ablation macro-only note | TRIVIAL |
| 23 | C6-10: Scanner-overfit explanation softened | TRIVIAL |
| 24 | C6-11: CQ500 CI overlap noted | TRIVIAL |

#### Chapter 7
| # | Issue | Effort |
|---|-------|--------|
| 25 | C7-1: ADC thresholding baseline (option b text) | SMALL |
| 26 | C7-2: Verify no overclaims on 0.811 result | TRIVIAL |
| 27 | C7-3: Single architecture justification | TRIVIAL |

#### Chapter 8
| # | Issue | Effort |
|---|-------|--------|
| 28 | C8-1: Bridging therapy limitation prominence | SMALL |
| 29 | C8-3: Triage n=35 CI and caveat | SMALL |
| 30 | C8-4: LVO 0.6 threshold acknowledged as design choice | TRIVIAL |
| 31 | C8-5: Commercial comparison footnote | TRIVIAL |
| 32 | C8-6: PWA physical testing limitation in Ch11 too | TRIVIAL |

#### Chapter 9
| # | Issue | Effort |
|---|-------|--------|
| 33 | C9-1: WebSocket conflict resolution caveat | TRIVIAL |

#### Chapter 10
| # | Issue | Effort |
|---|-------|--------|
| 34 | C10-1: Lighthouse audit or acknowledgment | TRIVIAL-SMALL |

#### Chapter 11
| # | Issue | Effort |
|---|-------|--------|
| 35 | C11-2: Verify limitations section completeness | SMALL |
| 36 | C11-3: Verify future work covers unaddressed items | TRIVIAL |

**Estimated total Phase 2**: ~4-5 hours

### Phase 3: MINOR polish pass (do last)

Quick one-line fixes, additional caveats, and minor wording improvements. Can be done in a single pass through the thesis.

| # | Issue | Effort |
|---|-------|--------|
| 37 | C1-3: Remove any stale "DP not completed" text | TRIVIAL |
| 38 | C2-2: MONAI subsection relocate/condense | SMALL |
| 39 | C6-12: DA hyperparameter sensitivity limitation | TRIVIAL |
| 40 | C6-13: LR/batch/augmentation ablation limitation | TRIVIAL |
| 41 | C6-14: Architecture selection justification | TRIVIAL |
| 42 | C6-15: FL Dirichlet partitioning caveat | TRIVIAL |
| 43 | C7-4: Classification vs segmentation justification | TRIVIAL |
| 44 | C7-5: Product channel justification | TRIVIAL |
| 45 | C7-6: Grad-CAM IoU interpretation | TRIVIAL |
| 46 | C8-7: Parity boundary-case clarification | TRIVIAL |
| 47 | C8-8: ML screening vs clinical scores note | TRIVIAL |
| 48 | C8-9: Continuous decay approximation note | TRIVIAL |
| 49 | C9-2: Load testing limitation | TRIVIAL |
| 50 | C10-2: Testing context verification | TRIVIAL |
| 51 | FM-2: Reference completeness check | SMALL |
| 52 | CC-11: Literature gaps (2024-2025 papers) | MEDIUM |

**Estimated total Phase 3**: ~3-4 hours (dominated by CC-11 literature search)

---

## Summary

| Severity | Count |
|----------|-------|
| MAJOR | 8 (deduplicated) |
| MODERATE | 22 |
| MINOR | 16 |
| **Total** | **46 unique issues** |

| Effort | Count |
|--------|-------|
| TRIVIAL (< 5 min) | 25 |
| SMALL (< 30 min) | 17 |
| MEDIUM (hours) | 3 |
| LARGE (day+) | 0 |
| EXPERIMENT | 1 (optional GN ablation) |

**Total estimated time (all fixes)**: ~9-11 hours of focused work, executable in 2-3 sessions.

**Critical path**: Phase 1 (MAJOR fixes) can be completed in a single ~2 hour session. This alone addresses all "must-fix" items from the examiner verdict.
