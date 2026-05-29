# Reviewer 2 — UNSURE 2026

**Paper**: "Uncertainty Quantification for Intracranial Haemorrhage Detection: Decomposition, Selective Prediction, and Clinical Routing"
**Authors**: Kruger and Ngxande

---

## Summary

The paper presents an uncertainty quantification framework for ICH detection using a dual-head DenseNet-121 that produces both classification logits and per-class learned variance (aleatoric uncertainty), combined with MC Dropout (T=20) for epistemic uncertainty. On the RSNA 2019 test set (114,503 slices), the dual-head model achieves 0.9753 AUROC (within 0.3 pp of the standard model), decomposes total predictive variance into aleatoric (99.4%) and epistemic (<1%) components, and demonstrates that incorrect predictions carry 6.2× higher uncertainty than correct ones. This discrimination enables selective prediction: abstaining on the 20% most uncertain cases raises accuracy from 94.8% to 99.1%. The paper also reports post-hoc temperature scaling (ECE 0.042 → 0.018), Mondrian conformal prediction with ≥95.2% class-conditional coverage, and proposes a three-tier clinical routing framework. All evaluation is in-distribution (RSNA test set drawn from the same sites as training).

---

## Strengths

- **The "no accuracy penalty" result (§5.1) is cleanly demonstrated.** The dual-head architecture achieves 0.9753 vs. the standard model's 0.975 — a negligible difference. This directly addresses the practical concern that adding uncertainty estimation might degrade classification performance, and the per-subtype breakdown (Table 1) makes this convincing.

- **The uncertainty decomposition (§5.2) yields a genuinely useful insight.** The 99.4% aleatoric dominance finding has direct implications for resource allocation: investing in larger models or deeper ensembles will not reduce uncertainty on the hardest cases, because the ambiguity is in the data itself. The subtype-level analysis (Table 2) adds clinical texture — subarachnoid and subdural being highest-uncertainty aligns with known radiology difficulty patterns.

- **The selective prediction evaluation (§5.4) is thorough and well-presented.** The monotonicity of the coverage-accuracy curve is an empirical validation of uncertainty quality, and the paper correctly notes this is not guaranteed by the training objective. The three operating points (90/80/70% coverage) with sensitivity values give clinically interpretable anchors. The observation that false negatives concentrate in the abstained set (0.3% missed at 80% coverage vs. 3.1% at full) is the paper's most clinically important finding.

- **Honest scope-setting.** The paper explicitly states all evaluation is in-distribution, identifies domain shift as the primary threat to deployment, and notes that slice-level uncertainty may not directly translate to study-level clinical decisions (§6.3). This self-awareness is appropriate for a workshop paper establishing feasibility.

- **The variance head initialisation detail (§4.2) is a useful practical contribution.** Initialising log-variance to 0 (variance = 1) so that early training proceeds as standard cross-entropy before the variance head learns is a non-obvious design choice that aids reproducibility.

---

## Weaknesses

### W1. The 99.4% aleatoric dominance is a property of the method, not necessarily the data

- **Evidence**: §5.2: "aleatoric uncertainty accounts for 99.4% of total predictive variance." §6.1: "residual prediction ambiguity is primarily intrinsic to haemorrhage appearance." §6.2: "Given our finding that epistemic uncertainty is negligible (<10% of total), the marginal benefit of better epistemic estimation does not justify the 5× cost."
- **Why it matters**: MC Dropout with p=0.2 on a well-trained model is known to produce very low epistemic variance — Gal and Ghahramani [4] and others have shown that dropout rate, network width, and training set size all modulate the epistemic estimate. The paper trains on 13,256 patients (large dataset) with p=0.2 (moderate dropout). Under these conditions, near-zero epistemic uncertainty is expected regardless of whether the data is truly well-specified. Deep ensembles [11] — which the paper acknowledges (§6.2) — would likely reveal a much larger epistemic component. The paper's conclusion that "ambiguity is intrinsic to haemorrhage appearance" (abstract) conflates "our method produces low epistemic estimates" with "epistemic uncertainty is genuinely low."
- **Fix**: Qualify the 99.4% finding: "Under our MC Dropout formulation with p=0.2, aleatoric uncertainty accounts for 99.4% of estimated total variance. Deep ensembles would likely reveal a larger epistemic component [11]; our result should be interpreted as specific to this estimation method rather than an absolute decomposition." The conclusion should say "under this formulation" rather than stating it as a property of ICH detection generally.
- **Severity**: MAJOR. This is the paper's second-listed contribution. If the decomposition ratio is method-dependent (which it almost certainly is), the clinical implications drawn from it (§6.1: "additional training data will not substantially reduce uncertainty") are overstated.

### W2. All evaluation is in-distribution — the clinical routing framework has no evidence of cross-site validity

- **Evidence**: §6.3 acknowledges this: "Under domain shift... uncertainty estimates may be miscalibrated." §5.6 proposes routing tiers derived from RSNA test statistics. Table 4 maps 80%/15%/5% coverage to clinical actions.
- **Why it matters**: The UNSURE workshop specifically focuses on "Safe Utilization" — i.e., whether UQ methods can be trusted in deployment. The paper demonstrates that uncertainty works well in-distribution, but every deployment will involve some domain shift (different scanner, different population). Ovadia et al. [14] showed uncertainty increases under shift, but potentially not enough to trigger abstention. The routing framework (the paper's contribution 4) is therefore unvalidated precisely in the scenario where it would be needed most. A single cross-site experiment (e.g., evaluating on CQ500) would dramatically strengthen the paper.
- **Fix**: Either (a) add a cross-site evaluation showing whether the routing tiers remain safe under shift (CQ500 is publicly available), or (b) explicitly downgrade the routing framework from a "contribution" to a "proposed application" that requires external validation. Currently it's listed as contribution 4 with the same weight as the validated in-distribution results.
- **Severity**: MAJOR. For a venue called "Uncertainty for Safe Utilization," demonstrating safety only in-distribution is a significant gap. The routing framework is the paper's clinical hook, and it has no evidence of generalisability.

### W3. The 6.2× discrimination ratio has no comparison to simpler baselines

- **Evidence**: §5.3: "Incorrect predictions exhibit 6.2× higher total uncertainty." This is presented as evidence that "the model knows when it does not know."
- **Why it matters**: What discrimination ratio would a simpler uncertainty proxy achieve? For binary classification, the distance from the decision boundary (|p - 0.5|) is a free uncertainty estimate requiring no variance head and no MC Dropout. Similarly, the raw sigmoid entropy (-p log p - (1-p) log(1-p)) provides uncertainty without any architectural modification. If these baselines also achieve ~6× discrimination, the dual-head + MC Dropout architecture adds complexity without proportional benefit. If they achieve ~2-3×, the 6.2× is genuinely impressive. Without the comparison, the reader cannot assess whether the proposed framework's discrimination power justifies its added complexity.
- **Fix**: Add one row to Table 3 (or a sentence) reporting the discrimination ratio for sigmoid entropy or |p - 0.5| as a baseline uncertainty measure. This requires no additional training — just compute the ratio on existing predictions.
- **Severity**: MODERATE. The architecture has other benefits (decomposition, calibrated variance), so even if the baseline discriminates comparably, the paper retains value. But the discrimination ratio is presented as a key result, and its strength is uncontextualised.

### W4. Selective prediction evaluation uses the same threshold for all subtypes despite severe class imbalance

- **Evidence**: §3.4: "the model abstains on inputs where Var_total(x) > τ." §5.4: coverage computed globally. Table 1: prevalence ranges from 2.8% (epidural) to 29.5% (any ICH).
- **Why it matters**: A global uncertainty threshold will preferentially abstain on rare subtypes (which have higher uncertainty, per Table 2). At 80% coverage, the system might be abstaining on 50%+ of epidural cases while retaining 85%+ of "any ICH" cases. This means the 99.1% accuracy figure is heavily weighted toward common, easy subtypes. For clinical deployment, the per-subtype coverage and per-subtype accuracy at the 80% operating point matter more than the global aggregate. The Mondrian conformal prediction (§5.5) provides per-class guarantees, but selective prediction does not.
- **Fix**: Report per-subtype coverage at the 80% global threshold. If epidural coverage drops below 50%, discuss whether a per-class threshold (analogous to Mondrian) would be more appropriate for clinical deployment.
- **Severity**: MODERATE. The global results are still valid as presented, but the clinical utility claim (Table 4: "80% auto-triage with 99.1% accuracy") may not hold uniformly across subtypes, which matters for patient safety.

### W5. Temperature scaling optimised and evaluated on overlapping data

- **Evidence**: §5.5: "temperature scaling (T = 1.35 optimised on a held-out calibration set of 1,000 patients)." The calibration set is "held out from the training/test split." Post-calibration ECE = 0.018 is reported.
- **Why it matters**: If the calibration set is held out from training AND test, then ECE should be evaluated on the test set (which hasn't seen T). But if ECE is evaluated on the calibration set itself (the 1,000 patients used to fit T), the 0.018 is optimistic. The text is ambiguous about where ECE is computed after calibration. Also: holding out 1,000 patients from 18,938 total patients for calibration (5.3%) leaves the question of whether the test set performance (0.9753 AUROC) was computed with or without these 1,000 patients included. The data flow is underspecified.
- **Fix**: Clarify: "We hold out 1,000 patients from the training set for calibration. Temperature T=1.35 is fitted by minimising NLL on the calibration set. Post-calibration ECE (0.018) is reported on the test set (2,841 patients), which was not used for fitting T." One sentence resolves the ambiguity.
- **Severity**: MINOR. The ECE improvement from 0.042 to 0.018 is large enough that it's unlikely to be entirely from overfitting T to 1,000 points. But the methodology should be unambiguous.

### W6. Clinical routing framework (§5.6) conflates selective prediction with triage priority

- **Evidence**: Table 4: "Low uncertainty → Auto-triage (proceed)"; "High uncertainty → Escalate to specialist."
- **Why it matters**: High uncertainty does not mean high clinical urgency. A case could be high-uncertainty because it's a borderline-positive subtle subarachnoid (urgent, needs escalation) OR because it's an ambiguous negative that might be a small old calcification (not urgent, radiologist review sufficient). The routing framework maps uncertainty magnitude directly to clinical action without considering the predicted class or the nature of the ambiguity. A true triage system would consider both the prediction AND the uncertainty: a confident positive is urgent, a confident negative is safe, an uncertain positive needs rapid specialist review, an uncertain negative needs standard radiologist review. The paper's three-tier framework collapses this 2×2 into a single axis.
- **Fix**: Acknowledge that uncertainty alone is insufficient for triage: "The routing framework uses uncertainty magnitude as a proxy for review priority. A production system would additionally condition on the predicted class, routing uncertain positives for rapid specialist review and uncertain negatives for standard radiologist confirmation."
- **Severity**: MINOR. The routing framework is clearly labelled as a proposal (not validated), and §6.3 notes prospective evaluation is required. But the 2×2 issue is a conceptual gap that a reviewer at UNSURE (which focuses on clinical safety) would likely notice.

---

## Questions for Authors

1. **Dropout rate sensitivity**: You use p=0.2 for MC Dropout. How sensitive is the epistemic estimate to this choice? At p=0.5, the variance across passes would increase mechanically. Did you evaluate whether the 99.4%/0.6% split changes at higher dropout rates?

2. **Variance head convergence**: The variance head is initialised to output log-variance = 0. How many epochs does it take to converge? If the variance head hasn't fully converged at epoch 5, the learned aleatoric estimates may be under-estimated, which would artificially inflate the aleatoric proportion.

3. **Decomposition additivity**: §3.3 notes "the total is not exactly their sum" due to covariance between learned variance and dropout-induced variation. How large is this discrepancy? If total = 0.1174 but aleatoric + epistemic = 0.1167 + 0.0105 = 0.1272, the 8% discrepancy suggests non-trivial interaction. Does this affect the 99.4% claim?

4. **Selective prediction threshold selection**: At 80% coverage, what is the actual τ value? Is it stable across random subsets of the test set (bootstrap confidence interval on the coverage-accuracy curve)?

5. **MC Dropout T=20 convergence**: How was T=20 selected? Did you evaluate whether the epistemic estimate has converged at this number of passes (e.g., by plotting variance of the variance estimate as a function of T)?

6. **Conformal prediction set sizes**: Mean prediction set size is 1.12. What fraction of predictions have empty prediction sets (no class above threshold) vs. sets with 2+ classes? Empty sets are clinically problematic (no guidance), while large sets are uninformative.

7. **Computational overhead**: You state "negligible additional computational cost" for the variance head. Quantify: what is the wall-clock inference time for one slice with vs. without the 20 MC Dropout passes? The variance head is indeed cheap, but 20 forward passes are 20× inference cost.

---

## Minor Issues

1. **Abstract**: "114,503 slices" is the test set size, but could be misread as the training set. Add "test set" explicitly: "On the RSNA 2019 test set (114,503 slices from 2,841 patients)."

2. **§3.1**: "1024-dimensional pooled features" — this is specific to DenseNet-121's final feature map after global average pooling. State explicitly that GAP is applied, since DenseNet-121's final layer before the classifier outputs 1024 channels × 7×7 spatial.

3. **§3.3, Equation 3**: The decomposition uses the law of total variance, but the aleatoric term is E_t[σ²(x)] (expectation of learned variance across MC passes). This conflates two sources: the learned variance changes across MC passes because different dropout masks produce different variance head outputs. Strictly, "aleatoric" should be a fixed property of the input. Clarify whether you use a single forward pass for aleatoric (fixed dropout mask or no dropout) or average across T passes.

4. **Table 2**: "Total is empirical predictive variance; not a simple sum due to covariance." The footnote is important but easy to miss. Consider noting the discrepancy magnitude.

5. **§5.3**: "The epistemic ratio (8.0×) is higher than the aleatoric ratio (6.2×)" — this is an interesting finding but not discussed further. If epistemic uncertainty is more discriminative of errors, shouldn't it be weighted more heavily in the selective prediction threshold, despite being smaller in absolute magnitude?

6. **§5.5**: "Non-conformity scores are computed as 1 − p̂_c(x) on calibrated sigmoid outputs." For multi-label classification, are prediction sets computed independently per class? If so, the 1.12 mean set size is across all 6 classes, meaning on average each slice gets ~1 positive class predicted. This seems low given 29.5% any-ICH prevalence and multi-label structure.

7. **Figure 1**: Panel (a) shows predicted probability vs. aleatoric uncertainty. The U-shaped lower envelope (high uncertainty near p=0.5) is expected — this is primarily a property of the sigmoid function's entropy, not the learned variance. A more informative visualisation would plot learned variance vs. epistemic variance, colour-coded by correctness.

8. **Figure 2**: The x-axis label says "Coverage (fraction retained)" but starts at 0.6 rather than 0. Starting at 0 (or at least 0.5) would show whether the monotonicity holds at very low coverage, which is where the routing framework's "5% escalate" tier operates.

9. **Figure 3**: The reliability diagram shows multiple curves (random forest, logistic regression, etc.) that are not mentioned in the text. Are these from the same model with different calibration methods? Label them in the text or remove.

10. **§6.2**: "TTA and MC Dropout produce similar epistemic estimates for this task." This claim has no supporting data (no table, no figure). Either substantiate with numbers or remove.

11. **References**: [2] El-Yaniv and Wiener (2010) is cited in §2.3 for selective classification but not in §3.4 where selective prediction is actually defined. Add the citation where the method is introduced.

12. **Page count**: 12 pages including references. UNSURE 2026 format should be verified — prior UNSURE editions typically allowed 8-10 pages LNCS. Check page limit compliance.

---

## Recommendation

**Accept.**

**Reasoning**: The paper presents a well-executed uncertainty quantification study for ICH detection that is squarely within UNSURE's scope. The four main experimental contributions — no-accuracy-penalty dual-head architecture, uncertainty decomposition, error discrimination enabling selective prediction, and calibration/conformal coverage — are all cleanly demonstrated with appropriate metrics. The selective prediction result (94.8% → 99.1% at 80% coverage, with false negatives concentrating in the abstained set) is the strongest clinical contribution and directly addresses the workshop's theme of safe utilization.

The two major weaknesses (method-dependent decomposition presented as data-intrinsic, and lack of cross-site evaluation for the routing framework) are real but acceptable for a workshop paper establishing in-distribution feasibility. The paper is honest about both limitations. The missing baseline comparison for discrimination ratio (W3) is a gap that could be filled in a camera-ready revision without new experiments.

For UNSURE specifically — which values principled UQ methodology, clinical safety framing, and honest limitation acknowledgement — this paper is a good fit. The selective prediction analysis and the false-negative concentration finding are directly relevant to the workshop's interest in when and how AI systems should defer to humans. The aleatoric dominance finding, while needing stronger qualification, is a conversation-starter for the workshop audience.

**Calibrated for**: UNSURE workshop (MICCAI satellite, UQ-focused, values clinical safety and methodological rigour). The paper would benefit from a cross-site experiment for a full conference venue, but the in-distribution analysis is sufficient for a workshop contribution.

---

## Confidence

**4/5.**

I am familiar with MC Dropout, learned variance heads, selective classification, conformal prediction, and their applications in medical imaging. The methodological assessment is high-confidence. I am slightly less certain about the UNSURE 2026 acceptance threshold specifically (the workshop has varied in selectivity across years), but the paper's topic is a natural fit for the venue. The weakness regarding aleatoric dominance being method-dependent is a well-established point in the UQ literature that I am confident about.
