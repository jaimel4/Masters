# Reviewer 2 — SACAIR 2026

**Paper**: "Comparing Unsupervised Domain Adaptation Methods for Cross-Site Intracranial Haemorrhage Detection"
**Authors**: Kruger and Ngxande

---

## Summary

The paper presents a head-to-head comparison of five unsupervised domain adaptation methods (Deep CORAL, DANN, SHOT, TENT, CoTTA) for transferring a DenseNet-121 ICH detector trained on RSNA 2019 (US, 752K slices) to CQ500 (India, 322 studies). It finds that only CORAL improves over the unadapted baseline (+1.0 pp, 0.832→0.842, not statistically significant), DANN causes negative transfer, SHOT degrades substantially, and test-time methods (TENT, CoTTA) produce no measurable change. A supervised fine-tuning comparison shows that >100 labelled target studies are needed to match the zero-label CORAL result. The paper characterises the domain shift as feature-level (proxy A-distance 1.90) rather than intensity-level (JSD 0.010), and argues this explains why methods operating on BN statistics (TENT) or semantic invariance (DANN) fail while second-order feature alignment (CORAL) succeeds. The contribution is framed as the first systematic comparison of UDA families on ICH detection, with implications for South African telestroke deployment.

---

## Strengths

- **The domain shift characterisation (§3.2) is the paper's best methodological contribution.** The JSD vs proxy A-distance decomposition cleanly localises the shift to learned representations rather than pixel intensities. This is not just diagnostic — it directly predicts which method family should work (feature-space alignment) and which shouldn't (input-space or BN-statistics methods). Few DA papers bother with this diagnostic step before applying methods.

- **The failure mode analysis (§5.2) provides transferable mechanistic insights beyond the specific task.** DANN's domain classifier achieving chance accuracy while task performance degrades (negative transfer via class-discriminative feature destruction), SHOT's pseudo-label accuracy degradation tracked across epochs (71%→64%), and TENT's null effect attributed to BN statistics matching running statistics — these are well-diagnosed rather than just reported.

- **The convergence analysis (§5.4) adds robustness evidence.** Showing CORAL's monotonic improvement (0.834→0.842 over 7 epochs, never dropping below baseline) versus DANN's non-monotonic degradation addresses a practical deployment concern: CORAL is safe to apply without requiring target labels for model selection.

- **The fine-tuning data efficiency curve contextualises the UDA contribution practically.** Demonstrating that supervised fine-tuning with N=100 (requiring 5+ hours of radiologist time) only reaches 0.795 — still below the zero-label CORAL result of 0.842 — makes a concrete case for unsupervised adaptation in resource-constrained settings.

- **The experimental protocol for source-dependent methods (§4.2) avoids target-label leakage.** Model selection is done via source-domain validation AUROC (held-out 15% of RSNA), not CQ500 performance. This is correctly designed and clearly stated.

---

## Weaknesses

### W1. Single random seed makes the headline comparison unreliable — the reported differences may be smaller than seed-to-seed variance

- **Evidence**: §6.4 (p.14): "Adaptation experiments use a single random seed (42). Variability across seeds could affect results, particularly for methods sensitive to initialisation (DANN, SHOT)."
- **Why it matters**: The paper's primary contribution is a ranking: CORAL > Baseline > DANN > SHOT. The CORAL-baseline gap is 1.0 pp; the CORAL-DANN gap is 2.0 pp. On medical imaging tasks with ~300-sample test sets, seed-to-seed variance in AUROC can easily be 1-2 pp (from stochastic training, batch sampling, and — for DANN/SHOT — target-domain batch order). Without multiple seeds, the ranking itself is unreliable. This isn't just a minor point about CI width — it's a fundamental validity question for a comparison paper.
- **What to do**: Run each method with 3-5 seeds. Report mean ± std. Apply a paired bootstrap test on the CORAL-baseline difference. If the ranking holds across seeds, the paper is much stronger. If it doesn't (e.g., DANN sometimes beats baseline depending on target batch order), that's itself an important finding for the comparison.
- **Severity**: MAJOR. For a paper whose entire contribution is "method A beats method B," not quantifying run-to-run variance is a serious gap. The bootstrap CIs on the test set address evaluation noise but not training noise.

### W2. Single source-target pair — claims generalise beyond what n=1 evaluation supports

- **Evidence**: Abstract (p.1): "moment-matching is the most promising unsupervised strategy for cross-scanner ICH deployment." Conclusion (p.15): "moment-matching (CORAL) is the most effective strategy among those tested." §6.1 title: "Why Methods From Natural-Image Benchmarks Fail."
- **Why it matters**: All claims are based on RSNA→CQ500. This is ONE source-target pair with specific characteristics: large source (752K slices), small target (322 studies), the shift located in feature covariance. On a different pair (e.g., a European source → African target with different prevalence, or a single-scanner source → multi-scanner target), the ranking might differ entirely. DANN might succeed if domain-class correlation is lower; SHOT might succeed with a larger target set.
- **What to do**: The paper already acknowledges this in §6.4 ("Additional target domains... would strengthen claims about CORAL's general superiority"). But the abstract and conclusion should match this humility. Change "the most promising strategy" to "the most promising strategy on this source-target pair." Add a sentence: "Whether this ranking generalises across domain shift types (e.g., prevalence shift, protocol shift, population shift) remains open."
- **Severity**: MAJOR. Not because the evaluation is wrong — RSNA→CQ500 is a valid and important test case — but because the claims in abstract/conclusion are written as general recommendations when the evidence supports only a task-specific finding.

### W3. No pairwise statistical tests between methods — overlapping CIs don't constitute a comparison

- **Evidence**: Table 3: CORAL [0.793, 0.889], Baseline [0.782, 0.881], DANN [0.771, 0.872]. All three CIs overlap substantially.
- **Why it matters**: The paper reports per-method bootstrap CIs but does not perform a paired comparison (e.g., DeLong test on paired study-level predictions, or bootstrap on the AUROC difference). Overlapping marginal CIs do NOT imply non-significance of the difference — two estimates can have overlapping CIs and still be significantly different (and vice versa). The paper implicitly treats CI overlap as evidence of non-significance (§5.1: "not statistically significant at p < 0.05 given overlapping bootstrap confidence intervals"), but this is a statistical error.
- **What to do**: Compute a paired bootstrap test: for each of 1000 bootstrap resamples of the 322 studies, compute AUROC_CORAL - AUROC_baseline. Report the 95% CI of this difference and the proportion of resamples where the difference is positive. This directly answers "is CORAL better?" rather than the indirect "do their individual CIs overlap?"
- **Severity**: MODERATE. The point estimate (+1.0 pp) is probably not significant on 322 studies regardless of test used, so the conclusion likely doesn't change. But the methodological error (CI overlap ≠ paired test) should be corrected in a comparison paper.

### W4. Hyperparameter selection is opaque — potential confound in the comparison

- **Evidence**: §3.3 and §4.3 report hyperparameters: CORAL λ=1.0, DANN γ=10, SHOT lr=10⁻⁵ for 3 epochs, TENT lr=10⁻⁵ single pass, CoTTA lr=10⁻⁵ 1 epoch. §4.2: "For source-dependent methods, we report CQ500 performance at the epoch with highest validation AUROC on a held-out 15% of RSNA."
- **Why it matters**: Different methods have different sensitivity to their hyperparameters. CORAL with a single λ has ONE hyperparameter to set. DANN has γ, the domain classifier architecture, and the ramp schedule. If CORAL's default (λ=1.0) happens to be near-optimal while DANN's default (γ=10) is suboptimal for this task, the comparison is unfair. The paper doesn't report trying any other values. Was λ=1.0 the first value tried? Or were others explored?
- **What to do**: Add a sentence per method stating provenance: "All hyperparameters follow the original papers' defaults [citation] without task-specific tuning." If ANY hyperparameter was tuned (even informally — "we tried λ=0.5 and λ=1.0"), disclose this. Ideally, add a sensitivity analysis for the key hyperparameter of each method (CORAL λ, DANN γ) — even 3 values each would strengthen the comparison.
- **Severity**: MODERATE. The paper uses source-domain validation for model selection (good), but hyperparameter selection across methods is the more subtle confound. A comparison paper should ideally either (a) use original defaults and state so explicitly, or (b) provide a hyperparameter budget per method.

### W5. Figure 3 caption doesn't match figure content

- **Evidence**: Figure 3 caption (p.11): "Supervised fine-tuning data efficiency: CQ500 AUROC as a function of labelled target studies (N)." But the figure shown is a bar chart comparing three architectures (ResNet-50, DenseNet-121, EfficientNet-B3) on RSNA vs CQ500 with domain shift annotations.
- **Why it matters**: This is either (a) the wrong figure was included, or (b) the caption was written for a different figure. Either way, the reader gets a domain-shift bar chart when they expect a fine-tuning curve. The fine-tuning data (Table 3, bottom section) exists but isn't visualised correctly.
- **What to do**: Replace the figure with the actual fine-tuning curve (N on x-axis, AUROC on y-axis, baseline and CORAL marked as horizontal lines). Or update the caption to describe the bar chart that's actually shown.
- **Severity**: MODERATE. A figure-caption mismatch is a significant presentation error that confuses readers and suggests incomplete proofreading. Easy to fix but embarrassing if submitted.

### W6. Fine-tune N=322 result (1.000) is included despite being acknowledged as meaningless

- **Evidence**: Table 3 (p.9): "Fine-tune N=322 (all)" → 1.000 AUROC, Δ = "overfit". §4.3 (p.9): "the reported 1.000 AUROC reflects memorisation of the full target set and is included only to show the ceiling."
- **Why it matters**: Including a result you explicitly call meaningless adds noise to the table and invites misreading. A casual reader scanning Table 3 sees "1.000" and might think supervised methods vastly outperform UDA. The asterisk/overfit label partially mitigates this, but the entry creates confusion rather than clarity.
- **What to do**: Remove the N=322 row from Table 3. If you want to show the overfitting phenomenon, mention it in a sentence: "Fine-tuning on all 322 studies with no held-out test set yields 1.000, confirming memorisation rather than generalisation." This prevents Table 3 from being misread.
- **Severity**: MINOR. It's already flagged clearly. But removing it makes the table cleaner and the comparison fairer.

### W7. The "scanner-correlated haemorrhage signatures" claim (§5.2 DANN analysis) is speculative

- **Evidence**: P.10: "because haemorrhage patterns have scanner-correlated signatures, this perturbation also degrades classification." And p.13: "scanner characteristics correlate with institutional case mix: a trauma centre's CT scanner sees different haemorrhage subtypes than an outpatient clinic's."
- **Why it matters**: This is presented as fact but is actually a hypothesis about why DANN fails. Alternative explanations exist: (a) DANN's GRL destabilises training on this specific loss landscape (optimisation failure, not a deep insight about scanner-class correlation); (b) the domain classifier architecture (3-layer MLP) is too powerful and destroys useful features before the ramp can moderate it; (c) the batch composition (32 source + 32 target per step) creates gradient conflicts specific to the mixing ratio.
- **What to do**: Reframe as hypothesis: "One plausible explanation is that domain and class boundaries are correlated in this setting (Ben-David et al.'s joint ideal error term), making domain invariance harmful. However, we cannot rule out optimisation-level explanations (e.g., gradient reversal magnitude, domain classifier capacity)." The DANN-epoch-1-outperforms-final observation (§5.4) provides some evidence for the "partial alignment helps, full alignment hurts" interpretation, but it's not conclusive.
- **Severity**: MINOR. The analysis is thoughtful and the underlying insight is probably correct. But presenting a hypothesis as explanation without experimental control (e.g., varying γ to test the optimisation explanation, or testing DANN with a weaker domain classifier) overstates certainty.

### W8. The TENT/CoTTA ImageNet-C contrast (§5.2) doesn't fully explain the null result

- **Evidence**: P.11: "This contrasts with ImageNet-C benchmarks, where TENT typically improves by 5–10 pp; synthetic corruptions strongly affect BN statistics, whereas the subtler RSNA→CQ500 shift primarily affects learned convolutional features."
- **Why it matters**: The explanation ("shift is in conv features not BN statistics") is plausible but not verified. An alternative: TENT requires that the model be poorly calibrated on the target domain (high entropy) for entropy minimisation to have gradients. If the DenseNet-121 already makes confident predictions on CQ500 (high softmax scores), TENT has no gradient signal regardless of where the shift resides. The paper doesn't report the initial entropy of predictions on CQ500.
- **What to do**: Report the mean prediction entropy on CQ500 before and after TENT. If it's already low (model is overconfident), that's the explanation (no gradient signal). If it's high and TENT still doesn't help, THEN the "conv feature shift" explanation holds. This is a quick diagnostic that would strengthen the analysis.
- **Severity**: MINOR. The explanation is reasonable and the practical conclusion (TENT doesn't help here) is unaffected. But for a paper positioning itself as explaining WHY methods fail, verifying the proposed mechanism would be stronger.

---

## Questions for Authors

1. **Seed sensitivity**: If you run CORAL with seed 123 instead of 42, does it still achieve 0.842? What is the range across 3-5 seeds? For DANN specifically — given its non-monotonic behaviour (§5.4) — the final result likely varies more across seeds than for CORAL.

2. **CORAL λ provenance**: Was λ=1.0 the first and only value tried, or were others attempted? The original Sun & Saenko [12] paper uses λ values ranging from 0.01 to 10 depending on the task. Did you consult their code or paper for the recommended default?

3. **Max-pooling vs alternatives**: You use max-pooling across slices for study-level prediction. Have you evaluated mean-pooling or top-k average? Max-pooling is biased toward high-confidence slices, which may interact differently with adaptation methods that affect prediction confidence (TENT, CoTTA raise this specifically).

4. **The model selection protocol and DANN**: You select the epoch with best RSNA validation AUROC for source-dependent methods (§4.2). For DANN, this likely selects an early epoch (before domain alignment destroys discriminative features). §5.4 confirms DANN peaks at epoch 1. So the "DANN result" (0.822) uses epoch 7 (fully converged) or epoch 1 (best validation)? If epoch 7, why not select epoch 1 which achieves ~0.835?

5. **SHOT's cluster structure**: You explain SHOT's failure as "clusters are poorly separated with 322 studies." Can you quantify this? What is the silhouette score of the target features before SHOT adaptation? SHOT was shown effective on Office-31 with 498 target images (Amazon domain) — why is 322 insufficient here?

6. **The "first systematic comparison" claim**: You state (p.4): "No prior work compares multiple UDA families on ICH detection with real cross-site shift between publicly available datasets." Can you confirm you searched for: (a) any 2023-2025 papers comparing DA methods on CQ500 or RSNA specifically; (b) any DA benchmarking papers on CT classification tasks generally? The claim's accuracy is important given it's Contribution #1.

7. **Source data access requirements**: CORAL requires source data at adaptation time (for computing C_s). In the SA deployment scenario (§6.3), does this mean RSNA data must be shipped to the hub? Or is C_s pre-computed and only the statistics (a 1024×1024 matrix) shared? This has practical privacy implications that the deployment pipeline doesn't address.

---

## Minor Issues

1. **p.1, abstract**: "first systematic comparison" — in the abstract this reads as a strong novelty claim. Consider adding "to our knowledge" as is standard practice when claiming firsts.

2. **p.4, Table 1**: ResNet-50 has 25.6M parameters, DenseNet-121 has 8.0M, EfficientNet-B3 has 12.2M. The statement "lower parameter count" (p.4) as a reason for selecting DenseNet-121 is correct — but ResNet-50's larger size makes its lower domain shift (only 4.9%) more puzzling if the thesis is "bigger models overfit to source." The paper notes the pattern but doesn't resolve the apparent contradiction that the largest model shifts least.

3. **p.5, §3.2, Equation 2**: Proxy A-distance formula d_A = 2(1-2ε) — should cite Ben-David et al. [3] directly at this equation, not just in the preceding paragraph.

4. **p.6, Figure 1(a)**: t-SNE hyperparameters (perplexity, iterations, random state) not reported. t-SNE is sensitive to these — report them for reproducibility.

5. **p.7, §3.3 DANN**: The domain classifier architecture "3-layer MLP (1024→1024→1)" — is the output a single sigmoid (binary domain label) or softmax? Clarify.

6. **p.7, §3.3 SHOT**: "Multi-label pseudo-labels are generated via nearest-centroid assignment in feature space." How are centroids initialised? From the source classifier's weight vectors (standard SHOT), or from target-domain k-means?

7. **p.8, §4.1**: "Patient-stratified 70/15/15 split" — is this the standard RSNA split from the challenge, or a custom split? If custom, is the split specification available for reproducibility?

8. **p.9, Table 3**: The fine-tuning rows have no CIs. These would be useful for the same reason as the UDA rows — to assess whether fine-tune N=100 (0.795) is significantly below baseline (0.832).

9. **p.10, §5.2 DANN**: "domain classifier accuracy to chance (0.50 by epoch 6)" — is this on training data or held-out? If training, it could be overfitting to the target batch order rather than learning domain-invariant features.

10. **p.11, Figure 3**: Y-axis label says "AUROC (any ICH)" — but the figure shows bars for RSNA and CQ500 across architectures. This is the domain shift visualisation (matching Table 1), not the fine-tuning curve. See W5.

11. **p.12, §6.2**: "with d_A = 1.90, more aggressive alignment risks destroying class-discriminative variance" — this is a useful insight but would benefit from a reference. Does Ben-David's bound formalize this trade-off? Cite the relevant theorem.

12. **p.14, §6.4**: "Bootstrap CIs on the target set partially address this" (regarding single seed) — no, they don't. Bootstrap CIs capture test-set sampling variance, not training variance. These are orthogonal sources of uncertainty. Correct this sentence.

13. **p.15, References**: Only 15 references for a 16-page comparison paper is somewhat thin. Consider adding: Peng et al. "Moment Matching for Multi-Source Domain Adaptation" (ICCV 2019), Tzeng et al. "Adversarial Discriminative Domain Adaptation" (CVPR 2017), and a recent medical DA survey (e.g., Guan & Liu, "Domain Adaptation for Medical Image Analysis: A Survey" IEEE JBHI 2022).

14. **General**: The paper is 16 pages. SACAIR allows 12-15 pages (excluding references, max 2 pages). Verify the page count meets requirements — the current paper appears to be 14 pages of content + 2 pages of references = 16 total, which may exceed the limit by 1 page depending on how strictly "excluding references" is interpreted (some venues count figures/tables in the page limit, others don't).

---

## Recommendation

**Weak Accept.**

**Reasoning**: The paper addresses a genuine gap — no prior systematic comparison of UDA method families on ICH detection with real cross-site data exists (to my knowledge). The domain shift characterisation (JSD vs A-distance), failure mode analysis, convergence tracking, and fine-tuning comparison collectively constitute a useful contribution for practitioners deciding which adaptation method to deploy. The experimental protocol is sound (source-domain validation for model selection, study-level evaluation matching clinical practice, bootstrap CIs).

However, the single-seed, single-pair evaluation fundamentally limits the claims a comparison paper can make. The paper's HEADLINE finding is a ranking (CORAL > Baseline > DANN > SHOT ≈ TENT ≈ CoTTA), but the differences are within plausible seed-to-seed variance, and the ranking is demonstrated on exactly one source-target pair. The abstract/conclusion claim general deployment recommendations ("moment-matching is the most promising strategy") that the evidence doesn't support beyond "on RSNA→CQ500 specifically." The figure-caption mismatch (W5) suggests incomplete proofreading.

For SACAIR — a venue that values South African contextualisation, sound methodology, and practical implications — this paper is publishable if: (a) the general claims are scoped to the specific evaluation, (b) the figure is fixed, and (c) the statistical methodology note (CI overlap ≠ paired test) is addressed. The paper would be significantly stronger with 3-5 seeds reported, but I don't consider this blocking for a conference paper (it would be blocking for a journal).

The negative results (DANN negative transfer, SHOT degradation, TENT null effect) are arguably more valuable than the positive result (CORAL +1.0 pp not significant), and the paper should lean into this framing: "here's what NOT to do, and here's why" is a more defensible contribution than "CORAL works" given the statistical weakness of the positive finding.

---

## Confidence

**4/5.**

I have reviewed multiple DA comparison papers and am familiar with all five methods evaluated. I am confident in my assessment of the statistical and methodological weaknesses. My uncertainty is primarily around: (a) whether truly no prior work compares UDA methods on ICH detection (the "first" claim — I'm not aware of one, but the medical imaging DA literature is large); and (b) the exact SACAIR acceptance threshold, which I've calibrated based on prior SACAIR proceedings quality.
