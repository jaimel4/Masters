# Reviewer 2 — AfricAI 2026

**Paper**: "Towards Privacy-Preserving Multi-Site ICH Detection for South African Telestroke Networks"
**Authors**: Kruger and Ngxande

---

## Summary

The paper proposes a two-component framework for deploying intracranial haemorrhage (ICH) detection in South African telestroke networks: Deep CORAL for unsupervised domain adaptation across scanner types, and FedAvg for privacy-preserving multi-site model improvement. A DenseNet-121 trained on RSNA 2019 (0.975 AUROC) drops to 0.832 on CQ500 (Indian data, different scanners). CORAL is shown to be the only adaptation method (of five evaluated) that improves over baseline (+1.0 pp to 0.842), though this improvement is not statistically significant. FedAvg achieves 0.9776 AUROC under non-IID Dirichlet-simulated partitions, within 0.3 pp of centralised training. The authors propose a three-phase deployment architecture (deploy → adapt → federate) but do not implement or test it. The paper frames this as a feasibility study using proxy datasets, with South African clinical validation explicitly deferred.

---

## Strengths

- **The CORAL failure mode analysis (§5.1, §7.3) is genuinely informative.** The paper doesn't just report that CORAL works; it reports WHY four other methods fail on this specific task (DANN destroys class-discriminative features, SHOT collapses on small target sets, TENT/CoTTA fail because the shift is in convolutional features not BN statistics). This mechanistic reasoning, combined with the t-SNE/proxy-A-distance analysis, gives the reader a transferable insight about when to expect each method to work.

- **The fine-tuning comparison (Table 2) cleanly demonstrates CORAL's practical advantage.** Showing that supervised fine-tuning with up to N=100 labelled studies STILL underperforms zero-label CORAL is the paper's strongest individual result. It makes the unsupervised adaptation case concretely, not just philosophically.

- **The FL heterogeneity simulation is grounded in real SA hospital statistics.** Table 4 maps synthetic clients to specific South African hospital types (Paarl, Tygerberg, Khayelitsha, GSH, Worcester) with prevalence ranges derived from referral patterns. This makes the simulation more credible than generic Dirichlet partitioning.

- **Honest statistical reporting in the body.** Section 5.1 explicitly states overlapping CIs and non-significance. The limitations section (§7.4) directly names every major weakness: proxy datasets, simulated federation, label-only heterogeneity. This is above-average self-awareness for a workshop paper.

- **The staged deployment architecture (§6) is well-reasoned as a proposal.** The decoupling of adaptation (per-site, one-time, unsupervised) from federation (multi-site, ongoing, labelled) is an architectural insight that stands independently of the specific experimental results.

---

## Weaknesses

### W1. CORAL improvement is not statistically distinguishable from noise — but abstract/conclusion claim it as a result

- **Evidence**: Abstract (p.1): "Deep CORAL adaptation improves this to 0.842." Conclusion (p.12): "CORAL adaptation improves cross-scanner performance by 1.0 pp without target labels." Body (p.5): "not statistically significant at p < 0.05 given overlapping bootstrap confidence intervals (CORAL: [0.793, 0.889]; baseline: [0.782, 0.881])."
- **Why it matters**: The abstract and conclusion use unhedged "improves" language. A reader who reads only the abstract takes away that CORAL works. A reader who reads §5.1 learns it might be noise. This is a framing inconsistency that a reviewer can legitimately flag as misleading.
- **Fix**: Abstract should say "shows the largest improvement (+1.0 pp), though not statistically significant on this target set size." Conclusion should match. Alternatively, frame the contribution as "CORAL is the only method that does not harm performance" — which IS supported.
- **Severity**: MAJOR. The paper's primary experimental contribution is the DA comparison. If the positive result is noise, the contribution reduces to negative results (which are still valuable but must be framed as such).

### W2. FedAvg claim ("within 0.3 pp") has no confidence interval — implicit equivalence without a test

- **Evidence**: Table 3: FedAvg 0.9776 (single run). Abstract: "0.3 pp below centralised." The centralised model has CI [0.974, 0.976]. The FL model has no CI. No equivalence test (TOST or similar) is reported.
- **Why it matters**: "Within 0.3 pp" is a point estimate from a single run. The FL result could be anywhere in a range that the authors haven't quantified. To claim "preserves performance," you need either multiple seeds with a CI, or a formal equivalence test. The paper doesn't do either.
- **Fix**: Run 3-5 seeds of the FL experiment and report CI. Alternatively, acknowledge explicitly: "This is a single-run result; the variance across random seeds and Dirichlet draws has not been quantified."
- **Severity**: MODERATE. The point estimate is compelling (0.9776 vs 0.975 is very close), and workshop papers routinely report single runs. But the implicit equivalence claim should be softened.

### W3. DP section (§4.4) contributes nothing experimentally — σ=0 is not differential privacy

- **Evidence**: Section 4.4 (p.5): three sentences describing Opacus. Table 3: "FedAvg + DP (σ=0)" achieving 0.9776. Text (p.7): "the noise-free baseline establishes an accuracy ceiling for future DP deployments."
- **Why it matters**: The paper's title includes "Privacy-Preserving." Section 4.4 exists. But no privacy guarantee (ε, δ) is computed, and no noise is actually added. The σ=0 result demonstrates that GroupNorm doesn't hurt — this is a BatchNorm→GroupNorm ablation, not a DP experiment. The honest framing ("accuracy ceiling for future DP") is appreciated but it raises the question: why include this as a numbered section and table row if it contributes no privacy result?
- **Fix**: Either (a) run σ > 0 and report (ε, δ), or (b) demote to a single sentence: "We verified that the Opacus-compatible architecture (GroupNorm replacement) introduces no accuracy penalty (0.9776 vs 0.9776), confirming DP-readiness." Don't give it its own methods subsection if there's no DP experiment.
- **Severity**: MODERATE. It's not wrong — the framing is honest. But it inflates the paper's apparent scope. A reviewer might feel misled by the title's "Privacy-Preserving" when no privacy guarantee is actually provided.

### W4. The SA proxy claim is under-evidenced — no analysis showing CQ500's shift resembles SA

- **Evidence**: P.11 (§7.4): "the RSNA→CQ500 shift (US multi-site → India) is analogous to the shift expected when deploying to South African sites." P.5: proxy A-distance 1.90 between RSNA and CQ500 features.
- **Why it matters**: CQ500 is from Delhi, on Indian scanners (likely Siemens/GE India-market configurations) with Indian patient demographics. SA hospitals use a different scanner mix (p.3 lists GE, Siemens, Philips, Canon), different reconstruction protocols, different patient demographics (younger age, higher HIV prevalence). The paper never quantifies WHY this proxy is a reasonable one. Is the JSD between RSNA↔CQ500 similar to what you'd expect from RSNA↔SA? Without a single SA scan, this cannot be verified — fair enough — but then the claim should be "a proxy for multi-site shift in general" not specifically SA.
- **Fix**: Soften to: "While we cannot directly verify that the RSNA→CQ500 shift magnitude resembles RSNA→SA shift, CQ500 introduces the relevant confounds (different scanner fleet, different population, different protocols) that characterise any cross-site deployment." Remove the specific analogy claim.
- **Severity**: MODERATE. The paper already acknowledges this in limitations, so it's not dishonest. But the title says "South African" and the data is US/Indian. The gap should be smaller between what's claimed and what's shown.

### W5. Self-citation to unpublished companion papers [10, 11] for method selection justification

- **Evidence**: P.4: "CORAL was selected from a systematic comparison of five adaptation methods... detailed in our companion study [10], based on its unique ability to improve performance without target labels on our ICH detection task." P.4: "we implement FedAvg... as evaluated in detail in our companion study [11]."
- **Why it matters**: The reviewer cannot verify that the DA comparison was conducted fairly (same hyperparameter budget, same evaluation protocol) because those details are in [10], which is unpublished. Similarly, the FL evaluation details are in [11]. The paper IS self-contained in that it reports its own results in Tables 1-5. But the METHOD SELECTION rationale depends on unpublished work.
- **Fix**: Add one sentence per method: "CORAL λ=1.0 follows the original paper's default; DANN uses the standard gradient reversal schedule of [Ganin 2016]; SHOT/TENT/CoTTA use default hyperparameters from their respective papers." This makes the comparison verifiable without needing [10].
- **Severity**: MINOR (for a workshop). The paper reports enough results to stand alone. The companion papers add depth but aren't strictly necessary to evaluate this paper's claims.

### W6. Clinical FPR claim (42% → 38%) is likely not statistically distinguishable and uses a post-hoc operating point

- **Evidence**: P.5: "At the clinically relevant operating point of 95% sensitivity, CORAL reduces the false-positive rate from 42% to 38%."
- **Why it matters**: With ~322 studies and ~30% prevalence (Table 4 global: ~30%), there are approximately 225 negatives. 42% FPR = ~95 FP; 38% FPR = ~86 FP. A difference of ~9 cases. This is unlikely significant by McNemar's test. Furthermore, the 95% sensitivity operating point is presumably selected ON the test set (where else?), making it a post-hoc choice.
- **Fix**: Either (a) report the McNemar p-value for the FPR comparison at this operating point, or (b) remove the specific FPR numbers and say only: "CORAL achieves higher AUROC, which translates to a modest reduction in false positives at any fixed sensitivity threshold." Also clarify whether 95% sensitivity is a pre-specified operating point or computed on the evaluation set.
- **Severity**: MINOR. The AUROC comparison is the primary metric; the FPR claim is secondary. But it's presented as "operationally meaningful" without evidence of operational or statistical significance.

### W7. "Degrades gracefully" claim based on 3 data points from single runs

- **Evidence**: Table 5: three α values (0.1, 0.5, 1.0) with AUROC 0.9739, 0.9776, 0.9779. P.7: "Performance degrades gracefully even at extreme heterogeneity."
- **Why it matters**: Three single-run data points cannot establish "graceful degradation." The monotonic trend could be noise (no CIs). And α=0.1 uses only 4 clients (one excluded), making it not comparable to α=0.5 and α=1.0 (5 clients).
- **Fix**: Soften to: "FedAvg retains >0.97 AUROC across all tested heterogeneity levels." This is factual and doesn't overclaim a trend from 3 points.
- **Severity**: MINOR. The underlying result is good — 0.9739 at extreme heterogeneity is still excellent. The language just overclaims the evidence base.

### W8. Novelty is application-level, not methodological

- **Evidence**: Deep CORAL [17] (2016) + FedAvg [14] (2017) applied to ICH detection with SA framing. No algorithmic novelty.
- **Why it matters**: For a methods venue, this would be a fatal weakness. For AfricAI (application-focused, African deployment), the combination + negative results + deployment architecture may constitute sufficient contribution. The EXAM study [5] (Dayan 2021) did FL for medical imaging at scale; this paper's novelty over EXAM is: (a) the DA component, (b) the LMIC-specific constraints, (c) the non-IID regime.
- **Fix**: The paper already positions itself well against EXAM (§7.2). No change needed IF the venue values deployment-focused work. If the venue expects novelty, the paper needs a new method.
- **Severity**: MODERATE for a methods workshop; MINOR for AfricAI (which explicitly welcomes "Africa-specific clinical applications" and "deployment science integration").

---

## Questions for Authors

1. **CORAL λ selection**: You use λ=1.0 (p.4). Was this the original paper's default, or was it tuned? If tuned, on what data? If on CQ500, this constitutes indirect test-set access.

2. **FL seed sensitivity**: At α=0.5, the Dirichlet draw produces a specific client partition (Table 4). A different random seed would produce a different partition. How sensitive is the 0.9776 result to this randomness? Have you run multiple draws?

3. **CQ500 study-level evaluation**: You report study-level AUROC via max-aggregation across slices (322 studies). The RSNA baseline (0.975) appears to be slice-level. Are these directly comparable, or does the aggregation level confound the domain shift estimate?

4. **Why not report (ε, δ)?** You have the Opacus infrastructure and ran with σ=0. Running with σ=0.5 or σ=1.0 and computing ε would take <1 GPU-day. This would transform §4.4 from "architecture readiness" to an actual privacy result. Is there a reason this wasn't done?

5. **Degenerate client at α=0.1**: The excluded client received zero samples due to the Dirichlet draw. Did you fix the random seed or resample? If you resample until degenerate clients appear, that's a form of selection. If you fix the seed, the result is not representative of α=0.1 in general.

6. **Communication cost (p.8)**: You estimate "~2 minutes per round at 2 Mbps." But DenseNet-121 has 8.0M parameters × 4 bytes = 32 MB. At 2 Mbps (= 0.25 MB/s), upload alone takes ~128 seconds. Plus download of the aggregated model. Is the 2-minute estimate accounting for both upload and download? Does it account for TCP overhead and real-world throughput being lower than link speed?

7. **Table 2 fine-tuning evaluation**: Fine-tune (all) achieves 1.000 AUROC. You say this is overfitting because the test partition is drawn from the same 322 studies. Does this mean fine-tuning uses the test data for training? If so, the N=10/50/100 results may also be contaminated if the split isn't pre-specified and held constant across experiments.

---

## Minor Issues

1. **p.1, abstract**: "client ICH prevalence ranging 9.7%–96.6%" — this is the α=0.5 setting specifically, not a general claim. The abstract doesn't specify which α level this refers to.

2. **p.4, §4.2, Equation 1**: The normalisation factor 1/(4d²) differs from Sun et al. [17] who use 1/(4||C_s||²_F). Clarify whether this is a deliberate simplification or the original formulation.

3. **p.5, Table 1**: TENT and CoTTA both show "±0.0 pp" which implies measurement to infinite precision. Report as "0.0 pp" or "<0.1 pp" without the ±.

4. **p.6, Figure 1**: t-SNE perplexity and random seed not reported. t-SNE visualisations are notoriously sensitive to these parameters. State the hyperparameters.

5. **p.7, Table 3**: "Best Round" column — FedAvg peaks at round 4, but runs 5 rounds. Was performance still improving? If walltime-limited (as stated in the thesis), mention this.

6. **p.8, Figure 2(b)**: Y-axis starts at 0.960, which visually exaggerates the differences between FedAvg/FedProx and FedBN. Consider starting at 0.95 or noting "axis break" explicitly.

7. **p.9, §6**: "Expected improvement: +1–2 pp per site based on our CQ500 results." The CQ500 result is +1.0 pp (not significant). Claiming "+1–2 pp" inflates the expected improvement beyond what was observed.

8. **p.12, conclusion**: "identifies a concrete deployment pathway toward equitable access to AI-assisted stroke diagnosis" — "equitable access" is a strong societal claim that the paper hasn't engaged with (no equity analysis, no cost analysis, no access modelling).

9. **References**: [10] and [11] list "under review" without venue year or preprint link. Provide arXiv links or explicitly state "submitted to [venue], not yet publicly available" so the reviewer can at least assess the claim's plausibility.

10. **Page count**: The paper appears to be 13 pages (8 text + 2 references + figures/tables interspersed). AfricAI specifies "8+2 pages." Check that main text content (excluding references) fits within 8 pages in final formatting.

11. **p.5**: "reflecting the limited target-set size (322 studies)" — "studies" should be defined earlier. A reader unfamiliar with CQ500 may not know that one study = one patient's CT.

---

## Recommendation

**Weak Accept.**

**Reasoning**: The paper addresses a real deployment gap (medical AI for African healthcare) with an honest, well-structured feasibility study. The experimental results are correctly reported (with appropriate hedging in the body), the negative results on DANN/SHOT/TENT/CoTTA are genuinely informative, and the deployment architecture is well-reasoned. The fine-tuning comparison (Table 2) is the strongest individual result and clearly motivates unsupervised adaptation.

However, the primary positive result (CORAL +1.0 pp) is not statistically significant, the FL claim lacks confidence intervals, and the DP section contributes no actual privacy result. The abstract/conclusion inflate beyond what the body supports. The paper is currently positioned as "we showed DA + FL works for SA deployment" when it more honestly shows "DA might help slightly, FL preserves performance on simulated data, and neither has been validated on SA data."

For AfricAI specifically — which values deployment-focused work, African contextualisation, and honest assessment of barriers — this paper is above the acceptance threshold if the framing issues are fixed. The negative results alone (why DANN/SHOT/TENT fail for scanner shift) plus the fine-tuning comparison are a solid workshop contribution. The paper should lean into what it CAN claim rather than stretching toward what it cannot.

**Calibrated for**: AfricAI workshop (MICCAI satellite, application-focused, values African healthcare context). At a top-tier venue (MICCAI main, MIDL), the statistical weakness of the CORAL result and the absence of real DP experiments would likely push this to Reject.

---

## Confidence

**4/5.**

I am familiar with the domain adaptation, federated learning, and medical imaging literature. I have reviewed papers combining these components before. I am less certain about the specific AfricAI acceptance threshold (first time reviewing for this venue), which introduces slight uncertainty in the recommendation calibration. The technical assessment of the methods and statistics is high-confidence.
