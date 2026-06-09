# AfricAI 2026 — Reviewer 2 Report

**Paper:** Towards Privacy-Preserving Multi-Site ICH Detection for South African Telestroke Networks
**Venue:** AfricAI 2026 (MICCAI satellite, LNCS 8+2pp, double-blind OpenReview)

---

## Overall Assessment

**Recommendation: Accept with Minor Revisions**

A well-motivated feasibility study combining domain adaptation, federated learning, and differential privacy for ICH detection in resource-constrained settings. Clinical framing is compelling, experimental scope is ambitious for a short paper, and the negative results are genuinely informative. Two issues require attention: one potentially erroneous result (identical ε across all σ values), and language in the abstract/conclusion that overstates what the statistics support.

---

## Strengths

1. **Clear clinical motivation.** The paper concisely frames why Africa needs this (radiologist scarcity, POPIA constraints, scanner heterogeneity) with appropriate citations, without overstating.

2. **Systematic DA comparison (Table 1).** Evaluating 5 methods and explaining WHY four fail (DANN: class-discriminative feature destruction; SHOT: pseudo-label collapse on small targets; TENT/CoTTA: shift in conv features not BN stats) gives transferable insight beyond just reporting the winner.

3. **Fine-tuning comparison (Table 2).** Showing that supervised fine-tuning with up to N=100 labelled studies underperforms zero-label CORAL is the paper's strongest individual result — concretely demonstrates the value of unsupervised adaptation.

4. **Honest limitations.** §5.1 explicitly acknowledges overlapping CIs; the Limitations paragraph names every major weakness (proxy datasets, single-run FL, non-significance). Above-average self-awareness.

5. **Staged deployment narrative.** The decoupling of adaptation (per-site, unsupervised) from federation (multi-site, collaborative) from privacy (DP-SGD, optional) is operationally sensible.

---

## Issues

### MAJOR (2)

**M1: Identical ε = 4.63 across all σ values (Table 5)**

All three DP-SGD configurations (σ = 0.5, 1.0, 2.0) report ε = 4.63. Under RDP accounting, ε is a function of (σ, sampling_rate, steps, δ). Quadrupling the noise multiplier while holding all else constant should substantially reduce ε. Three possibilities:
- (a) Bug in the accountant (σ not passed correctly to the RDP computation);
- (b) The ε was computed once and incorrectly applied to all rows;
- (c) Some parameter co-varies with σ (different step counts, different subsampling), which needs explanation.

This undermines the privacy–utility analysis. If ε is identical, then σ = 2.0 provides no additional privacy over σ = 0.5, making "only 1.5 pp additional cost" for quadrupled noise an observation without a privacy interpretation.

**Fix:** Re-run the RDP accountant for each σ and report the correct per-configuration ε. If genuinely identical (e.g., budget saturated by the number of rounds × sampling rate), explain why in one sentence.

---

**M2: CORAL framed as "improves" in abstract/conclusion despite non-significance**

- Abstract: "Deep CORAL is the only adaptation method that improves cross-site performance without requiring target labels."
- Conclusion: "CORAL is the only adaptation method that does not degrade cross-scanner performance (+1.0 pp, n=322)."
- §5.1 body: "bootstrap CIs are wide at this sample size (CORAL: [0.793, 0.889]; baseline: [0.782, 0.881])."

The CIs overlap almost entirely. +1.0 pp on n=322 is indistinguishable from noise. The body correctly hedges, but the abstract/conclusion use unqualified "improves" — a reader skimming takes away a stronger claim than the evidence supports.

**Fix:** Abstract: "shows a directionally positive effect (+1.0 pp) without requiring target labels — the only tested method that does not degrade performance." Conclusion: same softening. The claim "does not degrade" IS supported; "improves" is not (at this sample size).

---

### MODERATE (3)

**MD1: No GroupNorm-without-noise control for the "architectural change dominates" claim**

§5.3: "the dominant performance cost is the architectural change (BatchNorm → GroupNorm conversion and per-sample gradient isolation) rather than the noise itself." This is inferred from the small marginal effect of increasing σ. But without a FedAvg+GroupNorm+σ=0 control, the 20 pp drop could equally be from gradient clipping, the GN×federation interaction, or per-sample isolation mechanics.

**Fix:** Either add the control result if available, or weaken to: "The small marginal effect of σ variation (1.5 pp across 4× noise increase) suggests the privacy cost is dominated by architectural constraints rather than noise injection itself, though we have not isolated this via a noise-free GroupNorm control."

---

**MD2: Fine-tuning baseline may be unfairly weak**

Table 2 fine-tunes the full 7M-parameter DenseNet-121 on 10–100 studies with lr = 10⁻⁵ for 20 epochs. No layer freezing, weight decay, or learning rate warmup is mentioned. At N=10 (likely ~50–150 slices), fitting all parameters will catastrophically forget. Standard few-shot protocols freeze early layers.

This doesn't invalidate CORAL's advantage (zero labels is genuinely valuable), but overstates the supervised baseline's weakness.

**Fix:** Add one sentence: "We note that stronger fine-tuning protocols (layer freezing, cosine scheduling) could narrow this gap, though they would still require the annotation effort that CORAL avoids entirely."

---

**MD3: "Three FL aggregation strategies" (abstract) — FedBN is not an aggregation strategy**

FedAvg and FedProx aggregate all parameters differently; FedBN selectively excludes BN layers from aggregation. Conflating all three as "aggregation strategies" is imprecise.

**Fix:** "three FL training strategies" or "three FL approaches."

---

### MINOR (6)

**m1: Proxy A-distance computation unspecified.** "The proxy A-distance between domains is 1.90" — what classifier, what features, what train/test split for the discriminator? One parenthetical would suffice: "(linear SVM on penultimate-layer features, following Ben-David et al.)."

**m2: JSD = 0.010 meaning unclear.** "shift resides in learned feature representations rather than raw intensity distributions (JSD = 0.010)" — JSD of what distributions? If raw pixel histograms, state so explicitly.

**m3: Grad-CAM model unspecified (Figure 3 caption).** Caption says "Grad-CAM heatmaps on RSNA CT slices" but doesn't say which model/layer. The text says "baseline model" — put "(Baseline DenseNet-121, final conv block)" in the caption.

**m4: Double-blind compliance.** AfricAI is double-blind. Ensure the submission version removes author names, affiliations, and the CHPC acknowledgement (identifies the country/institution).

**m5: Single-run FL comparisons interpreted as meaningful differences.** Discussion: "FedProx provides no measurable benefit over FedAvg" based on 0.9776 vs 0.9773 — a 0.0003 difference that is certainly within run-to-run variance. Add "within single-run variance" or similar.

**m6: α = 0.1 uses 4 effective clients (one excluded).** Table 4 should note "(K_eff = 4)" for comparability with the 5-client rows.

---

## Presentation

- Writing is clear and well-structured for the page budget. No padding.
- Figures are informative (t-SNE, FL partition, convergence, Grad-CAM) — good use of visual space.
- The 20-citation reference list is well-calibrated for a short paper.
- One structural note: §2 (Clinical Context) overlaps slightly with §1 (Introduction) — both mention the 34% rate and radiologist scarcity. Consider merging for page budget.

---

## Summary of Required Changes

| Priority | Issue | Effort |
|----------|-------|--------|
| MAJOR | M1: Fix/explain identical ε across σ | Medium |
| MAJOR | M2: Soften CORAL "improves" language | Low (wording) |
| MODERATE | MD1: Weaken GN-dominance claim | Low (one sentence) |
| MODERATE | MD2: Acknowledge weak fine-tuning baseline | Low (one sentence) |
| MODERATE | MD3: "aggregation strategies" wording | Trivial |
| MINOR | m1–m6 | All trivial |

---

## Verdict

**Accept with Minor Revisions.**

The paper addresses a genuine deployment gap with systematic experimentation and honest reporting. The DA negative results (why DANN/SHOT/TENT/CoTTA fail for scanner shift) plus the fine-tuning comparison are a solid workshop contribution even if CORAL's positive result is not yet statistically confirmed. The FL results are compelling (0.9776 under extreme non-IID). The DP section shows the current cost of formal privacy, which is useful even if discouraging.

The MAJOR issues are about precision (correct ε, honest language) not methodology. With those fixes, this is a strong AfricAI contribution — well-contextualised for African healthcare, technically sound, and appropriately scoped as a feasibility study.
