# Cross-Consistency Audit

**Documents audited:**
- **Paper 1** (P1): AfricAI 2026 — "Towards Privacy-Preserving Multi-Site ICH Detection for South African Telestroke Networks" (`papers/africai2026/main.pdf`, 13 pp)
- **Paper 2** (P2): SACAIR 2026 — "Domain Adaptation for Cross-Site ICH Detection" (`papers/sacair2026/main.pdf`, 16 pp)
- **Thesis** (T): MSc thesis, Chapters 6 & 10 (`thesis/main.pdf`)

**Auditor:** Internal consistency review
**Date:** 2026-05-27

---

## Task 1: Numerical Consistency Table

### 1.1 Core ML Results

| Metric | P1 (AfricAI) | P2 (SACAIR) | Thesis (Ch6) | Consistent? |
|--------|--------------|-------------|--------------|-------------|
| DenseNet-121 params | — (not stated in methods; Table 1 of P2 cited) | **8.0M** | **7.0M** (p.88) | **NO** — ~1M discrepancy |
| RSNA any-ICH AUROC | 0.975 | 0.975 | 0.975 [0.974, 0.976] | YES |
| RSNA macro AUROC | — | — | 0.973 | N/A (not in papers) |
| RSNA slices | 752,803 | 752,803 | 752,803 | YES |
| RSNA patients total | — | 18,938 | 18,938 | YES |
| RSNA training patients | 13,256 | 13,256 | 13,256 | YES |
| CQ500 studies | 322 | 322 (134+, 188−) | 322 (134+, 188−) | YES |
| CQ500 baseline AUROC | 0.832 | 0.832 | 0.832 | YES |
| ResNet-50 RSNA | — | 0.900 | 0.900 | YES |
| ResNet-50 CQ500 | — | 0.856 | 0.856 | YES |
| EfficientNet-B3 RSNA | — | 0.974 | 0.974 | YES |
| EfficientNet-B3 CQ500 | — | 0.833 | 0.833 | YES |
| ResNet-50 params | — | 25.6M | — | N/A |
| EfficientNet-B3 params | — | 12.2M | — | N/A |

### 1.2 Domain Adaptation Results

| Metric | P1 (AfricAI) | P2 (SACAIR) | Thesis §6.9 | Consistent? |
|--------|--------------|-------------|-------------|-------------|
| CORAL AUROC | 0.842 (+1.0 pp) | 0.842 (+1.0 pp) | 0.842 (+1.0 pp) | YES |
| DANN AUROC | 0.822 (−1.0 pp) | 0.822 (−1.0 pp) | 0.822 (−1.0 pp) | YES |
| SHOT AUROC | 0.795 (−3.7 pp) | 0.795 (−3.7 pp) | 0.795 (−3.7 pp) | YES |
| TENT AUROC | 0.832 (±0.0 pp) | 0.832 (0.0 pp) | 0.832 (0.0 pp) | YES |
| CoTTA AUROC | 0.832 (±0.0 pp) | 0.832 (0.0 pp) | 0.832 (0.0 pp) | YES |
| CORAL CI | [0.793, 0.889] | — | — (not computed for DA) | N/A |
| Baseline CI | [0.782, 0.881] | — | — | N/A |
| Fine-tune N=10 | 0.742 | 0.742 | 0.742 | YES |
| Fine-tune N=50 | 0.767 | 0.767 | 0.767 | YES |
| Fine-tune N=100 | 0.795 | 0.795 | 0.795 | YES |
| Fine-tune N=322 | 1.000 | 1.000 | 1.000 | YES |
| Proxy A-distance | 1.90 | 1.90 | — | YES (between papers) |
| JSD | 0.010 | 0.010 | — | YES (between papers) |

### 1.3 Window Ablation

| Configuration | P1 | P2 | Thesis | Consistent? |
|---------------|----|----|--------|-------------|
| Brain only | — | 0.808 | 0.808 | YES |
| Brain + Subdural | — | 0.859 | 0.859 | YES |
| Full (3 windows) | — | 0.975 | 0.975 | YES |

### 1.4 Federated Learning Results

| Metric | P1 (AfricAI) | Thesis §6.10 | Consistent? |
|--------|--------------|--------------|-------------|
| FedAvg AUROC | 0.9776 | 0.9776 | YES |
| FedAvg best round | 4 | 3–4 | **MINOR** — P1 picks round 4; thesis says "rounds 3–4" |
| FedProx AUROC | 0.9773 | 0.9773 | YES |
| FedBN AUROC | 0.9741 | 0.9741 | YES |
| FedAvg + DP (σ=0) | 0.9776 | — (not in table) | N/A |
| FedAvg Δ vs centralised | **−0.3 pp** | **+0.3 pp** | **NO — SIGN ERROR IN P1** |
| FedProx Δ vs centralised | **−0.3 pp** | **+0.2 pp** | **NO — SIGN ERROR IN P1** |
| FedBN Δ vs centralised | **−0.9 pp** | **−0.1 pp** | **NO — MAGNITUDE ERROR IN P1 (10× too large)** |
| Centralised baseline | 0.975 | 0.975 | YES |
| α=0.5 prevalence range | 9.7%–96.6% | 9.7%–96.6% | YES |
| α=0.1 prevalence range | 0.0%–78.7% | 0.0%–78.7% | YES |
| α=0.1 AUROC | 0.9739 | 0.9739 | YES |
| α=0.1 Δ | **−1.1 pp** | **−0.1 pp** | **NO — MAGNITUDE ERROR IN P1 (10× too large)** |
| α=1.0 AUROC (P1) | 0.9779 | — | — |
| α=10.0 AUROC (Thesis) | — | 0.9779 | **POSSIBLE MISLABEL** — see §1.6 |

### 1.5 DP-SGD Results

| Metric | P1 (AfricAI) | Thesis §6.10.4 | Consistent? |
|--------|--------------|----------------|-------------|
| σ=0 (clip-only) | 0.9776 | — (presented differently) | PARTIAL — thesis separates non-private FedAvg (BN) from DP runs (GN) |
| σ=0.5 | NOT REPORTED | 0.7813 (ε=4.63) | **MISSING FROM P1** |
| σ=1.0 | NOT REPORTED | 0.7736 (ε=4.63) | **MISSING FROM P1** |
| σ=2.0 | NOT REPORTED | 0.7666 (ε=4.63) | **MISSING FROM P1** |

### 1.6 Specific Numerical Discrepancies Requiring Resolution

**Issue 1: DenseNet-121 parameter count (7.0M vs 8.0M)**
- P2 Table 1: 8.0M
- Thesis p.88: 7.0M
- Reality: Standard DenseNet-121 = 7,978,856 params (with 1000-class ImageNet head). With custom 6-class ICH head (1024×6 + 6 = 6,150 params replacing 1024×1000 + 1000 = 1,025,000), total ≈ 6.96M. So "7.0M" is more accurate for the actual deployed model; "8.0M" is the standard architecture specification.
- **Fix:** Pick one and use consistently. Recommend "~7.0M" with footnote that standard DenseNet-121 is 8.0M (the 6-class head reduces this).

**Issue 2: FedAvg Δ sign and FedBN Δ magnitude (Paper 1)**
- P1 computes all Δ values incorrectly. FedAvg 0.9776 is ABOVE centralised 0.975 (= 0.9750), so Δ = +0.26 pp ≈ +0.3 pp. Paper reports −0.3 pp.
- FedBN: 0.9741 − 0.9750 = −0.09 pp ≈ −0.1 pp. Paper reports −0.9 pp (10× too large).
- α=0.1: 0.9739 − 0.9750 = −0.11 pp ≈ −0.1 pp. Paper reports −1.1 pp (10× too large).
- The thesis was explicitly corrected (per project memory: "FedAvg 0.9776 falls WITHIN centralised CI — statistically indistinguishable, not '0.3pp below'"). The paper was NOT updated.
- **Fix:** Recalculate all Δ values in P1. Replace −0.3 with +0.3 for FedAvg, +0.2 for FedProx, −0.1 for FedBN, −0.1 for α=0.1.

**Issue 3: α=1.0 vs α=10.0 (Paper 1 vs Thesis)**
- P1 Table 5 reports α=1.0 with AUROC 0.9779.
- Thesis Table 6.14 reports α=10.0 with AUROC 0.9779.
- Project memory shows: α=1.0 → 0.9779 (5 rounds); α=10.0 → 0.9775 (1 round).
- Hypothesis: The thesis Table 6.14 may contain the α=1.0 result mislabeled as α=10.0, OR the prevalence range shown (29.9%–94.0%) corresponds to one of these α values and can disambiguate.
- **Fix:** Verify which α produced prevalence 29.9%–94.0%. If it's α=1.0 → thesis table has wrong α label. If it's α=10.0 → thesis has wrong AUROC (should be 0.9775).

**Issue 4: FPR claim exists only in P1 with no statistical support**
- P1: "At 95% sensitivity, CORAL reduces FPR from 42% to 38%."
- Thesis: No corresponding claim. The thesis does not report operating-point FPR for DA.
- This claim cannot be cross-verified against the thesis.

---

## Task 2: Textual Overlap and Self-Plagiarism Risk

### 2.1 Near-Identical Content Between Paper 1 and Paper 2

| Section | P1 location | P2 location | Overlap level |
|---------|-------------|-------------|---------------|
| Baseline model description | §4.1 (3 sentences) | §3.1 (paragraph) | HIGH — same facts, very similar phrasing |
| CT window specifications | §4.1 (inline) | §3.1 (bullet list) | HIGH — identical numbers (W:80/L:40, W:200/L:80, W:2800/L:600) |
| DA results table | Table 1 (5 methods) | Table 3 (5 methods + fine-tune) | **IDENTICAL** — same numbers, same format |
| t-SNE figure | Figure 1 (single panel) | Figure 1a (left panel) | **SAME VISUALIZATION** — identical plot |
| CORAL analysis paragraph | §5.1 (paragraph) | §5.1 (expanded) | HIGH — P1 is a compressed version of P2's analysis |
| Fine-tuning comparison | Table 2 + paragraph | Table 4 + paragraph | **IDENTICAL NUMBERS** — same table, same analysis |
| Domain shift characterisation | §5.1 (2 sentences: d_A=1.90, JSD=0.010) | §3.2 (full subsection with equations) | MODERATE — P1 states results only; P2 derives them |
| CQ500 dataset description | §5.1 (1 sentence) | §4.1 (paragraph) | LOW — different level of detail |

### 2.2 Self-Plagiarism Risk Assessment

**Between P1 and P2 (HIGH RISK):**
The DA results table, t-SNE figure, and fine-tuning comparison appear in BOTH papers with identical content. If both are submitted to MICCAI-satellite/SACAIR and both are published, this constitutes dual publication of the same experimental results. The fine-tuning comparison (Table 2 in P1, Table 4 in P2) is word-for-word identical in both numbers and analysis text.

**Between Papers and Thesis (LOW RISK):**
MSc thesis chapters are generally not considered prior publication for conference purposes. South African universities typically allow students to extract conference papers from thesis work. However, both papers should cite the thesis if it is available (e.g., as a preprint or institutional repository deposit) by submission time.

### 2.3 Shared Figures

| Figure | P1 | P2 | Identical? |
|--------|----|----|------------|
| t-SNE of penultimate features | Fig 1 | Fig 1a | YES — same plot, same random seed, same colour scheme |
| HU intensity histogram | — | Fig 1b | Unique to P2 |
| FL convergence curves | Fig 2 | — | Unique to P1 |
| FPR comparison | Fig (implied) | — | Unique to P1 |
| Fine-tuning curve | — | Fig 3 (caption mismatch!) | Unique to P2 |

---

## Task 3: Salami-Slicing Risk Analysis

### 3.1 Content Decomposition

| Component | P1 (AfricAI) | P2 (SACAIR) | Overlap |
|-----------|--------------|-------------|---------|
| Architecture comparison (3 models) | — | Table 1 | P2 only |
| Window ablation | — | Table 2 | P2 only |
| Domain shift characterisation (JSD, d_A) | Brief (2 sentences) | Full (§3.2, equations, figure) | **P2 superset** |
| DA method comparison (5 methods) | Table 1 (results only) | §3.3–§5.1 (methods + full analysis) | **DUPLICATED RESULTS, P2 superset for methods** |
| Fine-tuning comparison | Table 2 | Table 4 | **IDENTICAL** |
| Federated learning (3 strategies) | §5.2, Table 3 | — | P1 only |
| Heterogeneity sweep (α) | Table 5 | — | P1 only |
| DP architecture readiness | §4.4, Table 3 row | — | P1 only |
| Deployment architecture | §6 | — | P1 only |
| SA hospital mapping | Table 4 | — | P1 only |

### 3.2 Verdict

**Salami-slicing risk: MODERATE-TO-HIGH.**

The papers share a common experimental core (the 5-method DA comparison yielding identical Table 1/Table 3 results). Paper 2 is a strict superset of Paper 1's DA content. The differentiation is:
- P1 = DA (compressed) + FL + deployment proposal
- P2 = DA (detailed, with equations and full method descriptions)

A reviewer who reads both papers would immediately recognise that the DA experiment is the same work reported twice. The mutual cross-citations ([10]/[11]) make this transparent, but the extent of result duplication goes beyond what "companion studies" typically implies.

### 3.3 Mitigating Factors
1. Different venues (MICCAI satellite vs SACAIR) with different audiences
2. Papers explicitly cross-reference each other
3. P1's contribution is the FL + deployment architecture (DA is context)
4. P2's contribution is the detailed DA methodology comparison (FL is future work)
5. Workshop papers at MICCAI satellites are generally not considered archival

### 3.4 Recommendations
- **If both are submitted simultaneously:** Clearly state in both cover letters that the other paper exists, share the same underlying experiments but have different foci, and specify which venue is the "primary" venue for each contribution.
- **Safest path:** Submit P2 (SACAIR) only if P1 (AfricAI) is not accepted, or vice versa. Alternatively, remove the full DA results table from P1 and refer readers to P2 for DA details, reporting only CORAL (the method used) without the full 5-method comparison.

---

## Task 4: Citation Dependency and "Under Review" References

### 4.1 Cross-Citation Map

| From | Cites | As | Content dependency |
|------|-------|----|--------------------|
| P1 | P2 | [10] "companion study" | Method selection justification ("CORAL was selected from a systematic comparison... detailed in [10]") |
| P1 | FL companion | [11] "companion study" | FL evaluation details ("FedAvg... as evaluated in detail in [11]") |
| P2 | P1 | — (not directly cited in text I read) | — |

### 4.2 Risk Assessment

**P1's dependency on P2 ([10]):** P1 justifies its choice of CORAL by appealing to an unpublished comparison paper. If P2 is rejected, P1's method-selection rationale becomes unverifiable. However, P1 ALSO reports its own DA results (Table 1), so the claim is partially self-contained.

**P1's dependency on [11] (FL companion):** This appears to be a separate FL-focused paper (possibly DeCaF 2026). If [11] is rejected or unpublished, P1's FL methodology relies solely on the 3-sentence §4.3 description + Table 3 results — which IS self-contained.

**Neither [10] nor [11] has a preprint link or DOI.** Reviewers cannot verify these references exist. Both are described as "under review" without venue or year.

### 4.3 Recommendations
- Add arXiv preprint links for [10] and [11] before submission, OR
- State explicitly: "submitted to [venue], 2026, not publicly available" OR
- Make P1 fully self-contained by adding one sentence per DA method explaining the hyperparameter choice (as recommended in the AfricAI review).

---

## Task 4b: Outdated or Missing Content in Papers vs Thesis

### 4b.1 Content Present in Thesis but Missing from Papers

| Content | Thesis location | Relevant to P1? | Relevant to P2? |
|---------|----------------|-----------------|-----------------|
| DP-SGD results (σ=0.5/1.0/2.0) | Table 6.15, Fig 6.16 | **YES** — paper title says "Privacy-Preserving" but reports no actual privacy results | No |
| Privacy budget (ε=4.63, δ=10⁻⁵) | §6.10.4 | **YES** — would transform §4.4 from "readiness" to actual contribution | No |
| DeLong tests for architecture comparison | Ch6 | No | **YES** — would provide statistical support for DenseNet-121 selection |
| Bootstrap CIs for DA experiments | §6.9.3 note: "not computed" | No | **YES** — thesis explicitly notes CIs not computed; papers should acknowledge this |
| Ensemble evaluation (4-seed, CQ500 0.8387) | §6.8.6 | No | Possibly (alternative UQ approach) |
| ECE calibration (0.031 → 0.012 after temp scaling) | §6.8.4 | No | No |
| FedBN monotonic degradation analysis (0.9741→0.9645) | §6.10.4 | **YES** — P1 reports only best-round; degradation pattern is clinically relevant | No |
| Source forgetting analysis (SHOT drops RSNA to 0.964) | §6.9.4 | No | **YES** — key safety finding not in P2's Table 3 |

### 4b.2 Content in Papers that is Outdated Relative to Thesis

| Issue | Paper(s) | Current thesis position | Severity |
|-------|----------|------------------------|----------|
| FedAvg described as "0.3 pp below centralised" | P1 abstract, Table 3, Table 5 | "+0.3 pp, within CI [0.974, 0.976]" — the thesis explicitly corrected this | **CRITICAL** — factual error in P1 |
| FedBN Δ = −0.9 pp | P1 Table 3 | −0.1 pp (thesis Table 6.13) | **CRITICAL** — factor-of-10 error |
| α=0.1 Δ = −1.1 pp | P1 Table 5 | −0.1 pp (thesis Table 6.14) | **CRITICAL** — factor-of-10 error |
| DP section (§4.4) presents σ=0 as the only result | P1 | Thesis has full σ=0.5/1.0/2.0 frontier | **MODERATE** — paper could include real DP results |
| "8.0M parameters" for DenseNet-121 | P1 (implied via [10]), P2 (Table 1) | 7.0M in thesis | **MINOR** — definition-dependent |
| RSNA Val/Test split: 2,841 each | P2 (§4.1) | Thesis uses same numbers | Consistent |
| Fine-tuning: lr=10⁻⁵, batch 16, 20 epochs | P1, P2 | Thesis matches | Consistent |

---

## Task 5: Top 10 Issues Ranked by Submission Risk

| # | Issue | Affected | Severity | Fix effort | Submission risk |
|---|-------|----------|----------|------------|-----------------|
| 1 | **FedAvg/FedBN/α Δ values all wrong in P1** — sign errors and 10× magnitude errors in Tables 3 & 5 | P1 | CRITICAL | 10 min | Reviewer computes Δ from reported AUROC → catches immediately → reject |
| 2 | **DA results table duplicated identically across P1 and P2** — same 5-method table with same numbers | P1 + P2 | HIGH | 30 min | If same reviewer sees both, or proceedings cross-check → dual publication flag |
| 3 | **P1 title says "Privacy-Preserving" but no privacy result exists** — σ=0 is not DP; thesis HAS real DP results that could be included | P1 | HIGH | 2–4 hours (add σ>0 results or soften title) | Reviewer flags title as misleading (already noted in review2.md) |
| 4 | **t-SNE figure is identical in both papers** — same plot, same data, same rendering | P1 + P2 | MODERATE | 20 min (regenerate with different seed/perplexity for one) | Plagiarism-detection tools may flag; same-reviewer scenario |
| 5 | **DenseNet-121 parameter count inconsistent** (7.0M thesis vs 8.0M papers) | P2 + Thesis | MODERATE | 5 min | External examiner or reviewer cross-referencing thesis catches this |
| 6 | **P1 abstract claims CORAL "improves" without statistical significance hedge** — thesis explicitly notes CIs overlap | P1 | MODERATE | 5 min (add "though not statistically significant") | Already flagged in both reviews; standard reviewer catch |
| 7 | **[10] and [11] unpublished with no preprint/DOI** — method-selection rationale is unverifiable | P1 | MODERATE | Variable (deposit preprints, or make P1 self-contained) | Reviewer may discount claims that depend on unverifiable sources |
| 8 | **P2 Figure 3 caption mismatch** — caption says "fine-tuning performance curve" but figure shows domain shift bars (per SACAIR review) | P2 | MODERATE | 5 min | Easy reviewer catch → "careless submission" impression |
| 9 | **P1 page count: 13 pp vs AfricAI limit of 8+2 pp** — 3 pages over | P1 | HIGH | 2–4 hours (cut/compress) | Desk reject if not fixed before submission |
| 10 | **α=1.0 vs α=10.0 label discrepancy** between P1 and thesis | P1 + Thesis | MINOR | 15 min (verify from raw logs) | Only catchable if examiner cross-references both documents |

---

## Task 6: Submission Decisions and Recommendations

### 6.1 Paper 1 (AfricAI) — Deadline: 1 July 2026 (~5 weeks)

**Current state:** NOT submission-ready. Contains critical numerical errors and is 3 pages over the page limit.

**Required fixes (before submission):**
1. ~~CRITICAL~~ Fix ALL Δ values in Tables 3 and 5 (sign errors, magnitude errors). ~10 min.
2. ~~CRITICAL~~ Cut paper from 13 pp to 8+2 pp. Options:
   - Remove full DA results table (replace with: "CORAL was selected as the only method to improve over baseline in a 5-method comparison [10]; other methods either degraded (DANN −1.0 pp, SHOT −3.7 pp) or produced no change (TENT, CoTTA).")
   - Remove Table 2 (fine-tuning comparison) or compress to inline text
   - Condense §6 (deployment architecture) to 1 paragraph
   - Remove Table 4 (client mapping) — move to supplementary or inline
3. ~~HIGH~~ Either add real DP results (σ≥0.5) from thesis, or soften title to remove "Privacy-Preserving" and demote §4.4 to one sentence.
4. ~~MODERATE~~ Add statistical significance hedge to abstract CORAL claim.
5. ~~MODERATE~~ Make [10]/[11] verifiable (arXiv deposit or self-contained method description).

**Estimated fix time:** 6–10 hours (dominated by page compression).

**Recommendation:** SUBMIT with fixes. The FL + deployment architecture is a genuine contribution for AfricAI's Africa-focused audience. The page-cutting will force removal of duplicated DA content, which also resolves the overlap issue with P2.

### 6.2 Paper 2 (SACAIR) — Deadline: 17 August 2026 (~12 weeks)

**Current state:** Near submission-ready. No critical numerical errors. One figure-caption mismatch.

**Required fixes:**
1. ~~MODERATE~~ Fix Figure 3 caption (swap to match actual figure content).
2. ~~MODERATE~~ Resolve DenseNet-121 parameter count (7.0M or 8.0M — pick one, be consistent with thesis).
3. ~~MINOR~~ Add note that DA results are single-run (no CIs), consistent with thesis §6.9.3.
4. ~~MINOR~~ Add RSNA validation AUROC for SHOT (0.964, source forgetting) — this is a key safety finding from the thesis that strengthens P2's analysis.
5. ~~MINOR~~ Remove or regenerate t-SNE figure to differentiate from P1 (different perplexity or random seed).

**Estimated fix time:** 2–3 hours.

**Recommendation:** SUBMIT. This paper is the stronger of the two as a standalone contribution. The detailed methodology, negative-results analysis, and domain-shift characterisation are well-suited to SACAIR's methodological focus. Wait for P1 acceptance decision before finalising P2's cross-reference to avoid citing a rejected paper.

### 6.3 Overlap Resolution Strategy

**If both are submitted simultaneously:**
- Remove the full 5-method DA table from P1 (AfricAI). Report only CORAL as the chosen method with a 1-sentence justification + reference to P2.
- Keep the full DA table and analysis in P2 (SACAIR) only.
- Regenerate the t-SNE figure with a different random seed for one paper.
- In P1's cover letter, disclose P2's existence and explain the complementary foci.
- In P2's cover letter, disclose P1's existence.

**If submitting sequentially (P1 first due to earlier deadline):**
- Submit P1 to AfricAI with compressed DA content (1 July).
- If P1 is accepted: P2 can reference a published P1 instead of "under review."
- If P1 is rejected: P2 can absorb the FL content into a future work section, becoming a more comprehensive standalone paper.

### 6.4 Thesis Consistency Checklist

Before thesis submission, verify:
- [ ] DenseNet-121 parameter count is consistent across thesis text and any papers cited
- [ ] Table 6.14 α=10.0 label is correct (or should be α=1.0 based on actual experiment)
- [ ] Any DA bootstrap CIs are either reported or explicitly stated as "not computed" (currently correct)
- [ ] FL Δ values use consistent sign convention (currently correct: positive means above centralised)

---

## Summary

The most urgent issue is **Paper 1's systematic Δ-value errors** (Tables 3 and 5), which are trivially catchable by any reviewer who subtracts the reported AUROC values. These were corrected in the thesis during a prior review pass but the paper was never updated. Fix these before any other work.

The second-most-urgent issue is **Paper 1's page count** (13 pp vs 8+2 pp limit), which will cause a desk reject. Cutting content also resolves the DA-duplication concern.

Paper 2 is in substantially better shape and needs only minor corrections (figure caption, parameter count consistency). Its later deadline (12 weeks) provides comfortable buffer.
