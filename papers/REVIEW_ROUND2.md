# Fresh Review Round 2 — All 4 Papers

**Date:** 2026-06-30

---

## MLCN (deadline Jul 8) — 9 pages

### Fatal
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| F1 | Macro AUROC 0.973 doesn't match table: (0.957+0.984+0.993+0.965+0.962)/5 = 0.9722 → rounds to 0.972, not 0.973. Cascades to 16.5pp → 16.4pp | Table 1, abstract, 6+ locations | Verify from CSV; fix all instances |
| F2 | Patient split doesn't sum: 13,257+2,841+2,843 = 18,941 ≠ 18,938 (3-patient discrepancy) | Section 3.1 line 53 | Check code, fix counts |

### Major
| # | Issue | Fix |
|---|-------|-----|
| M1 | Brain+subdural DROPS IPH (0.925→0.893) and IVH (0.974→0.942) — not discussed | Add paragraph discussing these drops |
| M2 | SAH +15.8pp improvement completely unmentioned | Add SAH discussion |
| M3 | CQ500 AUROC metric ambiguous — "Any" or macro? | Clarify in Table 2 header |
| M4 | "Near-chance" overclaiming for 0.649/0.687 (chance is 0.500) | Replace with "clinically inadequate" |
| M5 | No statistical significance testing between architectures | Add DeLong or note as descriptive |
| M6 | 5 epochs with no convergence evidence | Add note or learning curve |

### Moderate
| # | Issue | Fix |
|---|-------|-----|
| m1 | Ganin2016 bib: @inproceedings but JMLR is a journal | Change to @article |
| m2 | "Any" AUROC = macro AUROC (0.808) for brain-only — suspicious coincidence | Verify or footnote |
| m3 | ResNet-50 epidural 0.771 cited in text but not in any table | Add source or qualify |
| m4 | Only 1 post-2022 ref (Saab2024 arXiv) | Add 2-3 more recent refs |
| m5 | "Low-resource settings" motivation never followed up | Remove or add deployment discussion |
| m6 | Red/green color scheme in Figure 1 (colorblind-unfriendly) | Use blue/orange palette |

---

## MIRASOL (deadline Jul 15) — 10 pages

### Fatal
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| F1 | "100% correct" claim in abstract — never demonstrated. Table 2 shows 62.9% agreement, not correctness against a gold standard | Abstract, conclusion | Add correctness evaluation OR rephrase |
| F2 | "Leading cause of DALYs in SSA" — incorrect. Stroke is leading *neurological* cause, not overall | Abstract line 25 | Change to "a leading cause" or "leading neurological cause" |

### Major
| # | Issue | Fix |
|---|-------|-----|
| M1 | "Class C medical devices" is SAHPRA-specific (South Africa) — anonymization breach | Replace with generic "moderate-to-high-risk" |
| M2 | Labovitz2010 unused in bib; key says 2010 but year is 2020 | Remove from bib |
| M3 | Only 13 refs — too few. Missing DAWN, DEFUSE-3, scoring tool citations | Add 4-6 references |
| M4 | LAMS AUROC 0.79 cited to Nazliel2008 — may not be in that paper | Verify or fix citation |
| M5 | No CIs or statistical tests on 35 synthetic cases | Add binomial CIs or acknowledge |

### Moderate
| # | Issue | Fix |
|---|-------|-----|
| m1 | Benefit model params "derived from" Emberson — they're curve-fits, not direct values | Change to "calibrated to data from" |
| m2 | Transfer engine k=0.005 vs standard engine k=0.002 — different decay constants unexplained | Explain or reconcile |
| m3 | "Ten-step pipeline" but only 5 steps listed | List all 10 or change wording |
| m4 | Screening/follow-up engines (Section 3.4): 5 scoring tools named, none cited | Add citations |
| m5 | Table 1 column headers ambiguous (onset vs transport) | Clarify axes |
| m6 | 62.9% agreement presented before clinical rationale — misleading framing | Restructure paragraph |
| m7 | Flowchart labels too small for print | Increase font size |

---

## SWITCH+ (deadline Jul 17) — 9 pages

### Fatal
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| F1 | Grinsztajn2022 misrepresented: paper says tree-based beats DL, NOT that linear beats tree-based | Discussion line 155 | Fix citation usage or remove |

### Major
| # | Issue | Fix |
|---|-------|-----|
| M1 | LACS grouped as "posterior circulation" — clinically wrong (LACS is small-vessel, not posterior) | Relabel subgroups |
| M2 | Decision threshold for sensitivity/specificity never stated | State threshold in methods |
| M3 | Feature count 17 doesn't reconcile with listed encoding (10 vars → 15 or 18, not 17) | Explain encoding details |
| M4 | No CIs for PLAN/iScore in Table 1 (all dashes) | Add bootstrap CIs |
| M5 | No references from 2023-2025 (stale for 2026 submission) | Add 2-4 recent refs |

### Moderate
| # | Issue | Fix |
|---|-------|-----|
| m1 | Score directionality not mentioned (PLAN/iScore: higher=worse) | Add clarification sentence |
| m2 | AUPRC bolding wrong: XGBoost 0.861 > LR 0.860 but LR is bolded | Fix bolding |
| m3 | PLAN implementation may be simplified — not acknowledged | Add approximation note |
| m4 | Permutation importance per one-hot column, not per original variable | Note limitation |
| m5 | "Accuracy" listed in methods but never reported | Remove from list or report |
| m6 | Saposnik2019 unused in bib (also year mismatch: key=2019, year=2016) | Remove |

---

## DeCaF (deadline Jul 24) — 10 pages

### Fatal
| # | Issue | Location | Fix |
|---|-------|----------|-----|
| F1 | Table 2: `{lcccc}` declares 5 columns but only 4 used | line 158 | Change to `{lccc}` |
| F2 | Table 4 caption claims "All results within or near CI [0.974, 0.976]" — false (0.9779 and 0.9739 are both outside) | line 212 | Rewrite caption |

### Major
| # | Issue | Fix |
|---|-------|-----|
| M1 | No CIs or statistical tests on any result — single-run, single-seed | Add bootstrap CIs or multi-seed |
| M2 | FedAvg (0.9776) EXCEEDS centralised (0.975) — not explained | Acknowledge and explain (implicit regularisation) |
| M3 | Figures fl_partition.pdf and fl_convergence.pdf are byte-identical to AfricAI | Re-render independently |
| M4 | 3 unused bib entries: VanWijk2021, POPIA2013, Yan2023 (SA-specific ones risk de-anonymization) | Remove all 3 |
| M5 | Zero cited refs from 2023-2025 | Add 3-5 recent FL refs |

### Moderate
| # | Issue | Fix |
|---|-------|-----|
| m1 | DP contribution weak — only σ=0 tested | Reframe as "DP-readiness" |
| m2 | FedAvg R5 drop (0.9776→0.9766) not discussed | Add sentence about early stopping |
| m3 | "Most common neurological emergency" — ICH is not (ischaemic stroke is) | Fix to "critical" or "time-sensitive" |
| m4 | Deployment Context section overlaps with AfricAI framing | Shorten or fold into Practical Implications |
| m5 | Best Round = 4 in Table 2 but convergence table shows R3=R4=0.9776 → should be "3–4" | Fix |
| m6 | FLOWER should be "Flower" (title case) | Fix |

---

## CROSS-PAPER ISSUES

1. **DeCaF↔AfricAI overlap**: Byte-identical figures, identical result numbers. DeCaF is now differentiated by convergence angle but figures must be re-rendered and unused SA-specific bib entries removed.
2. **Reference staleness**: All 4 papers lack 2023-2025 references. Universal issue.
3. **Color accessibility**: MLCN and SWITCH+ figures use red/green palettes.

---

## FIX PRIORITY (by deadline)

### MLCN (Jul 8) — 2 fatal, 6 major
1. F1: Verify macro AUROC from CSV (0.972 vs 0.973)
2. F2: Fix patient split sum
3. M1: Discuss IPH/IVH drops
4. M2: Discuss SAH improvement
5. M3: Clarify CQ500 metric
6. M4: Fix "near-chance"
7. m1: Fix Ganin2016 bib type

### MIRASOL (Jul 15) — 2 fatal, 5 major
1. F1: Fix "100% correct" claim
2. F2: Fix DALY claim
3. M1: Fix "Class C" anonymization
4. M2: Remove unused Labovitz2010
5. M3: Add references (DAWN, DEFUSE-3, scoring tools)
6. m1: Fix "derived from" → "calibrated to"

### SWITCH+ (Jul 17) — 1 fatal, 5 major
1. F1: Fix Grinsztajn misrepresentation
2. M1: Fix LACS classification
3. M2: State decision threshold
4. M3: Explain 17-feature encoding
5. m2: Fix AUPRC bolding
6. m6: Remove unused Saposnik2019

### DeCaF (Jul 24) — 2 fatal, 5 major
1. F1: Fix table column count
2. F2: Fix Table 4 caption
3. M4: Remove unused bib entries
4. M3: Re-render shared figures
5. M2: Explain FedAvg > centralised
6. m5: Fix Best Round to "3–4"
