# Thesis Audit — Master Punch List

**Date:** 2026-05-18
**Scope:** Full thesis (Chapters 1–11)
**Standard:** Distinction-level MSc, Stellenbosch University

---

## CRITICAL (Examiner will flag — must fix before submission)

### Cross-Chapter Consistency

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| C1 | **ResNet-50 vs DenseNet-121 identity crisis** | Ch5 L333, Ch10 L107, Ch11 L17 | Chapters 5, 10, 11 present ResNet-50 as the primary ICH model at "AUROC 0.973." Actual ResNet-50 AUROC is 0.900. The 0.973/0.975 figure belongs to DenseNet-121. This is a systematic attribution error across 3 chapters. |
| C2 | **Domain shift 0.117 attributed to wrong model** | Ch5 L333, Ch8 L983 | "0.117 AUROC drop" = 0.973 - 0.856, which is the DenseNet-121 baseline minus ResNet-50 CQ500. The actual ResNet-50 drop is 0.044 (0.900→0.856). DenseNet-121 drop is 0.143 (0.975→0.832). Neither matches 0.117. |
| C3 | **Test count inconsistency** | Ch9 L174 vs Ch10 L327 | Chapter 9: "1,024 tests." Chapter 10: "2,011 tests." Same test suite — one is wrong. |
| C4 | **Coverage inconsistency** | Ch9 L174 vs Ch10 L361 | Chapter 9: "86% coverage." Chapter 10: "90% coverage." Must reconcile. |

### Chapter 4

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| C5 | **Table label `tab:2.1` in Ch4** | Ch4 L44 | EVT trials table is physically in Ch4 but labelled with Ch2 prefix. PDF will display wrong table number. Change to `tab:4.1`. |
| C6 | **Rhetorical fragment opening** | Ch4 L26-27 | "A single intravenous bolus instead of a 60-minute infusion: that is the practical advantage..." — journalistic prose, not academic. Rewrite. |

### Chapter 5

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| C7 | **ResNet-50 described as binary-only** | Ch5 L333 | "binary classification (any ICH vs no ICH)" — but the model is multi-label with six-output sigmoid. Direct factual error. |
| C8 | **CI bounds don't match Ch6** | Ch5 L333 | States "[0.972, 0.974]" — Ch6 reports [0.9717, 0.9739] for ResNet-50 and [0.974, 0.976] for DenseNet-121 any-ICH. Neither matches. |

### Chapter 6

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| C9 | **Feature vector dimension 3× inconsistency** | Ch6 L26/L80/L350 | Stated as "~20" (L26), "56" (L80), "~60" (L350) within the same chapter. |
| C10 | **Class prevalence wrong** | Ch6 L31 | States "~38% positive rate" but dataset is ~15% positive per L78 ("85% negative"). |
| C11 | **Broken figure paths** | Ch6 L358, L378 | `feature_importance.pdf` and `calibration.pdf` missing `figures/` prefix — will fail to compile. |
| C12 | **Non-existent figure directory** | Ch6 L535, L547 | `phase-c-aleatoric/uncertainty_decomposition.pdf` and `selective_prediction.pdf` — directory doesn't exist at thesis-relative path. |

### Chapter 8

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| C13 | **`Seiffge` citation key missing** | Ch8 L34 | Referenced in tPA eligibility table but doesn't exist in references.bib. |
| C14 | **Systematic section label off-by-one** | Ch8 L4, L489, L577-885 | Intro references `sec:8.6`–`sec:8.11` but actual `\label{}` definitions are shifted by one. All evaluation cross-references produce `??` in PDF. |
| C15 | **Duplicate `\label{sec:8.5.x}` blocks** | Ch8 L468 vs L496 | Telestroke and Synthetic Case Set subsections both use `sec:8.5.1`–`sec:8.5.4`. |

### Chapter 9

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| C16 | **Section ordering bug** | Ch9 L167 | Section 9.9 physically precedes 9.8 in source. LaTeX will number them in document order, breaking all cross-references. |

### Chapter 11

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| C17 | **5 missing bib entries** | Ch11 various | `Wang2025` (L91, L142), `Holodinsky2022` (L142), `Aranda-Jan2014` (L453), `Benjamin2012` (L296), `Lyden2001` (L270) — none exist in references.bib. |

---

## MAJOR (Weakens thesis noticeably — fix before submission)

### Structural

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| M1 | **Ch5 promises temperature scaling; Ch6 says "not performed"** | Ch5 L380, Ch6 L366-383 | Chapter 5 states "applies temperature scaling on CQ500"; Chapter 6 explicitly says "this analysis was not performed." |
| M2 | **Ch8 has no Summary section** | Ch8 end | 1,200-line chapter covering 6 engines with no concluding synthesis or hand-off to Ch9. |
| M3 | **Ch8 intro says "four engines" — six exist** | Ch8 L4 | Count is wrong. |
| M4 | **Ch6 Summary labelled `sec:6.13` but appears after 6.16** | Ch6 L721 | LaTeX will assign it section number 6.17+, making all `\ref{sec:6.13}` cross-references wrong. |
| M5 | **Ch10 Section 10.11 after Summary** | Ch10 L362 | Substantive content placed outside chapter structure. Move before Summary. |
| M6 | **Ch8 duplicate paragraph** | Ch8 L48-54 | Implementation subsection repeats intro verbatim. |
| M7 | **CQ500 subset not justified** | Ch5 L309, Ch6 L82 | Ch5 says "491 CT scans"; Ch6 uses 322. No explanation for subset selection. |

### Missing References / Wrong Citations

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| M8 | **Ch11 systemic plain-text citations** | Ch11 7+ locations | van Zyl, Duvekot×3, Wang×2, Holodinsky, O'Meara, Perez de la Ossa — all without `\cite{}` commands. |
| M9 | **Ch4 neurologist figures outdated** | Ch4 L133 | "~200 neurologists" cited only to Bryer2011 (2010 data). US/Germany comparisons uncited. |
| M10 | **Ch8 `sec:ch6-ist` undefined** | Ch8 L954 | Label doesn't exist anywhere. Produces `??`. |
| M11 | **Ch8 `ch:system-design` undefined** | Ch8 L968 | Label doesn't exist. Produces `??`. |
| M12 | **Ch3 DWI sensitivity cited to wrong paper** | Ch3 L103 | "DWI sensitivity >90%" attributed to Thomalla2018 (WAKE-UP trial), which is about DWI-FLAIR mismatch. |

### Content Gaps

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| M13 | **Ch7 no SA return in results/analysis** | Ch7 §7.4-7.5 | ISLES results presented without connecting back to SA deployment context. Add one paragraph. |
| M14 | **Ch10 Python version contradiction** | Ch10 L46 vs L239 | States both "Python 3.14" and "Python 3.11" in the same chapter. |
| M15 | **Ch10 `DecisionResult` enum mismatch** | Ch10 L268 | Text shows `"tpa", "evt", "both", "neither"` — actual implementation uses `tpa_only, evt_only, bridging, conservative, defer`. |
| M16 | **Ch8 RACE AUROC inconsistency** | Ch8 L108 vs L125 | Text says 0.83; table says 0.81. |
| M17 | **Ch6 "all four models" — should be six** | Ch6 L167 | Stale draft count predating DenseNet-121 and EfficientNet-B3 addition. |
| M18 | **Ch2 MixUp forward reference wrong chapter** | Ch2 L104 | Points to `\ref{ch:ischaemic}` (Ch7) but MixUp may have been trialled on RSNA (Ch6). Verify. |
| M19 | **Ch4 "But the generalisability..."** | Ch4 L39 | Opening sentence with "But" — weak academic register. |

### Framing / Arc

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| M20 | **Ch2 has zero SA context** | Ch2 entire | No connection to SA deployment constraints. Add 1–2 sentences in intro. |
| M21 | **Ch2 no hand-off to Ch3** | Ch2 §2.7 end | Summary lists deferred topics but doesn't name next chapter. |

---

## WRITING QUALITY (Prose register issues)

| # | Issue | Location | Detail |
|---|-------|----------|--------|
| W1 | **Ch6 §6.1 entire section in docstring register** | Ch6 L11-64 | Reads as code documentation, not academic prose. Needs complete rewrite. |
| W2 | **Ch6 §6.1 American English** | Ch6 L14,19,31,63 | "hemorrhage", "center" — rest of thesis uses UK English. |
| W3 | **Ch6 §6.1 `\cite{}` vs `\citep{}`** | Ch6 L19-63 | Inconsistent citation command throughout Section 6.1. |
| W4 | **Ch10 "leverages"** | Ch10 L107 | AI-language marker. Replace with "exploits" or "uses". |
| W5 | **Ch5 "state-of-the-art performance"** | Ch5 L521 | AI-language marker. Replace with specific AUROC range. |

---

## MINOR (Polish — fix if time allows)

### Missing Citations (non-critical)
- Ch1 L11: Brainomix/Viz.ai claims uncited (keys exist: `Brainomix2024`, `Vizai2024`)
- Ch1 L23: IEC 62304 first mention without `\citep{IEC2015}`
- Ch1 L45: AHA/ASA guidelines mentioned without citation
- Ch2 L33: "most widely deployed CNN baseline" — unsupported superlative
- Ch2 L38: DenseNet-121 "overfits less" — needs citation
- Ch2 L63: "85% negative in RSNA" — add `\citep{flanders2020construction}`
- Ch2 L87: "most important hyperparameter" — unsupported superlative
- Ch3 L82: "Multiple top-performing RSNA solutions adopted this" — no citation
- Ch3 L165: DWI×ADC third channel — no citation or forward ref
- Ch4 L32: EXTEND-IA TNK named but not cited
- Ch4 L67: ASPECTS kappa 0.5–0.7 — no citation
- Ch4 L67: ASPECTS ≥6 threshold — no citation for convention
- Ch9 L233: "~80% of SA population" language claim — no citation

### Structural Polish
- Ch1 L88: No closing transitional sentence at chapter end
- Ch2 §2.6: No mention of CAM (Zhou 2016) as Grad-CAM precursor
- Ch5 L203: Sentence fragment (CHT description has no main verb)
- Ch5 L125: Table labelled `tab:2.2` — should be `tab:5.2`
- Ch5 `sec:5.5.fl`: Label breaks numeric convention
- Ch6 L383: Bare "Section~4.4.3" — not a `\ref{}`, and label doesn't exist
- Ch6 table labels: `tab:5.6` through `tab:5.12` physically in Ch6 but labelled as Ch5
- Ch7 L140/L156: Table 7.1b disclaimer duplicated in caption and footnote
- Ch7 L160: Comma splice
- Ch8 L140: "A critical design feature" — borderline AI phrasing
- Ch8 L194: Markdown `*t*` inside equation block — renders as literal asterisks
- Ch8 L140/199: Spurious spaces before commas
- Ch11 L26: Comma splice ("is not one factor among many, it is the primary determinant")
- Ch11 L63: Malformed `\ref{sec:6.5}.10` — `.10` outside command

### Terminology / Consistency
- Ch4 L37: LVO used without introduction on first use
- Ch4 L43: Table caption says "RCTs" but HERMES is a pooled analysis
- Bib: `Selvaraju2017` and `selvaraju2017gradcam` are duplicate entries (same paper)
- Bib: `DataReportal2025` typed as `@article` but has no journal field

---

## RECOMMENDED FIX ORDER

**Phase 1 — Structural integrity (prevents `??` and compilation failures)**
1. Fix all broken `\label`/`\ref` mismatches (C14, C15, C16, M4, M10, M11)
2. Fix broken figure paths (C11, C12)
3. Fix section ordering (C16 in Ch9)
4. Add missing bib entries (C13, C17)
5. Convert plain-text citations to `\cite{}` (M8)

**Phase 2 — Factual consistency (prevents examiner credibility concerns)**
1. Resolve ResNet-50 vs DenseNet-121 identity (C1, C2, C7, C8) — decide which model is "the" integrated model and make all chapters agree
2. Fix feature dimension inconsistency (C9)
3. Fix class prevalence figure (C10)
4. Reconcile test count and coverage (C3, C4)
5. Fix temperature scaling promise (M1)
6. Fix CQ500 subset justification (M7)
7. Fix Python version (M14)
8. Fix enum mismatch (M15)
9. Fix RACE AUROC (M16)

**Phase 3 — Structural completeness**
1. Add Ch8 Summary section (M2)
2. Fix Ch8 engine count (M3)
3. Move Ch10 §10.11 before Summary (M5)
4. Add SA paragraph to Ch7 results (M13)
5. Add SA framing sentence to Ch2 intro (M20)
6. Add Ch2→Ch3 hand-off (M21)

**Phase 4 — Prose quality**
1. Rewrite Ch6 §6.1 from docstring to academic register (W1)
2. Fix American English in Ch6 §6.1 (W2)
3. Replace AI-language markers (W4, W5)
4. Fix Ch4 rhetorical fragment (C6)
5. Fix citation commands `\cite` → `\citep` (W3)

**Phase 5 — Minor polish**
- Work through MINOR list in order of appearance
