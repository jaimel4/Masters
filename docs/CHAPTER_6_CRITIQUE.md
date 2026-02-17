# Examiner Critique: Chapter 6 (Discussion)

**Date:** 17 February 2026
**Document:** ~5,100 words across 6 sections (6.1–6.6)
**Assessment type:** Pre-submission examiner-level review

---

## Progress Tracker

### Must Fix (Before Supervisor Submission)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 1 | Remaining "Kharsa et al. (2021)" on line 25 | DONE | Missed by earlier replace_all (different citation format — period before parenthetical year vs comma before year). Replaced with "van Zyl et al. (2021)". |
| 2 | "Powers et al., 2019" → "AHA/ASA, 2019" (lines 33, 87) | DONE | Last chapter with this inconsistency. |
| 3 | Factual errors in Section 6.5.2 (line 131): wrong parameter labels and attributions | DONE | "baseline EVT benefit of 0.35 (HERMES NNT 2.6)" should be "tPA benefit of 0.35 (Emberson et al.)"; "tPA benefit of 0.062 (ECASS III)" should be "SICH base rate of 0.062 (Wahlgren et al.)". Both values and attributions were incorrect. |

### Should Fix (Before Examination)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 4 | No first-person voice in entire chapter | DONE | Added 2 instances in Sections 6.3.1 and 6.6. |
| 5 | Brief ethics mention in limitations | DONE | Added sentence in Section 6.5.5 acknowledging ethical dimensions discussed in Chapter 3. |

### Recommended (Strengthening)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 6 | "12 official languages" — verify Sign Language inclusion | TODO (minor) | South Africa added South African Sign Language as the 12th official language in 2023. The count is correct but user may want to note this is recent. |

---

## 1. Executive Summary

Chapter 6 is the most analytically strong chapter in the thesis. The interpretation of the ablation results — particularly the 81.1% recommendation change rate as a structural truth about evidence-based stroke care — demonstrates genuine critical thinking. The clinical implications for South Africa are compellingly argued, the transfer decision analysis translates directly to routing practice, and the limitations section is unusually thorough and honest for a masters thesis.

However, the chapter contains a significant factual error that must be corrected:

**Must fix (3 items):**
- A remaining "Kharsa et al. (2021)" reference that was missed by the earlier cross-chapter replace (different citation format — "Kharsa et al. (2021)" uses period-parenthetical format rather than the "Kharsa et al., 2021" comma format that was replaced).
- "Powers et al., 2019" appears twice and should be harmonised to "AHA/ASA, 2019" as in all other corrected chapters.
- **Section 6.5.2 contains two factual errors** in the description of utility model constants. The text says "baseline EVT benefit of 0.35 (derived from HERMES NNT of 2.6)" — but 0.35 is the tPA base benefit from Emberson et al. (2014), not the EVT benefit from HERMES (which is 0.46). The text then says "tPA benefit of 0.062 (derived from ECASS III)" — but 0.062 is the SICH base rate from Wahlgren et al. (2007), not a tPA benefit and not from ECASS III. These are cross-label errors where the parameter names and evidence sources are swapped and misattributed.

**Should fix (2 items):**
- Complete absence of first-person voice.
- Brief mention of ethical considerations in limitations, linking to Chapter 3 Section 3.12.3.

**Recommended (1 item):**
- Minor verification that "12 official languages" reflects the 2023 addition of SASL.

---

## 2. Reference Audit

### 2A. Remaining Stale Reference

| # | Line | Cited As | Correct | Issue |
|---|------|----------|---------|-------|
| 1 | 25 | Kharsa et al. (2021) | van Zyl et al. (2021) | Different citation format from earlier batch replacement. "Kharsa et al. (2021)" uses `et al. (year)` format; earlier replace_all targeted `et al., year` format. |

### 2B. Citation Style Inconsistency

| # | Lines | Cited As | Should Be |
|---|-------|----------|-----------|
| 2 | 33, 87 | Powers et al., 2019 | AHA/ASA, 2019 |

This is the last chapter with unharmonised "Powers et al." references. After this fix, all chapter files will use "AHA/ASA, 2019" consistently.

### 2C. All Other References Verified

All other references in Chapter 6 are correctly attributed and consistent with the Ch2 reference list:
- van Zyl et al. (2021) ✓
- Goyal et al. (2016) ✓
- Hacke et al. (2008) ✓
- Nogueira et al. (2018), Albers et al. (2018) ✓
- Saver et al. (2016) ✓
- Peer et al. (2013) ✓
- Perez de la Ossa et al. (2014) ✓
- Milne et al. (2022) ✓
- Duvekot et al. (2023) ✓
- Joubert et al. (2023) ✓
- Holodinsky et al. (2018), (2022) ✓
- Psychogios et al. (2025) ✓
- Kerkhoff and Daems (2024) ✓
- Bryer et al. (2011) ✓ — note: "published in 2010 (Bryer et al., 2011)" is correct: the guideline title uses "2010" but the SAMJ publication year is 2011.
- Cao et al. (2023) ✓
- RSNA (2019) ✓

---

## 3. Factual Error: Utility Model Constants (Section 6.5.2)

**Current text (line 131):**
> "including the baseline EVT benefit of 0.35 (derived from HERMES NNT of 2.6), the tPA benefit of 0.062 (derived from ECASS III)"

**Correct values (from Chapter 4, Table 4.3 and engine code):**

| Parameter | Value | Actual Source | Ch6 Says |
|-----------|-------|--------------|----------|
| tPA base p_good | 0.35 | Emberson et al. (2014) meta-analysis | "EVT benefit... HERMES" ✗ |
| EVT base p_good | 0.46 | Goyal et al. (2016) / HERMES | Not mentioned |
| SICH base rate | 0.062 | Wahlgren et al. (2007) SITS-MOST | "tPA benefit... ECASS III" ✗ |

**Two errors:**
1. The label "EVT benefit" is wrong — 0.35 is the tPA benefit. The EVT benefit is 0.46. The attribution "HERMES NNT of 2.6" is also incorrect for this value; HERMES NNT 2.6 corresponds to approximately 0.38 (the EVT transfer engine baseline), not 0.35.
2. The label "tPA benefit" is wrong for 0.062 — this is the SICH (symptomatic intracranial haemorrhage) base rate. The attribution "ECASS III" is wrong; it comes from the SITS-MOST registry (Wahlgren et al., 2007).

---

## 4. Cross-Reference Checks

### 4A. Ch6 → Ch5

All references to Chapter 5 findings are accurate:
- 81.1% ablation change rate ✓
- Sensitivity 0.75, specificity 0.47 ✓
- 10:4 over-triage ratio ✓
- Transfer threshold at 45 minutes ✓
- ASPECTS threshold at 6 ✓

### 4B. Ch6 → Ch2

References to Chapter 2 literature are consistent. The "15-year guideline gap" (line 85) correctly identifies 2010/2011 as the last SA guideline.

### 4C. Ch6 → Ch4

The reference to "Chapter 4" in Section 6.5.2 is correct conceptually but the parameter values are misattributed (see Section 3 above).

### 4D. Ch6 → Ch7

"Chapter 7 concludes the thesis" (line 165) — consistent.

---

## 5. Structural and Content Assessment

### Strengths

- **Section 6.2.1 is the chapter's strongest section.** The interpretation of LVO centrality as a "structural truth about evidence-based stroke care" is the most analytically mature passage in the thesis. The argument that recommending EVT without imaging evidence "would be clinically inappropriate regardless of how sophisticated the decision support system is" demonstrates genuine critical engagement.
- **Section 6.3 is compelling.** The translation of evaluation results to SA clinical practice — particularly the transfer routing implications and the "bridging the guideline gap" argument — is well-argued and specific.
- **Section 6.5 is unusually honest.** The limitations are substantive, not perfunctory. The explicit acknowledgment that "no clinician reviewed the engine's recommendations" (line 139) and that "none of these conditions has been tested" (line 141) is exactly what an examiner wants to see.
- **The over-triage/under-triage analysis** is nuanced. Acknowledging that over-triage has real resource costs in the SA context (ambulance availability) while maintaining that it is clinically preferable demonstrates balanced thinking.
- **The bridging therapy limitation** (Section 6.2.2) is a genuinely insightful self-critique of the utility model.

### Weaknesses

- **Factual errors in Section 6.5.2** are significant because they misattribute the clinical evidence basis of key model parameters. An examiner familiar with the evidence would catch this.
- **No first-person voice.** This is the discussion chapter — arguably the most important place for authorial presence. "I argue that..." or "I interpret this finding as..." would strengthen the analytical voice.
- **No mention of ethical considerations** in the limitations. Chapter 3 now includes Section 3.12.3 on ethical considerations, but the discussion chapter's limitations section does not revisit this. An examiner might expect reflection on algorithmic bias, equity implications, or the ethical dimensions of deploying AI-assisted CDS in resource-limited settings.

---

## 6. Style and Language

- Writing quality is the highest of any chapter. The analytical prose is mature and well-structured.
- No AI writing patterns detected.
- The opening road-map sentence (line 3) is long but well-organised with clear section references. Does not need splitting.
- "Bryer et al., 2011" is correctly used alongside "published in 2010" — the guideline title uses 2010 but the publication year is 2011.

---

## 7. Line-by-Line Annotations

| Line(s) | Issue | Severity | Action |
|----------|-------|----------|--------|
| 25 | "Kharsa et al. (2021)" — remaining stale reference | Must fix | → "van Zyl et al. (2021)" |
| 33 | "Powers et al., 2019" | Must fix | → "AHA/ASA, 2019" |
| 87 | "Powers et al., 2019" | Must fix | → "AHA/ASA, 2019" |
| 131 | "baseline EVT benefit of 0.35 (HERMES)" — should be tPA, Emberson | Must fix | Correct labels and attributions |
| 131 | "tPA benefit of 0.062 (ECASS III)" — should be SICH rate, Wahlgren | Must fix | Correct labels and attributions |
| All | No first-person voice | Should fix | Add 1-2 instances |
| 147–153 | No ethical considerations in limitations | Should fix | Add brief paragraph |
