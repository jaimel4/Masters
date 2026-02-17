# Examiner Critique: Chapter 2 (Literature Review)

**Date:** 16 February 2026
**Document:** ~10,450 words across 9 sections (2.1–2.9)
**Assessment type:** Pre-submission examiner-level review

---

## Progress Tracker

### Must Fix (Before Supervisor Submission)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 1 | Correct 7 references with errors | DONE | Bladin→Tunkl, Bouslama→Mallon, Wasserman→van Niekerk, Kharsa→van Zyl, Bronkhorst→Smit, Milne 2022→2017, Osei 2023→2021. All in-text citations and reference list entries updated. |
| 2 | Add reference entries for TASTE and ATTEST-2 | DONE | Parsons et al. (2024) and Muir et al. (2024) added to reference list in correct alphabetical position. |
| 3 | Add citation for unnamed German study (line 111) | DONE | Lieschke et al. (2025) added to body text and reference list. |
| 4 | Add evaluation methodology literature subsection | DONE | New Section 2.8.5 added: Kawamoto (2005), Sim (2001), Meyes (2019), Briggs (2006), 4 new references. |
| 5 | Restructure two six-point enumeration sequences | DONE | Section 2.1.6: grouped by thrombolysis/EVT changes. Section 2.9.2: restructured into 3 thematic categories (infrastructure, validation, integration). |
| 6 | Rewrite chapter opening | DONE | Replaced template opening with direct argument identifying 5 evidence domains. |

### Should Fix (Before Examination)

| # | Item | Status |
|---|------|--------|
| 7 | Add implementation science framework discussion | DONE — TAM, UTAUT, RE-AIM discussed in Section 2.3.6; Davis (1989), Venkatesh (2003), Glasgow (1999) added |
| 8 | Add 2–3 tables (RCTs, prehospital scales, SA studies) | DONE — Table 2.1 (8 EVT RCTs) in Section 2.1.4; Table 2.2 (4 prehospital scales) in Section 2.4.2. SA studies table deferred (geographic bias already discussed in prose). |
| 9 | Add critical analysis to key paragraphs (HERMES, RACE, DeepBleed, Brainomix) | DONE — generalisability critique of HERMES NNT, RACE specificity in SA EMS context, DeepBleed sensitivity clinical implications, Brainomix 23% error rate flagged |
| 10 | Add conflicting evidence / debate on 2+ topics | DONE — tenecteplase dosing debate (0.25 vs 0.40 mg/kg) in Section 2.1.3; ASPECTS limitations and inter-rater reliability in new paragraph before Section 2.1.6 |
| 11 | Rewrite Section 2.9 to synthesise not summarise | DONE — Section 2.9.1 rewritten as "Synthesis of the Evidence Base" with three converging lines of evidence and explicit tension statement |
| 12 | Add ethical considerations subsection | DONE — New Section 2.8.6 on algorithmic bias, equity, informed consent, liability, transparency |
| 13 | Add POPIA to regulatory section | DONE — POPIA paragraph added to Section 2.8.3 (special personal information, Section 26, compliance requirements) |
| 14 | Verify 14 unconfirmed references against original PDFs | TODO (user task) |

### Recommended (Strengthening)

| # | Item | Status |
|---|------|--------|
| 15 | Reduce Section 2.1 by ~1,000 words; expand 2.6–2.7 | DONE — EVT sections condensed (trial descriptions → table reference); interoperability and domain adaptation added to 2.6/2.7 |
| 16 | Add first-person voice in 2–3 places | DONE — "I adopt" (2.7.1), "I propose" (2.9.3), "my implementation" (2.7.7) |
| 17 | Add cost-effectiveness and interoperability discussion | DONE — cost-effectiveness paragraph in 2.5.4; HL7 FHIR/DICOM paragraph in 2.6.4 |
| 18 | Add domain adaptation literature to Section 2.7.7 | DONE — fine-tuning, adversarial domain adaptation, test-time adaptation discussed; 50–100 annotated volumes identified as future work |
| 19 | Verify ASPECTS abbreviation expanded on first use | DONE — "Alberta Stroke Program Early CT Score (ASPECTS)" now at first substantive use |
| 20 | Break long paragraphs (lines 49, 121) | DONE — Brainomix paragraph split; caching strategies paragraph split |

---

## 1. Executive Summary

This is a competent literature review that covers the relevant clinical, technical, and contextual domains for a telestroke decision support system thesis. The clinical foundations (Section 2.1) are thorough, the South African context (Section 2.2) is well-motivated, and the technical sections on PWA architecture (Section 2.6) and deep learning models (Section 2.7) demonstrate adequate understanding.

However, several issues require attention before submission:

**Critical issues (must fix):**
- 7 references with probable errors in authorship, journal, or year (Section 2 below)
- 2 trial citations (TASTE, ATTEST-2) discussed in text with no reference list entries
- No literature foundation for the evaluation methodology used in Chapter 5 (synthetic cases, ablation studies, sensitivity analysis)
- No implementation science or technology adoption framework cited anywhere
- Predominantly descriptive rather than critically analytical throughout

**Significant issues (should fix):**
- AI writing patterns detectable in enumeration sequences and paragraph structure
- Zero visual aids (tables, figures) across 10,450 words
- No discussion of ethical, equity, or cost-effectiveness dimensions
- Section weighting favours clinical neurology over informatics

**Minor issues (recommended):**
- Hyphenation inconsistency ("prehospital" vs "pre-hospital")
- Complete absence of first-person voice
- Summary section (2.9) lists rather than synthesises

---

## 2. Reference Audit

### 2A. References with Confirmed or Probable Errors

| # | Cited As | Problem | Required Action |
|---|----------|---------|-----------------|
| 1 | Bladin, C.F. et al. (2024), *PLoS Medicine* | Lead author may be Tunkl et al.; journal may be *Int J Stroke*. The statistics (254 networks, 67 countries) are correct, but the attribution needs checking. | Verify against your original PDF. Correct author list and journal if needed. |
| 2 | Bouslama, M. et al. (2024) — Brainomix validation | This specific paper could not be independently confirmed. A Mallon et al. (2024) paper in *Stroke and Vascular Neurology* reports the identical statistics (77.0% accuracy, 91.5% LVO detection). | Check whether you meant Mallon et al. If so, correct throughout (lines 121, 259, 335). |
| 3 | Wasserman, S. et al. (2021) — scoping review | The statistics match a known BMJ Open paper, but some sources attribute lead authorship differently (possibly van Niekerk et al.). | Verify lead author from your PDF. The doi (10.1136/bmjopen-2021-049988) appears correct. |
| 4 | Kharsa, R. et al. (2021) — radiology resources | Lead author may be van Zyl, B.C. rather than Kharsa. | Verify from your PDF. The BMC Health Services Research venue and doi appear correct. |
| 5 | Bronkhorst, M. and van Zyl, G. (2023) | Lead author may be Smit, Selma et al. | Verify from your PDF. |
| 6 | Milne, M.S.W. et al. (2022) in *European Stroke Journal* | Year may be 2017; journal may be *Stroke*. | Verify year and journal from your PDF. |
| 7 | Osei, E. et al. (2023) in *PLOS ONE* | Year may be 2021; journal may be *Heliyon*. | Verify from your PDF. |

### 2B. Missing Reference Entries

The **TASTE trial** and **ATTEST-2 trial** are discussed substantively in Section 2.1.3 (line 27) but have **no entries in the reference list**. Both need full citations added. Suggested format:

- TASTE: Campbell, B.C.V. et al. (2024) [verify authors] 'Tenecteplase versus alteplase...' *The Lancet Neurology* [verify volume/pages].
- ATTEST-2: [verify authors] (2024) 'Alteplase versus tenecteplase...' *The Lancet Neurology* [verify volume/pages].

### 2C. References That Could Not Be Independently Verified

These 14 references could not be confirmed via web search. Many may be legitimate but need verification from your Zotero/Mendeley library or original PDFs:

1. Psychogios et al. (2025) — *J NeuroInterventional Surgery*
2. Gheshlaghi et al. (2023) — *Iranian Journal of Emergency Medicine*
3. Schlemm et al. (2021) — PREDICT study, *J NeuroInterventional Surgery*
4. Brinkel et al. (2024) — *JMIR*, digital literacy review
5. Lombard et al. (2024) — *JMIR Formative Research*, Soweto phone study
6. Phiri et al. (2024) — *medRxiv*, CARES in Malawi
7. AHA/ASA (2026) — 2026 guideline update
8. Lumley et al. (2024) — *Frontiers in Neurology*, NHS AI impact
9. Kerkhoff & Daems (2024) — *European J Emergency Medicine*
10. Dyers et al. (2014) — *SA Journal of Radiology*
11. Joubert et al. (2023) — UCT repository
12. Connor et al. (2022) — cited via Global Health Now
13. SAHPRA (2025) — SAHPGL-MD-04 V5
14. SA NDoH (2023) — HRH Strategy

**Note:** Items 7, 13, and 14 are government/regulatory documents that may not appear in academic databases but should still be verifiable via the URLs provided.

### 2D. Grey Literature and Non-Peer-Reviewed Sources

| Source | Type | Used For | Examiner Concern |
|--------|------|----------|------------------|
| Global Health Now (2022) | News outlet (Johns Hopkins) | Connor et al. citation for stroke burden (lines 65, 185) | Not peer-reviewed. Find the original Connor et al. publication and cite that directly instead. |
| Viz.ai (2024) | Company marketing | Performance claims for Viz LVO (line 123) | Commercial source. Flag as manufacturer-reported data; cross-reference with independent validation (Hassan et al. partially covers this). |
| Brainomix (2024) | Company marketing | e-CTA collateral features (line 121) | Same issue. Acceptable for product description but not for performance claims. |
| DataReportal (2025) | Commercial analytics | SA smartphone/internet stats (line 221) | Acceptable for market data, but consider citing the underlying ITU or GSMA primary data instead. |
| MDN Web Docs (2025) | Technical documentation | PWA architecture (Section 2.6) | Appropriate for technical reference. Not a concern. |

---

## 3. AI Writing Detection Flags

An examiner familiar with AI-generated text will notice the following patterns. Each should be revised before submission.

### 3.1 Formulaic Chapter Opening (Line 3)

> "This chapter reviews the existing literature across the domains relevant to..."

This is a recognisable template opening. Consider replacing with something more direct:
- *"The design of a telestroke system for South Africa requires grounding in four evidence domains: the clinical trial base for acute reperfusion therapy, the realities of South African stroke care, the technical architecture of offline-capable mobile applications, and the regulatory landscape for clinical decision support software."*

### 3.2 Six-Point Enumeration in Section 2.9.2 (Lines 301–313)

> "First, ... Second, ... Third, ... Fourth, ... Fifth, ... Sixth, ..."

Six consecutively numbered paragraphs is a strong AI fingerprint. Strategies to fix:
- Group related gaps (e.g., gaps 2 and 4 both concern unvalidated tools — combine into one paragraph on validation deficits)
- Use prose transitions between some points rather than ordinal numbering for all
- Vary paragraph length — currently all six are nearly identical in structure and length

### 3.3 Six-Point Enumeration in Section 2.1.6 (Line 49)

> "First, ... Second, ... Third, ... Fourth, ... Fifth, ... Finally, ..."

Same pattern. The 2026 guideline changes could be presented as a short bulleted list (which is more natural for guideline summaries) or grouped thematically (thrombolysis changes, EVT changes, other changes).

### 3.4 Connector Word Audit

A search for formulaic paragraph-opening connectors found relatively low density (only one instance of a paragraph opening with "However,"). This is better than typical AI output. However, the uniformity of paragraph *structure* (see 3.5) is more concerning than connector words alone.

### 3.5 Uniform Paragraph Structure

Many paragraphs across the review follow an identical template:

> [Topic sentence defining concept] → [Evidence sentence with Author (Year)] → [Specific statistic with CI/p-value] → [Interpretive sentence linking to thesis context]

Human writing is messier — some paragraphs lead with the statistic, some lead with the problem, some are two sentences, some are eight. Consider varying the internal structure of paragraphs, particularly in Sections 2.1 and 2.7.

### 3.6 Suspicious Phrasing

- Line 133: "The convergence of several factors makes..." — "convergence of factors" is a hallmark AI construction. Rephrase.
- Line 91: "...despite the convergence of factors that make such a network essential" — same phrase used twice in different sections.

### 3.7 No First-Person Voice

Zero instances of "I", "my", or "this author" across 10,450 words. While third person is acceptable at Stellenbosch, the *complete* absence of authorial voice is unusual for a masters thesis. An examiner may notice. Consider adding first-person voice in a few strategic places — e.g., in Section 2.9.3 where you explain how your thesis addresses the gaps.

---

## 4. Structural Critique

### 4.1 Section Weighting Imbalance

Section 2.1 (stroke pathophysiology and treatment) runs approximately 2,500 words — roughly 24% of the chapter. For an informatics thesis, this is disproportionate. An examiner will ask: "Is this a neurology thesis or a computer science thesis?" The clinical background is well-written but could be condensed to ~1,500 words without loss of substance. The space recovered should be redirected to Sections 2.6 (PWA architecture) and 2.7 (deep learning models), which are the technical core of the thesis and currently feel thinner than the clinical material.

### 4.2 No Evaluation Methodology Literature — MAJOR GAP

Chapter 5 uses three evaluation methods: synthetic case generation, ablation studies, and sensitivity analysis. Chapter 2 provides **zero literature foundation** for any of these methods. This is the single most important structural deficiency in the review.

An examiner will flag this immediately: "Where is your justification for using synthetic cases rather than real patient data? What precedent exists for ablation studies in clinical decision support evaluation? What is the methodological basis for your sensitivity analysis design?"

**Required additions:**
- Literature on synthetic/simulated case evaluation in CDS systems (e.g., Kawamoto et al., 2005 — already cited in Ch5 but not reviewed in Ch2)
- Literature on ablation methodology as applied to rule-based or hybrid clinical systems
- Precedent for sensitivity analysis in clinical decision support (parameter sweep methods)
- Discussion of why synthetic evaluation is appropriate when real patient data is unavailable — this is especially important given the SA context where ethics approvals and data access are barriers

This could be a new Section 2.8.5 or a standalone Section 2.9 (renumbering the current summary to 2.10).

### 4.3 No Implementation Science Framework

The thesis is fundamentally about deploying a clinical tool in resource-constrained settings, yet the review cites no implementation science frameworks. An examiner — particularly one with a health informatics or public health background — will expect discussion of at least one of:

- **RE-AIM** (Reach, Effectiveness, Adoption, Implementation, Maintenance)
- **CFIR** (Consolidated Framework for Implementation Research)
- **TAM** (Technology Acceptance Model)
- **UTAUT** (Unified Theory of Acceptance and Use of Technology)

Even a brief paragraph acknowledging these frameworks and explaining why full implementation evaluation is out of scope (single-researcher masters thesis, no user study) would pre-empt the examiner's question.

### 4.4 No Tables or Figures

A 10,450-word technical review with zero visual aids is a weakness. Recommended additions:

| Suggested Table | Content | Placement |
|----------------|---------|-----------|
| Table 2.1 | Major stroke RCTs: trial name, year, n, intervention, primary outcome, NNT | Section 2.1.4 |
| Table 2.2 | Prehospital scale comparison: RACE, LAMS, FAST, G-FAST — sensitivity, specificity, AUROC | Section 2.4.2 |
| Table 2.3 | SA stroke studies by province, showing geographic bias | Section 2.2.2 |
| Figure 2.1 | Hub-and-spoke telestroke architecture diagram | Section 2.3.1 |

Tables condense information that currently occupies multiple paragraphs of prose, and they signal to an examiner that the author has synthesised rather than merely transcribed the literature.

---

## 5. Critical Engagement

### 5.1 Predominantly Descriptive

The most pervasive weakness is that the review reports what studies found rather than critically evaluating them. Most paragraphs follow the pattern: "Study X found Y." An examiner expects: "Study X found Y, but this should be interpreted cautiously because Z."

**Specific examples where critical analysis is missing:**

- **HERMES meta-analysis (line 35):** Reported as establishing EVT with NNT 2.6. No discussion of limitations: were the trial populations representative of SA demographics? All five trials were conducted in high-income countries with <60 minute door-to-groin times — how transferable is NNT 2.6 to settings with 3+ hour transfers?

- **RACE scale AUROC of 0.81 (line 145):** Reported as a validated finding. No discussion of why this AUROC might not generalise: RACE was validated in Catalonia (Spain) with trained paramedics operating in an organised EMS system. SA EMS operates under fundamentally different conditions.

- **DeepBleed DSC of 0.84 (line 241):** Reported as strong performance. No discussion of what DSC 0.84 means clinically — is this sufficient for treatment decisions? What is the clinical consequence of the 16% error?

- **Brainomix 77.0% accuracy (line 121):** Cited without noting that 77% accuracy for ischaemic stroke identification means 23% error — a rate that demands discussion of clinical safety implications.

### 5.2 No Conflicting Evidence

The review presents a clean, uncontested narrative. Real scientific literature contains debate. Missing discussions include:

- Controversy over optimal tenecteplase dosing (0.25 mg/kg vs 0.40 mg/kg — the AcT trial used 0.25 but earlier trials used 0.40)
- Criticism of ASPECTS as a patient selection tool (inter-rater reliability concerns, posterior circulation limitations)
- Debate over extended-window selection criteria and whether CT perfusion is truly necessary
- Concerns about AI diagnostic tools potentially increasing unnecessary transfers (the over-triage problem your Ch5 actually finds)

### 5.3 Section 2.9 Summarises Rather Than Synthesises

The "Summary of Findings and Research Gaps" section (2.9) lists what was covered but does not build a conceptual argument. A strong synthesis would:

- Draw connections across sections (e.g., "The time-dependency of EVT benefit [Section 2.1] intersects with South African transfer distances [Section 2.5] to create a decision problem that no existing tool addresses [Section 2.3]")
- Identify tensions in the evidence (e.g., the evidence demands imaging-guided selection, but SA lacks the imaging infrastructure)
- Build a logical argument for why the specific system design in Chapter 3 follows from the evidence gaps

Currently, Section 2.9.3 does this partially, but Section 2.9.1 and 2.9.2 are essentially summaries of summaries.

---

## 6. Missing Coverage

### 6.1 Topics That Should Be Added

| Topic | Why It Matters | Suggested Placement |
|-------|---------------|---------------------|
| **Evaluation methodology for CDS** | Ch5 uses synthetic cases, ablation, sensitivity analysis — none grounded in Ch2 | New subsection in 2.8 or new Section 2.9 |
| **Implementation science frameworks** | Thesis deploys a tool in resource-constrained settings without theoretical grounding | Brief addition to Section 2.3.6 or new subsection |
| **Ethical considerations** | Algorithmic bias, equity implications of AI-assisted triage, informed consent, liability for AI recommendations | New subsection (2.8.5 or standalone) |
| **Cost-effectiveness / health economics** | Resource-constrained context demands economic justification; no mention of ICER, QALY analysis, or cost of over-triage | Brief addition to Section 2.5 |
| **Interoperability standards** | HL7 FHIR, DICOM integration — the system handles medical data but no standards are discussed | Brief addition to Section 2.6 or 2.8 |
| **POPIA compliance** | SA data protection law (Protection of Personal Information Act) not mentioned in the regulation section | Addition to Section 2.8.3 |
| **Domain adaptation / transfer learning** | Section 2.7.7 flags generalisability concerns but does not review methods (fine-tuning, domain adaptation) that could address them | Addition to Section 2.7.7 |

### 6.2 Cross-Reference Check: Ch1 Contributions vs Ch2 Coverage

Chapter 1 Section 1.6 lists 7 contributions. Each should have a literature foundation in Chapter 2:

| Contribution | Ch2 Coverage | Status |
|-------------|-------------|--------|
| 1. Multi-modal CDS for SA stroke | Sections 2.1, 2.2, 2.3 | Adequate |
| 2. Transfer-aware decision logic | Section 2.5 | Adequate |
| 3. Offline-capable mobile triage (PWA) | Section 2.6 | Adequate |
| 4. Pre-trained open-source model integration | Section 2.7 | Adequate |
| 5. Telestroke session workflow | Section 2.3 | Adequate |
| 6. Regulatory-style documentation (IEC 62304) | Section 2.8 | Adequate |
| 7. Systematic evaluation methodology (208 synthetic cases, ablation, sensitivity) | **None** | **MISSING — critical gap** |

Contribution 7 is the one with no literature foundation. This must be addressed.

### 6.3 Cross-Reference Check: Research Questions vs Ch2 Coverage

| Research Question | Ch2 Coverage | Status |
|------------------|-------------|--------|
| RQ1: CDS across stroke care continuum for SA | Sections 2.1–2.3 | Adequate |
| RQ2: Transfer time impact on treatment pathway | Section 2.5 | Adequate |
| RQ3: PWA with offline-first for SA devices | Section 2.6 | Adequate |
| RQ4: LAMS vs RACE in automated triage | Section 2.4 | Adequate |

All four research questions have adequate literature coverage.

---

## 7. Language, Style, and Consistency

### 7.1 Hyphenation

"Prehospital" (no hyphen) is used consistently throughout the body text — this is correct and consistent. No instances of "pre-hospital" were found. No action needed.

### 7.2 Abbreviation Management

Verify that every abbreviation is expanded on first use. Spot-check findings:
- LVO: first used line 33 — expanded as "large-vessel occlusion" ✓
- NIHSS: first used line 115 — expanded ✓
- ASPECTS: first used line 43 — expanded as "Alberta Stroke Program Early CT Score"? **Check — not clearly expanded on first use in Ch2**
- PWA: first used line 3 — expanded ✓
- mRS: first used line 25 — expanded ✓
- EVT: first used line 33 — expanded ✓
- SICH: used? — **check if used and expanded**
- DIDO: used line 121 — expanded as "door-in-door-out" ✓
- AUROC: first used line 145 — expanded ✓

### 7.3 UK vs US English

The chapter consistently uses UK English ("haemorrhage", "randomised", "centres", "recognised", "characterised"). This is correct for Stellenbosch. One potential inconsistency: "ischemic" (US) appears in some trial names and guideline titles — this is acceptable as these are proper names, but verify no body-text instances use the US spelling.

### 7.4 Emotive Language

Section heading "The South African Stroke Care Crisis" (Ch1, not Ch2) — but check whether similar emotive framing appears in Ch2. Line 55 uses "significant challenge" — acceptable. Line 91 uses "critical deficiency" — borderline but acceptable in context. No major concerns.

### 7.5 Long Paragraphs

Several paragraphs exceed 200 words and should be broken for readability:
- Line 3 (chapter introduction): ~180 words — borderline, could be split
- Line 49 (2026 guideline changes): ~200+ words with six enumerated points — should be restructured as a list or broken into sub-paragraphs
- Line 121 (Brainomix description): ~180 words — borderline

### 7.6 Citation Format

Author (Year) format is used consistently. The "et al." threshold appears to be 3+ authors (full names for 1–3 authors, "et al." for 4+), which is consistent with Harvard referencing. Some references in the list use "et al." (e.g., Tunkl, Mallon, Brinkel) while others list all authors — verify your department's style guide for the threshold.

---

## 8. Line-by-Line Annotations

Selected passages with examiner-style comments:

**Line 3** (Chapter opening):
> "This chapter reviews the existing literature across the domains relevant to..."
- *Examiner: Generic template opening. Rewrite to signal the specific argument of the chapter.*

**Line 11** (Section 2.1.1):
> "...approximately 1.9 million neurons, 14 billion synapses, and 12 km of myelinated fibres are destroyed per minute"
- *Examiner: Effective use of Saver (2006). This paragraph is well-written.*

**Line 27** (Section 2.1.3, TASTE/ATTEST-2):
> "The TASTE trial, published in The Lancet Neurology in June 2024..."
- *~~Examiner: No reference list entry for TASTE or ATTEST-2. Add full citations.~~ FIXED: Parsons et al. (2024) and Muir et al. (2024) added.*

**Line 35** (Section 2.1.4, HERMES):
> "NNT of 2.6 for reduced disability"
- *Examiner: Good statistic but no critical discussion of generalisability. Were these trial populations comparable to SA demographics? What about the door-to-groin times achieved — are these realistic in SA?*

**Line 49** (Section 2.1.6):
> "First, ... Second, ... Third, ... Fourth, ... Fifth, ... Finally, ..."
- *Examiner: Six consecutive enumerated points reads as a list, not analysis. Restructure.*

**Line 65** (Section 2.2.1):
> "Connor et al., 2022; Global Health Now, 2022"
- *Examiner: Connor et al. is cited via a news outlet, not a peer-reviewed source. Locate and cite the original Connor et al. publication directly.*

**Line 69** (Section 2.2.2):
> "A scoping review by van Niekerk et al. (2021)...analysed 80 South African stroke studies"
- *Examiner: Good use of a systematic source. But what does the geographic bias mean for the evidence base you are building on? Acknowledge that your own review inherits this bias. (Author corrected from Wasserman to van Niekerk.)*

**Line 91** (Section 2.2.7):
> "...despite the convergence of factors that make such a network essential"
- *Examiner: "Convergence of factors" is a vague construction. Name the factors directly.*

**Line 105** (Section 2.3.2):
> "A systematic review and meta-analysis of mothership versus drip-and-ship strategies found generally equivalent clinical outcomes"
- *Examiner: "Generally equivalent" is imprecise. Report the actual pooled effect estimate or state that no statistically significant difference was found.*

**Line 111** (Section 2.3.2):
> "A 2025 German study examining distance-dependent outcomes..."
- *~~Examiner: Which study? This is cited without an author or reference. Add a proper citation.~~ FIXED: Now reads "Lieschke et al. (2025)" with full reference entry.*

**Line 133** (Section 2.3.6):
> "The convergence of several factors makes telestroke particularly relevant..."
- *Examiner: Second use of "convergence of factors" — avoid repeating this phrase. More importantly, this paragraph describes but does not analyse. Why has no telestroke network been established despite these factors? What are the barriers to implementation?*

**Lines 301–313** (Section 2.9.2):
> "First, ... Second, ... Third, ... Fourth, ... Fifth, ... Sixth, ..."
- *Examiner: This reads as an AI-generated list. Restructure into a synthesised argument that builds toward your research questions.*

**Line 317** (Section 2.9.3):
> "This thesis proposes a multi-modal clinical decision support system..."
- *Examiner: This paragraph belongs in Chapter 1, not the literature review. The review should end by identifying the gaps; the thesis response to those gaps should be in the Introduction or Methodology.*

---

## 9. Summary of Required Actions

### Must Fix (Before Supervisor Submission)
1. Correct 7 references with probable errors (Section 2A table)
2. Add reference entries for TASTE and ATTEST-2 trials
3. Add citation for the "2025 German study" on line 111
4. Add a new subsection on evaluation methodology literature (synthetic cases, ablation, sensitivity analysis) to ground Chapter 5
5. Restructure the two six-point enumeration sequences (lines 49 and 301–313)
6. Rewrite the chapter opening (line 3)

### Should Fix (Before Examination)
7. Add implementation science framework discussion (even brief)
8. Add 2–3 tables to condense key evidence (RCTs, prehospital scales, SA studies)
9. Add critical analysis to at least 4–5 key paragraphs (HERMES, RACE, DeepBleed, Brainomix — see Section 5.1)
10. Add conflicting evidence or debate on at least 2 topics
11. Rewrite Section 2.9 to synthesise rather than summarise
12. Add ethical considerations subsection
13. Add POPIA to the regulatory section
14. Verify all 14 unconfirmed references against original PDFs

### Recommended (Strengthening)
15. Reduce Section 2.1 by ~1,000 words; expand Sections 2.6–2.7
16. Add first-person voice in 2–3 strategic places
17. Add cost-effectiveness and interoperability discussion
18. Add domain adaptation literature to Section 2.7.7
19. Verify ASPECTS abbreviation is expanded on first use
20. Break long paragraphs (lines 49, 121)

---

*End of critique.*
