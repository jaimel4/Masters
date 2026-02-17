# Examiner Critique: Chapter 3 (System Design)

**Date:** 17 February 2026
**Document:** ~8,000 words across 13 sections (3.1–3.13), 8 tables
**Assessment type:** Pre-submission examiner-level review

---

## Progress Tracker

### Must Fix (Before Supervisor Submission)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 1 | Bryer et al. (2010) → Bryer et al. (2011) | DONE | Year inconsistency with Ch1, Ch2, and the actual reference list entry (published 2011). |
| 2 | Table 3.4: three cells show incorrect transfer recommendations | DONE | Cells (60 min/180 min), (120 min/90 min), (180 min/30 min) all show "Treat and transfer" but post-transfer benefit falls below 0.10 threshold per the formula in §3.6.1. Verified against code. |
| 3 | "three time components" → four (Section 3.6.2) | DONE | Text says "three" but lists four: onset, DIDO, transport, door-to-puncture. |
| 4 | Section 3.8.3 contradicts Sections 3.4 and 3.7.4 | DONE | Claims 2026 updates "have not yet been fully integrated" but ASPECTS 3+ (§3.4) and tenecteplase (§3.7.4) are already integrated. Reworded to clarify which updates are integrated vs documented for future work. |

### Should Fix (Before Examination)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 5 | Wasserman et al. (2009) ×2 — unverified reference | TODO (user task) | Not in Ch2 reference list. Claims (0% thrombolysis, 80% late) attributed to different sources in Ch1 (Dyers 2014, Joubert 2023). User should verify or replace. |
| 6 | No first-person voice in entire chapter | DONE | Added 2 instances in Sections 3.1 and 3.13. |
| 7 | Powers et al. (2019) — inconsistent citation style | DONE | Other chapters cite "AHA/ASA 2019". Harmonised. |
| 8 | No ethical considerations or data protection in design | DONE | Added brief paragraph in Section 3.12 acknowledging Ch2's ethical analysis and POPIA. |

### Recommended (Strengthening)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 9 | Opening road-map sentence is very long | DONE | Split into shorter sentences with clearer grouping. |
| 10 | Table 3.4 caption should explain calculation parameters | DONE | Added footnote showing total = onset + DIDO(60) + transfer + DTP(45). |
| 11 | "near-complete absence" used in both Ch1 and Ch3 | DONE | Varied phrasing in Ch3. |

---

## 1. Executive Summary

Chapter 3 is a strong system design chapter that clearly describes a well-architected three-mode decision support system. The domain model descriptions are thorough, the three engines are well-differentiated, and the clinical configuration approach (externalised YAML with mandatory evidence citations) is genuinely good engineering practice. The chapter makes effective use of tables (8 total) to summarise operating modes, eligibility criteria, prehospital scales, transfer matrices, database schemas, and risk mitigations.

However, several issues require attention:

**Must fix (4 items):**
- A reference year error (Bryer 2010 → 2011) creates inconsistency with other chapters.
- Table 3.4 (transfer decision matrix) contains three cells that are mathematically incorrect when computed against the formula described in Section 3.6.1. Specifically, the table overstates when transfer is beneficial. Verified against the actual transfer engine code — the formula and code agree, but the table does not match either.
- Section 3.6.2 says "three time components" but lists four.
- Section 3.8.3 claims the 2026 AHA/ASA updates "have not yet been fully integrated" but Sections 3.4 and 3.7.4 clearly describe integrated 2026 features (ASPECTS 3+ threshold, tenecteplase).

**Should fix (4 items):**
- Wasserman et al. (2009) is cited twice but is not in the Ch2 reference list, and the claims it supports are attributed to different sources in Chapter 1. Needs verification.
- Complete absence of first-person voice.
- Powers et al. (2019) citation style is inconsistent with other chapters (which use "AHA/ASA 2019").
- The risk mitigation section (3.12) does not address ethical considerations (algorithmic bias, equity) or data protection (POPIA), despite these being substantive topics in the revised Chapter 2.

**Recommended (3 items):**
- The chapter-opening road-map sentence is exceptionally long (12 section references in one sentence).
- Table 3.4 would benefit from a note explaining the total-time calculation.
- Minor repetition of "near-complete absence" from Chapter 1.

---

## 2. Reference Audit

### 2A. Year Error

| # | Cited As | Correct | Issue |
|---|----------|---------|-------|
| 1 | Bryer et al. (2010) | Bryer et al. (2011) | The SAMJ publication year is 2011. Ch1 and Ch2 both cite 2011. Ch3 line 9 uses 2010. |

### 2B. Unverified Reference

| # | Reference | Concern |
|---|-----------|---------|
| 5 | Wasserman et al. (2009) | Cited twice in Section 3.1 for "zero percent thrombolysis" and "eighty percent present beyond window." This reference is not in the Ch2 reference list. Ch1 attributes the 0% thrombolysis finding to Dyers et al. (2014) and the 80% late presentation to Joubert et al. (2023). The student should verify whether Wasserman et al. (2009) is a real, distinct source or should be replaced with the references used in Ch1. |

### 2C. Citation Style Inconsistency

| # | Ch3 Citation | Other Chapters | Issue |
|---|-------------|----------------|-------|
| 7 | Powers et al. (2019) | AHA/ASA 2019 | Ch2 uses "AHA/ASA 2019 guidelines (Powers et al., 2019)" on first use, then "AHA/ASA 2019" thereafter. Ch3 uses "Powers et al., 2019" without the organisational attribution. |

---

## 3. Numerical Verification: Table 3.4

Table 3.4 presents a transfer decision matrix, but three cells do not match the formula in Section 3.6.1. Using the stated parameters:

- **Formula:** benefit(t) = 0.38 × exp(−0.005 × t)
- **DIDO overhead:** 60 minutes
- **Door-to-puncture at hub:** 45 minutes
- **Transfer threshold:** 0.10
- **Total onset-to-puncture** = onset + DIDO + transfer + door-to-puncture

| Onset | Transfer | Total t | Benefit | ≥ 0.10? | Table Says | Correct? |
|-------|----------|---------|---------|---------|------------|----------|
| 60 | 30 | 195 | 0.143 | Yes | Treat and transfer | ✓ |
| 60 | 90 | 255 | 0.106 | Yes | Treat and transfer | ✓ |
| 60 | 180 | 345 | 0.068 | **No** | Treat and transfer | **✗** |
| 60 | 300 | 465 | 0.037 | No | Not indicated | ✓ |
| 120 | 30 | 255 | 0.106 | Yes | Treat and transfer | ✓ |
| 120 | 90 | 315 | 0.079 | **No** | Treat and transfer | **✗** |
| 120 | 180 | 405 | 0.050 | No | Not indicated | ✓ |
| 120 | 300 | 525 | 0.028 | No | Not indicated | ✓ |
| 180 | 30 | 315 | 0.079 | **No** | Treat and transfer | **✗** |
| 180 | 90 | 375 | 0.058 | No | Not indicated | ✓ |
| 180 | 180 | 465 | 0.037 | No | Not indicated | ✓ |
| 180 | 300 | 585 | 0.020 | No | Not indicated | ✓ |
| 360 | all | >495 | <0.032 | No | Not indicated | ✓ |

**Three cells require correction.** The corrected table narrows the "Treat and transfer" region to early-onset patients with short transfers, which is clinically more realistic and consistent with the sensitivity analysis finding (Session 30) that treat-and-transfer applied "only at ≤30 min" in parameter sweeps.

---

## 4. Internal Consistency

### 4A. Section 3.8.3 vs. Sections 3.4 and 3.7.4

**Section 3.8.3 states:** "The configuration includes a dedicated section for 2026 AHA/ASA guideline updates that have not yet been fully integrated into the engine's default logic."

**But:**
- Section 3.4 already describes ASPECTS 3+ as an implemented threshold: "ASPECTS must meet a minimum threshold (6 per HERMES; the 2026 guidelines lower this to 3)"
- Section 3.7.4 describes tenecteplase as the default thrombolytic at spoke sites, per the 2026 guidelines
- Section 3.8.3 then lists ASPECTS 3+ and tenecteplase endorsement among the "not yet integrated" items

**Resolution:** Distinguish between updates that ARE integrated (ASPECTS 3+, tenecteplase) and those documented for future work (basilar EVT, extended thrombolysis 4.5–9h with DWI-FLAIR mismatch).

### 4B. "Three time components" (Section 3.6.2)

The text says "The engine calculates three time components" but then lists four: (1) current time since onset, (2) DIDO overhead, (3) estimated transport duration, (4) door-to-puncture time.

---

## 5. Cross-Reference Checks

### 5A. Ch3 → Ch2 Gap Categories

The chapter opening (line 3) lists specific gaps rather than referring to Ch2's three thematic categories. This is acceptable — Ch3 is restating the specific gaps it addresses — but should ensure the gaps listed are consistent with Ch2 Section 2.9.2.

**Current:** "the absence of telestroke networks, near-zero thrombolysis rates, prolonged inter-hospital transfers, and intermittent connectivity in rural areas"

This maps to Ch2's infrastructure/guideline and system integration categories. Acceptable.

### 5B. Ch3 → Ch4

Section 3.13 correctly bridges to Chapter 4. The design concepts described in Ch3 (three engines, domain models, configuration layer, PWA, repository pattern) should all appear in the Ch4 implementation details. No cross-reference issues identified.

### 5C. Ch3 Table Numbering

Tables 3.1–3.8 are consecutively numbered with captions. Good practice.

---

## 6. Structural and Content Assessment

### Strengths

- **Comprehensive and well-organised.** The 13-section structure covers all major system components with clear boundaries.
- **Good use of tables.** 8 tables provide structured summaries of operating modes, thresholds, scales, transfer matrices, schemas, and risks. This is exactly what an examiner wants to see in a design chapter.
- **Stateless engine design** (Section 3.2) is well-articulated and makes testability explicit.
- **Degraded input handling** (Section 3.5.4) directly addresses the SA context — this is a strong differentiator.
- **Dual implementation** (Section 3.5.5) is honestly discussed, including the maintenance burden.
- **Risk mitigation** (Section 3.12) is thorough and structured.

### Weaknesses

- **No ethical considerations.** Chapter 2 now includes Section 2.8.6 on ethical dimensions (algorithmic bias, equity, consent, liability, transparency). The design chapter should acknowledge how these concerns influenced the design, particularly the specialist override mechanism and the advisory-only positioning of ML outputs.
- **No data protection discussion.** Ch2 discusses POPIA in Section 2.8.3. The data persistence section (3.11) or risk section (3.12) should note that the system's use of synthetic data avoids POPIA triggers but that a clinical deployment would need to address special personal information requirements.
- **No first-person voice.** Zero instances of "I" or "my" in 8,000 words. Even one or two in the design rationale (3.1) or summary (3.13) would improve authorial presence.
- **Section 3.8.3 creates confusion** about what is actually implemented vs. aspirational.

---

## 7. Style and Language

- Writing quality is consistently high. Technical descriptions are clear and precise.
- The chapter makes good use of bold labels for emphasis without overusing them.
- The road-map sentence in the chapter opening is the only significant readability issue — it tries to cover 12 sections in one sentence.
- "near-complete absence" (line 3/9) repeats the same phrase used in Ch1 Section 1.2.

---

## 8. Line-by-Line Annotations

| Line(s) | Issue | Severity | Action |
|----------|-------|----------|--------|
| 3 | Road-map sentence covers 12 sections in one sentence | Recommended | Split into 2-3 sentences |
| 9 | "Bryer et al., 2010" — year should be 2011 | Must fix | → "Bryer et al., 2011" |
| 9 | "Wasserman et al., 2009" ×2 — unverified | Should fix | User to verify against original PDF |
| 11 | "Powers et al., 2019" — inconsistent style | Should fix | → "AHA/ASA 2019 guidelines (Powers et al., 2019)" on first use |
| 168 | "three time components" — actually four | Must fix | → "four time components" |
| 178–184 | Table 3.4: three cells incorrect | Must fix | Recalculate and correct |
| 231 | Section 3.8.3 contradicts 3.4 and 3.7.4 | Must fix | Clarify which 2026 updates are implemented vs. future |
| All | No first-person voice | Should fix | Add 1-2 instances |
| 338–368 | No ethical/POPIA considerations in risk section | Should fix | Add brief paragraph |
