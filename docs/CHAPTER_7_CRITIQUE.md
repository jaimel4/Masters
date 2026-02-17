# Examiner Critique: Chapter 7 (Conclusion)

**Date:** 17 February 2026
**Document:** ~2,800 words across 4 sections (7.1–7.4)
**Assessment type:** Pre-submission examiner-level review

---

## Progress Tracker

### Must Fix (Before Supervisor Submission)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 1 | "encodes current AHA/ASA 2019 and 2026 guideline criteria" overstates 2026 integration | DONE | After Ch3 and Ch5 corrections, the engine primarily uses 2019 criteria (ASPECTS 6, time windows, BP thresholds). The 2026 updates are mostly documented for future integration, with only tenecteplase mentioned in the pre-transfer checklist. Qualified. |

### Should Fix (Before Examination)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 2 | No first-person voice in entire chapter | DONE | Added 2 instances in Sections 7.1 and 7.4. |
| 3 | No ethics or algorithmic fairness in future work | DONE | Added brief mention in Section 7.3. |

### Recommended (Strengthening)

| # | Item | Status | Notes |
|---|------|--------|-------|
| — | No recommended items | — | Chapter is well-structured and internally consistent. |

---

## 1. Executive Summary

Chapter 7 is the cleanest chapter in the thesis. It is concise (~2,800 words), well-structured, internally consistent, and contains no stale references — the cross-chapter reference harmonisation (Kharsa, Wasserman, Bladin, Powers, Bryer year) that required correction in every other chapter is entirely absent from Chapter 7, which uses no in-text citations that were affected by those errors.

The seven contributions in Section 7.1 match the seven listed in Chapter 1 (Section 1.6). The four research questions in Section 7.2 match those posed in Chapter 1 (Section 1.4). All numerical results cited (81.1%, sensitivity 0.75, specificity 0.47, 45-minute transfer threshold) are consistent with Chapters 5 and 6. Section 7.2.3 honestly answers RQ3 as "partial" — the architecture supports offline triage but empirical testing on physical devices has not been completed. The closing remarks (Section 7.4) are strong and appropriately measured.

Only three issues require attention:

**Must fix (1 item):**
- Section 7.1, first contribution: "encodes current AHA/ASA 2019 and 2026 guideline criteria" overstates the extent of 2026 integration. Following the corrections in Chapters 3 and 5, the engine primarily uses AHA/ASA 2019 criteria (ASPECTS 6, standard time windows, blood pressure thresholds). The 2026 updates are largely documented in the configuration for future integration, with only tenecteplase referenced in the pre-transfer checklist. The text should qualify the 2026 claim.

**Should fix (2 items):**
- Complete absence of first-person voice. The conclusion chapter is where authorial voice is most expected.
- Section 7.3 (Future Work) does not mention ethical validation or algorithmic fairness testing. Given the additions made to Chapters 1 (scope), 3 (design), and 6 (limitations) during earlier critiques, the future work section should include this for consistency.

---

## 2. Reference Audit

No stale or incorrect references. All in-text citations verified:

| Reference | Lines | Status |
|-----------|-------|--------|
| Saver et al. (2016) | 15 | ✓ |
| Joubert et al. (2023) | 47 | ✓ |
| Perez de la Ossa et al. (2014) | 63 | ✓ |
| Nazliel et al. (2008) | 63 | ✓ |
| Duvekot et al. (2023) | 65 | ✓ |
| Kerkhoff and Daems (2024) | 67 | ✓ |

No instances of Wasserman, Kharsa, Bladin, Powers, or "Bryer et al., 2010" found.

---

## 3. Cross-Reference Checks

### 3A. Contributions (7.1 → 1.6)

All seven contributions in Section 7.1 correspond to those listed in Chapter 1, Section 1.6:

| # | Ch1 Contribution | Ch7 Contribution | Match |
|---|-----------------|-----------------|:-----:|
| 1 | Multi-modal CDS | Multi-modal CDS | ✓ |
| 2 | Transfer-aware logic | Transfer-aware logic | ✓ |
| 3 | Offline mobile triage | Offline mobile triage | ✓ |
| 4 | Pre-trained model integration | Pre-trained model integration | ✓ |
| 5 | Telestroke workflow | Telestroke workflow | ✓ |
| 6 | Regulatory documentation | Regulatory documentation | ✓ |
| 7 | Evaluation methodology | Evaluation methodology | ✓ |

### 3B. Research Questions (7.2 → 1.4)

All four research questions in Section 7.2 match those in Chapter 1, Section 1.4:

| RQ | Topic | Ch1 ↔ Ch7 |
|----|-------|:---------:|
| 1 | Multi-modal design | ✓ |
| 2 | Transfer time impact | ✓ |
| 3 | Offline PWA reliability | ✓ |
| 4 | Prehospital scale comparison | ✓ |

### 3C. Numerical Consistency

| Value | Ch5 | Ch6 | Ch7 | Match |
|-------|-----|-----|-----|:-----:|
| LVO ablation impact | 81.1% | 81.1% | 81.1% | ✓ |
| Triage sensitivity | 0.75 | 0.75 | 0.75 | ✓ |
| Triage specificity | 0.47 | 0.47 | 0.47 | ✓ |
| Transfer threshold | 45 min (105 total) | 45 min (105 total) | 45 min (105 total) | ✓ |
| Transfer benefit at threshold | 0.099 | 0.099 | 0.099 | ✓ |
| Over-triage ratio | 10:4 | 10:4 | — | ✓ |

All numerical values are consistent across chapters.

---

## 4. Structural and Content Assessment

### Strengths

- **Tight structure.** Four sections, each with a clear purpose. No padding or repetition.
- **Honest RQ3 answer.** "The system demonstrates architectural feasibility but not empirical reliability" is exactly the right framing for a research question whose empirical testing is incomplete.
- **RACE recommendation is well-argued.** Three specific reasons (AUROC, granularity, posterior circulation) support the recommendation.
- **Closing remarks are measured.** "The system presented in this thesis does not solve these structural problems — no software system can substitute for CT scanners, neurologists, ambulances, or updated national guidelines" is a mature, appropriately restrained conclusion.
- **Future work is specific and actionable.** Five directions with clear next steps, not vague aspirations.

### Weaknesses

- **2026 guideline overstatement.** "encodes current AHA/ASA 2019 and 2026 guideline criteria" suggests the 2026 updates are fully integrated, which they are not. Following corrections in Chapters 3 and 5, the engine uses ASPECTS 6 (not 3), and the other 2026 updates (basilar EVT, extended thrombolysis with DWI-FLAIR) are documented but not active.
- **No first-person voice.** The conclusion is the one chapter where authorial presence is most strongly expected.
- **No ethical validation in future work.** The thesis now includes ethical considerations in Chapters 1 (scope), 3 (design), and 6 (limitations). The future work section should mention evaluating algorithmic fairness and equity implications as a direction.

---

## 5. Style and Language

- Writing quality is high and consistent with the thesis's overall standard.
- No AI writing patterns detected.
- The opening road-map sentence (line 3) is appropriately concise for a conclusion chapter.
- The "near-zero thrombolysis rates, 80% late presentation, no telestroke infrastructure, 15-year guideline gap" (line 89) serves as an effective rhetorical callback to the Chapter 1 problem statement.

---

## 6. Line-by-Line Annotations

| Line(s) | Issue | Severity | Action |
|----------|-------|----------|--------|
| 13 | "encodes current AHA/ASA 2019 and 2026 guideline criteria" | Must fix | Qualify 2026 integration extent |
| All | No first-person voice | Should fix | Add 1-2 instances |
| 73–83 | No ethics/algorithmic fairness in future work | Should fix | Add brief mention |
