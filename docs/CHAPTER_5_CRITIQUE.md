# Examiner Critique: Chapter 5 (Evaluation)

**Date:** 17 February 2026
**Document:** ~5,000 words across 6 sections (5.1–5.6), 5 tables
**Assessment type:** Pre-submission examiner-level review

---

## Progress Tracker

### Must Fix (Before Supervisor Submission)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 1 | Ch3 Section 3.8.3 cross-reference error (introduced during Ch3 critique) | DONE | My revision incorrectly stated ASPECTS 3+ was "already integrated into the engine's logic." The engine uses `aspects_min: 6` (verified in config and code). Ch5 Section 5.3.6 correctly states ASPECTS 6 is used. Fixed Ch3 to match reality. |
| 2 | "Powers et al., 2019" → "AHA/ASA, 2019" (line 128) | DONE | Same harmonisation applied in Ch3 and Ch4. |
| 3 | "SA guidelines from 2010" → "2011" in Table 5.5 (line 274) | DONE | Same Bryer et al. year error corrected in Ch1 and Ch3. |

### Should Fix (Before Examination)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 4 | No first-person voice in entire chapter | DONE | Added 2 instances in Sections 5.1.1 and 5.6.4. |
| 5 | Opening sentence oversells Section 5.5 | DONE | Rephrased to indicate planned assessment rather than completed evaluation. |

### Recommended (Strengthening)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 6 | Add explicit "Threats to Validity" note | DONE | Added brief paragraph in Section 5.1.1 acknowledging synthetic-only limitation as a construct validity concern. |
| 7 | Table 5.5 "1,700+ hospitals" for both Brainomix and Viz.ai | TODO (minor) | Both cite the same deployment number. User should verify this isn't a duplication error. |

---

## 1. Executive Summary

Chapter 5 is a well-structured evaluation chapter that demonstrates genuine analytical depth. The ablation studies are methodologically sound and produce clear, interpretable results. The sensitivity analysis systematically maps the decision surface of all three engines. The triage accuracy assessment includes a proper confusion matrix with diagnostic metrics and — critically — an honest analysis of both over-triage and under-triage patterns with clinical interpretation.

**All numerical results were verified:**
- Transfer sensitivity analysis: benefit values at 0, 30, 45, and 300 minutes all match the exponential decay formula with the stated parameters. ✓
- Triage diagnostic metrics: sensitivity (0.75), specificity (0.47), PPV (0.55), NPV (0.69), and accuracy (0.60) all compute correctly from the confusion matrix. ✓
- Percentage-preserved values (59.2%, 50.9%, 47.2%, 86.8% lost) all verified against the benefit-at-onset baseline. ✓

The issues are minor:

**Must fix (3 items):**
- A cross-reference error in Chapter 3 Section 3.8.3, introduced during the Ch3 critique session, incorrectly claimed ASPECTS 3+ was "already integrated." The engine uses ASPECTS 6 (verified in config and code). Chapter 5 Section 5.3.6 correctly states this. The Ch3 text must be corrected.
- "Powers et al., 2019" on line 128 should be "AHA/ASA, 2019" for cross-chapter consistency.
- "SA guidelines from 2010" in Table 5.5 should be "2011" (same Bryer year error).

**Should fix (2 items):**
- Complete absence of first-person voice.
- The opening sentence implies Section 5.5 presents completed results when it actually describes planned methodology for testing not yet conducted.

**Recommended (2 items):**
- A brief construct validity note acknowledging the synthetic-only limitation.
- Verify that both Brainomix and Viz.ai genuinely deploy at "1,700+ hospitals" — using the same number for both may be a coincidence or a data error.

---

## 2. Numerical Verification

### 2A. Transfer Sensitivity Analysis (Section 5.3.7)

Verified using: benefit(t) = 0.38 × exp(−0.005 × t), onset = 120 min, DIDO = 60 min, DTP = 45 min.

| Transfer (min) | Total t (min) | Benefit | Chapter Value | % Preserved | Chapter % | Match |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0 | 225 | 0.123 | 0.123 | 59.0% | 59.2% | ✓ |
| 30 | 255 | 0.106 | 0.106 | 50.7% | 50.9% | ✓ |
| 45 | 270 | 0.099 | 0.099 | 47.2% | 47.2% | ✓ |
| 300 | 525 | 0.028 | 0.028 | 86.8% lost | 86.8% lost | ✓ |

Note: "% preserved" is relative to benefit at onset time (120 min) = 0.209, not absolute maximum at t=0.

### 2B. Triage Diagnostic Metrics (Section 5.4.2)

| Metric | Formula | Calculation | Chapter Value | Match |
|:---|:---|:-:|:-:|:-:|
| Sensitivity | TP/(TP+FN) | 12/16 | 0.75 | ✓ |
| Specificity | TN/(TN+FP) | 9/19 | 0.47 | ✓ |
| PPV | TP/(TP+FP) | 12/22 | 0.55 | ✓ |
| NPV | TN/(TN+FN) | 9/13 | 0.69 | ✓ |
| Accuracy | (TP+TN)/N | 21/35 | 0.60 | ✓ |

**All numerical results verified.**

---

## 3. Cross-Reference Checks

### 3A. Ch5 Section 5.3.6 vs. Ch3 Section 3.8.3

**Ch5 states (correctly):** "The engine currently implements this threshold [ASPECTS 6] rather than the expanded ASPECTS 3 threshold from the 2026 AHA/ASA guidelines."

**Ch3 Section 3.8.3 (after my earlier revision) stated (incorrectly):** "the expansion of ASPECTS eligibility from 6 to 3 for EVT (Section 3.4)" was "already integrated into the engine's logic."

**Verification:** The clinical configuration file has `evt_eligibility.aspects_min: 6` (used by the engine) and `aha_2026_updates.aspects_min_standard_window: 3` (documented but not used). The engine code in `engine.py` calls `self.config.get_threshold("evt_eligibility", "aspects_min")`, returning 6.

**Resolution:** Fix Ch3 Section 3.8.3 to correctly state that ASPECTS 3+ is documented in the configuration but not yet used by the engine's decision logic. Only tenecteplase mention in the pre-transfer checklist is actually present in the implemented code.

### 3B. Ch5 → Ch4

References to Chapter 4 are correct. The 208 synthetic cases, 148 StrokeCase objects for ablation, and 35 paired cases for triage accuracy are all internally consistent.

### 3C. Ch5 → Ch2

References to published evidence (HERMES, DAWN, DEFUSE-3, Saver et al., Holodinsky et al.) are consistent with Chapter 2. Psychogios et al. (2025) has been replaced with Wang et al. (2025) following reference verification.

### 3D. Internal Consistency

- Case counts: 123 + 60 + 25 = 208 ✓
- Ablation cases: 123 + 25 = 148 ✓
- Triage paired cases: 35 (separate from the 60 triage scenario cases) ✓
- Sensitivity data points: 60 + 43 + 23 + 21 + 11 + 21 + 10 + 6 = 195 ✓

---

## 4. Structural and Content Assessment

### Strengths

- **Ablation analysis is genuinely good.** The ML/LVO ablation finding (81.1% recommendation change) is the chapter's most important result and is well-interpreted: in SA context, the absence of CTA means the engine will produce conservative recommendations, which accurately reflects clinical reality.
- **Honest about limitations.** Section 5.5 openly states offline testing hasn't been completed. Section 5.6.4 explicitly lists significant limitations relative to commercial systems. This is what examiners want to see.
- **Over-triage/under-triage analysis** (Section 5.4.3–5.4.5) is analytically strong. The 4 false-negative cases are correctly identified as the most clinically concerning pattern, and the discussion of clinical acceptability is nuanced.
- **Sensitivity analysis is comprehensive.** 195 data points across 8 parameter sweeps covering all three engines.
- **Feature comparison** (Section 5.6) correctly positions the system as complementary to rather than competing with commercial platforms.

### Weaknesses

- **Section 5.5 is incomplete.** The offline evaluation hasn't been conducted. The chapter handles this honestly, but an examiner will note the gap. The planned methodology is well-described, which helps.
- **No threats-to-validity discussion.** The synthetic case set is the primary evaluation instrument, but there is no explicit discussion of construct validity (do synthetic cases represent real clinical presentations?), external validity (would results generalise to real patient data?), or the circular nature of validating a system against its own synthetic test cases.
- **DOAC ablation finding is limited.** The 100% agreement result is an artefact of case design (all DOAC cases have concurrent LVO), and while Section 5.2.3 explains this well, the ablation didn't actually test the DOAC pathway's contribution. A future evaluation could add cases without LVO.

---

## 5. Reference Audit

| # | Reference | Issue | Action |
|---|-----------|-------|--------|
| 2 | Powers et al. (2019), line 128 | Inconsistent with "AHA/ASA, 2019" used in corrected Ch3 and Ch4 | Change to "AHA/ASA, 2019" |
| 3 | "SA guidelines from 2010", line 274 | Should be 2011 (Bryer et al., 2011) | Change year |
| 7 | "1,700+ hospitals" for both Brainomix and Viz.ai | Same deployment number for two different companies | User to verify |

All other references verified against Ch2 reference list. No stale references (Wasserman, Kharsa, Bladin) present.

---

## 6. Style and Language

- Writing quality is high throughout. The analytical prose in Sections 5.2 and 5.4 is particularly strong.
- No AI writing patterns detected.
- No first-person voice — zero instances of "I" or "my".
- The opening road-map sentence is long but well-structured (4 numbered stages), so does not require splitting.
- The chapter correctly uses "data was" (treating data as a mass noun) consistently.

---

## 7. Line-by-Line Annotations

| Line(s) | Issue | Severity | Action |
|----------|-------|----------|--------|
| 3 | Opening implies Section 5.5 presents completed results | Should fix | Rephrase to "planned assessment" |
| 128 | "Powers et al., 2019" | Must fix | → "AHA/ASA, 2019" |
| 140 | "The engine currently implements this threshold [6]" | — | Correct. Ch3 needs fixing to match. |
| 274 | "SA guidelines from 2010" | Must fix | → "2011" |
| 278 | "1,700+ hospitals" for both Brainomix and Viz.ai | Recommended | Verify not a duplication error |
| All | No first-person voice | Should fix | Add 1-2 instances |
