# Examiner Critique: Chapter 4 (Implementation)

**Date:** 17 February 2026
**Document:** ~6,100 words across 9 sections (4.1–4.9), 8 tables
**Assessment type:** Pre-submission examiner-level review

---

## Progress Tracker

### Must Fix (Before Supervisor Submission)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 1 | Code bug: dead `elif` branch in `_check_time_criticality` | DONE | The `elif time_since_onset > 240` (4-hour) branch is unreachable because the preceding `if time_since_onset > 180` (3-hour) catches all values > 180 first. Fixed: conditions reversed to check > 240 first. |

### Should Fix (Before Examination)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 2 | No first-person voice in entire chapter | DONE | Added 2 instances in Sections 4.1 and 4.9. |
| 3 | Table 4.3: "Clinical calibration" sources lack transparency | DONE | Added footnote clarifying that three parameters are modelling assumptions, not published values. |
| 4 | Road-map sentence is very long (line 3) | DONE | Split into grouped shorter sentences. |
| 5 | CI matrix (3.11/3.12) doesn't test development Python version (3.14) | DONE | Added note acknowledging this gap. |

### Recommended (Strengthening)

| # | Item | Status | Notes |
|---|------|--------|-------|
| 6 | Connect testing strategy to Ch3 safety controls | DONE | Added sentence linking test categories to safety controls from Section 3.12. |
| 7 | "PyPA, 2024" lacks full reference | TODO (minor) | Should be expanded to a full reference in the thesis reference list. Not chapter-level. |

---

## 1. Executive Summary

Chapter 4 is the strongest of the chapters reviewed so far. The benefit calculation formulas are clearly presented with derivation sources, the dual-language triage engine approach is honestly discussed (including its maintenance burden), the testing strategy is comprehensive at 354 tests with 87% coverage, and the implementation patterns are well-explained with effective use of tables.

Critically, **all benefit calculation formulas in Section 4.3.3 were verified against the actual engine code** (`src/stroke_engine/decision/engine.py`) and match exactly — tPA utility, EVT utility, and bridging utility all compute correctly. This is the most important verification for a clinical decision support thesis.

The issues are fewer and less severe than Chapters 1–3:

**Must fix (1 item):**
- A code bug in the time criticality check where an `elif` branch is unreachable. The `elif time_since_onset > 240` (4-hour) condition can never execute because the preceding `if time_since_onset > 180` (3-hour) catches all values above 180 first. This means the "URGENT: Approaching tPA window limit" message is never displayed — only "TIME CRITICAL" is ever returned for any case beyond 3 hours. An examiner who reads the code would spot this immediately.

**Should fix (4 items):**
- Complete absence of first-person voice.
- Three Table 4.3 entries use "Clinical calibration" or "Safety calibration" as their evidence source. An examiner would expect either a published reference or explicit acknowledgment that these are modelling assumptions.
- The opening road-map sentence is very long (covers 9 section references).
- The CI matrix tests Python 3.11 and 3.12 but development was conducted on 3.14. This version gap should be noted.

**Recommended (2 items):**
- The testing section could explicitly connect to Chapter 3's safety controls.
- "PyPA, 2024" is cited without a full reference — minor.

---

## 2. Formula Verification

All benefit calculation formulas in Section 4.3.3 were verified against the source code in `src/stroke_engine/decision/engine.py`:

### tPA Expected Utility

| Element | Chapter | Code | Match |
|---------|---------|------|:-----:|
| Base p_good | 0.35 | `base_p_good = 0.35` | ✓ |
| Time decay | exp(−ln(2) × t / 90) | `math.exp(-0.693 * t / half_life)` where half_life=90 | ✓ |
| SICH base rate | 0.062 | `sich_base = 0.062` | ✓ |
| Age > 80 modifier | 1.5× | `p_sich *= 1.5` | ✓ |
| SICH penalty weight | 0.5 | `sich_penalty = 0.5` | ✓ |
| Utility formula | max(0, min(1, p_good − w × p_SICH)) | `max(0, min(1, p_good - (sich_penalty * p_sich)))` | ✓ |

### EVT Expected Utility

| Element | Chapter | Code | Match |
|---------|---------|------|:-----:|
| Base p_good | 0.46 | `base_p_good = 0.46` | ✓ |
| LVO scaling | × p_LVO (default 0.5) | `lvo_prob = case.lvo_probability or 0.5` | ✓ |
| Time penalty | 0.01/min, cap 0.5 | `min(0.5, max(0.0, 0.01 * t))` | ✓ |
| ASPECTS modifier | 0.7 when < 6 | `p_good *= 0.7` when `aspects < 6` | ✓ |
| Procedural SICH | 0.05 | `p_sich = 0.05` | ✓ |

### Bridging Expected Utility

| Element | Chapter | Code | Match |
|---------|---------|------|:-----:|
| p_good uplift | p_good_EVT × 1.05 | `evt_benefit.probability_good_outcome * 1.05` | ✓ |
| Combined SICH | min(0.15, p_SICH_tPA + 0.5 × p_SICH_EVT) | `min(0.15, tpa.p_sich + evt.p_sich * 0.5)` | ✓ |

**All formulas verified.** The chapter accurately describes the implemented algorithms.

---

## 3. Code Bug Identified

### `_check_time_criticality` — Unreachable Branch

In `src/stroke_engine/decision/engine.py`, lines 960–968:

```python
if time_since_onset > 180:  # > 3 hours
    return (True, f"TIME CRITICAL: ...")
elif time_since_onset > 240:  # > 4 hours
    return True, f"URGENT: Approaching tPA window limit ..."
```

The `elif > 240` branch is unreachable because any value > 240 is also > 180, so the first branch always catches it. The intended logic was likely to provide two tiers of time urgency:
- 3–4 hours: TIME CRITICAL (treatment window shrinking)
- > 4 hours: URGENT approaching window limit

**Fix:** Reverse the condition order — check > 240 first, then > 180.

This bug does not affect the chapter text (which only says "Step 9 checks time criticality" without specifying the two tiers), but an examiner reading the code would identify it.

---

## 4. Cross-Reference Checks

### 4A. Ch4 → Ch3

Chapter 4 correctly references Chapter 3 throughout: "whose architecture and design were presented in Chapter 3" (line 2), "the standard mode evaluation described in Chapter 3" (line 65). The ten-step pipeline in Section 4.3.1 matches the description in Chapter 3, Section 3.4. No cross-reference issues.

### 4B. Ch4 → Ch5

Section 4.9 correctly bridges to Chapter 5: "Chapter 5 evaluates this implementation through ablation studies, sensitivity analysis, and triage-to-engine agreement measurement using a synthetic case set of 208 deterministic cases." Consistent.

### 4C. Internal Consistency

- Test counts: "354 tests" appears in Sections 4.7.1 and 4.9 and matches PROGRESS.md. ✓
- Coverage: "87% line coverage" appears in both sections. ✓
- Formula constants: Table 4.3 matches the inline formulas in Section 4.3.3. ✓

---

## 5. Structural and Content Assessment

### Strengths

- **Formula presentation is exemplary.** Section 4.3.3 presents every benefit calculation formula with clear notation, derivation constants, and published sources. Table 4.3 provides a compact reference. This is exactly what an examiner wants to see.
- **Dual-language section is honest.** Section 4.4 explicitly acknowledges the maintenance burden of maintaining two implementations and describes the parity enforcement mechanisms. This demonstrates engineering maturity.
- **Testing section is comprehensive.** The three-tier organisation (unit, integration, clinical validation) with evidence-cited tests is a strong methodological contribution.
- **Good use of tables.** 8 tables provide structured summaries that an examiner can reference quickly.
- **JSON column strategy is well-justified.** Section 4.6.2 provides three clear reasons for the denormalisation decision.

### Weaknesses

- **No first-person voice.** Zero instances of "I" or "my" in 6,100 words. Even one in the design rationale (e.g., "I chose" the IIFE pattern, or "I prioritised" clinical correctness in testing) would improve authorial presence.
- **"Clinical calibration" as evidence source.** Three parameters in Table 4.3 — SICH penalty weight (0.5), bridging SICH cap (0.15), and minimum useful utility (0.10) — lack published references. These are modelling assumptions that the student made. The chapter should clearly label them as such rather than using the ambiguous term "clinical calibration," which implies they were calibrated against clinical outcome data.
- **CI version gap unacknowledged.** Development on Python 3.14 but CI tests on 3.11/3.12 means the actual development environment is not tested in CI. This should be noted.

---

## 6. Style and Language

- Writing quality is consistently high and technical descriptions are precise.
- The opening road-map sentence (line 3) covers 9 section references in one sentence — long but less problematic than Ch3's 12-reference sentence.
- The summary (Section 4.9) uses bold-labeled patterns effectively.
- No AI writing patterns detected — the prose reads naturally throughout.
- No stale or incorrect references detected.

---

## 7. Line-by-Line Annotations

| Line(s) | Issue | Severity | Action |
|----------|-------|----------|--------|
| 3 | Road-map sentence covers 9 sections in one sentence | Should fix | Split into grouped shorter sentences |
| 9 | "development conducted on Python 3.14" — CI tests 3.11/3.12 | Should fix | Note version gap |
| 97 | "Clinical calibration" as source for SICH penalty weight | Should fix | Clarify as modelling assumption |
| 131 | "Safety calibration" as source for bridging SICH cap | Should fix | Clarify as modelling assumption |
| 132 | "Clinical calibration" as source for minimum utility | Should fix | Clarify as modelling assumption |
| All | No first-person voice | Should fix | Add 1-2 instances |
| Code | `_check_time_criticality` dead `elif` branch | Must fix | Reverse condition order in engine.py |
