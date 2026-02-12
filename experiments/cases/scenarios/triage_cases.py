"""
Synthetic TriageCase scenarios for the prehospital triage engine.

Each generator function returns a list of ``(label, TriageCase)`` tuples.
Target: ~60 cases across 7 clinical scenario categories.

For research/education only. NOT for clinical use.
"""

from experiments.cases.builders import (
    fast_assessment,
    lams_scores,
    race_scores,
    time_ago,
    triage_case,
)
from stroke_engine.core.models import FacilityTier, TriageCase

CasePair = tuple[str, TriageCase]


# ---------------------------------------------------------------------------
# 1. RACE score spectrum (~10)
# ---------------------------------------------------------------------------


def race_score_spectrum() -> list[CasePair]:
    """Full RACE 0-9 spectrum to test LVO probability curve and cutoffs."""
    # Build score combos that hit each total 0-9
    combos = [
        (0, 0, 0, 0, 0),  # total 0
        (1, 0, 0, 0, 0),  # total 1
        (1, 1, 0, 0, 0),  # total 2
        (1, 1, 1, 0, 0),  # total 3
        (2, 1, 1, 0, 0),  # total 4
        (2, 1, 1, 1, 0),  # total 5 (at LVO cutoff)
        (2, 2, 1, 1, 0),  # total 6
        (2, 2, 2, 1, 0),  # total 7
        (2, 2, 2, 1, 1),  # total 8
        (2, 2, 2, 1, 2),  # total 9 (maximum)
    ]
    cases: list[CasePair] = []
    for fp, am, lm, gd, aa in combos:
        total = fp + am + lm + gd + aa
        cases.append(
            (
                f"race_total_{total}",
                triage_case(race=race_scores(fp=fp, am=am, lm=lm, gd=gd, aa=aa)),
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 2. LAMS score spectrum (~6)
# ---------------------------------------------------------------------------


def lams_score_spectrum() -> list[CasePair]:
    """Full LAMS 0-5 spectrum."""
    combos = [
        (0, 0, 0),  # total 0
        (1, 0, 0),  # total 1
        (1, 1, 0),  # total 2
        (1, 1, 1),  # total 3
        (0, 2, 2),  # total 4 (at LVO cutoff)
        (1, 2, 2),  # total 5 (maximum)
    ]
    cases: list[CasePair] = []
    for fd, ad, gs in combos:
        total = fd + ad + gs
        cases.append(
            (
                f"lams_total_{total}",
                triage_case(lams=lams_scores(fd=fd, ad=ad, gs=gs)),
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 3. FAST combinations (~8)
# ---------------------------------------------------------------------------


def fast_combinations() -> list[CasePair]:
    """All relevant FAST combinations."""
    combos = [
        (False, False, False, "fast_all_neg"),
        (True, False, False, "fast_face_only"),
        (False, True, False, "fast_arm_only"),
        (False, False, True, "fast_speech_only"),
        (True, True, False, "fast_face_arm"),
        (True, False, True, "fast_face_speech"),
        (False, True, True, "fast_arm_speech"),
        (True, True, True, "fast_all_pos"),
    ]
    cases: list[CasePair] = []
    for face, arm, speech, label in combos:
        cases.append(
            (
                label,
                triage_case(fast=fast_assessment(face=face, arm=arm, speech=speech)),
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 4. Degraded input cases (~10)
# ---------------------------------------------------------------------------


def degraded_input_cases() -> list[CasePair]:
    """Partial scale data, missing vitals — tests degraded-input handling."""
    from stroke_engine.core.models import LAMSAssessment, RACEAssessment

    cases: list[CasePair] = []

    # Partial RACE: only 3 of 5 components
    cases.append(
        (
            "degraded_race_partial",
            triage_case(
                race=RACEAssessment(
                    facial_palsy=2,
                    arm_motor=1,
                    leg_motor=None,
                    gaze_deviation=None,
                    aphasia_agnosia=1,
                ),
            ),
        )
    )
    # Partial LAMS: only arm_drift
    cases.append(
        (
            "degraded_lams_partial",
            triage_case(
                lams=LAMSAssessment(facial_droop=None, arm_drift=2, grip_strength=None),
            ),
        )
    )

    # No scales at all
    cases.append(
        (
            "degraded_no_scales",
            triage_case(fast=None, race=None, lams=None),
        )
    )

    # No vitals
    cases.append(
        (
            "degraded_no_vitals",
            triage_case(
                race=race_scores(fp=2, am=2, lm=1, gd=1, aa=1),
                sbp_mmhg=None,
                dbp_mmhg=None,
                heart_rate=None,
            ),
        )
    )

    # Missing age
    cases.append(
        (
            "degraded_no_age",
            triage_case(age=None, race=race_scores(fp=1, am=1, lm=1, gd=0, aa=1)),
        )
    )

    # Missing onset and not marked unknown
    cases.append(
        (
            "degraded_no_onset_info",
            triage_case(
                symptom_onset=None,
                onset_unknown=False,
                race=race_scores(fp=1, am=1, lm=1, gd=1, aa=0),
            ),
        )
    )

    # Missing anticoagulation status
    cases.append(
        (
            "degraded_no_anticoag",
            triage_case(
                on_blood_thinners=None,
                race=race_scores(fp=2, am=1, lm=1, gd=1, aa=1),
            ),
        )
    )

    # FAST only with partial assessment
    cases.append(
        (
            "degraded_fast_partial",
            triage_case(fast=fast_assessment(face=True, arm=None, speech=None)),
        )
    )

    # Absolute minimum: nothing but case_id
    cases.append(
        (
            "degraded_absolute_minimum",
            TriageCase(),
        )
    )

    # Only glucose available (no BP, no HR)
    cases.append(
        (
            "degraded_glucose_only_vital",
            triage_case(
                sbp_mmhg=None,
                dbp_mmhg=None,
                heart_rate=None,
                glucose_mmol=8.5,
                race=race_scores(fp=1, am=1, lm=0, gd=0, aa=0),
            ),
        )
    )

    return cases


# ---------------------------------------------------------------------------
# 5. South African facility cases (~12)
# ---------------------------------------------------------------------------


def sa_facility_cases() -> list[CasePair]:
    """SA facility tiers x provinces x urban/rural transfer times."""
    cases: list[CasePair] = []

    # Facility tiers with typical urban transfer
    for tier in [
        FacilityTier.PHC,
        FacilityTier.DISTRICT,
        FacilityTier.REGIONAL,
        FacilityTier.TERTIARY,
    ]:
        cases.append(
            (
                f"sa_{tier.value}_urban",
                triage_case(
                    facility_tier=tier,
                    province="Gauteng",
                    estimated_transfer_minutes=20,
                    race=race_scores(fp=2, am=2, lm=1, gd=1, aa=1),
                ),
            )
        )

    # Province variation with peri-urban transfer
    for prov in ["Western Cape", "KwaZulu-Natal", "Eastern Cape"]:
        label_slug = prov.lower().replace(" ", "_").replace("-", "_")
        cases.append(
            (
                f"sa_district_{label_slug}",
                triage_case(
                    facility_tier=FacilityTier.DISTRICT,
                    province=prov,
                    estimated_transfer_minutes=60,
                    race=race_scores(fp=1, am=1, lm=1, gd=1, aa=0),
                ),
            )
        )

    # Rural scenarios with long transfer
    for prov in ["Limpopo", "Eastern Cape", "Mpumalanga"]:
        label_slug = prov.lower().replace(" ", "_")
        cases.append(
            (
                f"sa_phc_rural_{label_slug}",
                triage_case(
                    facility_tier=FacilityTier.PHC,
                    province=prov,
                    estimated_transfer_minutes=180,
                    race=race_scores(fp=2, am=1, lm=1, gd=1, aa=1),
                ),
            )
        )

    # Tertiary with no transfer needed
    cases.append(
        (
            "sa_tertiary_no_transfer",
            triage_case(
                facility_tier=FacilityTier.TERTIARY,
                province="Gauteng",
                estimated_transfer_minutes=0,
                race=race_scores(fp=2, am=2, lm=2, gd=1, aa=2),
            ),
        )
    )
    # Very remote: 300 min transfer
    cases.append(
        (
            "sa_phc_very_remote",
            triage_case(
                facility_tier=FacilityTier.PHC,
                province="Northern Cape",
                estimated_transfer_minutes=300,
                race=race_scores(fp=2, am=2, lm=1, gd=1, aa=1),
            ),
        )
    )

    return cases


# ---------------------------------------------------------------------------
# 6. Prehospital timing cases (~8)
# ---------------------------------------------------------------------------


def prehospital_timing_cases() -> list[CasePair]:
    """Known onset, unknown, wake-up, and late presentations."""
    cases: list[CasePair] = []

    # Known onset: 30 min (very early)
    cases.append(
        (
            "timing_30min",
            triage_case(
                symptom_onset=time_ago(minutes=30),
                race=race_scores(fp=1, am=1, lm=1, gd=1, aa=0),
            ),
        )
    )
    # Known onset: 2 h
    cases.append(
        (
            "timing_2h",
            triage_case(
                symptom_onset=time_ago(hours=2),
                race=race_scores(fp=2, am=1, lm=1, gd=1, aa=1),
            ),
        )
    )
    # Known onset: 5 h (past tPA window)
    cases.append(
        (
            "timing_5h",
            triage_case(
                symptom_onset=time_ago(hours=5),
                race=race_scores(fp=2, am=2, lm=1, gd=1, aa=1),
            ),
        )
    )
    # Unknown onset
    cases.append(
        (
            "timing_unknown",
            triage_case(
                symptom_onset=None,
                onset_unknown=True,
                race=race_scores(fp=1, am=1, lm=1, gd=0, aa=1),
            ),
        )
    )
    # Wake-up stroke
    cases.append(
        (
            "timing_wakeup",
            triage_case(
                symptom_onset=None,
                last_known_well=time_ago(hours=8),
                wake_up_stroke=True,
                onset_unknown=True,
                race=race_scores(fp=2, am=1, lm=1, gd=1, aa=1),
            ),
        )
    )
    # Late: > 6 h known onset
    cases.append(
        (
            "timing_late_8h",
            triage_case(
                symptom_onset=time_ago(hours=8),
                race=race_scores(fp=2, am=2, lm=2, gd=1, aa=1),
            ),
        )
    )
    # Very late: > 24 h
    cases.append(
        (
            "timing_very_late_30h",
            triage_case(
                symptom_onset=time_ago(hours=30),
                race=race_scores(fp=1, am=1, lm=0, gd=0, aa=0),
            ),
        )
    )
    # Last known well only (no symptom onset)
    cases.append(
        (
            "timing_lkw_only_4h",
            triage_case(
                symptom_onset=None,
                last_known_well=time_ago(hours=4),
                race=race_scores(fp=1, am=1, lm=1, gd=1, aa=0),
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 7. Multi-scale agreement cases (~6)
# ---------------------------------------------------------------------------


def multi_scale_cases() -> list[CasePair]:
    """Multiple scales assessed on the same patient — tests scale priority."""
    cases: list[CasePair] = []

    # RACE + LAMS agreement (both high)
    cases.append(
        (
            "multi_race_lams_agree_high",
            triage_case(
                race=race_scores(fp=2, am=2, lm=1, gd=1, aa=1),  # RACE 7
                lams=lams_scores(fd=1, ad=2, gs=2),  # LAMS 5
            ),
        )
    )
    # RACE + LAMS agreement (both low)
    cases.append(
        (
            "multi_race_lams_agree_low",
            triage_case(
                race=race_scores(fp=0, am=0, lm=1, gd=0, aa=0),  # RACE 1
                lams=lams_scores(fd=0, ad=0, gs=1),  # LAMS 1
            ),
        )
    )
    # RACE + FAST
    cases.append(
        (
            "multi_race_fast",
            triage_case(
                race=race_scores(fp=2, am=1, lm=1, gd=1, aa=1),  # RACE 6
                fast=fast_assessment(face=True, arm=True, speech=True),
            ),
        )
    )
    # All three scales
    cases.append(
        (
            "multi_all_three",
            triage_case(
                race=race_scores(fp=2, am=2, lm=1, gd=1, aa=2),  # RACE 8
                lams=lams_scores(fd=1, ad=2, gs=2),  # LAMS 5
                fast=fast_assessment(face=True, arm=True, speech=True),
            ),
        )
    )
    # Conflicting: RACE low but LAMS high
    cases.append(
        (
            "multi_conflict_race_low_lams_high",
            triage_case(
                race=race_scores(fp=0, am=1, lm=1, gd=0, aa=1),  # RACE 3
                lams=lams_scores(fd=1, ad=2, gs=2),  # LAMS 5
            ),
        )
    )
    # Conflicting: RACE high but LAMS low
    cases.append(
        (
            "multi_conflict_race_high_lams_low",
            triage_case(
                race=race_scores(fp=2, am=2, lm=1, gd=1, aa=0),  # RACE 6
                lams=lams_scores(fd=0, ad=1, gs=0),  # LAMS 1
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# Main aggregator
# ---------------------------------------------------------------------------


def build_triage_case_set() -> list[CasePair]:
    """Return all triage engine synthetic cases as ``(label, TriageCase)``."""
    all_cases: list[CasePair] = []
    all_cases.extend(race_score_spectrum())
    all_cases.extend(lams_score_spectrum())
    all_cases.extend(fast_combinations())
    all_cases.extend(degraded_input_cases())
    all_cases.extend(sa_facility_cases())
    all_cases.extend(prehospital_timing_cases())
    all_cases.extend(multi_scale_cases())
    return all_cases
