"""
Synthetic StrokeCase scenarios for the transfer decision engine.

Each generator function returns a list of ``(label, StrokeCase)`` tuples.
The key parameter is ``transfer_time_minutes`` and its interaction with
onset time and center type.

Target: ~30 cases across 6 transfer scenario categories.

For research/education only. NOT for clinical use.
"""

from experiments.cases.builders import stroke_case, time_ago
from stroke_engine.core.models import CenterType, FacilityProfile, StrokeCase

CasePair = tuple[str, StrokeCase]


# ---------------------------------------------------------------------------
# 1. Short transfer cases (~6)
# ---------------------------------------------------------------------------


def short_transfer_cases() -> list[CasePair]:
    """Short transfers (15-60 min), early onset, LVO detected."""
    cases: list[CasePair] = []

    for mins in [15, 30, 45, 60]:
        cases.append(
            (
                f"transfer_short_{mins}min",
                stroke_case(
                    symptom_onset=time_ago(hours=2),
                    nihss=14,
                    aspects=7,
                    lvo_detected=True,
                    lvo_probability=0.9,
                    transfer_time_minutes=mins,
                    center_type=CenterType.PRIMARY,
                ),
            )
        )

    # Short transfer with late onset (3.5 h)
    cases.append(
        (
            "transfer_short_30min_late_onset",
            stroke_case(
                symptom_onset=time_ago(hours=3, minutes=30),
                nihss=12,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.85,
                transfer_time_minutes=30,
                center_type=CenterType.PRIMARY,
            ),
        )
    )
    # Short transfer with no LVO (transfer may not be indicated)
    cases.append(
        (
            "transfer_short_30min_no_lvo",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=8,
                aspects=8,
                lvo_detected=False,
                lvo_probability=0.2,
                transfer_time_minutes=30,
                center_type=CenterType.PRIMARY,
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 2. Medium transfer cases (~6)
# ---------------------------------------------------------------------------


def medium_transfer_cases() -> list[CasePair]:
    """Medium transfers (75-120 min), various onset times."""
    cases: list[CasePair] = []

    for mins, onset_h in [(75, 1), (90, 2), (105, 3), (120, 4)]:
        cases.append(
            (
                f"transfer_medium_{mins}min_onset_{onset_h}h",
                stroke_case(
                    symptom_onset=time_ago(hours=onset_h),
                    nihss=14,
                    aspects=7,
                    lvo_detected=True,
                    lvo_probability=0.85,
                    transfer_time_minutes=mins,
                    center_type=CenterType.PRIMARY,
                ),
            )
        )

    # Medium transfer with DOAC (anticoagulated)
    cases.append(
        (
            "transfer_medium_90min_doac",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=12,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.8,
                transfer_time_minutes=90,
                center_type=CenterType.PRIMARY,
                on_anticoagulation=True,
                anticoagulant_type="apixaban",
                last_anticoagulant_dose_hours=12,
            ),
        )
    )
    # Medium transfer with low ASPECTS
    cases.append(
        (
            "transfer_medium_90min_low_aspects",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=16,
                aspects=4,
                lvo_detected=True,
                lvo_probability=0.9,
                transfer_time_minutes=90,
                center_type=CenterType.PRIMARY,
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 3. Long transfer cases (~5)
# ---------------------------------------------------------------------------


def long_transfer_cases() -> list[CasePair]:
    """Long transfers (150-300 min) — tests benefit decay at extremes."""
    cases: list[CasePair] = []

    for mins in [150, 180, 240, 300]:
        cases.append(
            (
                f"transfer_long_{mins}min",
                stroke_case(
                    symptom_onset=time_ago(hours=1),
                    nihss=16,
                    aspects=7,
                    lvo_detected=True,
                    lvo_probability=0.9,
                    transfer_time_minutes=mins,
                    center_type=CenterType.PRIMARY,
                ),
            )
        )

    # Long transfer with extended-window patient
    cases.append(
        (
            "transfer_long_180min_extended_window",
            stroke_case(
                symptom_onset=time_ago(hours=8),
                nihss=14,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.85,
                transfer_time_minutes=180,
                center_type=CenterType.PRIMARY,
                favorable_perfusion_imaging=True,
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 4. Already at EVT centre cases (~4)
# ---------------------------------------------------------------------------


def at_evt_centre_cases() -> list[CasePair]:
    """Patient already at thrombectomy/comprehensive centre — no transfer needed."""
    cases: list[CasePair] = []

    cases.append(
        (
            "at_evt_thrombectomy_0min",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=14,
                aspects=8,
                lvo_detected=True,
                lvo_probability=0.9,
                transfer_time_minutes=0,
                center_type=CenterType.THROMBECTOMY_CAPABLE,
            ),
        )
    )
    cases.append(
        (
            "at_evt_comprehensive_0min",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=16,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.85,
                transfer_time_minutes=0,
                center_type=CenterType.COMPREHENSIVE,
            ),
        )
    )
    # EVT centre but late presentation
    cases.append(
        (
            "at_evt_comprehensive_late",
            stroke_case(
                symptom_onset=time_ago(hours=6),
                nihss=14,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.9,
                transfer_time_minutes=0,
                center_type=CenterType.COMPREHENSIVE,
            ),
        )
    )
    # EVT centre with no LVO
    cases.append(
        (
            "at_evt_comprehensive_no_lvo",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=8,
                aspects=8,
                lvo_detected=False,
                lvo_probability=0.2,
                transfer_time_minutes=0,
                center_type=CenterType.COMPREHENSIVE,
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 5. Time pressure cases (~4)
# ---------------------------------------------------------------------------


def time_pressure_cases() -> list[CasePair]:
    """Late onset + transfer time = approaches or exceeds 24 h window."""
    cases: list[CasePair] = []

    # 20 h onset + 180 min transfer → ~23 h + overhead → borderline
    cases.append(
        (
            "time_pressure_20h_180min",
            stroke_case(
                symptom_onset=time_ago(hours=20),
                nihss=14,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.85,
                transfer_time_minutes=180,
                center_type=CenterType.PRIMARY,
                favorable_perfusion_imaging=True,
            ),
        )
    )
    # 22 h onset + 120 min → exceeds window
    cases.append(
        (
            "time_pressure_22h_120min",
            stroke_case(
                symptom_onset=time_ago(hours=22),
                nihss=14,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.9,
                transfer_time_minutes=120,
                center_type=CenterType.PRIMARY,
                favorable_perfusion_imaging=True,
            ),
        )
    )
    # 12 h onset + 300 min rural → likely exceeds
    cases.append(
        (
            "time_pressure_12h_300min_rural",
            stroke_case(
                symptom_onset=time_ago(hours=12),
                nihss=16,
                aspects=6,
                lvo_detected=True,
                lvo_probability=0.9,
                transfer_time_minutes=300,
                center_type=CenterType.PRIMARY,
            ),
        )
    )
    # 5 h onset + 60 min → within standard window with margin
    cases.append(
        (
            "time_pressure_5h_60min_tight",
            stroke_case(
                symptom_onset=time_ago(hours=5),
                nihss=14,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.85,
                transfer_time_minutes=60,
                center_type=CenterType.PRIMARY,
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 6. FacilityProfile cases (~5)
# ---------------------------------------------------------------------------

# Pre-built facility profiles for testing
FACILITY_PROFILES = {
    "phc": FacilityProfile(
        facility_id="phc-001",
        facility_name="Limpopo PHC Clinic",
        tier="phc",
        dtn_target_minutes=90,
        ct_available=False,
        cta_available=False,
        evt_capable=False,
        tpa_available=False,
        transfer_to_nearest_evt_minutes=180,
    ),
    "district": FacilityProfile(
        facility_id="dist-001",
        facility_name="Mopani District Hospital",
        tier="district",
        dtn_target_minutes=60,
        ct_available=True,
        cta_available=False,
        evt_capable=False,
        tpa_available=True,
        transfer_to_nearest_evt_minutes=90,
    ),
    "regional": FacilityProfile(
        facility_id="reg-001",
        facility_name="Polokwane Provincial Hospital",
        tier="regional",
        dtn_target_minutes=45,
        ct_available=True,
        cta_available=True,
        ctp_available=True,
        evt_capable=False,
        tpa_available=True,
        transfer_to_nearest_evt_minutes=30,
    ),
    "tertiary": FacilityProfile(
        facility_id="tert-001",
        facility_name="Groote Schuur CSC",
        tier="tertiary",
        dtn_target_minutes=40,
        dtp_target_minutes=90,
        ct_available=True,
        cta_available=True,
        ctp_available=True,
        mri_available=True,
        evt_capable=True,
        tpa_available=True,
        neurosurgeon_available=True,
    ),
    "academic": FacilityProfile(
        facility_id="acad-001",
        facility_name="Tygerberg Academic Hospital",
        tier="tertiary",
        dtn_target_minutes=35,
        dtp_target_minutes=80,
        ct_available=True,
        cta_available=True,
        ctp_available=True,
        mri_available=True,
        evt_capable=True,
        tpa_available=True,
        neurosurgeon_available=True,
    ),
}


def facility_profile_cases() -> list[CasePair]:
    """Transfer cases paired with FacilityProfile data for tier-aware routing.

    Tests how facility capabilities affect transfer recommendations.
    """
    cases: list[CasePair] = []

    # PHC clinic — no CT, no tPA → always transfer
    cases.append(
        (
            "facility_phc_lvo_early",
            stroke_case(
                symptom_onset=time_ago(hours=1, minutes=30),
                nihss=16,
                lvo_detected=True,
                lvo_probability=0.90,
                transfer_time_minutes=180,
                center_type=CenterType.PRIMARY,
            ),
        )
    )

    # District hospital — CT available, tPA available → drip and ship
    cases.append(
        (
            "facility_district_lvo_2h",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=14,
                lvo_detected=True,
                lvo_probability=0.88,
                transfer_time_minutes=90,
                center_type=CenterType.PRIMARY,
                cta_available=False,
            ),
        )
    )

    # Regional hospital — CTA/CTP available, can confirm before transfer
    cases.append(
        (
            "facility_regional_lvo_3h",
            stroke_case(
                symptom_onset=time_ago(hours=3),
                nihss=15,
                lvo_detected=True,
                lvo_probability=0.92,
                transfer_time_minutes=30,
                center_type=CenterType.PRIMARY,
                cta_available=True,
            ),
        )
    )

    # Tertiary CSC — EVT capable, no transfer needed
    cases.append(
        (
            "facility_tertiary_lvo_2h",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=18,
                lvo_detected=True,
                lvo_probability=0.95,
                center_type=CenterType.THROMBECTOMY_CAPABLE,
                cta_available=True,
            ),
        )
    )

    # District hospital with ICH — manage locally, no EVT transfer
    cases.append(
        (
            "facility_district_ich",
            stroke_case(
                symptom_onset=time_ago(hours=1),
                nihss=20,
                ich_detected=True,
                lvo_detected=False,
                transfer_time_minutes=90,
                center_type=CenterType.PRIMARY,
            ),
        )
    )

    return cases


# ---------------------------------------------------------------------------
# Main aggregator
# ---------------------------------------------------------------------------


def build_transfer_case_set() -> list[CasePair]:
    """Return all transfer engine synthetic cases as ``(label, StrokeCase)``."""
    all_cases: list[CasePair] = []
    all_cases.extend(short_transfer_cases())
    all_cases.extend(medium_transfer_cases())
    all_cases.extend(long_transfer_cases())
    all_cases.extend(at_evt_centre_cases())
    all_cases.extend(time_pressure_cases())
    all_cases.extend(facility_profile_cases())
    return all_cases
