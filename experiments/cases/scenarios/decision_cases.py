"""
Synthetic StrokeCase scenarios for the standard decision engine.

Each generator function returns a list of ``(label, StrokeCase)`` tuples.
Labels are short identifiers suitable for thesis cross-referencing
(e.g. ``"tpa_window_2h"``, ``"doac_apixaban_recent"``).

Target: ~120 cases across 10 clinical scenario categories.

For research/education only. NOT for clinical use.
"""

from experiments.cases.builders import stroke_case, time_ago
from stroke_engine.core.models import CenterType, StrokeCase

CasePair = tuple[str, StrokeCase]


# ---------------------------------------------------------------------------
# 1. Time window cases (~15)
# ---------------------------------------------------------------------------


def time_window_cases() -> list[CasePair]:
    """Cases spanning the full onset-to-treatment timeline.

    Tests tPA cutoff (4.5 h), standard EVT (6 h), and extended EVT (24 h).
    All other parameters held constant at base defaults.
    """
    hours = [1, 2, 3, 4, 4.25, 5, 6, 8, 12, 16, 20, 24, 30]
    cases: list[CasePair] = []
    for h in hours:
        label = f"time_{h}h"
        cases.append(
            (
                label,
                stroke_case(
                    symptom_onset=time_ago(hours=h),
                    arrival_time=time_ago(minutes=30),
                ),
            )
        )
    # Edge: exactly at tPA boundary (4.5h = 270 min)
    cases.append(
        (
            "time_4.5h_exact",
            stroke_case(
                symptom_onset=time_ago(hours=4, minutes=30),
                arrival_time=time_ago(minutes=30),
            ),
        )
    )
    # Edge: 1 minute before tPA cutoff
    cases.append(
        (
            "time_4h29m",
            stroke_case(
                symptom_onset=time_ago(hours=4, minutes=29),
                arrival_time=time_ago(minutes=30),
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 2. Contraindication cases (~15)
# ---------------------------------------------------------------------------


def contraindication_cases() -> list[CasePair]:
    """Cases with individual absolute/relative contraindications to tPA."""
    cases: list[CasePair] = []

    # ICH detected
    cases.append(("contra_ich_detected", stroke_case(ich_detected=True)))

    # High SBP
    for sbp in [186, 195, 220]:
        cases.append((f"contra_sbp_{sbp}", stroke_case(sbp_mmhg=sbp)))

    # High DBP
    cases.append(("contra_dbp_112", stroke_case(dbp_mmhg=112)))
    cases.append(("contra_dbp_120", stroke_case(dbp_mmhg=120)))

    # Elevated INR (on warfarin)
    for inr_val in [1.8, 2.5]:
        cases.append(
            (
                f"contra_inr_{inr_val}",
                stroke_case(
                    on_anticoagulation=True,
                    anticoagulant_type="warfarin",
                    inr=inr_val,
                ),
            )
        )

    # Low platelets
    for plt in [50, 80]:
        cases.append((f"contra_plt_{plt}", stroke_case(platelet_count=plt)))

    # Recent surgery
    for days in [3, 7, 14]:
        cases.append((f"contra_surgery_{days}d", stroke_case(recent_surgery_days=days)))

    # History of ICH
    cases.append(("contra_history_ich", stroke_case(history_ich=True)))

    # Hypoglycemia (stroke mimic)
    cases.append(("contra_glucose_low_2.0", stroke_case(glucose_mmol=2.0)))

    # Severe hyperglycemia (relative)
    cases.append(("contra_glucose_high_25.0", stroke_case(glucose_mmol=25.0)))

    return cases


# ---------------------------------------------------------------------------
# 3. DOAC cases (~12)
# ---------------------------------------------------------------------------


def doac_cases() -> list[CasePair]:
    """DOAC anticoagulation scenarios: 4 agents x 3 pathways."""
    agents = ["apixaban", "rivaroxaban", "dabigatran", "edoxaban"]
    cases: list[CasePair] = []

    for agent in agents:
        # Recent dose (<48 h) — tPA contraindicated
        cases.append(
            (
                f"doac_{agent}_recent",
                stroke_case(
                    on_anticoagulation=True,
                    anticoagulant_type=agent,
                    last_anticoagulant_dose_hours=12,
                    inr=1.2,
                ),
            )
        )
        # Cleared (>48 h) — tPA may be eligible
        cases.append(
            (
                f"doac_{agent}_cleared",
                stroke_case(
                    on_anticoagulation=True,
                    anticoagulant_type=agent,
                    last_anticoagulant_dose_hours=60,
                    inr=1.0,
                ),
            )
        )
        # Reversal given — tPA may be eligible
        cases.append(
            (
                f"doac_{agent}_reversal",
                stroke_case(
                    on_anticoagulation=True,
                    anticoagulant_type=agent,
                    last_anticoagulant_dose_hours=6,
                    anticoagulant_reversal_given=True,
                    inr=1.1,
                ),
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 4. Wake-up / unknown onset cases (~8)
# ---------------------------------------------------------------------------


def wake_up_cases() -> list[CasePair]:
    """Wake-up stroke and unknown onset scenarios."""
    cases: list[CasePair] = []

    # Wake-up stroke with favorable perfusion imaging
    cases.append(
        (
            "wakeup_perfusion_favorable",
            stroke_case(
                symptom_onset=time_ago(hours=8),
                last_known_well=time_ago(hours=10),
                onset_unknown=True,
                wake_up_stroke=True,
                favorable_perfusion_imaging=True,
                center_type=CenterType.THROMBECTOMY_CAPABLE,
            ),
        )
    )
    # Wake-up stroke without perfusion imaging
    cases.append(
        (
            "wakeup_no_perfusion",
            stroke_case(
                symptom_onset=time_ago(hours=8),
                last_known_well=time_ago(hours=10),
                onset_unknown=True,
                wake_up_stroke=True,
                favorable_perfusion_imaging=None,
                center_type=CenterType.THROMBECTOMY_CAPABLE,
            ),
        )
    )
    # Wake-up stroke with unfavorable perfusion
    cases.append(
        (
            "wakeup_perfusion_unfavorable",
            stroke_case(
                symptom_onset=time_ago(hours=8),
                last_known_well=time_ago(hours=10),
                onset_unknown=True,
                wake_up_stroke=True,
                favorable_perfusion_imaging=False,
                center_type=CenterType.THROMBECTOMY_CAPABLE,
            ),
        )
    )

    # Unknown onset (not wake-up) with LVO
    cases.append(
        (
            "unknown_onset_lvo",
            stroke_case(
                symptom_onset=None,
                last_known_well=time_ago(hours=6),
                onset_unknown=True,
                lvo_detected=True,
                lvo_probability=0.85,
                center_type=CenterType.THROMBECTOMY_CAPABLE,
            ),
        )
    )
    # Unknown onset without LVO
    cases.append(
        (
            "unknown_onset_no_lvo",
            stroke_case(
                symptom_onset=None,
                last_known_well=time_ago(hours=4),
                onset_unknown=True,
                lvo_detected=False,
                lvo_probability=0.2,
            ),
        )
    )

    # Last known well 3 h ago (short window)
    cases.append(
        (
            "unknown_onset_lkw_3h",
            stroke_case(
                symptom_onset=None,
                last_known_well=time_ago(hours=3),
                onset_unknown=True,
            ),
        )
    )
    # Last known well 18 h ago (extended window territory)
    cases.append(
        (
            "unknown_onset_lkw_18h",
            stroke_case(
                symptom_onset=None,
                last_known_well=time_ago(hours=18),
                onset_unknown=True,
                favorable_perfusion_imaging=True,
                center_type=CenterType.COMPREHENSIVE,
            ),
        )
    )
    # Found down — no timing at all
    cases.append(
        (
            "found_down_no_timing",
            stroke_case(
                symptom_onset=None,
                last_known_well=None,
                onset_unknown=True,
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 5. LVO cases (~15)
# ---------------------------------------------------------------------------


def lvo_cases() -> list[CasePair]:
    """Vary LVO location, ASPECTS, probability, and CTA availability."""
    cases: list[CasePair] = []

    # Different LVO locations
    for loc in ["M1", "M2", "ICA", "BA"]:
        cases.append(
            (
                f"lvo_location_{loc.lower()}",
                stroke_case(
                    lvo_location=loc,
                    lvo_detected=True,
                    lvo_probability=0.9,
                    nihss=14,
                    center_type=CenterType.THROMBECTOMY_CAPABLE,
                ),
            )
        )

    # ASPECTS spectrum
    for asp in [3, 5, 6, 7, 8, 10]:
        cases.append(
            (
                f"lvo_aspects_{asp}",
                stroke_case(
                    aspects=asp,
                    lvo_detected=True,
                    lvo_probability=0.85,
                    nihss=14,
                ),
            )
        )

    # LVO probability spectrum
    for prob in [0.3, 0.5, 0.7, 0.9]:
        cases.append(
            (
                f"lvo_prob_{prob}",
                stroke_case(
                    lvo_probability=prob,
                    lvo_detected=prob >= 0.5,
                    nihss=12,
                ),
            )
        )

    # No CTA available
    cases.append(
        (
            "lvo_no_cta",
            stroke_case(
                cta_available=False,
                lvo_detected=None,
                lvo_probability=0.6,
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 6. Severity spectrum (~10)
# ---------------------------------------------------------------------------


def severity_spectrum() -> list[CasePair]:
    """NIHSS from 0 to 42, all other parameters constant."""
    cases: list[CasePair] = []
    for nihss in [0, 3, 6, 8, 12, 15, 20, 25, 35, 42]:
        cases.append(
            (
                f"nihss_{nihss}",
                stroke_case(nihss=nihss),
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 7. Borderline cases (~12)
# ---------------------------------------------------------------------------


def borderline_cases() -> list[CasePair]:
    """Values near eligibility thresholds — high uncertainty expected."""
    cases: list[CasePair] = []

    # SBP near 185 limit
    for sbp in [175, 180, 184]:
        cases.append((f"border_sbp_{sbp}", stroke_case(sbp_mmhg=sbp)))

    # Time near 4.5 h tPA limit (240, 255, 269 min)
    for mins in [240, 255, 269]:
        cases.append(
            (
                f"border_time_{mins}min",
                stroke_case(symptom_onset=time_ago(minutes=mins)),
            )
        )

    # INR near 1.7 limit
    for inr_val in [1.5, 1.6, 1.69]:
        cases.append(
            (
                f"border_inr_{inr_val}",
                stroke_case(
                    on_anticoagulation=True,
                    anticoagulant_type="warfarin",
                    inr=inr_val,
                ),
            )
        )

    # NIHSS near EVT minimum
    for nihss in [6, 7, 8]:
        cases.append((f"border_nihss_{nihss}", stroke_case(nihss=nihss)))

    return cases


# ---------------------------------------------------------------------------
# 8. Missing data cases (~8)
# ---------------------------------------------------------------------------


def missing_data_cases() -> list[CasePair]:
    """Cases with varying degrees of missing clinical data."""
    cases: list[CasePair] = []

    # No NIHSS
    cases.append(
        (
            "missing_nihss",
            stroke_case(nihss=None),
        )
    )
    # No onset time
    cases.append(
        (
            "missing_onset",
            stroke_case(symptom_onset=None, last_known_well=None),
        )
    )
    # No labs (INR, platelets)
    cases.append(
        (
            "missing_labs",
            stroke_case(inr=None, platelet_count=None),
        )
    )
    # No imaging (ASPECTS, ICH status)
    cases.append(
        (
            "missing_imaging",
            stroke_case(aspects=None, ich_detected=None),
        )
    )
    # No LVO data
    cases.append(
        (
            "missing_lvo",
            stroke_case(lvo_detected=None, lvo_probability=None),
        )
    )
    # Minimal viable: only demographics + ich_detected
    cases.append(
        (
            "missing_minimal_viable",
            stroke_case(
                nihss=None,
                aspects=None,
                symptom_onset=None,
                last_known_well=None,
                inr=None,
                platelet_count=None,
                sbp_mmhg=None,
                dbp_mmhg=None,
                glucose_mmol=None,
                lvo_detected=None,
                lvo_probability=None,
            ),
        )
    )
    # Only demographics (no clinical data except ich)
    cases.append(
        (
            "missing_demographics_only",
            stroke_case(
                age=70,
                nihss=None,
                aspects=None,
                symptom_onset=None,
                last_known_well=None,
                inr=None,
                platelet_count=None,
                sbp_mmhg=None,
                dbp_mmhg=None,
                glucose_mmol=None,
                lvo_detected=None,
                lvo_probability=None,
                weight_kg=None,
            ),
        )
    )
    # No vitals
    cases.append(
        (
            "missing_vitals",
            stroke_case(
                sbp_mmhg=None,
                dbp_mmhg=None,
                glucose_mmol=None,
            ),
        )
    )
    return cases


# ---------------------------------------------------------------------------
# 9. Demographics cases (~12)
# ---------------------------------------------------------------------------


def demographics_cases() -> list[CasePair]:
    """Vary age, center type, baseline mRS, weight."""
    cases: list[CasePair] = []

    # Age spectrum
    for age in [20, 45, 65, 80, 95]:
        cases.append((f"demo_age_{age}", stroke_case(age=age)))

    # Center types
    for ct in [CenterType.PRIMARY, CenterType.THROMBECTOMY_CAPABLE, CenterType.COMPREHENSIVE]:
        cases.append((f"demo_center_{ct.value}", stroke_case(center_type=ct)))

    # Baseline mRS
    for mrs in [0, 2, 4]:
        cases.append((f"demo_mrs_{mrs}", stroke_case(mrs_baseline=mrs)))

    # Weight extremes
    for wt in [50, 120]:
        cases.append((f"demo_weight_{wt}kg", stroke_case(weight_kg=wt)))

    return cases


# ---------------------------------------------------------------------------
# 10. Target recommendation cases (~15)
# ---------------------------------------------------------------------------


def target_recommendation_cases() -> list[CasePair]:
    """Cases designed to elicit specific recommendation outcomes.

    Three cases per recommendation type, serving as ground-truth
    validation for the decision engine.
    """
    cases: list[CasePair] = []

    # --- tPA only (within window, no LVO, eligible) ---
    cases.append(
        (
            "target_tpa_only_1",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=8,
                aspects=9,
                lvo_detected=False,
                lvo_probability=0.2,
                sbp_mmhg=160,
                inr=1.0,
                platelet_count=250,
            ),
        )
    )
    cases.append(
        (
            "target_tpa_only_2",
            stroke_case(
                symptom_onset=time_ago(hours=3),
                nihss=6,
                aspects=9,
                lvo_detected=False,
                lvo_probability=0.15,
                sbp_mmhg=150,
                age=55,
            ),
        )
    )
    cases.append(
        (
            "target_tpa_only_3",
            stroke_case(
                symptom_onset=time_ago(hours=1),
                nihss=10,
                aspects=8,
                lvo_detected=False,
                lvo_probability=0.3,
                sbp_mmhg=155,
            ),
        )
    )

    # --- EVT only (past tPA window, LVO present, within EVT window) ---
    cases.append(
        (
            "target_evt_only_1",
            stroke_case(
                symptom_onset=time_ago(hours=5),
                nihss=14,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.9,
                center_type=CenterType.THROMBECTOMY_CAPABLE,
            ),
        )
    )
    cases.append(
        (
            "target_evt_only_2",
            stroke_case(
                symptom_onset=time_ago(hours=5, minutes=30),
                nihss=16,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.85,
                center_type=CenterType.COMPREHENSIVE,
            ),
        )
    )
    cases.append(
        (
            "target_evt_only_3",
            stroke_case(
                symptom_onset=time_ago(hours=5),
                nihss=12,
                aspects=8,
                lvo_detected=True,
                lvo_probability=0.9,
                sbp_mmhg=190,  # SBP too high for tPA but EVT OK
            ),
        )
    )

    # --- Bridging (within tPA window + LVO present) ---
    cases.append(
        (
            "target_bridging_1",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=14,
                aspects=8,
                lvo_detected=True,
                lvo_probability=0.9,
                sbp_mmhg=160,
                center_type=CenterType.PRIMARY,
            ),
        )
    )
    cases.append(
        (
            "target_bridging_2",
            stroke_case(
                symptom_onset=time_ago(hours=1),
                nihss=18,
                aspects=7,
                lvo_detected=True,
                lvo_probability=0.85,
                sbp_mmhg=155,
                center_type=CenterType.THROMBECTOMY_CAPABLE,
            ),
        )
    )
    cases.append(
        (
            "target_bridging_3",
            stroke_case(
                symptom_onset=time_ago(hours=3),
                nihss=12,
                aspects=8,
                lvo_detected=True,
                lvo_probability=0.8,
                sbp_mmhg=165,
            ),
        )
    )

    # --- Conservative (ICH, or major contraindication, or late) ---
    cases.append(
        (
            "target_conservative_1",
            stroke_case(ich_detected=True, nihss=12),
        )
    )
    cases.append(
        (
            "target_conservative_2",
            stroke_case(
                symptom_onset=time_ago(hours=30),
                nihss=8,
                aspects=8,
                lvo_detected=False,
                lvo_probability=0.2,
            ),
        )
    )
    cases.append(
        (
            "target_conservative_3",
            stroke_case(
                symptom_onset=time_ago(hours=2),
                nihss=10,
                aspects=8,
                lvo_detected=False,
                lvo_probability=0.2,
                sbp_mmhg=195,
                history_ich=True,
                recent_surgery_days=3,
            ),
        )
    )

    # --- Defer (insufficient data for confident recommendation) ---
    cases.append(
        (
            "target_defer_1",
            stroke_case(
                nihss=None,
                aspects=None,
                symptom_onset=None,
                last_known_well=None,
                lvo_detected=None,
                lvo_probability=None,
                sbp_mmhg=None,
                inr=None,
                platelet_count=None,
            ),
        )
    )
    cases.append(
        (
            "target_defer_2",
            stroke_case(
                nihss=None,
                aspects=None,
                lvo_detected=None,
                lvo_probability=None,
                onset_unknown=True,
                symptom_onset=None,
                last_known_well=None,
            ),
        )
    )

    return cases


# ---------------------------------------------------------------------------
# 11. eGFR / contrast safety cases (~5)
# ---------------------------------------------------------------------------


def egfr_cases() -> list[CasePair]:
    """Cases spanning eGFR values for contrast-induced AKI risk assessment.

    Tests the imaging_safety.egfr_ci_aki_threshold (30 mL/min/1.73m²)
    from clinical_parameters.yaml — patients with low eGFR should receive
    warnings about CI-AKI risk with CTA/CTP.
    """
    cases: list[CasePair] = []

    # Severe renal impairment (eGFR <30 → warning expected)
    cases.append(
        (
            "egfr_15_severe",
            stroke_case(egfr_ml_min=15.0),
        )
    )
    cases.append(
        (
            "egfr_28_borderline_low",
            stroke_case(egfr_ml_min=28.0),
        )
    )

    # Moderate renal impairment (eGFR 30-60 → no CI-AKI warning)
    cases.append(
        (
            "egfr_45_moderate",
            stroke_case(egfr_ml_min=45.0),
        )
    )

    # Normal renal function (eGFR >60 → safe for contrast)
    cases.append(
        (
            "egfr_90_normal",
            stroke_case(egfr_ml_min=90.0),
        )
    )

    # eGFR not available (should proceed without warning)
    cases.append(
        (
            "egfr_none",
            stroke_case(egfr_ml_min=None),
        )
    )

    return cases


# ---------------------------------------------------------------------------
# 12. Posterior circulation cases (~5)
# ---------------------------------------------------------------------------


def posterior_circulation_cases() -> list[CasePair]:
    """Cases involving posterior circulation stroke (basilar artery occlusion).

    Tests the posterior_circulation_window_hours (24h) from YAML config.
    Posterior circulation cases should bypass ASPECTS requirements and
    have extended EVT windows per the BEST Trial (Liu et al. NEJM 2024).
    """
    cases: list[CasePair] = []

    # Early posterior (2h) — should be EVT eligible, ASPECTS bypass warning
    cases.append(
        (
            "posterior_2h_early",
            stroke_case(
                posterior_circulation=True,
                lvo_location="BA",
                nihss=16,
            ),
        )
    )

    # Late posterior (10h) — within extended 24h window
    cases.append(
        (
            "posterior_10h_extended_window",
            stroke_case(
                symptom_onset=time_ago(hours=10),
                posterior_circulation=True,
                lvo_location="BA",
                nihss=14,
                aspects=None,  # ASPECTS not applicable for posterior
            ),
        )
    )

    # Very late posterior (20h) — near edge of 24h window
    cases.append(
        (
            "posterior_20h_near_limit",
            stroke_case(
                symptom_onset=time_ago(hours=20),
                posterior_circulation=True,
                lvo_location="BA",
                nihss=18,
            ),
        )
    )

    # Beyond 24h window — should not be eligible
    cases.append(
        (
            "posterior_26h_beyond_window",
            stroke_case(
                symptom_onset=time_ago(hours=26),
                posterior_circulation=True,
                lvo_location="BA",
                nihss=14,
            ),
        )
    )

    # Anterior LVO for comparison (same timing as 10h posterior)
    cases.append(
        (
            "anterior_10h_no_perfusion",
            stroke_case(
                symptom_onset=time_ago(hours=10),
                posterior_circulation=False,
                lvo_location="M1",
                nihss=14,
                favorable_perfusion_imaging=False,
            ),
        )
    )

    return cases


# ---------------------------------------------------------------------------
# Main aggregator
# ---------------------------------------------------------------------------


def build_decision_case_set() -> list[CasePair]:
    """Return all decision engine synthetic cases as ``(label, StrokeCase)``."""
    all_cases: list[CasePair] = []
    all_cases.extend(time_window_cases())
    all_cases.extend(contraindication_cases())
    all_cases.extend(doac_cases())
    all_cases.extend(wake_up_cases())
    all_cases.extend(lvo_cases())
    all_cases.extend(severity_spectrum())
    all_cases.extend(borderline_cases())
    all_cases.extend(missing_data_cases())
    all_cases.extend(demographics_cases())
    all_cases.extend(target_recommendation_cases())
    all_cases.extend(egfr_cases())
    all_cases.extend(posterior_circulation_cases())
    return all_cases
