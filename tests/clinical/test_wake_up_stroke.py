"""
Tests for wake-up stroke and unknown onset handling.

References:
- AHA/ASA 2019: tPA contraindicated when onset time unknown
- DAWN Trial (Nogueira et al. NEJM 2018): EVT 6-24h from last known well with mismatch
- DEFUSE 3 (Albers et al. NEJM 2018): EVT 6-16h with perfusion mismatch
"""

from datetime import datetime, timedelta

from stroke_engine.core.models import CenterType, StrokeCase
from stroke_engine.decision import evaluate_case


class TestWakeUpTPAContraindication:
    """tPA is contraindicated for wake-up and unknown onset."""

    def test_wake_up_stroke_tpa_contraindicated(self):
        """
        Wake-up stroke: tPA contraindicated (onset cannot be confirmed within 4.5h).

        AHA/ASA 2019: Do not give tPA when symptom onset time is unknown.
        """
        case = StrokeCase(
            last_known_well=datetime.now() - timedelta(hours=10),  # Went to bed 10h ago
            symptom_onset=None,  # Unknown - woke with symptoms
            nihss=12,
            sbp_mmhg=170,
            dbp_mmhg=90,
            inr=1.0,
            platelet_count=200,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            wake_up_stroke=True,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False
        time_criteria = [c for c in result.tpa_eligibility.criteria if "time" in c.name.lower()]
        assert len(time_criteria) > 0
        assert time_criteria[0].met is False
        assert (
            "wake-up" in time_criteria[0].reason.lower()
            or "unknown" in time_criteria[0].reason.lower()
        )

    def test_onset_unknown_tpa_contraindicated(self):
        """Unknown onset (e.g. found down): tPA contraindicated."""
        case = StrokeCase(
            last_known_well=datetime.now() - timedelta(hours=5),
            symptom_onset=None,
            nihss=14,
            sbp_mmhg=165,
            inr=1.0,
            platelet_count=220,
            center_type=CenterType.PRIMARY,
            ich_detected=False,
            onset_unknown=True,
        )
        result = evaluate_case(case)
        assert result.tpa_eligibility is not None
        assert result.tpa_eligibility.eligible is False


class TestWakeUpEVTExtendedWindow:
    """EVT can be considered in extended window using last_known_well and perfusion imaging."""

    def test_wake_up_within_extended_window_uses_last_known_well(self):
        """
        For wake-up stroke, time is calculated from last_known_well.

        DAWN/DEFUSE: 6-24h from last known well with favorable perfusion.
        """
        case = StrokeCase(
            last_known_well=datetime.now() - timedelta(hours=12),  # 12h since LKW
            symptom_onset=None,
            nihss=16,
            aspects=8,
            sbp_mmhg=170,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
            wake_up_stroke=True,
            favorable_perfusion_imaging=True,  # CTP/MRI shows salvageable tissue
        )
        result = evaluate_case(case)
        # EVT should be evaluated; extended window with favorable perfusion
        assert result.evt_eligibility is not None
        ext_criteria = [c for c in result.evt_eligibility.criteria if "extended" in c.name.lower()]
        assert len(ext_criteria) > 0
        assert ext_criteria[0].met is True

    def test_wake_up_extended_window_without_perfusion_not_met(self):
        """
        Extended window (6-24h) requires favorable perfusion imaging.

        Without perfusion imaging, extended-window criterion is not met.
        """
        case = StrokeCase(
            last_known_well=datetime.now() - timedelta(hours=12),
            symptom_onset=None,
            nihss=16,
            aspects=8,
            sbp_mmhg=170,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
            wake_up_stroke=True,
            favorable_perfusion_imaging=False,  # Not yet done or unfavorable
        )
        result = evaluate_case(case)
        assert result.evt_eligibility is not None
        ext_criteria = [c for c in result.evt_eligibility.criteria if "extended" in c.name.lower()]
        assert len(ext_criteria) > 0
        assert ext_criteria[0].met is False
        assert (
            "perfusion" in ext_criteria[0].reason.lower()
            or "imaging" in ext_criteria[0].reason.lower()
        )

    def test_known_onset_within_6h_standard_window(self):
        """Known onset within 6h: standard EVT window, no perfusion required."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=3),
            nihss=14,
            aspects=8,
            sbp_mmhg=170,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            lvo_probability=0.9,
            ich_detected=False,
            favorable_perfusion_imaging=None,  # Not needed for standard window
        )
        result = evaluate_case(case)
        assert result.evt_eligibility is not None
        time_criteria = [c for c in result.evt_eligibility.criteria if c.name == "time_window"]
        assert len(time_criteria) > 0
        assert time_criteria[0].met is True


class TestMissingDataWakeUp:
    """Missing data warnings for wake-up/unknown onset."""

    def test_missing_perfusion_imaging_in_extended_window(self):
        """When in extended window without perfusion result, should flag missing data."""
        case = StrokeCase(
            last_known_well=datetime.now() - timedelta(hours=10),
            symptom_onset=None,
            nihss=14,
            aspects=7,
            sbp_mmhg=170,
            center_type=CenterType.COMPREHENSIVE,
            lvo_detected=True,
            ich_detected=False,
            wake_up_stroke=True,
            favorable_perfusion_imaging=None,  # Not yet assessed
        )
        result = evaluate_case(case)
        assert any("perfusion" in msg.lower() for msg in result.missing_data)
