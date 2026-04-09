"""
Unit tests for deeper decision engine fixes.

Tests cover:
- FacilityProfile model validation and usage in transfer decisions
- eGFR contrast risk warnings (CI-AKI risk for CTA/CTP)
- Posterior circulation stroke handling (pc-ASPECTS, extended window, basilar occlusion)
"""

from datetime import datetime, timedelta

import pytest

from stroke_engine.core.models import (
    CenterType,
    FacilityProfile,
    FacilityTier,
    StrokeCase,
    TransferRecommendation,
)
from stroke_engine.decision.engine import DecisionEngine
from stroke_engine.decision.transfer import TransferEngine

# -------------------------------------------------------------------------
# FacilityProfile Tests
# -------------------------------------------------------------------------


class TestFacilityProfileModel:
    """Tests for the FacilityProfile model."""

    def test_facility_profile_creation(self):
        """FacilityProfile can be created with valid data."""
        profile = FacilityProfile(
            facility_id="GROOTE_SCHUUR",
            facility_name="Groote Schuur Hospital",
            tier=FacilityTier.TERTIARY,
            dtn_target_minutes=45,
            dtp_target_minutes=90,
            ct_available=True,
            cta_available=True,
            ctp_available=True,
            mri_available=True,
            evt_capable=True,
            tpa_available=True,
            neurosurgeon_available=True,
            transfer_to_nearest_evt_minutes=0,  # Already EVT-capable
        )
        assert profile.facility_id == "GROOTE_SCHUUR"
        assert profile.tier == FacilityTier.TERTIARY
        assert profile.evt_capable is True
        assert profile.dtn_target_minutes == 45
        assert profile.dtp_target_minutes == 90

    def test_facility_profile_defaults(self):
        """FacilityProfile uses sensible defaults for optional fields."""
        profile = FacilityProfile(
            facility_id="DISTRICT_01",
            facility_name="District Hospital",
            tier=FacilityTier.DISTRICT,
        )
        assert profile.dtn_target_minutes == 60  # AHA Mission Lifeline default
        assert profile.dtp_target_minutes is None  # Not EVT-capable
        assert profile.ct_available is True
        assert profile.cta_available is False
        assert profile.evt_capable is False
        assert profile.tpa_available is True

    def test_facility_profile_validation_dtn_range(self):
        """DTN target must be within 20-120 minutes."""
        with pytest.raises(ValueError, match="greater than or equal to 20"):
            FacilityProfile(
                facility_id="TEST",
                facility_name="Test Hospital",
                tier=FacilityTier.REGIONAL,
                dtn_target_minutes=10,  # Too low
            )

        with pytest.raises(ValueError, match="less than or equal to 120"):
            FacilityProfile(
                facility_id="TEST",
                facility_name="Test Hospital",
                tier=FacilityTier.REGIONAL,
                dtn_target_minutes=150,  # Too high
            )

    def test_facility_profile_validation_dtp_range(self):
        """DTP target must be within 45-180 minutes if provided."""
        with pytest.raises(ValueError, match="greater than or equal to 45"):
            FacilityProfile(
                facility_id="TEST",
                facility_name="Test Hospital",
                tier=FacilityTier.TERTIARY,
                dtp_target_minutes=30,  # Too low
            )


class TestTransferEngineWithFacilityProfile:
    """Tests for TransferEngine using FacilityProfile."""

    def test_transfer_engine_accepts_facility_profile(self):
        """TransferEngine evaluate() accepts a FacilityProfile."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            transfer_time_minutes=45,
        )

        profile = FacilityProfile(
            facility_id="SPOKE_01",
            facility_name="Spoke Hospital",
            tier=FacilityTier.REGIONAL,
            cta_available=False,  # No CTA at spoke
            evt_capable=False,
            transfer_to_nearest_evt_minutes=45,
        )

        engine = TransferEngine()
        decision = engine.evaluate(case, facility_profile=profile)

        assert decision.recommendation is not None
        # FacilityProfile is accepted and used for context (no error)


# -------------------------------------------------------------------------
# eGFR Contrast Risk Tests
# -------------------------------------------------------------------------


class TestEGFRContrastRisk:
    """Tests for eGFR-based contrast-induced AKI (CI-AKI) risk warnings."""

    def test_egfr_field_on_stroke_case(self):
        """StrokeCase accepts egfr_ml_min field."""
        case = StrokeCase(
            nihss=10,
            aspects=8,
            center_type=CenterType.PRIMARY,
            egfr_ml_min=45.0,  # Moderate CKD (stage 3)
        )
        assert case.egfr_ml_min == 45.0

    def test_egfr_validation_range(self):
        """eGFR must be in valid range (0-150 mL/min/1.73m²)."""
        with pytest.raises(ValueError, match="less than or equal to 150"):
            StrokeCase(
                nihss=10,
                egfr_ml_min=200.0,  # Physiologically impossible
            )

    def test_egfr_low_contrast_risk_warning(self):
        """Engine warns when eGFR < 30 (high CI-AKI risk)."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            egfr_ml_min=25.0,  # Stage 4 CKD — high contrast risk
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # Check that warnings include CI-AKI risk
        egfr_warnings = [w for w in result.warnings if "eGFR" in w and "contrast" in w.lower()]
        assert len(egfr_warnings) > 0
        assert "25.0" in egfr_warnings[0]
        assert "AKI" in egfr_warnings[0]

    def test_egfr_normal_no_warning(self):
        """Engine does not warn when eGFR is normal (≥60)."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            egfr_ml_min=90.0,  # Normal kidney function
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # No eGFR-related warnings
        egfr_warnings = [w for w in result.warnings if "eGFR" in w]
        assert len(egfr_warnings) == 0

    def test_egfr_borderline_no_warning(self):
        """Engine does not warn when eGFR is 30-60 (moderate CKD, lower risk)."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            egfr_ml_min=45.0,  # Stage 3 CKD — caution but not high-risk
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # No eGFR warning (threshold is <30)
        egfr_warnings = [w for w in result.warnings if "eGFR" in w]
        assert len(egfr_warnings) == 0


# -------------------------------------------------------------------------
# Posterior Circulation Stroke Tests
# -------------------------------------------------------------------------


class TestPosteriorCirculationHandling:
    """Tests for posterior circulation stroke handling (basilar artery occlusion)."""

    def test_posterior_circulation_field_on_stroke_case(self):
        """StrokeCase accepts posterior_circulation field."""
        case = StrokeCase(
            nihss=10,
            center_type=CenterType.PRIMARY,
            posterior_circulation=True,
        )
        assert case.posterior_circulation is True

    def test_posterior_circulation_warning(self):
        """Engine warns about pc-ASPECTS and extended window for posterior circulation."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,  # ASPECTS not applicable for posterior circulation
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            posterior_circulation=True,  # Basilar artery occlusion suspected
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # Check that warnings mention posterior circulation
        pc_warnings = [
            w
            for w in result.warnings
            if "posterior circulation" in w.lower() or "pc-ASPECTS" in w or "BATMAN" in w
        ]
        assert len(pc_warnings) > 0
        assert "pc-ASPECTS" in pc_warnings[0] or "BATMAN" in pc_warnings[0]
        assert "24h" in pc_warnings[0] or "24 h" in pc_warnings[0]  # Extended window

    def test_posterior_circulation_aspects_criterion_bypassed(self):
        """EVT eligibility: ASPECTS criterion is bypassed for posterior circulation."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=None,  # No ASPECTS for posterior circulation
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            posterior_circulation=True,
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # Check EVT eligibility criteria
        aspects_criteria = [c for c in result.evt_eligibility.criteria if "aspects" in c.name]
        assert len(aspects_criteria) > 0
        # Criterion should be marked as met=True, required=False for posterior circulation
        assert aspects_criteria[0].met is True
        assert aspects_criteria[0].required is False
        assert "Posterior circulation" in aspects_criteria[0].reason

    def test_posterior_circulation_extended_window_24h(self):
        """Posterior circulation: EVT window extends to 24h for basilar occlusion."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=10),  # 10 hours from onset
            nihss=14,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            posterior_circulation=True,  # Basilar artery occlusion
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # Check that extended window criterion is met
        time_criteria = [
            c for c in result.evt_eligibility.criteria if "time_window" in c.name.lower()
        ]
        assert len(time_criteria) > 0
        # Should be eligible due to posterior circulation extended window
        time_window_met = any(c.met for c in time_criteria)
        assert time_window_met is True

    def test_posterior_circulation_anterior_circulation_false(self):
        """Anterior circulation stroke: posterior_circulation=False, normal ASPECTS applies."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            aspects=8,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            posterior_circulation=False,  # Anterior circulation (M1/M2/ICA)
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # ASPECTS should be evaluated normally (not bypassed)
        aspects_criteria = [c for c in result.evt_eligibility.criteria if "aspects" in c.name]
        assert len(aspects_criteria) > 0
        assert aspects_criteria[0].value == 8
        assert aspects_criteria[0].met is True

    def test_posterior_circulation_guidelines_referenced(self):
        """Guidelines reference includes AHA/ASA 2026 posterior circulation guidelines."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            posterior_circulation=True,
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # Check that guidelines reference posterior circulation
        pc_guidelines = [
            g
            for g in result.guidelines_referenced
            if "Posterior Circulation" in g or "Basilar" in g
        ]
        assert len(pc_guidelines) > 0


# -------------------------------------------------------------------------
# Integration Tests
# -------------------------------------------------------------------------


class TestDeeperFixesIntegration:
    """Integration tests combining multiple deeper fixes."""

    def test_posterior_circulation_with_low_egfr(self):
        """Posterior circulation stroke with low eGFR: both warnings present."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=2),
            nihss=14,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            posterior_circulation=True,
            egfr_ml_min=20.0,  # Stage 5 CKD — very high contrast risk
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.1,
        )

        engine = DecisionEngine()
        result = engine.evaluate(case)

        # Should have both warnings
        pc_warnings = [w for w in result.warnings if "posterior circulation" in w.lower()]
        egfr_warnings = [w for w in result.warnings if "eGFR" in w]

        assert len(pc_warnings) > 0
        assert len(egfr_warnings) > 0

    def test_facility_profile_with_transfer_engine(self):
        """FacilityProfile integration with transfer decision."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=1, minutes=30),
            nihss=16,
            aspects=8,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
            transfer_time_minutes=60,
        )

        spoke_profile = FacilityProfile(
            facility_id="SPOKE_REGIONAL",
            facility_name="Regional Spoke Hospital",
            tier=FacilityTier.REGIONAL,
            dtn_target_minutes=50,
            cta_available=False,
            evt_capable=False,
            transfer_to_nearest_evt_minutes=60,
        )

        engine = TransferEngine()
        decision = engine.evaluate(case, facility_profile=spoke_profile)

        # Transfer should be recommended (early presentation, strong benefit)
        assert decision.recommendation in [
            TransferRecommendation.TRANSFER_FOR_EVT,
            TransferRecommendation.TREAT_AND_TRANSFER,
        ]
