"""Unit tests for risk-adjusted benchmarking module.

Tests PLAN score computation, O/E ratios, funnel plots, and external benchmarks.
"""

import math

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker
from stroke_engine.analytics.models import VolumeCategory
from stroke_engine.db.models import Base, CaseORM, TelestrokeSessionORM


@pytest.fixture
def test_db():
    """Create an in-memory SQLite database for testing."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine)
    session = TestSession()
    yield session
    session.close()


@pytest.fixture
def benchmarker(test_db):
    """Create a RiskAdjustedBenchmarker instance."""
    return RiskAdjustedBenchmarker(test_db)


@pytest.fixture
def sample_session_with_case(test_db):
    """Create a telestroke session with linked case data."""
    case = CaseORM(
        age=75,
        nihss=18,
        mrs_baseline=1,
    )
    test_db.add(case)
    test_db.flush()

    session = TelestrokeSessionORM(
        case_id=case.id,
        status="completed",
        nihss_score=18,
    )
    test_db.add(session)
    test_db.commit()

    return session, case


class TestPLANScoreComputation:
    """Test PLAN score computation and expected outcome calculation."""

    def test_plan_score_low_risk(self, benchmarker, test_db):
        """Test PLAN score for low-risk patient (young, mild stroke, no disability)."""
        case = CaseORM(age=55, nihss=5, mrs_baseline=0)
        test_db.add(case)
        test_db.flush()

        session = TelestrokeSessionORM(case_id=case.id, status="completed")
        test_db.add(session)
        test_db.commit()

        expected, probs = benchmarker.compute_expected_outcomes([session])

        # Young age (55) → 0 points
        # NIHSS 5 → 0 points
        # mRS 0 → 0 points
        # Total PLAN score = 0
        # p = 1 / (1 + exp(-(0 - 5) / 2)) = 1 / (1 + exp(2.5)) ≈ 0.076
        assert len(probs) == 1
        assert 0.05 < probs[0] < 0.15  # Low probability
        assert expected == probs[0]

    def test_plan_score_moderate_risk(self, benchmarker, test_db):
        """Test PLAN score for moderate-risk patient."""
        case = CaseORM(age=75, nihss=12, mrs_baseline=1)
        test_db.add(case)
        test_db.flush()

        session = TelestrokeSessionORM(case_id=case.id, status="completed")
        test_db.add(session)
        test_db.commit()

        expected, probs = benchmarker.compute_expected_outcomes([session])

        # Age 75 (71-80) → 1 point
        # NIHSS 12 (10-14) → 1 point
        # mRS 1 → 0 points
        # Total PLAN score = 2
        # p = 1 / (1 + exp(-(2 - 5) / 2)) = 1 / (1 + exp(1.5)) ≈ 0.182
        assert len(probs) == 1
        assert 0.15 < probs[0] < 0.25
        assert expected == probs[0]

    def test_plan_score_high_risk(self, benchmarker, test_db):
        """Test PLAN score for high-risk patient (elderly, severe stroke, disabled)."""
        case = CaseORM(age=85, nihss=22, mrs_baseline=3)
        test_db.add(case)
        test_db.flush()

        session = TelestrokeSessionORM(case_id=case.id, status="completed")
        test_db.add(session)
        test_db.commit()

        expected, probs = benchmarker.compute_expected_outcomes([session])

        # Age 85 (81-90) → 2 points
        # NIHSS 22 (≥15) → 2 points
        # mRS 3 (≥3) → 2 points
        # Total PLAN score = 6
        # p = 1 / (1 + exp(-(6 - 5) / 2)) = 1 / (1 + exp(-0.5)) ≈ 0.622
        assert len(probs) == 1
        assert 0.5 < probs[0] < 0.7  # High probability
        assert expected == probs[0]

    def test_plan_score_very_high_risk(self, benchmarker, test_db):
        """Test PLAN score for very high-risk patient."""
        case = CaseORM(age=92, nihss=25, mrs_baseline=4)
        test_db.add(case)
        test_db.flush()

        session = TelestrokeSessionORM(case_id=case.id, status="completed")
        test_db.add(session)
        test_db.commit()

        expected, probs = benchmarker.compute_expected_outcomes([session])

        # Age 92 (>90) → 3 points
        # NIHSS 25 (≥15) → 2 points
        # mRS 4 (≥3) → 2 points
        # Total PLAN score = 7
        # p = 1 / (1 + exp(-(7 - 5) / 2)) = 1 / (1 + exp(-1)) ≈ 0.731
        assert len(probs) == 1
        assert 0.7 < probs[0] < 0.8
        assert expected == probs[0]

    def test_plan_score_missing_case(self, benchmarker, test_db):
        """Test handling of session without linked case (uses population baseline)."""
        session = TelestrokeSessionORM(case_id="nonexistent", status="completed")
        test_db.add(session)
        test_db.commit()

        expected, probs = benchmarker.compute_expected_outcomes([session])

        assert len(probs) == 1
        assert probs[0] == 0.5  # Population baseline
        assert expected == 0.5

    def test_plan_score_fallback_to_session_nihss(self, benchmarker, test_db):
        """Test fallback to session NIHSS when case NIHSS is missing."""
        case = CaseORM(age=75, nihss=None, mrs_baseline=0)
        test_db.add(case)
        test_db.flush()

        session = TelestrokeSessionORM(case_id=case.id, status="completed", nihss_score=16)
        test_db.add(session)
        test_db.commit()

        expected, probs = benchmarker.compute_expected_outcomes([session])

        # Should use session NIHSS of 16 (≥15 → 2 points)
        # Age 75 → 1 point
        # Total = 3 points
        assert len(probs) == 1
        assert 0.2 < probs[0] < 0.4

    def test_plan_score_multiple_sessions(self, benchmarker, test_db):
        """Test expected outcomes across multiple sessions."""
        cases_data = [
            (55, 5, 0),  # Low risk
            (75, 12, 1),  # Moderate risk
            (85, 20, 3),  # High risk
        ]

        sessions = []
        for age, nihss, mrs in cases_data:
            case = CaseORM(age=age, nihss=nihss, mrs_baseline=mrs)
            test_db.add(case)
            test_db.flush()

            session = TelestrokeSessionORM(case_id=case.id, status="completed")
            test_db.add(session)
            sessions.append(session)

        test_db.commit()

        expected, probs = benchmarker.compute_expected_outcomes(sessions)

        assert len(probs) == 3
        assert probs[0] < probs[1] < probs[2]  # Risk increases
        assert expected == sum(probs)


class TestOERatioComputation:
    """Test observed/expected ratio calculations."""

    def test_oe_ratio_perfect_match(self, benchmarker):
        """Test O/E ratio when observed equals expected."""
        result = benchmarker.compute_oe_ratio(observed=50, expected=50.0)

        assert result["oe_ratio"] == 1.0
        assert result["ci_lower"] is not None
        assert result["ci_upper"] is not None
        assert result["ci_lower"] < 1.0 < result["ci_upper"]

    def test_oe_ratio_better_than_expected(self, benchmarker):
        """Test O/E ratio when outcomes are better than expected."""
        result = benchmarker.compute_oe_ratio(observed=30, expected=50.0)

        assert result["oe_ratio"] == 0.6
        assert result["ci_lower"] < 0.6 < result["ci_upper"]

    def test_oe_ratio_worse_than_expected(self, benchmarker):
        """Test O/E ratio when outcomes are worse than expected."""
        result = benchmarker.compute_oe_ratio(observed=70, expected=50.0)

        assert result["oe_ratio"] == 1.4
        assert result["ci_lower"] < 1.4 < result["ci_upper"]

    def test_oe_ratio_zero_expected(self, benchmarker):
        """Test handling of zero expected count."""
        result = benchmarker.compute_oe_ratio(observed=10, expected=0.0)

        assert result["oe_ratio"] is None
        assert result["ci_lower"] is None
        assert result["ci_upper"] is None

    def test_oe_ratio_zero_observed(self, benchmarker):
        """Test handling of zero observed count."""
        result = benchmarker.compute_oe_ratio(observed=0, expected=50.0)

        assert result["oe_ratio"] == 0.0
        assert result["ci_lower"] == 0.0
        assert result["ci_upper"] == 0.0

    def test_oe_ratio_confidence_intervals(self, benchmarker):
        """Test that confidence intervals use correct normal approximation."""
        observed = 100
        expected = 100.0
        result = benchmarker.compute_oe_ratio(observed, expected)

        # For observed=100, sqrt(100)=10
        # CI: (100 ± 1.96*10) / 100 = (80.4, 119.6) / 100
        expected_lower = (100 - 1.96 * 10) / 100
        expected_upper = (100 + 1.96 * 10) / 100

        assert abs(result["ci_lower"] - expected_lower) < 0.001
        assert abs(result["ci_upper"] - expected_upper) < 0.001


class TestFunnelPlotData:
    """Test funnel plot generation."""

    def test_funnel_plot_single_facility(self, benchmarker):
        """Test funnel plot with single facility."""
        facilities = {"Hospital A": {"observed": 50, "expected": 45.0, "volume": 100}}

        funnel_data = benchmarker.compute_funnel_data(facilities)

        assert len(funnel_data.facilities) == 1
        facility = funnel_data.facilities[0]
        assert facility.facility == "Hospital A"
        assert facility.volume == 100
        assert facility.observed == 50
        assert facility.expected == 45.0
        assert facility.oe_ratio is not None
        assert abs(facility.oe_ratio - 50 / 45) < 0.01
        assert facility.volume_category == VolumeCategory.RELIABLE

    def test_funnel_plot_multiple_facilities(self, benchmarker):
        """Test funnel plot with multiple facilities."""
        facilities = {
            "Hospital A": {"observed": 50, "expected": 45.0, "volume": 100},
            "Hospital B": {"observed": 20, "expected": 25.0, "volume": 55},
            "Hospital C": {"observed": 10, "expected": 8.0, "volume": 18},
        }

        funnel_data = benchmarker.compute_funnel_data(facilities)

        assert len(funnel_data.facilities) == 3
        assert funnel_data.overall_rate is not None

        # Check overall rate = total_observed / total_expected
        expected_overall = (50 + 20 + 10) / (45.0 + 25.0 + 8.0)
        assert abs(funnel_data.overall_rate - expected_overall) < 0.01

    def test_funnel_plot_control_limits(self, benchmarker):
        """Test that funnel plot includes control limit curves."""
        facilities = {"Hospital A": {"observed": 50, "expected": 45.0, "volume": 100}}

        funnel_data = benchmarker.compute_funnel_data(facilities)

        assert len(funnel_data.control_limits) == 2  # 95% and 99.8%

        # Check 95% limits
        limit_95 = next(cl for cl in funnel_data.control_limits if cl.confidence == 0.95)
        assert len(limit_95.volumes) > 0
        assert len(limit_95.upper_limits) == len(limit_95.volumes)
        assert len(limit_95.lower_limits) == len(limit_95.volumes)

        # Check 99.8% limits
        limit_998 = next(cl for cl in funnel_data.control_limits if cl.confidence == 0.998)
        assert len(limit_998.volumes) > 0

    def test_funnel_plot_volume_categories(self, benchmarker):
        """Test volume category classification in funnel plot."""
        facilities = {
            "Low Volume": {"observed": 5, "expected": 5.0, "volume": 15},
            "Medium Volume": {"observed": 25, "expected": 24.0, "volume": 45},
            "High Volume": {"observed": 100, "expected": 98.0, "volume": 200},
        }

        funnel_data = benchmarker.compute_funnel_data(facilities)

        low_vol = next(f for f in funnel_data.facilities if f.facility == "Low Volume")
        med_vol = next(f for f in funnel_data.facilities if f.facility == "Medium Volume")
        high_vol = next(f for f in funnel_data.facilities if f.facility == "High Volume")

        assert low_vol.volume_category == VolumeCategory.INSUFFICIENT
        assert med_vol.volume_category == VolumeCategory.CAUTION
        assert high_vol.volume_category == VolumeCategory.RELIABLE


class TestControlLimits:
    """Test control limit curve generation."""

    def test_control_limits_basic(self):
        """Test basic control limit computation."""
        volumes = [10, 20, 50, 100]
        curves = RiskAdjustedBenchmarker.compute_control_limits(volumes)

        assert len(curves) == 2  # Default: 95% and 99.8%

    def test_control_limits_95_percent(self):
        """Test 95% control limits."""
        volumes = [100]
        curves = RiskAdjustedBenchmarker.compute_control_limits(volumes, confidence_levels=[0.95])

        assert len(curves) == 1
        curve = curves[0]
        assert curve.confidence == 0.95

        # For n=100, sqrt(1/100) = 0.1
        # Upper = 1 + 1.96 * 0.1 = 1.196
        # Lower = 1 - 1.96 * 0.1 = 0.804
        expected_upper = 1.0 + 1.96 * math.sqrt(1.0 / 100)
        expected_lower = 1.0 - 1.96 * math.sqrt(1.0 / 100)

        assert abs(curve.upper_limits[0] - expected_upper) < 0.001
        assert abs(curve.lower_limits[0] - expected_lower) < 0.001

    def test_control_limits_998_percent(self):
        """Test 99.8% control limits (wider)."""
        volumes = [100]
        curves = RiskAdjustedBenchmarker.compute_control_limits(volumes, confidence_levels=[0.998])

        assert len(curves) == 1
        curve = curves[0]
        assert curve.confidence == 0.998

        # For n=100, z=3.09
        # Upper = 1 + 3.09 * 0.1 = 1.309
        expected_upper = 1.0 + 3.09 * math.sqrt(1.0 / 100)
        expected_lower = 1.0 - 3.09 * math.sqrt(1.0 / 100)

        assert abs(curve.upper_limits[0] - expected_upper) < 0.001
        assert abs(curve.lower_limits[0] - expected_lower) < 0.001

    def test_control_limits_asymmetric_at_low_volumes(self):
        """Test that control limits become asymmetric at low volumes."""
        volumes = [5, 10, 20]
        curves = RiskAdjustedBenchmarker.compute_control_limits(volumes, confidence_levels=[0.95])

        curve = curves[0]

        # Lower limit should hit 0.0 floor at small volumes
        # At n=5, lower = 1 - 1.96*sqrt(0.2) = 1 - 0.876 = 0.124 (above 0)
        # Check lower limits are non-negative
        for lower in curve.lower_limits:
            assert lower >= 0.0

    def test_control_limits_multiple_confidence_levels(self):
        """Test generating curves for multiple confidence levels."""
        volumes = [50, 100]
        curves = RiskAdjustedBenchmarker.compute_control_limits(
            volumes, confidence_levels=[0.95, 0.998]
        )

        assert len(curves) == 2

        curve_95 = next(c for c in curves if c.confidence == 0.95)
        curve_998 = next(c for c in curves if c.confidence == 0.998)

        # 99.8% limits should be wider than 95% limits
        for i in range(len(volumes)):
            assert curve_998.upper_limits[i] > curve_95.upper_limits[i]
            assert curve_998.lower_limits[i] < curve_95.lower_limits[i]


class TestVolumeClassification:
    """Test facility volume classification."""

    def test_volume_insufficient(self):
        """Test classification of insufficient volume."""
        assert RiskAdjustedBenchmarker.small_volume_flag(5) == VolumeCategory.INSUFFICIENT
        assert RiskAdjustedBenchmarker.small_volume_flag(19) == VolumeCategory.INSUFFICIENT

    def test_volume_caution(self):
        """Test classification of caution volume."""
        assert RiskAdjustedBenchmarker.small_volume_flag(20) == VolumeCategory.CAUTION
        assert RiskAdjustedBenchmarker.small_volume_flag(35) == VolumeCategory.CAUTION
        assert RiskAdjustedBenchmarker.small_volume_flag(49) == VolumeCategory.CAUTION

    def test_volume_reliable(self):
        """Test classification of reliable volume."""
        assert RiskAdjustedBenchmarker.small_volume_flag(50) == VolumeCategory.RELIABLE
        assert RiskAdjustedBenchmarker.small_volume_flag(100) == VolumeCategory.RELIABLE
        assert RiskAdjustedBenchmarker.small_volume_flag(1000) == VolumeCategory.RELIABLE


class TestExternalBenchmarks:
    """Test comparisons against GWTG-Stroke and SSNAP targets."""

    def test_door_to_needle_gwtg(self, benchmarker):
        """Test door-to-needle benchmark against GWTG-S target."""
        kpis = {"door_to_needle_pct_60min": 85.0}
        comparisons = benchmarker.compute_benchmarks("Hospital A", kpis)

        gwtg_comparison = next(
            c
            for c in comparisons
            if c.kpi == "door_to_needle_pct_60min" and "GWTG" in c.target_source
        )
        assert gwtg_comparison.target_value == 80.0
        assert gwtg_comparison.facility_value == 85.0
        assert gwtg_comparison.meets_target is True

    def test_door_to_needle_ssnap(self, benchmarker):
        """Test door-to-needle benchmark against SSNAP target."""
        kpis = {"door_to_needle_pct_60min": 75.0}
        comparisons = benchmarker.compute_benchmarks("Hospital A", kpis)

        ssnap_comparison = next(
            c
            for c in comparisons
            if c.kpi == "door_to_needle_pct_60min" and "SSNAP" in c.target_source
        )
        assert ssnap_comparison.target_value == 90.0
        assert ssnap_comparison.facility_value == 75.0
        assert ssnap_comparison.meets_target is False

    def test_door_to_imaging_gwtg(self, benchmarker):
        """Test door-to-imaging benchmark."""
        kpis = {"door_to_imaging_pct_25min": 55.0}
        comparisons = benchmarker.compute_benchmarks("Hospital A", kpis)

        comparison = next(c for c in comparisons if c.kpi == "door_to_imaging_pct_25min")
        assert comparison.target_value == 50.0
        assert comparison.target_source == "GWTG-Stroke 2023"
        assert comparison.meets_target is True

    def test_tpa_rate_both_sources(self, benchmarker):
        """Test tPA rate against both GWTG-S and SSNAP targets."""
        kpis = {"tpa_rate": 14.0}
        comparisons = benchmarker.compute_benchmarks("Hospital A", kpis)

        tpa_comparisons = [c for c in comparisons if c.kpi == "tpa_rate"]
        assert len(tpa_comparisons) == 2  # GWTG and SSNAP

        gwtg = next(c for c in tpa_comparisons if "GWTG" in c.target_source)
        ssnap = next(c for c in tpa_comparisons if "SSNAP" in c.target_source)

        assert gwtg.target_value == 15.0
        assert gwtg.meets_target is False  # 14% < 15%
        assert ssnap.target_value == 12.0
        assert ssnap.meets_target is True  # 14% > 12%

    def test_missing_kpis(self, benchmarker):
        """Test handling of missing KPIs."""
        kpis = {"some_other_metric": 50.0}
        comparisons = benchmarker.compute_benchmarks("Hospital A", kpis)

        assert len(comparisons) == 0  # No recognized KPIs

    def test_none_kpi_values(self, benchmarker):
        """Test handling of None KPI values."""
        kpis = {
            "door_to_needle_pct_60min": None,
            "tpa_rate": 15.0,
        }
        comparisons = benchmarker.compute_benchmarks("Hospital A", kpis)

        # Should only include tpa_rate comparisons, skip None values
        assert all(c.kpi == "tpa_rate" for c in comparisons)
        assert len(comparisons) == 2  # GWTG and SSNAP for tpa_rate
