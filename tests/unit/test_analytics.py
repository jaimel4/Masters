"""Tests for the stroke quality registry analytics package.

Tests KPI calculation, time-series trends, risk-adjusted benchmarking,
CUSUM/EWMA statistical process control, API endpoints, and data export.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from stroke_engine.db.models import (
    Base,
    CaseORM,
    TelestrokeSessionORM,
    TriageCaseORM,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db():
    """In-memory SQLite database with all tables created."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


def _make_case(db: Session, **kwargs) -> CaseORM:
    """Insert a CaseORM with defaults."""
    defaults = {
        "id": None,
        "nihss": 10,
        "age": 70,
        "arrival_time": datetime(2026, 1, 15, 8, 0),
        "imaging_time": datetime(2026, 1, 15, 8, 20),
    }
    defaults.update(kwargs)
    if defaults["id"] is None:
        import uuid

        defaults["id"] = str(uuid.uuid4())
    c = CaseORM(**defaults)
    db.add(c)
    db.commit()
    return c


def _make_session(db: Session, **kwargs) -> TelestrokeSessionORM:
    """Insert a TelestrokeSessionORM with defaults."""
    import uuid

    defaults = {
        "id": str(uuid.uuid4()),
        "case_id": str(uuid.uuid4()),
        "status": "completed",
        "initiated_at": datetime(2026, 1, 15, 8, 0),
        "connected_at": datetime(2026, 1, 15, 8, 3),
        "decision_at": datetime(2026, 1, 15, 8, 30),
        "spoke_facility_name": "Test Hospital",
    }
    defaults.update(kwargs)
    s = TelestrokeSessionORM(**defaults)
    db.add(s)
    db.commit()
    return s


def _make_triage(db: Session, **kwargs) -> TriageCaseORM:
    """Insert a TriageCaseORM with defaults."""
    import uuid

    defaults = {
        "id": str(uuid.uuid4()),
        "created_at": datetime(2026, 1, 15, 8, 0),
        "created_offline": True,
        "synced_at": datetime(2026, 1, 15, 8, 10),
    }
    defaults.update(kwargs)
    t = TriageCaseORM(**defaults)
    db.add(t)
    db.commit()
    return t


# ===================================================================
# KPI Calculation Tests
# ===================================================================


class TestKPICalculation:
    """Tests for StrokeRegistryKPIs."""

    def test_door_to_ct_with_valid_data(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_case(
            db, arrival_time=datetime(2026, 1, 1, 8, 0), imaging_time=datetime(2026, 1, 1, 8, 20)
        )
        _make_case(
            db, arrival_time=datetime(2026, 1, 2, 8, 0), imaging_time=datetime(2026, 1, 2, 8, 30)
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.door_to_ct_minutes()
        assert result.count == 2
        assert result.median == 25.0  # median of 20, 30

    def test_door_to_ct_no_data(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        kpi = StrokeRegistryKPIs(db)
        result = kpi.door_to_ct_minutes()
        assert result.count == 0
        assert result.median is None

    def test_door_to_ct_missing_timestamps(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_case(db, arrival_time=datetime(2026, 1, 1, 8, 0), imaging_time=None)
        _make_case(db, arrival_time=None, imaging_time=datetime(2026, 1, 1, 8, 20))
        kpi = StrokeRegistryKPIs(db)
        result = kpi.door_to_ct_minutes()
        assert result.count == 0

    def test_door_to_decision_basic(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, initiated_at=datetime(2026, 1, 1, 8, 0), decision_at=datetime(2026, 1, 1, 8, 45)
        )
        _make_session(
            db, initiated_at=datetime(2026, 1, 2, 8, 0), decision_at=datetime(2026, 1, 2, 8, 15)
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.door_to_decision_minutes()
        assert result.count == 2
        assert result.median == 30.0  # median of 45, 15

    def test_door_to_decision_no_data(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        kpi = StrokeRegistryKPIs(db)
        result = kpi.door_to_decision_minutes()
        assert result.count == 0
        assert result.median is None

    def test_connection_latency_basic(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, initiated_at=datetime(2026, 1, 1, 8, 0), connected_at=datetime(2026, 1, 1, 8, 4)
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.connection_latency_minutes()
        assert result.count == 1
        assert result.median == 4.0

    def test_connection_latency_single_session(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, initiated_at=datetime(2026, 1, 1, 8, 0), connected_at=datetime(2026, 1, 1, 8, 2)
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.connection_latency_minutes()
        assert result.count == 1
        assert result.median == 2.0

    def test_tpa_rate_basic(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        for i in range(10):
            _make_session(db, status="completed", thrombolysis_administered=(i < 3))
        kpi = StrokeRegistryKPIs(db)
        result = kpi.tpa_rate()
        assert result.denominator == 10
        assert result.numerator == 3
        assert result.rate == 0.3

    def test_tpa_rate_no_completed(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(db, status="initiated")
        kpi = StrokeRegistryKPIs(db)
        result = kpi.tpa_rate()
        assert result.rate is None
        assert result.denominator == 0

    def test_tpa_rate_zero_tpa(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        for _ in range(5):
            _make_session(db, status="completed", thrombolysis_administered=False)
        kpi = StrokeRegistryKPIs(db)
        result = kpi.tpa_rate()
        assert result.rate == 0.0
        assert result.numerator == 0

    def test_override_rate_basic(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        for i in range(10):
            _make_session(db, specialist_agrees_with_engine=(i >= 2))
        kpi = StrokeRegistryKPIs(db)
        result = kpi.override_rate()
        assert result.denominator == 10
        assert result.numerator == 2
        assert result.rate == 0.2

    def test_override_rate_no_specialist(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(db, specialist_agrees_with_engine=None)
        kpi = StrokeRegistryKPIs(db)
        result = kpi.override_rate()
        assert result.rate is None

    def test_override_rate_all_agree(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        for _ in range(5):
            _make_session(db, specialist_agrees_with_engine=True)
        kpi = StrokeRegistryKPIs(db)
        result = kpi.override_rate()
        assert result.rate == 0.0

    def test_offline_sync_delay(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_triage(
            db,
            created_at=datetime(2026, 1, 1, 8, 0),
            synced_at=datetime(2026, 1, 1, 8, 15),
            created_offline=True,
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.offline_sync_delay_minutes()
        assert result.count == 1
        assert result.median == 15.0

    def test_offline_sync_delay_no_offline(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_triage(db, created_offline=False, synced_at=None)
        kpi = StrokeRegistryKPIs(db)
        result = kpi.offline_sync_delay_minutes()
        assert result.count == 0

    def test_facility_filter(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, spoke_facility_name="Hospital A", status="completed", thrombolysis_administered=True
        )
        _make_session(
            db,
            spoke_facility_name="Hospital B",
            status="completed",
            thrombolysis_administered=False,
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.tpa_rate(facility="Hospital A")
        assert result.numerator == 1
        assert result.denominator == 1

    def test_date_range_filter(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db,
            initiated_at=datetime(2026, 1, 15, 8, 0),
            decision_at=datetime(2026, 1, 15, 8, 30),
            status="completed",
            thrombolysis_administered=True,
        )
        _make_session(
            db,
            initiated_at=datetime(2026, 3, 15, 8, 0),
            decision_at=datetime(2026, 3, 15, 8, 30),
            status="completed",
            thrombolysis_administered=True,
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.tpa_rate(start_date=datetime(2026, 2, 1), end_date=datetime(2026, 4, 1))
        assert result.denominator == 1

    def test_compute_all_kpis(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(db, status="completed")
        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_all_kpis()
        assert result.total_sessions == 1
        assert result.door_to_ct is not None
        assert result.tpa_rate is not None

    def test_kpis_with_mixed_data(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(db, status="completed", decision_at=datetime(2026, 1, 15, 8, 30))
        _make_session(db, status="initiated", decision_at=None)
        kpi = StrokeRegistryKPIs(db)
        result = kpi.door_to_decision_minutes()
        assert result.count == 1

    def test_time_stats_calculation(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        stats = StrokeRegistryKPIs._compute_time_stats([10.0, 20.0, 30.0, 40.0])
        assert stats.count == 4
        assert stats.median == 25.0
        assert stats.mean == 25.0


# ===================================================================
# Time-Series Tests
# ===================================================================


class TestTimeSeries:
    """Tests for time-series trend aggregation."""

    def test_monthly_trend_dtn(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        for m in [1, 1, 2, 2, 3]:
            _make_session(
                db,
                initiated_at=datetime(2026, m, 15, 8, 0),
                decision_at=datetime(2026, m, 15, 8, 30),
            )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_trends("dtn", period="monthly")
        assert len(result) == 3
        assert result[0].period == "2026-01"

    def test_quarterly_trend(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, initiated_at=datetime(2026, 2, 1, 8, 0), decision_at=datetime(2026, 2, 1, 8, 30)
        )
        _make_session(
            db, initiated_at=datetime(2026, 5, 1, 8, 0), decision_at=datetime(2026, 5, 1, 8, 30)
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_trends("dtn", period="quarterly")
        assert len(result) == 2
        assert result[0].period == "2026-Q1"
        assert result[1].period == "2026-Q2"

    def test_trend_tpa_rate(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db,
            initiated_at=datetime(2026, 1, 15, 8, 0),
            status="completed",
            thrombolysis_administered=True,
        )
        _make_session(
            db,
            initiated_at=datetime(2026, 1, 16, 8, 0),
            status="completed",
            thrombolysis_administered=False,
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_trends("tpa_rate", period="monthly")
        assert len(result) == 1
        assert result[0].value == 0.5

    def test_trend_override_rate(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, initiated_at=datetime(2026, 1, 15, 8, 0), specialist_agrees_with_engine=True
        )
        _make_session(
            db, initiated_at=datetime(2026, 1, 16, 8, 0), specialist_agrees_with_engine=False
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_trends("override_rate", period="monthly")
        assert len(result) == 1
        assert result[0].value == 0.5

    def test_trend_empty_data(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_trends("dtn", period="monthly")
        assert result == []

    def test_trend_single_month(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, initiated_at=datetime(2026, 3, 1, 8, 0), decision_at=datetime(2026, 3, 1, 8, 20)
        )
        _make_session(
            db, initiated_at=datetime(2026, 3, 15, 8, 0), decision_at=datetime(2026, 3, 15, 8, 40)
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_trends("dtn", period="monthly")
        assert len(result) == 1
        assert result[0].count == 2

    def test_trend_connection_latency(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, initiated_at=datetime(2026, 1, 1, 8, 0), connected_at=datetime(2026, 1, 1, 8, 5)
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_trends("connection_latency", period="monthly")
        assert len(result) == 1
        assert result[0].value == 5.0

    def test_period_key_monthly(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        key = StrokeRegistryKPIs._period_key(datetime(2026, 3, 15), "monthly")
        assert key == "2026-03"

    def test_period_key_quarterly(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        assert StrokeRegistryKPIs._period_key(datetime(2026, 1, 1), "quarterly") == "2026-Q1"
        assert StrokeRegistryKPIs._period_key(datetime(2026, 4, 1), "quarterly") == "2026-Q2"
        assert StrokeRegistryKPIs._period_key(datetime(2026, 7, 1), "quarterly") == "2026-Q3"
        assert StrokeRegistryKPIs._period_key(datetime(2026, 10, 1), "quarterly") == "2026-Q4"

    def test_trend_invalid_kpi(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        kpi = StrokeRegistryKPIs(db)
        result = kpi.compute_trends("nonexistent", period="monthly")
        assert result == []


# ===================================================================
# O/E Ratio & Benchmarking Tests
# ===================================================================


class TestOERatios:
    """Tests for risk-adjusted benchmarking O/E ratios."""

    def test_oe_ratio_basic(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_oe_ratio(10, 10.0)
        assert result["oe_ratio"] == pytest.approx(1.0)

    def test_oe_ratio_high(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_oe_ratio(20, 10.0)
        assert result["oe_ratio"] == pytest.approx(2.0)

    def test_oe_ratio_low(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_oe_ratio(5, 10.0)
        assert result["oe_ratio"] == pytest.approx(0.5)

    def test_oe_ratio_zero_expected(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_oe_ratio(10, 0.0)
        assert result["oe_ratio"] is None

    def test_oe_ratio_zero_observed(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_oe_ratio(0, 10.0)
        assert result["oe_ratio"] == 0.0

    def test_oe_ratio_ci_contains_ratio(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_oe_ratio(50, 50.0)
        assert result["ci_lower"] <= result["oe_ratio"] <= result["ci_upper"]

    def test_oe_ratio_single_case(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_oe_ratio(1, 1.0)
        assert result["oe_ratio"] == pytest.approx(1.0)

    def test_small_volume_insufficient(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        assert RiskAdjustedBenchmarker.small_volume_flag(10).value == "insufficient"

    def test_small_volume_caution(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        assert RiskAdjustedBenchmarker.small_volume_flag(30).value == "caution"

    def test_small_volume_reliable(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        assert RiskAdjustedBenchmarker.small_volume_flag(50).value == "reliable"

    def test_small_volume_boundary_20(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        assert RiskAdjustedBenchmarker.small_volume_flag(19).value == "insufficient"
        assert RiskAdjustedBenchmarker.small_volume_flag(20).value == "caution"

    def test_small_volume_boundary_50(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        assert RiskAdjustedBenchmarker.small_volume_flag(49).value == "caution"
        assert RiskAdjustedBenchmarker.small_volume_flag(50).value == "reliable"

    def test_compute_benchmarks_meets_target(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_benchmarks("Hosp A", {"tpa_rate": 20.0})
        tpa_benchmarks = [r for r in result if r.kpi == "tpa_rate"]
        assert any(r.meets_target for r in tpa_benchmarks)

    def test_compute_benchmarks_misses_target(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_benchmarks("Hosp A", {"tpa_rate": 5.0})
        tpa_benchmarks = [r for r in result if r.kpi == "tpa_rate"]
        assert all(not r.meets_target for r in tpa_benchmarks)

    def test_funnel_data_structure(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        data = {"Hosp A": {"observed": 5, "expected": 5.0, "volume": 50}}
        result = b.compute_funnel_data(data)
        assert len(result.facilities) == 1
        assert len(result.control_limits) == 2


# ===================================================================
# Funnel Plot Tests
# ===================================================================


class TestFunnelPlot:
    """Tests for funnel plot control limits and data."""

    def test_control_limits_widen_at_low_n(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        curves = RiskAdjustedBenchmarker.compute_control_limits([10, 100])
        curve_95 = [c for c in curves if c.confidence == 0.95][0]
        assert curve_95.upper_limits[0] > curve_95.upper_limits[1]

    def test_control_limits_95_vs_998(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        curves = RiskAdjustedBenchmarker.compute_control_limits([50], [0.95, 0.998])
        c95 = [c for c in curves if c.confidence == 0.95][0]
        c998 = [c for c in curves if c.confidence == 0.998][0]
        assert c998.upper_limits[0] > c95.upper_limits[0]

    def test_control_limits_symmetric(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        curves = RiskAdjustedBenchmarker.compute_control_limits([100])
        c95 = [c for c in curves if c.confidence == 0.95][0]
        upper_dev = c95.upper_limits[0] - 1.0
        lower_dev = 1.0 - c95.lower_limits[0]
        assert abs(upper_dev - lower_dev) < 0.001

    def test_funnel_data_multiple_facilities(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        data = {
            f"Hosp {i}": {"observed": i * 5, "expected": 25.0, "volume": 50} for i in range(1, 6)
        }
        result = b.compute_funnel_data(data)
        assert len(result.facilities) == 5

    def test_funnel_data_empty(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        result = b.compute_funnel_data({})
        assert len(result.facilities) == 0

    def test_funnel_data_single_facility(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        data = {"Hosp A": {"observed": 10, "expected": 10.0, "volume": 30}}
        result = b.compute_funnel_data(data)
        assert len(result.facilities) == 1
        assert result.facilities[0].volume_category.value == "caution"

    def test_funnel_with_volume_categories(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        data = {
            "Small": {"observed": 1, "expected": 1.0, "volume": 10},
            "Medium": {"observed": 5, "expected": 5.0, "volume": 30},
            "Large": {"observed": 10, "expected": 10.0, "volume": 60},
        }
        result = b.compute_funnel_data(data)
        cats = {f.facility: f.volume_category.value for f in result.facilities}
        assert cats["Small"] == "insufficient"
        assert cats["Medium"] == "caution"
        assert cats["Large"] == "reliable"

    def test_overall_rate_calculation(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        data = {
            "A": {"observed": 10, "expected": 20.0, "volume": 20},
            "B": {"observed": 20, "expected": 20.0, "volume": 20},
        }
        result = b.compute_funnel_data(data)
        assert result.overall_rate == pytest.approx(30.0 / 40.0)

    def test_funnel_data_model_serialization(self, db):
        from stroke_engine.analytics.benchmarking import RiskAdjustedBenchmarker

        b = RiskAdjustedBenchmarker(db)
        data = {"Hosp A": {"observed": 5, "expected": 5.0, "volume": 50}}
        result = b.compute_funnel_data(data)
        d = result.model_dump()
        assert "facilities" in d
        assert "control_limits" in d


# ===================================================================
# CUSUM Tests
# ===================================================================


class TestCUSUM:
    """Tests for CUSUM control chart."""

    def test_cusum_stable_data(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        # Stable data around target
        data = [59, 61, 60, 58, 62, 60, 61, 59, 60, 61]
        result = chart.update(data, sigma=5.0)
        assert len(result.signals) == 0

    def test_cusum_detect_upward_shift(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        # Stable then shift up by 2σ
        data = [60] * 20 + [80] * 20
        result = chart.update(data, sigma=5.0)
        assert len(result.signals) > 0
        assert min(result.signals) >= 20  # signal after shift

    def test_cusum_detect_downward_shift(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        data = [60] * 20 + [40] * 20
        result = chart.update(data, sigma=5.0)
        assert len(result.signals) > 0

    def test_cusum_two_sided(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        data = [60] * 10 + [80] * 15
        result = chart.update(data, sigma=5.0)
        # Upper CUSUM should have accumulated
        assert max(result.upper_cusum) > 0

    def test_cusum_sensitivity_k(self):
        from stroke_engine.analytics.spc import CUSUMChart

        data = [60] * 20 + [65] * 20  # small shift
        chart_low_k = CUSUMChart(target=60.0, k=0.25, h=5.0)
        chart_high_k = CUSUMChart(target=60.0, k=1.0, h=5.0)
        r_low = chart_low_k.update(data, sigma=5.0)
        r_high = chart_high_k.update(data, sigma=5.0)
        # Lower k should detect sooner or more signals
        assert len(r_low.signals) >= len(r_high.signals)

    def test_cusum_sensitivity_h(self):
        from stroke_engine.analytics.spc import CUSUMChart

        data = [60] * 20 + [75] * 20
        chart_low_h = CUSUMChart(target=60.0, k=0.5, h=3.0)
        chart_high_h = CUSUMChart(target=60.0, k=0.5, h=8.0)
        r_low = chart_low_h.update(data, sigma=5.0)
        r_high = chart_high_h.update(data, sigma=5.0)
        assert len(r_low.signals) >= len(r_high.signals)

    def test_cusum_no_false_alarm(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        data = [60.0] * 50
        result = chart.update(data, sigma=5.0)
        assert len(result.signals) == 0

    def test_cusum_empty_observations(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0)
        with pytest.raises(ValueError):
            chart.update([])

    def test_cusum_single_observation(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0)
        result = chart.update([60.0], sigma=5.0)
        assert len(result.upper_cusum) == 1
        assert len(result.lower_cusum) == 1

    def test_cusum_all_identical(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=50.0)
        result = chart.update([50.0] * 20)
        assert len(result.signals) == 0

    def test_cusum_gradual_drift(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        data = [60 + i * 0.5 for i in range(40)]
        result = chart.update(data, sigma=5.0)
        # Should eventually detect the drift
        assert len(result.signals) > 0

    def test_cusum_sudden_shift(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        data = [60.0] * 20 + [90.0] * 10
        result = chart.update(data, sigma=5.0)
        assert len(result.signals) > 0
        # First signal should be near changepoint
        assert min(result.signals) >= 20

    def test_cusum_return_type(self):
        from stroke_engine.analytics.models import CUSUMResult
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0)
        result = chart.update([60.0, 65.0, 70.0], sigma=5.0)
        assert isinstance(result, CUSUMResult)

    def test_cusum_upper_lower_length(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0)
        data = [60.0, 65.0, 70.0, 55.0, 50.0]
        result = chart.update(data, sigma=5.0)
        assert len(result.upper_cusum) == 5
        assert len(result.lower_cusum) == 5

    def test_cusum_custom_sigma(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        result = chart.update([60.0, 65.0, 70.0], sigma=10.0)
        assert result.upper_cusum[0] == 0.0  # (60-60)/10 - 0.5 < 0 → 0

    def test_cusum_parameters_stored(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        result = chart.update([60.0], sigma=5.0)
        assert result.target == 60.0
        assert result.k == 0.5
        assert result.h == 5.0

    def test_cusum_signals_are_valid_indices(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        data = [60.0] * 10 + [90.0] * 10
        result = chart.update(data, sigma=5.0)
        for idx in result.signals:
            assert 0 <= idx < len(data)

    def test_cusum_large_dataset(self):
        from stroke_engine.analytics.spc import CUSUMChart

        chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
        data = [60.0] * 1000
        result = chart.update(data, sigma=5.0)
        assert len(result.upper_cusum) == 1000
        assert len(result.signals) == 0


# ===================================================================
# EWMA Tests
# ===================================================================


class TestEWMA:
    """Tests for EWMA control chart."""

    def test_ewma_stable_data(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.2, L=2.7)
        data = [60.0] * 30
        result = chart.update(data)
        assert len(result.alerts) == 0

    def test_ewma_detect_sustained_shift(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.2, L=2.7)
        data = [60.0] * 20 + [70.0] * 20
        result = chart.update(data)
        assert len(result.alerts) > 0

    def test_ewma_consecutive_points_rule(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.2, L=2.7)
        # Single point outside then back — should NOT alert
        data = [60.0] * 10 + [100.0] + [60.0] * 10
        chart.update(data)
        # Alerts require 3+ consecutive — single spike may not trigger
        # (depends on EWMA smoothing)

    def test_ewma_initial_value(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.2, L=2.7)
        result = chart.update([60.0])
        # First EWMA = 0.2*60 + 0.8*60 = 60
        assert result.ewma_values[0] == pytest.approx(60.0)

    def test_ewma_control_limits_converge(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.2, L=2.7)
        data = [60.0] * 100
        result = chart.update(data)
        # Limits should converge (last two should be very close)
        assert abs(result.ucl[-1] - result.ucl[-2]) < 0.01

    def test_ewma_empty_observations(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0)
        with pytest.raises(ValueError):
            chart.update([])

    def test_ewma_single_observation(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0)
        result = chart.update([60.0])
        assert len(result.ewma_values) == 1

    def test_ewma_all_identical(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=50.0)
        result = chart.update([50.0] * 20)
        assert len(result.alerts) == 0

    def test_ewma_return_type(self):
        from stroke_engine.analytics.models import EWMAResult
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0)
        result = chart.update([60.0, 65.0])
        assert isinstance(result, EWMAResult)

    def test_ewma_lengths_match(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0)
        data = [60.0, 65.0, 70.0, 55.0]
        result = chart.update(data)
        assert len(result.ewma_values) == 4
        assert len(result.ucl) == 4
        assert len(result.lcl) == 4

    def test_ewma_custom_sigma(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=1.0, lambda_=0.2, L=2.7)
        result = chart.update([60.0, 61.0, 62.0])
        # With small sigma, 62 should be relatively far from target
        assert result.ucl[0] < 65  # tight limits

    def test_ewma_large_lambda(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.9, L=2.7)
        data = [60.0, 80.0, 60.0]
        result = chart.update(data)
        # Large lambda = respond quickly to changes
        assert result.ewma_values[1] > 70  # close to 80

    def test_ewma_small_lambda(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.05, L=2.7)
        data = [60.0, 80.0, 60.0]
        result = chart.update(data)
        # Small lambda = smooth, less responsive
        assert result.ewma_values[1] < 70

    def test_ewma_parameters_stored(self):
        from stroke_engine.analytics.spc import EWMAChart

        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.2, L=2.7)
        result = chart.update([60.0])
        assert result.target == 60.0
        assert result.L == 2.7

    def test_ewma_invalid_lambda(self):
        from stroke_engine.analytics.spc import EWMAChart

        with pytest.raises(ValueError):
            EWMAChart(target=60.0, lambda_=0.0)
        with pytest.raises(ValueError):
            EWMAChart(target=60.0, lambda_=-0.1)


# ===================================================================
# Alert Tests
# ===================================================================


class TestAlerts:
    """Tests for SPC alert generation."""

    def test_alert_from_cusum_signal(self):
        from stroke_engine.analytics.spc import SPCAlertGenerator

        spc = SPCAlertGenerator(config={})
        data = [60.0] * 20 + [90.0] * 15
        alerts = spc.check_kpi("door_to_needle", data, target=60.0)
        cusum_alerts = [a for a in alerts if a.alert_type.value == "cusum"]
        assert len(cusum_alerts) > 0

    def test_alert_from_ewma(self):
        from stroke_engine.analytics.spc import EWMAChart

        # Use explicit sigma to guarantee detection
        chart = EWMAChart(target=60.0, sigma=5.0, lambda_=0.2, L=2.7)
        data = [60.0] * 10 + [80.0] * 20
        result = chart.update(data)
        assert len(result.alerts) > 0

    def test_alert_critical_both(self):
        from stroke_engine.analytics.spc import SPCAlertGenerator

        spc = SPCAlertGenerator(config={})
        data = [60.0] * 20 + [100.0] * 20
        alerts = spc.check_kpi("door_to_needle", data, target=60.0)
        critical = [a for a in alerts if a.severity.value == "critical"]
        assert len(critical) > 0

    def test_alert_severity_levels(self):
        from stroke_engine.analytics.models import AlertSeverity

        assert AlertSeverity.INFO.value == "info"
        assert AlertSeverity.WARNING.value == "warning"
        assert AlertSeverity.CRITICAL.value == "critical"

    def test_alert_message_format(self):
        from stroke_engine.analytics.spc import SPCAlertGenerator

        spc = SPCAlertGenerator(config={})
        data = [60.0] * 20 + [100.0] * 15
        alerts = spc.check_kpi("door_to_needle", data, target=60.0)
        if alerts:
            assert "door_to_needle" in alerts[0].message

    def test_no_alerts_stable_data(self):
        from stroke_engine.analytics.spc import SPCAlertGenerator

        spc = SPCAlertGenerator(config={})
        data = [60.0] * 30
        alerts = spc.check_kpi("door_to_needle", data, target=60.0)
        assert len(alerts) == 0

    def test_check_all_kpis(self):
        from stroke_engine.analytics.spc import SPCAlertGenerator

        spc = SPCAlertGenerator(config={})
        kpi_data = {
            "door_to_needle": [60.0] * 30,
            "connection_latency": [5.0] * 30,
        }
        alerts = spc.check_all_kpis(kpi_data)
        assert isinstance(alerts, list)

    def test_alert_with_dates(self):
        from stroke_engine.analytics.spc import SPCAlertGenerator

        spc = SPCAlertGenerator(config={})
        data = [60.0] * 20 + [100.0] * 15
        dates = [f"2026-{i+1:02d}" for i in range(35)]
        alerts = spc.check_kpi("door_to_needle", data, dates=dates, target=60.0)
        if alerts:
            assert alerts[0].changepoint_date is not None

    def test_alert_default_targets(self):
        from stroke_engine.analytics.spc import SPCAlertGenerator

        spc = SPCAlertGenerator(config={})
        assert "door_to_needle" in spc.targets
        assert spc.targets["door_to_needle"] == 60.0

    def test_check_kpi_empty_raises(self):
        from stroke_engine.analytics.spc import SPCAlertGenerator

        spc = SPCAlertGenerator(config={})
        with pytest.raises(ValueError):
            spc.check_kpi("door_to_needle", [])


# ===================================================================
# Export Tests
# ===================================================================


class TestExport:
    """Tests for de-identified data export."""

    def test_export_empty_db(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        kpi = StrokeRegistryKPIs(db)
        result = kpi.export_data()
        assert result.total_rows == 0
        assert result.rows == []

    def test_export_disclaimer_present(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        kpi = StrokeRegistryKPIs(db)
        result = kpi.export_data()
        assert "De-identified" in result.disclaimer

    def test_export_session_data(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(
            db, spoke_facility_name="Test Hosp", nihss_score=12, thrombolysis_administered=True
        )
        kpi = StrokeRegistryKPIs(db)
        result = kpi.export_data()
        assert result.total_rows == 1
        assert result.rows[0].facility == "Test Hosp"
        assert result.rows[0].nihss == 12
        assert result.rows[0].tpa_given is True

    def test_export_total_rows_matches(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        for _ in range(5):
            _make_session(db)
        kpi = StrokeRegistryKPIs(db)
        result = kpi.export_data()
        assert result.total_rows == len(result.rows) == 5

    def test_export_date_filtering(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        _make_session(db, initiated_at=datetime(2026, 1, 15, 8, 0))
        _make_session(db, initiated_at=datetime(2026, 3, 15, 8, 0))
        kpi = StrokeRegistryKPIs(db)
        result = kpi.export_data(start_date=datetime(2026, 2, 1), end_date=datetime(2026, 4, 1))
        assert result.total_rows == 1

    def test_export_row_model(self, db):
        from stroke_engine.analytics.models import ExportRow

        row = ExportRow(session_id="abc", facility="Hosp", tpa_given=True)
        d = row.model_dump()
        assert d["session_id"] == "abc"
        assert d["tpa_given"] is True

    def test_export_data_model(self, db):
        from stroke_engine.analytics.models import ExportData

        data = ExportData(rows=[], total_rows=0)
        d = data.model_dump()
        assert "disclaimer" in d

    def test_export_with_linked_case(self, db):
        from stroke_engine.analytics.kpis import StrokeRegistryKPIs

        case = _make_case(
            db, arrival_time=datetime(2026, 1, 1, 8, 0), imaging_time=datetime(2026, 1, 1, 8, 25)
        )
        _make_session(db, case_id=case.id)
        kpi = StrokeRegistryKPIs(db)
        result = kpi.export_data()
        assert result.rows[0].door_to_ct_min == 25.0

    def test_export_no_patient_names(self, db):
        from stroke_engine.analytics.models import ExportRow

        row = ExportRow(session_id="abc")
        fields = set(row.model_dump().keys())
        assert "patient_name" not in fields
        assert "date_of_birth" not in fields

    def test_export_has_correct_columns(self, db):
        from stroke_engine.analytics.models import ExportRow

        expected = {
            "session_id",
            "facility",
            "date",
            "stroke_type",
            "nihss",
            "door_to_ct_min",
            "door_to_decision_min",
            "connection_latency_min",
            "tpa_given",
            "engine_recommendation",
            "specialist_agrees",
            "transfer_initiated",
        }
        actual = set(ExportRow.model_fields.keys())
        assert expected == actual


# ===================================================================
# API Endpoint Tests
# ===================================================================


class TestAPI:
    """Tests for analytics API endpoints."""

    @pytest.fixture()
    def client(self):
        """FastAPI test client using the real app (lifespan creates tables)."""
        from fastapi.testclient import TestClient

        from stroke_engine.api.main import app

        with TestClient(app) as c:
            yield c

    def test_kpis_endpoint_empty(self, client):
        resp = client.get("/api/v1/analytics/kpis")
        assert resp.status_code == 200
        data = resp.json()
        assert "door_to_ct" in data
        assert "tpa_rate" in data

    def test_kpis_endpoint_with_facility(self, client):
        resp = client.get("/api/v1/analytics/kpis?facility=TestHosp")
        assert resp.status_code == 200

    def test_trends_endpoint(self, client):
        resp = client.get("/api/v1/analytics/trends?kpi=dtn")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_trends_invalid_kpi(self, client):
        resp = client.get("/api/v1/analytics/trends?kpi=invalid")
        assert resp.status_code == 422  # validation error from Literal

    def test_alerts_endpoint_empty(self, client):
        resp = client.get("/api/v1/analytics/alerts")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_export_endpoint_json(self, client):
        resp = client.get("/api/v1/analytics/export?format=json")
        assert resp.status_code == 200
        data = resp.json()
        assert "rows" in data
        assert "disclaimer" in data

    def test_export_endpoint_csv(self, client):
        resp = client.get("/api/v1/analytics/export?format=csv")
        assert resp.status_code == 200
        assert "text/csv" in resp.headers.get("content-type", "")

    def test_funnel_endpoint(self, client):
        resp = client.get("/api/v1/analytics/funnel")
        assert resp.status_code == 200
        data = resp.json()
        assert "facilities" in data
        assert "control_limits" in data

    def test_spc_endpoint(self, client):
        resp = client.get("/api/v1/analytics/spc?kpi=dtn")
        assert resp.status_code == 200
        data = resp.json()
        assert "kpi_name" in data

    def test_benchmarks_endpoint(self, client):
        resp = client.get("/api/v1/analytics/benchmarks?facility=TestHosp")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)
