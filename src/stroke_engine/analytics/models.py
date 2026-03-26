"""Pydantic response models for the stroke quality registry and analytics.

All models use Pydantic v2 for validation and serialization.
Used by KPI engine, benchmarking, SPC, and API endpoints.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AlertSeverity(str, Enum):
    """SPC alert severity levels."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class ChartType(str, Enum):
    """Statistical process control chart types."""

    CUSUM = "cusum"
    EWMA = "ewma"


class TrendPeriod(str, Enum):
    """Aggregation period for time-series trends."""

    MONTHLY = "monthly"
    QUARTERLY = "quarterly"


class VolumeCategory(str, Enum):
    """Facility volume classification for benchmarking."""

    INSUFFICIENT = "insufficient"  # <20 cases
    CAUTION = "caution"  # 20-49 cases
    RELIABLE = "reliable"  # >=50 cases


# ---------------------------------------------------------------------------
# KPI Models
# ---------------------------------------------------------------------------


class TimeMetricStats(BaseModel):
    """Statistical summary for a time-based KPI (minutes)."""

    median: float | None = None
    mean: float | None = None
    p25: float | None = None
    p75: float | None = None
    count: int = 0


class RateMetric(BaseModel):
    """A rate-based KPI (proportion)."""

    rate: float | None = None
    numerator: int = 0
    denominator: int = 0


class RegistryKPIs(BaseModel):
    """Complete set of stroke quality registry KPIs."""

    # Time-based KPIs
    door_to_ct: TimeMetricStats = Field(default_factory=TimeMetricStats)
    door_to_decision: TimeMetricStats = Field(default_factory=TimeMetricStats)
    connection_latency: TimeMetricStats = Field(default_factory=TimeMetricStats)
    offline_sync_delay: TimeMetricStats = Field(default_factory=TimeMetricStats)

    # Rate-based KPIs
    tpa_rate: RateMetric = Field(default_factory=RateMetric)
    override_rate: RateMetric = Field(default_factory=RateMetric)

    # Metadata
    facility: str | None = None
    start_date: datetime | None = None
    end_date: datetime | None = None
    total_sessions: int = 0


# ---------------------------------------------------------------------------
# Time-Series Models
# ---------------------------------------------------------------------------


class TrendPoint(BaseModel):
    """Single data point in a time-series trend."""

    period: str  # e.g. "2026-03" or "2026-Q1"
    value: float | None = None
    count: int = 0


# ---------------------------------------------------------------------------
# Benchmarking Models
# ---------------------------------------------------------------------------


class FacilityBenchmark(BaseModel):
    """Single facility's risk-adjusted benchmark data."""

    facility: str
    volume: int
    volume_category: VolumeCategory
    observed: int
    expected: float
    oe_ratio: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None


class ControlLimitCurve(BaseModel):
    """Control limit curve for funnel plot at a given confidence level."""

    confidence: float  # e.g. 0.95 or 0.998
    volumes: list[int]
    upper_limits: list[float]
    lower_limits: list[float]


class FunnelPlotData(BaseModel):
    """Complete funnel plot data: facility points + control limit curves."""

    facilities: list[FacilityBenchmark] = Field(default_factory=list)
    control_limits: list[ControlLimitCurve] = Field(default_factory=list)
    metric: str = "tpa_rate"  # which metric the O/E is for
    overall_rate: float | None = None


class BenchmarkComparison(BaseModel):
    """Facility performance vs external targets (GWTG-S, SSNAP)."""

    facility: str
    kpi: str
    facility_value: float | None = None
    target_value: float
    target_source: str
    meets_target: bool = False


# ---------------------------------------------------------------------------
# SPC Models
# ---------------------------------------------------------------------------


class SPCAlert(BaseModel):
    """Individual statistical process control alert."""

    alert_type: ChartType
    severity: AlertSeverity
    kpi_name: str
    changepoint_index: int
    changepoint_date: str | None = None
    message: str
    current_value: float | None = None
    target_value: float | None = None


class CUSUMResult(BaseModel):
    """Result from a CUSUM chart analysis."""

    upper_cusum: list[float]
    lower_cusum: list[float]
    signals: list[int]  # indices where signal detected
    target: float
    k: float
    h: float


class EWMAResult(BaseModel):
    """Result from an EWMA chart analysis."""

    ewma_values: list[float]
    ucl: list[float]  # upper control limits (vary with n)
    lcl: list[float]  # lower control limits
    alerts: list[int]  # indices with 3+ consecutive points outside limits
    target: float
    lambda_: float = Field(alias="lambda")
    L: float

    model_config = {"populate_by_name": True}


class SPCChartData(BaseModel):
    """Combined SPC chart data for a KPI."""

    kpi_name: str
    observations: list[float]
    dates: list[str] = Field(default_factory=list)
    cusum: CUSUMResult | None = None
    ewma: EWMAResult | None = None
    alerts: list[SPCAlert] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Export Models
# ---------------------------------------------------------------------------


class ExportRow(BaseModel):
    """Single de-identified row for CSV export."""

    session_id: str
    facility: str | None = None
    date: str | None = None
    stroke_type: str | None = None
    nihss: int | None = None
    door_to_ct_min: float | None = None
    door_to_decision_min: float | None = None
    connection_latency_min: float | None = None
    tpa_given: bool | None = None
    engine_recommendation: str | None = None
    specialist_agrees: bool | None = None
    transfer_initiated: bool | None = None


class ExportData(BaseModel):
    """De-identified export data for research use."""

    rows: list[ExportRow] = Field(default_factory=list)
    total_rows: int = 0
    start_date: str | None = None
    end_date: str | None = None
    disclaimer: str = (
        "De-identified data for research purposes only. "
        "No patient names, IDs, or dates of birth included."
    )
