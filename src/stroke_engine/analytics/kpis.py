"""Stroke quality registry KPI engine.

Computes key performance indicators from existing ORM tables:
  - Door-to-CT time (arrival → imaging)
  - Door-to-decision time (session initiated → decision)
  - Connection latency (initiated → connected)
  - tPA administration rate
  - Specialist override rate
  - Offline sync delay (created → synced for offline triage cases)

All KPIs accept optional filters: facility, date range, stroke type.
Time-series aggregation supports monthly and quarterly binning.

References:
  - AHA/ASA 2019 Guidelines (DTN ≤60 min, DTP ≤90 min)
  - GWTG-S Registry (Schwamm et al. 2023)
  - SSNAP (UK Sentinel Stroke Audit)
"""

from __future__ import annotations

import statistics
from datetime import datetime

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from stroke_engine.analytics.models import (
    ExportData,
    ExportRow,
    RateMetric,
    RegistryKPIs,
    TimeMetricStats,
    TrendPoint,
)
from stroke_engine.db.models import CaseORM, TelestrokeSessionORM, TriageCaseORM


class StrokeRegistryKPIs:
    """Computes quality KPIs from existing stroke case data.

    Uses SQLAlchemy queries on CaseORM, TelestrokeSessionORM, and
    TriageCaseORM — no new tables required.

    Args:
        db: SQLAlchemy session.
    """

    def __init__(self, db: Session) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Filter helpers
    # ------------------------------------------------------------------

    def _session_filters(
        self,
        facility: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list:
        """Build SQLAlchemy filter conditions for TelestrokeSessionORM."""
        filters = []
        if facility:
            filters.append(TelestrokeSessionORM.spoke_facility_name == facility)
        if start_date:
            filters.append(TelestrokeSessionORM.initiated_at >= start_date)
        if end_date:
            filters.append(TelestrokeSessionORM.initiated_at <= end_date)
        return filters

    def _case_filters(
        self,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list:
        """Build SQLAlchemy filter conditions for CaseORM."""
        filters = []
        if start_date:
            filters.append(CaseORM.created_at >= start_date)
        if end_date:
            filters.append(CaseORM.created_at <= end_date)
        return filters

    def _triage_filters(
        self,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list:
        """Build SQLAlchemy filter conditions for TriageCaseORM."""
        filters = []
        if start_date:
            filters.append(TriageCaseORM.created_at >= start_date)
        if end_date:
            filters.append(TriageCaseORM.created_at <= end_date)
        return filters

    # ------------------------------------------------------------------
    # Time-based KPIs
    # ------------------------------------------------------------------

    def door_to_ct_minutes(
        self,
        facility: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> TimeMetricStats:
        """Door-to-CT time: arrival_time → imaging_time on CaseORM.

        Target: ≤25 min (AHA/ASA 2019, Target Stroke Phase III).
        """
        filters = self._case_filters(start_date, end_date)
        filters.append(CaseORM.arrival_time.isnot(None))
        filters.append(CaseORM.imaging_time.isnot(None))

        # If facility filter, join to telestroke sessions
        if facility:
            rows = (
                self.db.query(CaseORM.arrival_time, CaseORM.imaging_time)
                .join(
                    TelestrokeSessionORM,
                    TelestrokeSessionORM.case_id == CaseORM.id,
                )
                .filter(
                    TelestrokeSessionORM.spoke_facility_name == facility,
                    *filters,
                )
                .all()
            )
        else:
            rows = self.db.query(CaseORM.arrival_time, CaseORM.imaging_time).filter(*filters).all()

        deltas = []
        for arrival, imaging in rows:
            if arrival and imaging and imaging > arrival:
                delta = (imaging - arrival).total_seconds() / 60.0
                deltas.append(delta)

        return self._compute_time_stats(deltas)

    def door_to_decision_minutes(
        self,
        facility: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> TimeMetricStats:
        """Door-to-decision time: session initiated_at → decision_at.

        Measures how long from telestroke initiation to specialist decision.
        """
        filters = self._session_filters(facility, start_date, end_date)
        filters.append(TelestrokeSessionORM.initiated_at.isnot(None))
        filters.append(TelestrokeSessionORM.decision_at.isnot(None))

        rows = (
            self.db.query(
                TelestrokeSessionORM.initiated_at,
                TelestrokeSessionORM.decision_at,
            )
            .filter(*filters)
            .all()
        )

        deltas = []
        for initiated, decision in rows:
            if initiated and decision and decision > initiated:
                delta = (decision - initiated).total_seconds() / 60.0
                deltas.append(delta)

        return self._compute_time_stats(deltas)

    def connection_latency_minutes(
        self,
        facility: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> TimeMetricStats:
        """Connection latency: initiated_at → connected_at.

        Target: ≤5 min (Müller-Barna et al. 2014).
        """
        filters = self._session_filters(facility, start_date, end_date)
        filters.append(TelestrokeSessionORM.initiated_at.isnot(None))
        filters.append(TelestrokeSessionORM.connected_at.isnot(None))

        rows = (
            self.db.query(
                TelestrokeSessionORM.initiated_at,
                TelestrokeSessionORM.connected_at,
            )
            .filter(*filters)
            .all()
        )

        deltas = []
        for initiated, connected in rows:
            if initiated and connected and connected > initiated:
                delta = (connected - initiated).total_seconds() / 60.0
                deltas.append(delta)

        return self._compute_time_stats(deltas)

    def offline_sync_delay_minutes(
        self,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> TimeMetricStats:
        """Offline sync delay: created_at → synced_at for offline triage cases.

        Only includes cases where created_offline=True and synced_at is set.
        """
        filters = self._triage_filters(start_date, end_date)
        filters.append(TriageCaseORM.created_offline.is_(True))
        filters.append(TriageCaseORM.synced_at.isnot(None))

        rows = (
            self.db.query(TriageCaseORM.created_at, TriageCaseORM.synced_at).filter(*filters).all()
        )

        deltas = []
        for created, synced in rows:
            if created and synced and synced > created:
                delta = (synced - created).total_seconds() / 60.0
                deltas.append(delta)

        return self._compute_time_stats(deltas)

    # ------------------------------------------------------------------
    # Rate-based KPIs
    # ------------------------------------------------------------------

    def tpa_rate(
        self,
        facility: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> RateMetric:
        """tPA administration rate: sessions with thrombolysis / completed sessions.

        Target: ≥10% of ischaemic stroke (GWTG-S, AHA Mission Lifeline 2024).
        """
        filters = self._session_filters(facility, start_date, end_date)
        filters.append(TelestrokeSessionORM.status == "completed")

        total = self.db.query(TelestrokeSessionORM).filter(*filters).count()

        if total == 0:
            return RateMetric(rate=None, numerator=0, denominator=0)

        tpa_count = (
            self.db.query(TelestrokeSessionORM)
            .filter(
                *filters,
                TelestrokeSessionORM.thrombolysis_administered.is_(True),
            )
            .count()
        )

        return RateMetric(
            rate=round(tpa_count / total, 4) if total > 0 else None,
            numerator=tpa_count,
            denominator=total,
        )

    def override_rate(
        self,
        facility: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> RateMetric:
        """Specialist override rate: disagrees with engine / sessions with specialist.

        Override rate >20% warrants engine algorithm review.
        """
        filters = self._session_filters(facility, start_date, end_date)
        filters.append(TelestrokeSessionORM.specialist_agrees_with_engine.isnot(None))

        total = self.db.query(TelestrokeSessionORM).filter(*filters).count()

        if total == 0:
            return RateMetric(rate=None, numerator=0, denominator=0)

        override_count = (
            self.db.query(TelestrokeSessionORM)
            .filter(
                *filters,
                TelestrokeSessionORM.specialist_agrees_with_engine.is_(False),
            )
            .count()
        )

        return RateMetric(
            rate=round(override_count / total, 4) if total > 0 else None,
            numerator=override_count,
            denominator=total,
        )

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------

    def compute_all_kpis(
        self,
        facility: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> RegistryKPIs:
        """Compute all KPIs with optional filters."""
        filters = self._session_filters(facility, start_date, end_date)
        total = self.db.query(TelestrokeSessionORM).filter(*filters).count()

        return RegistryKPIs(
            door_to_ct=self.door_to_ct_minutes(facility, start_date, end_date),
            door_to_decision=self.door_to_decision_minutes(facility, start_date, end_date),
            connection_latency=self.connection_latency_minutes(facility, start_date, end_date),
            offline_sync_delay=self.offline_sync_delay_minutes(start_date, end_date),
            tpa_rate=self.tpa_rate(facility, start_date, end_date),
            override_rate=self.override_rate(facility, start_date, end_date),
            facility=facility,
            start_date=start_date,
            end_date=end_date,
            total_sessions=total,
        )

    # ------------------------------------------------------------------
    # Time-series trends
    # ------------------------------------------------------------------

    def compute_trends(
        self,
        kpi_name: str,
        period: str = "monthly",
        facility: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        months: int = 12,
    ) -> list[TrendPoint]:
        """Compute time-series trend for a KPI.

        Args:
            kpi_name: One of 'dtn', 'connection_latency', 'tpa_rate', 'override_rate'.
            period: 'monthly' or 'quarterly'.
            facility: Optional facility filter.
            start_date: Optional start date.
            end_date: Optional end date.
            months: Number of months to look back (default 12).

        Returns:
            List of TrendPoint with period labels and median values.
        """
        if kpi_name == "dtn":
            return self._trend_door_to_decision(period, facility, start_date, end_date)
        elif kpi_name == "connection_latency":
            return self._trend_connection_latency(period, facility, start_date, end_date)
        elif kpi_name == "tpa_rate":
            return self._trend_tpa_rate(period, facility, start_date, end_date)
        elif kpi_name == "override_rate":
            return self._trend_override_rate(period, facility, start_date, end_date)
        else:
            return []

    def _date_bin_expr(self, column, period: str):
        """Create a date binning expression compatible with SQLite and PostgreSQL.

        SQLite uses strftime, PostgreSQL uses date_trunc.
        We detect the dialect from the engine and use the appropriate function.
        """
        dialect = self.db.bind.dialect.name if self.db.bind else "sqlite"

        if dialect == "postgresql":
            if period == "quarterly":
                # PostgreSQL: date_trunc('quarter', col) → format as YYYY-QN
                return func.to_char(func.date_trunc("quarter", column), 'YYYY-"Q"Q')
            else:
                return func.to_char(column, "YYYY-MM")
        else:
            # SQLite
            if period == "quarterly":
                # SQLite: compute quarter from month
                month = func.cast(func.strftime("%m", column), Integer)
                quarter = case(
                    (month <= 3, "1"),
                    (month <= 6, "2"),
                    (month <= 9, "3"),
                    else_="4",
                )
                return func.strftime("%Y", column) + "-Q" + quarter
            else:
                return func.strftime("%Y-%m", column)

    def _trend_door_to_decision(
        self,
        period: str,
        facility: str | None,
        start_date: datetime | None,
        end_date: datetime | None,
    ) -> list[TrendPoint]:
        """Trend for door-to-decision time (median per period)."""
        filters = self._session_filters(facility, start_date, end_date)
        filters.append(TelestrokeSessionORM.initiated_at.isnot(None))
        filters.append(TelestrokeSessionORM.decision_at.isnot(None))

        rows = (
            self.db.query(
                TelestrokeSessionORM.initiated_at,
                TelestrokeSessionORM.decision_at,
            )
            .filter(*filters)
            .order_by(TelestrokeSessionORM.initiated_at)
            .all()
        )

        return self._bin_time_deltas(rows, period)

    def _trend_connection_latency(
        self,
        period: str,
        facility: str | None,
        start_date: datetime | None,
        end_date: datetime | None,
    ) -> list[TrendPoint]:
        """Trend for connection latency (median per period)."""
        filters = self._session_filters(facility, start_date, end_date)
        filters.append(TelestrokeSessionORM.initiated_at.isnot(None))
        filters.append(TelestrokeSessionORM.connected_at.isnot(None))

        rows = (
            self.db.query(
                TelestrokeSessionORM.initiated_at,
                TelestrokeSessionORM.connected_at,
            )
            .filter(*filters)
            .order_by(TelestrokeSessionORM.initiated_at)
            .all()
        )

        return self._bin_time_deltas(rows, period)

    def _trend_tpa_rate(
        self,
        period: str,
        facility: str | None,
        start_date: datetime | None,
        end_date: datetime | None,
    ) -> list[TrendPoint]:
        """Trend for tPA rate (proportion per period)."""
        filters = self._session_filters(facility, start_date, end_date)
        filters.append(TelestrokeSessionORM.status == "completed")

        rows = (
            self.db.query(
                TelestrokeSessionORM.initiated_at,
                TelestrokeSessionORM.thrombolysis_administered,
            )
            .filter(*filters)
            .order_by(TelestrokeSessionORM.initiated_at)
            .all()
        )

        return self._bin_rates(rows, period)

    def _trend_override_rate(
        self,
        period: str,
        facility: str | None,
        start_date: datetime | None,
        end_date: datetime | None,
    ) -> list[TrendPoint]:
        """Trend for override rate (proportion per period)."""
        filters = self._session_filters(facility, start_date, end_date)
        filters.append(TelestrokeSessionORM.specialist_agrees_with_engine.isnot(None))

        rows = (
            self.db.query(
                TelestrokeSessionORM.initiated_at,
                TelestrokeSessionORM.specialist_agrees_with_engine,
            )
            .filter(*filters)
            .order_by(TelestrokeSessionORM.initiated_at)
            .all()
        )

        # For override rate, the "event" is specialist_agrees=False
        return self._bin_rates(
            [(dt, not agrees) for dt, agrees in rows],
            period,
        )

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_data(
        self,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> ExportData:
        """Export de-identified session data for research use."""
        filters = self._session_filters(start_date=start_date, end_date=end_date)

        sessions = (
            self.db.query(TelestrokeSessionORM)
            .filter(*filters)
            .order_by(TelestrokeSessionORM.initiated_at)
            .all()
        )

        rows = []
        for s in sessions:
            # Compute time deltas
            dtn = None
            if s.initiated_at and s.decision_at and s.decision_at > s.initiated_at:
                dtn = round((s.decision_at - s.initiated_at).total_seconds() / 60.0, 1)

            conn_lat = None
            if s.initiated_at and s.connected_at and s.connected_at > s.initiated_at:
                conn_lat = round((s.connected_at - s.initiated_at).total_seconds() / 60.0, 1)

            # Get door-to-CT from linked case
            door_ct = None
            if s.case_id:
                case_obj = self.db.query(CaseORM).filter(CaseORM.id == s.case_id).first()
                if (
                    case_obj
                    and case_obj.arrival_time
                    and case_obj.imaging_time
                    and case_obj.imaging_time > case_obj.arrival_time
                ):
                    door_ct = round(
                        (case_obj.imaging_time - case_obj.arrival_time).total_seconds() / 60.0,
                        1,
                    )

            rows.append(
                ExportRow(
                    session_id=s.id,
                    facility=s.spoke_facility_name,
                    date=s.initiated_at.strftime("%Y-%m-%d") if s.initiated_at else None,
                    nihss=s.nihss_score,
                    door_to_ct_min=door_ct,
                    door_to_decision_min=dtn,
                    connection_latency_min=conn_lat,
                    tpa_given=s.thrombolysis_administered,
                    engine_recommendation=s.engine_recommendation,
                    specialist_agrees=s.specialist_agrees_with_engine,
                    transfer_initiated=s.transfer_initiated,
                )
            )

        return ExportData(
            rows=rows,
            total_rows=len(rows),
            start_date=start_date.strftime("%Y-%m-%d") if start_date else None,
            end_date=end_date.strftime("%Y-%m-%d") if end_date else None,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_time_stats(deltas: list[float]) -> TimeMetricStats:
        """Compute median, mean, p25, p75 from a list of time deltas."""
        if not deltas:
            return TimeMetricStats(count=0)

        sorted_d = sorted(deltas)
        n = len(sorted_d)

        return TimeMetricStats(
            median=round(statistics.median(sorted_d), 1),
            mean=round(statistics.mean(sorted_d), 1),
            p25=round(sorted_d[max(0, n // 4 - 1)], 1) if n >= 4 else round(sorted_d[0], 1),
            p75=round(sorted_d[min(n - 1, 3 * n // 4)], 1) if n >= 4 else round(sorted_d[-1], 1),
            count=n,
        )

    @staticmethod
    def _period_key(dt: datetime, period: str) -> str:
        """Generate period key string from a datetime."""
        if period == "quarterly":
            quarter = (dt.month - 1) // 3 + 1
            return f"{dt.year}-Q{quarter}"
        return dt.strftime("%Y-%m")

    def _bin_time_deltas(
        self,
        rows: list[tuple],
        period: str,
    ) -> list[TrendPoint]:
        """Bin timestamp pairs into periods and compute median delta per period."""
        bins: dict[str, list[float]] = {}

        for start_dt, end_dt in rows:
            if start_dt and end_dt and end_dt > start_dt:
                key = self._period_key(start_dt, period)
                delta = (end_dt - start_dt).total_seconds() / 60.0
                bins.setdefault(key, []).append(delta)

        return [
            TrendPoint(
                period=key,
                value=round(statistics.median(vals), 1),
                count=len(vals),
            )
            for key, vals in sorted(bins.items())
        ]

    @staticmethod
    def _bin_rates(
        rows: list[tuple],
        period: str,
    ) -> list[TrendPoint]:
        """Bin boolean outcomes into periods and compute rate per period."""
        bins: dict[str, dict[str, int]] = {}

        for dt, outcome in rows:
            if dt is None:
                continue
            if period == "quarterly":
                quarter = (dt.month - 1) // 3 + 1
                key = f"{dt.year}-Q{quarter}"
            else:
                key = dt.strftime("%Y-%m")

            if key not in bins:
                bins[key] = {"total": 0, "events": 0}
            bins[key]["total"] += 1
            if outcome:
                bins[key]["events"] += 1

        return [
            TrendPoint(
                period=key,
                value=round(data["events"] / data["total"], 4) if data["total"] > 0 else None,
                count=data["total"],
            )
            for key, data in sorted(bins.items())
        ]


# Needed for _date_bin_expr case expression
from sqlalchemy import Integer  # noqa: E402
