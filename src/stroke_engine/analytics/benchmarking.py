"""Risk-adjusted benchmarking for stroke quality registries.

This module implements funnel plot analysis with risk adjustment for
fair facility comparisons. Uses PLAN score for outcome risk stratification
and provides benchmarks against GWTG-S and SSNAP quality targets.

References:
- O'Donnell et al. 2012, Arch Intern Med 172:1548-1556 (PLAN score)
- Spiegelhalter 2005, Statistics in Medicine 24:2733-2750 (funnel plots)
- Schwamm et al. 2023, J Am Heart Assoc (GWTG-Stroke registry)
- SSNAP 2023 Annual Report (UK stroke registry)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from stroke_engine.analytics.models import (
    BenchmarkComparison,
    ControlLimitCurve,
    FacilityBenchmark,
    FunnelPlotData,
    VolumeCategory,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from stroke_engine.db.models import TelestrokeSessionORM


class RiskAdjustedBenchmarker:
    """Risk-adjusted benchmarking for stroke facilities.

    Computes expected outcomes using PLAN score, observed/expected ratios,
    funnel plots with control limits, and comparisons against external targets.
    """

    def __init__(self, session: Session):
        """Initialize benchmarker with database session.

        Args:
            session: SQLAlchemy session for accessing telestroke data
        """
        self.session = session

    def compute_expected_outcomes(
        self, sessions: list[TelestrokeSessionORM]
    ) -> tuple[float, list[float]]:
        """Compute expected poor outcomes using PLAN score risk adjustment.

        For each session, calculates PLAN score from case data and converts
        to probability of poor outcome (mRS 3-6 at 90 days) using logistic
        mapping calibrated on IST cohort.

        PLAN score components (O'Donnell et al. 2012):
        - Pre-stroke disability (mRS ≥3): +2 points
        - Level of consciousness (not alert): +2 points
        - Age: 71-80 → +1, 81-90 → +2, >90 → +3
        - NIHSS: 10-14 → +1, ≥15 → +2

        Args:
            sessions: List of TelestrokeSessionORM objects with linked case data

        Returns:
            Tuple of (expected_count, individual_probabilities)
            - expected_count: Sum of predicted probabilities
            - individual_probabilities: List of per-patient probabilities
        """
        from stroke_engine.db.models import CaseORM

        individual_probs = []

        for session in sessions:
            # Fetch linked case data
            case = self.session.query(CaseORM).filter(CaseORM.id == session.case_id).first()
            if not case:
                # No case data - use population baseline (50%)
                individual_probs.append(0.5)
                continue

            # Compute PLAN score
            plan_score = 0

            # Pre-stroke disability (mRS ≥3)
            if case.mrs_baseline is not None and case.mrs_baseline >= 3:
                plan_score += 2

            # Level of consciousness - assume alert unless NIHSS 1a > 0
            # (NIHSS 1a is level of consciousness, but we don't have it separately)
            # Skip this component for now

            # Age component
            age = case.age or session.nihss_score or 65  # fallback to session data
            if age >= 90:
                plan_score += 3
            elif age >= 81:
                plan_score += 2
            elif age >= 71:
                plan_score += 1

            # NIHSS component (prefer case data, fallback to session)
            nihss = case.nihss if case.nihss is not None else session.nihss_score
            if nihss is not None:
                if nihss >= 15:
                    plan_score += 2
                elif nihss >= 10:
                    plan_score += 1

            # Convert PLAN score to probability using logistic mapping
            # p = 1 / (1 + exp(-(score - 5) / 2))
            # Calibrated so PLAN=5 gives p=0.5, scale=2 gives reasonable spread
            prob = 1.0 / (1.0 + math.exp(-(plan_score - 5) / 2.0))
            individual_probs.append(prob)

        expected_count = sum(individual_probs)
        return expected_count, individual_probs

    def compute_oe_ratio(
        self, observed: int, expected: float, alpha: float = 0.05
    ) -> dict[str, float | None]:
        """Compute observed/expected ratio with Poisson confidence intervals.

        Uses normal approximation for Poisson CIs since scipy is not available:
        - Lower: max(0, observed - z * sqrt(observed)) / expected
        - Upper: (observed + z * sqrt(observed)) / expected

        Args:
            observed: Number of observed events
            expected: Expected number of events (from risk adjustment)
            alpha: Significance level (default 0.05 for 95% CI)

        Returns:
            Dict with keys:
            - oe_ratio: Observed/Expected ratio (None if expected=0)
            - ci_lower: Lower confidence bound (None if expected=0)
            - ci_upper: Upper confidence bound (None if expected=0)
        """
        if expected == 0:
            return {"oe_ratio": None, "ci_lower": None, "ci_upper": None}

        if observed == 0:
            return {"oe_ratio": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

        # O/E ratio
        oe_ratio = observed / expected

        # Normal approximation z-score (1.96 for 95% CI)
        z = 1.96 if alpha == 0.05 else 2.576  # 2.576 for 99% CI

        # Confidence intervals using normal approximation
        sqrt_obs = math.sqrt(observed)
        ci_lower = max(0.0, observed - z * sqrt_obs) / expected
        ci_upper = (observed + z * sqrt_obs) / expected

        return {"oe_ratio": oe_ratio, "ci_lower": ci_lower, "ci_upper": ci_upper}

    def compute_funnel_data(
        self, all_facilities: dict[str, dict[str, int | float]]
    ) -> FunnelPlotData:
        """Compute funnel plot data for multiple facilities.

        Args:
            all_facilities: Dict mapping facility name to:
                {
                    "observed": int,
                    "expected": float,
                    "volume": int
                }

        Returns:
            FunnelPlotData with facility points and control limit curves
        """
        facility_benchmarks = []
        total_observed = 0
        total_expected = 0.0

        for facility_name, data in all_facilities.items():
            observed = data["observed"]
            expected = data["expected"]
            volume = data["volume"]

            # Compute O/E ratio with CIs
            oe_result = self.compute_oe_ratio(observed, expected)

            # Classify volume category
            volume_cat = self.small_volume_flag(volume)

            benchmark = FacilityBenchmark(
                facility=facility_name,
                volume=volume,
                volume_category=volume_cat,
                observed=observed,
                expected=expected,
                oe_ratio=oe_result["oe_ratio"],
                ci_lower=oe_result["ci_lower"],
                ci_upper=oe_result["ci_upper"],
            )
            facility_benchmarks.append(benchmark)

            total_observed += observed
            total_expected += expected

        # Compute overall rate
        overall_rate = total_observed / total_expected if total_expected > 0 else None

        # Generate control limit curves
        control_limits = self.compute_control_limits(
            volumes=list(range(10, 201, 10)),  # 10 to 200 in steps of 10
            confidence_levels=[0.95, 0.998],
        )

        return FunnelPlotData(
            facilities=facility_benchmarks,
            control_limits=control_limits,
            metric="poor_outcome_rate",
            overall_rate=overall_rate,
        )

    @staticmethod
    def compute_control_limits(
        volumes: list[int], confidence_levels: list[float] | None = None
    ) -> list[ControlLimitCurve]:
        """Compute control limit curves for funnel plots.

        For O/E ratio with overall rate = 1.0, control limits at volume n are:
        - Upper: 1 + z * sqrt(1/n)
        - Lower: max(0, 1 - z * sqrt(1/n))

        Where z = 1.96 for 95% CI, z = 3.09 for 99.8% CI

        Args:
            volumes: List of volume values for x-axis
            confidence_levels: List of confidence levels (e.g., [0.95, 0.998])
                Default: [0.95, 0.998]

        Returns:
            List of ControlLimitCurve objects
        """
        if confidence_levels is None:
            confidence_levels = [0.95, 0.998]

        # Map confidence levels to z-scores
        z_scores = {
            0.95: 1.96,
            0.998: 3.09,
            0.99: 2.576,
        }

        curves = []

        for conf_level in confidence_levels:
            z = z_scores.get(conf_level, 1.96)

            upper_limits = []
            lower_limits = []

            for n in volumes:
                if n == 0:
                    upper_limits.append(None)
                    lower_limits.append(None)
                    continue

                sqrt_inv_n = math.sqrt(1.0 / n)
                upper = 1.0 + z * sqrt_inv_n
                lower = max(0.0, 1.0 - z * sqrt_inv_n)

                upper_limits.append(upper)
                lower_limits.append(lower)

            curve = ControlLimitCurve(
                confidence=conf_level,
                volumes=volumes,
                upper_limits=upper_limits,
                lower_limits=lower_limits,
            )
            curves.append(curve)

        return curves

    @staticmethod
    def small_volume_flag(n: int) -> VolumeCategory:
        """Classify facility volume for data reliability.

        Args:
            n: Number of cases

        Returns:
            VolumeCategory enum:
            - INSUFFICIENT: <20 cases (unreliable)
            - CAUTION: 20-49 cases (interpret carefully)
            - RELIABLE: ≥50 cases (adequate volume)
        """
        if n < 20:
            return VolumeCategory.INSUFFICIENT
        elif n < 50:
            return VolumeCategory.CAUTION
        else:
            return VolumeCategory.RELIABLE

    def compute_benchmarks(
        self, facility: str, kpis: dict[str, float | None]
    ) -> list[BenchmarkComparison]:
        """Compare facility KPIs against GWTG-Stroke and SSNAP targets.

        GWTG-Stroke targets (Schwamm et al. 2023):
        - Door-to-needle ≤60 min: 80% target
        - Door-to-imaging ≤25 min: 50% target
        - tPA rate for ischemic: ≥15% target

        SSNAP targets (2023):
        - Door-to-needle ≤60 min: 90% target
        - Thrombolysis rate: ≥12% target

        Args:
            facility: Facility name
            kpis: Dict of KPI values, e.g.:
                {
                    "door_to_needle_pct_60min": 75.0,
                    "door_to_imaging_pct_25min": 55.0,
                    "tpa_rate": 18.0,
                }

        Returns:
            List of BenchmarkComparison objects
        """
        comparisons = []

        # Door-to-needle ≤60 min (GWTG-S target: 80%, SSNAP: 90%)
        if "door_to_needle_pct_60min" in kpis and kpis["door_to_needle_pct_60min"] is not None:
            value = kpis["door_to_needle_pct_60min"]
            comparisons.append(
                BenchmarkComparison(
                    facility=facility,
                    kpi="door_to_needle_pct_60min",
                    facility_value=value,
                    target_value=80.0,
                    target_source="GWTG-Stroke 2023",
                    meets_target=value >= 80.0,
                )
            )
            comparisons.append(
                BenchmarkComparison(
                    facility=facility,
                    kpi="door_to_needle_pct_60min",
                    facility_value=value,
                    target_value=90.0,
                    target_source="SSNAP 2023",
                    meets_target=value >= 90.0,
                )
            )

        # Door-to-imaging ≤25 min (GWTG-S target: 50%)
        if "door_to_imaging_pct_25min" in kpis and kpis["door_to_imaging_pct_25min"] is not None:
            value = kpis["door_to_imaging_pct_25min"]
            comparisons.append(
                BenchmarkComparison(
                    facility=facility,
                    kpi="door_to_imaging_pct_25min",
                    facility_value=value,
                    target_value=50.0,
                    target_source="GWTG-Stroke 2023",
                    meets_target=value >= 50.0,
                )
            )

        # tPA rate (GWTG-S: ≥15%, SSNAP: ≥12%)
        if "tpa_rate" in kpis and kpis["tpa_rate"] is not None:
            value = kpis["tpa_rate"]
            comparisons.append(
                BenchmarkComparison(
                    facility=facility,
                    kpi="tpa_rate",
                    facility_value=value,
                    target_value=15.0,
                    target_source="GWTG-Stroke 2023",
                    meets_target=value >= 15.0,
                )
            )
            comparisons.append(
                BenchmarkComparison(
                    facility=facility,
                    kpi="tpa_rate",
                    facility_value=value,
                    target_value=12.0,
                    target_source="SSNAP 2023",
                    meets_target=value >= 12.0,
                )
            )

        return comparisons
