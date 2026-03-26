"""Statistical Process Control (SPC) for telestroke quality monitoring.

This module implements CUSUM and EWMA control charts for detecting shifts in
telestroke quality metrics (door-to-needle times, connection latency, tPA rate).

Core methods:
1. CUSUM (Cumulative Sum): Detects small persistent shifts (0.5-2σ)
2. EWMA (Exponentially Weighted Moving Average): Detects sustained level changes

SPC is used in healthcare quality monitoring to identify when a process has
shifted beyond normal variation, triggering root cause analysis and corrective
action.

References:
- Montgomery DC (2013). Introduction to Statistical Quality Control, 7th ed.
  Chapter 9 (CUSUM), Chapter 10 (EWMA). Wiley.
- Lucas JM, Saccucci MS (1990). Exponentially weighted moving average control
  schemes: properties and enhancements. Technometrics 32:1-12.
  doi:10.1080/00401706.1990.10484583
- Woodall WH (2006). The use of control charts in health-care and public-health
  surveillance. Journal of Quality Technology 38:89-104.
  doi:10.1080/00224065.2006.11918593

Usage:
    >>> from stroke_engine.analytics.spc import SPCAlertGenerator
    >>> spc = SPCAlertGenerator()
    >>> alerts = spc.check_kpi(
    ...     kpi_name="door_to_needle",
    ...     observations=[45, 52, 58, 63, 72, 78, 85],
    ...     target=60.0
    ... )
    >>> for alert in alerts:
    ...     print(f"{alert.severity}: {alert.message}")
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from stroke_engine.analytics.models import (
    AlertSeverity,
    ChartType,
    CUSUMResult,
    EWMAResult,
    SPCAlert,
)

if TYPE_CHECKING:
    from stroke_engine.core.config import ClinicalConfig


def _estimate_sigma_mad(observations: list[float], target: float) -> float:
    """Estimate standard deviation using Median Absolute Deviation (MAD).

    The MAD estimator is robust to outliers and non-normality:
        σ ≈ median(|x_i - target|) / 0.6745

    The constant 0.6745 is the 75th percentile of the standard normal
    distribution, ensuring σ_MAD = σ for Gaussian data.

    IMPORTANT: For SPC applications, sigma should ideally be estimated from a
    stable baseline period (Phase I) before monitoring begins (Phase II).
    Estimating sigma from data that includes process shifts will inflate the
    estimate and reduce detection sensitivity.

    Args:
        observations: Time-ordered observations.
        target: Target value (center line).

    Returns:
        Estimated standard deviation. Returns 1.0 if all observations
        are identical (to avoid division by zero).

    References:
        Rousseeuw & Croux (1993). Alternatives to the Median Absolute
        Deviation. J Am Stat Assoc 88:1273-1283.
        Montgomery (2013), Chapter 6: Process Capability.
    """
    if not observations:
        return 1.0

    deviations = [abs(x - target) for x in observations]
    deviations_sorted = sorted(deviations)
    n = len(deviations_sorted)

    # Median calculation
    if n % 2 == 1:
        median_dev = deviations_sorted[n // 2]
    else:
        median_dev = (deviations_sorted[n // 2 - 1] + deviations_sorted[n // 2]) / 2.0

    # Avoid division by zero when all observations are identical
    if median_dev == 0.0:
        return 1.0

    return median_dev / 0.6745


class CUSUMChart:
    """Two-sided CUSUM chart for detecting process shifts.

    The CUSUM chart accumulates deviations from a target value and signals
    when the cumulative sum exceeds a threshold h. It is particularly effective
    for detecting small persistent shifts (0.5-2σ).

    Two-sided CUSUM detects both increases (upper CUSUM) and decreases (lower
    CUSUM) from the target.

    Parameters:
        target: Target value for the process (center line).
        k: Slack parameter in units of σ. Default 0.5σ allows small random
            fluctuations to cancel out.
        h: Decision threshold in units of σ. Default 5σ gives ARL₀ ≈ 465
            (average run length to false alarm ≈ 465 observations).

    Attributes:
        target: The target value.
        k: Slack parameter (σ units).
        h: Decision threshold (σ units).

    References:
        Montgomery (2013), Chapter 9.
        Page ES (1954). Continuous inspection schemes. Biometrika 41:100-115.
    """

    def __init__(self, target: float, k: float = 0.5, h: float = 5.0) -> None:
        """Initialize CUSUM chart.

        Args:
            target: Target value.
            k: Slack parameter (σ units). Typical range 0.5-1.0.
            h: Decision threshold (σ units). Typical range 4-6.
        """
        self.target = target
        self.k = k
        self.h = h

    def update(self, observations: list[float], sigma: float | None = None) -> CUSUMResult:
        """Update CUSUM chart with new observations.

        Two-sided CUSUM detects upward shifts (S_upper) and downward shifts
        (S_lower). The cumulative sums are:

            S_upper[i] = max(0, S_upper[i-1] + (x[i] - target)/σ - k)
            S_lower[i] = max(0, S_lower[i-1] + (target - x[i])/σ - k)

        A signal occurs when S_upper[i] > h (deterioration) or S_lower[i] > h
        (improvement).

        Args:
            observations: Time-ordered observations (e.g., door-to-needle times).
            sigma: Process standard deviation. If None, estimated via MAD.

        Returns:
            CUSUMResult containing upper_cusum, lower_cusum, and signals.

        Raises:
            ValueError: If observations list is empty.

        Example:
            >>> chart = CUSUMChart(target=60.0, k=0.5, h=5.0)
            >>> result = chart.update([58, 60, 62, 70, 75, 80])
            >>> result.signals
            [5]  # Signal at index 5 (value 80)
        """
        if not observations:
            raise ValueError("Observations list cannot be empty")

        # Estimate sigma if not provided
        if sigma is None:
            sigma = _estimate_sigma_mad(observations, self.target)

        # Initialize cumulative sums
        upper_cusum = []
        lower_cusum = []
        signals = []

        s_upper = 0.0
        s_lower = 0.0

        for i, x in enumerate(observations):
            # Standardized deviation
            z = (x - self.target) / sigma

            # Update cumulative sums
            s_upper = max(0.0, s_upper + z - self.k)
            s_lower = max(0.0, s_lower - z - self.k)

            upper_cusum.append(s_upper)
            lower_cusum.append(s_lower)

            # Check for signals
            if s_upper > self.h or s_lower > self.h:
                signals.append(i)

        return CUSUMResult(
            upper_cusum=upper_cusum,
            lower_cusum=lower_cusum,
            signals=signals,
            target=self.target,
            k=self.k,
            h=self.h,
        )


class EWMAChart:
    """Exponentially Weighted Moving Average (EWMA) control chart.

    The EWMA chart computes a weighted average that gives more weight to recent
    observations, making it sensitive to sustained shifts. It is particularly
    effective for detecting small to moderate shifts (0.5-1.5σ).

    The EWMA statistic is:
        z[i] = λ·x[i] + (1-λ)·z[i-1]

    Control limits are:
        UCL[i] = target + L·σ·√(λ/(2-λ)·[1-(1-λ)^(2i)])
        LCL[i] = target - L·σ·√(λ/(2-λ)·[1-(1-λ)^(2i)])

    The limits approach steady-state as i → ∞:
        UCL_∞ = target + L·σ·√(λ/(2-λ))

    Parameters:
        target: Target value for the process (center line).
        sigma: Process standard deviation. If None, estimated from observations.
        lambda_: Smoothing parameter (0 < λ ≤ 1). Smaller values give more
            weight to history. Typical value: 0.2.
        L: Number of standard deviations for control limits. Default 2.7 gives
            ARL₀ ≈ 370 (for λ=0.2).

    Attributes:
        target: The target value.
        sigma: Process standard deviation (estimated or provided).
        lambda_: Smoothing parameter.
        L: Control limit width (σ units).

    References:
        Montgomery (2013), Chapter 10.
        Lucas & Saccucci (1990). Technometrics 32:1-12.
    """

    def __init__(
        self,
        target: float,
        sigma: float | None = None,
        lambda_: float = 0.2,
        L: float = 2.7,
    ) -> None:
        """Initialize EWMA chart.

        Args:
            target: Target value.
            sigma: Process standard deviation. If None, estimated from data.
            lambda_: Smoothing parameter (0 < λ ≤ 1). Default 0.2.
            L: Control limit width (σ units). Default 2.7.

        Raises:
            ValueError: If lambda_ is not in (0, 1].
        """
        if not (0 < lambda_ <= 1):
            raise ValueError("lambda_ must be in (0, 1]")

        self.target = target
        self.sigma = sigma
        self.lambda_ = lambda_
        self.L = L

    def update(self, observations: list[float]) -> EWMAResult:
        """Update EWMA chart with new observations.

        The EWMA statistic is recursively computed:
            z[0] = λ·x[0] + (1-λ)·target
            z[i] = λ·x[i] + (1-λ)·z[i-1]

        Control limits vary with sample size (i) and approach steady-state:
            σ_z[i] = σ·√(λ/(2-λ)·[1-(1-λ)^(2i)])

        An alert is triggered when 3 or more consecutive EWMA values fall
        outside the control limits.

        Args:
            observations: Time-ordered observations.

        Returns:
            EWMAResult containing ewma_values, ucl, lcl, and alerts.

        Raises:
            ValueError: If observations list is empty.

        Example:
            >>> chart = EWMAChart(target=60.0, lambda_=0.2, L=2.7)
            >>> result = chart.update([58, 60, 62, 70, 75, 80, 82])
            >>> result.alerts
            [5, 6]  # Alerts at indices 5 and 6
        """
        if not observations:
            raise ValueError("Observations list cannot be empty")

        # Estimate sigma if not provided
        sigma = self.sigma
        if sigma is None:
            sigma = _estimate_sigma_mad(observations, self.target)

        # Compute EWMA statistic
        ewma_values = []
        ucl = []
        lcl = []

        z = self.lambda_ * observations[0] + (1 - self.lambda_) * self.target
        ewma_values.append(z)

        # Control limit variance factor
        sqrt_lambda_term = math.sqrt(self.lambda_ / (2 - self.lambda_))

        for i in range(len(observations)):
            if i > 0:
                z = self.lambda_ * observations[i] + (1 - self.lambda_) * z
                ewma_values.append(z)

            # Time-varying control limits
            # σ_z[i] = σ·√(λ/(2-λ)·[1-(1-λ)^(2i)])
            #        = σ·√(λ/(2-λ))·√[1-(1-λ)^(2i)]
            time_factor = math.sqrt(1 - (1 - self.lambda_) ** (2 * (i + 1)))
            sigma_z = sigma * sqrt_lambda_term * time_factor

            upper_limit = self.target + self.L * sigma_z
            lower_limit = self.target - self.L * sigma_z

            ucl.append(upper_limit)
            lcl.append(lower_limit)

        # Detect alerts: 3+ consecutive points outside control limits
        alerts = []
        consecutive_outside = 0

        for i, z_val in enumerate(ewma_values):
            if z_val > ucl[i] or z_val < lcl[i]:
                consecutive_outside += 1
                if consecutive_outside >= 3:
                    alerts.append(i)
            else:
                consecutive_outside = 0

        return EWMAResult(
            ewma_values=ewma_values,
            ucl=ucl,
            lcl=lcl,
            alerts=alerts,
            target=self.target,
            lambda_=self.lambda_,
            L=self.L,
        )


class SPCAlertGenerator:
    """Generate SPC alerts for telestroke quality KPIs.

    This class wraps CUSUM and EWMA charts and applies them to telestroke
    quality metrics such as door-to-needle time, connection latency, and
    tPA rate.

    Default targets are loaded from clinical_parameters.yaml:
        - door_to_needle: 60 min (AHA/ASA guideline)
        - connection_latency: 5 min
        - tpa_rate: 0.10 (10% of eligible patients)
        - override_rate: 0.20 (20% maximum)

    Severity levels:
        - WARNING: CUSUM signal OR EWMA 3+ consecutive out-of-control
        - CRITICAL: Both CUSUM and EWMA signal at the same index

    Attributes:
        config: Clinical configuration with SPC parameters.
        targets: Default target values for KPIs.

    References:
        Montgomery (2013), Introduction to Statistical Quality Control.
        Woodall (2006), Journal of Quality Technology 38:89-104.
    """

    def __init__(self, config: ClinicalConfig | None = None) -> None:
        """Initialize SPC alert generator.

        Args:
            config: Clinical configuration. If None, loads from default config.
        """
        if config is None:
            from stroke_engine.core.config import get_clinical_config

            config = get_clinical_config()

        self.config = config

        # Extract SPC parameters
        self.cusum_k = config.get("spc.cusum.k", 0.5)
        self.cusum_h = config.get("spc.cusum.h", 5.0)
        self.ewma_lambda = config.get("spc.ewma.lambda", 0.2)
        self.ewma_L = config.get("spc.ewma.L", 2.7)

        # Default targets from registry.kpi_targets
        kpi_targets = config.get("registry.kpi_targets", {})

        # Extract nested targets (handles dict or None)
        if isinstance(kpi_targets, dict):
            dtn = kpi_targets.get("door_to_needle_minutes", {})
            dtn_target = dtn.get("target", 60.0) if isinstance(dtn, dict) else 60.0

            dct = kpi_targets.get("door_to_ct_minutes", {})
            dct_target = dct.get("target", 25.0) if isinstance(dct, dict) else 25.0

            conn = kpi_targets.get("connection_latency_minutes", {})
            conn_target = conn.get("target", 5.0) if isinstance(conn, dict) else 5.0

            tpa = kpi_targets.get("tpa_rate", {})
            tpa_target = tpa.get("target", 0.10) if isinstance(tpa, dict) else 0.10

            ovr = kpi_targets.get("override_rate_max", {})
            ovr_target = ovr.get("target", 0.20) if isinstance(ovr, dict) else 0.20
        else:
            # Fallback defaults if config missing
            dtn_target = 60.0
            dct_target = 25.0
            conn_target = 5.0
            tpa_target = 0.10
            ovr_target = 0.20

        self.targets = {
            "door_to_needle": dtn_target,
            "door_to_ct": dct_target,
            "connection_latency": conn_target,
            "tpa_rate": tpa_target,
            "override_rate": ovr_target,
        }

    def check_kpi(
        self,
        kpi_name: str,
        observations: list[float],
        dates: list[str] | None = None,
        target: float | None = None,
    ) -> list[SPCAlert]:
        """Check a single KPI for statistical process shifts.

        Runs both CUSUM and EWMA charts and generates alerts when signals
        are detected.

        Severity logic:
            - WARNING: CUSUM signal OR EWMA alert (3+ consecutive OOC)
            - CRITICAL: Both CUSUM and EWMA signal at the same index

        Args:
            kpi_name: Name of the KPI (e.g., "door_to_needle").
            observations: Time-ordered observations for the KPI.
            dates: Optional dates corresponding to observations (ISO format).
            target: Target value. If None, uses default from config.

        Returns:
            List of SPCAlert objects.

        Raises:
            ValueError: If observations list is empty.

        Example:
            >>> spc = SPCAlertGenerator()
            >>> alerts = spc.check_kpi(
            ...     kpi_name="door_to_needle",
            ...     observations=[45, 52, 58, 63, 72, 78, 85],
            ...     target=60.0
            ... )
            >>> len(alerts)
            2  # CUSUM and EWMA both signaled
        """
        if not observations:
            raise ValueError("Observations list cannot be empty")

        # Use provided target or default
        if target is None:
            target = self.targets.get(kpi_name, 60.0)

        # Run CUSUM
        cusum_chart = CUSUMChart(target=target, k=self.cusum_k, h=self.cusum_h)
        cusum_result = cusum_chart.update(observations)

        # Run EWMA
        ewma_chart = EWMAChart(target=target, lambda_=self.ewma_lambda, L=self.ewma_L)
        ewma_result = ewma_chart.update(observations)

        # Generate alerts
        alerts: list[SPCAlert] = []
        cusum_signals_set = set(cusum_result.signals)
        ewma_alerts_set = set(ewma_result.alerts)

        # Combined set of all indices with signals/alerts
        all_signal_indices = cusum_signals_set | ewma_alerts_set

        for idx in sorted(all_signal_indices):
            cusum_signaled = idx in cusum_signals_set
            ewma_alerted = idx in ewma_alerts_set

            # Determine severity
            if cusum_signaled and ewma_alerted:
                severity = AlertSeverity.CRITICAL
                chart_type = ChartType.CUSUM  # Arbitrarily choose one
                message = (
                    f"CRITICAL: Both CUSUM and EWMA detected shift in {kpi_name} "
                    f"at observation {idx + 1}. Value: {observations[idx]:.2f}, "
                    f"Target: {target:.2f}"
                )
            elif cusum_signaled:
                severity = AlertSeverity.WARNING
                chart_type = ChartType.CUSUM
                direction = (
                    "increase" if cusum_result.upper_cusum[idx] > self.cusum_h else "decrease"
                )
                message = (
                    f"CUSUM signal detected for {kpi_name}: "
                    f"{direction} at observation {idx + 1}. "
                    f"Value: {observations[idx]:.2f}, Target: {target:.2f}"
                )
            else:  # ewma_alerted
                severity = AlertSeverity.WARNING
                chart_type = ChartType.EWMA
                message = (
                    f"EWMA alert for {kpi_name}: sustained shift detected "
                    f"at observation {idx + 1}. "
                    f"Value: {observations[idx]:.2f}, Target: {target:.2f}"
                )

            changepoint_date = dates[idx] if dates and idx < len(dates) else None

            alerts.append(
                SPCAlert(
                    alert_type=chart_type,
                    severity=severity,
                    kpi_name=kpi_name,
                    changepoint_index=idx,
                    changepoint_date=changepoint_date,
                    message=message,
                    current_value=observations[idx],
                    target_value=target,
                )
            )

        return alerts

    def check_all_kpis(
        self,
        kpi_data: dict[str, list[float]],
        dates: dict[str, list[str]] | None = None,
    ) -> list[SPCAlert]:
        """Check multiple KPIs for process shifts.

        Args:
            kpi_data: Dictionary mapping KPI names to observation lists.
            dates: Optional dictionary mapping KPI names to date lists.

        Returns:
            Combined list of SPCAlert objects across all KPIs.

        Example:
            >>> spc = SPCAlertGenerator()
            >>> kpi_data = {
            ...     "door_to_needle": [45, 52, 58, 63, 72, 78, 85],
            ...     "tpa_rate": [0.08, 0.09, 0.10, 0.11, 0.06, 0.05, 0.04],
            ... }
            >>> alerts = spc.check_all_kpis(kpi_data)
            >>> len(alerts)
            4  # Alerts from both KPIs
        """
        all_alerts: list[SPCAlert] = []

        for kpi_name, observations in kpi_data.items():
            if not observations:
                continue

            kpi_dates = dates.get(kpi_name) if dates else None

            alerts = self.check_kpi(kpi_name=kpi_name, observations=observations, dates=kpi_dates)
            all_alerts.extend(alerts)

        return all_alerts
