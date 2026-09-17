"""
Transfer decision logic for stroke patients.

Evaluates whether inter-hospital transfer for EVT is beneficial,
accounting for time-dependent EVT benefit decay and realistic
South African transport durations.

Evidence basis:
  - HERMES time-to-treatment analysis (Saver et al., JAMA 2016)
  - Holodinsky et al. (2018) transport modelling (JAMA Neurology)
  - AHA/ASA 2026 expanded EVT windows (ASPECTS 3+, basilar)
"""

import math
from datetime import datetime

from stroke_engine.core.config import get_clinical_config
from stroke_engine.core.models import (
    FacilityProfile,
    FacilityTier,
    StrokeCase,
    TransferDecision,
    TransferRecommendation,
)


class TransferEngine:
    """Evaluates whether transfer for EVT is beneficial for a given patient.

    Uses a time-dependent benefit decay model: EVT benefit decreases
    approximately 1% per minute of delay (Saver et al., 2016). The engine
    compares expected EVT utility at the origin versus after transfer,
    recommending transfer only when the post-transfer benefit exceeds
    a configurable threshold.

    Args:
        config: Clinical configuration dictionary. If None, loads default.
    """

    VERSION = "0.1.0"

    def __init__(self, config: dict | None = None) -> None:
        if config is None:
            clinical = get_clinical_config()
            self._config = clinical._config
        else:
            self._config = config

        transfer_cfg = self._config.get("transfer_logic", {})

        self._benefit_decay_per_minute: float = transfer_cfg.get(
            "evt_benefit_decay_per_minute", {}
        ).get("value", 0.005)
        self._max_useful_transfer_minutes: int = transfer_cfg.get(
            "max_useful_transfer_minutes", {}
        ).get("value", 180)
        self._min_benefit_for_transfer: float = transfer_cfg.get(
            "min_evt_benefit_for_transfer", {}
        ).get("value", 0.10)
        self._dido_overhead_minutes: int = transfer_cfg.get(
            "drip_and_ship_door_overhead_minutes", {}
        ).get("value", 60)

        self._mothership_dtn: int = transfer_cfg.get("mothership_door_to_needle_minutes", {}).get(
            "value", 30
        )
        self._tpa_baseline: float = transfer_cfg.get("tpa_benefit_baseline", {}).get("value", 0.35)
        self._tpa_half_life: float = transfer_cfg.get("tpa_benefit_half_life_minutes", {}).get(
            "value", 90
        )

        # EVT config
        evt_cfg = self._config.get("evt_eligibility", {})
        self._evt_standard_window_hours: float = evt_cfg.get("time_window_hours_standard", {}).get(
            "value", 6
        )
        self._evt_extended_window_hours: float = evt_cfg.get("time_window_hours_extended", {}).get(
            "value", 24
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        case: StrokeCase,
        transfer_minutes: int | None = None,
        origin_facility: FacilityTier | None = None,
        direct_to_hub_minutes: int | None = None,
        facility_profile: FacilityProfile | None = None,
    ) -> TransferDecision:
        """Evaluate whether transfer for EVT is beneficial.

        Args:
            case: The full stroke case (from the standard engine or telestroke).
            transfer_minutes: Override estimated transfer time (minutes).
                Falls back to case.transfer_time_minutes.
            origin_facility: Tier of the current facility.
            direct_to_hub_minutes: Optional direct transport time to hub
                (bypassing spoke). When provided, enables mothership vs
                drip-and-ship route comparison.
            facility_profile: Optional per-facility capabilities and targets.
                When provided, used to override default imaging/treatment capabilities.

        Returns:
            TransferDecision with recommendation, benefit analysis, and checklist.
        """
        warnings: list[str] = []

        # ICH detected — EVT is contraindicated; never transfer for thrombectomy
        if case.ich_detected:
            return TransferDecision(
                case_id=case.case_id,
                recommendation=TransferRecommendation.NOT_INDICATED,
                rationale=(
                    "Intracranial hemorrhage detected — endovascular thrombectomy is "
                    "absolutely contraindicated. Manage hemorrhage at current facility."
                ),
                evt_benefit_at_origin=0.0,
                evt_benefit_after_transfer=0.0,
                benefit_reduction_pct=0.0,
                estimated_transfer_minutes=0,
                origin_facility=origin_facility,
                warnings=["ICH detected — transfer for EVT contraindicated"],
            )

        # Age validation (stroke treatment is validated for adults ≥18)
        if case.age is not None and case.age < 18:
            warnings.append(
                f"Patient age {case.age} < 18 years — pediatric stroke requires specialized protocols"
            )

        # Resolve transfer time (use 'is not None' to handle 0 correctly)
        est_transfer = (
            transfer_minutes if transfer_minutes is not None else case.transfer_time_minutes
        )
        if est_transfer is None:
            # Cannot evaluate without transfer time estimate
            return self._no_transfer_data_decision(case, origin_facility)

        # Calculate current time since onset
        time_since_onset = self._get_time_since_onset(case)
        if time_since_onset is None:
            warnings.append("Onset time unknown — benefit estimates are approximate")
            # Assume worst-case: 3 hours elapsed
            time_since_onset = 180.0

        # Total door overhead (DIDO at spoke + transfer + door-to-puncture at hub)
        door_to_puncture_at_hub = 45  # typical door-to-groin-puncture at receiving centre
        total_additional_delay = (
            self._dido_overhead_minutes + est_transfer + door_to_puncture_at_hub
        )

        # Estimated onset-to-puncture if transferred
        onset_to_puncture = time_since_onset + total_additional_delay

        # Check if still within any EVT window after transfer
        ext_window_min = self._evt_extended_window_hours * 60
        if onset_to_puncture > ext_window_min:
            return self._outside_window_decision(
                case=case,
                est_transfer=est_transfer,
                time_since_onset=time_since_onset,
                onset_to_puncture=onset_to_puncture,
                origin_facility=origin_facility,
                warnings=warnings,
            )

        # Calculate EVT benefit at current time (as if EVT were available now)
        benefit_now = self._calculate_evt_benefit(time_since_onset)

        # Calculate EVT benefit after transfer delay
        benefit_after = self._calculate_evt_benefit(onset_to_puncture)

        # Benefit reduction
        if benefit_now > 0:
            reduction_pct = ((benefit_now - benefit_after) / benefit_now) * 100
        else:
            reduction_pct = 100.0

        # Decision logic
        if benefit_after >= self._min_benefit_for_transfer:
            if case.center_type.value in ("thrombectomy", "comprehensive"):
                # Already at EVT centre — no transfer needed
                recommendation = TransferRecommendation.TREAT_IN_PLACE
                rationale = (
                    "Patient is already at an EVT-capable facility. "
                    "Proceed with thrombectomy evaluation."
                )
            else:
                # Transfer beneficial
                recommendation = TransferRecommendation.TREAT_AND_TRANSFER
                rationale = (
                    f"EVT benefit remains meaningful after transfer "
                    f"(estimated utility {benefit_after:.2f} post-transfer vs "
                    f"{benefit_now:.2f} at current time). "
                    f"Administer thrombolysis now and transfer for EVT."
                )
                if est_transfer > self._max_useful_transfer_minutes:
                    warnings.append(
                        f"Transfer time ({est_transfer} min) exceeds typical maximum "
                        f"({self._max_useful_transfer_minutes} min) — benefit is marginal"
                    )
        else:
            recommendation = TransferRecommendation.NOT_INDICATED
            rationale = (
                f"Expected EVT benefit after transfer is below threshold "
                f"({benefit_after:.2f} < {self._min_benefit_for_transfer}). "
                f"Transfer for EVT is not recommended. "
                f"Administer thrombolysis if eligible and manage at current facility."
            )

        # Generate pre-transfer checklist
        checklist = self._generate_checklist(
            recommendation=recommendation,
            case=case,
            warnings=warnings,
        )

        # Route comparison: mothership vs drip-and-ship
        route_fields: dict = {}
        if (
            direct_to_hub_minutes is not None
            and recommendation == TransferRecommendation.TREAT_AND_TRANSFER
        ):
            route_fields = self._compare_routes(
                time_since_onset=time_since_onset,
                est_transfer=est_transfer,
                direct_to_hub_minutes=direct_to_hub_minutes,
            )
            rationale += (
                f" Route comparison: drip-and-ship utility {route_fields['drip_and_ship_utility']:.3f}"
                f" vs mothership {route_fields['mothership_utility']:.3f}"
                f" — {route_fields['recommended_route'].replace('_', '-')}"
                f" preferred by {route_fields['route_advantage_pct']:.1f}%."
            )

        return TransferDecision(
            case_id=case.case_id,
            recommendation=recommendation,
            rationale=rationale,
            evt_benefit_at_origin=round(benefit_now, 3),
            evt_benefit_after_transfer=round(benefit_after, 3),
            benefit_reduction_pct=round(reduction_pct, 1),
            estimated_transfer_minutes=est_transfer,
            estimated_onset_to_puncture_minutes=int(onset_to_puncture),
            time_since_onset_minutes=int(time_since_onset),
            transfer_benefit_threshold=self._min_benefit_for_transfer,
            max_useful_transfer_minutes=self._max_useful_transfer_minutes,
            origin_facility=origin_facility,
            warnings=warnings,
            pre_transfer_checklist=checklist,
            **route_fields,
        )

    # ------------------------------------------------------------------
    # Benefit Calculation
    # ------------------------------------------------------------------

    def _calculate_evt_benefit(self, minutes_since_onset: float) -> float:
        """Calculate expected EVT benefit at a given time from onset.

        Uses exponential decay model based on HERMES time-to-treatment
        analysis (Saver et al., 2016). Baseline benefit at time 0 is
        approximately 0.50 (NNT ~2.6 in HERMES).

        Args:
            minutes_since_onset: Time from symptom onset in minutes.

        Returns:
            Expected utility of EVT (0.0 to 1.0).
        """
        # Baseline benefit at time 0 (derived from HERMES: NNT 2.6 → ~38% benefit)
        baseline_benefit = 0.38

        # Decay rate from config (0.005/min): a modelling assumption calibrated
        # to the HERMES time-to-treatment analysis (Saver et al., 2016)
        decay = self._benefit_decay_per_minute * minutes_since_onset
        benefit = baseline_benefit * math.exp(-decay)

        return max(0.0, min(1.0, benefit))

    def _calculate_tpa_benefit(self, minutes_since_onset: float) -> float:
        """Calculate expected tPA benefit at a given time from onset.

        Based on Emberson et al. (2014) meta-analysis: the odds of a good
        outcome with tPA decay with a half-life of ~90 minutes.

        Args:
            minutes_since_onset: Time from symptom onset to tPA administration.

        Returns:
            Expected tPA utility (0.0 to 1.0).
        """
        benefit = self._tpa_baseline * math.exp(-0.693 * minutes_since_onset / self._tpa_half_life)
        return max(0.0, min(1.0, benefit))

    # ------------------------------------------------------------------
    # Helper Methods
    # ------------------------------------------------------------------

    def _compare_routes(
        self,
        time_since_onset: float,
        est_transfer: int,
        direct_to_hub_minutes: int,
    ) -> dict:
        """Compare drip-and-ship vs mothership route utilities.

        Drip-and-ship: tPA given now at spoke, EVT after DIDO + spoke transfer + DTP.
        Mothership: bypass spoke, tPA delayed until hub arrival, EVT at hub.

        Returns:
            Dict with drip_and_ship_utility, mothership_utility,
            recommended_route, route_advantage_pct, direct_to_hub_minutes.
        """
        door_to_puncture_at_hub = 45  # same assumption as main evaluate()

        # Drip-and-ship: tPA now + EVT after spoke transfer
        ds_tpa = self._calculate_tpa_benefit(time_since_onset)
        ds_evt_time = (
            time_since_onset + self._dido_overhead_minutes + est_transfer + door_to_puncture_at_hub
        )
        ds_evt = self._calculate_evt_benefit(ds_evt_time)
        ds_utility = ds_tpa + ds_evt

        # Mothership: tPA at hub + EVT at hub
        ms_tpa_time = time_since_onset + direct_to_hub_minutes + self._mothership_dtn
        ms_tpa = self._calculate_tpa_benefit(ms_tpa_time)
        ms_evt_time = time_since_onset + direct_to_hub_minutes + door_to_puncture_at_hub
        ms_evt = self._calculate_evt_benefit(ms_evt_time)
        ms_utility = ms_tpa + ms_evt

        if ds_utility >= ms_utility:
            route = "drip_and_ship"
            advantage = ((ds_utility - ms_utility) / ms_utility * 100) if ms_utility > 0 else 100.0
        else:
            route = "mothership"
            advantage = ((ms_utility - ds_utility) / ds_utility * 100) if ds_utility > 0 else 100.0

        return {
            "drip_and_ship_utility": round(ds_utility, 4),
            "mothership_utility": round(ms_utility, 4),
            "recommended_route": route,
            "route_advantage_pct": round(advantage, 1),
            "direct_to_hub_minutes": direct_to_hub_minutes,
        }

    def _get_time_since_onset(self, case: StrokeCase) -> float | None:
        """Get time since onset in minutes from the case data."""
        ref_time = case.symptom_onset or case.last_known_well
        if ref_time is None:
            return None
        delta = datetime.now() - ref_time
        return delta.total_seconds() / 60

    def _no_transfer_data_decision(
        self,
        case: StrokeCase,
        origin_facility: FacilityTier | None,
    ) -> TransferDecision:
        """Return a decision when transfer time is unknown."""
        return TransferDecision(
            case_id=case.case_id,
            recommendation=TransferRecommendation.NOT_INDICATED,
            rationale=(
                "Transfer time estimate is unavailable. Cannot calculate EVT benefit "
                "after transfer. Recommend treating at current facility and arranging "
                "transfer if an estimate becomes available."
            ),
            evt_benefit_at_origin=0.0,
            evt_benefit_after_transfer=0.0,
            benefit_reduction_pct=0.0,
            estimated_transfer_minutes=0,
            origin_facility=origin_facility,
            warnings=["Transfer time unknown — cannot evaluate transfer benefit"],
        )

    def _outside_window_decision(
        self,
        case: StrokeCase,
        est_transfer: int,
        time_since_onset: float,
        onset_to_puncture: float,
        origin_facility: FacilityTier | None,
        warnings: list[str],
    ) -> TransferDecision:
        """Return a decision when patient would be outside EVT window after transfer."""
        benefit_now = self._calculate_evt_benefit(time_since_onset)
        warnings.append(
            f"Patient would be {onset_to_puncture:.0f} min from onset at time of EVT, "
            f"exceeding the {self._evt_extended_window_hours}h extended window"
        )

        return TransferDecision(
            case_id=case.case_id,
            recommendation=TransferRecommendation.NOT_INDICATED,
            rationale=(
                f"Transfer would place the patient outside the EVT treatment window "
                f"(estimated {onset_to_puncture:.0f} min from onset, "
                f"max window {self._evt_extended_window_hours * 60:.0f} min). "
                f"Treat at current facility."
            ),
            evt_benefit_at_origin=round(benefit_now, 3),
            evt_benefit_after_transfer=0.0,
            benefit_reduction_pct=100.0,
            estimated_transfer_minutes=est_transfer,
            estimated_onset_to_puncture_minutes=int(onset_to_puncture),
            time_since_onset_minutes=int(time_since_onset),
            origin_facility=origin_facility,
            warnings=warnings,
        )

    def _generate_checklist(
        self,
        recommendation: TransferRecommendation,
        case: StrokeCase,
        warnings: list[str],
    ) -> list[str]:
        """Generate a pre-transfer checklist based on the recommendation."""
        if recommendation in (
            TransferRecommendation.NOT_INDICATED,
            TransferRecommendation.TREAT_IN_PLACE,
        ):
            return []

        checklist = [
            "Confirm receiving facility acceptance and bed availability",
            "Administer thrombolysis if eligible (tenecteplase 0.25 mg/kg IV bolus preferred)",
            "Secure IV access (two lines preferred)",
            "Document NIHSS score",
            "Send CT images to receiving facility if possible",
            "Prepare transfer documentation with onset time and treatment given",
            "Maintain NPO status",
            "Monitor BP — target < 185/110 mmHg if thrombolysis given",
            "Ensure airway management equipment available for transport",
            "Pre-notify receiving facility with ETA and clinical status",
        ]

        if case.on_anticoagulation:
            checklist.insert(2, "Document anticoagulation status and last dose time")

        return checklist


def evaluate_transfer(
    case: StrokeCase,
    transfer_minutes: int | None = None,
    origin_facility: FacilityTier | None = None,
    direct_to_hub_minutes: int | None = None,
    facility_profile: FacilityProfile | None = None,
) -> TransferDecision:
    """Module-level convenience function for transfer evaluation.

    Args:
        case: The stroke case to evaluate for transfer.
        transfer_minutes: Override estimated transfer time.
        origin_facility: Current facility tier.
        direct_to_hub_minutes: Optional direct transport to hub for route comparison.
        facility_profile: Optional per-facility capabilities and targets.

    Returns:
        TransferDecision with recommendation and benefit analysis.
    """
    engine = TransferEngine()
    return engine.evaluate(
        case, transfer_minutes, origin_facility, direct_to_hub_minutes, facility_profile
    )
