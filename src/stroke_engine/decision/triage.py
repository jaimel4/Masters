"""
Triage engine for prehospital/mobile stroke assessment.

Evaluates simplified clinical inputs (RACE, LAMS, FAST scales)
to produce a triage recommendation including LVO probability,
urgency level, and destination guidance.

Designed to run identically in Python (server) and JavaScript (PWA).
Logic must be kept simple enough to mirror in client-side JS.

Evidence basis:
  - RACE: Perez de la Ossa et al. (2014), AUROC 0.81
  - LAMS: Nazliel et al. (2008), AUROC 0.80
  - FAST: Population-level screening, not LVO-specific
  - Kerkhoff & Daems (2024): Systematic comparison of 14 scales
"""

from datetime import datetime

from stroke_engine.core.config import get_clinical_config
from stroke_engine.core.models import (
    TriageCase,
    TriageResult,
    TriageUrgency,
)


class TriageEngine:
    """Evaluates a TriageCase and produces a TriageResult.

    The engine uses prehospital stroke scales to estimate LVO probability,
    assess urgency, and recommend a destination facility. It handles
    degraded inputs gracefully (missing scale components, missing vitals).

    Args:
        config: Clinical configuration. If None, loads default.
    """

    VERSION = "0.1.0"

    def __init__(self, config: dict | None = None) -> None:
        if config is None:
            clinical = get_clinical_config()
            self._config = clinical._config
        else:
            self._config = config

        # Load scale thresholds from config
        triage_cfg = self._config.get("triage_scales", {})
        self._race_cutoff: int = triage_cfg.get("race", {}).get("lvo_cutoff", {}).get("value", 5)
        self._lams_cutoff: int = triage_cfg.get("lams", {}).get("lvo_cutoff", {}).get("value", 4)
        self._race_prob_curve: dict[str, float] = triage_cfg.get("race", {}).get(
            "lvo_probability_curve", {"0_2": 0.05, "3_4": 0.20, "5_6": 0.55, "7_9": 0.80}
        )
        self._lams_prob_curve: dict[str, float] = triage_cfg.get("lams", {}).get(
            "lvo_probability_curve", {"0_1": 0.05, "2_3": 0.25, "4_5": 0.70}
        )
        self._fast_stroke_prob: float = triage_cfg.get("fast", {}).get(
            "stroke_probability_if_positive", 0.72
        )

        # Treatment window from main config
        tpa_cfg = self._config.get("tpa_eligibility", {})
        self._tpa_window_hours: float = tpa_cfg.get("time_window_hours", {}).get("value", 4.5)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, case: TriageCase) -> TriageResult:
        """Evaluate a triage case and produce a recommendation.

        Args:
            case: The prehospital triage case to evaluate.

        Returns:
            TriageResult with urgency, destination, and LVO assessment.
        """
        warnings: list[str] = []
        missing_data: list[str] = []

        # Age validation (stroke treatment is validated for adults ≥18)
        if case.age is not None and case.age < 18:
            warnings.append(
                f"Patient age {case.age} < 18 years — pediatric stroke requires specialized protocols"
            )

        # Glucose assessment (hypoglycemia can mimic stroke)
        if case.glucose_mmol is not None and case.glucose_mmol < 3.3:
            warnings.append(
                f"CRITICAL: Blood glucose {case.glucose_mmol} mmol/L < 3.3 — "
                "hypoglycemia can mimic stroke symptoms; treat immediately and reassess"
            )

        # Step 1: Determine best available scale and LVO probability
        scale_name, scale_score = case.best_lvo_score
        lvo_probability = self._estimate_lvo_probability(case, scale_name, scale_score)
        lvo_suspected = self._is_lvo_suspected(scale_name, scale_score)
        stroke_suspected = self._is_stroke_suspected(case)

        if scale_name == "none":
            # Note: the missing-scale condition is recorded once, in
            # _identify_missing_data() below ("Stroke assessment scale
            # (RACE, LAMS, or FAST)"). Do not also append it here — doing
            # so double-counted the same gap and over-penalised confidence
            # by an extra 0.03 (mirrors the JS engine's behaviour, which
            # only warns here and leaves missing_data tracking to
            # identifyMissingData()).
            warnings.append("No prehospital scale data — clinical judgement required")

        # Step 2: Determine scale cutoff used
        scale_cutoff = self._get_scale_cutoff(scale_name)

        # Step 3: Time assessment
        time_since_onset = self._calculate_time_since_onset(case)
        within_window = self._is_within_treatment_window(time_since_onset)

        if case.onset_unknown or case.wake_up_stroke:
            warnings.append("Onset time unknown — advanced imaging needed to determine eligibility")
        if time_since_onset is not None and time_since_onset > self._tpa_window_hours * 60:
            warnings.append(
                f"Patient may be outside standard thrombolysis window "
                f"({time_since_onset:.0f} min since onset, window is {self._tpa_window_hours * 60:.0f} min)"
            )

        # Step 4: Collect missing data warnings
        missing_data.extend(self._identify_missing_data(case))

        # Step 5: Determine urgency and destination
        urgency = self._determine_urgency(
            stroke_suspected=stroke_suspected,
            lvo_suspected=lvo_suspected,
            within_window=within_window,
            time_since_onset=time_since_onset,
        )
        destination = self._recommend_destination(
            lvo_suspected=lvo_suspected,
            stroke_suspected=stroke_suspected,
            urgency=urgency,
            transfer_minutes=case.estimated_transfer_minutes,
        )
        transfer_recommended = urgency in (TriageUrgency.EMERGENT, TriageUrgency.URGENT)

        # Step 6: Thrombolytic recommendation (if within window at spoke)
        thrombolytic_rec = self._thrombolytic_recommendation(
            stroke_suspected=stroke_suspected,
            within_window=within_window,
            on_blood_thinners=case.on_blood_thinners,
        )

        # Step 7: Generate immediate actions
        actions = self._generate_immediate_actions(
            stroke_suspected=stroke_suspected,
            lvo_suspected=lvo_suspected,
            urgency=urgency,
            sbp=case.sbp_mmhg,
        )

        # Step 8: Pre-notification message
        pre_notify = self._generate_pre_notification(
            case=case,
            lvo_suspected=lvo_suspected,
            scale_name=scale_name,
            scale_score=scale_score,
            time_since_onset=time_since_onset,
        )

        # Step 9: Calculate confidence
        confidence, confidence_level = self._calculate_confidence(
            case=case,
            scale_name=scale_name,
            scale_score=scale_score,
            missing_data=missing_data,
        )

        return TriageResult(
            case_id=case.case_id,
            stroke_suspected=stroke_suspected,
            lvo_suspected=lvo_suspected,
            lvo_probability=lvo_probability,
            urgency=urgency,
            recommended_destination=destination,
            transfer_recommended=transfer_recommended,
            thrombolytic_recommendation=thrombolytic_rec,
            scale_used=scale_name,
            scale_score=scale_score,
            scale_cutoff=scale_cutoff,
            within_treatment_window=within_window,
            time_since_onset_minutes=(
                int(time_since_onset) if time_since_onset is not None else None
            ),
            confidence=confidence,
            confidence_level=confidence_level,
            warnings=warnings,
            missing_data=missing_data,
            immediate_actions=actions,
            pre_notification=pre_notify,
            engine_version=self.VERSION,
        )

    # ------------------------------------------------------------------
    # LVO Probability Estimation
    # ------------------------------------------------------------------

    def _estimate_lvo_probability(
        self, case: TriageCase, scale_name: str, scale_score: int | None
    ) -> float:
        """Estimate LVO probability from the best available scale score.

        Uses empirical probability curves derived from validation studies.

        Args:
            case: The triage case.
            scale_name: Name of the primary scale used.
            scale_score: Score from that scale.

        Returns:
            Estimated probability of LVO (0.0 to 1.0).
        """
        if scale_name == "race" and scale_score is not None:
            return self._race_score_to_probability(scale_score)
        elif scale_name == "lams" and scale_score is not None:
            return self._lams_score_to_probability(scale_score)
        elif scale_name == "fast":
            # FAST is binary — if positive, assign moderate stroke probability
            # but low LVO specificity
            return 0.15  # FAST-positive has low LVO discrimination
        else:
            return 0.0

    def _race_score_to_probability(self, score: int) -> float:
        """Map RACE score to estimated LVO probability.

        Based on Perez de la Ossa et al. (2014) validation data.
        """
        if score <= 2:
            return float(self._race_prob_curve.get("0_2", 0.05))
        elif score <= 4:
            return float(self._race_prob_curve.get("3_4", 0.20))
        elif score <= 6:
            return float(self._race_prob_curve.get("5_6", 0.55))
        else:
            return float(self._race_prob_curve.get("7_9", 0.80))

    def _lams_score_to_probability(self, score: int) -> float:
        """Map LAMS score to estimated LVO probability.

        Based on Nazliel et al. (2008) and Gheshlaghi et al. (2023).
        """
        if score <= 1:
            return float(self._lams_prob_curve.get("0_1", 0.05))
        elif score <= 3:
            return float(self._lams_prob_curve.get("2_3", 0.25))
        else:
            return float(self._lams_prob_curve.get("4_5", 0.70))

    # ------------------------------------------------------------------
    # Clinical Assessment Helpers
    # ------------------------------------------------------------------

    def _is_lvo_suspected(self, scale_name: str, scale_score: int | None) -> bool:
        """Determine if LVO is suspected based on scale scores.

        RACE >= 5 or LAMS >= 4 triggers LVO suspicion.
        FAST alone cannot determine LVO.
        """
        if scale_name == "race" and scale_score is not None:
            return scale_score >= self._race_cutoff
        elif scale_name == "lams" and scale_score is not None:
            return scale_score >= self._lams_cutoff
        return False

    def _is_stroke_suspected(self, case: TriageCase) -> bool:
        """Determine if stroke is suspected from any available data."""
        # FAST positive = stroke suspected
        if case.fast and case.fast.positive:
            return True
        # Any positive LVO scale also means stroke
        if case.race and case.race.total_score is not None and case.race.total_score >= 1:
            return True
        if case.lams and case.lams.total_score is not None and case.lams.total_score >= 1:
            return True
        # Even partial scores suggest concern
        if case.race and case.race.partial_score >= 2:
            return True
        return bool(
            case.lams
            and case.lams.components_assessed > 0
            and (
                case.lams.facial_droop == 1
                or (case.lams.arm_drift is not None and case.lams.arm_drift >= 1)
            )
        )

    def _calculate_time_since_onset(self, case: TriageCase) -> float | None:
        """Calculate minutes since symptom onset. Returns None if unknown."""
        ref_time = case.symptom_onset or case.last_known_well
        if ref_time is None:
            return None
        # ref_time may be timezone-aware (e.g. a JSON payload with a "Z"
        # suffix, as sent by the PWA's JS Date.toISOString() during
        # background sync) or naive (e.g. datetime.now() in tests/direct
        # Python callers). Match `now`'s awareness to ref_time's to avoid
        # "can't subtract offset-naive and offset-aware datetimes".
        now = datetime.now(ref_time.tzinfo) if ref_time.tzinfo is not None else datetime.now()
        delta = now - ref_time
        return delta.total_seconds() / 60

    def _is_within_treatment_window(self, time_since_onset: float | None) -> bool | None:
        """Check if patient is within thrombolysis window."""
        if time_since_onset is None:
            return None
        return time_since_onset <= self._tpa_window_hours * 60

    def _get_scale_cutoff(self, scale_name: str) -> int | None:
        """Return the LVO cutoff for the given scale."""
        if scale_name == "race":
            return self._race_cutoff
        elif scale_name == "lams":
            return self._lams_cutoff
        return None

    # ------------------------------------------------------------------
    # Urgency and Destination
    # ------------------------------------------------------------------

    def _determine_urgency(
        self,
        stroke_suspected: bool,
        lvo_suspected: bool,
        within_window: bool | None,
        time_since_onset: float | None,
    ) -> TriageUrgency:
        """Determine triage urgency level.

        Emergent: LVO suspected + within treatment window.
        Urgent: Stroke suspected + within window, OR LVO suspected + window unknown.
        Routine: Stroke suspected but outside window.
        Observe: No stroke suspected.
        """
        if not stroke_suspected:
            return TriageUrgency.OBSERVE

        if lvo_suspected:
            if within_window is True or within_window is None:
                return TriageUrgency.EMERGENT
            # LVO but outside window — still urgent (extended window possible)
            if time_since_onset is not None and time_since_onset <= 24 * 60:
                return TriageUrgency.URGENT
            return TriageUrgency.ROUTINE

        # Stroke suspected but not LVO
        if within_window is True:
            return TriageUrgency.URGENT
        if within_window is None:
            return TriageUrgency.URGENT
        return TriageUrgency.ROUTINE

    def _recommend_destination(
        self,
        lvo_suspected: bool,
        stroke_suspected: bool,
        urgency: TriageUrgency,
        transfer_minutes: int | None,
    ) -> str:
        """Recommend destination facility type.

        If LVO suspected and EVT centre reachable, direct there.
        Otherwise, nearest stroke centre for thrombolysis.
        """
        if not stroke_suspected:
            return "Current facility — observe and reassess"

        if lvo_suspected and urgency == TriageUrgency.EMERGENT:
            if transfer_minutes is not None and transfer_minutes <= 180:
                return "EVT-capable centre (direct transport)"
            elif transfer_minutes is not None and transfer_minutes > 180:
                return "Nearest stroke centre for thrombolysis (EVT centre too distant)"
            else:
                return "EVT-capable centre if reachable; otherwise nearest stroke centre"

        if urgency == TriageUrgency.URGENT:
            return "Nearest stroke centre with CT and thrombolysis capability"

        return "Nearest hospital with CT capability"

    # ------------------------------------------------------------------
    # Treatment Guidance
    # ------------------------------------------------------------------

    def _thrombolytic_recommendation(
        self,
        stroke_suspected: bool,
        within_window: bool | None,
        on_blood_thinners: bool | None,
    ) -> str | None:
        """Generate thrombolytic recommendation if applicable.

        Tenecteplase preferred in resource-constrained / drip-and-ship settings
        (AHA/ASA 2026; single IV bolus vs 60-min alteplase infusion).
        """
        if not stroke_suspected:
            return None
        if within_window is not True:
            return None
        if on_blood_thinners is True:
            return "Thrombolysis may be contraindicated — check anticoagulation status at receiving facility"
        return "Consider tenecteplase 0.25 mg/kg IV bolus (AHA/ASA 2026) at receiving facility"

    def _generate_immediate_actions(
        self,
        stroke_suspected: bool,
        lvo_suspected: bool,
        urgency: TriageUrgency,
        sbp: int | None,
    ) -> list[str]:
        """Generate list of immediate clinical actions."""
        actions: list[str] = []

        if not stroke_suspected:
            actions.append("Monitor vital signs and neurological status")
            actions.append("Reassess in 15 minutes if symptoms persist")
            return actions

        actions.append("Maintain NPO (nil per os)")
        actions.append("Establish IV access if possible")
        actions.append("Record vital signs (BP, HR, SpO2)")
        actions.append("Record exact symptom onset time or last known well time")

        if sbp is not None and sbp > 220:
            actions.append("CRITICAL: SBP > 220 mmHg — urgent BP management needed")
        elif sbp is not None and sbp > 185:
            actions.append(
                "CAUTION: SBP > 185 mmHg — BP reduction may be needed before thrombolysis"
            )

        if lvo_suspected:
            actions.append("Pre-notify receiving facility: suspected LVO stroke")

        if urgency == TriageUrgency.EMERGENT:
            actions.append("EMERGENT: Minimise scene time — rapid transport")

        actions.append("Position head of bed at 30 degrees if available")
        actions.append("Do NOT give aspirin or other antiplatelet agents")

        return actions

    def _generate_pre_notification(
        self,
        case: TriageCase,
        lvo_suspected: bool,
        scale_name: str,
        scale_score: int | None,
        time_since_onset: float | None,
    ) -> str | None:
        """Generate a structured SBAR pre-notification message for the receiving hospital.

        SBAR format:
          - Situation: What is happening (stroke alert, LVO suspected)
          - Background: Patient demographics, onset time, scale scores
          - Assessment: Clinical findings (BP, anticoagulation)
          - Recommendation: Destination and ETA
        """
        if not self._is_stroke_suspected(case):
            return None

        # SITUATION
        if lvo_suspected:
            situation = "STROKE ALERT - SUSPECTED LVO"
        else:
            situation = "STROKE ALERT - SUSPECTED STROKE"

        # BACKGROUND
        background_parts = []
        if case.age:
            background_parts.append(f"{case.age}yo {case.sex}")

        if scale_name != "none" and scale_score is not None:
            background_parts.append(f"{scale_name.upper()}={scale_score}")

        if time_since_onset is not None:
            hours = int(time_since_onset // 60)
            mins = int(time_since_onset % 60)
            background_parts.append(f"onset {hours}h{mins:02d}m ago")
        elif case.onset_unknown:
            background_parts.append("onset UNKNOWN")

        background = ", ".join(background_parts) if background_parts else "limited history"

        # ASSESSMENT
        assessment_parts = []
        if case.sbp_mmhg:
            assessment_parts.append(f"BP {case.sbp_mmhg}/{case.dbp_mmhg or '?'}")
        if case.on_blood_thinners:
            assessment_parts.append("on anticoagulation")
        if case.glucose_mmol and case.glucose_mmol < 3.3:
            assessment_parts.append(f"hypoglycemic ({case.glucose_mmol} mmol/L)")

        assessment = "; ".join(assessment_parts) if assessment_parts else "vitals pending"

        # RECOMMENDATION
        if case.estimated_transfer_minutes:
            recommendation = f"ETA {case.estimated_transfer_minutes} min"
        else:
            recommendation = "ETA unknown"

        # Combine into SBAR format
        return f"{situation} | {background} | {assessment} | {recommendation}"

    # ------------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------------

    def _calculate_confidence(
        self,
        case: TriageCase,
        scale_name: str,
        scale_score: int | None,
        missing_data: list[str],
    ) -> tuple[float, str]:
        """Calculate triage confidence based on data completeness and scale quality.

        Returns (confidence_float, confidence_level_str).
        """
        confidence = 0.80  # Base confidence

        # Penalise for missing scale data
        if scale_name == "none":
            confidence -= 0.40
        elif scale_name == "fast":
            confidence -= 0.15  # FAST is less informative than RACE/LAMS
        elif scale_name == "race" and case.race:
            if case.race.total_score is None:
                confidence -= 0.10  # Partial RACE
        elif scale_name == "lams" and case.lams and case.lams.total_score is None:
            confidence -= 0.10

        # Penalise for missing data
        confidence -= 0.03 * len(missing_data)

        # Penalise for unknown onset (less certain about window)
        if case.onset_unknown or case.wake_up_stroke:
            confidence -= 0.10

        # Boost if multiple scales agree
        scales_completed = sum(
            [
                case.race is not None and case.race.total_score is not None,
                case.lams is not None and case.lams.total_score is not None,
                case.fast is not None and case.fast.components_assessed >= 2,
            ]
        )
        if scales_completed >= 2:
            confidence += 0.05

        confidence = max(0.1, min(1.0, confidence))

        if confidence >= 0.7:
            level = "high"
        elif confidence >= 0.4:
            level = "medium"
        else:
            level = "low"

        return round(confidence, 2), level

    # ------------------------------------------------------------------
    # Missing Data Identification
    # ------------------------------------------------------------------

    def _identify_missing_data(self, case: TriageCase) -> list[str]:
        """Identify critical missing data points."""
        missing: list[str] = []

        if case.age is None:
            missing.append("Patient age")
        if case.sbp_mmhg is None:
            missing.append("Blood pressure")
        if case.symptom_onset is None and case.last_known_well is None and not case.onset_unknown:
            missing.append("Symptom onset time")
        if case.on_blood_thinners is None:
            missing.append("Anticoagulation status")
        if not case.has_any_scale:
            missing.append("Stroke assessment scale (RACE, LAMS, or FAST)")

        return missing


def evaluate_triage(case: TriageCase) -> TriageResult:
    """Module-level convenience function for triage evaluation.

    Args:
        case: The prehospital triage case to evaluate.

    Returns:
        TriageResult with recommendation and supporting data.
    """
    engine = TriageEngine()
    return engine.evaluate(case)
