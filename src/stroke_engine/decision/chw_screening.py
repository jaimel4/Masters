"""
Community Health Worker (CHW) stroke screening engine.

Simplified screening tool for lay health workers in South African
ward-based outreach teams (WBOTs). Uses 3-item FAST assessment,
critical vitals, and mimic detection to produce a four-tier referral
recommendation with plain-language instructions.

Referral tiers:
  IMMEDIATE — FAST+ within 6h, BP stable → call ambulance
  URGENT    — FAST+ 6-24h OR hypertensive crisis → same-day facility visit
  ROUTINE   — Recurrent TIA-like episodes → refer this week
  SAFETY_NET — Uncertain/incomplete → refer within 48h

Clinical basis:
  - Harbison et al. (2003): FAST sensitivity 0.79 for stroke detection
  - Brandler et al. (2015): Prehospital stroke scale validation
  - Schneider et al. (2018): SA community health worker programme
  - SA DoH (2018): WBOT guidelines for community screening

NOT for clinical use — research and education only.
"""

from __future__ import annotations

import logging
from datetime import datetime
from uuid import uuid4

from stroke_engine.core.models import (
    CHWMimicFlag,
    CHWReferralTier,
    CHWScreeningCase,
    CHWScreeningResult,
)

logger = logging.getLogger(__name__)


class CHWScreeningEngine:
    """Evaluates a CHWScreeningCase and produces a CHWScreeningResult.

    Designed for use by community health workers with limited clinical
    training. All outputs use plain language. The engine enforces consent
    checks and flags common stroke mimics before referral classification.

    Args:
        config: Optional configuration dict for threshold overrides.
    """

    VERSION = "0.1.0"

    # Thresholds (evidence-based defaults)
    HYPO_GLUCOSE_THRESHOLD = 3.0  # mmol/L — stroke mimic
    HYPER_GLUCOSE_THRESHOLD = 11.1  # mmol/L — poor prognosis marker
    TREATMENT_WINDOW_HOURS = 6.0  # tPA window
    EXTENDED_WINDOW_HOURS = 24.0  # EVT window
    BP_CRISIS_SBP = 180  # mmHg
    BP_CRISIS_DBP = 110  # mmHg
    BP_ELEVATED_SBP = 140  # mmHg
    BP_ELEVATED_DBP = 90  # mmHg
    TIA_RECURRENCE_THRESHOLD = 2  # episodes → ROUTINE referral

    def __init__(self, config: dict | None = None) -> None:
        if config is not None:
            chw_cfg = config.get("chw_screening", {})
            self.HYPO_GLUCOSE_THRESHOLD = chw_cfg.get(
                "hypo_glucose_mmol", self.HYPO_GLUCOSE_THRESHOLD
            )
            self.HYPER_GLUCOSE_THRESHOLD = chw_cfg.get(
                "hyper_glucose_mmol", self.HYPER_GLUCOSE_THRESHOLD
            )
            self.TIA_RECURRENCE_THRESHOLD = chw_cfg.get(
                "tia_recurrence_threshold", self.TIA_RECURRENCE_THRESHOLD
            )

    def evaluate(self, case: CHWScreeningCase) -> CHWScreeningResult:
        """Run CHW screening assessment and return referral recommendation."""
        warnings: list[str] = []

        # Consent check
        if not case.patient_consent_given:
            warnings.append(
                "Patient consent not recorded — screening completed but "
                "referral documentation may be incomplete"
            )

        # FAST result
        fast_positive = case.fast.positive
        components_assessed = case.fast.components_assessed

        if components_assessed < 3:
            warnings.append(
                f"Only {components_assessed}/3 FAST components assessed — "
                "incomplete assessment reduces sensitivity"
            )

        # Mimic screening
        mimic_flags = self._screen_mimics(case)
        mimic_suspected = any(f.detected for f in mimic_flags)

        # BP classification
        bp_category = self._classify_bp(case)

        # Glucose classification
        glucose_category = self._classify_glucose(case)

        # Determine referral tier
        referral_tier = self._determine_tier(case, fast_positive, mimic_suspected, warnings)

        # Generate instructions
        action, time_frame, facility_instruction = self._generate_instructions(
            referral_tier, case, fast_positive, mimic_suspected
        )

        # Build handover summary for receiving facility
        handover = self._build_handover(case, fast_positive, mimic_flags, bp_category)

        return CHWScreeningResult(
            screening_id=uuid4(),
            case_id=case.case_id,
            timestamp=datetime.now(),
            referral_tier=referral_tier,
            fast_positive=fast_positive,
            fast_components_assessed=components_assessed,
            action_required=action,
            time_frame=time_frame,
            facility_instruction=facility_instruction,
            mimic_flags=mimic_flags,
            mimic_suspected=mimic_suspected,
            bp_category=bp_category,
            glucose_category=glucose_category,
            handover_summary=handover,
            consent_recorded=case.patient_consent_given,
            warnings=warnings,
            engine_version=self.VERSION,
        )

    # ------------------------------------------------------------------
    # Mimic Detection
    # ------------------------------------------------------------------

    def _screen_mimics(self, case: CHWScreeningCase) -> list[CHWMimicFlag]:
        """Screen for common stroke mimics a CHW can identify.

        Sources:
          - Liberman et al. (2019): stroke mimic frequency in ED
          - Hand et al. (2006): FAST and stroke mimics
        """
        flags: list[CHWMimicFlag] = []

        # Hypoglycaemia — most important mimic to catch
        if case.blood_glucose_mmol is not None:
            is_hypo = case.blood_glucose_mmol < self.HYPO_GLUCOSE_THRESHOLD
            flags.append(
                CHWMimicFlag(
                    condition="Hypoglycaemia",
                    detected=is_hypo,
                    detail=(
                        f"Glucose {case.blood_glucose_mmol:.1f} mmol/L "
                        f"(< {self.HYPO_GLUCOSE_THRESHOLD} mmol/L) — "
                        "give oral glucose and reassess before transport"
                        if is_hypo
                        else f"Glucose {case.blood_glucose_mmol:.1f} mmol/L — normal range"
                    ),
                )
            )

        # Seizure history
        if case.history_seizures:
            flags.append(
                CHWMimicFlag(
                    condition="Seizure history",
                    detected=True,
                    detail=(
                        "Post-ictal state can mimic stroke — "
                        "still refer but inform receiving facility"
                    ),
                )
            )

        # Bell's palsy history
        if case.history_bells_palsy:
            flags.append(
                CHWMimicFlag(
                    condition="Bell's palsy history",
                    detected=True,
                    detail=(
                        "Pre-existing facial weakness may confound FAST — "
                        "check arm weakness and speech as primary indicators"
                    ),
                )
            )

        # Migraine with aura
        if case.history_migraine_aura:
            flags.append(
                CHWMimicFlag(
                    condition="Migraine with aura",
                    detected=True,
                    detail=(
                        "Hemiplegic migraine can mimic stroke — "
                        "still refer if new or different from usual pattern"
                    ),
                )
            )

        return flags

    # ------------------------------------------------------------------
    # Classification Helpers
    # ------------------------------------------------------------------

    def _classify_bp(self, case: CHWScreeningCase) -> str | None:
        """Classify blood pressure into categories for CHW guidance."""
        if case.sbp_mmhg is None and case.dbp_mmhg is None:
            return None

        if case.has_hypertensive_crisis:
            return "crisis"

        sbp = case.sbp_mmhg or 0
        dbp = case.dbp_mmhg or 0

        if sbp >= self.BP_ELEVATED_SBP or dbp >= self.BP_ELEVATED_DBP:
            return "elevated"

        return "normal"

    def _classify_glucose(self, case: CHWScreeningCase) -> str | None:
        """Classify blood glucose for CHW guidance."""
        if case.blood_glucose_mmol is None:
            return None

        if case.blood_glucose_mmol < self.HYPO_GLUCOSE_THRESHOLD:
            return "low"
        if case.blood_glucose_mmol > self.HYPER_GLUCOSE_THRESHOLD:
            return "high"
        return "normal"

    # ------------------------------------------------------------------
    # Referral Tier Determination
    # ------------------------------------------------------------------

    def _determine_tier(
        self,
        case: CHWScreeningCase,
        fast_positive: bool,
        mimic_suspected: bool,
        warnings: list[str],
    ) -> CHWReferralTier:
        """Determine referral tier based on FAST, timing, and vitals.

        Decision logic:
        1. FAST+ and within treatment window (≤6h) → IMMEDIATE
        2. FAST+ and within extended window (6-24h) → URGENT
        3. FAST+ but onset unknown → URGENT (assume treatable)
        4. Hypertensive crisis (regardless of FAST) → URGENT
        5. FAST- but recurrent TIA-like episodes → ROUTINE
        6. Anything else with concern → SAFETY_NET
        """
        # FAST-positive pathways
        if fast_positive:
            # Mimic suspected but still FAST+ — refer but note
            if mimic_suspected and case.has_hypoglycaemia:
                # Hypoglycaemia: treat first, if symptoms persist still urgent
                warnings.append(
                    "Hypoglycaemia detected with FAST+ — treat glucose first, "
                    "reassess, and still refer urgently if symptoms persist"
                )
                return CHWReferralTier.URGENT

            if case.in_treatment_window:
                return CHWReferralTier.IMMEDIATE

            if case.in_extended_window:
                return CHWReferralTier.URGENT

            # FAST+ but onset not known — assume treatable, refer urgently
            if not case.symptom_onset_known:
                warnings.append(
                    "Symptom onset time unknown — treating as urgent; "
                    "facility will determine treatment eligibility"
                )
                return CHWReferralTier.URGENT

            # FAST+ but >24h — still refer but less urgently
            return CHWReferralTier.URGENT

        # FAST-negative pathways

        # Hypertensive crisis without FAST+ — still urgent
        if case.has_hypertensive_crisis:
            return CHWReferralTier.URGENT

        # Recurrent TIA-like episodes
        if case.similar_episodes_past and (
            case.episodes_in_last_month is not None
            and case.episodes_in_last_month >= self.TIA_RECURRENCE_THRESHOLD
        ):
            return CHWReferralTier.ROUTINE

        # Single TIA-like episode, resolved
        if case.similar_episodes_past:
            return CHWReferralTier.ROUTINE

        # If any FAST component was positive but overall negative
        # (shouldn't happen with current logic, but safety net)
        if case.fast.components_assessed == 0:
            warnings.append("No FAST components assessed — cannot rule out stroke")
            return CHWReferralTier.SAFETY_NET

        # Default: no clear stroke indicators
        return CHWReferralTier.SAFETY_NET

    # ------------------------------------------------------------------
    # Instruction Generation
    # ------------------------------------------------------------------

    def _generate_instructions(
        self,
        tier: CHWReferralTier,
        case: CHWScreeningCase,
        fast_positive: bool,
        mimic_suspected: bool,
    ) -> tuple[str, str, str]:
        """Generate plain-language instructions for the CHW.

        Returns (action_required, time_frame, facility_instruction).
        """
        if tier == CHWReferralTier.IMMEDIATE:
            action = (
                "Call ambulance or emergency transport immediately. "
                "Keep patient still, do not give food or water. "
                "Note the time symptoms started."
            )
            time_frame = "Within 1 hour"
            facility = (
                "Request urgent CT brain scan. Patient is FAST-positive "
                "within treatment window — assess for thrombolysis eligibility."
            )

        elif tier == CHWReferralTier.URGENT:
            if case.has_hypertensive_crisis and not fast_positive:
                action = (
                    "Take patient to nearest clinic or hospital today. "
                    "Blood pressure is dangerously high."
                )
                time_frame = "Today — within 4 hours"
                facility = (
                    "Hypertensive crisis detected in community. "
                    "BP management and stroke risk assessment needed."
                )
            else:
                action = (
                    "Take patient to nearest clinic or hospital today. "
                    "Do not delay — possible stroke symptoms detected."
                )
                time_frame = "Today — as soon as possible"
                mimic_note = ""
                if mimic_suspected:
                    mimic_note = " Stroke mimic possible — see mimic flags."
                facility = (
                    "FAST-positive patient referred from community screening. "
                    "Clinical stroke assessment and imaging recommended." + mimic_note
                )

        elif tier == CHWReferralTier.ROUTINE:
            action = (
                "Book appointment at local clinic within this week. "
                "Patient has had recurring symptoms that need assessment."
            )
            time_frame = "Within 7 days"
            facility = (
                "Recurrent transient neurological episodes reported in community. "
                "TIA workup recommended — consider ABCD² scoring."
            )

        else:  # SAFETY_NET
            action = (
                "Advise patient to visit clinic within 2 days. "
                "If symptoms return or worsen, go to hospital immediately."
            )
            time_frame = "Within 48 hours"
            facility = (
                "Community screening referral — presentation uncertain. "
                "Clinical assessment recommended to rule out cerebrovascular disease."
            )

        return action, time_frame, facility

    # ------------------------------------------------------------------
    # Handover Summary
    # ------------------------------------------------------------------

    def _build_handover(
        self,
        case: CHWScreeningCase,
        fast_positive: bool,
        mimic_flags: list[CHWMimicFlag],
        bp_category: str | None,
    ) -> str:
        """Build structured handover summary for receiving facility."""
        parts: list[str] = []

        parts.append(f"CHW Screening — {case.patient_age}y {case.patient_sex}")

        # FAST
        fast_items = []
        if case.fast.face_droop is not None:
            fast_items.append(f"Face:{'+'if case.fast.face_droop else '-'}")
        if case.fast.arm_weakness is not None:
            fast_items.append(f"Arm:{'+'if case.fast.arm_weakness else '-'}")
        if case.fast.speech_difficulty is not None:
            fast_items.append(f"Speech:{'+'if case.fast.speech_difficulty else '-'}")

        fast_str = " ".join(fast_items) if fast_items else "Not assessed"
        parts.append(f"FAST: {fast_str} ({'POSITIVE' if fast_positive else 'NEGATIVE'})")

        # Timing
        if case.symptom_onset_known and case.hours_since_onset is not None:
            parts.append(f"Onset: {case.hours_since_onset:.1f}h ago")
        elif not case.symptom_onset_known:
            parts.append("Onset: Unknown")

        # Vitals
        vitals = []
        if case.sbp_mmhg is not None or case.dbp_mmhg is not None:
            sbp = case.sbp_mmhg or "?"
            dbp = case.dbp_mmhg or "?"
            bp_note = f" ({bp_category})" if bp_category else ""
            vitals.append(f"BP {sbp}/{dbp}{bp_note}")
        if case.blood_glucose_mmol is not None:
            vitals.append(f"Glucose {case.blood_glucose_mmol:.1f} mmol/L")
        if vitals:
            parts.append("Vitals: " + ", ".join(vitals))

        # Mimics
        detected = [f.condition for f in mimic_flags if f.detected]
        if detected:
            parts.append(f"Mimic flags: {', '.join(detected)}")

        # History
        if case.similar_episodes_past:
            ep = (
                f"{case.episodes_in_last_month} in last month"
                if case.episodes_in_last_month
                else "frequency unknown"
            )
            parts.append(f"Recurrent episodes: {ep}")

        return " | ".join(parts)


def evaluate_chw_screening(case: CHWScreeningCase) -> CHWScreeningResult:
    """Module-level convenience function for CHW screening evaluation."""
    engine = CHWScreeningEngine()
    return engine.evaluate(case)
