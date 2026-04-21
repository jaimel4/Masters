"""
Core decision engine for stroke treatment recommendations.

This module implements the main decision logic, combining:
- Eligibility evaluation (tPA, EVT)
- Benefit-risk calculations
- Treatment recommendation
- Clinical workflow generation

All thresholds reference evidence-based guidelines.
"""

from datetime import datetime

import structlog

from stroke_engine.core.config import get_clinical_config
from stroke_engine.core.models import (
    BenefitEstimate,
    ClinicalStep,
    ConfidenceTier,
    Criterion,
    DecisionResult,
    EligibilityResult,
    StrokeCase,
    TreatmentRecommendation,
    UncertaintyResult,
)
from stroke_engine.decision.decision_theory import (
    ExpectedUtilityCalculator,
    TransitionModel,
)

logger = structlog.get_logger()


class DecisionEngine:
    """
    Main decision engine for stroke treatment recommendations.

    This class encapsulates all decision logic with full audit trails.
    """

    def __init__(self) -> None:
        self.config = get_clinical_config()
        self._guidelines_referenced: list[str] = []
        self._eu_calculator = ExpectedUtilityCalculator(
            transition_model=TransitionModel(),
        )

    def evaluate(self, case: StrokeCase) -> DecisionResult:
        """
        Evaluate treatment options for a stroke case.

        Args:
            case: The stroke case to evaluate

        Returns:
            DecisionResult with recommendation and full audit trail
        """
        start_time = datetime.now()
        self._guidelines_referenced = []

        # Step 0: Age validation (must be ≥18 for stroke treatment protocols)
        if case.age is not None and case.age < 18:
            return self._create_conservative_decision(
                case,
                reason=f"Patient age {case.age} < 18 years - pediatric stroke requires specialized protocols",
                start_time=start_time,
            )

        # Step 1: Check for absolute contraindications
        if case.ich_detected:
            return self._create_conservative_decision(
                case,
                reason="Intracranial hemorrhage detected - contraindication to reperfusion therapy",
                start_time=start_time,
            )

        # Step 2: Evaluate eligibility
        tpa_eligibility = self._evaluate_tpa_eligibility(case)
        evt_eligibility = self._evaluate_evt_eligibility(case)

        # Step 3: Calculate benefits for eligible treatments
        benefits = {}
        if tpa_eligibility.eligible:
            benefits["tpa"] = self._calculate_tpa_benefit(case)
        if evt_eligibility.eligible:
            benefits["evt"] = self._calculate_evt_benefit(case)
        if tpa_eligibility.eligible and evt_eligibility.eligible:
            benefits["bridging"] = self._calculate_bridging_benefit(case)

        # Step 4: Generate recommendation
        recommendation = self._select_recommendation(
            case, tpa_eligibility, evt_eligibility, benefits
        )

        # Step 5: Identify missing data and borderline criteria (for confidence)
        missing_data = self._identify_missing_data(case)
        borderline_factors = self._identify_borderline_criteria(case)

        # Step 6: Calculate confidence (missing data, borderline values, recommendation clarity)
        confidence = self._calculate_confidence(
            case, recommendation, benefits, missing_data, borderline_factors
        )

        # Step 7: Derive confidence level and uncertainty factors
        confidence_level = self._confidence_to_level(confidence)
        uncertainty_factors = self._build_uncertainty_factors(
            missing_data,
            borderline_factors,
            self._collect_warnings(case, tpa_eligibility, evt_eligibility),
            tpa_eligibility,
            evt_eligibility,
        )

        # Step 8: Generate clinical steps
        clinical_steps = self._generate_clinical_steps(case, recommendation)

        # Step 9: Check time criticality
        time_critical, urgency_message = self._check_time_criticality(case)

        # Step 10: Generate explanation
        explanation, key_factors = self._generate_explanation(
            case, recommendation, tpa_eligibility, evt_eligibility, benefits
        )

        processing_time = int((datetime.now() - start_time).total_seconds() * 1000)

        return DecisionResult(
            case_id=case.case_id,
            recommendation=recommendation,
            confidence=confidence,
            confidence_level=confidence_level,
            uncertainty_factors=uncertainty_factors,
            tpa_eligibility=tpa_eligibility,
            evt_eligibility=evt_eligibility,
            benefits=benefits,
            clinical_steps=clinical_steps,
            time_critical=time_critical,
            urgency_message=urgency_message,
            warnings=self._collect_warnings(case, tpa_eligibility, evt_eligibility),
            missing_data=missing_data,
            guidelines_referenced=list(set(self._guidelines_referenced)),
            processing_time_ms=processing_time,
            explanation=explanation,
            key_factors=key_factors,
        )

    def _evaluate_tpa_eligibility(self, case: StrokeCase) -> EligibilityResult:
        """Evaluate eligibility for IV tPA per AHA/ASA guidelines."""
        criteria: list[Criterion] = []

        # Time window
        time_window_hours = self.config.get_threshold("tpa_eligibility", "time_window_hours")
        time_since_onset = case.time_since_onset_minutes

        # Wake-up stroke / unknown onset: tPA contraindicated (cannot confirm within 4.5h)
        # NOTE: MRI DWI-FLAIR mismatch (WAKE-UP protocol) could allow tPA in wake-up stroke
        # if mri_available is False, this assessment cannot be performed
        if case.onset_unknown or case.wake_up_stroke:
            if case.mri_available is False:
                reason_suffix = " (MRI DWI-FLAIR not available for WAKE-UP protocol assessment)"
            else:
                reason_suffix = ""
            criteria.append(
                Criterion(
                    name="time_window",
                    met=False,
                    reason=f"Wake-up or unknown onset - tPA contraindicated (onset cannot be confirmed within 4.5h){reason_suffix}",
                    guideline_ref="AHA/ASA 2019, Section 3.1; WAKE-UP trial 2018",
                )
            )
            self._guidelines_referenced.append("AHA/ASA 2019 - Unknown Onset tPA Contraindication")
            if case.wake_up_stroke:
                self._guidelines_referenced.append("WAKE-UP trial 2018 - MRI-based selection")
        elif time_since_onset is None:
            criteria.append(
                Criterion(
                    name="time_window",
                    met=False,
                    reason="Onset time unknown - cannot confirm treatment window",
                    guideline_ref="AHA/ASA 2019, Section 3.1",
                )
            )
        elif time_since_onset <= (time_window_hours * 60):
            criteria.append(
                Criterion(
                    name="time_window",
                    met=True,
                    value=time_since_onset,
                    threshold=time_window_hours * 60,
                    guideline_ref="AHA/ASA 2019, Section 3.1",
                )
            )
            self._guidelines_referenced.append("AHA/ASA 2019 Guidelines - tPA Time Window")
        else:
            criteria.append(
                Criterion(
                    name="time_window",
                    met=False,
                    value=time_since_onset,
                    threshold=time_window_hours * 60,
                    reason=f"Onset {time_since_onset} min ago exceeds {time_window_hours}h window",
                    guideline_ref="AHA/ASA 2019, Section 3.1",
                )
            )

        # Blood pressure - SBP
        sbp_max = self.config.get_threshold("tpa_eligibility", "sbp_max_mmhg")
        dbp_max = self.config.get_threshold("tpa_eligibility", "dbp_max_mmhg")
        if case.sbp_mmhg is not None:
            if case.sbp_mmhg <= sbp_max:
                criteria.append(
                    Criterion(
                        name="blood_pressure_sbp",
                        met=True,
                        value=case.sbp_mmhg,
                        threshold=sbp_max,
                        guideline_ref="AHA/ASA 2019, Table 6",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name="blood_pressure_sbp",
                        met=False,
                        value=case.sbp_mmhg,
                        threshold=sbp_max,
                        reason=f"SBP {case.sbp_mmhg} mmHg exceeds {sbp_max} mmHg",
                        action_required=f"Reduce BP to <{sbp_max}/{dbp_max} before tPA",
                        guideline_ref="AHA/ASA 2019, Table 6",
                    )
                )
                self._guidelines_referenced.append("AHA/ASA 2019 Guidelines - BP Requirements")

        # Blood pressure - DBP
        if case.dbp_mmhg is not None:
            if case.dbp_mmhg <= dbp_max:
                criteria.append(
                    Criterion(
                        name="blood_pressure_dbp",
                        met=True,
                        value=case.dbp_mmhg,
                        threshold=dbp_max,
                        guideline_ref="AHA/ASA 2019, Table 6",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name="blood_pressure_dbp",
                        met=False,
                        value=case.dbp_mmhg,
                        threshold=dbp_max,
                        reason=f"DBP {case.dbp_mmhg} mmHg exceeds {dbp_max} mmHg",
                        action_required=f"Reduce BP to <{sbp_max}/{dbp_max} before tPA",
                        guideline_ref="AHA/ASA 2019, Table 6",
                    )
                )
                self._guidelines_referenced.append("AHA/ASA 2019 Guidelines - BP Requirements")

        # INR (if on warfarin/VKA anticoagulation)
        inr_max = self.config.get_threshold("tpa_eligibility", "inr_max")
        if case.on_anticoagulation and case.inr is not None:
            if case.inr <= inr_max:
                criteria.append(
                    Criterion(
                        name="coagulation_inr",
                        met=True,
                        value=case.inr,
                        threshold=inr_max,
                        guideline_ref="AHA/ASA 2019, Table 6",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name="coagulation_inr",
                        met=False,
                        value=case.inr,
                        threshold=inr_max,
                        reason=f"INR {case.inr} exceeds {inr_max}",
                        guideline_ref="AHA/ASA 2019, Table 6",
                    )
                )
                self._guidelines_referenced.append("AHA/ASA 2019 Guidelines - Coagulation")

        # DOAC handling (apixaban, rivaroxaban, dabigatran, edoxaban)
        doac_types = ["apixaban", "rivaroxaban", "dabigatran", "edoxaban"]
        if case.on_anticoagulation and case.anticoagulant_type:
            anticoag_lower = case.anticoagulant_type.lower()
            is_doac = any(doac in anticoag_lower for doac in doac_types)

            if is_doac:
                doac_safe_hours = self.config.get_threshold("tpa_eligibility", "doac_safe_hours")
                doac_eligible = False
                doac_reason = ""

                # Check if DOAC is safe based on various criteria
                if case.anticoagulant_reversal_given:
                    # Reversal agent given (e.g., idarucizumab for dabigatran)
                    doac_eligible = True
                    doac_reason = "Reversal agent administered"
                    self._guidelines_referenced.append("RE-VERSE AD Trial - Dabigatran Reversal")
                elif case.doac_level_known and case.doac_level_subtherapeutic:
                    # DOAC level measured and below therapeutic range
                    doac_eligible = True
                    doac_reason = "DOAC level confirmed subtherapeutic"
                elif case.last_anticoagulant_dose_hours is not None:
                    if case.last_anticoagulant_dose_hours >= doac_safe_hours:
                        # Last dose was >48 hours ago
                        doac_eligible = True
                        doac_reason = f"Last DOAC dose >{doac_safe_hours}h ago"
                    else:
                        doac_reason = (
                            f"Last DOAC dose {case.last_anticoagulant_dose_hours}h ago "
                            f"(need >{doac_safe_hours}h or reversal/level check)"
                        )
                else:
                    doac_reason = (
                        "DOAC timing unknown - contraindicated without reversal or level check"
                    )

                criteria.append(
                    Criterion(
                        name="doac_status",
                        met=doac_eligible,
                        value=case.anticoagulant_type,
                        threshold=f">{doac_safe_hours}h since last dose OR reversal OR subtherapeutic level",
                        reason=doac_reason if not doac_eligible else None,
                        action_required=(
                            "Consider idarucizumab if dabigatran, or check DOAC level"
                            if not doac_eligible
                            else None
                        ),
                        guideline_ref="AHA/ASA 2019 Guidelines; Seiffge et al. Stroke 2017",
                    )
                )
                self._guidelines_referenced.append("AHA/ASA 2019 Guidelines - DOAC Management")

        # Platelet count
        plt_min = self.config.get_threshold("tpa_eligibility", "platelet_min")
        if case.platelet_count is not None:
            if case.platelet_count >= plt_min:
                criteria.append(
                    Criterion(
                        name="platelet_count",
                        met=True,
                        value=case.platelet_count,
                        threshold=plt_min,
                        guideline_ref="AHA/ASA 2019",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name="platelet_count",
                        met=False,
                        value=case.platelet_count,
                        threshold=plt_min,
                        reason=f"Platelet count {case.platelet_count} below {plt_min}",
                        guideline_ref="AHA/ASA 2019",
                    )
                )

        # Glucose level (hypoglycemia mimics stroke, hyperglycemia is relative contraindication)
        glucose_min = self.config.get_threshold("tpa_eligibility", "glucose_min_mmol")
        glucose_max = self.config.get_threshold("tpa_eligibility", "glucose_max_mmol")
        if case.glucose_mmol is not None:
            if case.glucose_mmol < glucose_min:
                criteria.append(
                    Criterion(
                        name="glucose_level",
                        met=False,
                        value=case.glucose_mmol,
                        threshold=glucose_min,
                        reason=f"Glucose {case.glucose_mmol} mmol/L - hypoglycemia can mimic stroke",
                        action_required="Correct hypoglycemia and reassess symptoms",
                        guideline_ref="AHA/ASA 2019",
                    )
                )
                self._guidelines_referenced.append("AHA/ASA 2019 Guidelines - Stroke Mimics")
            elif case.glucose_mmol > glucose_max:
                # Hyperglycemia is a relative (not absolute) contraindication
                criteria.append(
                    Criterion(
                        name="glucose_level",
                        met=True,  # Relative contraindication - still eligible
                        required=False,  # Mark as warning, not absolute
                        value=case.glucose_mmol,
                        threshold=glucose_max,
                        reason=f"Glucose {case.glucose_mmol} mmol/L elevated - increased hemorrhage risk",
                        guideline_ref="AHA/ASA 2019",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name="glucose_level",
                        met=True,
                        value=case.glucose_mmol,
                        guideline_ref="AHA/ASA 2019",
                    )
                )

        # Recent major surgery (relative contraindication within 14 days)
        if case.recent_surgery_days is not None and case.recent_surgery_days <= 14:
            criteria.append(
                Criterion(
                    name="recent_surgery",
                    met=False,
                    required=True,  # Major surgery within 14 days is contraindication
                    value=case.recent_surgery_days,
                    threshold=14,
                    reason=f"Major surgery {case.recent_surgery_days} days ago - bleeding risk",
                    guideline_ref="AHA/ASA 2019, Table 6",
                )
            )
            self._guidelines_referenced.append("AHA/ASA 2019 Guidelines - Surgical History")

        # History of ICH
        if case.history_ich:
            criteria.append(
                Criterion(
                    name="history_ich",
                    met=False,
                    reason="History of intracranial hemorrhage is contraindication",
                    guideline_ref="AHA/ASA 2019, Table 6",
                )
            )

        # Determine overall eligibility
        required_criteria = [c for c in criteria if c.required]
        eligible = all(c.met for c in required_criteria) if required_criteria else False

        return EligibilityResult(
            treatment="tpa",
            eligible=eligible,
            criteria=criteria,
        )

    def _evaluate_evt_eligibility(self, case: StrokeCase) -> EligibilityResult:
        """Evaluate eligibility for EVT per AHA/ASA guidelines."""
        criteria: list[Criterion] = []

        # LVO presence
        if case.lvo_detected is not None:
            if case.lvo_detected:
                criteria.append(
                    Criterion(
                        name="lvo_present",
                        met=True,
                        value=case.lvo_probability,
                        guideline_ref="AHA/ASA 2019 - EVT requires LVO",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name="lvo_present",
                        met=False,
                        reason="No large vessel occlusion detected",
                        guideline_ref="AHA/ASA 2019 - EVT requires LVO",
                    )
                )
        elif case.lvo_probability is not None:
            if case.lvo_probability >= 0.5:
                criteria.append(
                    Criterion(
                        name="lvo_probability",
                        met=True,
                        value=case.lvo_probability,
                        threshold=0.5,
                        guideline_ref="Model-based LVO detection",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name="lvo_probability",
                        met=False,
                        value=case.lvo_probability,
                        threshold=0.5,
                        reason=f"LVO probability {case.lvo_probability:.2f} below threshold",
                    )
                )
        else:
            criteria.append(
                Criterion(
                    name="lvo_assessment",
                    met=False,
                    reason="LVO status not assessed - CTA recommended",
                    action_required="Obtain CT angiography to evaluate for LVO",
                )
            )

        # ASPECTS score
        # NOTE: ASPECTS is not applicable for posterior circulation strokes — use pc-ASPECTS or BATMAN score
        aspects_min = self.config.get_threshold("evt_eligibility", "aspects_min")
        if case.posterior_circulation:
            # Posterior circulation: ASPECTS not applicable
            criteria.append(
                Criterion(
                    name="aspects",
                    met=True,
                    required=False,
                    reason="Posterior circulation stroke — ASPECTS not applicable, use pc-ASPECTS or BATMAN score",
                    guideline_ref="AHA/ASA 2026 - Posterior Circulation Stroke",
                )
            )
            self._guidelines_referenced.append(
                "AHA/ASA 2026 Guidelines - Posterior Circulation EVT (Basilar Occlusion)"
            )
        elif case.aspects is not None:
            if case.aspects >= aspects_min:
                criteria.append(
                    Criterion(
                        name="aspects",
                        met=True,
                        value=case.aspects,
                        threshold=aspects_min,
                        guideline_ref="HERMES meta-analysis",
                    )
                )
            else:
                criteria.append(
                    Criterion(
                        name="aspects",
                        met=False,
                        value=case.aspects,
                        threshold=aspects_min,
                        reason=f"ASPECTS {case.aspects} below {aspects_min}",
                        guideline_ref="HERMES meta-analysis",
                    )
                )
                self._guidelines_referenced.append("HERMES Meta-analysis - ASPECTS threshold")

        # Time window (for known onset use symptom_onset; for wake-up/unknown use last_known_well)
        time_window = self.config.get_threshold("evt_eligibility", "time_window_hours_standard")
        time_since_onset = case.time_since_onset_minutes
        extended_window = self.config.get_threshold("evt_eligibility", "time_window_hours_extended")

        if time_since_onset is not None:
            if time_since_onset <= (time_window * 60):
                criteria.append(
                    Criterion(
                        name="time_window",
                        met=True,
                        value=time_since_onset,
                        threshold=time_window * 60,
                        guideline_ref="MR CLEAN, HERMES",
                    )
                )
            elif time_since_onset <= (extended_window * 60):
                # Extended window 6-24h: DAWN/DEFUSE require favorable perfusion imaging
                # Posterior circulation (basilar artery) has its own extended window (BEST Trial)
                posterior_window = (
                    self.config.get_threshold(
                        "evt_eligibility", "posterior_circulation_window_hours"
                    )
                    or extended_window
                )
                if case.posterior_circulation and time_since_onset <= (posterior_window * 60):
                    criteria.append(
                        Criterion(
                            name="time_window_extended",
                            met=True,
                            value=time_since_onset,
                            threshold=posterior_window * 60,
                            reason="Posterior circulation stroke — extended 24h window for basilar artery occlusion",
                            guideline_ref="BEST Trial (Liu et al. NEJM 2024); AHA/ASA 2026",
                        )
                    )
                    self._guidelines_referenced.append(
                        "BEST Trial - Basilar Artery Extended Window"
                    )
                elif case.favorable_perfusion_imaging is True:
                    criteria.append(
                        Criterion(
                            name="time_window_extended",
                            met=True,
                            value=time_since_onset,
                            threshold=extended_window * 60,
                            reason="Within extended window with favorable perfusion imaging",
                            guideline_ref="DAWN, DEFUSE 3 Trials",
                        )
                    )
                    self._guidelines_referenced.append("DAWN/DEFUSE 3 - Extended Window EVT")
                else:
                    criteria.append(
                        Criterion(
                            name="time_window_extended",
                            met=False,
                            required=False,
                            value=time_since_onset,
                            threshold=extended_window * 60,
                            reason="Within extended window - obtain perfusion imaging (CTP/MRI) to confirm eligibility",
                            action_required="CTP or MRI perfusion to assess salvageable tissue",
                            guideline_ref="DAWN, DEFUSE 3 Trials",
                        )
                    )
                    self._guidelines_referenced.append("DAWN/DEFUSE 3 - Extended Window EVT")
            else:
                criteria.append(
                    Criterion(
                        name="time_window",
                        met=False,
                        value=time_since_onset,
                        threshold=extended_window * 60,
                        reason=f"Onset {time_since_onset} min exceeds extended window",
                    )
                )

        # NIHSS minimum (benefit demonstrated primarily for NIHSS >= 6)
        nihss_min = self.config.get_threshold("evt_eligibility", "nihss_min")
        if case.nihss is not None:
            if case.nihss >= nihss_min:
                criteria.append(
                    Criterion(
                        name="nihss_severity",
                        met=True,
                        value=case.nihss,
                        threshold=nihss_min,
                        guideline_ref="HERMES meta-analysis",
                    )
                )
            else:
                # Low NIHSS is relative contraindication (may still benefit)
                criteria.append(
                    Criterion(
                        name="nihss_severity",
                        met=True,  # Not absolute contraindication
                        required=False,  # Relative criterion
                        value=case.nihss,
                        threshold=nihss_min,
                        reason=f"NIHSS {case.nihss} below typical threshold - benefit less certain",
                        guideline_ref="HERMES meta-analysis",
                    )
                )
                self._guidelines_referenced.append("HERMES - EVT patient selection")

        # Pre-stroke functional status (mRS 0-2 generally required)
        if case.mrs_baseline is not None:
            if case.mrs_baseline <= 2:
                criteria.append(
                    Criterion(
                        name="prestroke_function",
                        met=True,
                        value=case.mrs_baseline,
                        threshold=2,
                        reason="Good pre-stroke functional status",
                        guideline_ref="AHA/ASA 2019 EVT Guidelines",
                    )
                )
            else:
                # Pre-existing disability is relative contraindication
                criteria.append(
                    Criterion(
                        name="prestroke_function",
                        met=True,  # Not absolute contraindication
                        required=False,  # Relative criterion
                        value=case.mrs_baseline,
                        threshold=2,
                        reason=f"Pre-stroke mRS {case.mrs_baseline} - pre-existing disability",
                        guideline_ref="AHA/ASA 2019 EVT Guidelines",
                    )
                )
                self._guidelines_referenced.append("AHA/ASA 2019 - EVT patient selection")

        # Determine eligibility
        required_criteria = [c for c in criteria if c.required]
        eligible = all(c.met for c in required_criteria) if required_criteria else False

        return EligibilityResult(
            treatment="evt",
            eligible=eligible,
            criteria=criteria,
        )

    def _calculate_tpa_benefit(self, case: StrokeCase) -> BenefitEstimate:
        """Calculate expected benefit from tPA using formal EU framework.

        Uses mRS-based utility weights (Hong & Saver 2009) and time-dependent
        odds ratios from Emberson et al. 2014 Lancet meta-analysis.
        """
        time_since_onset = max(0, case.time_since_onset_minutes or 120)

        tpa_dist = self._eu_calculator.transitions.get_tpa_distribution(
            time_since_onset_minutes=time_since_onset,
            nihss=case.nihss,
            age=case.age,
        )
        cons_dist = self._eu_calculator.transitions.get_conservative_distribution(
            nihss=case.nihss,
            age=case.age,
        )

        eu = tpa_dist.expected_utility(self._eu_calculator.utilities)
        p_good = tpa_dist.probability_good_outcome()

        sich_rate = self._eu_calculator.transitions.TPA_SICH_RATE
        if case.age and case.age > 80:
            sich_rate *= 1.5

        # Time penalty as fraction of benefit lost relative to immediate treatment
        immediate_dist = self._eu_calculator.transitions.get_tpa_distribution(
            time_since_onset_minutes=0,
            nihss=case.nihss,
            age=case.age,
        )
        immediate_eu = immediate_dist.expected_utility(self._eu_calculator.utilities)
        cons_eu = cons_dist.expected_utility(self._eu_calculator.utilities)
        benefit_range = immediate_eu - cons_eu
        current_benefit = eu - cons_eu
        time_penalty = (
            max(0.0, 1.0 - (current_benefit / benefit_range)) if benefit_range > 0 else 0.0
        )

        # Confidence interval from mRS distribution spread
        ci_half = 0.08 + 0.04 * time_penalty  # Wider CI at later times
        return BenefitEstimate(
            treatment=TreatmentRecommendation.TPA_ONLY,
            expected_utility=max(0, min(1, eu)),
            probability_good_outcome=p_good,
            probability_sich=sich_rate,
            time_penalty=time_penalty,
            confidence_interval=(max(0, eu - ci_half), min(1, eu + ci_half)),
        )

    def _calculate_evt_benefit(self, case: StrokeCase) -> BenefitEstimate:
        """Calculate expected benefit from EVT using formal EU framework.

        Uses HERMES pooled OR (Goyal et al. 2016) with time decay
        from Saver et al. 2016 and ASPECTS/LVO modifiers.
        """
        time_since_onset = max(0, case.time_since_onset_minutes or 120)
        lvo_prob = case.lvo_probability or 0.5

        evt_dist = self._eu_calculator.transitions.get_evt_distribution(
            time_since_onset_minutes=time_since_onset,
            lvo_probability=lvo_prob,
            nihss=case.nihss,
            age=case.age,
            aspects=case.aspects,
        )
        cons_dist = self._eu_calculator.transitions.get_conservative_distribution(
            nihss=case.nihss,
            age=case.age,
        )

        eu = evt_dist.expected_utility(self._eu_calculator.utilities)
        p_good = evt_dist.probability_good_outcome()

        # Time penalty
        immediate_dist = self._eu_calculator.transitions.get_evt_distribution(
            time_since_onset_minutes=0,
            lvo_probability=lvo_prob,
            nihss=case.nihss,
            age=case.age,
            aspects=case.aspects,
        )
        immediate_eu = immediate_dist.expected_utility(self._eu_calculator.utilities)
        cons_eu = cons_dist.expected_utility(self._eu_calculator.utilities)
        benefit_range = immediate_eu - cons_eu
        current_benefit = eu - cons_eu
        time_penalty = (
            max(0.0, 1.0 - (current_benefit / benefit_range)) if benefit_range > 0 else 0.0
        )

        ci_half = 0.08 + 0.04 * time_penalty
        return BenefitEstimate(
            treatment=TreatmentRecommendation.EVT_ONLY,
            expected_utility=max(0, min(1, eu)),
            probability_good_outcome=p_good,
            probability_sich=self._eu_calculator.transitions.EVT_SICH_RATE,
            time_penalty=time_penalty,
            confidence_interval=(max(0, eu - ci_half), min(1, eu + ci_half)),
        )

    def _calculate_bridging_benefit(self, case: StrokeCase) -> BenefitEstimate:
        """Calculate expected benefit from bridging therapy (tPA + EVT).

        Uses combined treatment effect with bridging premium from
        EXTEND-IA and IMS-III meta-analyses.
        """
        time_since_onset = max(0, case.time_since_onset_minutes or 120)
        lvo_prob = case.lvo_probability or 0.5

        bridging_dist = self._eu_calculator.transitions.get_bridging_distribution(
            time_since_onset_minutes=time_since_onset,
            lvo_probability=lvo_prob,
            nihss=case.nihss,
            age=case.age,
            aspects=case.aspects,
        )

        eu = bridging_dist.expected_utility(self._eu_calculator.utilities)
        p_good = bridging_dist.probability_good_outcome()

        sich_combined = self._eu_calculator.transitions.BRIDGING_SICH_RATE
        if case.age and case.age > 80:
            sich_combined *= 1.3

        # Time penalty relative to EVT (bridging shares EVT time dependency)
        evt_benefit = self._calculate_evt_benefit(case)
        time_penalty = max(0.0, evt_benefit.time_penalty)

        ci_half = 0.10 + 0.04 * time_penalty  # Slightly wider for combined therapy
        return BenefitEstimate(
            treatment=TreatmentRecommendation.BRIDGING,
            expected_utility=max(0, min(1, eu)),
            probability_good_outcome=p_good,
            probability_sich=sich_combined,
            time_penalty=time_penalty,
            confidence_interval=(max(0, eu - ci_half), min(1, eu + ci_half)),
        )

    def _select_recommendation(
        self,
        case: StrokeCase,
        tpa_elig: EligibilityResult,
        evt_elig: EligibilityResult,
        benefits: dict[str, BenefitEstimate],
    ) -> TreatmentRecommendation:
        """Select the best treatment recommendation."""

        if not benefits:
            return TreatmentRecommendation.CONSERVATIVE

        # Find highest utility
        best_treatment = max(benefits.items(), key=lambda x: x[1].expected_utility)

        # Map to recommendation
        treatment_map = {
            "tpa": TreatmentRecommendation.TPA_ONLY,
            "evt": TreatmentRecommendation.EVT_ONLY,
            "bridging": TreatmentRecommendation.BRIDGING,
        }

        recommendation = treatment_map.get(best_treatment[0], TreatmentRecommendation.CONSERVATIVE)

        # Check if benefit is meaningful
        if best_treatment[1].expected_utility < 0.1:
            return TreatmentRecommendation.CONSERVATIVE

        return recommendation

    def _calculate_confidence(
        self,
        case: StrokeCase,
        recommendation: TreatmentRecommendation,
        benefits: dict[str, BenefitEstimate],
        missing_data: list[str],
        borderline_factors: list[str],
    ) -> float:
        """Calculate confidence in the recommendation (uncertainty quantification)."""
        base_confidence = 0.7

        # Increase confidence with more complete data
        data_completeness = 0.0
        critical_fields = ["nihss", "aspects", "sbp_mmhg", "lvo_probability", "inr"]
        for field in critical_fields:
            if getattr(case, field, None) is not None:
                data_completeness += 0.05

        # Penalty for missing critical data
        missing_penalty = min(0.25, len(missing_data) * 0.05)
        base_confidence -= missing_penalty

        # Penalty for borderline values (near thresholds)
        borderline_penalty = min(0.15, len(borderline_factors) * 0.04)
        base_confidence -= borderline_penalty

        # Increase confidence if clear winner
        if benefits:
            utilities = [b.expected_utility for b in benefits.values()]
            if len(utilities) > 1:
                sorted_utils = sorted(utilities, reverse=True)
                margin = sorted_utils[0] - sorted_utils[1]
                base_confidence += min(0.15, margin)

        return max(0.2, min(0.95, base_confidence + data_completeness))

    def _confidence_to_level(self, confidence: float) -> str:
        """Map numeric confidence to qualitative level (for uncertainty quantification)."""
        if confidence >= 0.8:
            return "high"
        if confidence >= 0.5:
            return "medium"
        return "low"

    def _build_uncertainty_factors(
        self,
        missing_data: list[str],
        borderline_factors: list[str],
        warnings: list[str],
        tpa_eligibility: EligibilityResult,
        evt_eligibility: EligibilityResult,
    ) -> list[str]:
        """Build list of factors that contribute to uncertainty."""
        factors: list[str] = []
        if missing_data:
            factors.append(f"Missing data: {len(missing_data)} item(s)")
        for b in borderline_factors[:4]:  # Cap borderline-specific factors
            factors.append(f"Borderline: {b}")
        for w in warnings[:3]:  # Cap at 3 warning-based factors
            if "relative" in w.lower() or "borderline" in w.lower() or "consider" in w.lower():
                factors.append(w)
        # Unmet optional criteria add uncertainty
        for elig in (tpa_eligibility, evt_eligibility):
            if elig is None:
                continue
            unmet_optional = [c for c in elig.criteria if not c.met and not c.required]
            if unmet_optional and "Relative contraindication" not in str(factors):
                factors.append("Relative contraindication(s) present")
                break
        return factors[:7]  # Cap total factors (allow more for borderline + missing)

    def _generate_clinical_steps(
        self,
        case: StrokeCase,
        recommendation: TreatmentRecommendation,
    ) -> list[ClinicalStep]:
        """Generate ordered clinical workflow steps."""
        steps: list[ClinicalStep] = []
        step_num = 1

        # Safety checks first
        if case.sbp_mmhg and case.sbp_mmhg >= 185:
            steps.append(
                ClinicalStep(
                    step_number=step_num,
                    name="Control Blood Pressure",
                    description=f"SBP {case.sbp_mmhg} mmHg - reduce to <185/110 before thrombolysis",
                    category="warning",
                    urgency="urgent",
                    guideline_ref="AHA/ASA 2019, Table 6",
                )
            )
            step_num += 1

        if case.ich_detected is None:
            steps.append(
                ClinicalStep(
                    step_number=step_num,
                    name="Exclude Hemorrhage",
                    description="Confirm no intracranial hemorrhage on CT",
                    category="check",
                    urgency="critical",
                )
            )
            step_num += 1

        # Treatment-specific steps
        if recommendation == TreatmentRecommendation.TPA_ONLY:
            steps.extend(
                [
                    ClinicalStep(
                        step_number=step_num,
                        name="Check Contraindications",
                        description="Review tPA contraindications checklist",
                        category="check",
                    ),
                    ClinicalStep(
                        step_number=step_num + 1,
                        name="Calculate tPA Dose",
                        description="0.9 mg/kg (max 90mg), 10% bolus, 90% infusion over 60min",
                        category="action",
                    ),
                    ClinicalStep(
                        step_number=step_num + 2,
                        name="Administer IV tPA",
                        description="Begin infusion, monitor BP and neuro status",
                        category="action",
                        urgency="urgent",
                    ),
                ]
            )

        elif recommendation == TreatmentRecommendation.EVT_ONLY:
            steps.extend(
                [
                    ClinicalStep(
                        step_number=step_num,
                        name="Activate Stroke Team",
                        description="Notify interventional team for thrombectomy",
                        category="action",
                        urgency="critical",
                    ),
                    ClinicalStep(
                        step_number=step_num + 1,
                        name="Confirm LVO on CTA",
                        description="Verify large vessel occlusion if not already done",
                        category="check",
                    ),
                    ClinicalStep(
                        step_number=step_num + 2,
                        name="Proceed to Angio Suite",
                        description="Transfer for mechanical thrombectomy",
                        category="action",
                        urgency="urgent",
                    ),
                ]
            )

        elif recommendation == TreatmentRecommendation.BRIDGING:
            steps.extend(
                [
                    ClinicalStep(
                        step_number=step_num,
                        name="Begin IV tPA",
                        description="Start thrombolysis while preparing for EVT",
                        category="action",
                        urgency="critical",
                    ),
                    ClinicalStep(
                        step_number=step_num + 1,
                        name="Activate Stroke Team",
                        description="Notify interventional team",
                        category="action",
                        urgency="critical",
                    ),
                    ClinicalStep(
                        step_number=step_num + 2,
                        name="Transfer for EVT",
                        description="Continue tPA infusion during transfer",
                        category="action",
                    ),
                ]
            )

        else:  # Conservative
            steps.extend(
                [
                    ClinicalStep(
                        step_number=step_num,
                        name="Supportive Care",
                        description="Admit to stroke unit, monitor neuro status",
                        category="action",
                    ),
                    ClinicalStep(
                        step_number=step_num + 1,
                        name="Secondary Prevention",
                        description="Initiate antiplatelet therapy, risk factor management",
                        category="action",
                    ),
                ]
            )

        return steps

    def _check_time_criticality(self, case: StrokeCase) -> tuple[bool, str | None]:
        """Check if case is time-critical."""
        time_since_onset = case.time_since_onset_minutes

        if time_since_onset is None:
            return False, None

        if time_since_onset > 240:  # > 4 hours
            return True, f"URGENT: Approaching tPA window limit ({time_since_onset} min)"
        elif time_since_onset > 180:  # > 3 hours
            return (
                True,
                f"TIME CRITICAL: {time_since_onset} minutes since onset. Every minute counts.",
            )

        return False, None

    def _identify_missing_data(self, case: StrokeCase) -> list[str]:
        """Identify critical missing data."""
        missing = []

        if case.time_since_onset_minutes is None:
            missing.append("Onset time unknown - critical for treatment decisions")
        if case.nihss is None:
            missing.append("NIHSS score not recorded")
        if case.aspects is None:
            missing.append("ASPECTS score not available")
        if case.lvo_probability is None and case.lvo_detected is None:
            missing.append("LVO status not assessed - consider CTA")
        if case.ich_detected is None:
            missing.append("Hemorrhage status not confirmed on imaging")
        if case.inr is None and case.on_anticoagulation:
            missing.append("INR not available for anticoagulated patient")
        if case.on_anticoagulation and case.anticoagulant_type:
            doac_types = ["apixaban", "rivaroxaban", "dabigatran", "edoxaban"]
            is_doac = any(doac in case.anticoagulant_type.lower() for doac in doac_types)
            if is_doac and case.last_anticoagulant_dose_hours is None:
                missing.append("Time since last DOAC dose unknown - critical for tPA eligibility")
        ext_win_min = 6 * 60
        ext_win_max = 24 * 60
        if (
            (case.onset_unknown or case.wake_up_stroke)
            and case.time_since_onset_minutes is not None
            and ext_win_min < case.time_since_onset_minutes <= ext_win_max
            and case.favorable_perfusion_imaging is None
        ):
            missing.append(
                "Perfusion imaging not yet assessed - required for extended-window EVT (DAWN/DEFUSE)"
            )

        return missing

    def _identify_borderline_criteria(self, case: StrokeCase) -> list[str]:
        """Identify values close to eligibility limits (increase uncertainty)."""
        factors: list[str] = []
        # SBP: borderline if 175–184 (limit 185)
        sbp_max = self.config.get_threshold("tpa_eligibility", "sbp_max_mmhg")
        if (
            sbp_max is not None
            and case.sbp_mmhg is not None
            and 175 <= case.sbp_mmhg < (sbp_max or 185)
        ):
            factors.append(f"SBP {case.sbp_mmhg} mmHg (limit {sbp_max or 185})")
        # DBP: borderline if 100–109 (limit 110)
        dbp_max = self.config.get_threshold("tpa_eligibility", "dbp_max_mmhg")
        if (
            dbp_max is not None
            and case.dbp_mmhg is not None
            and 100 <= case.dbp_mmhg < (dbp_max or 110)
        ):
            factors.append(f"DBP {case.dbp_mmhg} mmHg (limit {dbp_max or 110})")
        # Time since onset: borderline if 240–270 min for tPA (4.5h = 270)
        time_window_h = self.config.get_threshold("tpa_eligibility", "time_window_hours")
        limit_min = int((time_window_h or 4.5) * 60)
        if (
            case.time_since_onset_minutes is not None
            and not (case.onset_unknown or case.wake_up_stroke)
            and (limit_min - 30) <= case.time_since_onset_minutes < limit_min
        ):
            factors.append(
                f"Time since onset {case.time_since_onset_minutes} min (tPA limit {limit_min} min)"
            )
        # Glucose: high end relative contraindication zone (18–22.2 mmol)
        glucose_max = self.config.get_threshold("tpa_eligibility", "glucose_max_mmol")
        if (
            glucose_max is not None
            and case.glucose_mmol is not None
            and 18.0 <= case.glucose_mmol < (glucose_max or 22.2)
        ):
            factors.append(
                f"Glucose {case.glucose_mmol:.1f} mmol/L (relative contraindication above ~18)"
            )
        # INR: borderline if 1.5–1.7 (limit 1.7)
        inr_max = self.config.get_threshold("tpa_eligibility", "inr_max")
        if inr_max is not None and case.inr is not None and 1.5 <= case.inr < (inr_max or 1.7):
            factors.append(f"INR {case.inr} (limit {inr_max or 1.7})")
        # NIHSS: just above minimum 6 (borderline benefit 6–8)
        nihss_min = self.config.get_threshold("evt_eligibility", "nihss_min")
        if nihss_min is not None and case.nihss is not None and (nihss_min or 6) <= case.nihss <= 8:
            factors.append(f"NIHSS {case.nihss} (minimum {nihss_min or 6}, marginal benefit 6–8)")
        # ASPECTS: at minimum 6–7 (borderline)
        aspects_min = self.config.get_threshold("evt_eligibility", "aspects_min")
        if (
            aspects_min is not None
            and case.aspects is not None
            and (aspects_min or 6) <= case.aspects <= 7
        ):
            factors.append(f"ASPECTS {case.aspects} (minimum {aspects_min or 6})")
        return factors

    def _collect_warnings(
        self,
        case: StrokeCase,
        tpa_elig: EligibilityResult,
        evt_elig: EligibilityResult,
    ) -> list[str]:
        """Collect all warnings for the case."""
        warnings = []

        for criterion in tpa_elig.criteria + evt_elig.criteria:
            if not criterion.met and criterion.reason:
                warnings.append(criterion.reason)

        if case.age and case.age > 80:
            warnings.append("Age >80: Increased bleeding risk with thrombolysis")

        if case.aspects and case.aspects < 6:
            warnings.append("Low ASPECTS: Reduced benefit from EVT expected")

        # eGFR warning for contrast-induced acute kidney injury (CI-AKI) risk
        egfr_threshold = self.config.get_threshold("imaging_safety", "egfr_ci_aki_threshold") or 30
        if case.egfr_ml_min is not None and case.egfr_ml_min < egfr_threshold:
            warnings.append(
                f"eGFR {case.egfr_ml_min:.1f} mL/min/1.73m² — increased contrast-induced AKI risk with CTA/CTP. "
                "Consider hydration, minimize contrast volume, or use non-contrast MRI if EVT-selection imaging needed."
            )

        # Posterior circulation stroke handling
        if case.posterior_circulation:
            pc_window = (
                self.config.get_threshold("evt_eligibility", "posterior_circulation_window_hours")
                or 24
            )
            warnings.append(
                "Posterior circulation stroke suspected — ASPECTS not applicable (use pc-ASPECTS or BATMAN score). "
                f"EVT time window may extend to {pc_window}h for basilar artery occlusion "
                "(BEST Trial; AHA/ASA 2026 guidelines). "
                "Consider advanced imaging (CTA/MRA) for vertebrobasilar assessment."
            )

        return warnings

    def _generate_explanation(
        self,
        case: StrokeCase,
        recommendation: TreatmentRecommendation,
        tpa_elig: EligibilityResult,
        evt_elig: EligibilityResult,
        benefits: dict[str, BenefitEstimate],
    ) -> tuple[str, list[str]]:
        """Generate human-readable explanation."""
        key_factors = []

        if case.lvo_probability and case.lvo_probability > 0.6:
            key_factors.append("High probability of large vessel occlusion")

        time_onset = case.time_since_onset_minutes
        if time_onset and time_onset <= 270:
            key_factors.append("Within IV tPA treatment window")

        if tpa_elig.eligible:
            key_factors.append("Eligible for IV thrombolysis")
        if evt_elig.eligible:
            key_factors.append("Eligible for mechanical thrombectomy")

        explanation = f"Recommendation: {recommendation.value}. "
        if benefits:
            best = max(benefits.values(), key=lambda x: x.expected_utility)
            explanation += f"Expected utility: {best.expected_utility:.2f}. "
        explanation += f"Key factors: {', '.join(key_factors)}."

        return explanation, key_factors

    def _create_conservative_decision(
        self,
        case: StrokeCase,
        reason: str,
        start_time: datetime,
    ) -> DecisionResult:
        """Create a conservative decision result."""
        processing_time = int((datetime.now() - start_time).total_seconds() * 1000)

        return DecisionResult(
            case_id=case.case_id,
            recommendation=TreatmentRecommendation.CONSERVATIVE,
            confidence=0.95,
            clinical_steps=[
                ClinicalStep(
                    step_number=1,
                    name="Conservative Management",
                    description=reason,
                    category="info",
                ),
            ],
            warnings=[reason],
            processing_time_ms=processing_time,
            explanation=reason,
            key_factors=[reason],
        )

    def evaluate_with_uncertainty(
        self,
        case: StrokeCase,
        n_samples: int = 500,
        seed: int | None = None,
    ) -> DecisionResult:
        """
        Evaluate treatment options with uncertainty quantification via Monte Carlo simulation.

        Args:
            case: The stroke case to evaluate
            n_samples: Number of Monte Carlo samples for uncertainty propagation (default 500)
            seed: Random seed for reproducibility (optional)

        Returns:
            DecisionResult with uncertainty_result populated. If abstention is recommended,
            the recommendation will be overridden to DEFER with low confidence.
        """
        # Lazy import to avoid circular dependencies
        from stroke_engine.decision.uncertainty_propagation import (
            check_abstention,
            classify_confidence_tier,
            monte_carlo_benefit_propagation,
            should_flag_for_specialist,
        )

        # Step 1: Get standard decision
        result = self.evaluate(case)

        # Step 2: Run Monte Carlo uncertainty propagation
        mc_result = monte_carlo_benefit_propagation(self, case, n_samples, seed)

        # Step 3: Check abstention, confidence tier, and specialist referral
        abstention_recommended = check_abstention(mc_result)
        confidence_tier_str = classify_confidence_tier(mc_result)
        specialist_referral_flagged = should_flag_for_specialist(mc_result)

        # Step 4: Build recommendation distribution
        recommendation_distribution: dict[str, int] = {}
        for rec in mc_result["mc_recommendations"]:
            rec_str = rec.value if hasattr(rec, "value") else str(rec)
            recommendation_distribution[rec_str] = recommendation_distribution.get(rec_str, 0) + 1

        # Step 5: Map confidence tier string to enum
        tier_mapping = {
            "auto_triage": ConfidenceTier.AUTO_TRIAGE,
            "clinician_review": ConfidenceTier.CLINICIAN_REVIEW,
            "specialist_referral": ConfidenceTier.SPECIALIST_REFERRAL,
        }
        confidence_tier = tier_mapping.get(confidence_tier_str, ConfidenceTier.CLINICIAN_REVIEW)

        # Step 6: Build UncertaintyResult
        uncertainty_result = UncertaintyResult(
            mean_utilities=mc_result["mean_utilities"],
            ci_lower=mc_result["ci_lower"],
            ci_upper=mc_result["ci_upper"],
            std_utilities=mc_result["std_utilities"],
            dominant_recommendation=mc_result["dominant_recommendation"],
            recommendation_stability=mc_result["recommendation_stability"],
            abstention_recommended=abstention_recommended,
            confidence_tier=confidence_tier,
            specialist_referral_flagged=specialist_referral_flagged,
            n_samples=mc_result["n_samples"],
            recommendation_distribution=recommendation_distribution,
        )

        # Step 7: Override recommendation if abstention is recommended
        if abstention_recommended:
            result.recommendation = TreatmentRecommendation.DEFER
            result.confidence_level = "low"

        # Step 8: Attach uncertainty result
        result.uncertainty_result = uncertainty_result

        return result


# Convenience function
def evaluate_case(case: StrokeCase) -> DecisionResult:
    """Evaluate a stroke case and return decision result."""
    engine = DecisionEngine()
    return engine.evaluate(case)
