"""
Post-stroke follow-up, secondary prevention, and outcome prediction engine.

Evaluates follow-up assessments at standard timepoints (30, 90, 365 days)
and generates alerts for:
  - Functional trajectory (mRS improving/stable/worsening)
  - Depression screening (PHQ-9 ≥10; Kroenke et al. 2001)
  - Cognitive impairment (MoCA <26; Nasreddine et al. 2005)
  - Falls risk (Berg Balance <45)
  - Dysphagia (failed water swallow → NPO + SLP referral)
  - Secondary prevention compliance (DAPT, statins, BP, DOACs)

Outcome prediction:
  - ASTRAL score (Ntaios et al. 2012, Stroke 43:1617-1622)
  - DRAGON score (Strbian et al. 2012, Stroke 43:2293-2297)
  - THRIVE score (Flint et al. 2010/2013)
  - PLAN score (O'Donnell et al. 2012, Arch Intern Med 172:1548-1556)
  - Exponential recovery model (Winters et al. 2015)
  - Trajectory class prediction (Lee et al. 2021)

References:
  - SPARCL: Amarenco et al. 2006, NEJM 355:549-559
  - CHANCE: Wang et al. 2013, NEJM 369:11-19
  - PHQ-9: Kroenke et al. 2001, J Gen Intern Med 16:606-613
  - MoCA: Nasreddine et al. 2005, J Am Geriatr Soc 53:695-699
"""

from __future__ import annotations

import logging
import math

from stroke_engine.core.config import get_clinical_config
from stroke_engine.core.models import (
    FollowUpAlert,
    FollowUpAssessment,
    FollowUpResult,
    FunctionalTrajectory,
    MedicationCompliance,
    MRSCategory,
    NIHSSSeverity,
    OutcomePrediction,
    ScheduledTimepoint,
    TrajectoryClass,
)

logger = logging.getLogger(__name__)


class FollowUpEngine:
    """Evaluates post-stroke follow-up assessments.

    Tracks functional recovery (mRS trajectory), screens for
    complications (depression, cognitive decline, falls), and
    monitors secondary prevention compliance.

    Args:
        config: Clinical configuration dict. If None, loads default.
    """

    VERSION = "0.1.0"

    # Standard follow-up timepoints (days post-stroke)
    TIMEPOINTS = [30, 90, 365]

    # mRS category descriptions (van Swieten et al. 1988, Stroke)
    MRS_DESCRIPTIONS = {
        0: "No symptoms",
        1: "No significant disability — carries out all usual duties",
        2: "Slight disability — unable to do all previous activities, independent",
        3: "Moderate disability — requires some help, walks without assistance",
        4: "Moderately severe — unable to walk or attend to bodily needs alone",
        5: "Severe — bedridden, incontinent, requires constant nursing",
        6: "Dead",
    }

    # NIHSS severity bands
    NIHSS_BANDS = [
        (0, 0, NIHSSSeverity.NONE),
        (1, 4, NIHSSSeverity.MINOR),
        (5, 15, NIHSSSeverity.MODERATE),
        (16, 20, NIHSSSeverity.MODERATE_SEVERE),
        (21, 42, NIHSSSeverity.SEVERE),
    ]

    # Barthel Index dependency levels
    BARTHEL_LEVELS = [
        (0, 20, "total_dependence"),
        (21, 60, "severe_dependence"),
        (61, 90, "moderate_dependence"),
        (91, 99, "slight_dependence"),
        (100, 100, "independent"),
    ]

    # BP target post-acute (SPRINT, SPS3)
    BP_TARGET_SBP = 130
    BP_TARGET_DBP = 80

    def __init__(self, config: dict | None = None) -> None:
        if config is None:
            full = get_clinical_config()
            self._config = full.get("followup", {})
        else:
            self._config = config

    def classify_mrs(self, score: int) -> MRSCategory:
        """Classify mRS score into functional outcome category."""
        if score <= 0:
            return MRSCategory.NO_SYMPTOMS
        if score <= 2:
            return MRSCategory.INDEPENDENT
        if score <= 3:
            return MRSCategory.DEPENDENT_WALKING
        if score <= 5:
            return MRSCategory.DEPENDENT_SEVERE
        return MRSCategory.DEAD

    def classify_nihss(self, score: int) -> NIHSSSeverity:
        """Classify NIHSS score into severity band."""
        for low, high, severity in self.NIHSS_BANDS:
            if low <= score <= high:
                return severity
        return NIHSSSeverity.SEVERE

    def classify_barthel(self, score: int) -> str:
        """Classify Barthel Index into dependency level."""
        for low, high, level in self.BARTHEL_LEVELS:
            if low <= score <= high:
                return level
        return "unknown"

    def detect_trajectory(
        self, current_mrs: int, previous_assessments: list[FollowUpAssessment]
    ) -> FunctionalTrajectory:
        """Determine mRS trajectory from prior assessments.

        Compares current mRS to the most recent previous assessment.
        Improving = lower mRS, worsening = higher mRS, stable = same.
        """
        if not previous_assessments:
            return FunctionalTrajectory.BASELINE

        # Sort by days_post_stroke descending, take most recent
        sorted_prev = sorted(previous_assessments, key=lambda a: a.days_post_stroke, reverse=True)
        prev_mrs = sorted_prev[0].mrs_score
        if current_mrs < prev_mrs:
            return FunctionalTrajectory.IMPROVING
        if current_mrs > prev_mrs:
            return FunctionalTrajectory.WORSENING
        return FunctionalTrajectory.STABLE

    def check_depression(self, phq9_score: int | None) -> FollowUpAlert | None:
        """Screen for post-stroke depression (PHQ-9 ≥10).

        33% of stroke patients develop depression within the first year.
        SSRIs are safe post-stroke (Kroenke et al. 2001).
        """
        if phq9_score is None:
            return None
        if phq9_score >= 20:
            return FollowUpAlert(
                category="depression",
                severity="critical",
                message=f"PHQ-9 score {phq9_score}: severe depression — urgent psychiatric referral",
                threshold="PHQ-9 ≥20",
                source="Kroenke et al. 2001",
            )
        if phq9_score >= 15:
            return FollowUpAlert(
                category="depression",
                severity="high",
                message=f"PHQ-9 score {phq9_score}: moderately severe depression — consider SSRI + referral",
                threshold="PHQ-9 ≥15",
                source="Kroenke et al. 2001",
            )
        if phq9_score >= 10:
            return FollowUpAlert(
                category="depression",
                severity="moderate",
                message=f"PHQ-9 score {phq9_score}: moderate depression — consider SSRI treatment",
                threshold="PHQ-9 ≥10",
                source="Kroenke et al. 2001",
            )
        return None

    def check_cognitive(self, moca_score: int | None) -> FollowUpAlert | None:
        """Screen for post-stroke cognitive impairment (MoCA <26).

        MoCA is more sensitive than MMSE for vascular cognitive impairment
        (Nasreddine et al. 2005).
        """
        if moca_score is None:
            return None
        if moca_score < 18:
            return FollowUpAlert(
                category="cognitive",
                severity="high",
                message=f"MoCA score {moca_score}: severe cognitive impairment — neuropsychological referral",
                threshold="MoCA <18",
                source="Nasreddine et al. 2005",
            )
        if moca_score < 26:
            return FollowUpAlert(
                category="cognitive",
                severity="moderate",
                message=f"MoCA score {moca_score}: cognitive impairment detected — further evaluation recommended",
                threshold="MoCA <26",
                source="Nasreddine et al. 2005",
            )
        return None

    def check_falls_risk(self, berg_score: int | None) -> FollowUpAlert | None:
        """Screen for falls risk (Berg Balance Scale <45)."""
        if berg_score is None:
            return None
        if berg_score < 21:
            return FollowUpAlert(
                category="falls",
                severity="high",
                message=f"Berg Balance score {berg_score}: high falls risk — wheelchair level, close supervision",
                threshold="Berg <21",
                source="Berg et al. 1992",
            )
        if berg_score < 45:
            return FollowUpAlert(
                category="falls",
                severity="moderate",
                message=f"Berg Balance score {berg_score}: increased falls risk — assistive device + PT referral",
                threshold="Berg <45",
                source="Berg et al. 1992",
            )
        return None

    def check_dysphagia(self, swallow_passed: bool | None) -> FollowUpAlert | None:
        """Screen for dysphagia (water swallow test failure)."""
        if swallow_passed is None:
            return None
        if not swallow_passed:
            return FollowUpAlert(
                category="dysphagia",
                severity="high",
                message="Water swallow test FAILED — NPO, SLP referral for formal assessment",
                threshold="Failed water swallow",
                source="AHA/ASA 2019",
            )
        return None

    def check_secondary_prevention(self, assessment: FollowUpAssessment) -> list[FollowUpAlert]:
        """Check secondary prevention medication compliance.

        Monitors adherence to evidence-based secondary prevention:
          - Antiplatelet or anticoagulation (AF → DOAC; non-AF → DAPT then mono)
          - Statin (atorvastatin 80mg, LDL <1.8 mmol/L; SPARCL 2006)
          - Antihypertensive (target <130/80; SPRINT, SPS3)
        """
        alerts: list[FollowUpAlert] = []

        # Antiplatelet / anticoagulation
        if not assessment.on_anticoagulation and not assessment.on_antiplatelet:
            alerts.append(
                FollowUpAlert(
                    category="medication",
                    severity="high",
                    message="No antithrombotic therapy — patient should be on antiplatelet or anticoagulant",
                    threshold="Discharge on antithrombotics >95%",
                    source="AHA/ASA 2019; GWTG-S quality measure",
                )
            )

        # Statin
        if not assessment.on_statin:
            alerts.append(
                FollowUpAlert(
                    category="medication",
                    severity="moderate",
                    message="Not on statin — high-dose atorvastatin recommended (SPARCL: NNT=46 over 5 years)",
                    threshold="Discharge on statins >85%",
                    source="SPARCL (Amarenco et al. 2006)",
                )
            )

        # BP control
        if assessment.bp_systolic is not None and assessment.bp_diastolic is not None:
            if (
                assessment.bp_systolic > self.BP_TARGET_SBP
                or assessment.bp_diastolic > self.BP_TARGET_DBP
            ):
                alerts.append(
                    FollowUpAlert(
                        category="blood_pressure",
                        severity="moderate",
                        message=(
                            f"BP {assessment.bp_systolic}/{assessment.bp_diastolic} mmHg "
                            f"above target <{self.BP_TARGET_SBP}/{self.BP_TARGET_DBP} — "
                            "review antihypertensive regimen"
                        ),
                        threshold=f"<{self.BP_TARGET_SBP}/{self.BP_TARGET_DBP} mmHg",
                        source="SPRINT; SPS3",
                    )
                )
            if not assessment.on_antihypertensive and assessment.bp_systolic >= 140:
                alerts.append(
                    FollowUpAlert(
                        category="medication",
                        severity="high",
                        message="Hypertensive and not on antihypertensive — initiate treatment",
                        threshold="SBP ≥140 without treatment",
                        source="AHA/ASA 2019",
                    )
                )

        # Medication adherence
        if assessment.medication_adherence == "poor":
            alerts.append(
                FollowUpAlert(
                    category="adherence",
                    severity="high",
                    message="Poor medication adherence — consider pill organiser, family education, simplified regimen",
                    threshold="Self-reported poor adherence",
                    source="AHA/ASA 2019",
                )
            )
        elif assessment.medication_adherence == "partial":
            alerts.append(
                FollowUpAlert(
                    category="adherence",
                    severity="moderate",
                    message="Partial medication adherence — reinforce importance, identify barriers",
                    threshold="Self-reported partial adherence",
                    source="AHA/ASA 2019",
                )
            )

        return alerts

    def classify_medication_compliance(
        self, assessment: FollowUpAssessment
    ) -> MedicationCompliance:
        """Classify overall medication compliance status."""
        on_count = sum(
            [
                assessment.on_anticoagulation or assessment.on_antiplatelet,
                assessment.on_statin,
                assessment.on_antihypertensive,
            ]
        )
        if on_count >= 3 and assessment.medication_adherence == "good":
            return MedicationCompliance.FULL
        if on_count >= 2 and assessment.medication_adherence != "poor":
            return MedicationCompliance.PARTIAL
        return MedicationCompliance.NON_COMPLIANT

    # ------------------------------------------------------------------
    # Clinical Outcome Prediction Scores
    # ------------------------------------------------------------------

    def compute_astral(
        self,
        age: int,
        nihss: int,
        onset_to_admission_hours: float,
        visual_field_deficit: bool = False,
        glucose_mmol: float | None = None,
        consciousness: str = "alert",
    ) -> int:
        """Compute ASTRAL score (0-49) predicting mRS 3-6 at 90 days.

        Source: Ntaios et al. 2012, Stroke 43:1617-1622.
        AUC 0.89-0.93 in derivation/validation cohorts.

        Args:
            age: Patient age in years.
            nihss: NIHSS score (0-42).
            onset_to_admission_hours: Hours from onset to hospital admission.
            visual_field_deficit: Whether visual field defect is present.
            glucose_mmol: Acute glucose in mmol/L (None if unavailable).
            consciousness: "alert", "drowsy", or "unconscious".

        Returns:
            ASTRAL score (0-49).
        """
        score = 0

        # Age component (0-14 points): floor(age / 5) capped at 14
        score += min(age // 5, 14)

        # Severity/NIHSS component (0-24 points): direct NIHSS capped at 24
        # ASTRAL uses raw NIHSS values mapped to 0-24 range
        score += min(nihss, 24)

        # Time from onset to admission (0-3 points)
        if onset_to_admission_hours <= 3:
            score += 0
        elif onset_to_admission_hours <= 6:
            score += 1
        elif onset_to_admission_hours <= 12:
            score += 2
        else:
            score += 3

        # Range of visual field deficit (0-2 points)
        if visual_field_deficit:
            score += 2

        # Acute glucose (0-3 points)
        if glucose_mmol is not None:
            glucose_mg_dl = glucose_mmol * 18.0
            if glucose_mg_dl <= 131:
                score += 0
            elif glucose_mg_dl <= 175:
                score += 1
            elif glucose_mg_dl <= 250:
                score += 2
            else:
                score += 3

        # Level of consciousness (0-3 points)
        consciousness_lower = consciousness.lower()
        if consciousness_lower in ("drowsy", "somnolent"):
            score += 1
        elif consciousness_lower in ("unconscious", "coma", "comatose"):
            score += 3

        return score

    def compute_dragon(
        self,
        dense_artery_sign: bool = False,
        mrs_baseline: int = 0,
        age: int = 50,
        glucose_mmol: float | None = None,
        onset_to_treatment_minutes: int = 180,
        nihss: int = 0,
    ) -> int:
        """Compute DRAGON score (0-10) predicting mRS 5-6 after IV tPA.

        Source: Strbian et al. 2012, Stroke 43:2293-2297.
        AUC 0.84 for poor outcome after thrombolysis.

        Args:
            dense_artery_sign: Hyperdense artery on CT.
            mrs_baseline: Pre-stroke mRS (0-5).
            age: Patient age in years.
            glucose_mmol: Admission glucose in mmol/L.
            onset_to_treatment_minutes: Time from onset to tPA.
            nihss: Admission NIHSS.

        Returns:
            DRAGON score (0-10).
        """
        score = 0

        # Dense artery sign (+2)
        if dense_artery_sign:
            score += 2

        # Pre-stroke mRS > 1 (+1)
        if mrs_baseline > 1:
            score += 1

        # Age
        if age >= 80:
            score += 2
        elif age >= 65:
            score += 1

        # Glucose > 8 mmol/L (144 mg/dL) (+1)
        if glucose_mmol is not None and glucose_mmol > 8.0:
            score += 1

        # Onset-to-treatment ≤ 90 minutes (+1)
        if onset_to_treatment_minutes <= 90:
            score += 1

        # NIHSS
        if nihss >= 15:
            score += 3
        elif nihss >= 10:
            score += 2
        elif nihss >= 5:
            score += 1

        return score

    def compute_thrive(
        self,
        age: int,
        nihss: int,
        hypertension: bool = False,
        diabetes: bool = False,
        atrial_fibrillation: bool = False,
    ) -> int:
        """Compute THRIVE score (0-9) predicting outcome after EVT.

        Source: Flint et al. 2010, AJNR 31:1192-1196.
        AUC 0.71-0.76 for mRS 0-2 after endovascular treatment.

        Args:
            age: Patient age in years.
            nihss: Admission NIHSS.
            hypertension: History of hypertension.
            diabetes: History of diabetes mellitus.
            atrial_fibrillation: History of atrial fibrillation.

        Returns:
            THRIVE score (0-9).
        """
        score = 0

        # NIHSS component (0-4 points)
        if nihss >= 21:
            score += 4
        elif nihss >= 16:
            score += 3
        elif nihss >= 11:
            score += 2

        # Age component (0-2 points)
        if age >= 80:
            score += 2
        elif age >= 60:
            score += 1

        # Comorbidities (0-3 points)
        if hypertension:
            score += 1
        if diabetes:
            score += 1
        if atrial_fibrillation:
            score += 1

        return score

    def compute_plan(
        self,
        mrs_baseline: int = 0,
        consciousness: str = "alert",
        age: int = 50,
        nihss: int = 0,
    ) -> int:
        """Compute PLAN score (0-11) predicting 1-year mortality.

        Source: O'Donnell et al. 2012, Arch Intern Med 172:1548-1556.
        C-statistic 0.83 for mortality prediction.

        Args:
            mrs_baseline: Pre-stroke mRS (0-5).
            consciousness: "alert", "drowsy", or "unconscious".
            age: Patient age in years.
            nihss: Admission NIHSS (0-42).

        Returns:
            PLAN score (0-11).
        """
        score = 0

        # Preadmission disability (0-2 points)
        if mrs_baseline >= 3:
            score += 2
        elif mrs_baseline >= 1:
            score += 1

        # Level of consciousness (0-2 points)
        consciousness_lower = consciousness.lower()
        if consciousness_lower in ("unconscious", "coma", "comatose"):
            score += 2
        elif consciousness_lower in ("drowsy", "somnolent"):
            score += 1

        # Age (0-3 points)
        if age >= 85:
            score += 3
        elif age >= 75:
            score += 2
        elif age >= 65:
            score += 1

        # NIHSS severity (0-4 points)
        if nihss >= 20:
            score += 4
        elif nihss >= 15:
            score += 3
        elif nihss >= 10:
            score += 2
        elif nihss >= 5:
            score += 1

        return score

    # ------------------------------------------------------------------
    # Recovery Trajectory Prediction
    # ------------------------------------------------------------------

    def predict_recovery_trajectory(
        self,
        mrs_baseline: int,
        nihss: int | None = None,
        age: int | None = None,
    ) -> TrajectoryClass:
        """Predict recovery trajectory class from baseline features.

        Based on Lee et al. 2021 (4 trajectory classes):
        - Fast/complete recovery (40%): mRS drops 2+ by day 30
        - Moderate plateau (35%): mRS drops 1, plateaus by day 90
        - Minimal improvement (15%): mRS drops 0-1 over 365 days
        - Decline/death (10%): mRS increases

        Args:
            mrs_baseline: Initial mRS score at presentation.
            nihss: Baseline NIHSS (if available).
            age: Patient age (if available).

        Returns:
            Predicted TrajectoryClass.
        """
        # Use NIHSS if available, otherwise estimate from mRS
        severity = nihss if nihss is not None else mrs_baseline * 5
        patient_age = age if age is not None else 65

        # Dead patients cannot recover
        if mrs_baseline >= 6:
            return TrajectoryClass.DECLINE

        # Classification based on severity and age
        if severity <= 5 and patient_age < 70:
            return TrajectoryClass.FAST_RECOVERY
        elif severity <= 5 and patient_age >= 70:
            return TrajectoryClass.MODERATE_PLATEAU
        elif severity <= 15:
            if patient_age < 75:
                return TrajectoryClass.MODERATE_PLATEAU
            else:
                return TrajectoryClass.MINIMAL_IMPROVEMENT
        else:
            # NIHSS > 15
            if patient_age >= 75:
                return TrajectoryClass.DECLINE
            elif patient_age >= 65:
                return TrajectoryClass.MINIMAL_IMPROVEMENT
            else:
                return TrajectoryClass.MINIMAL_IMPROVEMENT

    def predict_mrs_at_time(
        self,
        mrs_baseline: int,
        days: int,
        nihss: int | None = None,
        age: int | None = None,
    ) -> tuple[int, float]:
        """Predict mRS at a given timepoint using exponential recovery model.

        Based on Winters et al. 2015 (R²=0.93):
            predicted_mrs(t) = mrs_final + (mrs_baseline - mrs_final) × e^(-t/τ)

        Where τ (time constant) is estimated from baseline severity and the
        final mRS is estimated from trajectory class.

        Args:
            mrs_baseline: Initial mRS score.
            days: Days post-stroke to predict.
            nihss: Baseline NIHSS (if available).
            age: Patient age (if available).

        Returns:
            Tuple of (predicted_mrs_integer, recovery_time_constant_days).
        """
        trajectory = self.predict_recovery_trajectory(mrs_baseline, nihss, age)

        # Estimate final mRS and time constant based on trajectory class
        if trajectory == TrajectoryClass.FAST_RECOVERY:
            mrs_final = max(0, mrs_baseline - 3)
            tau = 30.0  # Fast recovery, tau ~30 days
        elif trajectory == TrajectoryClass.MODERATE_PLATEAU:
            mrs_final = max(0, mrs_baseline - 1)
            tau = 60.0  # Moderate recovery, tau ~60 days
        elif trajectory == TrajectoryClass.MINIMAL_IMPROVEMENT:
            mrs_final = max(0, mrs_baseline - 1) if mrs_baseline > 0 else 0
            tau = 180.0  # Slow recovery, tau ~180 days
        else:  # DECLINE
            # No recovery — mRS stays same or increases
            mrs_final = min(6, mrs_baseline + 1)
            tau = 365.0  # Not meaningful for decline

        if trajectory == TrajectoryClass.DECLINE:
            predicted = mrs_final
        else:
            predicted_float = mrs_final + (mrs_baseline - mrs_final) * math.exp(-days / tau)
            predicted = round(predicted_float)

        # Clamp to valid mRS range
        predicted = max(0, min(6, predicted))

        return predicted, tau

    def compute_outcome_prediction(
        self,
        assessment: FollowUpAssessment,
        nihss: int | None = None,
        age: int | None = None,
        consciousness: str = "alert",
        onset_to_admission_hours: float | None = None,
        visual_field_deficit: bool = False,
        glucose_mmol: float | None = None,
        dense_artery_sign: bool = False,
        onset_to_treatment_minutes: int | None = None,
        mrs_baseline: int | None = None,
        hypertension: bool = False,
        diabetes: bool = False,
        atrial_fibrillation: bool = False,
    ) -> OutcomePrediction:
        """Compute all available outcome prediction scores.

        Computes whichever clinical scores have sufficient data available,
        plus trajectory prediction from baseline features.

        Args:
            assessment: Current follow-up assessment.
            nihss: Admission NIHSS (needed for ASTRAL, DRAGON, THRIVE, PLAN).
            age: Patient age.
            consciousness: Level of consciousness.
            onset_to_admission_hours: For ASTRAL time component.
            visual_field_deficit: For ASTRAL.
            glucose_mmol: Admission glucose for ASTRAL/DRAGON.
            dense_artery_sign: For DRAGON.
            onset_to_treatment_minutes: For DRAGON.
            mrs_baseline: Pre-stroke mRS.
            hypertension: For THRIVE.
            diabetes: For THRIVE.
            atrial_fibrillation: For THRIVE.

        Returns:
            OutcomePrediction with all computable scores and trajectory.
        """
        scores_computed: list[str] = []
        scores_unavailable: dict[str, str] = {}

        astral_score = None
        astral_pct = None
        dragon_score = None
        dragon_pct = None
        thrive_score = None
        thrive_pct = None
        plan_score = None
        plan_pct = None

        effective_nihss = nihss if nihss is not None else assessment.nihss_score
        effective_age = age
        effective_mrs = mrs_baseline if mrs_baseline is not None else 0

        # ASTRAL: requires age, NIHSS, onset time
        if (
            effective_nihss is not None
            and effective_age is not None
            and onset_to_admission_hours is not None
        ):
            astral_score = self.compute_astral(
                age=effective_age,
                nihss=effective_nihss,
                onset_to_admission_hours=onset_to_admission_hours,
                visual_field_deficit=visual_field_deficit,
                glucose_mmol=glucose_mmol,
                consciousness=consciousness,
            )
            # Approximate probability from ASTRAL (logistic mapping)
            # Based on Ntaios et al. 2012 supplementary data
            astral_pct = round(100 / (1 + math.exp(-(astral_score - 20) / 5)), 1)
            scores_computed.append("ASTRAL")
        else:
            missing = []
            if effective_nihss is None:
                missing.append("NIHSS")
            if effective_age is None:
                missing.append("age")
            if onset_to_admission_hours is None:
                missing.append("onset-to-admission time")
            scores_unavailable["ASTRAL"] = f"Missing: {', '.join(missing)}"

        # DRAGON: requires NIHSS, specific to tPA patients
        if (
            effective_nihss is not None
            and effective_age is not None
            and onset_to_treatment_minutes is not None
        ):
            dragon_score = self.compute_dragon(
                dense_artery_sign=dense_artery_sign,
                mrs_baseline=effective_mrs,
                age=effective_age,
                glucose_mmol=glucose_mmol,
                onset_to_treatment_minutes=onset_to_treatment_minutes,
                nihss=effective_nihss,
            )
            # Approximate probability (Strbian et al. 2012 Table 3)
            dragon_pct = round(100 / (1 + math.exp(-(dragon_score - 4) / 1.5)), 1)
            scores_computed.append("DRAGON")
        else:
            missing = []
            if effective_nihss is None:
                missing.append("NIHSS")
            if effective_age is None:
                missing.append("age")
            if onset_to_treatment_minutes is None:
                missing.append("onset-to-treatment time")
            scores_unavailable["DRAGON"] = f"Missing: {', '.join(missing)}"

        # THRIVE: requires age and NIHSS
        if effective_nihss is not None and effective_age is not None:
            thrive_score = self.compute_thrive(
                age=effective_age,
                nihss=effective_nihss,
                hypertension=hypertension,
                diabetes=diabetes,
                atrial_fibrillation=atrial_fibrillation,
            )
            # Good outcome probability (inverse — THRIVE predicts poor outcome)
            # Higher THRIVE = worse outcome
            thrive_pct = round(100 / (1 + math.exp((thrive_score - 4) / 1.5)), 1)
            scores_computed.append("THRIVE")
        else:
            missing = []
            if effective_nihss is None:
                missing.append("NIHSS")
            if effective_age is None:
                missing.append("age")
            scores_unavailable["THRIVE"] = f"Missing: {', '.join(missing)}"

        # PLAN: requires consciousness, age, NIHSS
        if effective_nihss is not None and effective_age is not None:
            plan_score = self.compute_plan(
                mrs_baseline=effective_mrs,
                consciousness=consciousness,
                age=effective_age,
                nihss=effective_nihss,
            )
            # Mortality probability (O'Donnell et al. 2012 Table 4)
            plan_pct = round(100 / (1 + math.exp(-(plan_score - 5) / 2)), 1)
            scores_computed.append("PLAN")
        else:
            missing = []
            if effective_nihss is None:
                missing.append("NIHSS")
            if effective_age is None:
                missing.append("age")
            scores_unavailable["PLAN"] = f"Missing: {', '.join(missing)}"

        # Recovery trajectory prediction
        predicted_trajectory = None
        predicted_mrs_90d = None
        predicted_mrs_365d = None
        tau = None

        if assessment.mrs_score is not None:
            predicted_trajectory = self.predict_recovery_trajectory(
                mrs_baseline=assessment.mrs_score,
                nihss=effective_nihss,
                age=effective_age,
            )
            predicted_mrs_90d, tau = self.predict_mrs_at_time(
                mrs_baseline=assessment.mrs_score,
                days=90,
                nihss=effective_nihss,
                age=effective_age,
            )
            predicted_mrs_365d, _ = self.predict_mrs_at_time(
                mrs_baseline=assessment.mrs_score,
                days=365,
                nihss=effective_nihss,
                age=effective_age,
            )

        return OutcomePrediction(
            astral_score=astral_score,
            astral_poor_outcome_pct=astral_pct,
            dragon_score=dragon_score,
            dragon_poor_outcome_pct=dragon_pct,
            thrive_score=thrive_score,
            thrive_good_outcome_pct=thrive_pct,
            plan_score=plan_score,
            plan_mortality_pct=plan_pct,
            predicted_trajectory=predicted_trajectory,
            predicted_mrs_90d=predicted_mrs_90d,
            predicted_mrs_365d=predicted_mrs_365d,
            recovery_time_constant_days=tau,
            scores_computed=scores_computed,
            scores_unavailable=scores_unavailable,
        )

    def get_next_timepoint(self, days_post_stroke: int) -> ScheduledTimepoint | None:
        """Determine the next standard follow-up timepoint.

        Standard schedule: 30, 90, 365 days post-stroke.
        """
        for tp in self.TIMEPOINTS:
            if days_post_stroke < tp:
                return ScheduledTimepoint(
                    days=tp,
                    label=f"{tp}-day follow-up",
                    assessments=self._assessments_for_timepoint(tp),
                )
        return None

    def _assessments_for_timepoint(self, days: int) -> list[str]:
        """Return which assessments are recommended at each timepoint."""
        base = ["mRS", "NIHSS", "medication review", "BP"]
        if days >= 30:
            base.extend(["PHQ-9", "water swallow"])
        if days >= 90:
            base.extend(["MoCA", "Barthel Index", "Berg Balance"])
        return base

    def evaluate(
        self,
        assessment: FollowUpAssessment,
        previous_assessments: list[FollowUpAssessment] | None = None,
    ) -> FollowUpResult:
        """Evaluate a follow-up assessment and generate alerts.

        Args:
            assessment: Current follow-up assessment data.
            previous_assessments: Prior assessments for trajectory detection.

        Returns:
            FollowUpResult with trajectory, alerts, compliance, and next steps.
        """
        if previous_assessments is None:
            previous_assessments = []

        alerts: list[FollowUpAlert] = []

        # Functional classification
        mrs_category = self.classify_mrs(assessment.mrs_score)
        nihss_severity = (
            self.classify_nihss(assessment.nihss_score)
            if assessment.nihss_score is not None
            else None
        )
        barthel_level = (
            self.classify_barthel(assessment.barthel_index)
            if assessment.barthel_index is not None
            else None
        )

        # Trajectory
        trajectory = self.detect_trajectory(assessment.mrs_score, previous_assessments)

        # Worsening trajectory alert
        if trajectory == FunctionalTrajectory.WORSENING:
            alerts.append(
                FollowUpAlert(
                    category="trajectory",
                    severity="high",
                    message=(
                        f"mRS worsening: {previous_assessments[-1].mrs_score if previous_assessments else '?'} → "
                        f"{assessment.mrs_score} — investigate cause (recurrent stroke, infection, deconditioning)"
                    ),
                    threshold="mRS increase from previous assessment",
                    source="AHA/ASA 2019",
                )
            )

        # Complication screening
        depression_alert = self.check_depression(assessment.phq9_score)
        if depression_alert:
            alerts.append(depression_alert)

        cognitive_alert = self.check_cognitive(assessment.moca_score)
        if cognitive_alert:
            alerts.append(cognitive_alert)

        falls_alert = self.check_falls_risk(assessment.berg_balance_score)
        if falls_alert:
            alerts.append(falls_alert)

        dysphagia_alert = self.check_dysphagia(assessment.swallow_passed)
        if dysphagia_alert:
            alerts.append(dysphagia_alert)

        # Secondary prevention
        prevention_alerts = self.check_secondary_prevention(assessment)
        alerts.extend(prevention_alerts)

        # Compliance
        medication_compliance = self.classify_medication_compliance(assessment)

        # Next timepoint
        next_timepoint = self.get_next_timepoint(assessment.days_post_stroke)

        return FollowUpResult(
            assessment_id=assessment.assessment_id,
            patient_id=assessment.patient_id,
            days_post_stroke=assessment.days_post_stroke,
            mrs_score=assessment.mrs_score,
            mrs_category=mrs_category,
            mrs_description=self.MRS_DESCRIPTIONS.get(assessment.mrs_score, ""),
            nihss_severity=nihss_severity,
            barthel_level=barthel_level,
            trajectory=trajectory,
            alerts=alerts,
            alert_count=len(alerts),
            high_priority_count=sum(1 for a in alerts if a.severity in ("high", "critical")),
            medication_compliance=medication_compliance,
            next_timepoint=next_timepoint,
            guidelines_referenced=[
                "AHA/ASA 2019",
                "SPARCL (Amarenco 2006)",
                "CHANCE (Wang 2013)",
                "Kroenke 2001 (PHQ-9)",
                "Nasreddine 2005 (MoCA)",
            ],
            engine_version=self.VERSION,
        )


def evaluate_followup(
    assessment: FollowUpAssessment,
    previous_assessments: list[FollowUpAssessment] | None = None,
) -> FollowUpResult:
    """Module-level convenience function."""
    engine = FollowUpEngine()
    return engine.evaluate(assessment, previous_assessments)


def predict_outcome(
    assessment: FollowUpAssessment,
    nihss: int | None = None,
    age: int | None = None,
    consciousness: str = "alert",
    onset_to_admission_hours: float | None = None,
    **kwargs,
) -> OutcomePrediction:
    """Module-level convenience function for outcome prediction."""
    engine = FollowUpEngine()
    return engine.compute_outcome_prediction(
        assessment=assessment,
        nihss=nihss,
        age=age,
        consciousness=consciousness,
        onset_to_admission_hours=onset_to_admission_hours,
        **kwargs,
    )
