"""
Core domain models for the Stroke Decision Engine.

All models use Pydantic v2 for validation and serialization.
Clinical parameters are validated against evidence-based ranges.

Models cover three operating modes:
  - Standard: Full decision engine for tertiary hospitals
  - Triage: Simplified mobile/prehospital triage (LAMS/RACE/FAST)
  - Telestroke: Hub-and-spoke remote consultation with specialist override
"""

from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class StrokeSeverity(str, Enum):
    """Stroke severity classification based on NIHSS score."""

    MINOR = "minor"  # NIHSS 0-4
    MODERATE = "moderate"  # NIHSS 5-15
    MODERATE_SEVERE = "moderate_severe"  # NIHSS 16-20
    SEVERE = "severe"  # NIHSS 21-42


class CenterType(str, Enum):
    """Stroke center capability level."""

    PRIMARY = "primary"  # Can give tPA
    THROMBECTOMY_CAPABLE = "thrombectomy"  # Can do EVT
    COMPREHENSIVE = "comprehensive"  # Full stroke center


class FacilityTier(str, Enum):
    """South African public health facility tier.

    Maps to the four-tier system described in the literature review (Section 2.2.4).
    """

    PHC = "phc"  # Primary Health Clinic — no imaging, no thrombolysis
    DISTRICT = "district"  # District hospital — may lack CT, medical officers
    REGIONAL = "regional"  # Regional hospital — CT available, limited specialist
    TERTIARY = "tertiary"  # Tertiary / academic — full stroke capability


class FacilityProfile(BaseModel):
    """
    Facility-specific capabilities and performance targets.

    Enables per-facility customization of quality metrics and transfer decisions.
    Used by TransferEngine and analytics to account for facility-specific constraints.
    """

    facility_id: str = Field(description="Unique facility identifier")
    facility_name: str = Field(description="Human-readable facility name")
    tier: FacilityTier = Field(description="Facility tier classification")

    # Quality targets (minutes)
    dtn_target_minutes: int = Field(
        default=60,
        ge=20,
        le=120,
        description="Door-to-needle target (AHA Mission Lifeline 60 min goal)",
    )
    dtp_target_minutes: int | None = Field(
        default=None,
        ge=45,
        le=180,
        description="Door-to-puncture target for EVT-capable facilities (AHA 90 min goal)",
    )

    # Imaging capabilities
    ct_available: bool = Field(default=True, description="Non-contrast CT available")
    cta_available: bool = Field(default=False, description="CT angiography available")
    ctp_available: bool = Field(
        default=False, description="CT perfusion imaging available for extended-window selection"
    )
    mri_available: bool = Field(
        default=False, description="MRI (DWI-FLAIR) available for wake-up stroke assessment"
    )

    # Treatment capabilities
    evt_capable: bool = Field(
        default=False, description="Facility can perform endovascular thrombectomy"
    )
    tpa_available: bool = Field(
        default=True, description="IV thrombolysis (tPA/tenecteplase) available"
    )
    neurosurgeon_available: bool = Field(
        default=False, description="Neurosurgeon available for hemorrhage management"
    )

    # Transfer logistics (optional — used for mothership vs drip-and-ship routing)
    transfer_to_nearest_evt_minutes: int | None = Field(
        None, ge=0, description="Estimated transfer time to nearest EVT-capable facility"
    )


class TreatmentRecommendation(str, Enum):
    """Possible treatment recommendations."""

    TPA_ONLY = "tpa_only"
    EVT_ONLY = "evt_only"
    BRIDGING = "bridging"  # tPA then EVT
    CONSERVATIVE = "conservative"
    DEFER = "defer"  # Insufficient confidence, defer to clinician


class ConfidenceTier(str, Enum):
    """Telestroke workflow confidence tier for uncertainty-aware routing.

    Based on Monte Carlo recommendation stability:
    - AUTO_TRIAGE: >=95% MC samples agree — automated triage acceptable
    - CLINICIAN_REVIEW: 80-95% agree — clinician should verify
    - SPECIALIST_REFERRAL: <80% agree — route to hub specialist
    """

    AUTO_TRIAGE = "auto_triage"
    CLINICIAN_REVIEW = "clinician_review"
    SPECIALIST_REFERRAL = "specialist_referral"


class TriageUrgency(str, Enum):
    """Urgency level for triage destination recommendation."""

    EMERGENT = "emergent"  # Immediate transfer to EVT-capable centre
    URGENT = "urgent"  # Urgent transfer to nearest stroke centre
    ROUTINE = "routine"  # Standard referral pathway
    OBSERVE = "observe"  # Observe at current facility


class TelestrokeSessionStatus(str, Enum):
    """Status of a telestroke consultation session."""

    INITIATED = "initiated"  # Spoke has requested consultation
    CONNECTED = "connected"  # Hub specialist has joined
    ASSESSING = "assessing"  # Active assessment in progress
    DECISION_MADE = "decision_made"  # Specialist has given recommendation
    COMPLETED = "completed"  # Session formally closed
    ABANDONED = "abandoned"  # Session ended without completion


class TransferRecommendation(str, Enum):
    """Transfer decision outcomes."""

    TRANSFER_FOR_EVT = "transfer_for_evt"  # Transfer to EVT centre
    TREAT_AND_TRANSFER = "treat_and_transfer"  # tPA here, then transfer
    TREAT_IN_PLACE = "treat_in_place"  # Treat at current facility, no transfer
    NOT_INDICATED = "not_indicated"  # Transfer not beneficial given time/distance


class StrokeCase(BaseModel):
    """
    Complete stroke case representation.

    All fields are validated against clinically reasonable ranges.
    This model serves as the input to the decision engine.
    """

    # Identifiers
    case_id: UUID = Field(default_factory=uuid4)
    study_uid: str | None = Field(None, description="DICOM Study Instance UID")

    # Timing (critical for stroke decisions)
    created_at: datetime = Field(default_factory=datetime.now)
    last_known_well: datetime | None = Field(
        None, description="Last time patient was known to be neurologically normal"
    )
    symptom_onset: datetime | None = Field(
        None, description="Time when stroke symptoms were first noticed"
    )
    arrival_time: datetime | None = Field(None, description="Time of arrival at hospital")
    imaging_time: datetime | None = Field(None, description="Time NCCT was acquired")
    onset_unknown: bool = Field(
        False,
        description="True if symptom onset time is unknown (wake-up, found down, etc.)",
    )
    wake_up_stroke: bool = Field(
        False,
        description="True if patient woke with symptoms (last_known_well = when went to sleep)",
    )
    favorable_perfusion_imaging: bool | None = Field(
        None,
        description="For extended-window EVT: CTP/MRI shows salvageable tissue (DAWN/DEFUSE criteria)",
    )

    # Clinical assessment
    nihss: int | None = Field(None, ge=0, le=42, description="NIH Stroke Scale score (0-42)")
    aspects: int | None = Field(
        None, ge=0, le=10, description="ASPECTS score (0-10, higher = less ischemia)"
    )
    mrs_baseline: int | None = Field(
        None, ge=0, le=5, description="Pre-stroke Modified Rankin Scale (0-5)"
    )

    # Vitals
    sbp_mmhg: int | None = Field(None, ge=50, le=300, description="Systolic blood pressure in mmHg")
    dbp_mmhg: int | None = Field(
        None, ge=30, le=200, description="Diastolic blood pressure in mmHg"
    )
    heart_rate: int | None = Field(None, ge=30, le=250, description="Heart rate in bpm")
    glucose_mmol: float | None = Field(None, ge=1.0, le=50.0, description="Blood glucose in mmol/L")

    # Laboratory values
    inr: float | None = Field(None, ge=0.5, le=10.0, description="International Normalized Ratio")
    platelet_count: int | None = Field(None, ge=0, le=1000, description="Platelet count (×10^9/L)")
    creatinine_mg_dl: float | None = Field(
        None, ge=0, le=20, description="Serum creatinine in mg/dL"
    )
    egfr_ml_min: float | None = Field(
        None,
        ge=0,
        le=150,
        description="Estimated glomerular filtration rate (eGFR) in mL/min/1.73m² — used to assess contrast-induced acute kidney injury (CI-AKI) risk for CTA/CTP",
    )

    # Medical history
    on_anticoagulation: bool = Field(False, description="Currently on anticoagulation therapy")
    anticoagulant_type: str | None = Field(
        None,
        description="Type of anticoagulant (warfarin, apixaban, rivaroxaban, dabigatran, edoxaban)",
    )
    last_anticoagulant_dose_hours: float | None = Field(
        None, ge=0, description="Hours since last anticoagulant dose"
    )
    anticoagulant_reversal_given: bool = Field(
        False,
        description="Whether reversal agent was administered (e.g., idarucizumab for dabigatran)",
    )
    doac_level_known: bool = Field(False, description="Whether DOAC drug level was measured")
    doac_level_subtherapeutic: bool = Field(
        False, description="Whether measured DOAC level is below therapeutic range"
    )
    recent_surgery_days: int | None = Field(None, ge=0, description="Days since last major surgery")
    history_ich: bool = Field(False, description="History of intracranial hemorrhage")
    history_stroke: bool = Field(False, description="History of prior stroke")

    # Demographics
    age: int | None = Field(None, ge=18, le=120, description="Patient age in years")
    weight_kg: float | None = Field(None, ge=30, le=300, description="Patient weight in kg")

    # Logistics
    center_type: CenterType = Field(CenterType.PRIMARY, description="Type of stroke center")
    transfer_time_minutes: int | None = Field(
        None, ge=0, le=300, description="Estimated transfer time to EVT-capable center in minutes"
    )
    cta_available: bool = Field(True, description="Whether CT angiography is available")
    mri_available: bool | None = Field(
        None,
        description="Whether MRI (DWI-FLAIR) is available for wake-up stroke assessment (WAKE-UP protocol)",
    )

    # ML model outputs (filled after inference)
    lvo_probability: float | None = Field(
        None, ge=0.0, le=1.0, description="AI model probability of large vessel occlusion"
    )
    lvo_detected: bool | None = Field(None, description="Binary LVO detection result")
    lvo_location: str | None = Field(None, description="Suspected LVO location (M1, M2, ICA, BA)")
    posterior_circulation: bool | None = Field(
        None,
        description="True if posterior circulation stroke suspected (basilar artery, vertebral artery, PCA) — affects ASPECTS applicability and EVT time window",
    )
    model_confidence: float | None = Field(
        None, ge=0.0, le=1.0, description="Model confidence/uncertainty estimate"
    )

    # Hemorrhage detection (safety critical)
    ich_detected: bool | None = Field(
        None, description="Whether intracranial hemorrhage was detected on CT"
    )

    @property
    def time_since_onset_minutes(self) -> int | None:
        """Calculate minutes since symptom onset or last known well."""
        reference_time = self.symptom_onset or self.last_known_well
        if reference_time is None:
            return None
        delta = datetime.now() - reference_time
        return int(delta.total_seconds() / 60)

    @property
    def severity(self) -> StrokeSeverity | None:
        """Classify stroke severity based on NIHSS."""
        if self.nihss is None:
            return None
        if self.nihss <= 4:
            return StrokeSeverity.MINOR
        elif self.nihss <= 15:
            return StrokeSeverity.MODERATE
        elif self.nihss <= 20:
            return StrokeSeverity.MODERATE_SEVERE
        else:
            return StrokeSeverity.SEVERE

    @field_validator("aspects")
    @classmethod
    def warn_low_aspects(cls, v: int | None) -> int | None:
        """Low ASPECTS is a relative contraindication for EVT."""
        # Validation passes but we note this is a warning condition
        return v

    @model_validator(mode="after")
    def validate_timing_consistency(self) -> "StrokeCase":
        """Ensure timing fields are logically consistent."""
        if (
            self.symptom_onset
            and self.last_known_well
            and self.symptom_onset < self.last_known_well
        ):
            raise ValueError("symptom_onset cannot be before last_known_well")
        if self.arrival_time and self.symptom_onset and self.arrival_time < self.symptom_onset:
            raise ValueError("arrival_time cannot be before symptom_onset")
        return self


class Criterion(BaseModel):
    """A single eligibility criterion evaluation."""

    name: str
    met: bool
    required: bool = True
    value: float | int | str | None = None
    threshold: float | int | str | None = None
    reason: str | None = None
    action_required: str | None = None
    guideline_ref: str | None = None


class EligibilityResult(BaseModel):
    """Result of eligibility evaluation for a treatment."""

    treatment: str  # "tpa" or "evt"
    eligible: bool
    criteria: list[Criterion] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    contraindications: list[str] = Field(default_factory=list)


class ClinicalStep(BaseModel):
    """A single step in the clinical workflow (behaviour tree output)."""

    step_number: int
    name: str
    description: str
    category: str = "action"  # action, check, warning, info
    urgency: str = "normal"  # normal, urgent, critical
    guideline_ref: str | None = None


class BenefitEstimate(BaseModel):
    """Expected benefit calculation for a treatment option."""

    treatment: TreatmentRecommendation
    expected_utility: float = Field(ge=0.0, le=1.0)
    probability_good_outcome: float = Field(ge=0.0, le=1.0)
    probability_sich: float = Field(ge=0.0, le=1.0)
    time_penalty: float = Field(ge=0.0)
    confidence_interval: tuple[float, float] = (0.0, 1.0)


class DecisionResult(BaseModel):
    """
    Complete decision output with full audit trail.

    This model captures everything needed to understand and audit
    the decision-making process.
    """

    # Identifiers
    decision_id: UUID = Field(default_factory=uuid4)
    case_id: UUID
    timestamp: datetime = Field(default_factory=datetime.now)

    # Primary recommendation
    recommendation: TreatmentRecommendation
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_level: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Qualitative confidence: high = confident, medium = some uncertainty, low = defer",
    )
    uncertainty_factors: list[str] = Field(
        default_factory=list,
        description="Factors that reduce confidence (missing data, borderline values, relative contraindications)",
    )

    # Eligibility details
    tpa_eligibility: EligibilityResult | None = None
    evt_eligibility: EligibilityResult | None = None

    # Benefit estimates
    benefits: dict[str, BenefitEstimate] = Field(default_factory=dict)

    # Clinical workflow
    clinical_steps: list[ClinicalStep] = Field(default_factory=list)

    # Alerts and warnings
    time_critical: bool = False
    urgency_message: str | None = None
    warnings: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)

    # Uncertainty quantification (populated by evaluate_with_uncertainty)
    uncertainty_result: "UncertaintyResult | None" = Field(
        default=None,
        description="Monte Carlo uncertainty propagation results (if requested)",
    )

    # Audit trail
    guidelines_referenced: list[str] = Field(default_factory=list)
    decision_engine_version: str = "0.1.0"
    model_versions: dict[str, str] = Field(default_factory=dict)
    processing_time_ms: int | None = None

    # Explanation
    explanation: str | None = None
    key_factors: list[str] = Field(default_factory=list)


class UncertaintyResult(BaseModel):
    """Result of Monte Carlo uncertainty propagation through benefit calculations.

    Produced by DecisionEngine.evaluate_with_uncertainty(). Captures how
    sensitive the treatment recommendation is to input uncertainty
    (LVO probability, time, ASPECTS, NIHSS).
    """

    mean_utilities: dict[str, float] = Field(
        default_factory=dict,
        description="Mean expected utility per treatment across MC samples",
    )
    ci_lower: dict[str, float] = Field(
        default_factory=dict,
        description="2.5th percentile utility per treatment (lower bound of 95% CI)",
    )
    ci_upper: dict[str, float] = Field(
        default_factory=dict,
        description="97.5th percentile utility per treatment (upper bound of 95% CI)",
    )
    std_utilities: dict[str, float] = Field(
        default_factory=dict,
        description="Standard deviation of utility per treatment",
    )
    dominant_recommendation: TreatmentRecommendation = Field(
        default=TreatmentRecommendation.CONSERVATIVE,
        description="Most frequent recommendation across MC samples",
    )
    recommendation_stability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of MC samples agreeing with dominant recommendation",
    )
    abstention_recommended: bool = Field(
        default=False,
        description="True when CI spans multiple recommendations — defer to clinician",
    )
    confidence_tier: ConfidenceTier = Field(
        default=ConfidenceTier.SPECIALIST_REFERRAL,
        description="Telestroke routing tier based on recommendation stability",
    )
    specialist_referral_flagged: bool = Field(
        default=False,
        description="True when case is flagged as challenging for hub specialist review",
    )
    n_samples: int = Field(
        default=0,
        ge=0,
        description="Number of Monte Carlo samples used",
    )
    recommendation_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Count of each recommendation across MC samples",
    )


class InferenceResult(BaseModel):
    """Result from ML model inference."""

    model_id: str
    model_version: str
    timestamp: datetime = Field(default_factory=datetime.now)

    # Primary output
    prediction: float = Field(ge=0.0, le=1.0)
    classification: bool | None = None

    # Uncertainty
    confidence: float = Field(ge=0.0, le=1.0)
    epistemic_uncertainty: float | None = None
    aleatoric_uncertainty: float | None = None

    # Localization (if applicable)
    location: str | None = None
    location_confidence: float | None = None

    # Quality
    quality_warnings: list[str] = Field(default_factory=list)

    # Audit
    inference_time_ms: int
    input_hash: str | None = None


# ---------------------------------------------------------------------------
# Triage Models (Mode 1: Mobile / Prehospital)
# ---------------------------------------------------------------------------


class FASTAssessment(BaseModel):
    """FAST stroke identification (screening, not LVO-specific).

    Source: Face Arm Speech Time — public-facing stroke awareness tool.
    Used as first-line screening where clinical workforce has minimal training.
    """

    face_droop: bool | None = Field(None, description="Facial droop observed")
    arm_weakness: bool | None = Field(None, description="Arm drift / weakness")
    speech_difficulty: bool | None = Field(None, description="Slurred or absent speech")

    @property
    def positive(self) -> bool:
        """FAST is positive if any component is present."""
        return any(v is True for v in [self.face_droop, self.arm_weakness, self.speech_difficulty])

    @property
    def components_assessed(self) -> int:
        """Count of components that were actually assessed (not None)."""
        return sum(
            1 for v in [self.face_droop, self.arm_weakness, self.speech_difficulty] if v is not None
        )


class RACEAssessment(BaseModel):
    """Rapid Arterial oCclusion Evaluation scale (0-9).

    Source: Perez de la Ossa et al. (2014). Stroke 45(1):87-91.
    AUROC 0.81 for anterior-circulation LVO (Kerkhoff & Daems, 2024).
    Cutoff >= 5: sensitivity 0.85, specificity 0.68, NPV 0.94.
    """

    facial_palsy: int | None = Field(
        None, ge=0, le=2, description="0=absent, 1=mild, 2=moderate-severe"
    )
    arm_motor: int | None = Field(
        None, ge=0, le=2, description="0=normal/mild, 1=moderate, 2=severe"
    )
    leg_motor: int | None = Field(
        None, ge=0, le=2, description="0=normal/mild, 1=moderate, 2=severe"
    )
    gaze_deviation: int | None = Field(None, ge=0, le=1, description="0=absent, 1=present")
    aphasia_agnosia: int | None = Field(
        None, ge=0, le=2, description="0=absent, 1=aphasia OR agnosia, 2=both"
    )

    @property
    def total_score(self) -> int | None:
        """Sum of all RACE components. None if any component missing."""
        components = [
            self.facial_palsy,
            self.arm_motor,
            self.leg_motor,
            self.gaze_deviation,
            self.aphasia_agnosia,
        ]
        if any(c is None for c in components):
            return None
        return sum(components)  # type: ignore[arg-type]

    @property
    def components_assessed(self) -> int:
        """Count of components that were actually assessed."""
        return sum(
            1
            for v in [
                self.facial_palsy,
                self.arm_motor,
                self.leg_motor,
                self.gaze_deviation,
                self.aphasia_agnosia,
            ]
            if v is not None
        )

    @property
    def partial_score(self) -> int:
        """Sum of assessed components only (for degraded-input handling)."""
        return sum(
            v
            for v in [
                self.facial_palsy,
                self.arm_motor,
                self.leg_motor,
                self.gaze_deviation,
                self.aphasia_agnosia,
            ]
            if v is not None
        )


class LAMSAssessment(BaseModel):
    """Los Angeles Motor Scale (0-5).

    Source: Nazliel et al. (2008). Stroke 39(8):2264-2267.
    AUROC 0.80 for LVO detection (Kerkhoff & Daems, 2024).
    Cutoff >= 4: sensitivity 0.65-0.81, specificity 0.83-0.89.
    """

    facial_droop: int | None = Field(None, ge=0, le=1, description="0=absent, 1=present")
    arm_drift: int | None = Field(
        None, ge=0, le=2, description="0=absent, 1=drifts down, 2=falls rapidly"
    )
    grip_strength: int | None = Field(None, ge=0, le=2, description="0=normal, 1=weak, 2=no grip")

    @property
    def total_score(self) -> int | None:
        """Sum of all LAMS components. None if any missing."""
        components = [self.facial_droop, self.arm_drift, self.grip_strength]
        if any(c is None for c in components):
            return None
        return sum(components)  # type: ignore[arg-type]

    @property
    def components_assessed(self) -> int:
        """Count of components actually assessed."""
        return sum(
            1 for v in [self.facial_droop, self.arm_drift, self.grip_strength] if v is not None
        )


class TriageCase(BaseModel):
    """Simplified stroke case for mobile/prehospital triage.

    Designed for EMS personnel, PHC nurses, and community health workers.
    Captures only the data obtainable in prehospital settings without labs or imaging.
    Supports degraded input (not all fields required).
    """

    # Identifiers
    case_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=datetime.now)
    created_offline: bool = Field(
        False, description="Whether case was created without connectivity"
    )
    synced_at: datetime | None = Field(None, description="When case was synced to server")

    # Patient demographics
    age: int | None = Field(None, ge=0, le=120, description="Patient age (estimate acceptable)")
    sex: Literal["male", "female", "unknown"] = Field("unknown")

    # Timing
    symptom_onset: datetime | None = Field(None, description="When symptoms were first noticed")
    onset_unknown: bool = Field(False, description="True if onset time is unknown")
    wake_up_stroke: bool = Field(False, description="Woke with symptoms")
    last_known_well: datetime | None = Field(None, description="Last known neurologically normal")

    # Assessment scales (at least one should be completed)
    fast: FASTAssessment | None = Field(None, description="FAST screening")
    race: RACEAssessment | None = Field(None, description="RACE scale for LVO detection")
    lams: LAMSAssessment | None = Field(None, description="LAMS scale for LVO detection")

    # Basic vitals (if obtainable)
    sbp_mmhg: int | None = Field(None, ge=50, le=300, description="Systolic BP")
    dbp_mmhg: int | None = Field(None, ge=30, le=200, description="Diastolic BP")
    heart_rate: int | None = Field(None, ge=30, le=250, description="Heart rate")
    glucose_mmol: float | None = Field(
        None, ge=1.0, le=50.0, description="Blood glucose if POC available"
    )

    # History (quick yes/no from patient/family)
    on_blood_thinners: bool | None = Field(None, description="Simplified anticoagulation question")
    history_of_stroke: bool | None = Field(None, description="Prior stroke history")

    # Location context
    facility_tier: FacilityTier | None = Field(None, description="Current facility type")
    gps_latitude: float | None = Field(None, ge=-90, le=90)
    gps_longitude: float | None = Field(None, ge=-180, le=180)
    province: str | None = Field(None, description="SA province (e.g., 'Western Cape', 'Limpopo')")
    estimated_transfer_minutes: int | None = Field(
        None, ge=0, le=600, description="Estimated road transfer to nearest stroke centre"
    )

    @property
    def has_any_scale(self) -> bool:
        """Check whether at least one assessment scale was completed."""
        return any([self.fast, self.race, self.lams])

    @property
    def best_lvo_score(self) -> tuple[str, int | None]:
        """Return the most informative LVO score available.

        Priority: RACE (most accurate) > LAMS > FAST.
        Returns (scale_name, score).

        FAST has no graduated score (unlike RACE 0-9 or LAMS 0-5) — it is a
        binary present/absent screening tool, so its score is always None.
        Fabricating a numeric score (e.g. always 1) would be clinically
        misleading in pre-notification messages that print "SCALE=score".
        """
        if self.race and self.race.total_score is not None:
            return ("race", self.race.total_score)
        if self.lams and self.lams.total_score is not None:
            return ("lams", self.lams.total_score)
        if self.fast and self.fast.positive:
            return ("fast", None)
        return ("none", None)


class TriageResult(BaseModel):
    """Output of the triage engine for a TriageCase.

    Provides a simplified recommendation suitable for prehospital decision-making.
    """

    # Identifiers
    triage_id: UUID = Field(default_factory=uuid4)
    case_id: UUID
    timestamp: datetime = Field(default_factory=datetime.now)

    # Primary outputs
    stroke_suspected: bool = Field(description="Whether stroke is suspected based on scales")
    lvo_suspected: bool = Field(description="Whether LVO is suspected (RACE>=5 or LAMS>=4)")
    lvo_probability: float = Field(
        ge=0.0, le=1.0, description="Estimated probability of LVO from scale score"
    )
    urgency: TriageUrgency = Field(description="Recommended urgency level")

    # Destination recommendation
    recommended_destination: str = Field(
        description="Recommended facility type (e.g., 'EVT-capable centre', 'nearest stroke centre')"
    )
    transfer_recommended: bool = Field(
        description="Whether transfer to higher-level facility is recommended"
    )
    thrombolytic_recommendation: str | None = Field(
        None,
        description="If applicable: 'tenecteplase 0.25 mg/kg IV bolus' or 'alteplase 0.9 mg/kg'",
    )

    # Scale scores used
    scale_used: str = Field(description="Primary scale used for decision (race, lams, fast)")
    scale_score: int | None = Field(None, description="Score from the primary scale")
    scale_cutoff: int | None = Field(None, description="Cutoff used for LVO determination")

    # Time assessment
    within_treatment_window: bool | None = Field(
        None, description="Whether patient is within thrombolysis window (if onset known)"
    )
    time_since_onset_minutes: int | None = Field(None, description="Minutes since symptom onset")

    # Confidence and caveats
    confidence: float = Field(ge=0.0, le=1.0, description="Overall confidence in triage")
    confidence_level: Literal["low", "medium", "high"] = "medium"
    warnings: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)

    # Clinical guidance
    immediate_actions: list[str] = Field(
        default_factory=list, description="Steps to take now (e.g., 'Maintain NPO', 'Record BP')"
    )
    pre_notification: str | None = Field(
        None, description="Pre-notification message for receiving hospital"
    )

    # Audit
    engine_version: str = "0.1.0"


# ---------------------------------------------------------------------------
# Transfer Decision Models
# ---------------------------------------------------------------------------


class TransferDecision(BaseModel):
    """Output of transfer decision logic.

    Incorporates time-dependent EVT benefit decay based on estimated transport duration.
    Source: Holodinsky et al. (2018) JAMA Neurology; Saver et al. (2016) JAMA.
    """

    transfer_id: UUID = Field(default_factory=uuid4)
    case_id: UUID
    timestamp: datetime = Field(default_factory=datetime.now)

    # Decision
    recommendation: TransferRecommendation
    rationale: str = Field(description="Human-readable explanation of the transfer decision")

    # Benefit analysis
    evt_benefit_at_origin: float = Field(
        ge=0.0, le=1.0, description="Expected EVT utility if patient were already at EVT centre"
    )
    evt_benefit_after_transfer: float = Field(
        ge=0.0, le=1.0, description="Expected EVT utility accounting for transfer time"
    )
    benefit_reduction_pct: float = Field(
        ge=0.0, le=100.0, description="Percentage of EVT benefit lost due to transfer delay"
    )

    # Time estimates
    estimated_transfer_minutes: int = Field(ge=0, description="Estimated transport duration")
    estimated_onset_to_puncture_minutes: int | None = Field(
        None, description="Total estimated onset-to-groin-puncture time"
    )
    time_since_onset_minutes: int | None = Field(None, description="Current time from onset")

    # Thresholds
    transfer_benefit_threshold: float = Field(
        default=0.1, description="Minimum EVT benefit required to justify transfer"
    )
    max_useful_transfer_minutes: int = Field(
        default=180, description="Transfer time beyond which EVT is generally not beneficial"
    )

    # Context
    origin_facility: FacilityTier | None = None
    destination_facility: str | None = Field(None, description="Name or type of destination")

    # Warnings
    warnings: list[str] = Field(default_factory=list)

    # Pre-transfer checklist (generated)
    pre_transfer_checklist: list[str] = Field(
        default_factory=list,
        description="Actions before transfer (e.g., 'Administer tenecteplase', 'Secure airway')",
    )

    # Route comparison (mothership vs drip-and-ship) — populated when direct_to_hub provided
    drip_and_ship_utility: float | None = Field(
        None, ge=0.0, description="Combined tPA+EVT utility for drip-and-ship route"
    )
    mothership_utility: float | None = Field(
        None, ge=0.0, description="Combined tPA+EVT utility for mothership route"
    )
    recommended_route: str | None = Field(None, description="'drip_and_ship' or 'mothership'")
    route_advantage_pct: float | None = Field(
        None, description="Percentage advantage of recommended route"
    )
    direct_to_hub_minutes: int | None = Field(
        None, ge=0, description="Estimated direct transport to EVT-capable hub"
    )


# ---------------------------------------------------------------------------
# Telestroke Models (Mode 2: Hub-and-Spoke)
# ---------------------------------------------------------------------------


class TelestrokeSession(BaseModel):
    """A telestroke consultation session between spoke and hub.

    Models the full consultation lifecycle from initiation through
    specialist decision and session closure.
    """

    # Identifiers
    session_id: UUID = Field(default_factory=uuid4)
    case_id: UUID = Field(description="Links to the StrokeCase being evaluated")

    # Status
    status: TelestrokeSessionStatus = Field(default=TelestrokeSessionStatus.INITIATED)

    # Timestamps
    initiated_at: datetime = Field(default_factory=datetime.now)
    connected_at: datetime | None = Field(None, description="When hub specialist joined")
    decision_at: datetime | None = Field(None, description="When treatment decision was made")
    completed_at: datetime | None = Field(None, description="When session was formally closed")

    # Spoke information
    spoke_facility_name: str | None = Field(None, description="Name of the spoke hospital")
    spoke_facility_tier: FacilityTier | None = Field(None, description="Facility tier")
    spoke_clinician_name: str | None = Field(None, description="Name of the spoke clinician")
    spoke_clinician_role: str | None = Field(
        None, description="Role (e.g., 'medical officer', 'registrar', 'nurse')"
    )

    # Hub information
    hub_facility_name: str | None = Field(None, description="Name of the hub centre")
    hub_specialist_name: str | None = Field(None, description="Name of the consulting neurologist")

    # Clinical data shared
    ct_available: bool = Field(False, description="Whether CT was available at spoke")
    ct_transmitted: bool = Field(False, description="Whether CT images were shared with hub")
    nihss_score: int | None = Field(None, ge=0, le=42, description="NIHSS assessed during session")
    nihss_assessed_by: Literal["spoke", "hub", "joint"] | None = Field(
        None, description="Who performed the NIHSS"
    )

    # Vitals captured during session
    sbp_mmhg: int | None = Field(None, ge=50, le=300, description="Systolic blood pressure in mmHg")
    dbp_mmhg: int | None = Field(
        None, ge=30, le=200, description="Diastolic blood pressure in mmHg"
    )
    heart_rate: int | None = Field(None, ge=30, le=250, description="Heart rate in bpm")
    glucose_mmol: float | None = Field(None, ge=1.0, le=50.0, description="Blood glucose in mmol/L")

    # AI analysis (if available)
    ai_ich_detected: bool | None = Field(None, description="DeepBleed ICH detection result")
    ai_ich_volume_ml: float | None = Field(None, ge=0, description="Estimated ICH volume")
    ai_ich_confidence: float | None = Field(None, ge=0, le=1)

    # Engine recommendation (auto-generated)
    engine_recommendation: TreatmentRecommendation | None = Field(
        None, description="Decision engine's automated recommendation"
    )
    engine_confidence: float | None = Field(None, ge=0, le=1)

    # Transfer decision
    transfer_decision: TransferDecision | None = Field(None, description="Transfer logic output")

    # Specialist decision (may differ from engine)
    specialist_recommendation: TreatmentRecommendation | None = Field(
        None, description="Hub specialist's final recommendation"
    )
    specialist_agrees_with_engine: bool | None = Field(
        None, description="Whether specialist agrees with engine recommendation"
    )
    override_rationale: str | None = Field(
        None, description="Reason for overriding engine recommendation (if applicable)"
    )
    specialist_notes: str | None = Field(None, description="Free-text clinical notes")

    # Final actions
    thrombolysis_administered: bool | None = Field(None, description="Whether tPA/TNK was given")
    thrombolytic_agent: Literal["alteplase", "tenecteplase"] | None = None
    transfer_initiated: bool | None = Field(None, description="Whether patient transfer started")
    transfer_destination: str | None = Field(None, description="Where patient is being transferred")

    # Audit
    session_duration_minutes: int | None = Field(None, ge=0)

    # Video consultation security
    jitsi_room_password: str | None = Field(
        None, description="Password for Jitsi Meet room (generated on session creation)"
    )

    # Clinical outcomes (follow-up data)
    outcome_90day_mrs: int | None = Field(
        None,
        ge=0,
        le=6,
        description="90-day modified Rankin Scale score (0=no symptoms, 6=death)",
    )
    outcome_90day_assessed_at: datetime | None = Field(
        None, description="When 90-day mRS was assessed"
    )
    outcome_mortality: bool | None = Field(None, description="Whether patient died")
    outcome_mortality_date: datetime | None = Field(None, description="Date of death if applicable")
    outcome_sich: bool | None = Field(
        None,
        description="Symptomatic intracranial hemorrhage within 24-36h (ECASS-III definition)",
    )
    outcome_sich_detected_at: datetime | None = Field(
        None, description="When sICH was detected if applicable"
    )
    outcome_notes: str | None = Field(
        None, description="Free-text outcome notes and follow-up information"
    )

    @property
    def was_overridden(self) -> bool:
        """Check if the specialist overrode the engine recommendation."""
        if self.engine_recommendation is None or self.specialist_recommendation is None:
            return False
        return self.engine_recommendation != self.specialist_recommendation

    @model_validator(mode="after")
    def validate_session_timestamps(self) -> "TelestrokeSession":
        """Ensure session timestamps are chronologically consistent."""
        if self.connected_at and self.connected_at < self.initiated_at:
            raise ValueError("connected_at cannot be before initiated_at")
        if self.decision_at and self.connected_at and self.decision_at < self.connected_at:
            raise ValueError("decision_at cannot be before connected_at")
        if self.completed_at and self.initiated_at and self.completed_at < self.initiated_at:
            raise ValueError("completed_at cannot be before initiated_at")
        return self


# ---------------------------------------------------------------------------
# Screening Models (Mode 4: Stroke Risk Screening & Prevention)
# ---------------------------------------------------------------------------


class AnticoagulationAdvice(str, Enum):
    """Anticoagulation recommendation based on CHA₂DS₂-VASc score."""

    RECOMMENDED = "recommended"
    CONSIDER = "consider"
    NOT_INDICATED = "not_indicated"


class TIARiskLevel(str, Enum):
    """TIA-to-stroke risk level based on ABCD² score."""

    LOW = "low"  # 0-3, 1.0% 2-day risk
    MODERATE = "moderate"  # 4-5, 4.1% 2-day risk
    HIGH = "high"  # 6-7, 8.1% 2-day risk


class RecurrenceRisk(str, Enum):
    """Stroke recurrence risk level based on ESRS."""

    LOW = "low"  # 0-2
    HIGH = "high"  # ≥3


class ScreeningCase(BaseModel):
    """Stroke risk screening assessment input.

    Collects demographics, comorbidities, and clinical data needed
    to compute CHA₂DS₂-VASc, ABCD², ESRS, and Framingham scores,
    plus ML-based stroke risk prediction.
    """

    case_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=datetime.now)

    # Demographics
    patient_age: int = Field(ge=18, le=120)
    patient_sex: Literal["male", "female"]

    # Shared comorbidities
    has_hypertension: bool = False
    has_diabetes: bool = False
    has_af: bool = False
    current_smoker: bool = False
    prior_cvd: bool = False

    # CHA₂DS₂-VASc specific
    has_chf: bool = False
    prior_stroke_tia: bool = False
    has_vascular_disease: bool = False

    # ABCD² specific
    is_tia_presentation: bool = False
    sbp_mmhg: int | None = Field(None, ge=50, le=300)
    dbp_mmhg: int | None = Field(None, ge=30, le=200)
    tia_unilateral_weakness: bool = False
    tia_speech_impairment: bool = False
    tia_duration_minutes: int | None = Field(None, ge=0)

    # Framingham specific
    on_hypertension_treatment: bool = False
    has_lvh: bool = False

    # ESRS specific
    prior_mi: bool = False
    has_pad: bool = False
    other_cvd_not_mi_stroke: bool = False
    prior_tia_additional: bool = False

    # ML features (Kaggle dataset alignment)
    avg_glucose_level: float | None = Field(None, ge=50, le=400)
    bmi: float | None = Field(None, ge=10, le=80)
    ever_married: bool | None = None
    work_type: str | None = None
    residence_type: str | None = None


class CHA2DS2VAScResult(BaseModel):
    """CHA₂DS₂-VASc score result with anticoagulation recommendation."""

    score: int = Field(ge=0, le=9)
    annual_stroke_risk_pct: float = Field(ge=0.0)
    anticoagulation: AnticoagulationAdvice
    rationale: str


class ABCD2Result(BaseModel):
    """ABCD² score result with TIA risk stratification."""

    score: int = Field(ge=0, le=7)
    risk_level: TIARiskLevel
    two_day_stroke_risk_pct: float = Field(ge=0.0)
    urgency: str


class ESRSResult(BaseModel):
    """Essen Stroke Risk Score result."""

    score: int = Field(ge=0, le=9)
    risk_level: RecurrenceRisk
    rationale: str


class FraminghamResult(BaseModel):
    """Framingham Stroke Risk Profile result."""

    points: int
    ten_year_risk_pct: float = Field(ge=0.0, le=100.0)
    risk_category: str


class MLPredictionResult(BaseModel):
    """ML-based stroke risk prediction result."""

    stroke_probability: float = Field(ge=0.0, le=1.0)
    model_name: str
    risk_category: str
    top_features: list[str] = Field(default_factory=list)


class ScreeningResult(BaseModel):
    """Complete stroke risk screening output.

    Contains results from all applicable clinical scores,
    optional ML prediction, and INTERSTROKE risk factor count.
    """

    screening_id: UUID = Field(default_factory=uuid4)
    case_id: UUID
    timestamp: datetime = Field(default_factory=datetime.now)

    # Clinical scores (None if not applicable)
    cha2ds2_vasc: CHA2DS2VAScResult | None = None
    abcd2: ABCD2Result | None = None
    esrs: ESRSResult | None = None
    framingham: FraminghamResult | None = None

    # ML prediction (None if model not available)
    ml_prediction: MLPredictionResult | None = None

    # INTERSTROKE modifiable risk factors
    interstroke_risk_factors: list[str] = Field(default_factory=list)
    interstroke_count: int = 0

    # Summary
    scores_computed: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    guidelines_referenced: list[str] = Field(default_factory=list)
    engine_version: str = "0.1.0"


# ============================================================================
# Follow-Up Assessment Models (Module 2: Post-Stroke Follow-up)
# ============================================================================


class TrajectoryClass(str, Enum):
    """Recovery trajectory class based on Lee et al. 2021.

    Four trajectory classes observed in stroke recovery:
    - Fast/complete recovery (~40%): mRS drops 2+ points by day 30
    - Moderate plateau (~35%): mRS drops 1 point, plateaus by day 90
    - Minimal improvement (~15%): mRS drops 0-1 points over 365 days
    - Decline/death (~10%): mRS increases or patient dies
    """

    FAST_RECOVERY = "fast_recovery"
    MODERATE_PLATEAU = "moderate_plateau"
    MINIMAL_IMPROVEMENT = "minimal_improvement"
    DECLINE = "decline"


class MRSCategory(str, Enum):
    """Modified Rankin Scale functional outcome category."""

    NO_SYMPTOMS = "no_symptoms"  # mRS 0
    INDEPENDENT = "independent"  # mRS 1-2
    DEPENDENT_WALKING = "dependent_walking"  # mRS 3
    DEPENDENT_SEVERE = "dependent_severe"  # mRS 4-5
    DEAD = "dead"  # mRS 6


class NIHSSSeverity(str, Enum):
    """NIHSS stroke severity classification."""

    NONE = "none"  # 0
    MINOR = "minor"  # 1-4
    MODERATE = "moderate"  # 5-15
    MODERATE_SEVERE = "moderate_severe"  # 16-20
    SEVERE = "severe"  # 21-42


class FunctionalTrajectory(str, Enum):
    """mRS trajectory between assessments."""

    BASELINE = "baseline"
    IMPROVING = "improving"
    STABLE = "stable"
    WORSENING = "worsening"


class MedicationCompliance(str, Enum):
    """Overall secondary prevention medication compliance."""

    FULL = "full"  # All 3 classes + good adherence
    PARTIAL = "partial"  # ≥2 classes, not poor adherence
    NON_COMPLIANT = "non_compliant"  # <2 classes or poor adherence


class FollowUpAssessment(BaseModel):
    """Post-stroke follow-up assessment input.

    Collects functional scores, complication screening, and
    secondary prevention medication status at standard timepoints
    (30, 90, 365 days post-stroke).
    """

    assessment_id: UUID = Field(default_factory=uuid4)
    patient_id: str
    session_id: str | None = None  # Link to original telestroke session
    assessment_date: datetime = Field(default_factory=datetime.now)
    days_post_stroke: int = Field(ge=0)

    # Functional scores (required: mRS; others optional)
    mrs_score: int = Field(ge=0, le=6)
    nihss_score: int | None = Field(None, ge=0, le=42)
    barthel_index: int | None = Field(None, ge=0, le=100)

    # Complication screening
    phq9_score: int | None = Field(None, ge=0, le=27)
    moca_score: int | None = Field(None, ge=0, le=30)
    berg_balance_score: int | None = Field(None, ge=0, le=56)
    swallow_passed: bool | None = None

    # Secondary prevention medications
    on_anticoagulation: bool = False
    on_antiplatelet: bool = False
    on_statin: bool = False
    on_antihypertensive: bool = False

    # Vitals
    bp_systolic: int | None = Field(None, ge=50, le=300)
    bp_diastolic: int | None = Field(None, ge=30, le=200)

    # Adherence
    medication_adherence: Literal["good", "partial", "poor"] | None = None


class FollowUpAlert(BaseModel):
    """Clinical alert generated by follow-up assessment."""

    category: str  # depression, cognitive, falls, dysphagia, medication, etc.
    severity: Literal["moderate", "high", "critical"]
    message: str
    threshold: str
    source: str


class ScheduledTimepoint(BaseModel):
    """Next recommended follow-up timepoint."""

    days: int
    label: str
    assessments: list[str] = Field(default_factory=list)


class FollowUpResult(BaseModel):
    """Complete follow-up assessment output.

    Contains functional classification, trajectory, complication
    alerts, medication compliance, and scheduling information.
    """

    assessment_id: UUID
    patient_id: str
    days_post_stroke: int

    # Functional status
    mrs_score: int
    mrs_category: MRSCategory
    mrs_description: str
    nihss_severity: NIHSSSeverity | None = None
    barthel_level: str | None = None

    # Trajectory
    trajectory: FunctionalTrajectory

    # Alerts
    alerts: list[FollowUpAlert] = Field(default_factory=list)
    alert_count: int = 0
    high_priority_count: int = 0

    # Medication compliance
    medication_compliance: MedicationCompliance

    # Next steps
    next_timepoint: ScheduledTimepoint | None = None

    # Outcome prediction (if computed)
    outcome_prediction: "OutcomePrediction | None" = None

    # Metadata
    guidelines_referenced: list[str] = Field(default_factory=list)
    engine_version: str = "0.1.0"


class OutcomePrediction(BaseModel):
    """Clinical outcome prediction combining validated scores and ML models.

    Integrates four clinical prediction scores (ASTRAL, DRAGON, THRIVE, PLAN)
    with ML-based outcome prediction and recovery trajectory modeling.
    """

    # Clinical scores (None if required variables unavailable)
    astral_score: int | None = Field(None, ge=0, le=49, description="ASTRAL score (0-49)")
    astral_poor_outcome_pct: float | None = Field(
        None, ge=0, le=100, description="ASTRAL predicted probability of mRS 3-6 at 90 days"
    )
    dragon_score: int | None = Field(None, ge=0, le=10, description="DRAGON score (0-10)")
    dragon_poor_outcome_pct: float | None = Field(
        None, ge=0, le=100, description="DRAGON predicted probability of mRS 5-6 after tPA"
    )
    thrive_score: int | None = Field(None, ge=0, le=9, description="THRIVE score (0-9)")
    thrive_good_outcome_pct: float | None = Field(
        None, ge=0, le=100, description="THRIVE predicted probability of mRS 0-2 after EVT"
    )
    plan_score: int | None = Field(None, ge=0, le=11, description="PLAN score (0-11)")
    plan_mortality_pct: float | None = Field(
        None, ge=0, le=100, description="PLAN predicted 1-year mortality (%)"
    )

    # ML prediction (None if model not loaded)
    ml_poor_outcome_probability: float | None = Field(
        None, ge=0.0, le=1.0, description="P(mRS 3-6 at 90d) from ML model"
    )
    ml_mortality_probability: float | None = Field(
        None, ge=0.0, le=1.0, description="P(dead at 6m) from ML model"
    )
    ml_model_name: str | None = None
    ml_confidence_interval: tuple[float, float] | None = None

    # Recovery trajectory
    predicted_trajectory: TrajectoryClass | None = None
    predicted_mrs_90d: int | None = Field(None, ge=0, le=6)
    predicted_mrs_365d: int | None = Field(None, ge=0, le=6)
    recovery_time_constant_days: float | None = Field(
        None, gt=0, description="Exponential recovery time constant (tau)"
    )

    # Metadata
    scores_computed: list[str] = Field(default_factory=list)
    scores_unavailable: dict[str, str] = Field(
        default_factory=dict, description="Scores that could not be computed and why"
    )
    calibration_note: str = "Scores validated on non-SA populations; local calibration pending"


# ============================================================================
# CHW Screening Models (Module 6: Community Health Worker Screening)
# ============================================================================


class CHWReferralTier(str, Enum):
    """Referral urgency tier for CHW stroke screening.

    Four-tier system designed for lay health workers with limited
    clinical training, following SA Department of Health CHW guidelines.
    """

    IMMEDIATE = "immediate"  # FAST+ <6h, stable BP → call ambulance
    URGENT = "urgent"  # FAST+ 6-24h OR hypertensive crisis → same-day facility
    ROUTINE = "routine"  # Recurrent TIA-like symptoms → refer this week
    SAFETY_NET = "safety_net"  # Uncertain presentation → refer within 48h


class CHWMimicFlag(BaseModel):
    """Stroke mimic indicator detected during CHW screening."""

    condition: str
    detected: bool = False
    detail: str = ""


class CHWScreeningCase(BaseModel):
    """CHW community stroke screening input.

    Simplified assessment designed for community health workers with
    minimal clinical training. Uses 3-item FAST (no Time component —
    onset time captured separately) plus critical vitals.

    Source: Harbison et al. (2003) — FAST validation for paramedics.
    SA context: Schneider et al. (2018) — ward-based outreach teams.
    """

    case_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=datetime.now)
    created_offline: bool = Field(False, description="True if captured without connectivity")
    synced_at: datetime | None = None

    # CHW identification
    chw_id: str | None = Field(None, description="CHW badge or ID number")
    facility_code: str | None = Field(None, description="Linked PHC facility code")

    # Patient demographics
    patient_age: int = Field(ge=0, le=120)
    patient_sex: Literal["male", "female"]

    # FAST assessment (reuses existing FASTAssessment)
    fast: FASTAssessment = Field(default_factory=FASTAssessment)

    # Onset timing
    symptom_onset_known: bool = False
    hours_since_onset: float | None = Field(
        None, ge=0, le=168, description="Hours since symptom onset (max 7 days)"
    )

    # Critical vitals (CHW can measure with basic equipment)
    sbp_mmhg: int | None = Field(None, ge=50, le=300)
    dbp_mmhg: int | None = Field(None, ge=30, le=200)
    blood_glucose_mmol: float | None = Field(
        None, ge=0.5, le=40.0, description="Finger-prick glucose (mmol/L)"
    )

    # Mimic history (yes/no questions for CHW)
    history_seizures: bool = False
    history_bells_palsy: bool = False
    history_migraine_aura: bool = False
    on_diabetes_medication: bool = False

    # Recurrence pattern
    similar_episodes_past: bool = False
    episodes_in_last_month: int | None = Field(None, ge=0, le=100)

    # Patient consent
    patient_consent_given: bool = Field(
        False,
        description="Patient or guardian verbal consent for screening and referral",
    )
    consent_witness: str | None = Field(None, description="Name of consent witness (if applicable)")

    @property
    def has_hypertensive_crisis(self) -> bool:
        """SBP >180 or DBP >110 — needs urgent referral regardless of FAST."""
        return (self.sbp_mmhg is not None and self.sbp_mmhg > 180) or (
            self.dbp_mmhg is not None and self.dbp_mmhg > 110
        )

    @property
    def has_hypoglycaemia(self) -> bool:
        """Glucose <3.0 mmol/L — common stroke mimic."""
        return self.blood_glucose_mmol is not None and self.blood_glucose_mmol < 3.0

    @property
    def in_treatment_window(self) -> bool:
        """Within 6-hour window where thrombolysis may be considered."""
        if not self.symptom_onset_known or self.hours_since_onset is None:
            return False
        return self.hours_since_onset <= 6.0

    @property
    def in_extended_window(self) -> bool:
        """Within 24-hour window (EVT may still apply for LVO)."""
        if not self.symptom_onset_known or self.hours_since_onset is None:
            return False
        return self.hours_since_onset <= 24.0


class CHWScreeningResult(BaseModel):
    """CHW community stroke screening output.

    Provides a clear referral tier, plain-language instructions for
    the CHW, mimic flags, and documentation for the receiving facility.
    """

    screening_id: UUID = Field(default_factory=uuid4)
    case_id: UUID
    timestamp: datetime = Field(default_factory=datetime.now)

    # Core result
    referral_tier: CHWReferralTier
    fast_positive: bool
    fast_components_assessed: int

    # Referral instructions (plain language for CHW)
    action_required: str  # e.g. "Call ambulance immediately"
    time_frame: str  # e.g. "Within 1 hour"
    facility_instruction: str  # e.g. "Request CT scan on arrival"

    # Mimic screening
    mimic_flags: list[CHWMimicFlag] = Field(default_factory=list)
    mimic_suspected: bool = False

    # Vitals summary
    bp_category: str | None = None  # "normal", "elevated", "crisis"
    glucose_category: str | None = None  # "low", "normal", "high", None

    # Clinical notes for receiving facility
    handover_summary: str = ""

    # Consent
    consent_recorded: bool = False

    # Metadata
    warnings: list[str] = Field(default_factory=list)
    engine_version: str = "0.1.0"
