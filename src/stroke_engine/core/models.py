"""
Core domain models for the Stroke Decision Engine.

All models use Pydantic v2 for validation and serialization.
Clinical parameters are validated against evidence-based ranges.
"""

from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class StrokeSeverity(str, Enum):
    """Stroke severity classification based on NIHSS score."""
    
    MINOR = "minor"          # NIHSS 0-4
    MODERATE = "moderate"    # NIHSS 5-15
    MODERATE_SEVERE = "moderate_severe"  # NIHSS 16-20
    SEVERE = "severe"        # NIHSS 21-42


class CenterType(str, Enum):
    """Stroke center capability level."""
    
    PRIMARY = "primary"                    # Can give tPA
    THROMBECTOMY_CAPABLE = "thrombectomy"  # Can do EVT
    COMPREHENSIVE = "comprehensive"        # Full stroke center


class TreatmentRecommendation(str, Enum):
    """Possible treatment recommendations."""
    
    TPA_ONLY = "tpa_only"
    EVT_ONLY = "evt_only"
    BRIDGING = "bridging"  # tPA then EVT
    CONSERVATIVE = "conservative"
    DEFER = "defer"  # Insufficient confidence, defer to clinician


class StrokeCase(BaseModel):
    """
    Complete stroke case representation.
    
    All fields are validated against clinically reasonable ranges.
    This model serves as the input to the decision engine.
    """
    
    # Identifiers
    case_id: UUID = Field(default_factory=uuid4)
    study_uid: Optional[str] = Field(None, description="DICOM Study Instance UID")
    
    # Timing (critical for stroke decisions)
    created_at: datetime = Field(default_factory=datetime.now)
    last_known_well: Optional[datetime] = Field(
        None, 
        description="Last time patient was known to be neurologically normal"
    )
    symptom_onset: Optional[datetime] = Field(
        None,
        description="Time when stroke symptoms were first noticed"
    )
    arrival_time: Optional[datetime] = Field(
        None,
        description="Time of arrival at hospital"
    )
    imaging_time: Optional[datetime] = Field(
        None,
        description="Time NCCT was acquired"
    )
    
    # Clinical assessment
    nihss: Optional[int] = Field(
        None, 
        ge=0, 
        le=42,
        description="NIH Stroke Scale score (0-42)"
    )
    aspects: Optional[int] = Field(
        None, 
        ge=0, 
        le=10,
        description="ASPECTS score (0-10, higher = less ischemia)"
    )
    mrs_baseline: Optional[int] = Field(
        None, 
        ge=0, 
        le=5,
        description="Pre-stroke Modified Rankin Scale (0-5)"
    )
    
    # Vitals
    sbp_mmhg: Optional[int] = Field(
        None, 
        ge=50, 
        le=300,
        description="Systolic blood pressure in mmHg"
    )
    dbp_mmhg: Optional[int] = Field(
        None, 
        ge=30, 
        le=200,
        description="Diastolic blood pressure in mmHg"
    )
    heart_rate: Optional[int] = Field(
        None, 
        ge=30, 
        le=250,
        description="Heart rate in bpm"
    )
    glucose_mmol: Optional[float] = Field(
        None, 
        ge=1.0, 
        le=50.0,
        description="Blood glucose in mmol/L"
    )
    
    # Laboratory values
    inr: Optional[float] = Field(
        None, 
        ge=0.5, 
        le=10.0,
        description="International Normalized Ratio"
    )
    platelet_count: Optional[int] = Field(
        None, 
        ge=0, 
        le=1000,
        description="Platelet count (×10^9/L)"
    )
    creatinine_mg_dl: Optional[float] = Field(
        None, 
        ge=0, 
        le=20,
        description="Serum creatinine in mg/dL"
    )
    
    # Medical history
    on_anticoagulation: bool = Field(
        False,
        description="Currently on anticoagulation therapy"
    )
    anticoagulant_type: Optional[str] = Field(
        None,
        description="Type of anticoagulant (warfarin, apixaban, rivaroxaban, etc.)"
    )
    recent_surgery_days: Optional[int] = Field(
        None, 
        ge=0,
        description="Days since last major surgery"
    )
    history_ich: bool = Field(
        False,
        description="History of intracranial hemorrhage"
    )
    history_stroke: bool = Field(
        False,
        description="History of prior stroke"
    )
    
    # Demographics
    age: Optional[int] = Field(
        None, 
        ge=18, 
        le=120,
        description="Patient age in years"
    )
    weight_kg: Optional[float] = Field(
        None, 
        ge=30, 
        le=300,
        description="Patient weight in kg"
    )
    
    # Logistics
    center_type: CenterType = Field(
        CenterType.PRIMARY,
        description="Type of stroke center"
    )
    transfer_time_minutes: Optional[int] = Field(
        None, 
        ge=0, 
        le=300,
        description="Estimated transfer time to EVT-capable center in minutes"
    )
    cta_available: bool = Field(
        True,
        description="Whether CT angiography is available"
    )
    
    # ML model outputs (filled after inference)
    lvo_probability: Optional[float] = Field(
        None, 
        ge=0.0, 
        le=1.0,
        description="AI model probability of large vessel occlusion"
    )
    lvo_detected: Optional[bool] = Field(
        None,
        description="Binary LVO detection result"
    )
    lvo_location: Optional[str] = Field(
        None,
        description="Suspected LVO location (M1, M2, ICA, BA)"
    )
    model_confidence: Optional[float] = Field(
        None, 
        ge=0.0, 
        le=1.0,
        description="Model confidence/uncertainty estimate"
    )
    
    # Hemorrhage detection (safety critical)
    ich_detected: Optional[bool] = Field(
        None,
        description="Whether intracranial hemorrhage was detected on CT"
    )
    
    @property
    def time_since_onset_minutes(self) -> Optional[int]:
        """Calculate minutes since symptom onset or last known well."""
        reference_time = self.symptom_onset or self.last_known_well
        if reference_time is None:
            return None
        delta = datetime.now() - reference_time
        return int(delta.total_seconds() / 60)
    
    @property
    def severity(self) -> Optional[StrokeSeverity]:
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
    def warn_low_aspects(cls, v: Optional[int]) -> Optional[int]:
        """Low ASPECTS is a relative contraindication for EVT."""
        # Validation passes but we note this is a warning condition
        return v
    
    @model_validator(mode="after")
    def validate_timing_consistency(self) -> "StrokeCase":
        """Ensure timing fields are logically consistent."""
        if self.symptom_onset and self.last_known_well:
            if self.symptom_onset < self.last_known_well:
                raise ValueError(
                    "symptom_onset cannot be before last_known_well"
                )
        if self.arrival_time and self.symptom_onset:
            if self.arrival_time < self.symptom_onset:
                raise ValueError(
                    "arrival_time cannot be before symptom_onset"
                )
        return self


class Criterion(BaseModel):
    """A single eligibility criterion evaluation."""
    
    name: str
    met: bool
    required: bool = True
    value: Optional[float | int | str] = None
    threshold: Optional[float | int | str] = None
    reason: Optional[str] = None
    action_required: Optional[str] = None
    guideline_ref: Optional[str] = None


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
    guideline_ref: Optional[str] = None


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
    
    # Eligibility details
    tpa_eligibility: Optional[EligibilityResult] = None
    evt_eligibility: Optional[EligibilityResult] = None
    
    # Benefit estimates
    benefits: dict[str, BenefitEstimate] = Field(default_factory=dict)
    
    # Clinical workflow
    clinical_steps: list[ClinicalStep] = Field(default_factory=list)
    
    # Alerts and warnings
    time_critical: bool = False
    urgency_message: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    
    # Audit trail
    guidelines_referenced: list[str] = Field(default_factory=list)
    decision_engine_version: str = "0.1.0"
    model_versions: dict[str, str] = Field(default_factory=dict)
    processing_time_ms: Optional[int] = None
    
    # Explanation
    explanation: Optional[str] = None
    key_factors: list[str] = Field(default_factory=list)


class InferenceResult(BaseModel):
    """Result from ML model inference."""
    
    model_id: str
    model_version: str
    timestamp: datetime = Field(default_factory=datetime.now)
    
    # Primary output
    prediction: float = Field(ge=0.0, le=1.0)
    classification: Optional[bool] = None
    
    # Uncertainty
    confidence: float = Field(ge=0.0, le=1.0)
    epistemic_uncertainty: Optional[float] = None
    aleatoric_uncertainty: Optional[float] = None
    
    # Localization (if applicable)
    location: Optional[str] = None
    location_confidence: Optional[float] = None
    
    # Quality
    quality_warnings: list[str] = Field(default_factory=list)
    
    # Audit
    inference_time_ms: int
    input_hash: Optional[str] = None
