"""Post-stroke follow-up API routes.

Provides endpoints for submitting follow-up assessments and
retrieving patient trajectories:
  - POST /assess                        → Evaluate a follow-up assessment
  - POST /assess-with-history           → Evaluate with prior assessments
  - POST /predict-outcome               → Outcome prediction (clinical scores + trajectory)
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.core.models import FollowUpAssessment, FollowUpResult, OutcomePrediction
from stroke_engine.decision.followup import FollowUpEngine

router = APIRouter(dependencies=[Depends(get_current_user)])

_engine = FollowUpEngine()


class AssessWithHistoryRequest(FollowUpAssessment):
    """Assessment with optional prior assessments for trajectory detection."""

    previous_assessments: list[FollowUpAssessment] = []


class OutcomePredictionRequest(BaseModel):
    """Request for outcome prediction with clinical context."""

    assessment: FollowUpAssessment
    nihss: int | None = Field(None, ge=0, le=42, description="Admission NIHSS")
    age: int | None = Field(None, ge=18, le=120, description="Patient age")
    consciousness: str = Field("alert", description="Level: alert, drowsy, unconscious")
    onset_to_admission_hours: float | None = Field(
        None, ge=0, description="Hours from onset to admission"
    )
    visual_field_deficit: bool = False
    glucose_mmol: float | None = Field(
        None, ge=1.0, le=50.0, description="Admission glucose mmol/L"
    )
    dense_artery_sign: bool = False
    onset_to_treatment_minutes: int | None = Field(
        None, ge=0, description="Minutes from onset to tPA"
    )
    mrs_baseline: int | None = Field(None, ge=0, le=5, description="Pre-stroke mRS")
    hypertension: bool = False
    diabetes: bool = False
    atrial_fibrillation: bool = False


@router.post(
    "/assess",
    response_model=FollowUpResult,
    summary="Evaluate follow-up assessment",
    description=(
        "Submit a post-stroke follow-up assessment. Returns functional "
        "classification, complication alerts, medication compliance status, "
        "and next scheduled timepoint. Without prior assessments, trajectory "
        "is reported as baseline."
    ),
)
async def assess(assessment: FollowUpAssessment) -> FollowUpResult:
    """Evaluate a single follow-up assessment (no trajectory)."""
    return _engine.evaluate(assessment)


@router.post(
    "/assess-with-history",
    response_model=FollowUpResult,
    summary="Evaluate with trajectory",
    description=(
        "Submit a follow-up assessment together with prior assessments "
        "to enable mRS trajectory detection (improving/stable/worsening)."
    ),
)
async def assess_with_history(
    request: AssessWithHistoryRequest,
) -> FollowUpResult:
    """Evaluate with prior assessments for trajectory detection."""
    # Extract the current assessment fields (exclude previous_assessments)
    current = FollowUpAssessment(**request.model_dump(exclude={"previous_assessments"}))
    return _engine.evaluate(current, request.previous_assessments)


@router.post(
    "/predict-outcome",
    response_model=OutcomePrediction,
    summary="Predict stroke outcome",
    description=(
        "Compute clinical outcome prediction scores (ASTRAL, DRAGON, THRIVE, PLAN) "
        "and recovery trajectory prediction from a follow-up assessment with "
        "additional clinical context. Returns whichever scores are computable "
        "given the available data."
    ),
)
async def predict_outcome(request: OutcomePredictionRequest) -> OutcomePrediction:
    """Predict stroke outcome using clinical scores and trajectory model."""
    return _engine.compute_outcome_prediction(
        assessment=request.assessment,
        nihss=request.nihss,
        age=request.age,
        consciousness=request.consciousness,
        onset_to_admission_hours=request.onset_to_admission_hours,
        visual_field_deficit=request.visual_field_deficit,
        glucose_mmol=request.glucose_mmol,
        dense_artery_sign=request.dense_artery_sign,
        onset_to_treatment_minutes=request.onset_to_treatment_minutes,
        mrs_baseline=request.mrs_baseline,
        hypertension=request.hypertension,
        diabetes=request.diabetes,
        atrial_fibrillation=request.atrial_fibrillation,
    )
