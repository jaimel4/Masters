"""CHW (Community Health Worker) stroke screening API routes.

Provides endpoints for community-level stroke screening:
  - POST /screen      → Evaluate a single CHW screening case
  - POST /sync        → Batch sync offline screening cases from the PWA
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.core.models import (
    CHWReferralTier,
    CHWScreeningCase,
    CHWScreeningResult,
    FASTAssessment,
)
from stroke_engine.decision.chw_screening import CHWScreeningEngine

router = APIRouter(dependencies=[Depends(get_current_user)])

# Singleton engine instance (stateless, safe to share)
_engine = CHWScreeningEngine()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class CHWFASTInput(BaseModel):
    """Simplified FAST input for CHW screening."""

    face_droop: bool | None = Field(None, description="Facial droop observed")
    arm_weakness: bool | None = Field(None, description="Arm drift / weakness")
    speech_difficulty: bool | None = Field(None, description="Slurred or absent speech")


class CHWScreenRequest(BaseModel):
    """Request body for CHW screening evaluation."""

    # Patient demographics
    patient_age: int = Field(ge=0, le=120, description="Patient age")
    patient_sex: Literal["male", "female"]

    # FAST
    fast: CHWFASTInput = Field(default_factory=CHWFASTInput)

    # Onset timing
    symptom_onset_known: bool = False
    hours_since_onset: float | None = Field(
        None, ge=0, le=168, description="Hours since symptom onset"
    )

    # Vitals
    sbp_mmhg: int | None = Field(None, ge=50, le=300)
    dbp_mmhg: int | None = Field(None, ge=30, le=200)
    blood_glucose_mmol: float | None = Field(None, ge=0.5, le=40.0)

    # Mimic history
    history_seizures: bool = False
    history_bells_palsy: bool = False
    history_migraine_aura: bool = False
    on_diabetes_medication: bool = False

    # Recurrence
    similar_episodes_past: bool = False
    episodes_in_last_month: int | None = Field(None, ge=0, le=100)

    # Consent
    patient_consent_given: bool = False
    consent_witness: str | None = None

    # CHW context
    chw_id: str | None = None
    facility_code: str | None = None
    created_offline: bool = False


def _request_to_case(request: CHWScreenRequest) -> CHWScreeningCase:
    """Convert an API request to a CHWScreeningCase domain model."""
    fast = FASTAssessment(
        face_droop=request.fast.face_droop,
        arm_weakness=request.fast.arm_weakness,
        speech_difficulty=request.fast.speech_difficulty,
    )
    return CHWScreeningCase(
        patient_age=request.patient_age,
        patient_sex=request.patient_sex,
        fast=fast,
        symptom_onset_known=request.symptom_onset_known,
        hours_since_onset=request.hours_since_onset,
        sbp_mmhg=request.sbp_mmhg,
        dbp_mmhg=request.dbp_mmhg,
        blood_glucose_mmol=request.blood_glucose_mmol,
        history_seizures=request.history_seizures,
        history_bells_palsy=request.history_bells_palsy,
        history_migraine_aura=request.history_migraine_aura,
        on_diabetes_medication=request.on_diabetes_medication,
        similar_episodes_past=request.similar_episodes_past,
        episodes_in_last_month=request.episodes_in_last_month,
        patient_consent_given=request.patient_consent_given,
        consent_witness=request.consent_witness,
        chw_id=request.chw_id,
        facility_code=request.facility_code,
        created_offline=request.created_offline,
    )


# ---------------------------------------------------------------------------
# Sync schemas
# ---------------------------------------------------------------------------


class CHWSyncItem(BaseModel):
    """A single CHW screening case for batch sync."""

    case: CHWScreenRequest


class CHWSyncRequest(BaseModel):
    """Batch sync request from the CHW PWA."""

    cases: list[CHWSyncItem] = Field(..., min_length=1, max_length=50)


class CHWSyncResultItem(BaseModel):
    """Result for a single case in a batch sync."""

    case_id: str
    referral_tier: CHWReferralTier
    synced: bool = True
    error: str | None = None


class CHWSyncResponse(BaseModel):
    """Response from the batch sync endpoint."""

    synced_count: int
    error_count: int = 0
    results: list[CHWSyncResultItem]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/screen",
    response_model=CHWScreeningResult,
    summary="CHW stroke screening",
    description=(
        "Evaluate a community health worker stroke screening case. "
        "Uses 3-item FAST assessment, critical vitals, and mimic detection "
        "to produce a four-tier referral recommendation (IMMEDIATE/URGENT/"
        "ROUTINE/SAFETY_NET) with plain-language instructions. "
        "For research and education only."
    ),
)
async def screen_chw(request: CHWScreenRequest) -> CHWScreeningResult:
    """Evaluate a CHW stroke screening case."""
    case = _request_to_case(request)
    return _engine.evaluate(case)


@router.post(
    "/sync",
    response_model=CHWSyncResponse,
    summary="Batch sync offline CHW screenings",
    description=(
        "Accept multiple CHW screening cases from the PWA sync queue. "
        "Each case is re-evaluated server-side. Handles partial failures."
    ),
)
async def sync_chw_cases(request: CHWSyncRequest) -> CHWSyncResponse:
    """Batch sync CHW screening cases from offline PWA."""
    results: list[CHWSyncResultItem] = []
    synced = 0
    errors = 0

    for item in request.cases:
        try:
            case = _request_to_case(item.case)
            case.created_offline = item.case.created_offline
            result = _engine.evaluate(case)

            results.append(
                CHWSyncResultItem(
                    case_id=str(result.case_id),
                    referral_tier=result.referral_tier,
                )
            )
            synced += 1
        except Exception as exc:
            results.append(
                CHWSyncResultItem(
                    case_id="unknown",
                    referral_tier=CHWReferralTier.SAFETY_NET,
                    synced=False,
                    error=str(exc),
                )
            )
            errors += 1

    return CHWSyncResponse(
        synced_count=synced,
        error_count=errors,
        results=results,
    )
