"""Triage evaluation API routes.

Provides the mobile/prehospital triage endpoints:
  - POST /evaluate — evaluate a single triage case (optionally persist)
  - POST /sync — batch sync offline triage cases from the PWA
  - GET /cases — list persisted triage cases (paginated)
  - GET /cases/{case_id} — retrieve a single persisted case with its result
"""

from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.core.models import (
    FacilityTier,
    FASTAssessment,
    LAMSAssessment,
    RACEAssessment,
    TriageCase,
    TriageResult,
)
from stroke_engine.db.repository import TriageCaseRepository, TriageResultRepository
from stroke_engine.db.session import get_db
from stroke_engine.decision.triage import TriageEngine

router = APIRouter(dependencies=[Depends(get_current_user)])

# Singleton engine instance (stateless, safe to share)
_engine = TriageEngine()


# ---------------------------------------------------------------------------
# Helper: convert TriageRequest -> TriageCase domain model
# ---------------------------------------------------------------------------


def _request_to_case(request: "TriageRequest") -> TriageCase:
    """Convert an API request to a TriageCase domain model."""
    fast = None
    if request.fast:
        fast = FASTAssessment(**request.fast.model_dump())

    race = None
    if request.race:
        race = RACEAssessment(**request.race.model_dump())

    lams = None
    if request.lams:
        lams = LAMSAssessment(**request.lams.model_dump())

    return TriageCase(
        age=request.age,
        sex=request.sex,
        symptom_onset=request.symptom_onset,
        onset_unknown=request.onset_unknown,
        wake_up_stroke=request.wake_up_stroke,
        last_known_well=request.last_known_well,
        fast=fast,
        race=race,
        lams=lams,
        sbp_mmhg=request.sbp_mmhg,
        dbp_mmhg=request.dbp_mmhg,
        heart_rate=request.heart_rate,
        glucose_mmol=request.glucose_mmol,
        on_blood_thinners=request.on_blood_thinners,
        history_of_stroke=request.history_of_stroke,
        facility_tier=request.facility_tier,
        province=request.province,
        gps_latitude=request.gps_latitude,
        gps_longitude=request.gps_longitude,
        estimated_transfer_minutes=request.estimated_transfer_minutes,
        created_offline=request.created_offline,
    )


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class FASTInput(BaseModel):
    """FAST screening assessment input."""

    face_droop: bool | None = Field(None, description="Facial droop observed")
    arm_weakness: bool | None = Field(None, description="Arm drift / weakness")
    speech_difficulty: bool | None = Field(None, description="Slurred or absent speech")


class RACEInput(BaseModel):
    """RACE scale input (0-9)."""

    facial_palsy: int | None = Field(
        None, ge=0, le=2, description="0=absent, 1=mild, 2=moderate-severe"
    )
    arm_motor: int | None = Field(None, ge=0, le=2, description="0=normal, 1=moderate, 2=severe")
    leg_motor: int | None = Field(None, ge=0, le=2, description="0=normal, 1=moderate, 2=severe")
    gaze_deviation: int | None = Field(None, ge=0, le=1, description="0=absent, 1=present")
    aphasia_agnosia: int | None = Field(None, ge=0, le=2, description="0=absent, 1=one, 2=both")


class LAMSInput(BaseModel):
    """LAMS scale input (0-5)."""

    facial_droop: int | None = Field(None, ge=0, le=1, description="0=absent, 1=present")
    arm_drift: int | None = Field(
        None, ge=0, le=2, description="0=absent, 1=drifts, 2=falls rapidly"
    )
    grip_strength: int | None = Field(None, ge=0, le=2, description="0=normal, 1=weak, 2=no grip")


class TriageRequest(BaseModel):
    """Request body for triage evaluation.

    Accepts simplified prehospital data. At minimum, one assessment scale
    should be provided (FAST, RACE, or LAMS). Handles degraded input
    gracefully — missing fields reduce confidence but do not prevent evaluation.
    """

    # Patient demographics
    age: int | None = Field(None, ge=0, le=120, description="Patient age (estimate acceptable)")
    sex: Literal["male", "female", "unknown"] = Field("unknown")

    # Timing
    symptom_onset: datetime | None = Field(None, description="When symptoms were first noticed")
    onset_unknown: bool = Field(False, description="True if onset time is unknown")
    wake_up_stroke: bool = Field(False, description="Woke with symptoms")
    last_known_well: datetime | None = Field(None, description="Last known neurologically normal")

    # Assessment scales (at least one recommended)
    fast: FASTInput | None = Field(None, description="FAST screening assessment")
    race: RACEInput | None = Field(None, description="RACE scale for LVO detection (preferred)")
    lams: LAMSInput | None = Field(None, description="LAMS scale for LVO detection")

    # Basic vitals
    sbp_mmhg: int | None = Field(None, ge=50, le=300, description="Systolic blood pressure")
    dbp_mmhg: int | None = Field(None, ge=30, le=200, description="Diastolic blood pressure")
    heart_rate: int | None = Field(None, ge=30, le=250, description="Heart rate")
    glucose_mmol: float | None = Field(
        None, ge=1.0, le=50.0, description="Blood glucose if available"
    )

    # History (quick yes/no)
    on_blood_thinners: bool | None = Field(None, description="Taking blood-thinning medication?")
    history_of_stroke: bool | None = Field(None, description="Previous stroke?")

    # Location context
    facility_tier: FacilityTier | None = Field(None, description="Current facility type")
    province: str | None = Field(None, description="SA province (e.g., 'Limpopo', 'Western Cape')")
    gps_latitude: float | None = Field(None, ge=-90, le=90)
    gps_longitude: float | None = Field(None, ge=-180, le=180)
    estimated_transfer_minutes: int | None = Field(
        None, ge=0, le=600, description="Estimated road transfer to nearest stroke centre"
    )

    # Offline context
    created_offline: bool = Field(
        False, description="Whether this was created without connectivity"
    )


class TriageResponse(BaseModel):
    """Response containing the triage evaluation result."""

    result: TriageResult


# --- Sync schemas ---


class TriageSyncItem(BaseModel):
    """A single triage case for batch sync."""

    case: TriageRequest


class TriageSyncRequest(BaseModel):
    """Batch sync request from the PWA service worker."""

    cases: list[TriageSyncItem] = Field(..., min_length=1, max_length=50)


class TriageSyncResultItem(BaseModel):
    """Result for a single case in a batch sync."""

    case_id: str
    result: TriageResult
    synced: bool = True
    error: str | None = None


class TriageSyncResponse(BaseModel):
    """Response from the batch sync endpoint."""

    synced_count: int
    error_count: int = 0
    results: list[TriageSyncResultItem]


# --- Case retrieval schemas ---


class TriageCaseResponse(BaseModel):
    """A persisted triage case with its evaluation result."""

    case_id: str
    created_at: datetime
    created_offline: bool
    synced_at: datetime | None
    result: TriageResult | None = None


class TriageCaseListResponse(BaseModel):
    """Paginated list of persisted triage cases."""

    total: int
    cases: list[TriageCaseResponse]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/evaluate",
    response_model=TriageResponse,
    summary="Evaluate triage case",
    description=(
        "Run the prehospital triage engine on simplified clinical inputs. "
        "Accepts RACE, LAMS, and/or FAST scale assessments plus basic vitals. "
        "Returns LVO probability, urgency level, recommended destination, "
        "thrombolytic guidance, and immediate actions. Handles degraded input "
        "(missing fields reduce confidence but do not prevent evaluation). "
        "Set persist=true to save the case and result to the database."
    ),
    response_description="Triage result with urgency, destination, and clinical guidance",
)
async def evaluate_triage(
    request: TriageRequest,
    persist: bool = Query(False, description="Persist case and result to database"),
    db: Session = Depends(get_db),
) -> TriageResponse:
    """Evaluate a prehospital triage case."""
    case = _request_to_case(request)
    result = _engine.evaluate(case)

    if persist:
        case_repo = TriageCaseRepository(db)
        result_repo = TriageResultRepository(db)
        case.synced_at = datetime.now()
        case_repo.create(case)
        result_repo.create(result)

    return TriageResponse(result=result)


@router.post(
    "/sync",
    response_model=TriageSyncResponse,
    summary="Batch sync offline triage cases",
    description=(
        "Accept multiple triage cases from the PWA sync queue. "
        "Each case is re-evaluated server-side and persisted to the database. "
        "Handles partial failures: successfully synced cases are persisted even "
        "if other cases in the batch fail."
    ),
    response_description="Sync results with per-case status",
)
async def sync_triage_cases(
    request: TriageSyncRequest,
    db: Session = Depends(get_db),
) -> TriageSyncResponse:
    """Batch sync triage cases from offline PWA."""
    case_repo = TriageCaseRepository(db)
    result_repo = TriageResultRepository(db)

    results: list[TriageSyncResultItem] = []
    synced = 0
    errors = 0

    for item in request.cases:
        try:
            case = _request_to_case(item.case)
            case.synced_at = datetime.now()
            case.created_offline = item.case.created_offline

            result = _engine.evaluate(case)
            case_repo.create(case)
            result_repo.create(result)

            results.append(
                TriageSyncResultItem(
                    case_id=str(case.case_id),
                    result=result,
                    synced=True,
                )
            )
            synced += 1
        except Exception as exc:
            results.append(
                TriageSyncResultItem(
                    case_id="unknown",
                    result=TriageResult(
                        case_id=UUID("00000000-0000-0000-0000-000000000000"),
                        stroke_suspected=False,
                        lvo_suspected=False,
                        lvo_probability=0.0,
                        urgency="observe",
                        recommended_destination="unknown",
                        transfer_recommended=False,
                        scale_used="none",
                        confidence=0.0,
                        confidence_level="low",
                    ),
                    synced=False,
                    error=str(exc),
                )
            )
            errors += 1

    return TriageSyncResponse(
        synced_count=synced,
        error_count=errors,
        results=results,
    )


@router.get(
    "/cases",
    response_model=TriageCaseListResponse,
    summary="List persisted triage cases",
    description="Retrieve paginated list of triage cases that have been persisted to the database.",
)
async def list_triage_cases(
    limit: int = Query(50, ge=1, le=200, description="Max cases to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    db: Session = Depends(get_db),
) -> TriageCaseListResponse:
    """List persisted triage cases with optional pagination."""
    case_repo = TriageCaseRepository(db)
    result_repo = TriageResultRepository(db)

    total = case_repo.count()
    orm_cases = case_repo.get_all(limit=limit, offset=offset)

    cases = []
    for orm_case in orm_cases:
        orm_result = result_repo.get_by_case(UUID(orm_case.id))
        result = result_repo.to_domain(orm_result) if orm_result else None
        cases.append(
            TriageCaseResponse(
                case_id=orm_case.id,
                created_at=orm_case.created_at,
                created_offline=orm_case.created_offline,
                synced_at=orm_case.synced_at,
                result=result,
            )
        )

    return TriageCaseListResponse(total=total, cases=cases)


@router.get(
    "/cases/{case_id}",
    response_model=TriageCaseResponse,
    summary="Get a persisted triage case",
    description="Retrieve a single triage case by ID, including its evaluation result.",
)
async def get_triage_case(
    case_id: UUID,
    db: Session = Depends(get_db),
) -> TriageCaseResponse:
    """Get a single persisted triage case with its result."""
    case_repo = TriageCaseRepository(db)
    result_repo = TriageResultRepository(db)

    orm_case = case_repo.get(case_id)
    if orm_case is None:
        raise HTTPException(status_code=404, detail="Triage case not found")

    orm_result = result_repo.get_by_case(case_id)
    result = result_repo.to_domain(orm_result) if orm_result else None

    return TriageCaseResponse(
        case_id=orm_case.id,
        created_at=orm_case.created_at,
        created_offline=orm_case.created_offline,
        synced_at=orm_case.synced_at,
        result=result,
    )
