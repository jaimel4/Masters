"""Case management API routes."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.core.models import CenterType, StrokeCase
from stroke_engine.db import CaseRepository, get_db

router = APIRouter(dependencies=[Depends(get_current_user)])


class CaseCreateRequest(BaseModel):
    """Request body for creating a new case."""

    # Required fields
    center_type: CenterType = Field(description="Type of stroke center")

    # Timing
    last_known_well: datetime | None = None
    symptom_onset: datetime | None = None
    arrival_time: datetime | None = None
    onset_unknown: bool = False
    wake_up_stroke: bool = False
    favorable_perfusion_imaging: bool | None = None

    # Clinical assessment
    nihss: int | None = Field(None, ge=0, le=42)
    aspects: int | None = Field(None, ge=0, le=10)
    mrs_baseline: int | None = Field(None, ge=0, le=5)

    # Vitals
    sbp_mmhg: int | None = Field(None, ge=50, le=300)
    dbp_mmhg: int | None = Field(None, ge=30, le=200)
    glucose_mmol: float | None = Field(None, ge=1.0, le=50.0)

    # Labs
    inr: float | None = Field(None, ge=0.5, le=10.0)
    platelet_count: int | None = Field(None, ge=0, le=1000)

    # History
    on_anticoagulation: bool = False
    recent_surgery_days: int | None = None
    history_ich: bool = False
    age: int | None = Field(None, ge=18, le=120)

    # Model outputs (if available)
    lvo_probability: float | None = Field(None, ge=0.0, le=1.0)
    lvo_detected: bool | None = None
    ich_detected: bool | None = None
    favorable_perfusion_imaging: bool | None = None

    # Logistics
    transfer_time_minutes: int | None = Field(None, ge=0, le=300)


class CaseUpdateRequest(BaseModel):
    """Request body for updating a case."""

    # All fields optional for partial updates
    nihss: int | None = Field(None, ge=0, le=42)
    aspects: int | None = Field(None, ge=0, le=10)
    sbp_mmhg: int | None = Field(None, ge=50, le=300)
    dbp_mmhg: int | None = Field(None, ge=30, le=200)
    glucose_mmol: float | None = Field(None, ge=1.0, le=50.0)
    inr: float | None = Field(None, ge=0.5, le=10.0)
    platelet_count: int | None = Field(None, ge=0, le=1000)
    lvo_probability: float | None = Field(None, ge=0.0, le=1.0)
    lvo_detected: bool | None = None
    ich_detected: bool | None = None
    onset_unknown: bool | None = None
    wake_up_stroke: bool | None = None
    favorable_perfusion_imaging: bool | None = None


class CaseResponse(BaseModel):
    """Response containing case data."""

    case_id: UUID
    created_at: datetime
    status: str
    case: StrokeCase


class CaseListResponse(BaseModel):
    """Response for listing cases."""

    total: int
    cases: list[CaseResponse]


@router.post(
    "",
    response_model=CaseResponse,
    status_code=201,
    summary="Create case",
    description="Create a new stroke case with clinical data (center type required; NIHSS, ASPECTS, BP, labs, onset, etc. optional). Returns case_id and full case.",
    response_description="Created case with case_id and case payload",
)
async def create_case(request: CaseCreateRequest, db: Session = Depends(get_db)) -> CaseResponse:
    # Create the domain model
    case = StrokeCase(
        arrival_time=request.arrival_time or datetime.now(),
        **request.model_dump(exclude={"arrival_time"}),
    )

    # Persist to database
    repo = CaseRepository(db)
    repo.create(case)

    return CaseResponse(
        case_id=case.case_id,
        created_at=case.created_at,
        status="created",
        case=case,
    )


@router.get(
    "/{case_id}",
    response_model=CaseResponse,
    summary="Get case by ID",
    description="Retrieve a stroke case by UUID. Returns 404 if not found.",
    response_description="Case with full clinical data",
)
async def get_case(case_id: UUID, db: Session = Depends(get_db)) -> CaseResponse:
    repo = CaseRepository(db)
    db_case = repo.get(case_id)

    if db_case is None:
        raise HTTPException(status_code=404, detail="Case not found")

    case = repo.to_domain(db_case)
    return CaseResponse(
        case_id=case.case_id,
        created_at=case.created_at,
        status="complete",
        case=case,
    )


@router.get(
    "",
    response_model=CaseListResponse,
    summary="List cases",
    description="List all cases with pagination (limit, offset). Returns total count and case list.",
    response_description="Paginated list of cases",
)
async def list_cases(
    db: Session = Depends(get_db),
    limit: int = Query(20, ge=1, le=100, description="Max cases to return"),
    offset: int = Query(0, ge=0, description="Number of cases to skip"),
) -> CaseListResponse:
    repo = CaseRepository(db)
    db_cases = repo.get_all(limit=limit, offset=offset)

    # Get total count (simplified - in production, use a separate count query)
    all_cases = repo.get_all(limit=10000)
    total = len(all_cases)

    return CaseListResponse(
        total=total,
        cases=[
            CaseResponse(
                case_id=UUID(c.id),
                created_at=c.created_at,
                status="complete",
                case=repo.to_domain(c),
            )
            for c in db_cases
        ],
    )


@router.put(
    "/{case_id}",
    response_model=CaseResponse,
    summary="Update case",
    description="Update an existing case with partial or full data. Returns 404 if case not found.",
    response_description="Updated case",
)
async def update_case(
    case_id: UUID,
    request: CaseUpdateRequest,
    db: Session = Depends(get_db),
) -> CaseResponse:
    repo = CaseRepository(db)
    db_case = repo.get(case_id)

    if db_case is None:
        raise HTTPException(status_code=404, detail="Case not found")

    # Get current case and update fields
    case = repo.to_domain(db_case)

    # Update only provided fields
    update_data = request.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        if value is not None:
            setattr(case, field, value)

    # Persist updates
    repo.update(case_id, case)

    return CaseResponse(
        case_id=case.case_id,
        created_at=case.created_at,
        status="updated",
        case=case,
    )


@router.delete(
    "/{case_id}",
    status_code=204,
    summary="Delete case",
    description="Delete a case by UUID. Returns 204 on success, 404 if not found.",
)
async def delete_case(case_id: UUID, db: Session = Depends(get_db)) -> None:
    """Delete a case."""
    repo = CaseRepository(db)
    deleted = repo.delete(case_id)

    if not deleted:
        raise HTTPException(status_code=404, detail="Case not found")
