"""Case management API routes."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from stroke_engine.core.models import CenterType, StrokeCase

router = APIRouter()


class CaseCreateRequest(BaseModel):
    """Request body for creating a new case."""

    # Required fields
    center_type: CenterType = Field(description="Type of stroke center")

    # Timing
    last_known_well: datetime | None = None
    symptom_onset: datetime | None = None
    arrival_time: datetime | None = None

    # Clinical assessment
    nihss: int | None = Field(None, ge=0, le=42)
    aspects: int | None = Field(None, ge=0, le=10)

    # Vitals
    sbp_mmhg: int | None = Field(None, ge=50, le=300)
    dbp_mmhg: int | None = Field(None, ge=30, le=200)
    glucose_mmol: float | None = Field(None, ge=1.0, le=50.0)

    # Labs
    inr: float | None = Field(None, ge=0.5, le=10.0)
    platelet_count: int | None = Field(None, ge=0, le=1000)

    # History
    on_anticoagulation: bool = False
    history_ich: bool = False
    age: int | None = Field(None, ge=18, le=120)

    # Model outputs (if available)
    lvo_probability: float | None = Field(None, ge=0.0, le=1.0)
    ich_detected: bool | None = None

    # Logistics
    transfer_time_minutes: int | None = Field(None, ge=0, le=300)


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


# In-memory storage for demo (replace with database)
_cases: dict[UUID, StrokeCase] = {}


@router.post("", response_model=CaseResponse, status_code=201)
async def create_case(request: CaseCreateRequest) -> CaseResponse:
    """
    Create a new stroke case for evaluation.

    This endpoint accepts patient data and creates a case record
    for decision support evaluation.
    """
    # Create the case
    case = StrokeCase(
        arrival_time=request.arrival_time or datetime.now(),
        **request.model_dump(exclude={"arrival_time"}),
    )

    # Store the case (in-memory for now)
    _cases[case.case_id] = case

    return CaseResponse(
        case_id=case.case_id,
        created_at=case.created_at,
        status="created",
        case=case,
    )


@router.get("/{case_id}", response_model=CaseResponse)
async def get_case(case_id: UUID) -> CaseResponse:
    """Get a case by ID."""
    if case_id not in _cases:
        raise HTTPException(status_code=404, detail="Case not found")

    case = _cases[case_id]
    return CaseResponse(
        case_id=case.case_id,
        created_at=case.created_at,
        status="complete",
        case=case,
    )


@router.get("", response_model=CaseListResponse)
async def list_cases(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> CaseListResponse:
    """List all cases with pagination."""
    all_cases = list(_cases.values())
    paginated = all_cases[offset : offset + limit]

    return CaseListResponse(
        total=len(all_cases),
        cases=[
            CaseResponse(
                case_id=c.case_id,
                created_at=c.created_at,
                status="complete",
                case=c,
            )
            for c in paginated
        ],
    )


@router.delete("/{case_id}", status_code=204)
async def delete_case(case_id: UUID) -> None:
    """Delete a case."""
    if case_id not in _cases:
        raise HTTPException(status_code=404, detail="Case not found")

    del _cases[case_id]
