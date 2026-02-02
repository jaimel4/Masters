"""Decision evaluation API routes."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from stroke_engine.core.models import DecisionResult
from stroke_engine.db import CaseRepository, DecisionRepository, get_db
from stroke_engine.decision import evaluate_case

router = APIRouter()


class DecisionRequest(BaseModel):
    """Request to evaluate a decision for a case."""

    case_id: UUID


class DecisionResponse(BaseModel):
    """Response containing decision result."""

    decision: DecisionResult


@router.post("/evaluate", response_model=DecisionResponse)
async def evaluate_decision(
    request: DecisionRequest,
    db: Session = Depends(get_db),
) -> DecisionResponse:
    """
    Evaluate treatment options for a stroke case.

    This endpoint runs the full decision engine pipeline:
    1. Validates eligibility for tPA and EVT
    2. Calculates expected benefits
    3. Generates recommendation
    4. Creates clinical workflow steps
    """
    # Get case from database
    case_repo = CaseRepository(db)
    db_case = case_repo.get(request.case_id)

    if db_case is None:
        raise HTTPException(status_code=404, detail="Case not found")

    case = case_repo.to_domain(db_case)

    # Run decision engine
    decision = evaluate_case(case)

    # Persist decision
    decision_repo = DecisionRepository(db)
    decision_repo.create(decision)

    return DecisionResponse(decision=decision)


@router.get("/{decision_id}", response_model=DecisionResponse)
async def get_decision(decision_id: UUID, db: Session = Depends(get_db)) -> DecisionResponse:
    """Get a previously computed decision by ID."""
    decision_repo = DecisionRepository(db)
    db_decision = decision_repo.get(decision_id)

    if db_decision is None:
        raise HTTPException(status_code=404, detail="Decision not found")

    # Note: Full reconstruction from ORM would require more work
    # For now, return a simplified response
    raise HTTPException(status_code=501, detail="Full decision retrieval not yet implemented")


@router.get("/case/{case_id}/latest", response_model=DecisionResponse)
async def get_latest_decision_for_case(
    case_id: UUID,
    db: Session = Depends(get_db),
) -> DecisionResponse:
    """Get the most recent decision for a case."""
    # Verify case exists
    case_repo = CaseRepository(db)
    if case_repo.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")

    # Get latest decision
    decision_repo = DecisionRepository(db)
    db_decision = decision_repo.get_latest_for_case(case_id)

    if db_decision is None:
        raise HTTPException(status_code=404, detail="No decision found for this case")

    # For now, re-evaluate to get full decision object
    # In production, would reconstruct from stored data
    case = case_repo.to_domain(case_repo.get(case_id))  # type: ignore
    decision = evaluate_case(case)

    return DecisionResponse(decision=decision)
