"""Decision evaluation API routes."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.core.models import DecisionResult
from stroke_engine.db import CaseRepository, DecisionRepository, get_db
from stroke_engine.decision import evaluate_case

router = APIRouter(dependencies=[Depends(get_current_user)])


class DecisionRequest(BaseModel):
    """Request to evaluate a decision for a case."""

    case_id: UUID


class DecisionResponse(BaseModel):
    """Response containing decision result."""

    decision: DecisionResult


@router.post(
    "/evaluate",
    response_model=DecisionResponse,
    summary="Evaluate decision",
    description="Run the full decision engine for a case: tPA/EVT eligibility, benefit estimates, recommendation (tPA only, EVT only, bridging, conservative), confidence, clinical steps. Case must exist. Decision is persisted.",
    response_description="Decision result with recommendation, eligibility, confidence, steps",
)
async def evaluate_decision(
    request: DecisionRequest,
    db: Session = Depends(get_db),
) -> DecisionResponse:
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


@router.get(
    "/{decision_id}",
    response_model=DecisionResponse,
    summary="Get decision by ID",
    description="Retrieve a stored decision by UUID. Reconstructs full DecisionResult from database.",
    response_description="Stored decision with recommendation, eligibility, steps",
)
async def get_decision(decision_id: UUID, db: Session = Depends(get_db)) -> DecisionResponse:
    decision_repo = DecisionRepository(db)
    db_decision = decision_repo.get(decision_id)

    if db_decision is None:
        raise HTTPException(status_code=404, detail="Decision not found")

    decision = decision_repo.to_domain(db_decision)
    return DecisionResponse(decision=decision)


@router.get(
    "/case/{case_id}/latest",
    response_model=DecisionResponse,
    summary="Get latest decision for case",
    description="Return the most recent decision for a case. Re-evaluates to return full DecisionResult. Returns 404 if case or decision not found.",
    response_description="Latest decision for the case",
)
async def get_latest_decision_for_case(
    case_id: UUID,
    db: Session = Depends(get_db),
) -> DecisionResponse:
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
