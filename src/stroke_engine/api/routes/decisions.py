"""Decision evaluation API routes."""

from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from stroke_engine.core.models import DecisionResult, StrokeCase, TreatmentRecommendation

router = APIRouter()


class DecisionRequest(BaseModel):
    """Request to evaluate a decision for a case."""
    
    case_id: UUID


class DecisionResponse(BaseModel):
    """Response containing decision result."""
    
    decision: DecisionResult


# Import case storage (in production, use database)
from stroke_engine.api.routes.cases import _cases


@router.post("/evaluate", response_model=DecisionResponse)
async def evaluate_decision(request: DecisionRequest) -> DecisionResponse:
    """
    Evaluate treatment options for a stroke case.
    
    This endpoint runs the full decision engine pipeline:
    1. Validates eligibility for tPA and EVT
    2. Calculates expected benefits
    3. Generates recommendation
    4. Creates clinical workflow steps
    """
    if request.case_id not in _cases:
        raise HTTPException(status_code=404, detail="Case not found")
    
    case = _cases[request.case_id]
    
    # TODO: Replace with actual decision engine call
    # For now, return a placeholder decision
    from stroke_engine.decision import evaluate_case
    
    decision = evaluate_case(case)
    
    return DecisionResponse(decision=decision)


@router.get("/{decision_id}", response_model=DecisionResponse)
async def get_decision(decision_id: UUID) -> DecisionResponse:
    """Get a previously computed decision by ID."""
    # TODO: Implement decision storage and retrieval
    raise HTTPException(status_code=501, detail="Not implemented yet")
