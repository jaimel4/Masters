"""Report generation API routes."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.orm import Session

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.db import CaseRepository, DecisionRepository, get_db
from stroke_engine.decision import evaluate_case
from stroke_engine.report import generate_decision_pdf

router = APIRouter(prefix="/report", tags=["report"], dependencies=[Depends(get_current_user)])


@router.get(
    "/case/{case_id}",
    response_class=Response,
    summary="Download PDF report",
    description="Generate and download a PDF report for a case (summary, recommendation, eligibility, steps, warnings). If no decision exists, case is evaluated first.",
    response_description="PDF file attachment",
)
async def get_case_report(
    case_id: UUID,
    db: Session = Depends(get_db),
) -> Response:
    case_repo = CaseRepository(db)
    db_case = case_repo.get(case_id)

    if db_case is None:
        raise HTTPException(status_code=404, detail="Case not found")

    case = case_repo.to_domain(db_case)

    # Get or create decision
    decision_repo = DecisionRepository(db)
    db_decision = decision_repo.get_latest_for_case(case_id)

    if db_decision is None:
        # Evaluate to create decision
        decision = evaluate_case(case)
        decision_repo.create(decision)
    else:
        # Re-evaluate to get full DecisionResult (we don't reconstruct from ORM)
        decision = evaluate_case(case)

    pdf_bytes = generate_decision_pdf(case, decision)
    filename = f"stroke-report-{case_id}.pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )
