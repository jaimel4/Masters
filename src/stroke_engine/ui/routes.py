"""Web UI routes for the Stroke Decision Engine."""

from datetime import datetime
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from stroke_engine.core.models import CenterType, StrokeCase
from stroke_engine.db import CaseRepository, DecisionRepository, get_db
from stroke_engine.decision import evaluate_case

# Set up templates
templates_dir = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
async def home(request: Request, db: Session = Depends(get_db)):
    """Render the home page."""
    repo = CaseRepository(db)
    recent_cases = repo.get_all(limit=5)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "recent_cases": recent_cases,
        },
    )


@router.get("/new-case", response_class=HTMLResponse)
async def new_case_form(request: Request):
    """Render the new case form."""
    return templates.TemplateResponse(
        "new_case.html",
        {"request": request},
    )


@router.post("/new-case", response_class=HTMLResponse)
async def create_and_evaluate_case(
    request: Request,
    db: Session = Depends(get_db),
    # Timing
    symptom_onset: str = Form(None),
    last_known_well: str = Form(None),
    arrival_time: str = Form(None),
    onset_unknown: str = Form("false"),
    wake_up_stroke: str = Form("false"),
    favorable_perfusion_imaging: str = Form(None),
    # Clinical
    nihss: int = Form(None),
    aspects: int = Form(None),
    mrs_baseline: int = Form(None),
    age: int = Form(None),
    # Vitals
    sbp_mmhg: int = Form(None),
    dbp_mmhg: int = Form(None),
    glucose_mmol: float = Form(None),
    # Labs
    inr: float = Form(None),
    platelet_count: int = Form(None),
    # History
    on_anticoagulation: str = Form("false"),
    anticoagulant_type: str = Form(None),
    last_anticoagulant_dose_hours: float = Form(None),
    anticoagulant_reversal_given: str = Form("false"),
    doac_level_known: str = Form("false"),
    doac_level_subtherapeutic: str = Form("false"),
    history_ich: str = Form("false"),
    recent_surgery_days: int = Form(None),
    # Imaging
    ich_detected: str = Form(None),
    lvo_detected: str = Form(None),
    lvo_probability: float = Form(None),
    # Logistics
    center_type: str = Form("primary"),
    transfer_time_minutes: int = Form(None),
):
    """Create a new case and redirect to evaluation."""

    # Parse datetime fields
    def parse_datetime(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value)
        except (ValueError, TypeError):
            return None

    # Parse boolean fields
    def parse_bool(value: str | None) -> bool | None:
        if value is None or value == "":
            return None
        return value.lower() == "true"

    # Create the case
    case = StrokeCase(
        symptom_onset=parse_datetime(symptom_onset),
        last_known_well=parse_datetime(last_known_well),
        arrival_time=parse_datetime(arrival_time) or datetime.now(),
        onset_unknown=onset_unknown.lower() == "true",
        wake_up_stroke=wake_up_stroke.lower() == "true",
        favorable_perfusion_imaging=parse_bool(favorable_perfusion_imaging),
        nihss=nihss,
        aspects=aspects,
        mrs_baseline=mrs_baseline,
        age=age,
        sbp_mmhg=sbp_mmhg,
        dbp_mmhg=dbp_mmhg,
        glucose_mmol=glucose_mmol,
        inr=inr,
        platelet_count=platelet_count,
        on_anticoagulation=on_anticoagulation.lower() == "true",
        anticoagulant_type=anticoagulant_type if anticoagulant_type else None,
        last_anticoagulant_dose_hours=last_anticoagulant_dose_hours,
        anticoagulant_reversal_given=anticoagulant_reversal_given.lower() == "true",
        doac_level_known=doac_level_known.lower() == "true",
        doac_level_subtherapeutic=doac_level_subtherapeutic.lower() == "true",
        history_ich=history_ich.lower() == "true",
        recent_surgery_days=recent_surgery_days,
        ich_detected=parse_bool(ich_detected),
        lvo_detected=parse_bool(lvo_detected),
        lvo_probability=lvo_probability,
        center_type=CenterType(center_type),
        transfer_time_minutes=transfer_time_minutes,
    )

    # Save to database
    repo = CaseRepository(db)
    repo.create(case)

    # Redirect to evaluation
    return RedirectResponse(url=f"/evaluate/{case.case_id}", status_code=303)


@router.get("/evaluate/{case_id}", response_class=HTMLResponse)
async def evaluate_case_page(
    request: Request,
    case_id: UUID,
    db: Session = Depends(get_db),
):
    """Evaluate a case and show results."""
    repo = CaseRepository(db)
    db_case = repo.get(case_id)

    if db_case is None:
        return templates.TemplateResponse(
            "base.html",
            {
                "request": request,
                "error": "Case not found",
            },
            status_code=404,
        )

    case = repo.to_domain(db_case)

    # Run decision engine
    decision = evaluate_case(case)

    # Save decision to database
    decision_repo = DecisionRepository(db)
    decision_repo.create(decision)

    return templates.TemplateResponse(
        "decision.html",
        {
            "request": request,
            "case": case,
            "decision": decision,
        },
    )


@router.get("/case/{case_id}", response_class=HTMLResponse)
async def view_case(
    request: Request,
    case_id: UUID,
    db: Session = Depends(get_db),
):
    """View case details."""
    repo = CaseRepository(db)
    db_case = repo.get(case_id)

    if db_case is None:
        return templates.TemplateResponse(
            "base.html",
            {
                "request": request,
                "error": "Case not found",
            },
            status_code=404,
        )

    # For now, redirect to evaluation
    # In future, could show a case details page
    return RedirectResponse(url=f"/evaluate/{case_id}", status_code=303)


@router.get("/cases", response_class=HTMLResponse)
async def list_cases(
    request: Request,
    db: Session = Depends(get_db),
):
    """List all cases."""
    repo = CaseRepository(db)
    cases = repo.get_all(limit=100)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "recent_cases": cases,
        },
    )
