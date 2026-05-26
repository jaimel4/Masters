"""Web UI routes for the Stroke Decision Engine."""

import logging
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from stroke_engine.api.dependencies import get_csrf_token
from stroke_engine.api.routes.telestroke import _transfer_engine
from stroke_engine.core.models import (
    CenterType,
    FacilityTier,
    ScreeningCase,
    StrokeCase,
    TelestrokeSession,
    TelestrokeSessionStatus,
    TreatmentRecommendation,
)
from stroke_engine.db import CaseRepository, DecisionRepository, TelestrokeSessionRepository, get_db
from stroke_engine.decision import evaluate_case
from stroke_engine.decision.screening import ScreeningEngine

logger = logging.getLogger(__name__)

# Set up templates
templates_dir = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))

router = APIRouter()


def _ctx(request: Request, **kwargs) -> dict:
    """Build a template context with common variables.

    Injects ``lowbw=True`` when the ``?lowbw=1`` query parameter is present,
    so that base.html can conditionally load the low-bandwidth stylesheet.
    Reads user_role and user_name from session cookies set at login.
    Injects ``csrf_token`` for form protection.
    """
    lowbw = request.query_params.get("lowbw") == "1"
    user_role = request.cookies.get("user_role", "")
    user_name = request.cookies.get("user_name", "")
    user_facility = request.cookies.get("user_facility", "")
    csrf_token = get_csrf_token(request)
    return {
        "request": request,
        "lowbw": lowbw,
        "user_role": user_role,
        "user_name": user_name,
        "user_facility": user_facility,
        "csrf_token": csrf_token,
        **kwargs,
    }


def _require_spoke(request: Request):
    """Redirect to spoke login if not authenticated as spoke user."""
    role = request.cookies.get("user_role", "")
    if role not in ("clinician", "paramedic"):
        return RedirectResponse(url="/spoke/login", status_code=303)
    return None


def _require_hub(request: Request):
    """Redirect to hub login if not authenticated as hub user."""
    role = request.cookies.get("user_role", "")
    if role != "specialist":
        return RedirectResponse(url="/hub/login", status_code=303)
    return None


# --------------------------------------------------------------------------
# Triage PWA (standalone page — not wrapped in base.html for PWA reasons)
# --------------------------------------------------------------------------


@router.get("/sw.js")
async def service_worker():
    """Serve service worker from root scope (required for PWA scope coverage).

    Service workers can only control pages within their scope. Serving
    from /static/sw.js would limit scope to /static/. By serving from
    root, the SW covers all pages including /triage.
    """
    sw_path = Path(__file__).parent / "static" / "sw.js"
    return FileResponse(
        str(sw_path),
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


@router.get("/triage", response_class=HTMLResponse)
async def triage_page(request: Request):
    """Redirect to spoke triage. Kept for PWA service worker compatibility."""
    return RedirectResponse(url="/spoke/triage", status_code=303)


# --------------------------------------------------------------------------
# Telestroke UI — Dashboard, session detail, form handlers
# --------------------------------------------------------------------------


def _role_redirect(request: Request):
    """Redirect authenticated users to their role-specific dashboard."""
    role = request.cookies.get("user_role", "")
    if role in ("clinician", "paramedic"):
        return RedirectResponse(url="/spoke/", status_code=303)
    if role == "specialist":
        return RedirectResponse(url="/hub/", status_code=303)
    return None


@router.get("/telestroke", response_class=HTMLResponse)
async def telestroke_dashboard(request: Request, db: Session = Depends(get_db)):
    """Render the telestroke dashboard with session overview."""
    redirect = _role_redirect(request)
    if redirect:
        return redirect
    repo = TelestrokeSessionRepository(db)
    all_sessions_orm = repo.get_all(limit=1000)
    all_sessions = [repo.to_domain(s) for s in all_sessions_orm]

    active_statuses = {
        TelestrokeSessionStatus.INITIATED,
        TelestrokeSessionStatus.CONNECTED,
        TelestrokeSessionStatus.ASSESSING,
        TelestrokeSessionStatus.DECISION_MADE,
    }
    active = [s for s in all_sessions if s.status in active_statuses]
    completed = [
        s
        for s in all_sessions
        if s.status in (TelestrokeSessionStatus.COMPLETED, TelestrokeSessionStatus.ABANDONED)
    ]

    today = datetime.now().date()
    completed_today = sum(1 for s in completed if s.completed_at and s.completed_at.date() == today)

    return templates.TemplateResponse(
        "telestroke_dashboard.html",
        _ctx(
            request,
            active_sessions=active,
            completed_sessions=completed[:20],
            active_count=len(active),
            completed_today=completed_today,
            total_count=len(all_sessions),
        ),
    )


@router.get("/telestroke/new", response_class=HTMLResponse)
async def telestroke_new_form(request: Request):
    """Render the new session form — redirect authenticated users to role-specific form."""
    role = request.cookies.get("user_role", "")
    if role in ("clinician", "paramedic"):
        return RedirectResponse(url="/spoke/session/new", status_code=303)
    return templates.TemplateResponse("telestroke_new.html", _ctx(request))


@router.post("/telestroke/new", response_class=HTMLResponse)
async def telestroke_create_session(
    request: Request,
    db: Session = Depends(get_db),
    spoke_facility_name: str = Form(...),
    spoke_facility_tier: str = Form("district"),
    spoke_clinician_name: str = Form(None),
    spoke_clinician_role: str = Form(None),
    ct_available: str = Form("false"),
    ct_transmitted: str = Form("false"),
    patient_age: int = Form(None),
    initial_nihss: int = Form(None),
    onset_description: str = Form(None),
):
    """Handle new session form submission."""
    case_id = uuid4()

    session = TelestrokeSession(
        case_id=case_id,
        status=TelestrokeSessionStatus.INITIATED,
        spoke_facility_name=spoke_facility_name,
        spoke_facility_tier=FacilityTier(spoke_facility_tier),
        spoke_clinician_name=spoke_clinician_name or None,
        spoke_clinician_role=spoke_clinician_role or None,
        ct_available=ct_available.lower() == "true",
        ct_transmitted=ct_transmitted.lower() == "true",
        nihss_score=initial_nihss,
    )

    repo = TelestrokeSessionRepository(db)
    repo.create(session)
    return RedirectResponse(url=f"/telestroke/session/{session.session_id}", status_code=303)


@router.get("/telestroke/session/{session_id}", response_class=HTMLResponse)
async def telestroke_session_detail(
    request: Request, session_id: UUID, db: Session = Depends(get_db)
):
    """Render the session detail — redirect authenticated users to role-specific view."""
    role = request.cookies.get("user_role", "")
    if role in ("clinician", "paramedic"):
        return RedirectResponse(url=f"/spoke/session/{session_id}", status_code=303)
    if role == "specialist":
        return RedirectResponse(url=f"/hub/session/{session_id}", status_code=303)
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return templates.TemplateResponse(
            "base.html",
            {"request": request, "error": "Session not found"},
            status_code=404,
        )
    session = repo.to_domain(db_session)
    return templates.TemplateResponse(
        "telestroke_session.html",
        {"request": request, "session": session},
    )


@router.post("/telestroke/session/{session_id}/connect", response_class=HTMLResponse)
async def telestroke_connect(
    session_id: UUID,
    db: Session = Depends(get_db),
    hub_facility_name: str = Form(...),
    hub_specialist_name: str = Form(...),
):
    """Hub specialist connects to the session."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/telestroke", status_code=303)

    session = repo.to_domain(db_session)
    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.CONNECTED,
            "connected_at": datetime.now(),
            "hub_facility_name": hub_facility_name,
            "hub_specialist_name": hub_specialist_name,
        }
    )
    repo.update(session_id, updated)
    return RedirectResponse(url=f"/telestroke/session/{session_id}", status_code=303)


@router.get("/telestroke/session/{session_id}/clinical", response_class=HTMLResponse)
async def telestroke_clinical_form(
    request: Request, session_id: UUID, db: Session = Depends(get_db)
):
    """Render the clinical data update form."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/telestroke", status_code=303)
    session = repo.to_domain(db_session)
    return templates.TemplateResponse(
        "telestroke_clinical.html",
        {"request": request, "session": session},
    )


@router.post("/telestroke/session/{session_id}/clinical", response_class=HTMLResponse)
async def telestroke_update_clinical(
    session_id: UUID,
    db: Session = Depends(get_db),
    nihss_score: int = Form(None),
    nihss_assessed_by: str = Form(None),
    ct_available: str = Form(None),
    ct_transmitted: str = Form(None),
    ai_ich_detected: str = Form(None),
    ai_ich_confidence: float = Form(None),
    ai_ich_volume_ml: float = Form(None),
):
    """Handle clinical data update form submission."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/telestroke", status_code=303)

    session = repo.to_domain(db_session)
    updates: dict = {}
    if nihss_score is not None:
        updates["nihss_score"] = nihss_score
    if nihss_assessed_by and nihss_assessed_by != "":
        updates["nihss_assessed_by"] = nihss_assessed_by
    if ct_available and ct_available != "":
        updates["ct_available"] = ct_available.lower() == "true"
    if ct_transmitted and ct_transmitted != "":
        updates["ct_transmitted"] = ct_transmitted.lower() == "true"
    if ai_ich_detected and ai_ich_detected != "":
        updates["ai_ich_detected"] = ai_ich_detected.lower() == "true"
    if ai_ich_confidence is not None:
        updates["ai_ich_confidence"] = ai_ich_confidence
    if ai_ich_volume_ml is not None:
        updates["ai_ich_volume_ml"] = ai_ich_volume_ml

    if session.status == TelestrokeSessionStatus.CONNECTED:
        updates["status"] = TelestrokeSessionStatus.ASSESSING

    updated = session.model_copy(update=updates)
    repo.update(session_id, updated)

    return RedirectResponse(url=f"/telestroke/session/{session_id}", status_code=303)


@router.post("/telestroke/session/{session_id}/run-engine", response_class=HTMLResponse)
async def telestroke_run_engine(session_id: UUID, db: Session = Depends(get_db)):
    """Run the decision engine on the session's case data."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/telestroke", status_code=303)

    session = repo.to_domain(db_session)
    try:
        case = StrokeCase(
            case_id=session.case_id,
            center_type="primary",
            nihss=session.nihss_score,
            ich_detected=session.ai_ich_detected,
        )
        decision = evaluate_case(case)
        updated = session.model_copy(
            update={
                "engine_recommendation": decision.recommendation,
                "engine_confidence": decision.confidence,
            }
        )
        repo.update(session_id, updated)
    except Exception as exc:
        logger.warning("Decision engine failed for telestroke session %s", session_id, exc_info=exc)

    return RedirectResponse(url=f"/telestroke/session/{session_id}", status_code=303)


@router.post(
    "/telestroke/session/{session_id}/specialist-decision",
    response_class=HTMLResponse,
)
async def telestroke_specialist_decision(
    session_id: UUID,
    db: Session = Depends(get_db),
    recommendation: str = Form(...),
    agrees_with_engine: str = Form(None),
    override_rationale: str = Form(None),
    specialist_notes: str = Form(None),
    thrombolysis_administered: str = Form(None),
    thrombolytic_agent: str = Form(None),
    transfer_initiated: str = Form(None),
    transfer_destination: str = Form(None),
):
    """Handle specialist decision form submission."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/telestroke", status_code=303)

    session = repo.to_domain(db_session)
    updates: dict = {
        "status": TelestrokeSessionStatus.DECISION_MADE,
        "decision_at": datetime.now(),
        "specialist_recommendation": TreatmentRecommendation(recommendation),
        "specialist_agrees_with_engine": (
            agrees_with_engine == "true" if agrees_with_engine else None
        ),
        "override_rationale": override_rationale or None,
        "specialist_notes": specialist_notes or None,
        "thrombolysis_administered": (
            thrombolysis_administered == "true" if thrombolysis_administered else None
        ),
        "thrombolytic_agent": thrombolytic_agent or None,
        "transfer_initiated": transfer_initiated == "true" if transfer_initiated else None,
        "transfer_destination": transfer_destination or None,
    }

    updated = session.model_copy(update=updates)
    repo.update(session_id, updated)

    return RedirectResponse(url=f"/telestroke/session/{session_id}", status_code=303)


@router.post(
    "/telestroke/session/{session_id}/evaluate-transfer",
    response_class=HTMLResponse,
)
async def telestroke_eval_transfer(
    session_id: UUID,
    db: Session = Depends(get_db),
    transfer_minutes: int = Form(None),
    direct_to_hub_minutes: int = Form(None),
):
    """Run the transfer evaluation engine."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/telestroke", status_code=303)

    session = repo.to_domain(db_session)
    try:
        case = StrokeCase(
            case_id=session.case_id,
            center_type="primary",
            nihss=session.nihss_score,
            ich_detected=session.ai_ich_detected,
        )
        decision = _transfer_engine.evaluate(
            case=case,
            transfer_minutes=transfer_minutes,
            origin_facility=session.spoke_facility_tier,
            direct_to_hub_minutes=direct_to_hub_minutes,
        )
        updated = session.model_copy(update={"transfer_decision": decision})
        repo.update(session_id, updated)
    except Exception as exc:
        logger.warning(
            "Transfer evaluation failed for telestroke session %s", session_id, exc_info=exc
        )

    return RedirectResponse(url=f"/telestroke/session/{session_id}", status_code=303)


@router.post("/telestroke/session/{session_id}/complete", response_class=HTMLResponse)
async def telestroke_complete(session_id: UUID, db: Session = Depends(get_db)):
    """Complete the telestroke session."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/telestroke", status_code=303)

    session = repo.to_domain(db_session)
    now = datetime.now()
    duration = int((now - session.initiated_at).total_seconds() / 60)
    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.COMPLETED,
            "completed_at": now,
            "session_duration_minutes": duration,
        }
    )
    repo.update(session_id, updated)

    return RedirectResponse(url=f"/telestroke/session/{session_id}", status_code=303)


@router.post("/telestroke/session/{session_id}/abandon", response_class=HTMLResponse)
async def telestroke_abandon(session_id: UUID, db: Session = Depends(get_db)):
    """Abandon the telestroke session."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/telestroke", status_code=303)

    session = repo.to_domain(db_session)
    now = datetime.now()
    duration = int((now - session.initiated_at).total_seconds() / 60)
    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.ABANDONED,
            "completed_at": now,
            "session_duration_minutes": duration,
        }
    )
    repo.update(session_id, updated)

    return RedirectResponse(url="/telestroke", status_code=303)


# --------------------------------------------------------------------------
# Spoke Frontend (mobile-first telestroke interface)
# --------------------------------------------------------------------------


@router.get("/spoke/login", response_class=HTMLResponse)
async def spoke_login_page(request: Request):
    """Render spoke clinician login page."""
    return templates.TemplateResponse("spoke/login.html", _ctx(request))


@router.get("/spoke/", response_class=HTMLResponse)
async def spoke_dashboard(request: Request, db: Session = Depends(get_db)):
    """Render the spoke clinician dashboard."""
    redirect = _require_spoke(request)
    if redirect:
        return redirect
    repo = TelestrokeSessionRepository(db)
    all_sessions_orm = repo.get_all(limit=1000)
    all_sessions = [repo.to_domain(s) for s in all_sessions_orm]

    active_statuses = {
        TelestrokeSessionStatus.INITIATED,
        TelestrokeSessionStatus.CONNECTED,
        TelestrokeSessionStatus.ASSESSING,
        TelestrokeSessionStatus.DECISION_MADE,
    }
    active = [s for s in all_sessions if s.status in active_statuses]
    completed = [
        s
        for s in all_sessions
        if s.status in (TelestrokeSessionStatus.COMPLETED, TelestrokeSessionStatus.ABANDONED)
    ]

    return templates.TemplateResponse(
        "spoke/dashboard.html",
        _ctx(
            request,
            active_sessions=active,
            completed_sessions=completed,
            spoke_facility_name=request.headers.get("X-Facility-Name", "District Hospital"),
        ),
    )


@router.get("/spoke/session/new", response_class=HTMLResponse)
async def spoke_new_session(request: Request):
    """Render new session form for spoke clinicians."""
    redirect = _require_spoke(request)
    if redirect:
        return redirect
    return templates.TemplateResponse("spoke/new_session.html", _ctx(request))


@router.post("/spoke/session/new", response_class=HTMLResponse)
async def spoke_create_session(
    request: Request,
    db: Session = Depends(get_db),
    spoke_facility_name: str = Form(...),
    spoke_facility_tier: str = Form("district"),
    spoke_clinician_name: str = Form(None),
    spoke_clinician_role: str = Form(None),
    ct_available: str = Form("false"),
    ct_transmitted: str = Form("false"),
    patient_age: int = Form(None),
    initial_nihss: int = Form(None),
    onset_description: str = Form(None),
):
    """Handle spoke new session form submission — redirects to /spoke/session/{id}."""
    session = TelestrokeSession(
        case_id=uuid4(),
        status=TelestrokeSessionStatus.INITIATED,
        spoke_facility_name=spoke_facility_name,
        spoke_facility_tier=FacilityTier(spoke_facility_tier),
        spoke_clinician_name=spoke_clinician_name or None,
        spoke_clinician_role=spoke_clinician_role or None,
        ct_available=ct_available.lower() == "true",
        ct_transmitted=ct_transmitted.lower() == "true",
        nihss_score=initial_nihss,
    )

    repo = TelestrokeSessionRepository(db)
    repo.create(session)
    return RedirectResponse(url=f"/spoke/session/{session.session_id}", status_code=303)


@router.get("/spoke/session/{session_id}", response_class=HTMLResponse)
async def spoke_session_detail(request: Request, session_id: UUID, db: Session = Depends(get_db)):
    """Render the spoke session detail page."""
    redirect = _require_spoke(request)
    if redirect:
        return redirect
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return templates.TemplateResponse(
            "base.html",
            {"request": request, "error": "Session not found"},
            status_code=404,
        )
    session = repo.to_domain(db_session)
    error = request.query_params.get("error")
    return templates.TemplateResponse(
        "spoke/session.html",
        _ctx(request, session=session, error=error),
    )


@router.get("/spoke/triage", response_class=HTMLResponse)
async def spoke_triage(request: Request):
    """Render offline triage tool for spoke clinicians."""
    redirect = _require_spoke(request)
    if redirect:
        return redirect
    return templates.TemplateResponse("triage.html", _ctx(request))


@router.get("/chw", response_class=HTMLResponse)
async def chw_screening_redirect(request: Request):
    """Redirect /chw to /chw/screen."""
    return RedirectResponse(url="/chw/screen", status_code=303)


@router.get("/chw/screen", response_class=HTMLResponse)
async def chw_screening(request: Request):
    """Render CHW community stroke screening PWA."""
    from stroke_engine.core.config import get_settings

    return templates.TemplateResponse(
        "chw_screening.html",
        _ctx(request, demo_mode=get_settings().demo_mode),
    )


@router.get("/spoke/screening", response_class=HTMLResponse)
async def spoke_screening_form(request: Request):
    """Render the stroke risk screening wizard."""
    redirect = _require_spoke(request)
    if redirect:
        return redirect
    return templates.TemplateResponse("spoke/screening.html", _ctx(request))


@router.post("/spoke/screening", response_class=HTMLResponse)
async def spoke_screening_submit(
    request: Request,
    patient_age: int = Form(...),
    patient_sex: str = Form(...),
    sbp_mmhg: int = Form(None),
    dbp_mmhg: int = Form(None),
    bmi: float = Form(None),
    avg_glucose_level: float = Form(None),
    has_hypertension: str = Form(None),
    has_diabetes: str = Form(None),
    has_af: str = Form(None),
    has_chf: str = Form(None),
    prior_stroke_tia: str = Form(None),
    has_vascular_disease: str = Form(None),
    current_smoker: str = Form(None),
    prior_cvd: str = Form(None),
    on_hypertension_treatment: str = Form(None),
    has_lvh: str = Form(None),
    is_tia_presentation: str = Form(None),
    tia_unilateral_weakness: str = Form(None),
    tia_speech_impairment: str = Form(None),
    tia_duration_minutes: int = Form(None),
    prior_mi: str = Form(None),
    has_pad: str = Form(None),
    other_cvd_not_mi_stroke: str = Form(None),
    prior_tia_additional: str = Form(None),
):
    """Process screening form and display results."""
    redirect = _require_spoke(request)
    if redirect:
        return redirect

    case = ScreeningCase(
        patient_age=patient_age,
        patient_sex=patient_sex,
        sbp_mmhg=sbp_mmhg,
        dbp_mmhg=dbp_mmhg,
        bmi=bmi,
        avg_glucose_level=avg_glucose_level,
        has_hypertension=has_hypertension == "true",
        has_diabetes=has_diabetes == "true",
        has_af=has_af == "true",
        has_chf=has_chf == "true",
        prior_stroke_tia=prior_stroke_tia == "true",
        has_vascular_disease=has_vascular_disease == "true",
        current_smoker=current_smoker == "true",
        prior_cvd=prior_cvd == "true",
        on_hypertension_treatment=on_hypertension_treatment == "true",
        has_lvh=has_lvh == "true",
        is_tia_presentation=is_tia_presentation == "true",
        tia_unilateral_weakness=tia_unilateral_weakness == "true",
        tia_speech_impairment=tia_speech_impairment == "true",
        tia_duration_minutes=tia_duration_minutes,
        prior_mi=prior_mi == "true",
        has_pad=has_pad == "true",
        other_cvd_not_mi_stroke=other_cvd_not_mi_stroke == "true",
        prior_tia_additional=prior_tia_additional == "true",
    )

    engine = ScreeningEngine()
    result = engine.evaluate(case)

    return templates.TemplateResponse("spoke/screening_result.html", _ctx(request, result=result))


@router.post("/spoke/session/{session_id}/clinical", response_class=HTMLResponse)
async def spoke_update_clinical(
    session_id: UUID,
    db: Session = Depends(get_db),
    nihss_score: int = Form(None),
    nihss_assessed_by: str = Form(None),
    ct_available: str = Form(None),
    ct_transmitted: str = Form(None),
    sbp_mmhg: int = Form(None),
    dbp_mmhg: int = Form(None),
    heart_rate: int = Form(None),
    glucose_mmol: float = Form(None),
):
    """Handle spoke clinical data update — redirects back to /spoke/session/{id}."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/spoke/", status_code=303)

    session = repo.to_domain(db_session)
    updates: dict = {}
    if nihss_score is not None:
        updates["nihss_score"] = nihss_score
    if nihss_assessed_by and nihss_assessed_by != "":
        updates["nihss_assessed_by"] = nihss_assessed_by
    # Checkboxes: unchecked = not sent = None, so default to False when absent
    updates["ct_available"] = ct_available is not None and ct_available.lower() == "true"
    updates["ct_transmitted"] = ct_transmitted is not None and ct_transmitted.lower() == "true"
    if sbp_mmhg is not None:
        updates["sbp_mmhg"] = sbp_mmhg
    if dbp_mmhg is not None:
        updates["dbp_mmhg"] = dbp_mmhg
    if heart_rate is not None:
        updates["heart_rate"] = heart_rate
    if glucose_mmol is not None:
        updates["glucose_mmol"] = glucose_mmol

    if session.status == TelestrokeSessionStatus.CONNECTED:
        updates["status"] = TelestrokeSessionStatus.ASSESSING

    updated = session.model_copy(update=updates)
    repo.update(session_id, updated)

    return RedirectResponse(url=f"/spoke/session/{session_id}", status_code=303)


@router.post("/spoke/session/{session_id}/run-engine", response_class=HTMLResponse)
async def spoke_run_engine(session_id: UUID, db: Session = Depends(get_db)):
    """Run the decision engine — redirects back to /spoke/session/{id}."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/spoke/", status_code=303)

    session = repo.to_domain(db_session)
    try:
        case = StrokeCase(
            case_id=session.case_id,
            center_type="primary",
            nihss=session.nihss_score,
            ich_detected=session.ai_ich_detected,
        )
        decision = evaluate_case(case)
        updated = session.model_copy(
            update={
                "engine_recommendation": decision.recommendation,
                "engine_confidence": decision.confidence,
            }
        )
        repo.update(session_id, updated)
    except Exception as exc:
        logger.warning("Decision engine failed for session %s", session_id, exc_info=exc)
        error = quote_plus("Decision engine failed. Please check clinical data and try again.")
        return RedirectResponse(url=f"/spoke/session/{session_id}?error={error}", status_code=303)

    return RedirectResponse(url=f"/spoke/session/{session_id}", status_code=303)


@router.post("/spoke/session/{session_id}/abandon", response_class=HTMLResponse)
async def spoke_abandon(session_id: UUID, db: Session = Depends(get_db)):
    """Abandon session — redirects back to /spoke/ dashboard."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/spoke/", status_code=303)

    session = repo.to_domain(db_session)
    now = datetime.now()
    duration = int((now - session.initiated_at).total_seconds() / 60)
    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.ABANDONED,
            "completed_at": now,
            "session_duration_minutes": duration,
        }
    )
    repo.update(session_id, updated)

    return RedirectResponse(url="/spoke/", status_code=303)


@router.post("/spoke/session/{session_id}/complete", response_class=HTMLResponse)
async def spoke_complete(session_id: UUID, db: Session = Depends(get_db)):
    """Complete session — redirects back to /spoke/ dashboard."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/spoke/", status_code=303)

    session = repo.to_domain(db_session)
    now = datetime.now()
    duration = int((now - session.initiated_at).total_seconds() / 60)
    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.COMPLETED,
            "completed_at": now,
            "session_duration_minutes": duration,
        }
    )
    repo.update(session_id, updated)

    return RedirectResponse(url="/spoke/", status_code=303)


# --------------------------------------------------------------------------
# Hub Frontend (specialist desktop dashboard)
# --------------------------------------------------------------------------


@router.get("/hub/login", response_class=HTMLResponse)
async def hub_login_page(request: Request):
    """Render hub specialist login page."""
    return templates.TemplateResponse("hub/login.html", _ctx(request))


@router.get("/hub/", response_class=HTMLResponse)
async def hub_dashboard(request: Request, db: Session = Depends(get_db)):
    """Render the hub specialist dashboard with prioritized session queue."""
    redirect = _require_hub(request)
    if redirect:
        return redirect
    from datetime import datetime as dt

    repo = TelestrokeSessionRepository(db)
    all_sessions_orm = repo.get_all(limit=1000)
    all_sessions = [repo.to_domain(s) for s in all_sessions_orm]

    # Filter active sessions only
    active_statuses = {
        TelestrokeSessionStatus.INITIATED,
        TelestrokeSessionStatus.CONNECTED,
        TelestrokeSessionStatus.ASSESSING,
        TelestrokeSessionStatus.DECISION_MADE,
    }
    active = [s for s in all_sessions if s.status in active_statuses]

    # Categorize by urgency
    high_priority = []
    standard_priority = []
    low_priority = []

    for session in active:
        # High priority: NIHSS >= 6 (potential LVO) or no NIHSS yet (unknown severity)
        if session.nihss_score is None or session.nihss_score >= 6:
            high_priority.append(session)
        # Standard priority: NIHSS 5-15 (moderate stroke)
        elif 5 <= session.nihss_score <= 15:
            standard_priority.append(session)
        # Low priority: NIHSS < 5 (minor stroke)
        else:
            low_priority.append(session)

    # Count completed today
    today = dt.now().date()
    completed = [
        s
        for s in all_sessions
        if s.status in (TelestrokeSessionStatus.COMPLETED, TelestrokeSessionStatus.ABANDONED)
    ]
    completed_today = sum(1 for s in completed if s.completed_at and s.completed_at.date() == today)

    # Calculate waiting time helper
    def waiting_time(session):
        """Human-readable time since initiation."""
        delta = dt.now() - session.initiated_at
        minutes = int(delta.total_seconds() / 60)
        if minutes < 60:
            return f"{minutes}min"
        elif minutes < 1440:
            return f"{minutes // 60}h {minutes % 60}min"
        else:
            return session.initiated_at.strftime("%d %b %Y")

    return templates.TemplateResponse(
        "hub/dashboard.html",
        _ctx(
            request,
            high_priority_sessions=high_priority,
            standard_priority_sessions=standard_priority,
            low_priority_sessions=low_priority,
            active_count=len(active),
            waiting_count=len([s for s in active if s.status == TelestrokeSessionStatus.INITIATED]),
            completed_today=completed_today,
            waiting_time=waiting_time,
        ),
    )


@router.get("/hub/analytics", response_class=HTMLResponse)
async def hub_analytics_dashboard(request: Request, db: Session = Depends(get_db)):
    """Render the hub analytics dashboard with quality metrics and trends."""
    redirect = _require_hub(request)
    if redirect:
        return redirect

    from stroke_engine.analytics.kpis import StrokeRegistryKPIs

    # Compute KPIs for display
    kpi_engine = StrokeRegistryKPIs(db)
    kpis = kpi_engine.compute_all_kpis()

    return templates.TemplateResponse(
        "hub/analytics.html",
        _ctx(request, kpis=kpis),
    )


@router.get("/hub/session/{session_id}", response_class=HTMLResponse)
async def hub_session_detail(request: Request, session_id: UUID, db: Session = Depends(get_db)):
    """Render the hub session detail page."""
    redirect = _require_hub(request)
    if redirect:
        return redirect
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return templates.TemplateResponse(
            "base.html",
            {"request": request, "error": "Session not found"},
            status_code=404,
        )
    session = repo.to_domain(db_session)
    error = request.query_params.get("error")
    return templates.TemplateResponse(
        "hub/session.html",
        _ctx(request, session=session, error=error),
    )


@router.post("/hub/session/{session_id}/connect", response_class=HTMLResponse)
async def hub_connect(
    session_id: UUID,
    db: Session = Depends(get_db),
    hub_facility_name: str = Form("Academic Hospital"),
    hub_specialist_name: str = Form(None),
):
    """Hub specialist connects to a session — redirects back to /hub/session/{id}."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/hub/", status_code=303)

    session = repo.to_domain(db_session)
    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.CONNECTED,
            "connected_at": datetime.now(),
            "hub_facility_name": hub_facility_name,
            "hub_specialist_name": hub_specialist_name,
        }
    )
    repo.update(session_id, updated)
    return RedirectResponse(url=f"/hub/session/{session_id}", status_code=303)


@router.post("/hub/session/{session_id}/specialist-decision", response_class=HTMLResponse)
async def hub_specialist_decision(
    session_id: UUID,
    db: Session = Depends(get_db),
    recommendation: str = Form(...),
    agrees_with_engine: str = Form(None),
    override_rationale: str = Form(None),
    specialist_notes: str = Form(None),
    thrombolysis_administered: str = Form(None),
    thrombolytic_agent: str = Form(None),
    transfer_initiated: str = Form(None),
    transfer_destination: str = Form(None),
):
    """Handle specialist decision — redirects back to /hub/session/{id}."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/hub/", status_code=303)

    session = repo.to_domain(db_session)
    updates: dict = {
        "status": TelestrokeSessionStatus.DECISION_MADE,
        "decision_at": datetime.now(),
        "specialist_recommendation": TreatmentRecommendation(recommendation),
        "specialist_agrees_with_engine": (
            agrees_with_engine == "true" if agrees_with_engine else None
        ),
        "override_rationale": override_rationale or None,
        "specialist_notes": specialist_notes or None,
        "thrombolysis_administered": (
            thrombolysis_administered == "true" if thrombolysis_administered else None
        ),
        "thrombolytic_agent": thrombolytic_agent or None,
        "transfer_initiated": transfer_initiated == "true" if transfer_initiated else None,
        "transfer_destination": transfer_destination or None,
    }

    updated = session.model_copy(update=updates)
    repo.update(session_id, updated)

    return RedirectResponse(url=f"/hub/session/{session_id}", status_code=303)


@router.post("/hub/session/{session_id}/run-engine", response_class=HTMLResponse)
async def hub_run_engine(session_id: UUID, db: Session = Depends(get_db)):
    """Run the decision engine — redirects back to /hub/session/{id}."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/hub/", status_code=303)

    session = repo.to_domain(db_session)
    try:
        case = StrokeCase(
            case_id=session.case_id,
            center_type="primary",
            nihss=session.nihss_score,
            ich_detected=session.ai_ich_detected,
        )
        decision = evaluate_case(case)
        updated = session.model_copy(
            update={
                "engine_recommendation": decision.recommendation,
                "engine_confidence": decision.confidence,
            }
        )
        repo.update(session_id, updated)
    except Exception as exc:
        logger.warning("Decision engine failed for hub session %s", session_id, exc_info=exc)
        error = quote_plus("Decision engine failed. Please check clinical data and try again.")
        return RedirectResponse(url=f"/hub/session/{session_id}?error={error}", status_code=303)

    return RedirectResponse(url=f"/hub/session/{session_id}", status_code=303)


@router.post("/hub/session/{session_id}/complete", response_class=HTMLResponse)
async def hub_complete(session_id: UUID, db: Session = Depends(get_db)):
    """Complete session — redirects back to /hub/ dashboard."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/hub/", status_code=303)

    session = repo.to_domain(db_session)
    now = datetime.now()
    duration = int((now - session.initiated_at).total_seconds() / 60)
    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.COMPLETED,
            "completed_at": now,
            "session_duration_minutes": duration,
        }
    )
    repo.update(session_id, updated)

    return RedirectResponse(url="/hub/", status_code=303)


@router.post("/hub/session/{session_id}/evaluate-transfer", response_class=HTMLResponse)
async def hub_eval_transfer(
    session_id: UUID,
    db: Session = Depends(get_db),
    transfer_minutes: int = Form(None),
    direct_to_hub_minutes: int = Form(None),
):
    """Run the transfer evaluation engine — redirects back to /hub/session/{id}."""
    repo = TelestrokeSessionRepository(db)
    db_session = repo.get(session_id)
    if db_session is None:
        return RedirectResponse(url="/hub/", status_code=303)

    session = repo.to_domain(db_session)
    try:
        case = StrokeCase(
            case_id=session.case_id,
            center_type="primary",
            nihss=session.nihss_score,
            ich_detected=session.ai_ich_detected,
        )
        decision = _transfer_engine.evaluate(
            case=case,
            transfer_minutes=transfer_minutes,
            origin_facility=session.spoke_facility_tier,
            direct_to_hub_minutes=direct_to_hub_minutes,
        )
        updated = session.model_copy(update={"transfer_decision": decision})
        repo.update(session_id, updated)
    except Exception as exc:
        logger.warning("Transfer evaluation failed for session %s", session_id, exc_info=exc)
        error = quote_plus("Transfer evaluation failed. Please try again.")
        return RedirectResponse(url=f"/hub/session/{session_id}?error={error}", status_code=303)

    return RedirectResponse(url=f"/hub/session/{session_id}", status_code=303)


@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Landing page — redirect logged-in users to their dashboard, show chooser otherwise."""
    role = request.cookies.get("user_role", "")
    if role in ("clinician", "paramedic"):
        return RedirectResponse(url="/spoke/", status_code=303)
    if role == "specialist":
        return RedirectResponse(url="/hub/", status_code=303)
    return templates.TemplateResponse("landing.html", _ctx(request))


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
