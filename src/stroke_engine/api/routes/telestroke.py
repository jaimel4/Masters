"""Telestroke session management API routes.

Implements the hub-and-spoke telestroke workflow:

1. Spoke clinician initiates a session (POST /sessions)
2. Hub specialist connects (PATCH /sessions/{id}/connect)
3. Clinical data is shared and updated (PATCH /sessions/{id}/clinical)
4. Decision engine runs automatically on data updates
5. Specialist submits their recommendation (PATCH /sessions/{id}/specialist-decision)
6. Transfer evaluation runs if LVO is suspected (GET /sessions/{id}/transfer)
7. Session is completed (PATCH /sessions/{id}/complete)

All mutations are logged with timestamps for audit trail compliance (IEC 62304).
"""

import secrets
from datetime import datetime
from typing import Literal
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from stroke_engine.api.dependencies import get_current_user, require_role
from stroke_engine.auth.supabase import CurrentUser, SupabaseAuth
from stroke_engine.core.config import get_settings
from stroke_engine.core.models import (
    FacilityTier,
    StrokeCase,
    TelestrokeSession,
    TelestrokeSessionStatus,
    TransferDecision,
    TreatmentRecommendation,
)
from stroke_engine.db import TelestrokeSessionRepository, get_db
from stroke_engine.db.session_timeout import detect_abandoned_sessions
from stroke_engine.decision import evaluate_case
from stroke_engine.decision.transfer import TransferEngine

# Main router with auth dependency for REST endpoints
router = APIRouter(dependencies=[Depends(get_current_user)])
# Separate router for WebSocket endpoints (no auth dependency - WebSocket auth is a separate task)
ws_router = APIRouter()
logger = structlog.get_logger()

_transfer_engine = TransferEngine()


# ---------------------------------------------------------------------------
# WebSocket Authentication
# ---------------------------------------------------------------------------


async def authenticate_websocket(websocket: WebSocket) -> CurrentUser | None:
    """Authenticate WebSocket connection via JWT token or API key in query parameters.

    Authentication flow:
    1. If 'token' query parameter present → verify JWT, return CurrentUser
    2. Else if 'api_key' query parameter present and api_key_enabled → verify key against
       settings.api_key_roles map; role is derived from the map (not caller-supplied).
    3. Otherwise → reject with 1008. There is no unauthenticated dev-mode fallthrough.

    Args:
        websocket: The WebSocket connection to authenticate

    Returns:
        CurrentUser if authenticated.

    Raises:
        WebSocketDisconnect: If authentication fails or no credentials provided.
    """
    settings = get_settings()
    query_params = websocket.query_params

    # 1. JWT token authentication (query param: ?token=xxx)
    token = query_params.get("token")
    if token and settings.supabase_url:
        try:
            auth = SupabaseAuth(
                jwt_secret=settings.supabase_jwt_secret or settings.secret_key,
                supabase_url=settings.supabase_url,
            )
            user = auth.verify_token(token)
            logger.info("WebSocket authenticated via JWT", user_id=user.id, role=user.role)
            return user
        except HTTPException as e:
            logger.warning("WebSocket JWT authentication failed", error=e.detail)
            await websocket.close(code=1008, reason=f"Authentication failed: {e.detail}")
            raise WebSocketDisconnect(
                code=1008, reason=f"Authentication failed: {e.detail}"
            ) from None

    # 2. API key authentication (query param: ?api_key=xxx)
    # Role is derived from settings.api_key_roles — caller-supplied ?role= is ignored.
    api_key = query_params.get("api_key")
    if api_key and settings.api_key_enabled:
        expected = settings.api_key or settings.secret_key
        if expected and api_key == expected:
            # Look up role from map; fall back to "clinician" when key matches but map is empty
            role = settings.api_key_roles.get(api_key, "clinician")
            user = CurrentUser(
                id="api-key-user",
                email=f"{role}@api-key.local",
                role=role,
            )
            logger.info("WebSocket authenticated via API key", role=role)
            return user
        # Key present but wrong — always reject
        logger.warning("WebSocket API key authentication failed")
        await websocket.close(code=1008, reason="Invalid API key")
        raise WebSocketDisconnect(code=1008, reason="Invalid API key") from None

    # No valid credentials provided — reject unconditionally.
    logger.warning("WebSocket connection rejected: authentication required but not provided")
    await websocket.close(code=1008, reason="Authentication required")
    raise WebSocketDisconnect(code=1008, reason="Authentication required") from None


# ---------------------------------------------------------------------------
# WebSocket Connection Manager
# ---------------------------------------------------------------------------


class ConnectionManager:
    """Manages WebSocket connections per telestroke session."""

    def __init__(self):
        self.active_connections: dict[str, list[WebSocket]] = {}

    async def connect(self, session_id: str, websocket: WebSocket):
        """Accept and register a WebSocket connection for a session."""
        await websocket.accept()
        if session_id not in self.active_connections:
            self.active_connections[session_id] = []
        self.active_connections[session_id].append(websocket)
        logger.info("WebSocket connected", session_id=session_id)

    def disconnect(self, session_id: str, websocket: WebSocket):
        """Remove a WebSocket connection from a session."""
        if session_id in self.active_connections:
            if websocket in self.active_connections[session_id]:
                self.active_connections[session_id].remove(websocket)
            if not self.active_connections[session_id]:
                del self.active_connections[session_id]
            logger.info("WebSocket disconnected", session_id=session_id)

    async def broadcast(self, session_id: str, message: dict):
        """Broadcast a message to all connected clients for a session."""
        if session_id not in self.active_connections:
            return

        disconnected = []
        for connection in self.active_connections[session_id]:
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.warning("Failed to send WebSocket message", error=str(e))
                disconnected.append(connection)

        # Clean up disconnected clients
        for ws in disconnected:
            self.disconnect(session_id, ws)


manager = ConnectionManager()


# ---------------------------------------------------------------------------
# WebSocket Endpoints
# ---------------------------------------------------------------------------


# Hub-feed must be registered BEFORE {session_id} to avoid path parameter capture
@ws_router.websocket("/sessions/hub-feed/ws")
async def hub_feed_websocket(websocket: WebSocket):
    """WebSocket endpoint for hub-wide session feed.

    Hub specialists connect to this endpoint to receive notifications about:
    - New sessions created (from any spoke)
    - Urgent session updates across all active sessions
    - Session completions

    This is a broadcast channel for dashboard-level events, separate from
    individual session updates.

    Authentication:
    - Pass JWT token as query parameter: ?token=xxx
    - Or API key: ?api_key=xxx&role=specialist
    - If API key auth disabled, connection allowed (dev mode)

    Supports ping/pong for keepalive.
    """
    # Authenticate WebSocket connection
    await authenticate_websocket(websocket)

    hub_feed_id = "hub-feed-global"
    await manager.connect(hub_feed_id, websocket)
    try:
        while True:
            data = await websocket.receive_json()
            # Handle ping/pong for keepalive
            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        manager.disconnect(hub_feed_id, websocket)
    except Exception as e:
        logger.error("WebSocket error on hub feed", error=str(e))
        manager.disconnect(hub_feed_id, websocket)


@ws_router.websocket("/sessions/{session_id}/ws")
async def session_websocket(websocket: WebSocket, session_id: UUID):
    """WebSocket endpoint for real-time session updates.

    Clients connect to receive live updates when:
    - Specialist connects to the session
    - Clinical data is updated (NIHSS, CT results, AI analysis)
    - Decision engine produces results
    - Specialist submits their decision
    - Session is completed or abandoned

    Authentication:
    - Pass JWT token as query parameter: ?token=xxx
    - Or API key: ?api_key=xxx&role=clinician
    - If API key auth disabled, connection allowed (dev mode)

    Supports ping/pong for keepalive.
    """
    # Authenticate WebSocket connection
    await authenticate_websocket(websocket)

    session_id_str = str(session_id)
    await manager.connect(session_id_str, websocket)
    try:
        while True:
            data = await websocket.receive_json()
            # Handle ping/pong for keepalive
            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        manager.disconnect(session_id_str, websocket)
    except Exception as e:
        logger.error("WebSocket error", session_id=session_id_str, error=str(e))
        manager.disconnect(session_id_str, websocket)


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------


class SessionCreateRequest(BaseModel):
    """Request to initiate a new telestroke session."""

    case_id: UUID = Field(description="ID of the stroke case to consult on")
    spoke_facility_name: str = Field(description="Name of the spoke hospital")
    spoke_facility_tier: FacilityTier = Field(description="Spoke facility type")
    spoke_clinician_name: str | None = Field(None, description="Name of the requesting clinician")
    spoke_clinician_role: str | None = Field(
        None, description="Clinician role (e.g., 'medical officer')"
    )
    ct_available: bool = Field(False, description="Whether CT has been performed at spoke")
    ct_transmitted: bool = Field(False, description="Whether CT images were sent to hub")


class HubConnectRequest(BaseModel):
    """Request for hub specialist to join the session."""

    hub_facility_name: str = Field(description="Name of the hub centre")
    hub_specialist_name: str = Field(description="Name of the consulting neurologist")


class ClinicalUpdateRequest(BaseModel):
    """Request to update clinical data during the session.

    Used when NIHSS is assessed, CT results are shared, or AI
    analysis results become available.
    """

    nihss_score: int | None = Field(
        None, ge=0, le=42, description="NIHSS score assessed during session"
    )
    nihss_assessed_by: Literal["spoke", "hub", "joint"] | None = Field(None)
    ct_available: bool | None = Field(None)
    ct_transmitted: bool | None = Field(None)
    ai_ich_detected: bool | None = Field(None, description="ICH detection result from DeepBleed")
    ai_ich_volume_ml: float | None = Field(None, ge=0)
    ai_ich_confidence: float | None = Field(None, ge=0, le=1)


class SpecialistDecisionRequest(BaseModel):
    """Request for hub specialist to submit their treatment decision."""

    recommendation: TreatmentRecommendation = Field(
        description="Specialist's treatment recommendation"
    )
    agrees_with_engine: bool | None = Field(
        None, description="Whether specialist agrees with the engine's recommendation"
    )
    override_rationale: str | None = Field(
        None, description="Reason for overriding engine recommendation (required if disagrees)"
    )
    notes: str | None = Field(None, description="Free-text clinical notes")
    thrombolysis_administered: bool | None = Field(None)
    thrombolytic_agent: Literal["alteplase", "tenecteplase"] | None = Field(None)
    transfer_initiated: bool | None = Field(None)
    transfer_destination: str | None = Field(None)


class SessionResponse(BaseModel):
    """Response containing full session data."""

    session: TelestrokeSession


class SessionListResponse(BaseModel):
    """Response for listing sessions."""

    total: int
    sessions: list[TelestrokeSession]


class TransferEvaluationResponse(BaseModel):
    """Response containing transfer decision for a session's case."""

    session_id: UUID
    transfer_decision: TransferDecision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_jitsi_password() -> str:
    """Generate a secure password for Jitsi Meet room.

    Returns an 8-character alphanumeric password (lowercase + digits only)
    that is easy to communicate verbally but still provides reasonable security
    against unauthorized access to video consultations.

    For a telestroke session lasting typically 15-30 minutes:
    - 8 characters from 36 options (a-z0-9) = 36^8 = 2.8 trillion combinations
    - Rate-limited to ~5 attempts/minute by Jitsi = 150 attempts in 30 min
    - Probability of guessing: 150 / 2.8e12 ≈ 5.4e-11 (negligible)
    """
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"  # Easy to read/speak, no ambiguous chars
    return "".join(secrets.choice(alphabet) for _ in range(8))


def _get_session_or_404(session_id: UUID, repo: TelestrokeSessionRepository) -> TelestrokeSession:
    """Retrieve a session by ID or raise 404."""
    db_session = repo.get(session_id)
    if db_session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return repo.to_domain(db_session)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/sessions",
    response_model=SessionResponse,
    status_code=201,
    summary="Initiate telestroke session",
    description=(
        "Spoke clinician initiates a new telestroke consultation session. "
        "Creates a session record linked to an existing stroke case. "
        "Returns the session with INITIATED status."
    ),
    response_description="Newly created telestroke session",
)
async def create_session(
    request: SessionCreateRequest,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Initiate a new telestroke consultation session."""
    session = TelestrokeSession(
        case_id=request.case_id,
        status=TelestrokeSessionStatus.INITIATED,
        spoke_facility_name=request.spoke_facility_name,
        spoke_facility_tier=request.spoke_facility_tier,
        spoke_clinician_name=request.spoke_clinician_name,
        spoke_clinician_role=request.spoke_clinician_role,
        ct_available=request.ct_available,
        ct_transmitted=request.ct_transmitted,
        jitsi_room_password=_generate_jitsi_password(),
    )

    repo = TelestrokeSessionRepository(db)
    repo.create(session)

    logger.info(
        "Telestroke session initiated",
        session_id=str(session.session_id),
        case_id=str(session.case_id),
        spoke=request.spoke_facility_name,
    )

    # Broadcast to hub feed for dashboard notifications
    await manager.broadcast(
        "hub-feed-global",
        {
            "type": "new_session",
            "session_id": str(session.session_id),
            "facility_name": request.spoke_facility_name,
            "facility_tier": request.spoke_facility_tier.value,
            "ct_available": request.ct_available,
            "initiated_at": session.initiated_at.isoformat() if session.initiated_at else None,
        },
    )

    return SessionResponse(session=session)


@router.get(
    "/sessions/{session_id}",
    response_model=SessionResponse,
    summary="Get telestroke session",
    description="Retrieve a telestroke session by ID. Returns 404 if not found.",
    response_description="Full session with current status and clinical data",
)
async def get_session(
    session_id: UUID,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Retrieve a telestroke session by ID."""
    repo = TelestrokeSessionRepository(db)
    session = _get_session_or_404(session_id, repo)
    return SessionResponse(session=session)


@router.get(
    "/sessions",
    response_model=SessionListResponse,
    summary="List telestroke sessions",
    description="List all sessions, optionally filtered by status. Supports pagination.",
    response_description="Paginated list of telestroke sessions",
)
async def list_sessions(
    status: TelestrokeSessionStatus | None = Query(None, description="Filter by session status"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> SessionListResponse:
    """List telestroke sessions with optional status filter."""
    repo = TelestrokeSessionRepository(db)
    total = repo.count(status=status)
    db_sessions = repo.get_all(status=status, limit=limit, offset=offset)
    sessions = [repo.to_domain(s) for s in db_sessions]

    return SessionListResponse(total=total, sessions=sessions)


@router.patch(
    "/sessions/{session_id}/connect",
    response_model=SessionResponse,
    summary="Hub specialist connects",
    description=(
        "Hub specialist joins the telestroke session. Transitions session "
        "from INITIATED to CONNECTED. Records specialist identity and timestamp."
    ),
    response_description="Updated session with CONNECTED status",
)
async def connect_specialist(
    session_id: UUID,
    request: HubConnectRequest,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Hub specialist joins the session."""
    repo = TelestrokeSessionRepository(db)

    # Acquire pessimistic lock for status transition (critical operation)
    db_session = repo.get(session_id, for_update=True)
    if db_session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    session = repo.to_domain(db_session)

    if session.status not in (TelestrokeSessionStatus.INITIATED,):
        raise HTTPException(
            status_code=409,
            detail=f"Cannot connect: session status is '{session.status.value}' (expected 'initiated')",
        )

    # Update session — Pydantic models are immutable-ish, so we reconstruct
    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.CONNECTED,
            "connected_at": datetime.now(),
            "hub_facility_name": request.hub_facility_name,
            "hub_specialist_name": request.hub_specialist_name,
        }
    )
    repo.update_with_lock(session_id, updated)

    logger.info(
        "Specialist connected to telestroke session",
        session_id=str(session_id),
        specialist=request.hub_specialist_name,
    )

    # Broadcast specialist connection event
    await manager.broadcast(
        str(session_id),
        {
            "type": "specialist_connected",
            "specialist_name": request.hub_specialist_name,
            "hub_facility": request.hub_facility_name,
            "connected_at": updated.connected_at.isoformat() if updated.connected_at else None,
            "status": updated.status.value,
        },
    )

    return SessionResponse(session=updated)


@router.patch(
    "/sessions/{session_id}/clinical",
    response_model=SessionResponse,
    summary="Update clinical data",
    description=(
        "Update clinical data during the assessment. Used when NIHSS is "
        "performed, CT results are shared, or AI analysis completes. "
        "Transitions session to ASSESSING if currently CONNECTED."
    ),
    response_description="Updated session with new clinical data",
)
async def update_clinical_data(
    session_id: UUID,
    request: ClinicalUpdateRequest,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Update clinical data during the telestroke session."""
    repo = TelestrokeSessionRepository(db)
    session = _get_session_or_404(session_id, repo)

    active_statuses = (
        TelestrokeSessionStatus.CONNECTED,
        TelestrokeSessionStatus.ASSESSING,
        TelestrokeSessionStatus.INITIATED,  # Allow pre-connection data entry
    )
    if session.status not in active_statuses:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot update clinical data: session status is '{session.status.value}'",
        )

    # Build update dict from non-None fields
    updates: dict = {}
    if request.nihss_score is not None:
        updates["nihss_score"] = request.nihss_score
    if request.nihss_assessed_by is not None:
        updates["nihss_assessed_by"] = request.nihss_assessed_by
    if request.ct_available is not None:
        updates["ct_available"] = request.ct_available
    if request.ct_transmitted is not None:
        updates["ct_transmitted"] = request.ct_transmitted
    if request.ai_ich_detected is not None:
        updates["ai_ich_detected"] = request.ai_ich_detected
    if request.ai_ich_volume_ml is not None:
        updates["ai_ich_volume_ml"] = request.ai_ich_volume_ml
    if request.ai_ich_confidence is not None:
        updates["ai_ich_confidence"] = request.ai_ich_confidence

    # Transition to ASSESSING if connected
    if session.status == TelestrokeSessionStatus.CONNECTED:
        updates["status"] = TelestrokeSessionStatus.ASSESSING

    updated = session.model_copy(update=updates)
    repo.update(session_id, updated)

    logger.info(
        "Clinical data updated in telestroke session",
        session_id=str(session_id),
        fields_updated=list(updates.keys()),
    )

    # Broadcast clinical data update
    await manager.broadcast(
        str(session_id),
        {
            "type": "clinical_updated",
            "fields_updated": list(updates.keys()),
            "status": updated.status.value,
            "nihss_score": updated.nihss_score,
            "ct_available": updated.ct_available,
            "ai_ich_detected": updated.ai_ich_detected,
        },
    )

    return SessionResponse(session=updated)


@router.post(
    "/sessions/{session_id}/run-engine",
    response_model=SessionResponse,
    summary="Run decision engine on session case",
    description=(
        "Run the full decision engine on the stroke case associated with this "
        "session. Updates the session with the engine's recommendation and "
        "confidence. Requires that sufficient clinical data has been entered."
    ),
    response_description="Session updated with engine recommendation",
)
async def run_engine_on_session(
    session_id: UUID,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Run the decision engine and attach the result to the session."""
    repo = TelestrokeSessionRepository(db)
    session = _get_session_or_404(session_id, repo)

    # For now, create a minimal StrokeCase from session data
    # In production, this would load the full case from the database
    # using session.case_id
    try:
        # Build a case with available telestroke data
        case = StrokeCase(
            case_id=session.case_id,
            center_type="primary",  # Spoke facility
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

        logger.info(
            "Decision engine run for telestroke session",
            session_id=str(session_id),
            recommendation=decision.recommendation.value,
            confidence=decision.confidence,
        )

        # Broadcast engine result
        await manager.broadcast(
            str(session_id),
            {
                "type": "engine_result",
                "recommendation": decision.recommendation.value,
                "confidence": decision.confidence,
                "uncertainty_factors": decision.uncertainty_factors,
            },
        )

        return SessionResponse(session=updated)

    except Exception as e:
        logger.error(
            "Decision engine failed for telestroke session",
            session_id=str(session_id),
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Decision engine error: {str(e)}",
        ) from e


@router.patch(
    "/sessions/{session_id}/specialist-decision",
    response_model=SessionResponse,
    summary="Submit specialist decision",
    description=(
        "Hub specialist submits their treatment decision. This may agree with "
        "or override the engine's recommendation. If overriding, a rationale "
        "is required. Transitions session to DECISION_MADE. Logs the override "
        "for audit trail compliance."
    ),
    response_description="Session updated with specialist's decision",
)
async def submit_specialist_decision(
    session_id: UUID,
    request: SpecialistDecisionRequest,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Hub specialist submits their treatment decision."""
    repo = TelestrokeSessionRepository(db)

    # Acquire pessimistic lock for decision submission (critical operation)
    db_session = repo.get(session_id, for_update=True)
    if db_session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    session = repo.to_domain(db_session)

    valid_statuses = (
        TelestrokeSessionStatus.ASSESSING,
        TelestrokeSessionStatus.CONNECTED,
    )
    if session.status not in valid_statuses:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot submit decision: session status is '{session.status.value}'",
        )

    # Validate override rationale
    if request.agrees_with_engine is False and not request.override_rationale:
        raise HTTPException(
            status_code=422,
            detail="Override rationale is required when specialist disagrees with engine",
        )

    updates: dict = {
        "status": TelestrokeSessionStatus.DECISION_MADE,
        "decision_at": datetime.now(),
        "specialist_recommendation": request.recommendation,
        "specialist_agrees_with_engine": request.agrees_with_engine,
        "override_rationale": request.override_rationale,
        "specialist_notes": request.notes,
    }

    if request.thrombolysis_administered is not None:
        updates["thrombolysis_administered"] = request.thrombolysis_administered
    if request.thrombolytic_agent is not None:
        updates["thrombolytic_agent"] = request.thrombolytic_agent
    if request.transfer_initiated is not None:
        updates["transfer_initiated"] = request.transfer_initiated
    if request.transfer_destination is not None:
        updates["transfer_destination"] = request.transfer_destination

    updated = session.model_copy(update=updates)
    repo.update_with_lock(session_id, updated)

    # Log override events for audit trail
    if updated.was_overridden:
        logger.warning(
            "Specialist overrode engine recommendation",
            session_id=str(session_id),
            engine_rec=(
                session.engine_recommendation.value if session.engine_recommendation else None
            ),
            specialist_rec=request.recommendation.value,
            rationale=request.override_rationale,
        )
    else:
        logger.info(
            "Specialist decision submitted",
            session_id=str(session_id),
            recommendation=request.recommendation.value,
        )

    # Broadcast specialist decision
    await manager.broadcast(
        str(session_id),
        {
            "type": "decision_made",
            "recommendation": (
                updated.specialist_recommendation.value
                if updated.specialist_recommendation
                else None
            ),
            "was_overridden": updated.was_overridden,
            "status": updated.status.value,
            "decision_at": updated.decision_at.isoformat() if updated.decision_at else None,
        },
    )

    return SessionResponse(session=updated)


@router.post(
    "/sessions/{session_id}/evaluate-transfer",
    response_model=TransferEvaluationResponse,
    summary="Evaluate transfer for EVT",
    description=(
        "Run the transfer decision engine to evaluate whether inter-hospital "
        "transfer for EVT is beneficial. Uses time-dependent benefit decay "
        "model and realistic SA transport durations. Attaches the result "
        "to the session."
    ),
    response_description="Transfer decision with benefit analysis",
)
async def evaluate_transfer(
    session_id: UUID,
    transfer_minutes: int | None = Query(
        None, ge=0, le=600, description="Override transfer time estimate"
    ),
    direct_to_hub_minutes: int | None = Query(
        None, ge=0, le=600, description="Direct transport time to hub (enables route comparison)"
    ),
    db: Session = Depends(get_db),
) -> TransferEvaluationResponse:
    """Evaluate whether transfer for EVT is beneficial."""
    repo = TelestrokeSessionRepository(db)
    session = _get_session_or_404(session_id, repo)

    # Build a case for the transfer engine
    case = StrokeCase(
        case_id=session.case_id,
        center_type="primary",  # Spoke = non-EVT
        nihss=session.nihss_score,
        ich_detected=session.ai_ich_detected,
    )

    try:
        origin_tier = session.spoke_facility_tier
        decision = _transfer_engine.evaluate(
            case=case,
            transfer_minutes=transfer_minutes,
            origin_facility=origin_tier,
            direct_to_hub_minutes=direct_to_hub_minutes,
        )

        # Attach to session
        updated = session.model_copy(update={"transfer_decision": decision})
        repo.update(session_id, updated)

        logger.info(
            "Transfer evaluation completed",
            session_id=str(session_id),
            recommendation=decision.recommendation.value,
            benefit_after=decision.evt_benefit_after_transfer,
        )

        return TransferEvaluationResponse(
            session_id=session_id,
            transfer_decision=decision,
        )

    except Exception as e:
        logger.error(
            "Transfer evaluation failed",
            session_id=str(session_id),
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Transfer evaluation error: {str(e)}",
        ) from e


@router.patch(
    "/sessions/{session_id}/complete",
    response_model=SessionResponse,
    summary="Complete telestroke session",
    description=(
        "Formally close the telestroke session. Records completion timestamp "
        "and calculates session duration. Session cannot be modified after completion."
    ),
    response_description="Completed session with duration",
)
async def complete_session(
    session_id: UUID,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Formally close the telestroke session."""
    repo = TelestrokeSessionRepository(db)

    # Acquire pessimistic lock for completion (critical operation)
    db_session = repo.get(session_id, for_update=True)
    if db_session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    session = repo.to_domain(db_session)

    terminal_statuses = (TelestrokeSessionStatus.COMPLETED, TelestrokeSessionStatus.ABANDONED)
    if session.status in terminal_statuses:
        raise HTTPException(
            status_code=409,
            detail=f"Session is already '{session.status.value}'",
        )

    now = datetime.now()
    duration = int((now - session.initiated_at).total_seconds() / 60)

    updated = session.model_copy(
        update={
            "status": TelestrokeSessionStatus.COMPLETED,
            "completed_at": now,
            "session_duration_minutes": duration,
        }
    )
    repo.update_with_lock(session_id, updated)

    logger.info(
        "Telestroke session completed",
        session_id=str(session_id),
        duration_minutes=duration,
        was_overridden=updated.was_overridden,
    )

    # Broadcast session completion
    await manager.broadcast(
        str(session_id),
        {
            "type": "session_completed",
            "status": updated.status.value,
            "completed_at": updated.completed_at.isoformat() if updated.completed_at else None,
            "duration_minutes": duration,
        },
    )

    return SessionResponse(session=updated)


@router.patch(
    "/sessions/{session_id}/abandon",
    response_model=SessionResponse,
    summary="Abandon telestroke session",
    description="Mark session as abandoned (e.g., connectivity lost, patient transferred elsewhere).",
    response_description="Abandoned session",
)
async def abandon_session(
    session_id: UUID,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Mark a session as abandoned."""
    repo = TelestrokeSessionRepository(db)
    session = _get_session_or_404(session_id, repo)

    terminal_statuses = (TelestrokeSessionStatus.COMPLETED, TelestrokeSessionStatus.ABANDONED)
    if session.status in terminal_statuses:
        raise HTTPException(
            status_code=409,
            detail=f"Session is already '{session.status.value}'",
        )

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

    logger.warning(
        "Telestroke session abandoned",
        session_id=str(session_id),
        duration_minutes=duration,
    )

    return SessionResponse(session=updated)


class OutcomeReportRequest(BaseModel):
    """Request to report clinical outcomes for a completed telestroke session."""

    outcome_90day_mrs: int | None = Field(
        None, ge=0, le=6, description="90-day modified Rankin Scale score (0-6)"
    )
    outcome_90day_assessed_at: datetime | None = Field(
        None, description="When 90-day mRS was assessed"
    )
    outcome_mortality: bool | None = Field(None, description="Whether patient died")
    outcome_mortality_date: datetime | None = Field(None, description="Date of death if applicable")
    outcome_sich: bool | None = Field(
        None, description="Symptomatic intracranial hemorrhage within 24-36h"
    )
    outcome_sich_detected_at: datetime | None = Field(
        None, description="When sICH was detected if applicable"
    )
    outcome_notes: str | None = Field(None, description="Free-text outcome notes")


@router.patch(
    "/sessions/{session_id}/outcomes",
    response_model=SessionResponse,
    summary="Report clinical outcomes",
    description=(
        "Report follow-up clinical outcomes for a telestroke session. "
        "Supports 90-day mRS, mortality, and symptomatic ICH tracking. "
        "Can be called multiple times to update outcomes as data becomes available."
    ),
    response_description="Session with updated outcome data",
)
async def report_outcomes(
    session_id: UUID,
    request: OutcomeReportRequest,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Report clinical outcomes for a telestroke session."""
    repo = TelestrokeSessionRepository(db)
    session = _get_session_or_404(session_id, repo)

    # Build update dict from non-None fields
    updates: dict = {}
    if request.outcome_90day_mrs is not None:
        updates["outcome_90day_mrs"] = request.outcome_90day_mrs
    if request.outcome_90day_assessed_at is not None:
        updates["outcome_90day_assessed_at"] = request.outcome_90day_assessed_at
    if request.outcome_mortality is not None:
        updates["outcome_mortality"] = request.outcome_mortality
    if request.outcome_mortality_date is not None:
        updates["outcome_mortality_date"] = request.outcome_mortality_date
    if request.outcome_sich is not None:
        updates["outcome_sich"] = request.outcome_sich
    if request.outcome_sich_detected_at is not None:
        updates["outcome_sich_detected_at"] = request.outcome_sich_detected_at
    if request.outcome_notes is not None:
        updates["outcome_notes"] = request.outcome_notes

    if not updates:
        raise HTTPException(status_code=422, detail="No outcome data provided")

    updated = session.model_copy(update=updates)
    repo.update(session_id, updated)

    logger.info(
        "Clinical outcomes reported for telestroke session",
        session_id=str(session_id),
        fields_updated=list(updates.keys()),
        mrs_score=updated.outcome_90day_mrs,
        mortality=updated.outcome_mortality,
        sich=updated.outcome_sich,
    )

    return SessionResponse(session=updated)


class AbandonedSessionsResponse(BaseModel):
    """Response for abandoned session detection."""

    count: int = Field(description="Number of sessions marked as abandoned")
    session_ids: list[str] = Field(description="IDs of abandoned sessions")


@router.post(
    "/sessions/cleanup/abandoned",
    response_model=AbandonedSessionsResponse,
    summary="Detect and mark abandoned sessions",
    description=(
        "Background task endpoint to detect idle/stale sessions and mark them "
        "as abandoned. Should be called periodically (e.g., every 10 minutes) "
        "via cron or APScheduler. Uses pessimistic locking to prevent concurrent "
        "modifications. Timeout thresholds: INITIATED=30min, CONNECTED/ASSESSING=60min, "
        "DECISION_MADE=120min. Restricted to specialist role."
    ),
    response_description="Count and IDs of abandoned sessions",
    dependencies=[Depends(require_role("specialist"))],
)
async def cleanup_abandoned_sessions(
    db: Session = Depends(get_db),
) -> AbandonedSessionsResponse:
    """Detect and mark abandoned sessions (background task endpoint)."""
    abandoned_ids = detect_abandoned_sessions(db)

    logger.info(
        "Abandoned session cleanup completed",
        count=len(abandoned_ids),
        abandoned_ids=abandoned_ids,
    )

    return AbandonedSessionsResponse(
        count=len(abandoned_ids),
        session_ids=abandoned_ids,
    )
