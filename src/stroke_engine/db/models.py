"""
SQLAlchemy ORM models for the Stroke Decision Engine.

These models persist data to SQLite and map to/from Pydantic domain models.
"""

from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    pass


class CaseORM(Base):
    """
    SQLAlchemy model for stroke cases.

    Stores all case data including clinical values, timing, and ML outputs.
    """

    __tablename__ = "cases"

    # Primary key
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))

    # Identifiers
    study_uid: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, onupdate=datetime.now
    )

    # Timing (critical for stroke decisions)
    last_known_well: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    symptom_onset: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    arrival_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    imaging_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    onset_unknown: Mapped[bool] = mapped_column(Boolean, default=False)
    wake_up_stroke: Mapped[bool] = mapped_column(Boolean, default=False)
    favorable_perfusion_imaging: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    # Clinical assessment
    nihss: Mapped[int | None] = mapped_column(Integer, nullable=True)
    aspects: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mrs_baseline: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Vitals
    sbp_mmhg: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dbp_mmhg: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heart_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    glucose_mmol: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Laboratory values
    inr: Mapped[float | None] = mapped_column(Float, nullable=True)
    platelet_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    creatinine_mg_dl: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Medical history
    on_anticoagulation: Mapped[bool] = mapped_column(Boolean, default=False)
    anticoagulant_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    recent_surgery_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    history_ich: Mapped[bool] = mapped_column(Boolean, default=False)
    history_stroke: Mapped[bool] = mapped_column(Boolean, default=False)

    # Demographics
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    weight_kg: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Logistics
    center_type: Mapped[str] = mapped_column(String(20), default="primary")
    transfer_time_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cta_available: Mapped[bool] = mapped_column(Boolean, default=True)

    # ML model outputs
    lvo_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    lvo_detected: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    lvo_location: Mapped[str | None] = mapped_column(String(20), nullable=True)
    model_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Hemorrhage detection
    ich_detected: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    def __repr__(self) -> str:
        return f"<CaseORM(id={self.id}, nihss={self.nihss}, created={self.created_at})>"


class DecisionORM(Base):
    """
    SQLAlchemy model for decision results.

    Stores the full decision output including recommendation and audit trail.
    """

    __tablename__ = "decisions"

    # Primary key
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))

    # Foreign key to case
    case_id: Mapped[str] = mapped_column(String(36), index=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    # Recommendation
    recommendation: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[float] = mapped_column(Float)
    confidence_level: Mapped[str | None] = mapped_column(String(10), nullable=True)
    uncertainty_factors: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)

    # Eligibility results (stored as JSON)
    tpa_eligible: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    evt_eligible: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    tpa_criteria: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    evt_criteria: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Benefits (stored as JSON)
    benefits: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Clinical workflow
    clinical_steps: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)

    # Urgency
    time_critical: Mapped[bool] = mapped_column(Boolean, default=False)
    urgency_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Warnings and missing data
    warnings: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    missing_data: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)

    # Audit trail
    guidelines_referenced: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    processing_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Explanation
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    key_factors: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)

    def __repr__(self) -> str:
        return f"<DecisionORM(id={self.id}, case={self.case_id}, rec={self.recommendation})>"


class TelestrokeSessionORM(Base):
    """
    SQLAlchemy model for telestroke consultation sessions.

    Stores the full hub-and-spoke session lifecycle including clinical data,
    engine recommendations, specialist decisions, and transfer evaluations.

    Includes optimistic concurrency control via version field and supports
    pessimistic locking via with_for_update() for critical updates.
    """

    __tablename__ = "telestroke_sessions"

    # Primary key
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))

    # Foreign key to case
    case_id: Mapped[str] = mapped_column(String(36), index=True)

    # Status
    status: Mapped[str] = mapped_column(String(20), default="initiated")

    # Timestamps
    initiated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    connected_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    decision_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_modified: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, onupdate=datetime.now
    )

    # Optimistic concurrency control (version increments on each update)
    version: Mapped[int] = mapped_column(Integer, default=1)

    # Spoke information
    spoke_facility_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    spoke_facility_tier: Mapped[str | None] = mapped_column(String(20), nullable=True)
    spoke_clinician_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    spoke_clinician_role: Mapped[str | None] = mapped_column(String(100), nullable=True)

    # Hub information
    hub_facility_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    hub_specialist_name: Mapped[str | None] = mapped_column(String(200), nullable=True)

    # Clinical data
    ct_available: Mapped[bool] = mapped_column(Boolean, default=False)
    ct_transmitted: Mapped[bool] = mapped_column(Boolean, default=False)
    nihss_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    nihss_assessed_by: Mapped[str | None] = mapped_column(String(10), nullable=True)

    # Vitals
    sbp_mmhg: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dbp_mmhg: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heart_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    glucose_mmol: Mapped[float | None] = mapped_column(Float, nullable=True)

    # AI analysis
    ai_ich_detected: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    ai_ich_volume_ml: Mapped[float | None] = mapped_column(Float, nullable=True)
    ai_ich_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Engine recommendation
    engine_recommendation: Mapped[str | None] = mapped_column(String(20), nullable=True)
    engine_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Transfer decision (stored as JSON)
    transfer_decision: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Specialist decision
    specialist_recommendation: Mapped[str | None] = mapped_column(String(20), nullable=True)
    specialist_agrees_with_engine: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    override_rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    specialist_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Final actions
    thrombolysis_administered: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    thrombolytic_agent: Mapped[str | None] = mapped_column(String(20), nullable=True)
    transfer_initiated: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    transfer_destination: Mapped[str | None] = mapped_column(String(200), nullable=True)

    # Audit
    session_duration_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Video consultation security
    jitsi_room_password: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Clinical outcomes (follow-up data)
    outcome_90day_mrs: Mapped[int | None] = mapped_column(Integer, nullable=True)
    outcome_90day_assessed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    outcome_mortality: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    outcome_mortality_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    outcome_sich: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    outcome_sich_detected_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    outcome_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    def __repr__(self) -> str:
        return f"<TelestrokeSessionORM(id={self.id}, case={self.case_id}, status={self.status})>"


class TriageCaseORM(Base):
    """
    SQLAlchemy model for prehospital triage cases.

    Stores simplified clinical inputs from the mobile PWA triage workflow.
    Nested assessment scales (RACE, LAMS, FAST) are stored as JSON.
    """

    __tablename__ = "triage_cases"

    # Primary key
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    synced_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_offline: Mapped[bool] = mapped_column(Boolean, default=False)

    # Patient demographics
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sex: Mapped[str] = mapped_column(String(10), default="unknown")

    # Timing
    symptom_onset: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_known_well: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    onset_unknown: Mapped[bool] = mapped_column(Boolean, default=False)
    wake_up_stroke: Mapped[bool] = mapped_column(Boolean, default=False)

    # Assessment scales (stored as JSON)
    race_assessment: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    lams_assessment: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    fast_assessment: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Vitals
    sbp_mmhg: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dbp_mmhg: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heart_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    glucose_mmol: Mapped[float | None] = mapped_column(Float, nullable=True)

    # History
    on_blood_thinners: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    history_of_stroke: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    # Location context
    facility_tier: Mapped[str | None] = mapped_column(String(20), nullable=True)
    province: Mapped[str | None] = mapped_column(String(50), nullable=True)
    gps_latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    estimated_transfer_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)

    def __repr__(self) -> str:
        return f"<TriageCaseORM(id={self.id}, created={self.created_at})>"


class TriageResultORM(Base):
    """
    SQLAlchemy model for triage evaluation results.

    Stores the full triage engine output including LVO assessment,
    urgency, destination, and clinical guidance.
    """

    __tablename__ = "triage_results"

    # Primary key
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))

    # Foreign key to triage case
    case_id: Mapped[str] = mapped_column(String(36), index=True)

    # Timestamp
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    # Primary outputs
    stroke_suspected: Mapped[bool] = mapped_column(Boolean)
    lvo_suspected: Mapped[bool] = mapped_column(Boolean)
    lvo_probability: Mapped[float] = mapped_column(Float)
    urgency: Mapped[str] = mapped_column(String(20))
    recommended_destination: Mapped[str] = mapped_column(String(200))
    transfer_recommended: Mapped[bool] = mapped_column(Boolean)
    thrombolytic_recommendation: Mapped[str | None] = mapped_column(String(200), nullable=True)

    # Scale info
    scale_used: Mapped[str] = mapped_column(String(10))
    scale_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    scale_cutoff: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Time assessment
    within_treatment_window: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    time_since_onset_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Confidence
    confidence: Mapped[float] = mapped_column(Float)
    confidence_level: Mapped[str] = mapped_column(String(10))

    # Warnings and data quality
    warnings: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    missing_data: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)

    # Clinical guidance
    immediate_actions: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    pre_notification: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Audit
    engine_version: Mapped[str] = mapped_column(String(20), default="0.1.0")

    def __repr__(self) -> str:
        return f"<TriageResultORM(id={self.id}, case={self.case_id}, urgency={self.urgency})>"


class AuditLogORM(Base):
    """
    SQLAlchemy model for audit log entries.

    Captures every decision engine evaluation, API request, ML inference,
    and specialist override for full traceability.
    """

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)

    # Event classification
    event_type: Mapped[str] = mapped_column(
        String(30), index=True
    )  # api_request, decision, ml_inference, override
    action: Mapped[str] = mapped_column(String(100))  # e.g. POST /api/v1/cases, evaluate, predict

    # Linkage
    case_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    user_role: Mapped[str | None] = mapped_column(String(30), nullable=True)

    # Request context (for API events)
    method: Mapped[str | None] = mapped_column(String(10), nullable=True)
    path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    client_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)

    # Decision context
    recommendation: Mapped[str | None] = mapped_column(String(20), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    processing_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # ML context
    model_name: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(100), nullable=True)

    # Override context
    override_rationale: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Flexible detail payload
    detail: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    def __repr__(self) -> str:
        return f"<AuditLogORM(id={self.id}, type={self.event_type}, action={self.action})>"
