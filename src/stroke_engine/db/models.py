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
