"""
Repository pattern for database operations.

Provides a clean interface for CRUD operations on cases and decisions.
"""

from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from stroke_engine.core.models import (
    CenterType,
    DecisionResult,
    StrokeCase,
)
from stroke_engine.db.models import CaseORM, DecisionORM


class CaseRepository:
    """Repository for stroke case operations."""

    def __init__(self, db: Session):
        self.db = db

    def create(self, case: StrokeCase) -> CaseORM:
        """Create a new case in the database."""
        db_case = CaseORM(
            id=str(case.case_id),
            study_uid=case.study_uid,
            created_at=case.created_at,
            last_known_well=case.last_known_well,
            symptom_onset=case.symptom_onset,
            arrival_time=case.arrival_time,
            imaging_time=case.imaging_time,
            onset_unknown=case.onset_unknown,
            wake_up_stroke=case.wake_up_stroke,
            favorable_perfusion_imaging=case.favorable_perfusion_imaging,
            nihss=case.nihss,
            aspects=case.aspects,
            mrs_baseline=case.mrs_baseline,
            sbp_mmhg=case.sbp_mmhg,
            dbp_mmhg=case.dbp_mmhg,
            heart_rate=case.heart_rate,
            glucose_mmol=case.glucose_mmol,
            inr=case.inr,
            platelet_count=case.platelet_count,
            creatinine_mg_dl=case.creatinine_mg_dl,
            on_anticoagulation=case.on_anticoagulation,
            anticoagulant_type=case.anticoagulant_type,
            recent_surgery_days=case.recent_surgery_days,
            history_ich=case.history_ich,
            history_stroke=case.history_stroke,
            age=case.age,
            weight_kg=case.weight_kg,
            center_type=case.center_type.value,
            transfer_time_minutes=case.transfer_time_minutes,
            cta_available=case.cta_available,
            lvo_probability=case.lvo_probability,
            lvo_detected=case.lvo_detected,
            lvo_location=case.lvo_location,
            model_confidence=case.model_confidence,
            ich_detected=case.ich_detected,
        )
        self.db.add(db_case)
        self.db.commit()
        self.db.refresh(db_case)
        return db_case

    def get(self, case_id: UUID) -> CaseORM | None:
        """Get a case by ID."""
        return self.db.get(CaseORM, str(case_id))

    def get_all(self, limit: int = 100, offset: int = 0) -> list[CaseORM]:
        """Get all cases with pagination."""
        stmt = select(CaseORM).order_by(CaseORM.created_at.desc()).offset(offset).limit(limit)
        return list(self.db.scalars(stmt).all())

    def update(self, case_id: UUID, case: StrokeCase) -> CaseORM | None:
        """Update an existing case."""
        db_case = self.get(case_id)
        if db_case is None:
            return None

        # Update all fields
        db_case.study_uid = case.study_uid
        db_case.updated_at = datetime.now()
        db_case.last_known_well = case.last_known_well
        db_case.symptom_onset = case.symptom_onset
        db_case.arrival_time = case.arrival_time
        db_case.imaging_time = case.imaging_time
        db_case.onset_unknown = case.onset_unknown
        db_case.wake_up_stroke = case.wake_up_stroke
        db_case.favorable_perfusion_imaging = case.favorable_perfusion_imaging
        db_case.nihss = case.nihss
        db_case.aspects = case.aspects
        db_case.mrs_baseline = case.mrs_baseline
        db_case.sbp_mmhg = case.sbp_mmhg
        db_case.dbp_mmhg = case.dbp_mmhg
        db_case.heart_rate = case.heart_rate
        db_case.glucose_mmol = case.glucose_mmol
        db_case.inr = case.inr
        db_case.platelet_count = case.platelet_count
        db_case.creatinine_mg_dl = case.creatinine_mg_dl
        db_case.on_anticoagulation = case.on_anticoagulation
        db_case.anticoagulant_type = case.anticoagulant_type
        db_case.recent_surgery_days = case.recent_surgery_days
        db_case.history_ich = case.history_ich
        db_case.history_stroke = case.history_stroke
        db_case.age = case.age
        db_case.weight_kg = case.weight_kg
        db_case.center_type = case.center_type.value
        db_case.transfer_time_minutes = case.transfer_time_minutes
        db_case.cta_available = case.cta_available
        db_case.lvo_probability = case.lvo_probability
        db_case.lvo_detected = case.lvo_detected
        db_case.lvo_location = case.lvo_location
        db_case.model_confidence = case.model_confidence
        db_case.ich_detected = case.ich_detected

        self.db.commit()
        self.db.refresh(db_case)
        return db_case

    def delete(self, case_id: UUID) -> bool:
        """Delete a case by ID."""
        db_case = self.get(case_id)
        if db_case is None:
            return False
        self.db.delete(db_case)
        self.db.commit()
        return True

    def to_domain(self, db_case: CaseORM) -> StrokeCase:
        """Convert ORM model to domain model."""
        return StrokeCase(
            case_id=UUID(db_case.id),
            study_uid=db_case.study_uid,
            created_at=db_case.created_at,
            last_known_well=db_case.last_known_well,
            symptom_onset=db_case.symptom_onset,
            arrival_time=db_case.arrival_time,
            imaging_time=db_case.imaging_time,
            onset_unknown=getattr(db_case, "onset_unknown", False),
            wake_up_stroke=getattr(db_case, "wake_up_stroke", False),
            favorable_perfusion_imaging=getattr(db_case, "favorable_perfusion_imaging", None),
            nihss=db_case.nihss,
            aspects=db_case.aspects,
            mrs_baseline=db_case.mrs_baseline,
            sbp_mmhg=db_case.sbp_mmhg,
            dbp_mmhg=db_case.dbp_mmhg,
            heart_rate=db_case.heart_rate,
            glucose_mmol=db_case.glucose_mmol,
            inr=db_case.inr,
            platelet_count=db_case.platelet_count,
            creatinine_mg_dl=db_case.creatinine_mg_dl,
            on_anticoagulation=db_case.on_anticoagulation,
            anticoagulant_type=db_case.anticoagulant_type,
            recent_surgery_days=db_case.recent_surgery_days,
            history_ich=db_case.history_ich,
            history_stroke=db_case.history_stroke,
            age=db_case.age,
            weight_kg=db_case.weight_kg,
            center_type=CenterType(db_case.center_type),
            transfer_time_minutes=db_case.transfer_time_minutes,
            cta_available=db_case.cta_available,
            lvo_probability=db_case.lvo_probability,
            lvo_detected=db_case.lvo_detected,
            lvo_location=db_case.lvo_location,
            model_confidence=db_case.model_confidence,
            ich_detected=db_case.ich_detected,
        )


class DecisionRepository:
    """Repository for decision result operations."""

    def __init__(self, db: Session):
        self.db = db

    def create(self, decision: DecisionResult) -> DecisionORM:
        """Create a new decision record."""
        # Convert eligibility criteria to serializable dicts
        tpa_criteria = None
        evt_criteria = None

        if decision.tpa_eligibility:
            tpa_criteria = [c.model_dump() for c in decision.tpa_eligibility.criteria]
        if decision.evt_eligibility:
            evt_criteria = [c.model_dump() for c in decision.evt_eligibility.criteria]

        # Convert benefits
        benefits_dict = None
        if decision.benefits:
            benefits_dict = {k: v.model_dump() for k, v in decision.benefits.items()}

        # Convert clinical steps
        steps_list = None
        if decision.clinical_steps:
            steps_list = [s.model_dump() for s in decision.clinical_steps]

        db_decision = DecisionORM(
            case_id=str(decision.case_id),
            recommendation=decision.recommendation.value,
            confidence=decision.confidence,
            tpa_eligible=decision.tpa_eligibility.eligible if decision.tpa_eligibility else None,
            evt_eligible=decision.evt_eligibility.eligible if decision.evt_eligibility else None,
            tpa_criteria=tpa_criteria,
            evt_criteria=evt_criteria,
            benefits=benefits_dict,
            clinical_steps=steps_list,
            time_critical=decision.time_critical,
            urgency_message=decision.urgency_message,
            warnings=decision.warnings,
            missing_data=decision.missing_data,
            guidelines_referenced=decision.guidelines_referenced,
            processing_time_ms=decision.processing_time_ms,
            explanation=decision.explanation,
            key_factors=decision.key_factors,
        )
        self.db.add(db_decision)
        self.db.commit()
        self.db.refresh(db_decision)
        return db_decision

    def get(self, decision_id: UUID) -> DecisionORM | None:
        """Get a decision by ID."""
        return self.db.get(DecisionORM, str(decision_id))

    def get_by_case(self, case_id: UUID) -> list[DecisionORM]:
        """Get all decisions for a case."""
        stmt = (
            select(DecisionORM)
            .where(DecisionORM.case_id == str(case_id))
            .order_by(DecisionORM.created_at.desc())
        )
        return list(self.db.scalars(stmt).all())

    def get_latest_for_case(self, case_id: UUID) -> DecisionORM | None:
        """Get the most recent decision for a case."""
        stmt = (
            select(DecisionORM)
            .where(DecisionORM.case_id == str(case_id))
            .order_by(DecisionORM.created_at.desc())
            .limit(1)
        )
        return self.db.scalars(stmt).first()
