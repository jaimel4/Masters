"""
Repository pattern for database operations.

Provides a clean interface for CRUD operations on cases and decisions.
"""

import contextlib
from datetime import datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from stroke_engine.core.models import (
    BenefitEstimate,
    CenterType,
    ClinicalStep,
    Criterion,
    DecisionResult,
    EligibilityResult,
    FacilityTier,
    FASTAssessment,
    LAMSAssessment,
    RACEAssessment,
    StrokeCase,
    TelestrokeSession,
    TelestrokeSessionStatus,
    TransferDecision,
    TreatmentRecommendation,
    TriageCase,
    TriageResult,
    TriageUrgency,
)
from stroke_engine.db.models import (
    AuditLogORM,
    CaseORM,
    DecisionORM,
    TelestrokeSessionORM,
    TriageCaseORM,
    TriageResultORM,
)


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

    def count(self) -> int:
        """Get total count of cases."""
        from sqlalchemy import func

        stmt = select(func.count()).select_from(CaseORM)
        return self.db.scalar(stmt) or 0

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
            id=str(decision.decision_id),
            case_id=str(decision.case_id),
            recommendation=decision.recommendation.value,
            confidence=decision.confidence,
            confidence_level=decision.confidence_level,
            uncertainty_factors=decision.uncertainty_factors,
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

    def to_domain(self, orm: DecisionORM) -> DecisionResult:
        """Reconstruct DecisionResult from DecisionORM for API responses."""
        tpa_eligibility = None
        if orm.tpa_criteria is not None:
            criteria = [Criterion.model_validate(c) for c in orm.tpa_criteria]
            tpa_eligibility = EligibilityResult(
                treatment="tpa", eligible=orm.tpa_eligible or False, criteria=criteria
            )
        elif orm.tpa_eligible is not None:
            tpa_eligibility = EligibilityResult(
                treatment="tpa", eligible=orm.tpa_eligible, criteria=[]
            )

        evt_eligibility = None
        if orm.evt_criteria is not None:
            criteria = [Criterion.model_validate(c) for c in orm.evt_criteria]
            evt_eligibility = EligibilityResult(
                treatment="evt", eligible=orm.evt_eligible or False, criteria=criteria
            )
        elif orm.evt_eligible is not None:
            evt_eligibility = EligibilityResult(
                treatment="evt", eligible=orm.evt_eligible, criteria=[]
            )

        benefits = {}
        if orm.benefits:
            for k, v in orm.benefits.items():
                with contextlib.suppress(Exception):
                    benefits[k] = BenefitEstimate.model_validate(v)

        clinical_steps = []
        if orm.clinical_steps:
            clinical_steps = [ClinicalStep.model_validate(s) for s in orm.clinical_steps]

        confidence_level = orm.confidence_level or (
            "high" if orm.confidence >= 0.8 else "medium" if orm.confidence >= 0.5 else "low"
        )

        return DecisionResult(
            decision_id=UUID(orm.id),
            case_id=UUID(orm.case_id),
            timestamp=orm.created_at,
            recommendation=TreatmentRecommendation(orm.recommendation),
            confidence=orm.confidence,
            confidence_level=confidence_level,
            uncertainty_factors=orm.uncertainty_factors or [],
            tpa_eligibility=tpa_eligibility,
            evt_eligibility=evt_eligibility,
            benefits=benefits,
            clinical_steps=clinical_steps,
            time_critical=orm.time_critical,
            urgency_message=orm.urgency_message,
            warnings=orm.warnings or [],
            missing_data=orm.missing_data or [],
            guidelines_referenced=orm.guidelines_referenced or [],
            processing_time_ms=orm.processing_time_ms,
            explanation=orm.explanation,
            key_factors=orm.key_factors or [],
        )


class TelestrokeSessionRepository:
    """Repository for telestroke session operations."""

    def __init__(self, db: Session):
        self.db = db

    def create(self, session: TelestrokeSession) -> TelestrokeSessionORM:
        """Create a new telestroke session in the database."""
        db_session = TelestrokeSessionORM(
            id=str(session.session_id),
            case_id=str(session.case_id),
            status=session.status.value,
            initiated_at=session.initiated_at,
            connected_at=session.connected_at,
            decision_at=session.decision_at,
            completed_at=session.completed_at,
            spoke_facility_name=session.spoke_facility_name,
            spoke_facility_tier=(
                session.spoke_facility_tier.value if session.spoke_facility_tier else None
            ),
            spoke_clinician_name=session.spoke_clinician_name,
            spoke_clinician_role=session.spoke_clinician_role,
            hub_facility_name=session.hub_facility_name,
            hub_specialist_name=session.hub_specialist_name,
            ct_available=session.ct_available,
            ct_transmitted=session.ct_transmitted,
            nihss_score=session.nihss_score,
            nihss_assessed_by=session.nihss_assessed_by,
            sbp_mmhg=session.sbp_mmhg,
            dbp_mmhg=session.dbp_mmhg,
            heart_rate=session.heart_rate,
            glucose_mmol=session.glucose_mmol,
            ai_ich_detected=session.ai_ich_detected,
            ai_ich_volume_ml=session.ai_ich_volume_ml,
            ai_ich_confidence=session.ai_ich_confidence,
            engine_recommendation=(
                session.engine_recommendation.value if session.engine_recommendation else None
            ),
            engine_confidence=session.engine_confidence,
            transfer_decision=(
                session.transfer_decision.model_dump(mode="json")
                if session.transfer_decision
                else None
            ),
            specialist_recommendation=(
                session.specialist_recommendation.value
                if session.specialist_recommendation
                else None
            ),
            specialist_agrees_with_engine=session.specialist_agrees_with_engine,
            override_rationale=session.override_rationale,
            specialist_notes=session.specialist_notes,
            thrombolysis_administered=session.thrombolysis_administered,
            thrombolytic_agent=session.thrombolytic_agent,
            transfer_initiated=session.transfer_initiated,
            transfer_destination=session.transfer_destination,
            session_duration_minutes=session.session_duration_minutes,
            jitsi_room_password=session.jitsi_room_password,
            outcome_90day_mrs=session.outcome_90day_mrs,
            outcome_90day_assessed_at=session.outcome_90day_assessed_at,
            outcome_mortality=session.outcome_mortality,
            outcome_mortality_date=session.outcome_mortality_date,
            outcome_sich=session.outcome_sich,
            outcome_sich_detected_at=session.outcome_sich_detected_at,
            outcome_notes=session.outcome_notes,
        )
        self.db.add(db_session)
        self.db.commit()
        self.db.refresh(db_session)
        return db_session

    def get(self, session_id: UUID, for_update: bool = False) -> TelestrokeSessionORM | None:
        """Get a telestroke session by ID.

        Args:
            session_id: The session UUID
            for_update: If True, acquire pessimistic lock (SELECT ... FOR UPDATE)
                       Use this when you intend to update the session immediately
                       to prevent concurrent modifications.

        Returns:
            The session ORM object or None if not found.

        Raises:
            sqlalchemy.exc.OperationalError: If lock cannot be acquired (timeout)
        """
        if for_update:
            # Pessimistic locking: SELECT ... FOR UPDATE
            # This blocks other transactions from reading/writing this row
            # until the current transaction commits or rolls back
            stmt = (
                select(TelestrokeSessionORM)
                .where(TelestrokeSessionORM.id == str(session_id))
                .with_for_update()
            )
            return self.db.scalars(stmt).first()
        return self.db.get(TelestrokeSessionORM, str(session_id))

    def get_all(
        self,
        status: TelestrokeSessionStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TelestrokeSessionORM]:
        """Get all sessions with optional status filter and pagination."""
        stmt = select(TelestrokeSessionORM)
        if status is not None:
            stmt = stmt.where(TelestrokeSessionORM.status == status.value)
        stmt = stmt.order_by(TelestrokeSessionORM.initiated_at.desc()).offset(offset).limit(limit)
        return list(self.db.scalars(stmt).all())

    def count(self, status: TelestrokeSessionStatus | None = None) -> int:
        """Count sessions, optionally filtered by status."""
        stmt = select(func.count()).select_from(TelestrokeSessionORM)
        if status is not None:
            stmt = stmt.where(TelestrokeSessionORM.status == status.value)
        return self.db.scalar(stmt) or 0

    def update(
        self,
        session_id: UUID,
        session: TelestrokeSession,
        expected_version: int | None = None,
    ) -> TelestrokeSessionORM | None:
        """Update an existing telestroke session.

        Args:
            session_id: The session UUID
            session: The updated session domain model
            expected_version: Optional version for optimistic concurrency control.
                            If provided, the update will fail if the DB version
                            doesn't match (indicates concurrent modification).

        Returns:
            The updated ORM object or None if not found or version mismatch.

        Note:
            For critical updates where race conditions must be prevented,
            call get(session_id, for_update=True) before calling update()
            to acquire a pessimistic lock.
        """
        db_session = self.get(session_id)
        if db_session is None:
            return None

        # Optimistic concurrency check
        if expected_version is not None and db_session.version != expected_version:
            # Version mismatch: another transaction modified the session
            return None

        # Update all fields
        db_session.case_id = str(session.case_id)
        db_session.status = session.status.value
        db_session.initiated_at = session.initiated_at
        db_session.connected_at = session.connected_at
        db_session.decision_at = session.decision_at
        db_session.completed_at = session.completed_at
        db_session.spoke_facility_name = session.spoke_facility_name
        db_session.spoke_facility_tier = (
            session.spoke_facility_tier.value if session.spoke_facility_tier else None
        )
        db_session.spoke_clinician_name = session.spoke_clinician_name
        db_session.spoke_clinician_role = session.spoke_clinician_role
        db_session.hub_facility_name = session.hub_facility_name
        db_session.hub_specialist_name = session.hub_specialist_name
        db_session.ct_available = session.ct_available
        db_session.ct_transmitted = session.ct_transmitted
        db_session.nihss_score = session.nihss_score
        db_session.nihss_assessed_by = session.nihss_assessed_by
        db_session.sbp_mmhg = session.sbp_mmhg
        db_session.dbp_mmhg = session.dbp_mmhg
        db_session.heart_rate = session.heart_rate
        db_session.glucose_mmol = session.glucose_mmol
        db_session.ai_ich_detected = session.ai_ich_detected
        db_session.ai_ich_volume_ml = session.ai_ich_volume_ml
        db_session.ai_ich_confidence = session.ai_ich_confidence
        db_session.engine_recommendation = (
            session.engine_recommendation.value if session.engine_recommendation else None
        )
        db_session.engine_confidence = session.engine_confidence
        db_session.transfer_decision = (
            session.transfer_decision.model_dump(mode="json") if session.transfer_decision else None
        )
        db_session.specialist_recommendation = (
            session.specialist_recommendation.value if session.specialist_recommendation else None
        )
        db_session.specialist_agrees_with_engine = session.specialist_agrees_with_engine
        db_session.override_rationale = session.override_rationale
        db_session.specialist_notes = session.specialist_notes
        db_session.thrombolysis_administered = session.thrombolysis_administered
        db_session.thrombolytic_agent = session.thrombolytic_agent
        db_session.transfer_initiated = session.transfer_initiated
        db_session.transfer_destination = session.transfer_destination
        db_session.session_duration_minutes = session.session_duration_minutes
        db_session.jitsi_room_password = session.jitsi_room_password
        db_session.outcome_90day_mrs = session.outcome_90day_mrs
        db_session.outcome_90day_assessed_at = session.outcome_90day_assessed_at
        db_session.outcome_mortality = session.outcome_mortality
        db_session.outcome_mortality_date = session.outcome_mortality_date
        db_session.outcome_sich = session.outcome_sich
        db_session.outcome_sich_detected_at = session.outcome_sich_detected_at
        db_session.outcome_notes = session.outcome_notes

        # Increment version for optimistic concurrency control
        db_session.version += 1

        self.db.commit()
        self.db.refresh(db_session)
        return db_session

    def update_with_lock(
        self,
        session_id: UUID,
        session: TelestrokeSession,
    ) -> TelestrokeSessionORM | None:
        """Update a telestroke session with pessimistic locking.

        This method acquires a database-level lock (SELECT ... FOR UPDATE)
        before updating, preventing concurrent modifications. Use this for
        critical updates where race conditions must be prevented, such as:
        - Status transitions (initiated → connected → completed)
        - Recording specialist decisions
        - Marking transfer decisions

        Args:
            session_id: The session UUID
            session: The updated session domain model

        Returns:
            The updated ORM object or None if not found.

        Raises:
            sqlalchemy.exc.OperationalError: If lock cannot be acquired (timeout)
        """
        # Acquire pessimistic lock
        db_session = self.get(session_id, for_update=True)
        if db_session is None:
            return None

        # Perform update with lock held
        db_session.case_id = str(session.case_id)
        db_session.status = session.status.value
        db_session.initiated_at = session.initiated_at
        db_session.connected_at = session.connected_at
        db_session.decision_at = session.decision_at
        db_session.completed_at = session.completed_at
        db_session.spoke_facility_name = session.spoke_facility_name
        db_session.spoke_facility_tier = (
            session.spoke_facility_tier.value if session.spoke_facility_tier else None
        )
        db_session.spoke_clinician_name = session.spoke_clinician_name
        db_session.spoke_clinician_role = session.spoke_clinician_role
        db_session.hub_facility_name = session.hub_facility_name
        db_session.hub_specialist_name = session.hub_specialist_name
        db_session.ct_available = session.ct_available
        db_session.ct_transmitted = session.ct_transmitted
        db_session.nihss_score = session.nihss_score
        db_session.nihss_assessed_by = session.nihss_assessed_by
        db_session.sbp_mmhg = session.sbp_mmhg
        db_session.dbp_mmhg = session.dbp_mmhg
        db_session.heart_rate = session.heart_rate
        db_session.glucose_mmol = session.glucose_mmol
        db_session.ai_ich_detected = session.ai_ich_detected
        db_session.ai_ich_volume_ml = session.ai_ich_volume_ml
        db_session.ai_ich_confidence = session.ai_ich_confidence
        db_session.engine_recommendation = (
            session.engine_recommendation.value if session.engine_recommendation else None
        )
        db_session.engine_confidence = session.engine_confidence
        db_session.transfer_decision = (
            session.transfer_decision.model_dump(mode="json") if session.transfer_decision else None
        )
        db_session.specialist_recommendation = (
            session.specialist_recommendation.value if session.specialist_recommendation else None
        )
        db_session.specialist_agrees_with_engine = session.specialist_agrees_with_engine
        db_session.override_rationale = session.override_rationale
        db_session.specialist_notes = session.specialist_notes
        db_session.thrombolysis_administered = session.thrombolysis_administered
        db_session.thrombolytic_agent = session.thrombolytic_agent
        db_session.transfer_initiated = session.transfer_initiated
        db_session.transfer_destination = session.transfer_destination
        db_session.session_duration_minutes = session.session_duration_minutes

        # Increment version
        db_session.version += 1

        self.db.commit()
        self.db.refresh(db_session)
        return db_session

    def delete(self, session_id: UUID) -> bool:
        """Delete a session by ID."""
        db_session = self.get(session_id)
        if db_session is None:
            return False
        self.db.delete(db_session)
        self.db.commit()
        return True

    def to_domain(self, orm: TelestrokeSessionORM) -> TelestrokeSession:
        """Convert ORM model to domain model.

        Note: version and last_modified are stored in the ORM but not
        included in the domain model. They are used for concurrency control
        at the repository layer.
        """
        transfer_decision = None
        if orm.transfer_decision is not None:
            transfer_decision = TransferDecision.model_validate(orm.transfer_decision)

        return TelestrokeSession(
            session_id=UUID(orm.id),
            case_id=UUID(orm.case_id),
            status=TelestrokeSessionStatus(orm.status),
            initiated_at=orm.initiated_at,
            connected_at=orm.connected_at,
            decision_at=orm.decision_at,
            completed_at=orm.completed_at,
            spoke_facility_name=orm.spoke_facility_name,
            spoke_facility_tier=(
                FacilityTier(orm.spoke_facility_tier) if orm.spoke_facility_tier else None
            ),
            spoke_clinician_name=orm.spoke_clinician_name,
            spoke_clinician_role=orm.spoke_clinician_role,
            hub_facility_name=orm.hub_facility_name,
            hub_specialist_name=orm.hub_specialist_name,
            ct_available=orm.ct_available,
            ct_transmitted=orm.ct_transmitted,
            nihss_score=orm.nihss_score,
            nihss_assessed_by=orm.nihss_assessed_by,
            sbp_mmhg=orm.sbp_mmhg,
            dbp_mmhg=orm.dbp_mmhg,
            heart_rate=orm.heart_rate,
            glucose_mmol=orm.glucose_mmol,
            ai_ich_detected=orm.ai_ich_detected,
            ai_ich_volume_ml=orm.ai_ich_volume_ml,
            ai_ich_confidence=orm.ai_ich_confidence,
            engine_recommendation=(
                TreatmentRecommendation(orm.engine_recommendation)
                if orm.engine_recommendation
                else None
            ),
            engine_confidence=orm.engine_confidence,
            transfer_decision=transfer_decision,
            specialist_recommendation=(
                TreatmentRecommendation(orm.specialist_recommendation)
                if orm.specialist_recommendation
                else None
            ),
            specialist_agrees_with_engine=orm.specialist_agrees_with_engine,
            override_rationale=orm.override_rationale,
            specialist_notes=orm.specialist_notes,
            thrombolysis_administered=orm.thrombolysis_administered,
            thrombolytic_agent=orm.thrombolytic_agent,
            transfer_initiated=orm.transfer_initiated,
            transfer_destination=orm.transfer_destination,
            session_duration_minutes=orm.session_duration_minutes,
            jitsi_room_password=orm.jitsi_room_password,
            outcome_90day_mrs=orm.outcome_90day_mrs,
            outcome_90day_assessed_at=orm.outcome_90day_assessed_at,
            outcome_mortality=orm.outcome_mortality,
            outcome_mortality_date=orm.outcome_mortality_date,
            outcome_sich=orm.outcome_sich,
            outcome_sich_detected_at=orm.outcome_sich_detected_at,
            outcome_notes=orm.outcome_notes,
        )


class TriageCaseRepository:
    """Repository for prehospital triage case operations."""

    def __init__(self, db: Session):
        self.db = db

    def create(self, case: TriageCase) -> TriageCaseORM:
        """Create a new triage case in the database."""
        db_case = TriageCaseORM(
            id=str(case.case_id),
            created_at=case.created_at,
            synced_at=case.synced_at,
            created_offline=case.created_offline,
            age=case.age,
            sex=case.sex,
            symptom_onset=case.symptom_onset,
            last_known_well=case.last_known_well,
            onset_unknown=case.onset_unknown,
            wake_up_stroke=case.wake_up_stroke,
            race_assessment=case.race.model_dump() if case.race else None,
            lams_assessment=case.lams.model_dump() if case.lams else None,
            fast_assessment=case.fast.model_dump() if case.fast else None,
            sbp_mmhg=case.sbp_mmhg,
            dbp_mmhg=case.dbp_mmhg,
            heart_rate=case.heart_rate,
            glucose_mmol=case.glucose_mmol,
            on_blood_thinners=case.on_blood_thinners,
            history_of_stroke=case.history_of_stroke,
            facility_tier=case.facility_tier.value if case.facility_tier else None,
            province=case.province,
            gps_latitude=case.gps_latitude,
            gps_longitude=case.gps_longitude,
            estimated_transfer_minutes=case.estimated_transfer_minutes,
        )
        self.db.add(db_case)
        self.db.commit()
        self.db.refresh(db_case)
        return db_case

    def get(self, case_id: UUID) -> TriageCaseORM | None:
        """Get a triage case by ID."""
        return self.db.get(TriageCaseORM, str(case_id))

    def get_all(self, limit: int = 100, offset: int = 0) -> list[TriageCaseORM]:
        """Get all triage cases with pagination."""
        stmt = (
            select(TriageCaseORM)
            .order_by(TriageCaseORM.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())

    def count(self) -> int:
        """Count total triage cases."""
        stmt = select(func.count()).select_from(TriageCaseORM)
        return self.db.scalar(stmt) or 0

    def to_domain(self, orm: TriageCaseORM) -> TriageCase:
        """Convert ORM model to domain model."""
        race = RACEAssessment.model_validate(orm.race_assessment) if orm.race_assessment else None
        lams = LAMSAssessment.model_validate(orm.lams_assessment) if orm.lams_assessment else None
        fast = FASTAssessment.model_validate(orm.fast_assessment) if orm.fast_assessment else None

        return TriageCase(
            case_id=UUID(orm.id),
            created_at=orm.created_at,
            synced_at=orm.synced_at,
            created_offline=orm.created_offline,
            age=orm.age,
            sex=orm.sex,
            symptom_onset=orm.symptom_onset,
            last_known_well=orm.last_known_well,
            onset_unknown=orm.onset_unknown,
            wake_up_stroke=orm.wake_up_stroke,
            race=race,
            lams=lams,
            fast=fast,
            sbp_mmhg=orm.sbp_mmhg,
            dbp_mmhg=orm.dbp_mmhg,
            heart_rate=orm.heart_rate,
            glucose_mmol=orm.glucose_mmol,
            on_blood_thinners=orm.on_blood_thinners,
            history_of_stroke=orm.history_of_stroke,
            facility_tier=FacilityTier(orm.facility_tier) if orm.facility_tier else None,
            province=orm.province,
            gps_latitude=orm.gps_latitude,
            gps_longitude=orm.gps_longitude,
            estimated_transfer_minutes=orm.estimated_transfer_minutes,
        )


class TriageResultRepository:
    """Repository for triage result operations."""

    def __init__(self, db: Session):
        self.db = db

    def create(self, result: TriageResult) -> TriageResultORM:
        """Create a new triage result record."""
        db_result = TriageResultORM(
            id=str(result.triage_id),
            case_id=str(result.case_id),
            timestamp=result.timestamp,
            stroke_suspected=result.stroke_suspected,
            lvo_suspected=result.lvo_suspected,
            lvo_probability=result.lvo_probability,
            urgency=result.urgency.value,
            recommended_destination=result.recommended_destination,
            transfer_recommended=result.transfer_recommended,
            thrombolytic_recommendation=result.thrombolytic_recommendation,
            scale_used=result.scale_used,
            scale_score=result.scale_score,
            scale_cutoff=result.scale_cutoff,
            within_treatment_window=result.within_treatment_window,
            time_since_onset_minutes=result.time_since_onset_minutes,
            confidence=result.confidence,
            confidence_level=result.confidence_level,
            warnings=result.warnings,
            missing_data=result.missing_data,
            immediate_actions=result.immediate_actions,
            pre_notification=result.pre_notification,
            engine_version=result.engine_version,
        )
        self.db.add(db_result)
        self.db.commit()
        self.db.refresh(db_result)
        return db_result

    def get(self, triage_id: UUID) -> TriageResultORM | None:
        """Get a triage result by ID."""
        return self.db.get(TriageResultORM, str(triage_id))

    def get_by_case(self, case_id: UUID) -> TriageResultORM | None:
        """Get the triage result for a specific case."""
        stmt = (
            select(TriageResultORM)
            .where(TriageResultORM.case_id == str(case_id))
            .order_by(TriageResultORM.timestamp.desc())
            .limit(1)
        )
        return self.db.scalars(stmt).first()

    def to_domain(self, orm: TriageResultORM) -> TriageResult:
        """Convert ORM model to domain model."""
        return TriageResult(
            triage_id=UUID(orm.id),
            case_id=UUID(orm.case_id),
            timestamp=orm.timestamp,
            stroke_suspected=orm.stroke_suspected,
            lvo_suspected=orm.lvo_suspected,
            lvo_probability=orm.lvo_probability,
            urgency=TriageUrgency(orm.urgency),
            recommended_destination=orm.recommended_destination,
            transfer_recommended=orm.transfer_recommended,
            thrombolytic_recommendation=orm.thrombolytic_recommendation,
            scale_used=orm.scale_used,
            scale_score=orm.scale_score,
            scale_cutoff=orm.scale_cutoff,
            within_treatment_window=orm.within_treatment_window,
            time_since_onset_minutes=orm.time_since_onset_minutes,
            confidence=orm.confidence,
            confidence_level=orm.confidence_level,
            warnings=orm.warnings or [],
            missing_data=orm.missing_data or [],
            immediate_actions=orm.immediate_actions or [],
            pre_notification=orm.pre_notification,
            engine_version=orm.engine_version,
        )


class AuditLogRepository:
    """Repository for audit log operations."""

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        event_type: str,
        action: str,
        case_id: str | None = None,
        session_id: str | None = None,
        user_role: str | None = None,
        method: str | None = None,
        path: str | None = None,
        status_code: int | None = None,
        client_ip: str | None = None,
        recommendation: str | None = None,
        confidence: float | None = None,
        processing_time_ms: int | None = None,
        model_name: str | None = None,
        model_version: str | None = None,
        override_rationale: str | None = None,
        detail: dict | None = None,
    ) -> AuditLogORM:
        """Create a new audit log entry."""
        entry = AuditLogORM(
            event_type=event_type,
            action=action,
            case_id=case_id,
            session_id=session_id,
            user_role=user_role,
            method=method,
            path=path,
            status_code=status_code,
            client_ip=client_ip,
            recommendation=recommendation,
            confidence=confidence,
            processing_time_ms=processing_time_ms,
            model_name=model_name,
            model_version=model_version,
            override_rationale=override_rationale,
            detail=detail,
        )
        self.db.add(entry)
        self.db.commit()
        self.db.refresh(entry)
        return entry

    def get(self, log_id: str) -> AuditLogORM | None:
        """Get an audit log entry by ID."""
        return self.db.get(AuditLogORM, log_id)

    def get_by_case(self, case_id: str, limit: int = 100) -> list[AuditLogORM]:
        """Get all audit log entries for a case."""
        stmt = (
            select(AuditLogORM)
            .where(AuditLogORM.case_id == case_id)
            .order_by(AuditLogORM.timestamp.desc())
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())

    def get_recent(
        self,
        event_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AuditLogORM]:
        """Get recent audit log entries with optional type filter."""
        stmt = select(AuditLogORM)
        if event_type is not None:
            stmt = stmt.where(AuditLogORM.event_type == event_type)
        stmt = stmt.order_by(AuditLogORM.timestamp.desc()).offset(offset).limit(limit)
        return list(self.db.scalars(stmt).all())

    def count(self, event_type: str | None = None) -> int:
        """Count audit log entries."""
        stmt = select(func.count()).select_from(AuditLogORM)
        if event_type is not None:
            stmt = stmt.where(AuditLogORM.event_type == event_type)
        return self.db.scalar(stmt) or 0
