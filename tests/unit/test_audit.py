"""Unit tests for audit trail system."""

import pytest

from stroke_engine.db import AuditLogORM, AuditLogRepository, Base, SessionLocal, engine


@pytest.fixture(autouse=True)
def _setup_db():
    """Create tables before each test and clean up after."""
    Base.metadata.create_all(bind=engine)
    yield
    db = SessionLocal()
    try:
        db.execute(AuditLogORM.__table__.delete())
        db.commit()
    finally:
        db.close()


class TestAuditLogORM:
    """Tests for the AuditLogORM model."""

    def test_create_audit_log(self):
        db = SessionLocal()
        try:
            entry = AuditLogORM(
                event_type="api_request",
                action="GET /api/v1/cases",
                method="GET",
                path="/api/v1/cases",
                status_code=200,
                processing_time_ms=42,
            )
            db.add(entry)
            db.commit()
            db.refresh(entry)

            assert entry.id is not None
            assert entry.event_type == "api_request"
            assert entry.action == "GET /api/v1/cases"
            assert entry.status_code == 200
            assert entry.timestamp is not None
        finally:
            db.close()

    def test_audit_log_repr(self):
        entry = AuditLogORM(event_type="decision", action="evaluate")
        assert "decision" in repr(entry)
        assert "evaluate" in repr(entry)

    def test_create_decision_audit(self):
        db = SessionLocal()
        try:
            entry = AuditLogORM(
                event_type="decision",
                action="evaluate",
                case_id="test-case-123",
                recommendation="administer_tpa",
                confidence=0.92,
                processing_time_ms=15,
                detail={"tpa_eligible": True, "evt_eligible": False},
            )
            db.add(entry)
            db.commit()
            db.refresh(entry)

            assert entry.case_id == "test-case-123"
            assert entry.recommendation == "administer_tpa"
            assert entry.confidence == 0.92
            assert entry.detail["tpa_eligible"] is True
        finally:
            db.close()

    def test_create_ml_inference_audit(self):
        db = SessionLocal()
        try:
            entry = AuditLogORM(
                event_type="ml_inference",
                action="predict",
                model_name="resnet50_ich",
                model_version="best_resnet50_ich.pth",
                confidence=0.87,
            )
            db.add(entry)
            db.commit()
            db.refresh(entry)

            assert entry.model_name == "resnet50_ich"
            assert entry.model_version == "best_resnet50_ich.pth"
        finally:
            db.close()

    def test_create_override_audit(self):
        db = SessionLocal()
        try:
            entry = AuditLogORM(
                event_type="override",
                action="specialist_override",
                case_id="test-case-456",
                user_role="specialist",
                override_rationale="Clinical judgement: patient has contraindications not captured in system",
            )
            db.add(entry)
            db.commit()
            db.refresh(entry)

            assert entry.event_type == "override"
            assert entry.override_rationale is not None
        finally:
            db.close()


class TestAuditLogRepository:
    """Tests for the AuditLogRepository."""

    def test_create_entry(self):
        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            entry = repo.create(
                event_type="api_request",
                action="POST /api/v1/cases",
                method="POST",
                path="/api/v1/cases",
                status_code=201,
                client_ip="127.0.0.1",
                processing_time_ms=55,
            )
            assert entry.id is not None
            assert entry.event_type == "api_request"
        finally:
            db.close()

    def test_get_entry(self):
        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            created = repo.create(event_type="decision", action="evaluate")
            fetched = repo.get(created.id)
            assert fetched is not None
            assert fetched.id == created.id
        finally:
            db.close()

    def test_get_by_case(self):
        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            repo.create(event_type="decision", action="evaluate", case_id="case-A")
            repo.create(event_type="ml_inference", action="predict", case_id="case-A")
            repo.create(event_type="decision", action="evaluate", case_id="case-B")

            entries = repo.get_by_case("case-A")
            assert len(entries) == 2
            assert all(e.case_id == "case-A" for e in entries)
        finally:
            db.close()

    def test_get_recent(self):
        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            repo.create(event_type="api_request", action="GET /health")
            repo.create(event_type="decision", action="evaluate")
            repo.create(event_type="api_request", action="POST /api/v1/cases")

            all_entries = repo.get_recent()
            assert len(all_entries) == 3

            api_only = repo.get_recent(event_type="api_request")
            assert len(api_only) == 2
        finally:
            db.close()

    def test_get_recent_with_pagination(self):
        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            for i in range(5):
                repo.create(event_type="api_request", action=f"request_{i}")

            page = repo.get_recent(limit=2, offset=1)
            assert len(page) == 2
        finally:
            db.close()

    def test_count(self):
        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            repo.create(event_type="api_request", action="GET /health")
            repo.create(event_type="decision", action="evaluate")
            repo.create(event_type="decision", action="evaluate")

            assert repo.count() == 3
            assert repo.count(event_type="decision") == 2
            assert repo.count(event_type="api_request") == 1
        finally:
            db.close()

    def test_get_nonexistent_returns_none(self):
        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            assert repo.get("nonexistent-id") is None
        finally:
            db.close()


class TestAuditHelpers:
    """Tests for audit helper functions."""

    def test_log_decision(self):
        from stroke_engine.audit.helpers import log_decision

        log_decision(
            case_id="test-case",
            recommendation="administer_tpa",
            confidence=0.85,
            processing_time_ms=20,
        )

        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            entries = repo.get_by_case("test-case")
            assert len(entries) == 1
            assert entries[0].event_type == "decision"
            assert entries[0].recommendation == "administer_tpa"
        finally:
            db.close()

    def test_log_ml_inference(self):
        from stroke_engine.audit.helpers import log_ml_inference

        log_ml_inference(
            case_id="test-case-ml",
            model_name="resnet50",
            model_version="v1.0",
            confidence=0.95,
        )

        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            entries = repo.get_by_case("test-case-ml")
            assert len(entries) == 1
            assert entries[0].model_name == "resnet50"
        finally:
            db.close()

    def test_log_override(self):
        from stroke_engine.audit.helpers import log_override

        log_override(
            case_id="test-case-override",
            session_id="session-1",
            user_role="specialist",
            override_rationale="Patient has undocumented allergy",
        )

        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            entries = repo.get_by_case("test-case-override")
            assert len(entries) == 1
            assert entries[0].event_type == "override"
            assert entries[0].override_rationale == "Patient has undocumented allergy"
        finally:
            db.close()


class TestAuditMiddleware:
    """Tests for async audit middleware."""

    def test_log_audit_entry_function(self):
        """Test the background task function directly."""
        from stroke_engine.audit.middleware import log_audit_entry

        log_audit_entry(
            method="GET",
            path="/api/v1/cases",
            status_code=200,
            client_ip="127.0.0.1",
            user_role="clinician",
            elapsed_ms=42,
        )

        db = SessionLocal()
        try:
            repo = AuditLogRepository(db)
            entries = repo.get_recent(event_type="api_request", limit=1)
            assert len(entries) == 1
            assert entries[0].method == "GET"
            assert entries[0].path == "/api/v1/cases"
            assert entries[0].status_code == 200
            assert entries[0].processing_time_ms == 42
        finally:
            db.close()

    def test_get_audit_db_context_manager(self):
        """Test the audit DB context manager."""
        from stroke_engine.audit.middleware import get_audit_db

        with get_audit_db() as db:
            assert db is not None
            repo = AuditLogRepository(db)
            entry = repo.create(
                event_type="test",
                action="context_manager_test",
            )
            assert entry.id is not None
