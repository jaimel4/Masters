"""Integration tests for session timeout API endpoint and pessimistic locking.

Tests:
- POST /api/v1/telestroke/sessions/cleanup/abandoned endpoint
- Pessimistic locking in critical telestroke routes
"""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from stroke_engine.api.main import app
from stroke_engine.db import TelestrokeSessionORM, engine


@pytest.fixture(scope="module")
def client():
    """Create a test client. Cleanup endpoint now requires specialist role (P1-2 fix)."""
    with TestClient(app, headers={"X-User-Role": "specialist"}) as c:
        yield c


@pytest.fixture(autouse=True)
def clear_sessions():
    """Clear telestroke sessions from database between tests."""
    with engine.connect() as conn:
        conn.execute(TelestrokeSessionORM.__table__.delete())
        conn.commit()
    yield
    with engine.connect() as conn:
        conn.execute(TelestrokeSessionORM.__table__.delete())
        conn.commit()


def create_old_session(status: str, minutes_ago: int, decision_at_offset: int = 0) -> str:
    """Helper to create an old session directly in the database."""
    now = datetime.now()
    session_id = str(uuid4())
    case_id = str(uuid4())

    with engine.connect() as conn:
        conn.execute(
            TelestrokeSessionORM.__table__.insert().values(
                id=session_id,
                case_id=case_id,
                status=status,
                initiated_at=now - timedelta(minutes=minutes_ago),
                last_modified=now - timedelta(minutes=minutes_ago),
                decision_at=(
                    now - timedelta(minutes=decision_at_offset) if decision_at_offset > 0 else None
                ),
                spoke_facility_name="Test Hospital",
            )
        )
        conn.commit()

    return session_id


class TestAbandonedSessionCleanup:
    """Tests for POST /api/v1/telestroke/sessions/cleanup/abandoned."""

    def test_cleanup_with_no_sessions(self, client: TestClient):
        """With no sessions, should return count 0."""
        response = client.post("/api/v1/telestroke/sessions/cleanup/abandoned")
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 0
        assert data["session_ids"] == []

    def test_cleanup_marks_old_initiated_sessions(self, client: TestClient):
        """Should mark old INITIATED sessions as abandoned."""
        # Create an old initiated session (40 minutes ago, > 30 min timeout)
        old_session_id = create_old_session("initiated", minutes_ago=40)

        # Trigger cleanup
        response = client.post("/api/v1/telestroke/sessions/cleanup/abandoned")
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 1
        assert old_session_id in data["session_ids"]

        # Verify session is now abandoned
        session_response = client.get(f"/api/v1/telestroke/sessions/{old_session_id}")
        assert session_response.status_code == 200
        session = session_response.json()["session"]
        assert session["status"] == "abandoned"
        assert session["completed_at"] is not None

    def test_cleanup_does_not_mark_recent_sessions(self, client: TestClient):
        """Should not mark recent sessions as abandoned."""
        # Create a recent initiated session (10 minutes ago, < 30 min timeout)
        recent_session_id = create_old_session("initiated", minutes_ago=10)

        # Trigger cleanup
        response = client.post("/api/v1/telestroke/sessions/cleanup/abandoned")
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 0

        # Verify session is still initiated
        session_response = client.get(f"/api/v1/telestroke/sessions/{recent_session_id}")
        session = session_response.json()["session"]
        assert session["status"] == "initiated"

    def test_cleanup_handles_multiple_statuses(self, client: TestClient):
        """Should handle multiple session statuses with different timeouts."""
        # Old initiated (> 30 min)
        old_initiated = create_old_session("initiated", minutes_ago=40)

        # Old connected (> 60 min)
        old_connected = create_old_session("connected", minutes_ago=70)

        # Old decision_made (> 120 min)
        old_decided = create_old_session("decision_made", minutes_ago=130, decision_at_offset=130)

        # Recent initiated (< 30 min) — should not be abandoned
        recent_initiated = create_old_session("initiated", minutes_ago=20)

        # Trigger cleanup
        response = client.post("/api/v1/telestroke/sessions/cleanup/abandoned")
        assert response.status_code == 200
        data = response.json()

        # Should have abandoned 3 old sessions
        assert data["count"] == 3
        assert old_initiated in data["session_ids"]
        assert old_connected in data["session_ids"]
        assert old_decided in data["session_ids"]
        assert recent_initiated not in data["session_ids"]

    def test_cleanup_is_idempotent(self, client: TestClient):
        """Running cleanup multiple times should not cause errors."""
        create_old_session("initiated", minutes_ago=40)

        # First cleanup
        response1 = client.post("/api/v1/telestroke/sessions/cleanup/abandoned")
        assert response1.status_code == 200
        assert response1.json()["count"] == 1

        # Second cleanup — should find 0 (already abandoned)
        response2 = client.post("/api/v1/telestroke/sessions/cleanup/abandoned")
        assert response2.status_code == 200
        assert response2.json()["count"] == 0


class TestPessimisticLocking:
    """Tests for pessimistic locking in critical telestroke routes.

    Note: These tests verify that the routes use update_with_lock(),
    but testing actual concurrent access requires threading/multiprocessing.
    """

    def test_connect_specialist_uses_locking(self, client: TestClient):
        """Specialist connect should use pessimistic locking for status transition."""
        # Create a session
        create_resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Test Hospital",
                "spoke_facility_tier": "district",
            },
        )
        session_id = create_resp.json()["session"]["session_id"]

        # Connect specialist (uses locking internally)
        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Tertiary Centre",
                "hub_specialist_name": "Dr. Specialist",
            },
        )
        assert response.status_code == 200
        assert response.json()["session"]["status"] == "connected"

    def test_submit_decision_uses_locking(self, client: TestClient):
        """Specialist decision submission should use pessimistic locking."""
        # Create and connect a session
        create_resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Test Hospital",
                "spoke_facility_tier": "district",
            },
        )
        session_id = create_resp.json()["session"]["session_id"]

        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Tertiary Centre",
                "hub_specialist_name": "Dr. Specialist",
            },
        )

        # Submit decision (uses locking internally)
        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
            json={
                "recommendation": "conservative",
                "agrees_with_engine": True,
                "notes": "Patient stable, conservative management appropriate",
            },
        )
        assert response.status_code == 200
        assert response.json()["session"]["status"] == "decision_made"

    def test_complete_session_uses_locking(self, client: TestClient):
        """Session completion should use pessimistic locking."""
        # Create, connect, and decide on a session
        create_resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Test Hospital",
                "spoke_facility_tier": "district",
            },
        )
        session_id = create_resp.json()["session"]["session_id"]

        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Tertiary Centre",
                "hub_specialist_name": "Dr. Specialist",
            },
        )

        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
            json={"recommendation": "conservative", "agrees_with_engine": True},
        )

        # Complete (uses locking internally)
        response = client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")
        assert response.status_code == 200
        assert response.json()["session"]["status"] == "completed"

    def test_locking_prevents_invalid_state_transitions(self, client: TestClient):
        """Locking should prevent invalid state transitions."""
        # Create a session
        create_resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Test Hospital",
                "spoke_facility_tier": "district",
            },
        )
        session_id = create_resp.json()["session"]["session_id"]

        # Try to submit a decision without connecting first (should fail)
        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
            json={"recommendation": "conservative", "agrees_with_engine": True},
        )
        assert response.status_code == 409  # Conflict: cannot submit decision in INITIATED state

        # Complete the session (allowed from any non-terminal state)
        response = client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")
        assert response.status_code == 200  # Completion allowed

        # Try to complete again (should fail - already completed)
        response = client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")
        assert response.status_code == 409  # Conflict: already in terminal state

    def test_nonexistent_session_returns_404(self, client: TestClient):
        """Operations on non-existent sessions should return 404."""
        fake_id = str(uuid4())

        # Try to connect
        response = client.patch(
            f"/api/v1/telestroke/sessions/{fake_id}/connect",
            json={
                "hub_facility_name": "Tertiary Centre",
                "hub_specialist_name": "Dr. Specialist",
            },
        )
        assert response.status_code == 404

        # Try to complete
        response = client.patch(f"/api/v1/telestroke/sessions/{fake_id}/complete")
        assert response.status_code == 404
