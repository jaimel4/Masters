"""
Integration tests for the Telestroke API.

Tests the full hub-and-spoke workflow:
  1. Spoke initiates session
  2. Hub specialist connects
  3. Clinical data is shared
  4. Engine recommendation is generated
  5. Specialist submits decision (may override)
  6. Transfer evaluation runs
  7. Session is completed

Uses FastAPI TestClient for synchronous testing.
"""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from stroke_engine.api.main import app
from stroke_engine.db import TelestrokeSessionORM, engine


@pytest.fixture(scope="module")
def client():
    """Create a test client."""
    with TestClient(app) as c:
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


class TestSessionCreation:
    """Tests for POST /api/v1/telestroke/sessions."""

    def test_create_session_returns_201(self, client: TestClient):
        """Creating a session should return 201 with session data."""
        case_id = str(uuid4())
        response = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": case_id,
                "spoke_facility_name": "Limpopo District Hospital",
                "spoke_facility_tier": "district",
                "spoke_clinician_name": "Dr. Mokoena",
                "spoke_clinician_role": "medical officer",
                "ct_available": True,
                "ct_transmitted": False,
            },
        )
        assert response.status_code == 201
        session = response.json()["session"]
        assert session["case_id"] == case_id
        assert session["status"] == "initiated"
        assert session["spoke_facility_name"] == "Limpopo District Hospital"

    def test_create_session_minimal(self, client: TestClient):
        """Minimal required fields should work."""
        response = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Test Hospital",
                "spoke_facility_tier": "phc",
            },
        )
        assert response.status_code == 201


class TestSessionRetrieval:
    """Tests for GET /api/v1/telestroke/sessions/{id} and listing."""

    def test_get_session_by_id(self, client: TestClient):
        """Should retrieve a session by its ID."""
        # Create a session first
        create_resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Test Hospital",
                "spoke_facility_tier": "district",
            },
        )
        session_id = create_resp.json()["session"]["session_id"]

        # Retrieve it
        response = client.get(f"/api/v1/telestroke/sessions/{session_id}")
        assert response.status_code == 200
        assert response.json()["session"]["session_id"] == session_id

    def test_get_nonexistent_session_returns_404(self, client: TestClient):
        """Requesting a non-existent session should return 404."""
        response = client.get(f"/api/v1/telestroke/sessions/{uuid4()}")
        assert response.status_code == 404

    def test_list_sessions(self, client: TestClient):
        """Should list all sessions."""
        # Create two sessions
        for _ in range(2):
            client.post(
                "/api/v1/telestroke/sessions",
                json={
                    "case_id": str(uuid4()),
                    "spoke_facility_name": "Hospital",
                    "spoke_facility_tier": "district",
                },
            )

        response = client.get("/api/v1/telestroke/sessions")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert len(data["sessions"]) == 2

    def test_list_sessions_filter_by_status(self, client: TestClient):
        """Should filter sessions by status."""
        # Create a session (status = initiated)
        client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Hospital",
                "spoke_facility_tier": "district",
            },
        )

        # Filter for completed — should be empty
        response = client.get("/api/v1/telestroke/sessions?status=completed")
        assert response.status_code == 200
        assert response.json()["total"] == 0

        # Filter for initiated — should have 1
        response = client.get("/api/v1/telestroke/sessions?status=initiated")
        assert response.status_code == 200
        assert response.json()["total"] == 1


class TestHubConnection:
    """Tests for PATCH /api/v1/telestroke/sessions/{id}/connect."""

    def _create_session(self, client: TestClient) -> str:
        """Helper to create a session and return its ID."""
        resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "District Hospital",
                "spoke_facility_tier": "district",
            },
        )
        return resp.json()["session"]["session_id"]

    def test_specialist_connects_successfully(self, client: TestClient):
        """Hub specialist connecting should transition to CONNECTED."""
        session_id = self._create_session(client)

        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Groote Schuur Hospital",
                "hub_specialist_name": "Prof. van der Merwe",
            },
        )
        assert response.status_code == 200
        session = response.json()["session"]
        assert session["status"] == "connected"
        assert session["hub_specialist_name"] == "Prof. van der Merwe"
        assert session["connected_at"] is not None

    def test_cannot_connect_to_completed_session(self, client: TestClient):
        """Cannot connect to a session that has been completed."""
        session_id = self._create_session(client)

        # Connect
        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Hub",
                "hub_specialist_name": "Dr. Smith",
            },
        )
        # Complete
        client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")

        # Try to connect again
        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Hub 2",
                "hub_specialist_name": "Dr. Jones",
            },
        )
        assert response.status_code == 409


class TestClinicalDataUpdate:
    """Tests for PATCH /api/v1/telestroke/sessions/{id}/clinical."""

    def _create_connected_session(self, client: TestClient) -> str:
        """Helper to create and connect a session."""
        resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "District Hospital",
                "spoke_facility_tier": "district",
            },
        )
        session_id = resp.json()["session"]["session_id"]

        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Hub Hospital",
                "hub_specialist_name": "Dr. Specialist",
            },
        )
        return session_id

    def test_update_nihss(self, client: TestClient):
        """Should update NIHSS score and transition to ASSESSING."""
        session_id = self._create_connected_session(client)

        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/clinical",
            json={
                "nihss_score": 14,
                "nihss_assessed_by": "joint",
            },
        )
        assert response.status_code == 200
        session = response.json()["session"]
        assert session["nihss_score"] == 14
        assert session["nihss_assessed_by"] == "joint"
        assert session["status"] == "assessing"

    def test_update_ai_results(self, client: TestClient):
        """Should update AI analysis results."""
        session_id = self._create_connected_session(client)

        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/clinical",
            json={
                "ai_ich_detected": False,
                "ai_ich_confidence": 0.95,
                "ct_transmitted": True,
            },
        )
        assert response.status_code == 200
        session = response.json()["session"]
        assert session["ai_ich_detected"] is False
        assert session["ai_ich_confidence"] == 0.95


class TestSpecialistDecision:
    """Tests for PATCH /api/v1/telestroke/sessions/{id}/specialist-decision."""

    def _create_assessing_session(self, client: TestClient) -> str:
        """Helper to create session in ASSESSING state."""
        resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "District Hospital",
                "spoke_facility_tier": "district",
                "ct_available": True,
            },
        )
        session_id = resp.json()["session"]["session_id"]

        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Hub Hospital",
                "hub_specialist_name": "Dr. Specialist",
            },
        )
        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/clinical",
            json={"nihss_score": 16, "nihss_assessed_by": "joint"},
        )
        return session_id

    def test_specialist_agrees_with_engine(self, client: TestClient):
        """Specialist agrees with engine recommendation."""
        session_id = self._create_assessing_session(client)

        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
            json={
                "recommendation": "bridging",
                "agrees_with_engine": True,
                "notes": "Agree with tPA followed by EVT transfer",
                "thrombolysis_administered": True,
                "thrombolytic_agent": "tenecteplase",
                "transfer_initiated": True,
                "transfer_destination": "Groote Schuur Hospital",
            },
        )
        assert response.status_code == 200
        session = response.json()["session"]
        assert session["status"] == "decision_made"
        assert session["specialist_recommendation"] == "bridging"
        assert session["thrombolysis_administered"] is True
        assert session["thrombolytic_agent"] == "tenecteplase"
        assert session["decision_at"] is not None

    def test_specialist_overrides_requires_rationale(self, client: TestClient):
        """Overriding engine recommendation without rationale should fail."""
        session_id = self._create_assessing_session(client)

        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
            json={
                "recommendation": "conservative",
                "agrees_with_engine": False,
                # No override_rationale — should fail
            },
        )
        assert response.status_code == 422

    def test_specialist_overrides_with_rationale(self, client: TestClient):
        """Overriding with rationale should succeed."""
        session_id = self._create_assessing_session(client)

        response = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
            json={
                "recommendation": "conservative",
                "agrees_with_engine": False,
                "override_rationale": "CT shows massive established infarct, ASPECTS 2",
                "notes": "Patient comfort measures, no intervention",
            },
        )
        assert response.status_code == 200
        session = response.json()["session"]
        assert session["specialist_recommendation"] == "conservative"
        assert session["override_rationale"] is not None


class TestTransferEvaluation:
    """Tests for POST /api/v1/telestroke/sessions/{id}/evaluate-transfer."""

    def test_evaluate_transfer_returns_200(self, client: TestClient):
        """Transfer evaluation should return decision with benefit analysis."""
        resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "District Hospital",
                "spoke_facility_tier": "district",
            },
        )
        session_id = resp.json()["session"]["session_id"]

        response = client.post(
            f"/api/v1/telestroke/sessions/{session_id}/evaluate-transfer?transfer_minutes=90",
        )
        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == session_id
        assert "transfer_decision" in data
        assert "recommendation" in data["transfer_decision"]

    def test_evaluate_transfer_without_time(self, client: TestClient):
        """Transfer evaluation without transfer time should still work."""
        resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Hospital",
                "spoke_facility_tier": "phc",
            },
        )
        session_id = resp.json()["session"]["session_id"]

        response = client.post(
            f"/api/v1/telestroke/sessions/{session_id}/evaluate-transfer",
        )
        assert response.status_code == 200


class TestSessionCompletion:
    """Tests for session completion and abandonment."""

    def _create_session(self, client: TestClient) -> str:
        resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": str(uuid4()),
                "spoke_facility_name": "Hospital",
                "spoke_facility_tier": "district",
            },
        )
        return resp.json()["session"]["session_id"]

    def test_complete_session(self, client: TestClient):
        """Completing a session should set status and duration."""
        session_id = self._create_session(client)

        response = client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")
        assert response.status_code == 200
        session = response.json()["session"]
        assert session["status"] == "completed"
        assert session["completed_at"] is not None
        assert session["session_duration_minutes"] is not None

    def test_abandon_session(self, client: TestClient):
        """Abandoning a session should set status to abandoned."""
        session_id = self._create_session(client)

        response = client.patch(f"/api/v1/telestroke/sessions/{session_id}/abandon")
        assert response.status_code == 200
        session = response.json()["session"]
        assert session["status"] == "abandoned"

    def test_cannot_complete_twice(self, client: TestClient):
        """Completing an already completed session should return 409."""
        session_id = self._create_session(client)
        client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")

        response = client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")
        assert response.status_code == 409

    def test_cannot_abandon_completed(self, client: TestClient):
        """Cannot abandon a completed session."""
        session_id = self._create_session(client)
        client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")

        response = client.patch(f"/api/v1/telestroke/sessions/{session_id}/abandon")
        assert response.status_code == 409


class TestFullWorkflow:
    """End-to-end telestroke workflow test."""

    def test_complete_spoke_to_hub_workflow(self, client: TestClient):
        """Test the full telestroke consultation lifecycle."""
        case_id = str(uuid4())

        # 1. Spoke initiates session
        resp = client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": case_id,
                "spoke_facility_name": "Mthatha District Hospital",
                "spoke_facility_tier": "district",
                "spoke_clinician_name": "Dr. Ndlovu",
                "spoke_clinician_role": "medical officer",
                "ct_available": True,
            },
        )
        assert resp.status_code == 201
        session_id = resp.json()["session"]["session_id"]

        # 2. Hub specialist connects
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Groote Schuur Hospital",
                "hub_specialist_name": "Prof. van Niekerk",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["session"]["status"] == "connected"

        # 3. Clinical data shared (NIHSS + CT + AI)
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/clinical",
            json={
                "nihss_score": 18,
                "nihss_assessed_by": "joint",
                "ct_transmitted": True,
                "ai_ich_detected": False,
                "ai_ich_confidence": 0.97,
            },
        )
        assert resp.status_code == 200
        assert resp.json()["session"]["status"] == "assessing"

        # 4. Evaluate transfer to EVT centre
        resp = client.post(
            f"/api/v1/telestroke/sessions/{session_id}/evaluate-transfer?transfer_minutes=120",
        )
        assert resp.status_code == 200
        transfer = resp.json()["transfer_decision"]
        assert "recommendation" in transfer

        # 5. Specialist submits decision
        resp = client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
            json={
                "recommendation": "bridging",
                "agrees_with_engine": True,
                "notes": "tPA now, transfer for EVT at Groote Schuur",
                "thrombolysis_administered": True,
                "thrombolytic_agent": "tenecteplase",
                "transfer_initiated": True,
                "transfer_destination": "Groote Schuur Hospital",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["session"]["status"] == "decision_made"

        # 6. Complete session
        resp = client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")
        assert resp.status_code == 200
        final = resp.json()["session"]
        assert final["status"] == "completed"
        assert final["session_duration_minutes"] is not None
        assert final["thrombolysis_administered"] is True
        assert final["transfer_initiated"] is True
