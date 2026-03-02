"""End-to-end tests for telestroke session lifecycle.

Tests the full spoke-initiate -> hub-connect -> assess -> decide -> complete flow.
"""

import pytest
from httpx import ASGITransport, AsyncClient

from stroke_engine.api.main import app
from stroke_engine.db import Base, engine


@pytest.fixture(autouse=True)
def _setup_db():
    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", follow_redirects=True) as c:
        yield c


class TestTelestrokeLifecycleE2E:
    """Full telestroke session lifecycle."""

    @pytest.mark.asyncio
    async def test_full_session_lifecycle(self, client):
        """Walk a session through initiate -> connect -> assess -> decide -> complete."""
        # Step 1: Create a case first
        case_resp = await client.post(
            "/api/v1/cases",
            json={"nihss": 10, "age": 68, "center_type": "primary"},
        )
        assert case_resp.status_code == 201
        case_id = case_resp.json()["case_id"]

        # Step 2: Initiate session
        init_resp = await client.post(
            "/api/v1/telestroke/sessions",
            json={
                "case_id": case_id,
                "spoke_facility_name": "Khayelitsha District Hospital",
                "spoke_facility_tier": "district",
                "spoke_clinician_name": "Dr. Nkosi",
                "spoke_clinician_role": "medical_officer",
            },
        )
        assert init_resp.status_code == 201
        session_data = init_resp.json()["session"]
        session_id = session_data["session_id"]
        assert session_data["status"] == "initiated"

        # Step 3: Connect hub specialist (PATCH)
        connect_resp = await client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Groote Schuur Hospital",
                "hub_specialist_name": "Prof. Van der Merwe",
            },
        )
        assert connect_resp.status_code == 200
        assert connect_resp.json()["session"]["status"] == "connected"

        # Step 4: Submit clinical data (PATCH /clinical)
        assess_resp = await client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/clinical",
            json={
                "nihss_score": 12,
                "nihss_assessed_by": "hub",
                "ct_available": True,
                "ct_transmitted": True,
            },
        )
        assert assess_resp.status_code == 200

        # Step 5: Run engine recommendation
        rec_resp = await client.post(
            f"/api/v1/telestroke/sessions/{session_id}/run-engine",
        )
        assert rec_resp.status_code == 200
        rec_data = rec_resp.json()["session"]
        assert rec_data.get("engine_recommendation") is not None

        # Step 6: Specialist decision (PATCH)
        decision_resp = await client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
            json={
                "recommendation": "tpa_only",
                "agrees_with_engine": True,
                "notes": "Patient meets tPA criteria, proceed with treatment.",
            },
        )
        assert decision_resp.status_code == 200

        # Step 7: Complete session (PATCH, no body)
        complete_resp = await client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/complete",
        )
        assert complete_resp.status_code == 200
        assert complete_resp.json()["session"]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_list_sessions(self, client):
        """List sessions endpoint returns sessions array."""
        resp = await client.get("/api/v1/telestroke/sessions")
        assert resp.status_code == 200
        body = resp.json()
        assert "sessions" in body
        assert isinstance(body["sessions"], list)

    @pytest.mark.asyncio
    async def test_get_nonexistent_session_404(self, client):
        """Non-existent session ID returns 404."""
        resp = await client.get("/api/v1/telestroke/sessions/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404
