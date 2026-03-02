"""End-to-end tests for the triage submission flow.

Uses httpx AsyncClient against the real FastAPI app to test the full
request → engine evaluation → response cycle.
"""

import pytest
from httpx import ASGITransport, AsyncClient

from stroke_engine.api.main import app
from stroke_engine.db import Base, engine


@pytest.fixture(autouse=True)
def _setup_db():
    """Ensure tables exist."""
    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", follow_redirects=True) as c:
        yield c


class TestTriageSubmissionE2E:
    """Full triage submission via API."""

    @pytest.mark.asyncio
    async def test_submit_race_triage(self, client):
        """Submit a RACE-based triage and get a result back."""
        payload = {
            "age": 65,
            "sex": "male",
            "race": {
                "facial_palsy": 1,
                "arm_motor": 2,
                "leg_motor": 1,
                "head_gaze_deviation": 1,
                "aphasia_agnosia": 1,
            },
            "sbp_mmhg": 160,
            "dbp_mmhg": 90,
        }
        resp = await client.post("/api/v1/triage/evaluate", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        # Response may wrap result in a "result" key
        data = body.get("result", body)
        assert "stroke_suspected" in data
        assert "urgency" in data
        assert "recommended_destination" in data

    @pytest.mark.asyncio
    async def test_submit_lams_triage(self, client):
        """Submit a LAMS-based triage."""
        payload = {
            "age": 70,
            "sex": "female",
            "lams": {
                "facial_droop": 1,
                "arm_drift": 2,
                "grip_strength": 1,
            },
        }
        resp = await client.post("/api/v1/triage/evaluate", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        data = body.get("result", body)
        assert data["scale_used"].upper() == "LAMS"

    @pytest.mark.asyncio
    async def test_submit_fast_triage(self, client):
        """Submit a FAST-based triage."""
        payload = {
            "age": 55,
            "sex": "male",
            "fast": {
                "facial_droop": True,
                "arm_weakness": True,
                "speech_difficulty": True,
            },
        }
        resp = await client.post("/api/v1/triage/evaluate", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        data = body.get("result", body)
        assert data["scale_used"].upper() == "FAST"

    @pytest.mark.asyncio
    async def test_triage_with_lowbw_mode(self, client):
        """Triage page loads with low-bandwidth parameter."""
        resp = await client.get("/triage?lowbw=1")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_triage_empty_body_returns_result(self, client):
        """Triage with minimal input still returns a result (with warnings)."""
        resp = await client.post("/api/v1/triage/evaluate", json={})
        # The engine is lenient — it may return 200 with warnings or 422
        assert resp.status_code in (200, 400, 422)


class TestCaseEvaluationE2E:
    """Full case creation and decision evaluation flow."""

    @pytest.mark.asyncio
    async def test_create_case_and_evaluate(self, client):
        """Create a case, then evaluate it for treatment decisions."""
        case_payload = {
            "nihss": 14,
            "aspects": 8,
            "age": 72,
            "sbp_mmhg": 170,
            "dbp_mmhg": 95,
            "center_type": "comprehensive",
        }
        # Create case
        resp = await client.post("/api/v1/cases", json=case_payload)
        assert resp.status_code == 201
        case_data = resp.json()
        case_id = case_data["case_id"]

        # Evaluate
        resp = await client.post("/api/v1/decisions/evaluate", json={"case_id": case_id})
        assert resp.status_code == 200
        body = resp.json()
        decision = body.get("decision", body)
        assert "recommendation" in decision
        assert "confidence" in decision
        assert "guidelines_referenced" in decision

    @pytest.mark.asyncio
    async def test_get_nonexistent_case_404(self, client):
        """Requesting a non-existent case returns 404."""
        resp = await client.get("/api/v1/cases/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404


class TestHealthCheckE2E:
    """Health endpoint sanity."""

    @pytest.mark.asyncio
    async def test_health_endpoint(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
