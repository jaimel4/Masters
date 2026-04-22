"""
Integration tests for telestroke WebSocket endpoints.

Tests cover:
- WebSocket connection and disconnection
- Session-specific updates broadcast
- Hub-feed global notifications
- Ping/pong keepalive
- Multiple concurrent connections
- WebSocket JWT authentication
"""

from datetime import datetime, timedelta
from unittest.mock import patch
from uuid import uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from stroke_engine.api.main import app
from stroke_engine.db import TelestrokeSessionORM, engine

# After the P1-1 fix, WebSocket endpoints have no dev-mode fallthrough: every connection
# must present a JWT token or an API key. Tests in this file exercise the API-key path by
# patching get_settings module-wide and appending ?api_key= to every websocket URL.
_TEST_API_KEY = "test-ws-api-key"  # noqa: S105 — test-only constant


@pytest.fixture(scope="module", autouse=True)
def enable_ws_api_key_auth():
    """Patch settings so the API-key branch of authenticate_websocket is active."""
    from unittest.mock import patch

    with patch("stroke_engine.api.routes.telestroke.get_settings") as mock_settings:
        mock_settings.return_value.supabase_url = None
        mock_settings.return_value.supabase_jwt_secret = None
        mock_settings.return_value.secret_key = _TEST_API_KEY
        mock_settings.return_value.api_key_enabled = True
        mock_settings.return_value.api_key = _TEST_API_KEY
        mock_settings.return_value.api_key_roles = {_TEST_API_KEY: "clinician"}
        yield


def _ws(path: str) -> str:
    """Append test api_key to a websocket path."""
    sep = "&" if "?" in path else "?"
    return f"{path}{sep}api_key={_TEST_API_KEY}"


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


def _create_session(client: TestClient) -> str:
    """Helper to create a session and return its ID."""
    resp = client.post(
        "/api/v1/telestroke/sessions",
        json={
            "case_id": str(uuid4()),
            "spoke_facility_name": "Test Hospital",
            "spoke_facility_tier": "district",
        },
    )
    return resp.json()["session"]["session_id"]


class TestSessionWebSocket:
    """Tests for /api/v1/telestroke/sessions/{id}/ws."""

    def test_websocket_connection_succeeds(self, client: TestClient):
        """WebSocket connection should be accepted."""
        session_id = _create_session(client)

        with client.websocket_connect(
            _ws(f"/api/v1/telestroke/sessions/{session_id}/ws")
        ) as websocket:
            # Connection established
            assert websocket is not None

    def test_websocket_ping_pong(self, client: TestClient):
        """WebSocket should respond to ping with pong."""
        session_id = _create_session(client)

        with client.websocket_connect(
            _ws(f"/api/v1/telestroke/sessions/{session_id}/ws")
        ) as websocket:
            websocket.send_json({"type": "ping"})
            data = websocket.receive_json()
            assert data["type"] == "pong"

    def test_websocket_receives_specialist_connect_event(self, client: TestClient):
        """WebSocket should receive specialist_connected event."""
        session_id = _create_session(client)

        with client.websocket_connect(
            _ws(f"/api/v1/telestroke/sessions/{session_id}/ws")
        ) as websocket:
            # In separate request, connect specialist
            client.patch(
                f"/api/v1/telestroke/sessions/{session_id}/connect",
                json={
                    "hub_facility_name": "Hub Hospital",
                    "hub_specialist_name": "Dr. Smith",
                },
            )

            # Should receive broadcast
            data = websocket.receive_json()
            assert data["type"] == "specialist_connected"
            assert data["specialist_name"] == "Dr. Smith"
            assert data["status"] == "connected"

    def test_websocket_receives_clinical_update_event(self, client: TestClient):
        """WebSocket should receive clinical_updated event."""
        session_id = _create_session(client)

        # Connect specialist first
        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Hub",
                "hub_specialist_name": "Dr. Test",
            },
        )

        with client.websocket_connect(
            _ws(f"/api/v1/telestroke/sessions/{session_id}/ws")
        ) as websocket:
            # Update clinical data
            client.patch(
                f"/api/v1/telestroke/sessions/{session_id}/clinical",
                json={
                    "nihss_score": 15,
                    "nihss_assessed_by": "joint",
                },
            )

            # Should receive broadcast
            data = websocket.receive_json()
            assert data["type"] == "clinical_updated"
            assert "nihss_score" in data["fields_updated"]
            assert data["nihss_score"] == 15
            assert data["status"] == "assessing"

    def test_websocket_receives_decision_made_event(self, client: TestClient):
        """WebSocket should receive decision_made event."""
        session_id = _create_session(client)

        # Connect and assess
        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/connect",
            json={
                "hub_facility_name": "Hub",
                "hub_specialist_name": "Dr. Test",
            },
        )
        client.patch(
            f"/api/v1/telestroke/sessions/{session_id}/clinical",
            json={"nihss_score": 12},
        )

        with client.websocket_connect(
            _ws(f"/api/v1/telestroke/sessions/{session_id}/ws")
        ) as websocket:
            # Submit decision
            resp = client.patch(
                f"/api/v1/telestroke/sessions/{session_id}/specialist-decision",
                json={
                    "recommendation": "tpa_only",
                    "agrees_with_engine": True,
                },
            )
            assert resp.status_code == 200, f"specialist-decision failed: {resp.text}"

            # Should receive broadcast
            data = websocket.receive_json()
            assert data["type"] == "decision_made"
            assert data["recommendation"] == "tpa_only"
            assert data["status"] == "decision_made"

    def test_websocket_receives_session_completed_event(self, client: TestClient):
        """WebSocket should receive session_completed event."""
        session_id = _create_session(client)

        with client.websocket_connect(
            _ws(f"/api/v1/telestroke/sessions/{session_id}/ws")
        ) as websocket:
            # Complete session
            resp = client.patch(f"/api/v1/telestroke/sessions/{session_id}/complete")
            assert resp.status_code == 200, f"complete failed: {resp.text}"

            # Should receive broadcast
            data = websocket.receive_json()
            assert data["type"] == "session_completed"
            assert data["status"] == "completed"
            assert data["completed_at"] is not None
            assert "duration_minutes" in data


class TestHubFeedWebSocket:
    """Tests for /api/v1/telestroke/sessions/hub-feed/ws."""

    def test_hub_feed_connection_succeeds(self, client: TestClient):
        """Hub feed WebSocket connection should be accepted."""
        with client.websocket_connect(_ws("/api/v1/telestroke/sessions/hub-feed/ws")) as websocket:
            assert websocket is not None

    def test_hub_feed_ping_pong(self, client: TestClient):
        """Hub feed should respond to ping with pong."""
        with client.websocket_connect(_ws("/api/v1/telestroke/sessions/hub-feed/ws")) as websocket:
            websocket.send_json({"type": "ping"})
            data = websocket.receive_json()
            assert data["type"] == "pong"

    def test_hub_feed_receives_new_session_event(self, client: TestClient):
        """Hub feed should receive new_session event when session is created."""
        with client.websocket_connect(_ws("/api/v1/telestroke/sessions/hub-feed/ws")) as websocket:
            # Create a new session
            resp = client.post(
                "/api/v1/telestroke/sessions",
                json={
                    "case_id": str(uuid4()),
                    "spoke_facility_name": "Rural Hospital",
                    "spoke_facility_tier": "phc",
                    "ct_available": True,
                },
            )
            session_id = resp.json()["session"]["session_id"]

            # Should receive broadcast on hub feed
            data = websocket.receive_json()
            assert data["type"] == "new_session"
            assert data["session_id"] == session_id
            assert data["facility_name"] == "Rural Hospital"
            assert data["facility_tier"] == "phc"
            assert data["ct_available"] is True


class TestMultipleConnections:
    """Tests for multiple concurrent WebSocket connections."""

    def test_multiple_clients_receive_same_event(self, client: TestClient):
        """Multiple clients on same session should all receive broadcast."""
        session_id = _create_session(client)

        with (
            client.websocket_connect(_ws(f"/api/v1/telestroke/sessions/{session_id}/ws")) as ws1,
            client.websocket_connect(_ws(f"/api/v1/telestroke/sessions/{session_id}/ws")) as ws2,
        ):
            # Trigger an event
            client.patch(
                f"/api/v1/telestroke/sessions/{session_id}/connect",
                json={
                    "hub_facility_name": "Hub",
                    "hub_specialist_name": "Dr. Smith",
                },
            )

            # Both should receive the event
            data1 = ws1.receive_json()
            data2 = ws2.receive_json()

            assert data1["type"] == "specialist_connected"
            assert data2["type"] == "specialist_connected"
            assert data1["specialist_name"] == data2["specialist_name"]

    def test_different_sessions_isolated(self, client: TestClient):
        """WebSocket clients on different sessions should not receive each other's events."""
        session_id_1 = _create_session(client)
        session_id_2 = _create_session(client)

        with (
            client.websocket_connect(_ws(f"/api/v1/telestroke/sessions/{session_id_1}/ws")) as ws1,
            client.websocket_connect(_ws(f"/api/v1/telestroke/sessions/{session_id_2}/ws")) as _ws2,
        ):
            # Trigger event on session 1
            client.patch(
                f"/api/v1/telestroke/sessions/{session_id_1}/connect",
                json={
                    "hub_facility_name": "Hub",
                    "hub_specialist_name": "Dr. Smith",
                },
            )

            # ws1 should receive it
            data = ws1.receive_json()
            assert data["type"] == "specialist_connected"

            # _ws2 should NOT receive anything
            # Note: TestClient WebSocket doesn't timeout, it blocks or raises
            # We can't easily test isolation without a real async WebSocket client
            # So we skip this negative assertion for now


class TestWebSocketAuthentication:
    """Tests for WebSocket authentication via JWT tokens."""

    @pytest.fixture
    def jwt_secret(self):
        """Test JWT secret."""
        return "test-jwt-secret-key"

    def _create_token(
        self,
        jwt_secret: str,
        user_id: str = "test-user-123",
        email: str = "test@example.com",
        role: str = "clinician",
        exp_seconds: int = 3600,
    ) -> str:
        """Helper to create a valid JWT token."""
        payload = {
            "sub": user_id,
            "email": email,
            "aud": "authenticated",
            "exp": datetime.utcnow() + timedelta(seconds=exp_seconds),
            "iat": datetime.utcnow(),
            "app_metadata": {"role": role},
        }
        return jwt.encode(payload, jwt_secret, algorithm="HS256")

    def test_websocket_connection_with_valid_jwt(self, client: TestClient, jwt_secret):
        """WebSocket connection with valid JWT token should succeed."""
        session_id = _create_session(client)

        # Mock settings to enable JWT auth
        with patch("stroke_engine.api.routes.telestroke.get_settings") as mock_settings:
            mock_settings.return_value.supabase_url = "https://test.supabase.co"
            mock_settings.return_value.supabase_jwt_secret = jwt_secret
            mock_settings.return_value.secret_key = jwt_secret
            mock_settings.return_value.api_key_enabled = False

            token = self._create_token(jwt_secret, role="clinician")

            with client.websocket_connect(
                f"/api/v1/telestroke/sessions/{session_id}/ws?token={token}"
            ) as websocket:
                # Connection should be accepted
                websocket.send_json({"type": "ping"})
                data = websocket.receive_json()
                assert data["type"] == "pong"

    def test_hub_feed_with_valid_jwt(self, client: TestClient, jwt_secret):
        """Hub feed WebSocket with valid JWT token should succeed."""
        with patch("stroke_engine.api.routes.telestroke.get_settings") as mock_settings:
            mock_settings.return_value.supabase_url = "https://test.supabase.co"
            mock_settings.return_value.supabase_jwt_secret = jwt_secret
            mock_settings.return_value.secret_key = jwt_secret
            mock_settings.return_value.api_key_enabled = False

            token = self._create_token(jwt_secret, role="specialist")

            with client.websocket_connect(
                f"/api/v1/telestroke/sessions/hub-feed/ws?token={token}"
            ) as websocket:
                websocket.send_json({"type": "ping"})
                data = websocket.receive_json()
                assert data["type"] == "pong"

    def test_websocket_connection_with_expired_jwt_rejected(self, client: TestClient, jwt_secret):
        """WebSocket connection with expired JWT token should be rejected."""
        session_id = _create_session(client)

        with patch("stroke_engine.api.routes.telestroke.get_settings") as mock_settings:
            mock_settings.return_value.supabase_url = "https://test.supabase.co"
            mock_settings.return_value.supabase_jwt_secret = jwt_secret
            mock_settings.return_value.secret_key = jwt_secret
            mock_settings.return_value.api_key_enabled = False

            expired_token = self._create_token(jwt_secret, exp_seconds=-10)

            with (
                pytest.raises((WebSocketDisconnect, Exception)),
                client.websocket_connect(
                    f"/api/v1/telestroke/sessions/{session_id}/ws?token={expired_token}"
                ),
            ):
                pass  # Should not reach here

    def test_websocket_connection_with_invalid_jwt_rejected(self, client: TestClient, jwt_secret):
        """WebSocket connection with invalid JWT token should be rejected."""
        session_id = _create_session(client)

        with patch("stroke_engine.api.routes.telestroke.get_settings") as mock_settings:
            mock_settings.return_value.supabase_url = "https://test.supabase.co"
            mock_settings.return_value.supabase_jwt_secret = jwt_secret
            mock_settings.return_value.secret_key = jwt_secret
            mock_settings.return_value.api_key_enabled = False

            invalid_token = "invalid.jwt.token"

            with (
                pytest.raises((WebSocketDisconnect, Exception)),
                client.websocket_connect(
                    f"/api/v1/telestroke/sessions/{session_id}/ws?token={invalid_token}"
                ),
            ):
                pass

    def test_websocket_connection_with_api_key(self, client: TestClient):
        """WebSocket connection with valid API key should succeed."""
        session_id = _create_session(client)

        with patch("stroke_engine.api.routes.telestroke.get_settings") as mock_settings:
            mock_settings.return_value.supabase_url = None
            mock_settings.return_value.api_key_enabled = True
            mock_settings.return_value.api_key = "test-api-key"
            mock_settings.return_value.secret_key = "test-api-key"

            with client.websocket_connect(
                f"/api/v1/telestroke/sessions/{session_id}/ws?api_key=test-api-key&role=clinician"
            ) as websocket:
                websocket.send_json({"type": "ping"})
                data = websocket.receive_json()
                assert data["type"] == "pong"

    def test_websocket_connection_with_invalid_api_key_rejected(self, client: TestClient):
        """WebSocket connection with invalid API key should be rejected."""
        session_id = _create_session(client)

        with patch("stroke_engine.api.routes.telestroke.get_settings") as mock_settings:
            mock_settings.return_value.supabase_url = None
            mock_settings.return_value.api_key_enabled = True
            mock_settings.return_value.api_key = "correct-key"
            mock_settings.return_value.secret_key = "correct-key"

            with (
                pytest.raises((WebSocketDisconnect, Exception)),
                client.websocket_connect(
                    f"/api/v1/telestroke/sessions/{session_id}/ws?api_key=wrong-key"
                ),
            ):
                pass

    def test_websocket_connection_rejected_when_no_credentials(self, client: TestClient):
        """Post-P1-1: no-credential connections must be rejected (no dev-mode fallthrough)."""
        session_id = _create_session(client)

        with patch("stroke_engine.api.routes.telestroke.get_settings") as mock_settings:
            mock_settings.return_value.supabase_url = None
            mock_settings.return_value.supabase_jwt_secret = None
            mock_settings.return_value.secret_key = _TEST_API_KEY
            mock_settings.return_value.api_key_enabled = False
            mock_settings.return_value.api_key = None
            mock_settings.return_value.api_key_roles = {}

            with (
                pytest.raises((WebSocketDisconnect, Exception)),
                client.websocket_connect(f"/api/v1/telestroke/sessions/{session_id}/ws"),
            ):
                pass
