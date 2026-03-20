"""Tests for spoke and hub login route separation."""

from fastapi.testclient import TestClient

from stroke_engine.api.main import app

client = TestClient(app)


class TestSpokeLogin:
    """Tests for spoke login endpoint."""

    def test_spoke_login_page_renders(self):
        """GET /spoke/login renders the spoke login template."""
        response = client.get("/spoke/login")
        assert response.status_code == 200
        assert b"Spoke Clinician Login" in response.content

    def test_spoke_login_submission_redirects(self):
        """POST /api/auth/spoke/login redirects to spoke dashboard."""
        response = client.post(
            "/api/auth/spoke/login",
            data={"email": "clinician@spoke.example", "password": "test123"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert response.headers["location"] == "/spoke/"

    def test_spoke_login_requires_email(self):
        """POST /api/auth/spoke/login requires email field."""
        response = client.post(
            "/api/auth/spoke/login",
            data={"password": "test123"},
        )
        assert response.status_code == 422  # Validation error

    def test_spoke_login_requires_password(self):
        """POST /api/auth/spoke/login requires password field."""
        response = client.post(
            "/api/auth/spoke/login",
            data={"email": "test@example.com"},
        )
        assert response.status_code == 422  # Validation error


class TestHubLogin:
    """Tests for hub login endpoint."""

    def test_hub_login_page_renders(self):
        """GET /hub/login renders the hub login template."""
        response = client.get("/hub/login")
        assert response.status_code == 200
        assert b"Hub Specialist Login" in response.content

    def test_hub_login_submission_redirects(self):
        """POST /api/auth/hub/login redirects to hub dashboard."""
        response = client.post(
            "/api/auth/hub/login",
            data={"email": "specialist@hub.example", "password": "test123"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert response.headers["location"] == "/hub/"

    def test_hub_login_requires_email(self):
        """POST /api/auth/hub/login requires email field."""
        response = client.post(
            "/api/auth/hub/login",
            data={"password": "test123"},
        )
        assert response.status_code == 422  # Validation error

    def test_hub_login_requires_password(self):
        """POST /api/auth/hub/login requires password field."""
        response = client.post(
            "/api/auth/hub/login",
            data={"email": "test@example.com"},
        )
        assert response.status_code == 422  # Validation error

    def test_hub_login_rejects_non_specialist(self):
        """POST /api/auth/hub/login rejects non-specialist roles."""
        response = client.post(
            "/api/auth/hub/login",
            data={"email": "clinician@spoke.example", "password": "test123"},
        )
        assert response.status_code == 403
        assert b"specialist neurologists only" in response.content


class TestLogout:
    """Tests for logout endpoint."""

    def test_logout_redirects_to_home(self):
        """POST /api/auth/logout redirects to home page."""
        response = client.post("/api/auth/logout", follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/"


class TestLoginSeparation:
    """Tests ensuring spoke and hub logins are properly separated."""

    def test_spoke_and_hub_have_different_endpoints(self):
        """Spoke and hub have separate login endpoints."""
        spoke_response = client.get("/spoke/login")
        hub_response = client.get("/hub/login")

        assert spoke_response.status_code == 200
        assert hub_response.status_code == 200

        # Verify they're different templates
        assert b"Spoke Clinician Login" in spoke_response.content
        assert b"Hub Specialist Login" in hub_response.content
        assert b"Hub Specialist Login" not in spoke_response.content
        assert b"Spoke Clinician Login" not in hub_response.content

    def test_spoke_login_posts_to_spoke_endpoint(self):
        """Spoke login form submits to /api/auth/spoke/login."""
        response = client.get("/spoke/login")
        assert b'action="/api/auth/spoke/login"' in response.content

    def test_hub_login_posts_to_hub_endpoint(self):
        """Hub login form submits to /api/auth/hub/login."""
        response = client.get("/hub/login")
        assert b'action="/api/auth/hub/login"' in response.content
