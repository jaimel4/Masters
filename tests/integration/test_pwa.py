"""
PWA Integration Tests.

Tests PWA components: manifest.json, service worker, icons.
"""

import json

import pytest
from fastapi.testclient import TestClient

from stroke_engine.api.main import app


@pytest.fixture(scope="module")
def client():
    """Create test client."""
    with TestClient(app) as c:
        yield c


class TestPWAManifest:
    """Test PWA manifest.json."""

    def test_manifest_accessible(self, client: TestClient):
        """Manifest is accessible at /static/manifest.json."""
        response = client.get("/static/manifest.json")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/json")

    def test_manifest_valid_json(self, client: TestClient):
        """Manifest is valid JSON."""
        response = client.get("/static/manifest.json")
        data = json.loads(response.text)
        assert "name" in data
        assert "short_name" in data
        assert "start_url" in data
        assert "display" in data
        assert "icons" in data

    def test_manifest_configuration(self, client: TestClient):
        """Manifest has correct PWA configuration."""
        response = client.get("/static/manifest.json")
        data = json.loads(response.text)

        # Required PWA fields
        assert data["start_url"] == "/triage"
        assert data["display"] == "standalone"
        assert data["theme_color"] == "#1e40af"
        assert data["background_color"] == "#ffffff"

        # Icons
        assert len(data["icons"]) >= 2
        icon_sizes = {icon["sizes"] for icon in data["icons"]}
        assert "192x192" in icon_sizes
        assert "512x512" in icon_sizes


class TestPWAServiceWorker:
    """Test PWA service worker."""

    def test_service_worker_accessible(self, client: TestClient):
        """Service worker JS file is accessible."""
        response = client.get("/static/sw.js")
        assert response.status_code == 200
        assert "javascript" in response.headers["content-type"]

    def test_service_worker_has_cache_strategy(self, client: TestClient):
        """Service worker defines caching strategies."""
        response = client.get("/static/sw.js")
        content = response.text

        # Check for essential service worker features
        assert "addEventListener('install'" in content
        assert "addEventListener('activate'" in content
        assert "addEventListener('fetch'" in content
        assert "caches.open" in content

    def test_service_worker_has_offline_support(self, client: TestClient):
        """Service worker includes offline fallback."""
        response = client.get("/static/sw.js")
        content = response.text

        # Check for offline handling
        assert "offline" in content.lower() or "fallback" in content.lower()


class TestPWAIcons:
    """Test PWA icons."""

    def test_icon_192_accessible(self, client: TestClient):
        """192x192 icon is accessible."""
        response = client.get("/static/icons/icon-192.png")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"

    def test_icon_512_accessible(self, client: TestClient):
        """512x512 icon is accessible."""
        response = client.get("/static/icons/icon-512.png")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"

    def test_icons_have_valid_content(self, client: TestClient):
        """Icons have valid PNG content."""
        # Test 192x192 icon
        response = client.get("/static/icons/icon-192.png")
        assert response.content.startswith(b"\x89PNG")  # PNG magic number

        # Test 512x512 icon
        response = client.get("/static/icons/icon-512.png")
        assert response.content.startswith(b"\x89PNG")


class TestPWAInstallability:
    """Test PWA installability requirements."""

    def test_manifest_meets_installability_criteria(self, client: TestClient):
        """Manifest meets Chrome/Edge installability criteria."""
        response = client.get("/static/manifest.json")
        data = json.loads(response.text)

        # Chrome PWA requirements
        assert data["name"], "Must have 'name'"
        assert data["short_name"], "Must have 'short_name'"
        assert data["start_url"], "Must have 'start_url'"
        assert data["display"] in [
            "standalone",
            "fullscreen",
            "minimal-ui",
        ], "Must have valid display mode"
        assert len(data["icons"]) >= 2, "Must have at least 2 icons"

        # At least one icon should be 192x192 or larger
        has_large_icon = any(
            "192" in icon["sizes"] or "512" in icon["sizes"] for icon in data["icons"]
        )
        assert has_large_icon, "Must have at least one icon >= 192x192"
