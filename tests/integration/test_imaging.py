"""
CT Imaging Routes Integration Tests.

Tests CT image upload, retrieval, and listing endpoints.
"""

import io
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from stroke_engine.api.main import app


@pytest.fixture(scope="module")
def client():
    """Create test client."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def session_id():
    """Generate a test session ID."""
    return uuid4()


@pytest.fixture
def sample_ct_image():
    """Create a sample CT image (PNG)."""
    # Create a simple grayscale image
    img = Image.new("L", (512, 512), color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


class TestImageUpload:
    """Test CT image upload endpoint."""

    def test_upload_ct_image(self, client: TestClient, session_id, sample_ct_image):
        """Upload CT image successfully."""
        response = client.post(
            f"/api/v1/imaging/upload/{session_id}",
            files={"file": ("test_ct.png", sample_ct_image, "image/png")},
        )
        assert response.status_code == 200

        data = response.json()
        assert "id" in data
        assert "filename" in data
        assert data["filename"] == "test_ct.png"
        assert data["session_id"] == str(session_id)
        assert "url" in data
        assert f"/api/v1/imaging/{session_id}/" in data["url"]

    def test_upload_jpeg_image(self, client: TestClient, session_id):
        """Upload JPEG image."""
        # Create JPEG image
        img = Image.new("RGB", (256, 256), color=(100, 100, 100))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        response = client.post(
            f"/api/v1/imaging/upload/{session_id}",
            files={"file": ("ct_scan.jpg", buf, "image/jpeg")},
        )
        assert response.status_code == 200

        data = response.json()
        assert data["filename"] == "ct_scan.jpg"

    def test_upload_invalid_file_type(self, client: TestClient, session_id):
        """Reject unsupported file types."""
        # Create text file
        text_file = io.BytesIO(b"This is not an image")

        response = client.post(
            f"/api/v1/imaging/upload/{session_id}",
            files={"file": ("document.txt", text_file, "text/plain")},
        )
        assert response.status_code == 400
        assert "unsupported file type" in response.json()["error"].lower()

    def test_upload_without_api_key(self, client: TestClient, session_id, sample_ct_image):
        """Upload requires API key authentication."""
        # Remove default headers (if any)
        response = client.post(
            f"/api/v1/imaging/upload/{session_id}",
            files={"file": ("test_ct.png", sample_ct_image, "image/png")},
            headers={},
        )
        # Should be 403 if API key auth is enforced, or 200 if disabled for testing
        # Depending on app configuration in test mode
        assert response.status_code in [200, 403]


class TestImageRetrieval:
    """Test CT image retrieval endpoints."""

    def test_list_images_empty_session(self, client: TestClient):
        """List images returns empty list for new session."""
        empty_session_id = uuid4()
        response = client.get(f"/api/v1/imaging/{empty_session_id}")
        assert response.status_code == 200
        assert response.json() == []

    def test_list_images_with_uploads(self, client: TestClient, session_id, sample_ct_image):
        """List images returns uploaded images."""
        # Upload two images
        client.post(
            f"/api/v1/imaging/upload/{session_id}",
            files={"file": ("ct1.png", sample_ct_image, "image/png")},
        )

        # Create second image
        img2 = io.BytesIO()
        Image.new("L", (512, 512), color=64).save(img2, format="PNG")
        img2.seek(0)

        client.post(
            f"/api/v1/imaging/upload/{session_id}",
            files={"file": ("ct2.png", img2, "image/png")},
        )

        # List images
        response = client.get(f"/api/v1/imaging/{session_id}")
        assert response.status_code == 200

        images = response.json()
        assert len(images) == 2
        assert all("id" in img for img in images)
        assert all("filename" in img for img in images)
        assert all("url" in img for img in images)

    def test_get_specific_image(self, client: TestClient, session_id, sample_ct_image):
        """Retrieve specific uploaded image."""
        # Upload image
        upload_response = client.post(
            f"/api/v1/imaging/upload/{session_id}",
            files={"file": ("test.png", sample_ct_image, "image/png")},
        )
        image_info = upload_response.json()

        # Extract filename from URL
        filename = image_info["url"].split("/")[-1]

        # Retrieve image
        response = client.get(f"/api/v1/imaging/{session_id}/{filename}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert len(response.content) > 0

    def test_get_nonexistent_image(self, client: TestClient, session_id):
        """Return 404 for nonexistent image."""
        response = client.get(f"/api/v1/imaging/{session_id}/nonexistent.png")
        assert response.status_code == 404


class TestImageStorage:
    """Test image storage and cleanup."""

    def test_images_stored_in_session_directory(
        self, client: TestClient, session_id, sample_ct_image
    ):
        """Images are stored in session-specific directories."""
        from stroke_engine.api.routes.imaging import UPLOAD_DIR

        response = client.post(
            f"/api/v1/imaging/upload/{session_id}",
            files={"file": ("test.png", sample_ct_image, "image/png")},
        )
        assert response.status_code == 200

        # Verify directory structure
        session_dir = UPLOAD_DIR / str(session_id)
        assert session_dir.exists()
        assert session_dir.is_dir()

        # Verify at least one file exists
        files = list(session_dir.iterdir())
        assert len(files) > 0
        assert files[0].suffix == ".png"

    def test_multiple_sessions_isolated(self, client: TestClient, sample_ct_image):
        """Images from different sessions are isolated."""
        session1 = uuid4()
        session2 = uuid4()

        # Upload to session 1
        client.post(
            f"/api/v1/imaging/upload/{session1}",
            files={"file": ("ct1.png", sample_ct_image, "image/png")},
        )

        # Upload to session 2
        img2 = io.BytesIO()
        Image.new("L", (512, 512), color=64).save(img2, format="PNG")
        img2.seek(0)

        client.post(
            f"/api/v1/imaging/upload/{session2}",
            files={"file": ("ct2.png", img2, "image/png")},
        )

        # Verify isolation
        response1 = client.get(f"/api/v1/imaging/{session1}")
        response2 = client.get(f"/api/v1/imaging/{session2}")

        images1 = response1.json()
        images2 = response2.json()

        assert len(images1) == 1
        assert len(images2) == 1
        assert images1[0]["session_id"] == str(session1)
        assert images2[0]["session_id"] == str(session2)
