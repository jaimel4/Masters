"""
CT image upload and retrieval routes.

Provides endpoints for uploading CT brain images and retrieving them
for viewing in the Cornerstone.js viewer.
"""

import shutil
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from stroke_engine.api.dependencies import get_current_user

router = APIRouter(prefix="/imaging", tags=["imaging"], dependencies=[Depends(get_current_user)])

# Store images in a local directory (production would use Supabase Storage)
UPLOAD_DIR = Path("data/ct_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class ImageInfo(BaseModel):
    """CT image metadata."""

    id: str
    filename: str
    session_id: str
    url: str


@router.post("/upload/{session_id}", response_model=ImageInfo)
async def upload_ct_image(session_id: UUID, file: UploadFile = File(...)):
    """
    Upload a CT image for a telestroke session.

    Args:
        session_id: Telestroke session UUID
        file: CT image file (PNG, JPEG, or DICOM)

    Returns:
        ImageInfo with image ID and URL

    Raises:
        HTTPException: If file type is unsupported
    """
    # Validate file type
    allowed_types = {"image/png", "image/jpeg", "image/dicom", "application/dicom"}
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")

    image_id = str(uuid4())
    session_dir = UPLOAD_DIR / str(session_id)
    session_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename or "image.png").suffix or ".png"
    filepath = session_dir / f"{image_id}{ext}"

    with open(filepath, "wb") as f:
        shutil.copyfileobj(file.file, f)

    return ImageInfo(
        id=image_id,
        filename=file.filename or f"{image_id}{ext}",
        session_id=str(session_id),
        url=f"/api/v1/imaging/{session_id}/{image_id}{ext}",
    )


@router.get("/{session_id}", response_model=list[ImageInfo])
async def list_images(session_id: UUID):
    """
    List all CT images for a session.

    Args:
        session_id: Telestroke session UUID

    Returns:
        List of ImageInfo objects
    """
    session_dir = UPLOAD_DIR / str(session_id)
    if not session_dir.exists():
        return []

    images = []
    for f in sorted(session_dir.iterdir()):
        if f.is_file():
            images.append(
                ImageInfo(
                    id=f.stem,
                    filename=f.name,
                    session_id=str(session_id),
                    url=f"/api/v1/imaging/{session_id}/{f.name}",
                )
            )
    return images


@router.get("/{session_id}/{filename}")
async def get_image(session_id: UUID, filename: str):
    """
    Retrieve a specific CT image.

    Args:
        session_id: Telestroke session UUID
        filename: Image filename

    Returns:
        FileResponse with image data

    Raises:
        HTTPException: If image not found
    """
    filepath = UPLOAD_DIR / str(session_id) / filename
    if not filepath.exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(filepath)
