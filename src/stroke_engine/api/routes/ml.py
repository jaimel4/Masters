"""
ML inference API routes.

Provides endpoints for running LVO detection on CT images.
"""

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from stroke_engine.ml import LVOInferenceService

router = APIRouter(prefix="/ml", tags=["ml"])

# Lazy-loaded inference service
_service: LVOInferenceService | None = None


def get_service() -> LVOInferenceService:
    """Get or create the inference service."""
    global _service
    if _service is None:
        _service = LVOInferenceService()
    return _service


class PredictionResponse(BaseModel):
    """Response from LVO prediction endpoint."""

    probability: float
    detected: bool
    confidence: float
    risk_level: str
    model_version: str


class DemoRequest(BaseModel):
    """Request for demo prediction."""

    simulate_lvo: bool = False


@router.post("/predict", response_model=PredictionResponse)
async def predict_lvo(
    file: Annotated[UploadFile, File(description="CT scan image file")],
) -> PredictionResponse:
    """
    Run LVO detection on an uploaded CT image.

    Accepts common image formats (PNG, JPEG).
    Returns probability of Large Vessel Occlusion.
    """
    # Validate file type
    if file.content_type not in ["image/png", "image/jpeg", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use PNG or JPEG.",
        )

    try:
        # Save to temp file
        suffix = Path(file.filename or "image.png").suffix
        with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Run inference
        service = get_service()
        prediction = service.predict_from_file(tmp_path)

        # Clean up
        Path(tmp_path).unlink(missing_ok=True)

        return PredictionResponse(
            probability=prediction.probability,
            detected=prediction.detected,
            confidence=prediction.confidence,
            risk_level=prediction.risk_level,
            model_version=prediction.model_version,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}") from e


@router.post("/demo", response_model=PredictionResponse)
async def demo_prediction(request: DemoRequest) -> PredictionResponse:
    """
    Run a demo prediction on synthetic data.

    Useful for testing the pipeline without real images.
    """
    service = get_service()
    prediction = service.predict_demo(has_lvo=request.simulate_lvo)

    return PredictionResponse(
        probability=prediction.probability,
        detected=prediction.detected,
        confidence=prediction.confidence,
        risk_level=prediction.risk_level,
        model_version=prediction.model_version,
    )


@router.get("/status")
async def ml_status() -> dict:
    """Check ML service status."""
    service = get_service()
    return {
        "ready": service.is_ready(),
        "model_type": service.model_type,
        "model_version": service.model_version,
        "device": service.device,
        "threshold": service.threshold,
    }
