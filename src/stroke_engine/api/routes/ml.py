"""
ML inference API routes.

Provides endpoints for running LVO detection on CT images
and ICH (Intracerebral Hemorrhage) detection on CT volumes.
"""

import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.audit.helpers import log_ml_inference
from stroke_engine.ml import LVOInferenceService
from stroke_engine.ml.ich_inference import ICHInferenceService

router = APIRouter(prefix="/ml", tags=["ml"], dependencies=[Depends(get_current_user)])

# -----------------------------------------------------------------
# Lazy-loaded inference services
# -----------------------------------------------------------------

_lvo_service: LVOInferenceService | None = None
_ich_service: ICHInferenceService | None = None


def get_lvo_service() -> LVOInferenceService:
    """Get or create the LVO inference service."""
    global _lvo_service
    if _lvo_service is None:
        _lvo_service = LVOInferenceService()
    return _lvo_service


def get_ich_service() -> ICHInferenceService:
    """Get or create the ICH inference service."""
    global _ich_service
    if _ich_service is None:
        _ich_service = ICHInferenceService()
    return _ich_service


# -----------------------------------------------------------------
# Response / Request models
# -----------------------------------------------------------------


class PredictionResponse(BaseModel):
    """Response from LVO prediction endpoint."""

    probability: float
    detected: bool
    confidence: float
    risk_level: str
    model_version: str


class ICHPredictionResponse(BaseModel):
    """Response from ICH prediction endpoint."""

    probability: float = Field(..., description="ICH probability (0-1)")
    detected: bool = Field(..., description="Whether ICH was detected above threshold")
    confidence: float = Field(..., description="Model confidence (0-1)")
    volume_ml: float = Field(..., description="Estimated hemorrhage volume in mL")
    risk_level: str = Field(..., description="Risk category: low/medium/high/critical")
    subtype: str = Field(..., description="ICH subtype classification")
    clinical_severity: str = Field(
        ..., description="Volume-based severity: none/small/moderate/large/massive"
    )
    model_version: str = Field(..., description="Model identifier")


class DemoRequest(BaseModel):
    """Request for demo prediction."""

    simulate_lvo: bool = False


class ICHDemoRequest(BaseModel):
    """Request for ICH demo prediction."""

    simulate_hemorrhage: bool = Field(
        default=False,
        description="Whether to simulate hemorrhage in the synthetic volume",
    )


# -----------------------------------------------------------------
# LVO endpoints (existing)
# -----------------------------------------------------------------


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict LVO from image",
    description="Run LVO detection on an uploaded CT image (PNG/JPEG). Returns probability, binary detection, confidence, risk level. Requires ML model.",
    response_description="LVO probability, detection, confidence, risk level",
)
async def predict_lvo(
    file: Annotated[UploadFile, File(description="CT scan image file")],
    background_tasks: BackgroundTasks,
) -> PredictionResponse:
    # Validate file type
    if file.content_type not in ["image/png", "image/jpeg", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use PNG or JPEG.",
        )

    start_time = time.perf_counter()
    try:
        # Save to temp file
        suffix = Path(file.filename or "image.png").suffix
        with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Run inference
        service = get_lvo_service()
        prediction = service.predict_from_file(tmp_path)

        # Clean up
        Path(tmp_path).unlink(missing_ok=True)

        # Log ML inference to audit trail (async)
        processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        background_tasks.add_task(
            log_ml_inference,
            model_name="LVO",
            model_version=prediction.model_version,
            confidence=prediction.confidence,
            detail={
                "probability": prediction.probability,
                "detected": prediction.detected,
                "risk_level": prediction.risk_level,
                "processing_time_ms": processing_time_ms,
                "filename": file.filename,
            },
        )

        return PredictionResponse(
            probability=prediction.probability,
            detected=prediction.detected,
            confidence=prediction.confidence,
            risk_level=prediction.risk_level,
            model_version=prediction.model_version,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}") from e


@router.post(
    "/demo",
    response_model=PredictionResponse,
    summary="Demo LVO prediction",
    description="Run a demo LVO prediction on synthetic data (simulate_lvo true/false). No image upload required.",
    response_description="Demo LVO prediction",
)
async def demo_prediction(request: DemoRequest) -> PredictionResponse:
    service = get_lvo_service()
    prediction = service.predict_demo(has_lvo=request.simulate_lvo)

    return PredictionResponse(
        probability=prediction.probability,
        detected=prediction.detected,
        confidence=prediction.confidence,
        risk_level=prediction.risk_level,
        model_version=prediction.model_version,
    )


# -----------------------------------------------------------------
# ICH endpoints (new)
# -----------------------------------------------------------------


@router.post(
    "/ich/predict",
    response_model=ICHPredictionResponse,
    summary="Predict ICH from NIfTI volume",
    description=(
        "Run ICH detection on an uploaded NIfTI CT volume (.nii or .nii.gz). "
        "Returns probability, binary detection, confidence, estimated hemorrhage "
        "volume, risk level, subtype, and clinical severity. "
        "Uses a 3D U-Net encoder inspired by DeepBleed (Sharrock et al., 2020)."
    ),
    response_description="ICH detection results with volume estimation",
)
async def predict_ich(
    file: Annotated[
        UploadFile,
        File(description="NIfTI CT volume file (.nii or .nii.gz)"),
    ],
    background_tasks: BackgroundTasks,
) -> ICHPredictionResponse:
    # Validate file type
    filename = file.filename or "volume.nii.gz"
    if not (filename.endswith(".nii") or filename.endswith(".nii.gz")):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {filename}. Use NIfTI (.nii or .nii.gz).",
        )

    start_time = time.perf_counter()
    try:
        # Save to temp file
        suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
        with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Run inference
        service = get_ich_service()
        prediction = service.predict_from_nifti(tmp_path)

        # Clean up
        Path(tmp_path).unlink(missing_ok=True)

        # Log ML inference to audit trail (async)
        processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        background_tasks.add_task(
            log_ml_inference,
            model_name="ICH",
            model_version=prediction.model_version,
            confidence=prediction.confidence,
            detail={
                "probability": prediction.probability,
                "detected": prediction.detected,
                "volume_ml": prediction.volume_ml,
                "risk_level": prediction.risk_level,
                "subtype": prediction.subtype,
                "clinical_severity": prediction.clinical_severity,
                "processing_time_ms": processing_time_ms,
                "filename": filename,
            },
        )

        return ICHPredictionResponse(
            probability=prediction.probability,
            detected=prediction.detected,
            confidence=prediction.confidence,
            volume_ml=prediction.volume_ml,
            risk_level=prediction.risk_level,
            subtype=prediction.subtype,
            clinical_severity=prediction.clinical_severity,
            model_version=prediction.model_version,
        )

    except ImportError as e:
        raise HTTPException(
            status_code=501,
            detail=f"Missing dependency for NIfTI loading: {str(e)}",
        ) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ICH prediction failed: {str(e)}") from e


@router.post(
    "/ich/demo",
    response_model=ICHPredictionResponse,
    summary="Demo ICH prediction",
    description=(
        "Run a demo ICH prediction on a synthetic CT volume. "
        "No file upload required. Set simulate_hemorrhage=true to "
        "include a simulated basal ganglia hemorrhage."
    ),
    response_description="Demo ICH prediction results",
)
async def ich_demo_prediction(request: ICHDemoRequest) -> ICHPredictionResponse:
    service = get_ich_service()
    prediction = service.predict_demo(has_hemorrhage=request.simulate_hemorrhage)

    return ICHPredictionResponse(
        probability=prediction.probability,
        detected=prediction.detected,
        confidence=prediction.confidence,
        volume_ml=prediction.volume_ml,
        risk_level=prediction.risk_level,
        subtype=prediction.subtype,
        clinical_severity=prediction.clinical_severity,
        model_version=prediction.model_version,
    )


# -----------------------------------------------------------------
# Combined status endpoint
# -----------------------------------------------------------------


@router.get(
    "/status",
    summary="ML services status",
    description="Return status of all ML inference services (LVO and ICH).",
)
async def ml_status() -> dict:
    lvo = get_lvo_service()
    ich = get_ich_service()
    return {
        "lvo": {
            "ready": lvo.is_ready(),
            "model_type": lvo.model_type,
            "model_version": lvo.model_version,
            "device": lvo.device,
            "threshold": lvo.threshold,
        },
        "ich": {
            "ready": ich.is_ready(),
            "model_version": ich.model_version,
            "device": ich.device,
            "threshold": ich.threshold,
            "weights_loaded": ich._weights_loaded,
            "multi_window": ich.use_multi_window,
        },
    }
