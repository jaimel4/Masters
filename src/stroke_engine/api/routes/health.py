"""Health check endpoints."""

from datetime import datetime

from fastapi import APIRouter

from stroke_engine.core.config import get_settings

router = APIRouter()


def _check_ml_ready() -> bool:
    """Verify ML inference service can be used (for readiness)."""
    try:
        from stroke_engine.ml.inference import get_inference_service

        get_inference_service()
        return True
    except Exception:
        return False


@router.get(
    "/health",
    summary="Liveness check",
    description="Returns app status, version, and timestamp. Use for liveness probes.",
)
async def health_check() -> dict:
    settings = get_settings()
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": settings.app_version,
        "environment": settings.environment,
    }


@router.get(
    "/health/ready",
    summary="Readiness check",
    description="Checks database and optional ML service. Returns ready=true when database is reachable; ML is optional for core decision support.",
)
async def readiness_check() -> dict:
    from stroke_engine.db.session import check_db_connectivity

    db_ok = check_db_connectivity()
    ml_ok = _check_ml_ready()

    checks = {
        "database": db_ok,
        "ml_model": ml_ok,
    }

    # Ready if database is up (ML optional for core decision support)
    all_ready = db_ok

    return {
        "ready": all_ready,
        "checks": checks,
        "timestamp": datetime.now().isoformat(),
    }
