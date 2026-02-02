"""Health check endpoints."""

from datetime import datetime

from fastapi import APIRouter

from stroke_engine.core.config import get_settings

router = APIRouter()


@router.get("/health")
async def health_check() -> dict:
    """Basic health check endpoint."""
    settings = get_settings()
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": settings.app_version,
        "environment": settings.environment,
    }


@router.get("/health/ready")
async def readiness_check() -> dict:
    """
    Readiness check for Kubernetes/load balancers.
    
    Checks that all dependencies are available.
    """
    checks = {
        "database": True,  # TODO: Implement actual check
        "ml_model": True,  # TODO: Implement actual check
    }
    
    all_ready = all(checks.values())
    
    return {
        "ready": all_ready,
        "checks": checks,
        "timestamp": datetime.now().isoformat(),
    }
