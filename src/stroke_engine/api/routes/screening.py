"""Stroke risk screening API routes.

Provides endpoints for individual clinical scores and comprehensive
risk screening:
  - POST /cha2ds2-vasc   → CHA₂DS₂-VASc score
  - POST /abcd2          → ABCD² score
  - POST /esrs           → ESRS score
  - POST /comprehensive  → All applicable scores + ML prediction
"""

from fastapi import APIRouter, Depends

from stroke_engine.api.dependencies import get_current_user
from stroke_engine.core.models import (
    ABCD2Result,
    CHA2DS2VAScResult,
    ESRSResult,
    ScreeningCase,
    ScreeningResult,
)
from stroke_engine.decision.screening import ScreeningEngine

router = APIRouter(dependencies=[Depends(get_current_user)])

# Singleton engine instance (stateless, safe to share)
_engine = ScreeningEngine()


@router.post(
    "/cha2ds2-vasc",
    response_model=CHA2DS2VAScResult,
    summary="CHA₂DS₂-VASc score",
    description=(
        "Calculate CHA₂DS₂-VASc score for AF-related stroke risk. "
        "Returns score (0-9), annual stroke risk percentage, and "
        "anticoagulation recommendation per AHA/ACC/HRS 2019 guidelines."
    ),
)
async def calculate_cha2ds2_vasc(case: ScreeningCase) -> CHA2DS2VAScResult:
    """Calculate CHA₂DS₂-VASc score."""
    return _engine.calculate_cha2ds2_vasc(case)


@router.post(
    "/abcd2",
    response_model=ABCD2Result,
    summary="ABCD² score",
    description=(
        "Calculate ABCD² score for TIA-to-stroke risk stratification. "
        "Returns score (0-7), risk level, 2-day stroke risk, and urgency."
    ),
)
async def calculate_abcd2(case: ScreeningCase) -> ABCD2Result:
    """Calculate ABCD² score."""
    return _engine.calculate_abcd2(case)


@router.post(
    "/esrs",
    response_model=ESRSResult,
    summary="ESRS score",
    description=(
        "Calculate Essen Stroke Risk Score for recurrence prediction. "
        "Returns score (0-9) and risk level (low/high)."
    ),
)
async def calculate_esrs(case: ScreeningCase) -> ESRSResult:
    """Calculate Essen Stroke Risk Score."""
    return _engine.calculate_esrs(case)


@router.post(
    "/comprehensive",
    response_model=ScreeningResult,
    summary="Comprehensive screening",
    description=(
        "Run all applicable screening scores based on patient presentation. "
        "Always computes ESRS, Framingham, and INTERSTROKE count. "
        "Adds CHA₂DS₂-VASc if AF present, ABCD² if TIA presentation. "
        "Includes ML stroke risk prediction if model is available."
    ),
)
async def comprehensive_screening(case: ScreeningCase) -> ScreeningResult:
    """Run comprehensive stroke risk screening."""
    return _engine.evaluate(case)
