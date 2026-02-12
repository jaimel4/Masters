"""
Construction helpers for synthetic stroke cases.

Provides deterministic builders that handle timing math and construct valid
Pydantic models. All timing uses ``time_ago()`` so onset/arrival/imaging
are always relative to *now* — same cases every run.

For research/education only. NOT for clinical use.
"""

from datetime import datetime, timedelta

from stroke_engine.core.models import (
    CenterType,
    FASTAssessment,
    LAMSAssessment,
    RACEAssessment,
    StrokeCase,
    TriageCase,
)

# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------


def time_ago(hours: float = 0, minutes: float = 0) -> datetime:
    """Return ``datetime.now() - timedelta(hours, minutes)``.

    Every synthetic case should use this for onset / arrival / imaging times
    so that time-since-onset is always deterministic and in the past.
    """
    return datetime.now() - timedelta(hours=hours, minutes=minutes)


# ---------------------------------------------------------------------------
# StrokeCase builder
# ---------------------------------------------------------------------------

_STROKE_DEFAULTS: dict = {
    "age": 65,
    "nihss": 10,
    "aspects": 8,
    "sbp_mmhg": 160,
    "dbp_mmhg": 90,
    "glucose_mmol": 7.0,
    "inr": 1.0,
    "platelet_count": 250,
    "weight_kg": 75,
    "center_type": CenterType.PRIMARY,
    "lvo_probability": 0.8,
    "lvo_detected": True,
    "ich_detected": False,
    "on_anticoagulation": False,
    "cta_available": True,
}


def stroke_case(**overrides) -> StrokeCase:
    """Build a :class:`StrokeCase` with sensible clinical defaults.

    Any keyword argument accepted by ``StrokeCase`` can be passed as an
    override. Onset defaults to 2 h ago, arrival 30 min ago.
    """
    defaults = dict(_STROKE_DEFAULTS)
    # Set timing defaults only if caller did not specify them
    if "symptom_onset" not in overrides and "onset_unknown" not in overrides:
        defaults["symptom_onset"] = time_ago(hours=2)
    if "arrival_time" not in overrides:
        defaults["arrival_time"] = time_ago(minutes=30)
    defaults.update(overrides)
    return StrokeCase(**defaults)


# ---------------------------------------------------------------------------
# TriageCase builder
# ---------------------------------------------------------------------------

_TRIAGE_DEFAULTS: dict = {
    "age": 68,
    "sex": "male",
    "sbp_mmhg": 165,
    "dbp_mmhg": 95,
    "heart_rate": 82,
    "on_blood_thinners": False,
}


def triage_case(**overrides) -> TriageCase:
    """Build a :class:`TriageCase` with sensible prehospital defaults.

    Onset defaults to 1 h ago if not supplied.
    """
    defaults = dict(_TRIAGE_DEFAULTS)
    if "symptom_onset" not in overrides and "onset_unknown" not in overrides:
        defaults["symptom_onset"] = time_ago(hours=1)
    defaults.update(overrides)
    return TriageCase(**defaults)


# ---------------------------------------------------------------------------
# Scale shorthand constructors
# ---------------------------------------------------------------------------


def race_scores(
    fp: int = 0,
    am: int = 0,
    lm: int = 0,
    gd: int = 0,
    aa: int = 0,
) -> RACEAssessment:
    """Shorthand constructor for :class:`RACEAssessment`.

    Parameters correspond to: facial_palsy, arm_motor, leg_motor,
    gaze_deviation, aphasia_agnosia.
    """
    return RACEAssessment(
        facial_palsy=fp,
        arm_motor=am,
        leg_motor=lm,
        gaze_deviation=gd,
        aphasia_agnosia=aa,
    )


def lams_scores(
    fd: int = 0,
    ad: int = 0,
    gs: int = 0,
) -> LAMSAssessment:
    """Shorthand constructor for :class:`LAMSAssessment`.

    Parameters correspond to: facial_droop, arm_drift, grip_strength.
    """
    return LAMSAssessment(
        facial_droop=fd,
        arm_drift=ad,
        grip_strength=gs,
    )


def fast_assessment(
    face: bool | None = None,
    arm: bool | None = None,
    speech: bool | None = None,
) -> FASTAssessment:
    """Shorthand constructor for :class:`FASTAssessment`."""
    return FASTAssessment(
        face_droop=face,
        arm_weakness=arm,
        speech_difficulty=speech,
    )
