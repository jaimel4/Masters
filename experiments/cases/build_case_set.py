"""
Build a synthetic case set for ablation and validation experiments.

Cases cover: tPA eligible, EVT only, conservative, DOAC, wake-up/unknown onset.
No real patient data; for research/education only.
"""

from datetime import datetime, timedelta

from stroke_engine.core.models import CenterType, StrokeCase


def build_case_set() -> list[StrokeCase]:
    """Return a list of stroke cases with varied eligibility and features."""
    now = datetime.now()
    cases: list[StrokeCase] = []

    # 1. Base: tPA + EVT eligible (likely bridging)
    cases.append(
        StrokeCase(
            symptom_onset=now - timedelta(hours=2),
            arrival_time=now - timedelta(minutes=30),
            nihss=12,
            aspects=8,
            sbp_mmhg=160,
            dbp_mmhg=90,
            glucose_mmol=7.0,
            inr=1.0,
            platelet_count=250,
            age=68,
            weight_kg=75,
            center_type=CenterType.PRIMARY,
            lvo_probability=0.8,
            lvo_detected=True,
            ich_detected=False,
            on_anticoagulation=False,
        )
    )

    # 2. Late presentation: EVT only (past tPA window)
    cases.append(
        StrokeCase(
            symptom_onset=now - timedelta(hours=5),
            arrival_time=now - timedelta(minutes=20),
            nihss=14,
            aspects=7,
            sbp_mmhg=150,
            dbp_mmhg=85,
            glucose_mmol=6.0,
            inr=1.0,
            platelet_count=220,
            age=62,
            weight_kg=80,
            center_type=CenterType.THROMBECTOMY_CAPABLE,
            lvo_probability=0.9,
            lvo_detected=True,
            ich_detected=False,
            on_anticoagulation=False,
        )
    )

    # 3. High BP: tPA ineligible until controlled
    cases.append(
        StrokeCase(
            symptom_onset=now - timedelta(hours=1),
            arrival_time=now - timedelta(minutes=45),
            nihss=10,
            aspects=9,
            sbp_mmhg=195,
            dbp_mmhg=105,
            glucose_mmol=7.5,
            inr=1.0,
            platelet_count=200,
            age=72,
            weight_kg=70,
            center_type=CenterType.PRIMARY,
            lvo_probability=0.6,
            lvo_detected=True,
            ich_detected=False,
            on_anticoagulation=False,
        )
    )

    # 4. Hemorrhage: conservative
    cases.append(
        StrokeCase(
            symptom_onset=now - timedelta(hours=2),
            arrival_time=now - timedelta(minutes=30),
            nihss=8,
            aspects=8,
            sbp_mmhg=170,
            dbp_mmhg=95,
            glucose_mmol=6.5,
            inr=1.0,
            platelet_count=240,
            age=65,
            weight_kg=75,
            center_type=CenterType.PRIMARY,
            lvo_probability=0.3,
            lvo_detected=False,
            ich_detected=True,
            on_anticoagulation=False,
        )
    )

    # 5. On DOAC (apixaban), recent dose: tPA typically contraindicated
    cases.append(
        StrokeCase(
            symptom_onset=now - timedelta(hours=2),
            arrival_time=now - timedelta(minutes=30),
            nihss=11,
            aspects=8,
            sbp_mmhg=155,
            dbp_mmhg=88,
            glucose_mmol=6.8,
            inr=1.2,
            platelet_count=230,
            age=70,
            weight_kg=78,
            center_type=CenterType.PRIMARY,
            lvo_probability=0.7,
            lvo_detected=True,
            ich_detected=False,
            on_anticoagulation=True,
            anticoagulant_type="apixaban",
            last_anticoagulant_dose_hours=12,
        )
    )

    # 6. Wake-up stroke: tPA contraindicated; EVT may apply with perfusion
    cases.append(
        StrokeCase(
            symptom_onset=now - timedelta(hours=8),
            arrival_time=now - timedelta(minutes=60),
            nihss=13,
            aspects=7,
            sbp_mmhg=165,
            dbp_mmhg=92,
            glucose_mmol=7.0,
            inr=1.0,
            platelet_count=250,
            age=68,
            weight_kg=75,
            center_type=CenterType.THROMBECTOMY_CAPABLE,
            lvo_probability=0.85,
            lvo_detected=True,
            ich_detected=False,
            on_anticoagulation=False,
            onset_unknown=True,
            wake_up_stroke=True,
            favorable_perfusion_imaging=True,
        )
    )

    # 7. Minimal data: many missing; tests uncertainty
    cases.append(
        StrokeCase(
            center_type=CenterType.PRIMARY,
            nihss=9,
            aspects=7,
            lvo_probability=0.5,
            ich_detected=False,
        )
    )

    # 8. Early present, low NIHSS: tPA eligible, EVT borderline
    cases.append(
        StrokeCase(
            symptom_onset=now - timedelta(minutes=90),
            arrival_time=now - timedelta(minutes=30),
            nihss=6,
            aspects=9,
            sbp_mmhg=140,
            dbp_mmhg=80,
            glucose_mmol=5.5,
            inr=1.0,
            platelet_count=260,
            age=58,
            weight_kg=82,
            center_type=CenterType.PRIMARY,
            lvo_probability=0.55,
            lvo_detected=True,
            ich_detected=False,
            on_anticoagulation=False,
        )
    )

    return cases
