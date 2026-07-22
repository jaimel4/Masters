"""
Generate the server-side (Python) TriageEngine baseline for the offline
capability simulation.

Reads `cases.json` and evaluates each case directly through
`stroke_engine.decision.triage.TriageEngine` (the exact engine the FastAPI
backend uses at /api/v1/triage/evaluate). Writes `python_baseline.json`
containing the fields needed for parity comparison against the client-side
(JavaScript) engine in `run_offline_simulation.mjs`.

Usage:
    source .venv/bin/activate
    python tests/e2e/offline_simulation/generate_python_baseline.py
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from stroke_engine.core.models import FASTAssessment, LAMSAssessment, RACEAssessment, TriageCase
from stroke_engine.decision.triage import TriageEngine

HERE = Path(__file__).parent


def _build_case(raw: dict) -> TriageCase:
    """Convert a raw JSON test-case dict into a TriageCase domain model."""
    onset = None
    if "onset_minutes_ago" in raw:
        onset = datetime.now() - timedelta(minutes=raw["onset_minutes_ago"])

    return TriageCase(
        age=raw.get("age"),
        sex=raw.get("sex", "unknown"),
        symptom_onset=onset,
        onset_unknown=raw.get("onset_unknown", False),
        race=RACEAssessment(**raw["race"]) if "race" in raw else None,
        lams=LAMSAssessment(**raw["lams"]) if "lams" in raw else None,
        fast=FASTAssessment(**raw["fast"]) if "fast" in raw else None,
        sbp_mmhg=raw.get("sbp_mmhg"),
        dbp_mmhg=raw.get("dbp_mmhg"),
        on_blood_thinners=raw.get("on_blood_thinners"),
        estimated_transfer_minutes=raw.get("estimated_transfer_minutes"),
    )


def main() -> None:
    cases = json.loads((HERE / "cases.json").read_text())["cases"]
    engine = TriageEngine()

    baseline = []
    for raw in cases:
        case = _build_case(raw)
        result = engine.evaluate(case)
        baseline.append(
            {
                "id": raw["id"],
                "stroke_suspected": result.stroke_suspected,
                "lvo_suspected": result.lvo_suspected,
                "lvo_probability": result.lvo_probability,
                "urgency": result.urgency.value,
                "recommended_destination": result.recommended_destination,
                "transfer_recommended": result.transfer_recommended,
                "scale_used": result.scale_used,
                "scale_score": result.scale_score,
                "scale_cutoff": result.scale_cutoff,
                "within_treatment_window": result.within_treatment_window,
                "time_since_onset_minutes": result.time_since_onset_minutes,
                "confidence": result.confidence,
                "confidence_level": result.confidence_level,
                "thrombolytic_recommendation": result.thrombolytic_recommendation,
            }
        )

    out_path = HERE / "python_baseline.json"
    out_path.write_text(json.dumps(baseline, indent=2))
    print(f"Wrote {len(baseline)} baseline results to {out_path}")


if __name__ == "__main__":
    main()
