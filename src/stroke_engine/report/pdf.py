"""
PDF report generation for stroke decision support.

Produces a one-page summary of case and decision for documentation.
Uses ReportLab for PDF generation.
"""

from datetime import datetime
from io import BytesIO

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from stroke_engine.core.models import (
    DecisionResult,
    StrokeCase,
    TreatmentRecommendation,
)


def _recommendation_label(rec: TreatmentRecommendation) -> str:
    """Human-readable recommendation label."""
    labels = {
        TreatmentRecommendation.TPA_ONLY: "IV tPA",
        TreatmentRecommendation.EVT_ONLY: "Endovascular Thrombectomy",
        TreatmentRecommendation.BRIDGING: "Bridging Therapy (tPA + EVT)",
        TreatmentRecommendation.CONSERVATIVE: "Conservative Management",
        TreatmentRecommendation.DEFER: "Defer to Clinician",
    }
    return labels.get(rec, rec.value)


def _format_dt(dt: datetime | None) -> str:
    """Format datetime for display."""
    if dt is None:
        return "—"
    return dt.strftime("%Y-%m-%d %H:%M")


def generate_decision_pdf(case: StrokeCase, decision: DecisionResult) -> bytes:
    """
    Generate a PDF report for a stroke case and its decision.

    Args:
        case: The stroke case.
        decision: The decision result.

    Returns:
        PDF file as bytes.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("Stroke Decision Support — Report", styles["Title"]))
    story.append(Spacer(1, 0.2 * inch))

    # Case and decision identifiers
    story.append(Paragraph(f"Case ID: {case.case_id}", styles["Normal"]))
    story.append(Paragraph(f"Decision ID: {decision.decision_id}", styles["Normal"]))
    story.append(Paragraph(f"Generated: {_format_dt(decision.timestamp)}", styles["Normal"]))
    story.append(Spacer(1, 0.25 * inch))

    # Case summary
    story.append(Paragraph("Case Summary", styles["Heading2"]))
    case_data = [
        ["NIHSS", str(case.nihss) if case.nihss is not None else "—"],
        ["ASPECTS", str(case.aspects) if case.aspects is not None else "—"],
        ["SBP (mmHg)", str(case.sbp_mmhg) if case.sbp_mmhg is not None else "—"],
        ["DBP (mmHg)", str(case.dbp_mmhg) if case.dbp_mmhg is not None else "—"],
        ["Symptom onset", _format_dt(case.symptom_onset)],
        ["Last known well", _format_dt(case.last_known_well)],
        ["Center type", case.center_type.value],
        [
            "LVO detected",
            "Yes" if case.lvo_detected else "No" if case.lvo_detected is False else "—",
        ],
        [
            "ICH detected",
            "Yes" if case.ich_detected else "No" if case.ich_detected is False else "—",
        ],
    ]
    t_case = Table(case_data, colWidths=[1.5 * inch, 3 * inch])
    t_case.setStyle(
        TableStyle([("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 9)])
    )
    story.append(t_case)
    story.append(Spacer(1, 0.25 * inch))

    # Recommendation
    story.append(Paragraph("Recommendation", styles["Heading2"]))
    story.append(
        Paragraph(
            f"<b>{_recommendation_label(decision.recommendation)}</b> — "
            f"Confidence: {decision.confidence * 100:.0f}%",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 0.15 * inch))

    # Eligibility summary
    tpa_elig = (
        "Eligible"
        if decision.tpa_eligibility and decision.tpa_eligibility.eligible
        else "Not eligible"
    )
    evt_elig = (
        "Eligible"
        if decision.evt_eligibility and decision.evt_eligibility.eligible
        else "Not eligible"
    )
    story.append(Paragraph(f"tPA: {tpa_elig} | EVT: {evt_elig}", styles["Normal"]))
    story.append(Spacer(1, 0.25 * inch))

    # Clinical steps
    if decision.clinical_steps:
        story.append(Paragraph("Clinical Steps", styles["Heading2"]))
        for step in decision.clinical_steps[:10]:  # Limit to 10 steps
            story.append(
                Paragraph(
                    f"{step.step_number}. <b>{step.name}</b>: {step.description}",
                    styles["Normal"],
                )
            )
        if len(decision.clinical_steps) > 10:
            story.append(
                Paragraph(
                    f"... and {len(decision.clinical_steps) - 10} more steps", styles["Normal"]
                )
            )
        story.append(Spacer(1, 0.2 * inch))

    # Warnings
    if decision.warnings:
        story.append(Paragraph("Warnings", styles["Heading2"]))
        for w in decision.warnings:
            story.append(Paragraph(f"• {w}", styles["Normal"]))
        story.append(Spacer(1, 0.2 * inch))

    # Missing data
    if decision.missing_data:
        story.append(Paragraph("Missing Data", styles["Heading2"]))
        for m in decision.missing_data:
            story.append(Paragraph(f"• {m}", styles["Normal"]))
        story.append(Spacer(1, 0.2 * inch))

    # Disclaimer
    story.append(Spacer(1, 0.2 * inch))
    story.append(
        Paragraph(
            "This report is for research and educational purposes only. "
            "It is not FDA-cleared and must not be used for clinical decision-making "
            "without appropriate regulatory approval and validation.",
            styles["Normal"],
        )
    )

    doc.build(story)
    return buffer.getvalue()
