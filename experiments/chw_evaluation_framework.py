"""
CHW Screening Evaluation Framework — FUTURE WORK.

This module defines the evaluation protocol for the CHW stroke screening tool.
It is NOT executed in the current thesis — all components are designed and
documented for a future pilot study.

Sections:
  1. Usability evaluation (SUS survey, task completion, error rate)
  2. Pilot study design (1-2 PHC clinics, 4-6 weeks)
  3. Cost model (device provisioning, data, CHW time)
  4. DHIS2 integration plan
  5. Training materials outline

References:
  - Brooke 1996: System Usability Scale (SUS)
  - Lewis 2018: SUS interpretation benchmarks
  - Bangor 2009: SUS adjective ratings
  - WHO 2018: mHealth evidence review
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# ============================================================================
# 1. Usability Evaluation Protocol
# ============================================================================


class SUSQuestion(Enum):
    """Standard System Usability Scale (SUS) questions (Brooke 1996).

    10 items, alternating positive/negative, 5-point Likert scale.
    Score range: 0-100. Benchmark: >68 = above average (Bangor 2009).
    """

    Q1 = "I think that I would like to use this system frequently"
    Q2 = "I found the system unnecessarily complex"
    Q3 = "I thought the system was easy to use"
    Q4 = "I think that I would need the support of a technical person to use this system"
    Q5 = "I found the various functions in this system were well integrated"
    Q6 = "I thought there was too much inconsistency in this system"
    Q7 = "I would imagine that most people would learn to use this system very quickly"
    Q8 = "I found the system very cumbersome to use"
    Q9 = "I felt very confident using the system"
    Q10 = "I needed to learn a lot of things before I could get going with this system"


@dataclass
class UsabilityEvalProtocol:
    """Usability evaluation protocol for CHW screening tool.

    Designed for 5-8 CHWs at partner PHC facilities.
    Each CHW completes 3 simulated screenings + SUS survey.
    """

    n_participants: int = 8
    n_simulated_cases: int = 3  # per CHW
    languages_tested: list[str] = field(default_factory=lambda: ["en", "zu", "xh"])

    # Primary outcomes
    task_completion_rate_target: float = 0.90  # 90% complete without help
    mean_task_time_target_seconds: float = 300  # 5 min per screening
    sus_score_target: float = 68.0  # Above average (Bangor 2009)

    # Secondary outcomes
    error_rate_categories: list[str] = field(
        default_factory=lambda: [
            "FAST assessment errors (wrong component selected)",
            "Vital signs entry errors (out of range)",
            "Consent workflow skipped/confused",
            "Language switching issues",
            "Referral tier misunderstood",
        ]
    )

    # Simulated case scenarios
    test_scenarios: list[str] = field(
        default_factory=lambda: [
            "Scenario A: FAST+ patient, onset 2h ago, normal BP — expect IMMEDIATE",
            "Scenario B: FAST-, BP 190/110, no prior episodes — expect URGENT",
            "Scenario C: FAST-, prior TIA episodes, normal vitals — expect ROUTINE",
        ]
    )

    # Data collection
    think_aloud_protocol: bool = True  # CHWs narrate while using
    screen_recording: bool = True  # For post-hoc analysis
    post_task_interview_minutes: int = 15


# ============================================================================
# 2. Pilot Study Design
# ============================================================================


@dataclass
class PilotStudyDesign:
    """CHW screening pilot study design.

    Pre-post observational study at 1-2 primary healthcare clinics
    in a South African health district. NOT an RCT — designed as
    feasibility study to inform a future cluster-RCT.

    Ethical requirements: HREC approval, informed consent (CHW + patient),
    POPIA-compliant data handling.
    """

    # Setting
    n_clinics: int = 2
    province: str = "Western Cape"  # or Gauteng — depends on supervisor network
    duration_weeks: int = 6
    n_chws_per_clinic: int = 3

    # Primary outcome
    primary_outcome: str = (
        "Proportion of confirmed stroke patients presenting to facility "
        "within 4.5 hours of symptom onset (pre vs post CHW screening)"
    )

    # Secondary outcomes
    secondary_outcomes: list[str] = field(
        default_factory=lambda: [
            "Number of community screenings completed per CHW per week",
            "Referral appropriateness: % of IMMEDIATE referrals confirmed as stroke",
            "False positive rate: % of referrals that were non-stroke",
            "Time from CHW screening to facility presentation",
            "CHW confidence (self-reported, Likert scale)",
            "App usability (SUS score at 2 and 6 weeks)",
        ]
    )

    # Sample size justification
    sample_size_note: str = (
        "Feasibility study — not powered for efficacy. Target 50 screenings "
        "per clinic (100 total) over 6 weeks. Power calculation for future "
        "cluster-RCT: detecting 15% increase in <4.5h presentation with "
        "alpha=0.05, power=0.80 requires ~12 clusters per arm (ICC=0.05)."
    )

    # Inclusion criteria
    inclusion: list[str] = field(
        default_factory=lambda: [
            "CHWs: employed in WBOT, >6 months experience, smartphone access",
            "Patients: adults >=18 years, community-dwelling, consent given",
        ]
    )

    # Exclusion criteria
    exclusion: list[str] = field(
        default_factory=lambda: [
            "CHWs: <6 months in role, no smartphone",
            "Patients: already known stroke diagnosis, under 18, unable to consent",
        ]
    )

    # Ethics
    ethics_requirements: list[str] = field(
        default_factory=lambda: [
            "Stellenbosch University HREC approval",
            "Western Cape DoH research permission",
            "Individual informed consent (CHW participants)",
            "Patient verbal consent (captured in app)",
            "POPIA compliance: data minimisation, local storage, encrypted sync",
        ]
    )


# ============================================================================
# 3. Cost Model
# ============================================================================


@dataclass
class CostModel:
    """Cost model for CHW screening deployment.

    All costs in South African Rand (ZAR), 2025 estimates.
    """

    # Device provisioning
    device_cost_zar: float = 2500.0  # Budget Android smartphone
    n_devices: int = 6  # 3 CHWs × 2 clinics
    protective_case_zar: float = 150.0

    # Connectivity
    monthly_data_bundle_zar: float = 99.0  # 1GB prepaid
    n_months: int = 2  # Pilot duration

    # CHW time
    minutes_per_screening: float = 5.0
    screenings_per_week: int = 8
    chw_hourly_rate_zar: float = 45.0  # DoH stipend rate

    # Training
    training_days: int = 1
    training_venue_zar: float = 0.0  # At clinic
    training_materials_zar: float = 500.0  # Printed guides
    refreshment_zar: float = 300.0

    # Supervision
    supervisor_visits: int = 3  # Over pilot
    supervisor_transport_zar: float = 500.0  # Per visit

    @property
    def total_device_cost(self) -> float:
        return self.n_devices * (self.device_cost_zar + self.protective_case_zar)

    @property
    def total_connectivity_cost(self) -> float:
        return self.n_devices * self.monthly_data_bundle_zar * self.n_months

    @property
    def total_chw_time_cost(self) -> float:
        weekly = self.screenings_per_week * self.minutes_per_screening / 60
        return self.n_devices * weekly * self.chw_hourly_rate_zar * (self.n_months * 4)

    @property
    def total_training_cost(self) -> float:
        return self.training_materials_zar + self.refreshment_zar

    @property
    def total_supervision_cost(self) -> float:
        return self.supervisor_visits * self.supervisor_transport_zar

    @property
    def total_pilot_cost(self) -> float:
        return (
            self.total_device_cost
            + self.total_connectivity_cost
            + self.total_chw_time_cost
            + self.total_training_cost
            + self.total_supervision_cost
        )

    @property
    def cost_per_screening(self) -> float:
        total_screenings = self.n_devices * self.screenings_per_week * self.n_months * 4
        if total_screenings == 0:
            return 0.0
        return self.total_pilot_cost / total_screenings


# ============================================================================
# 4. DHIS2 Integration Plan
# ============================================================================


@dataclass
class DHIS2IntegrationPlan:
    """Plan for integrating CHW screening data with SA's DHIS2.

    DHIS2 is South Africa's national health information system.
    Integration would allow aggregated screening data to flow into
    district health dashboards.

    Status: FUTURE WORK — requires DoH data governance approval.
    """

    integration_approach: str = "REST API push to DHIS2 tracker program"
    data_elements: list[str] = field(
        default_factory=lambda: [
            "Screening date",
            "Patient age band (not exact age — POPIA)",
            "Patient sex",
            "FAST result (positive/negative)",
            "Referral tier",
            "Facility referred to",
            "Time from screening to facility arrival (if known)",
        ]
    )
    frequency: str = "Daily batch upload via background sync"
    prerequisites: list[str] = field(
        default_factory=lambda: [
            "DHIS2 tracker program configuration (DoH IT team)",
            "Data sharing agreement between research team and district",
            "POPIA impact assessment for health data transfer",
            "CHW data entry training module",
        ]
    )


# ============================================================================
# 5. Training Materials Outline
# ============================================================================


@dataclass
class TrainingMaterialsOutline:
    """Outline for CHW training programme on stroke screening app.

    1-day training session covering FAST recognition, BP measurement,
    app navigation, and referral protocol. Designed for CHWs with
    secondary school education and basic smartphone literacy.
    """

    duration_hours: float = 6.0
    modules: list[str] = field(
        default_factory=lambda: [
            "Module 1: What is a stroke? (30 min) — signs, urgency, 'time is brain'",
            "Module 2: FAST assessment (60 min) — demonstration, practice with role-play",
            "Module 3: Blood pressure measurement (45 min) — technique, recording, crisis recognition",
            "Module 4: App navigation (45 min) — PIN login, language selection, step-by-step screening",
            "Module 5: Referral protocol (30 min) — when to call ambulance, when to book clinic",
            "Module 6: Consent and data protection (30 min) — verbal consent, POPIA basics",
            "Module 7: Practice scenarios (60 min) — 3 simulated cases with feedback",
            "Module 8: Q&A and certification (30 min)",
        ]
    )
    assessment: str = (
        "Competency assessment: CHW must correctly triage 2/3 simulated "
        "cases and achieve >80% on 10-question knowledge quiz"
    )
    refresher: str = "Monthly 30-min refresher sessions via WhatsApp video call"
    materials_format: list[str] = field(
        default_factory=lambda: [
            "Printed quick-reference card (A5, laminated)",
            "App user guide (in-app, accessible offline)",
            "Video demonstrations (3 min each, downloadable)",
            "WhatsApp group for peer support and queries",
        ]
    )
