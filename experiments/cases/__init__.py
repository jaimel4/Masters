"""Case sets for experiments (ablations, sensitivity, validation).

- ``build_case_set``: Original 8 hand-crafted cases (Phase 2).
- ``build_decision_case_set``: ~120 synthetic decision engine cases (Phase 3).
- ``build_triage_case_set``: ~60 synthetic triage engine cases (Phase 3).
- ``build_transfer_case_set``: ~25 synthetic transfer engine cases (Phase 3).
"""

from experiments.cases.build_case_set import build_case_set
from experiments.cases.scenarios.decision_cases import build_decision_case_set
from experiments.cases.scenarios.transfer_cases import build_transfer_case_set
from experiments.cases.scenarios.triage_cases import build_triage_case_set

__all__ = [
    "build_case_set",
    "build_decision_case_set",
    "build_triage_case_set",
    "build_transfer_case_set",
]
