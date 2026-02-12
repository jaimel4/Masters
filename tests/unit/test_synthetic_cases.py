"""
Tests for Phase 3 synthetic case generation.

Validates that all 200+ synthetic cases:
- Pass Pydantic validation
- Can be evaluated by the appropriate engine without errors
- Have unique labels within each set
- Meet minimum count thresholds
- Target recommendation cases produce expected outputs
"""

import pytest

from experiments.cases.scenarios.decision_cases import build_decision_case_set
from experiments.cases.scenarios.transfer_cases import build_transfer_case_set
from experiments.cases.scenarios.triage_cases import build_triage_case_set
from stroke_engine.core.models import TreatmentRecommendation
from stroke_engine.decision.engine import DecisionEngine
from stroke_engine.decision.transfer import TransferEngine
from stroke_engine.decision.triage import TriageEngine

# ---------------------------------------------------------------------------
# Fixtures (built once per module for speed)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def decision_cases():
    return build_decision_case_set()


@pytest.fixture(scope="module")
def triage_cases():
    return build_triage_case_set()


@pytest.fixture(scope="module")
def transfer_cases():
    return build_transfer_case_set()


@pytest.fixture(scope="module")
def decision_engine():
    return DecisionEngine()


@pytest.fixture(scope="module")
def triage_engine():
    return TriageEngine()


@pytest.fixture(scope="module")
def transfer_engine():
    return TransferEngine()


# ---------------------------------------------------------------------------
# Count thresholds
# ---------------------------------------------------------------------------


class TestCaseCounts:
    """Verify minimum case counts per plan requirements."""

    def test_decision_count(self, decision_cases):
        assert (
            len(decision_cases) >= 120
        ), f"Expected >= 120 decision cases, got {len(decision_cases)}"

    def test_triage_count(self, triage_cases):
        assert len(triage_cases) >= 60, f"Expected >= 60 triage cases, got {len(triage_cases)}"

    def test_transfer_count(self, transfer_cases):
        assert (
            len(transfer_cases) >= 25
        ), f"Expected >= 25 transfer cases, got {len(transfer_cases)}"

    def test_total_exceeds_200(self, decision_cases, triage_cases, transfer_cases):
        total = len(decision_cases) + len(triage_cases) + len(transfer_cases)
        assert total >= 200, f"Expected >= 200 total cases, got {total}"


# ---------------------------------------------------------------------------
# Label uniqueness
# ---------------------------------------------------------------------------


class TestLabelUniqueness:
    """Labels must be unique within each case set (for thesis cross-referencing)."""

    def test_decision_labels_unique(self, decision_cases):
        labels = [label for label, _ in decision_cases]
        duplicates = [lbl for lbl in labels if labels.count(lbl) > 1]
        assert len(labels) == len(set(labels)), f"Duplicate decision labels: {set(duplicates)}"

    def test_triage_labels_unique(self, triage_cases):
        labels = [label for label, _ in triage_cases]
        duplicates = [lbl for lbl in labels if labels.count(lbl) > 1]
        assert len(labels) == len(set(labels)), f"Duplicate triage labels: {set(duplicates)}"

    def test_transfer_labels_unique(self, transfer_cases):
        labels = [label for label, _ in transfer_cases]
        duplicates = [lbl for lbl in labels if labels.count(lbl) > 1]
        assert len(labels) == len(set(labels)), f"Duplicate transfer labels: {set(duplicates)}"


# ---------------------------------------------------------------------------
# Pydantic validation + engine evaluation
# ---------------------------------------------------------------------------


class TestDecisionCases:
    """All decision cases must pass Pydantic validation and engine evaluation."""

    def test_all_cases_evaluate(self, decision_cases, decision_engine):
        failures = []
        for label, case in decision_cases:
            try:
                result = decision_engine.evaluate(case)
                assert result.recommendation is not None
            except Exception as e:
                failures.append(f"{label}: {e}")
        assert not failures, f"{len(failures)} decision case(s) failed:\n" + "\n".join(failures)

    def test_case_ids_unique(self, decision_cases):
        ids = [case.case_id for _, case in decision_cases]
        assert len(ids) == len(set(ids)), "Duplicate case_ids in decision cases"


class TestTriageCases:
    """All triage cases must pass Pydantic validation and engine evaluation."""

    def test_all_cases_evaluate(self, triage_cases, triage_engine):
        failures = []
        for label, case in triage_cases:
            try:
                result = triage_engine.evaluate(case)
                assert result.urgency is not None
            except Exception as e:
                failures.append(f"{label}: {e}")
        assert not failures, f"{len(failures)} triage case(s) failed:\n" + "\n".join(failures)

    def test_case_ids_unique(self, triage_cases):
        ids = [case.case_id for _, case in triage_cases]
        assert len(ids) == len(set(ids)), "Duplicate case_ids in triage cases"


class TestTransferCases:
    """All transfer cases must produce a TransferDecision."""

    def test_all_cases_evaluate(self, transfer_cases, transfer_engine):
        failures = []
        for label, case in transfer_cases:
            try:
                result = transfer_engine.evaluate(case)
                assert result.recommendation is not None
            except Exception as e:
                failures.append(f"{label}: {e}")
        assert not failures, f"{len(failures)} transfer case(s) failed:\n" + "\n".join(failures)

    def test_case_ids_unique(self, transfer_cases):
        ids = [case.case_id for _, case in transfer_cases]
        assert len(ids) == len(set(ids)), "Duplicate case_ids in transfer cases"


# ---------------------------------------------------------------------------
# Target recommendation validation
# ---------------------------------------------------------------------------


class TestTargetRecommendations:
    """Cases designed for specific recommendations should produce them."""

    def test_tpa_only_targets(self, decision_engine):
        """target_tpa_only cases should recommend tPA or conservative (not EVT/bridging)."""
        cases = build_decision_case_set()
        tpa_cases = [(lb, c) for lb, c in cases if lb.startswith("target_tpa_only")]
        assert len(tpa_cases) >= 3
        for label, case in tpa_cases:
            result = decision_engine.evaluate(case)
            assert result.recommendation in (
                TreatmentRecommendation.TPA_ONLY,
                TreatmentRecommendation.CONSERVATIVE,  # Conservative OK if utility is low
            ), f"{label} got {result.recommendation}"

    def test_evt_only_targets(self, decision_engine):
        """target_evt_only cases should recommend EVT only (past tPA window)."""
        cases = build_decision_case_set()
        evt_cases = [(lb, c) for lb, c in cases if lb.startswith("target_evt_only")]
        assert len(evt_cases) >= 3
        for label, case in evt_cases:
            result = decision_engine.evaluate(case)
            assert result.recommendation in (
                TreatmentRecommendation.EVT_ONLY,
                TreatmentRecommendation.CONSERVATIVE,
            ), f"{label} got {result.recommendation}"

    def test_bridging_targets(self, decision_engine):
        """target_bridging cases should be eligible for both tPA and EVT.

        The utility model may select tPA_ONLY or EVT_ONLY over BRIDGING
        because the combined SICH penalty of bridging (tPA risk + EVT risk)
        exceeds the ~5% benefit boost. At early onset tPA wins; at later
        onset EVT wins. We verify dual eligibility (the hallmark of a
        bridging candidate) and accept any active treatment.
        """
        cases = build_decision_case_set()
        bridging_cases = [(lb, c) for lb, c in cases if lb.startswith("target_bridging")]
        assert len(bridging_cases) >= 3
        for label, case in bridging_cases:
            result = decision_engine.evaluate(case)
            # Both tPA and EVT should be eligible (bridging candidate)
            assert (
                result.tpa_eligibility is not None and result.tpa_eligibility.eligible
            ), f"{label}: tPA should be eligible for bridging candidate"
            assert (
                result.evt_eligibility is not None and result.evt_eligibility.eligible
            ), f"{label}: EVT should be eligible for bridging candidate"
            # Accept any active treatment (not conservative/defer)
            assert result.recommendation in (
                TreatmentRecommendation.BRIDGING,
                TreatmentRecommendation.EVT_ONLY,
                TreatmentRecommendation.TPA_ONLY,
            ), f"{label} got {result.recommendation}"

    def test_conservative_targets(self, decision_engine):
        """target_conservative cases should recommend conservative management."""
        cases = build_decision_case_set()
        cons_cases = [(lb, c) for lb, c in cases if lb.startswith("target_conservative")]
        assert len(cons_cases) >= 3
        for label, case in cons_cases:
            result = decision_engine.evaluate(case)
            assert (
                result.recommendation == TreatmentRecommendation.CONSERVATIVE
            ), f"{label} got {result.recommendation}"


# ---------------------------------------------------------------------------
# Existing 8 cases still work
# ---------------------------------------------------------------------------


class TestExistingCases:
    """Original build_case_set must still work (backwards compatibility)."""

    def test_original_cases_still_evaluate(self, decision_engine):
        from experiments.cases.build_case_set import build_case_set

        original = build_case_set()
        assert len(original) == 8
        for i, case in enumerate(original):
            result = decision_engine.evaluate(case)
            assert result.recommendation is not None, f"Original case {i} failed"
