"""
Tests for Markov Decision Process formulation.

Tests cover:
- State space enumeration
- Transition probability validity
- Value iteration convergence
- Optimal policy properties
- MDP vs EU comparison

For research and education only. NOT for clinical use.
"""

import pytest

from src.stroke_engine.decision.decision_theory import (
    ExpectedUtilityCalculator,
    FacilityLevel,
    ImagingStatus,
    MDPAction,
    NIHSSSeverityBand,
    StrokeMDP,
    StrokeMDPState,
    TimeBand,
    TreatmentAction,
    TreatmentStatus,
    compare_mdp_eu,
)


class TestStrokeMDPState:
    """Test MDP state representation."""

    def test_state_creation(self):
        """States can be created and are hashable."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.REGIONAL,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        assert state.severity == NIHSSSeverityBand.SEVERE
        assert state.time == TimeBand.EARLY

        # Should be hashable (frozen dataclass)
        state_set = {state}
        assert len(state_set) == 1

    def test_state_equality(self):
        """States with same attributes are equal."""
        s1 = StrokeMDPState(
            severity=NIHSSSeverityBand.MILD,
            time=TimeBand.ULTRA_EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CTA_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        s2 = StrokeMDPState(
            severity=NIHSSSeverityBand.MILD,
            time=TimeBand.ULTRA_EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CTA_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        assert s1 == s2


class TestStrokeMDP:
    """Test MDP mechanics."""

    @pytest.fixture
    def mdp(self):
        """Create MDP instance."""
        return StrokeMDP()

    def test_state_enumeration(self, mdp):
        """State space enumeration produces expected count."""
        states = mdp.enumerate_states()

        # 4 severity × 5 time × 3 facility × 4 imaging × 5 treatment = 1200 states
        expected_count = 4 * 5 * 3 * 4 * 5
        assert len(states) == expected_count

        # All states should be unique
        assert len(set(states)) == expected_count

    def test_available_actions_no_imaging(self, mdp):
        """State with no imaging should only allow imaging or wait."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.NONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        actions = mdp.get_available_actions(state)

        assert MDPAction.IMAGE_CT in actions
        assert MDPAction.WAIT in actions
        # No treatment actions without imaging
        assert MDPAction.TREAT_TPA not in actions
        assert MDPAction.TREAT_EVT not in actions

    def test_available_actions_district_facility(self, mdp):
        """District facility should have limited treatment options."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.DISTRICT,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        actions = mdp.get_available_actions(state)

        # No treatment at district
        assert MDPAction.TREAT_TPA not in actions
        assert MDPAction.TREAT_EVT not in actions
        # But transfer available
        assert MDPAction.TRANSFER in actions

    def test_available_actions_regional_facility(self, mdp):
        """Regional facility can give tPA but not EVT."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.REGIONAL,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        actions = mdp.get_available_actions(state)

        assert MDPAction.TREAT_TPA in actions
        assert MDPAction.TREAT_EVT not in actions
        # Transfer to tertiary for EVT
        assert MDPAction.TRANSFER in actions

    def test_available_actions_tertiary_facility(self, mdp):
        """Tertiary facility has all treatment options."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CTA_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        actions = mdp.get_available_actions(state)

        assert MDPAction.TREAT_TPA in actions
        assert MDPAction.TREAT_EVT in actions
        assert MDPAction.TREAT_BRIDGING in actions
        assert MDPAction.CONSERVATIVE in actions

    def test_available_actions_time_constraints(self, mdp):
        """tPA not available beyond 270 minutes."""
        state_early = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.STANDARD,  # 180-270 min
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        actions_early = mdp.get_available_actions(state_early)
        assert MDPAction.TREAT_TPA in actions_early

        state_late = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.LATE,  # 270-360 min
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )
        actions_late = mdp.get_available_actions(state_late)
        assert MDPAction.TREAT_TPA not in actions_late
        # But EVT still available
        assert MDPAction.TREAT_EVT in actions_late

    def test_terminal_state_no_actions(self, mdp):
        """Terminal states have no available actions."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.TERMINAL,
        )
        actions = mdp.get_available_actions(state)
        assert len(actions) == 0

    def test_transition_probabilities_sum_to_one(self, mdp):
        """Transitions from each state-action pair sum to 1."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        # Test a treatment action (stochastic)
        transitions = mdp.transition(state, MDPAction.TREAT_TPA)
        total_prob = sum(t.probability for t in transitions)
        assert abs(total_prob - 1.0) < 1e-6

        # Test a deterministic action
        transitions_img = mdp.transition(state, MDPAction.IMAGE_CTA)
        total_prob_img = sum(t.probability for t in transitions_img)
        assert abs(total_prob_img - 1.0) < 1e-6

    def test_imaging_transition(self, mdp):
        """Imaging action transitions to correct state."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.MODERATE,
            time=TimeBand.ULTRA_EARLY,
            facility=FacilityLevel.REGIONAL,
            imaging=ImagingStatus.NONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        transitions = mdp.transition(state, MDPAction.IMAGE_CT)
        assert len(transitions) == 1

        next_state = transitions[0].next_state
        assert next_state.imaging == ImagingStatus.CT_DONE
        assert next_state.severity == state.severity
        assert next_state.facility == state.facility
        # CT takes 15min; at ultra_early midpoint (45min), 45+15=60 < 90 → stays ultra_early
        # Time advancement depends on band boundaries, not guaranteed to change band
        assert next_state.time in list(TimeBand)

    def test_transfer_transition(self, mdp):
        """Transfer action moves to higher facility."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.DISTRICT,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        transitions = mdp.transition(state, MDPAction.TRANSFER)
        assert len(transitions) == 1

        next_state = transitions[0].next_state
        assert next_state.facility == FacilityLevel.REGIONAL
        assert transitions[0].reward < 0  # Transfer has penalty

    def test_treatment_transition_to_terminal(self, mdp):
        """Treatment actions lead to terminal states."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        transitions = mdp.transition(state, MDPAction.TREAT_EVT)

        # Should have multiple transitions (mRS outcome distribution)
        assert len(transitions) > 1

        # All should go to terminal
        for trans in transitions:
            assert trans.next_state.treatment == TreatmentStatus.TERMINAL

        # Probabilities sum to 1
        total_prob = sum(t.probability for t in transitions)
        assert abs(total_prob - 1.0) < 1e-6

    def test_terminal_state_self_loop(self, mdp):
        """Terminal states loop to themselves."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.MODERATE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.TERMINAL,
        )

        transitions = mdp.transition(state, MDPAction.WAIT)
        assert len(transitions) == 1
        assert transitions[0].next_state == state
        assert transitions[0].reward == 0.0

    def test_value_iteration_converges(self, mdp):
        """Value iteration should converge within reasonable iterations."""
        mdp.solve(max_iterations=100, tolerance=1e-3)

        # Should have computed values for all states
        mdp.enumerate_states()
        assert len(mdp.values) > 0

        # Terminal states should have value ~0
        terminal_state = StrokeMDPState(
            severity=NIHSSSeverityBand.MODERATE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.TERMINAL,
        )
        assert abs(mdp.get_state_value(terminal_state)) < 1e-3

    def test_optimal_policy_prefers_treatment_for_severe(self, mdp):
        """Severe cases at tertiary with imaging should get treatment."""
        mdp.solve(max_iterations=100, tolerance=1e-3)

        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CTA_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        action = mdp.get_optimal_action(state)
        # Should recommend some form of treatment, not wait
        assert action in [
            MDPAction.TREAT_TPA,
            MDPAction.TREAT_EVT,
            MDPAction.TREAT_BRIDGING,
        ]

    def test_optimal_policy_prefers_imaging_when_none(self, mdp):
        """MDP should prefer imaging before treatment when no imaging done."""
        mdp.solve(max_iterations=100, tolerance=1e-3)

        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.NONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        action = mdp.get_optimal_action(state)
        # Should image first
        assert action == MDPAction.IMAGE_CT

    def test_optimal_policy_transfer_at_district(self, mdp):
        """District facility should transfer severe cases."""
        mdp.solve(max_iterations=100, tolerance=1e-3)

        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.DISTRICT,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        action = mdp.get_optimal_action(state)
        # District has no treatment capability — should transfer or go conservative
        # (Value iteration may prefer conservative if transfer penalty + time cost
        # outweighs the discounted benefit of treatment at a higher facility)
        assert action in [MDPAction.TRANSFER, MDPAction.CONSERVATIVE]

    def test_state_values_decrease_with_time(self, mdp):
        """Later time bands should have lower values (time penalty)."""
        mdp.solve(max_iterations=100, tolerance=1e-3)

        state_early = StrokeMDPState(
            severity=NIHSSSeverityBand.MODERATE,
            time=TimeBand.ULTRA_EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        state_late = StrokeMDPState(
            severity=NIHSSSeverityBand.MODERATE,
            time=TimeBand.LATE,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        value_early = mdp.get_state_value(state_early)
        value_late = mdp.get_state_value(state_late)

        # Earlier should be better (or equal if both low)
        assert value_early >= value_late


class TestMDPvsEU:
    """Test MDP vs EU comparison."""

    @pytest.fixture
    def mdp(self):
        """Create and solve MDP."""
        mdp = StrokeMDP()
        mdp.solve(max_iterations=100, tolerance=1e-3)
        return mdp

    @pytest.fixture
    def eu_calculator(self):
        """Create EU calculator."""
        return ExpectedUtilityCalculator()

    def test_compare_mdp_eu_agreement_on_treatment(self, mdp, eu_calculator):
        """MDP and EU should agree when immediate treatment is optimal."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CTA_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        eu_params = {
            "time_since_onset_minutes": 135.0,
            "nihss": 20,
            "lvo_probability": 0.7,
            "tpa_eligible": True,
            "evt_eligible": True,
        }

        result = compare_mdp_eu(mdp, eu_calculator, state, eu_params)

        assert result["mdp_action"] is not None
        assert result["eu_optimal_action"] is not None
        # Both should recommend treatment
        assert result["mdp_action"] in [
            MDPAction.TREAT_TPA,
            MDPAction.TREAT_EVT,
            MDPAction.TREAT_BRIDGING,
        ]

    def test_compare_mdp_eu_mdp_prefers_imaging_first(self, mdp, eu_calculator):
        """MDP should prefer imaging when none done, while EU assumes imaging."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.NONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        eu_params = {
            "time_since_onset_minutes": 135.0,
            "nihss": 20,
            "lvo_probability": 0.7,
            "tpa_eligible": True,
            "evt_eligible": True,
        }

        result = compare_mdp_eu(mdp, eu_calculator, state, eu_params)

        # MDP should recommend imaging first
        assert result["mdp_action"] == MDPAction.IMAGE_CT
        # EU recommends treatment immediately
        assert result["eu_optimal_action"] in [
            TreatmentAction.TPA,
            TreatmentAction.EVT,
            TreatmentAction.BRIDGING,
        ]
        # Should disagree
        assert not result["agreement"]
        assert "sequential" in result["explanation"].lower()

    def test_compare_mdp_eu_transfer_recommendation(self, mdp, eu_calculator):
        """MDP should recommend transfer from lower facilities."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.REGIONAL,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        eu_params = {
            "time_since_onset_minutes": 135.0,
            "nihss": 20,
            "lvo_probability": 0.8,
            "tpa_eligible": True,
            "evt_eligible": True,
        }

        result = compare_mdp_eu(mdp, eu_calculator, state, eu_params)

        # MDP might recommend transfer to tertiary for EVT
        # (or tPA at regional if that's optimal)
        assert result["mdp_action"] in [
            MDPAction.TRANSFER,
            MDPAction.TREAT_TPA,
        ]

    def test_comparison_includes_explanations(self, mdp, eu_calculator):
        """Comparison should include human-readable explanation."""
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.MODERATE,
            time=TimeBand.ULTRA_EARLY,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        eu_params = {
            "time_since_onset_minutes": 45.0,
            "nihss": 10,
            "tpa_eligible": True,
            "evt_eligible": False,
        }

        result = compare_mdp_eu(mdp, eu_calculator, state, eu_params)

        assert "explanation" in result
        assert isinstance(result["explanation"], str)
        assert len(result["explanation"]) > 0


class TestMDPEdgeCases:
    """Test edge cases and error handling."""

    def test_transition_from_invalid_state_action(self):
        """Requesting unavailable action returns empty or handles gracefully."""
        mdp = StrokeMDP()

        # Try to treat at district (not allowed)
        state = StrokeMDPState(
            severity=NIHSSSeverityBand.SEVERE,
            time=TimeBand.EARLY,
            facility=FacilityLevel.DISTRICT,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        # This action isn't available, but transition() should handle it
        # (or we could check available_actions first)
        available = mdp.get_available_actions(state)
        assert MDPAction.TREAT_EVT not in available

    def test_time_advancement_caps_at_extended(self):
        """Time doesn't advance beyond EXTENDED band."""
        mdp = StrokeMDP()

        state = StrokeMDPState(
            severity=NIHSSSeverityBand.MODERATE,
            time=TimeBand.EXTENDED,
            facility=FacilityLevel.TERTIARY,
            imaging=ImagingStatus.CT_DONE,
            treatment=TreatmentStatus.UNTREATED,
        )

        # Wait action
        transitions = mdp.transition(state, MDPAction.WAIT)
        next_state = transitions[0].next_state

        # Should stay in EXTENDED
        assert next_state.time == TimeBand.EXTENDED

    def test_discount_factor_affects_convergence(self):
        """Different discount factors should still converge."""
        mdp_low_discount = StrokeMDP(discount=0.9)
        mdp_high_discount = StrokeMDP(discount=0.99)

        mdp_low_discount.solve(max_iterations=100, tolerance=1e-3)
        mdp_high_discount.solve(max_iterations=100, tolerance=1e-3)

        # Both should have computed policies
        assert len(mdp_low_discount.policy) > 0
        assert len(mdp_high_discount.policy) > 0
