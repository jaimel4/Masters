"""
Unit tests for the transfer decision engine.

Tests cover:
- EVT benefit decay model (HERMES-calibrated)
- Transfer benefit vs threshold comparison
- Cases already at EVT centre (treat in place)
- Cases outside EVT window after transfer
- Unknown transfer time handling
- Unknown onset time handling
- SA-relevant long transfer distances
- Pre-transfer checklist generation
"""

from datetime import datetime, timedelta

import pytest

from stroke_engine.core.models import (
    CenterType,
    FacilityTier,
    StrokeCase,
    TransferDecision,
    TransferRecommendation,
)
from stroke_engine.decision.transfer import TransferEngine


@pytest.fixture
def engine() -> TransferEngine:
    """Create a transfer engine instance."""
    return TransferEngine()


@pytest.fixture
def early_lvo_case() -> StrokeCase:
    """LVO case at 1 hour from onset — strong EVT benefit."""
    return StrokeCase(
        symptom_onset=datetime.now() - timedelta(hours=1),
        arrival_time=datetime.now() - timedelta(minutes=15),
        nihss=16,
        aspects=8,
        center_type=CenterType.PRIMARY,
        lvo_detected=True,
        lvo_probability=0.90,
        ich_detected=False,
        age=65,
        on_anticoagulation=False,
    )


@pytest.fixture
def late_lvo_case() -> StrokeCase:
    """LVO case at 5 hours from onset — diminished benefit."""
    return StrokeCase(
        symptom_onset=datetime.now() - timedelta(hours=5),
        arrival_time=datetime.now() - timedelta(minutes=30),
        nihss=14,
        aspects=7,
        center_type=CenterType.PRIMARY,
        lvo_detected=True,
        lvo_probability=0.85,
        ich_detected=False,
        age=70,
        on_anticoagulation=False,
    )


@pytest.fixture
def at_evt_centre_case() -> StrokeCase:
    """LVO case already at an EVT-capable centre."""
    return StrokeCase(
        symptom_onset=datetime.now() - timedelta(hours=2),
        nihss=18,
        aspects=8,
        center_type=CenterType.THROMBECTOMY_CAPABLE,
        lvo_detected=True,
        lvo_probability=0.92,
        ich_detected=False,
    )


class TestEVTBenefitDecay:
    """Tests for the time-dependent EVT benefit model."""

    def test_benefit_highest_at_onset(self, engine: TransferEngine):
        """Benefit should be highest (baseline ~0.38) at time 0."""
        benefit = engine._calculate_evt_benefit(0)
        assert 0.35 <= benefit <= 0.40

    def test_benefit_decays_with_time(self, engine: TransferEngine):
        """Benefit should decrease as time from onset increases."""
        b_60 = engine._calculate_evt_benefit(60)
        b_120 = engine._calculate_evt_benefit(120)
        b_300 = engine._calculate_evt_benefit(300)
        assert b_60 > b_120 > b_300

    def test_benefit_still_meaningful_at_3h(self, engine: TransferEngine):
        """At 3 hours (180 min), benefit should still be clinically meaningful."""
        benefit = engine._calculate_evt_benefit(180)
        assert benefit > 0.10

    def test_benefit_low_at_7h(self, engine: TransferEngine):
        """At 7 hours (420 min), benefit should be very low."""
        benefit = engine._calculate_evt_benefit(420)
        assert benefit < 0.10

    def test_benefit_never_negative(self, engine: TransferEngine):
        """Benefit should never go below 0."""
        benefit = engine._calculate_evt_benefit(2000)
        assert benefit >= 0.0


class TestTransferRecommendation:
    """Tests for transfer decision outcomes."""

    def test_early_short_transfer_recommends_transfer(
        self, engine: TransferEngine, early_lvo_case: StrokeCase
    ):
        """Early case + short transfer -> TREAT_AND_TRANSFER."""
        result = engine.evaluate(early_lvo_case, transfer_minutes=60)
        assert result.recommendation == TransferRecommendation.TREAT_AND_TRANSFER
        assert result.evt_benefit_after_transfer > 0.10

    def test_early_moderate_transfer_still_beneficial(
        self, engine: TransferEngine, early_lvo_case: StrokeCase
    ):
        """Early case + moderate transfer (90 min) -> still beneficial.

        Total delay: 60 (DIDO) + 90 (transfer) + 45 (hub DTP) = 195 min.
        Onset-to-puncture: 60 + 195 = 255 min (~4.25 h).
        Benefit: 0.38 * exp(-0.005 * 255) ≈ 0.105 — just above threshold.
        """
        result = engine.evaluate(early_lvo_case, transfer_minutes=90)
        assert result.recommendation == TransferRecommendation.TREAT_AND_TRANSFER
        assert result.evt_benefit_after_transfer > result.transfer_benefit_threshold

    def test_late_long_transfer_not_indicated(
        self, engine: TransferEngine, late_lvo_case: StrokeCase
    ):
        """Late case + long transfer -> NOT_INDICATED (window exceeded)."""
        result = engine.evaluate(late_lvo_case, transfer_minutes=240)
        assert result.recommendation == TransferRecommendation.NOT_INDICATED

    def test_already_at_evt_centre_treats_in_place(
        self, engine: TransferEngine, at_evt_centre_case: StrokeCase
    ):
        """Already at EVT centre -> TREAT_IN_PLACE."""
        result = engine.evaluate(at_evt_centre_case, transfer_minutes=0)
        assert result.recommendation == TransferRecommendation.TREAT_IN_PLACE
        assert "already at" in result.rationale.lower() or "proceed" in result.rationale.lower()


class TestBenefitReduction:
    """Tests for benefit reduction percentage reporting."""

    def test_short_transfer_low_reduction(self, engine: TransferEngine, early_lvo_case: StrokeCase):
        """Short transfer should have moderate benefit reduction."""
        result = engine.evaluate(early_lvo_case, transfer_minutes=30)
        assert result.benefit_reduction_pct < 80

    def test_long_transfer_high_reduction(self, engine: TransferEngine, early_lvo_case: StrokeCase):
        """Long transfer should have higher benefit reduction than short transfer."""
        short_result = engine.evaluate(early_lvo_case, transfer_minutes=30)
        long_result = engine.evaluate(early_lvo_case, transfer_minutes=180)
        assert long_result.benefit_reduction_pct > short_result.benefit_reduction_pct


class TestUnknownData:
    """Tests for handling missing/unknown data."""

    def test_unknown_transfer_time(self, engine: TransferEngine, early_lvo_case: StrokeCase):
        """Unknown transfer time should return NOT_INDICATED with explanation."""
        early_lvo_case.transfer_time_minutes = None
        result = engine.evaluate(early_lvo_case, transfer_minutes=None)
        assert result.recommendation == TransferRecommendation.NOT_INDICATED
        assert any("unknown" in w.lower() or "unavailable" in w.lower() for w in result.warnings)

    def test_unknown_onset_assumes_worst_case(self, engine: TransferEngine):
        """Unknown onset should assume worst case (3h) but still evaluate."""
        case = StrokeCase(
            center_type=CenterType.PRIMARY,
            nihss=15,
            aspects=7,
            lvo_detected=True,
            ich_detected=False,
        )
        result = engine.evaluate(case, transfer_minutes=60)
        assert isinstance(result, TransferDecision)
        assert any("unknown" in w.lower() or "approximate" in w.lower() for w in result.warnings)


class TestSATransferScenarios:
    """Tests for South Africa-specific long-distance transfer scenarios."""

    def test_sa_60min_transfer_early_case(self, engine: TransferEngine, early_lvo_case: StrokeCase):
        """SA metro transfer: 60 min transfer, 1h from onset — still beneficial."""
        result = engine.evaluate(early_lvo_case, transfer_minutes=60)
        assert result.recommendation == TransferRecommendation.TREAT_AND_TRANSFER

    def test_sa_120min_transfer_early_case_marginal(
        self, engine: TransferEngine, early_lvo_case: StrokeCase
    ):
        """SA urban-to-tertiary: 120 min transfer, 1h from onset — marginal/not indicated.

        Total delay: 60 (DIDO) + 120 (transfer) + 45 (DTP) = 225 min.
        Onset-to-puncture: 285 min. Benefit ≈ 0.09 — below threshold.
        This reflects the genuine SA challenge of long transfer times.
        """
        result = engine.evaluate(early_lvo_case, transfer_minutes=120)
        assert result.recommendation == TransferRecommendation.NOT_INDICATED

    def test_sa_300min_transfer_not_feasible(
        self, engine: TransferEngine, early_lvo_case: StrokeCase
    ):
        """SA rural: 5 hours by road — should be not indicated."""
        result = engine.evaluate(early_lvo_case, transfer_minutes=300)
        # Even 1h case with 5h transfer is likely outside window
        assert result.recommendation == TransferRecommendation.NOT_INDICATED

    def test_sa_480min_transfer_definitely_not_feasible(
        self, engine: TransferEngine, early_lvo_case: StrokeCase
    ):
        """SA deep rural: 8 hours by road — definitely not indicated."""
        result = engine.evaluate(early_lvo_case, transfer_minutes=480)
        assert result.recommendation == TransferRecommendation.NOT_INDICATED


class TestPreTransferChecklist:
    """Tests for pre-transfer checklist generation."""

    def test_transfer_recommended_has_checklist(
        self, engine: TransferEngine, early_lvo_case: StrokeCase
    ):
        """Transfer recommended -> checklist should be generated."""
        result = engine.evaluate(early_lvo_case, transfer_minutes=60)
        assert len(result.pre_transfer_checklist) > 0

    def test_checklist_includes_thrombolysis(
        self, engine: TransferEngine, early_lvo_case: StrokeCase
    ):
        """Checklist should include thrombolysis administration."""
        result = engine.evaluate(early_lvo_case, transfer_minutes=60)
        checklist_text = " ".join(result.pre_transfer_checklist).lower()
        assert "thrombolysis" in checklist_text or "tenecteplase" in checklist_text

    def test_no_transfer_no_checklist(self, engine: TransferEngine, late_lvo_case: StrokeCase):
        """Not indicated -> empty checklist."""
        result = engine.evaluate(late_lvo_case, transfer_minutes=300)
        assert len(result.pre_transfer_checklist) == 0

    def test_anticoagulated_patient_extra_checklist_item(self, engine: TransferEngine):
        """Anticoagulated patient should have additional checklist item."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=1),
            center_type=CenterType.PRIMARY,
            nihss=16,
            lvo_detected=True,
            ich_detected=False,
            on_anticoagulation=True,
        )
        result = engine.evaluate(case, transfer_minutes=60)
        if result.recommendation == TransferRecommendation.TREAT_AND_TRANSFER:
            checklist_text = " ".join(result.pre_transfer_checklist).lower()
            assert "anticoagulation" in checklist_text


class TestRouteComparison:
    """Tests for mothership vs drip-and-ship route comparison."""

    def test_close_hub_prefers_mothership(self, engine: TransferEngine, early_lvo_case: StrokeCase):
        """Hub 15 min direct, spoke transfer 90 min — mothership should win."""
        result = engine.evaluate(
            early_lvo_case,
            transfer_minutes=90,
            direct_to_hub_minutes=15,
        )
        assert result.recommended_route == "mothership"
        assert result.mothership_utility > result.drip_and_ship_utility
        assert result.route_advantage_pct > 0

    def test_distant_hub_prefers_drip_and_ship(self, engine: TransferEngine):
        """Hub 120 min direct, spoke 5 min + 60 min transfer — DS wins (early tPA)."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=1),
            nihss=16,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
        )
        result = engine.evaluate(
            case,
            transfer_minutes=60,
            direct_to_hub_minutes=120,
        )
        assert result.recommended_route == "drip_and_ship"
        assert result.drip_and_ship_utility > result.mothership_utility

    def test_equal_distance_drip_and_ship_wins(self, engine: TransferEngine):
        """Same transfer time — DS wins because tPA is given earlier."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=1),
            nihss=16,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
        )
        result = engine.evaluate(
            case,
            transfer_minutes=30,
            direct_to_hub_minutes=30,
        )
        # With same transfer distance, DS gives tPA NOW vs mothership delays it
        assert result.recommended_route == "drip_and_ship"

    def test_no_direct_hub_time_no_comparison(
        self, engine: TransferEngine, early_lvo_case: StrokeCase
    ):
        """When direct_to_hub_minutes is None, route comparison fields are None."""
        result = engine.evaluate(early_lvo_case, transfer_minutes=60)
        assert result.drip_and_ship_utility is None
        assert result.mothership_utility is None
        assert result.recommended_route is None
        assert result.route_advantage_pct is None
        assert result.direct_to_hub_minutes is None

    def test_route_comparison_only_when_transfer_recommended(self, engine: TransferEngine):
        """NOT_INDICATED recommendation → no route comparison even with direct_to_hub."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=5),
            nihss=14,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
        )
        result = engine.evaluate(
            case,
            transfer_minutes=300,
            direct_to_hub_minutes=30,
        )
        assert result.recommendation in (
            TransferRecommendation.NOT_INDICATED,
            TransferRecommendation.TREAT_IN_PLACE,
        )
        assert result.recommended_route is None

    def test_tpa_benefit_decay(self, engine: TransferEngine):
        """Verify _calculate_tpa_benefit at 0, 90, 180 minutes."""
        b0 = engine._calculate_tpa_benefit(0)
        b90 = engine._calculate_tpa_benefit(90)
        b180 = engine._calculate_tpa_benefit(180)

        # At time 0, benefit = baseline (0.35)
        assert abs(b0 - 0.35) < 0.01

        # At 90 min (one half-life), benefit ≈ 0.175
        assert abs(b90 - 0.175) < 0.02

        # At 180 min (two half-lives), benefit ≈ 0.0875
        assert abs(b180 - 0.0875) < 0.01

        # Monotonic decay
        assert b0 > b90 > b180

    def test_sa_scenario_cape_town(self, engine: TransferEngine):
        """Khayelitsha → Tygerberg: 20 min direct, 15 min spoke + 30 min transfer."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(hours=1),
            nihss=18,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
        )
        result = engine.evaluate(
            case,
            transfer_minutes=30,
            direct_to_hub_minutes=20,
        )
        # With such short distances, both routes viable; mothership likely wins
        # because hub is very close (20 min) so tPA delay is minimal
        assert result.recommended_route in ("drip_and_ship", "mothership")
        assert result.drip_and_ship_utility is not None
        assert result.mothership_utility is not None
        assert result.route_advantage_pct >= 0

    def test_sa_scenario_rural(self, engine: TransferEngine):
        """Rural spoke 5 min, hub 240 min direct — DS wins (tPA now >> tPA delayed 4h)."""
        case = StrokeCase(
            symptom_onset=datetime.now() - timedelta(minutes=30),
            nihss=16,
            center_type=CenterType.PRIMARY,
            lvo_detected=True,
            ich_detected=False,
        )
        result = engine.evaluate(
            case,
            transfer_minutes=60,
            direct_to_hub_minutes=240,
        )
        # Even if transfer is recommended, DS should dominate over 4h direct drive
        if result.recommended_route is not None:
            assert result.recommended_route == "drip_and_ship"
            assert result.drip_and_ship_utility > result.mothership_utility


class TestOriginFacility:
    """Tests for origin facility tracking."""

    def test_origin_facility_stored(self, engine: TransferEngine, early_lvo_case: StrokeCase):
        """Origin facility should be recorded in the decision."""
        result = engine.evaluate(
            early_lvo_case,
            transfer_minutes=60,
            origin_facility=FacilityTier.DISTRICT,
        )
        assert result.origin_facility == FacilityTier.DISTRICT
