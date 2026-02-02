"""Tests for core domain models."""

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from stroke_engine.core.models import (
    StrokeCase,
    CenterType,
    StrokeSeverity,
    TreatmentRecommendation,
    DecisionResult,
)


class TestStrokeCase:
    """Tests for StrokeCase model."""
    
    def test_create_minimal_case(self):
        """Can create case with minimal fields."""
        case = StrokeCase(center_type=CenterType.PRIMARY)
        assert case.center_type == CenterType.PRIMARY
        assert case.case_id is not None
    
    def test_nihss_validation(self):
        """NIHSS must be 0-42."""
        case = StrokeCase(center_type=CenterType.PRIMARY, nihss=20)
        assert case.nihss == 20
        
        with pytest.raises(ValidationError):
            StrokeCase(center_type=CenterType.PRIMARY, nihss=50)
        
        with pytest.raises(ValidationError):
            StrokeCase(center_type=CenterType.PRIMARY, nihss=-1)
    
    def test_aspects_validation(self):
        """ASPECTS must be 0-10."""
        case = StrokeCase(center_type=CenterType.PRIMARY, aspects=8)
        assert case.aspects == 8
        
        with pytest.raises(ValidationError):
            StrokeCase(center_type=CenterType.PRIMARY, aspects=11)
    
    def test_sbp_validation(self):
        """SBP must be in reasonable range."""
        case = StrokeCase(center_type=CenterType.PRIMARY, sbp_mmhg=160)
        assert case.sbp_mmhg == 160
        
        with pytest.raises(ValidationError):
            StrokeCase(center_type=CenterType.PRIMARY, sbp_mmhg=400)
    
    def test_lvo_probability_validation(self):
        """LVO probability must be 0-1."""
        case = StrokeCase(center_type=CenterType.PRIMARY, lvo_probability=0.75)
        assert case.lvo_probability == 0.75
        
        with pytest.raises(ValidationError):
            StrokeCase(center_type=CenterType.PRIMARY, lvo_probability=1.5)
    
    def test_time_since_onset_calculation(self):
        """Time since onset calculated correctly."""
        onset = datetime.now() - timedelta(hours=2)
        case = StrokeCase(
            center_type=CenterType.PRIMARY,
            symptom_onset=onset,
        )
        
        # Should be approximately 120 minutes
        time_since = case.time_since_onset_minutes
        assert time_since is not None
        assert 118 <= time_since <= 122  # Allow small variance
    
    def test_time_since_onset_uses_last_known_well(self):
        """Falls back to last_known_well if no onset."""
        lkw = datetime.now() - timedelta(hours=3)
        case = StrokeCase(
            center_type=CenterType.PRIMARY,
            last_known_well=lkw,
        )
        
        time_since = case.time_since_onset_minutes
        assert time_since is not None
        assert 178 <= time_since <= 182
    
    def test_time_since_onset_none_if_unknown(self):
        """Returns None if no timing available."""
        case = StrokeCase(center_type=CenterType.PRIMARY)
        assert case.time_since_onset_minutes is None
    
    def test_severity_classification(self):
        """Severity calculated correctly from NIHSS."""
        minor = StrokeCase(center_type=CenterType.PRIMARY, nihss=3)
        assert minor.severity == StrokeSeverity.MINOR
        
        moderate = StrokeCase(center_type=CenterType.PRIMARY, nihss=10)
        assert moderate.severity == StrokeSeverity.MODERATE
        
        mod_severe = StrokeCase(center_type=CenterType.PRIMARY, nihss=18)
        assert mod_severe.severity == StrokeSeverity.MODERATE_SEVERE
        
        severe = StrokeCase(center_type=CenterType.PRIMARY, nihss=25)
        assert severe.severity == StrokeSeverity.SEVERE
    
    def test_severity_none_without_nihss(self):
        """Severity is None if NIHSS not provided."""
        case = StrokeCase(center_type=CenterType.PRIMARY)
        assert case.severity is None
    
    def test_timing_validation(self):
        """Timing fields must be logically consistent."""
        now = datetime.now()
        
        # symptom_onset before last_known_well should fail
        with pytest.raises(ValidationError):
            StrokeCase(
                center_type=CenterType.PRIMARY,
                last_known_well=now,
                symptom_onset=now - timedelta(hours=1),
            )
        
        # arrival before onset should fail
        with pytest.raises(ValidationError):
            StrokeCase(
                center_type=CenterType.PRIMARY,
                symptom_onset=now,
                arrival_time=now - timedelta(hours=1),
            )


class TestDecisionResult:
    """Tests for DecisionResult model."""
    
    def test_create_decision_result(self, base_case):
        """Can create a valid decision result."""
        result = DecisionResult(
            case_id=base_case.case_id,
            recommendation=TreatmentRecommendation.BRIDGING,
            confidence=0.85,
        )
        
        assert result.recommendation == TreatmentRecommendation.BRIDGING
        assert result.confidence == 0.85
        assert result.decision_id is not None
    
    def test_confidence_validation(self, base_case):
        """Confidence must be 0-1."""
        with pytest.raises(ValidationError):
            DecisionResult(
                case_id=base_case.case_id,
                recommendation=TreatmentRecommendation.TPA_ONLY,
                confidence=1.5,
            )
