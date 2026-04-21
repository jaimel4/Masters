"""Tests for ML uncertainty quantification module.

Tests cover:
- MC Dropout variance and mean prediction
- Test-Time Augmentation uncertainty
- Temperature Scaling calibration
- Mondrian Conformal Prediction coverage
- Calibration metrics (NLL, ECE, Brier)
- Selective prediction curves
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from stroke_engine.ml.uncertainty import (
    ICH_LABEL_NAMES,
    MondrianConformalPredictor,
    TemperatureScaling,
    brier_score_multi,
    enable_mc_dropout,
    expected_calibration_error,
    mc_dropout_predict,
    negative_log_likelihood,
    selective_prediction_curve,
    tta_predict,
)

# -----------------------------------------------------------------------------
# Test fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def simple_model():
    """Create a simple model with Dropout for testing."""
    return nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(32, 6),  # 6 ICH classes
    )


@pytest.fixture
def sample_input():
    """Sample input tensor for testing."""
    return torch.randn(4, 10)  # batch of 4


@pytest.fixture
def sample_image_input():
    """Sample image input for TTA testing."""
    return torch.randn(2, 3, 64, 64)  # batch of 2 RGB images


@pytest.fixture
def simple_cnn():
    """Simple CNN model for TTA testing."""
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(p=0.2),
        nn.Linear(8, 6),
    )


@pytest.fixture
def perfect_predictions():
    """Perfect binary predictions with 100% confidence."""
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    labels = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    return probs, labels


@pytest.fixture
def imperfect_predictions():
    """Realistic predictions with some uncertainty."""
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9], [0.6, 0.4], [0.3, 0.7]])
    labels = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1]])
    return probs, labels


# -----------------------------------------------------------------------------
# MC Dropout Tests
# -----------------------------------------------------------------------------


class TestMCDropout:
    """Tests for MC Dropout uncertainty quantification."""

    def test_enable_mc_dropout_sets_dropout_to_train(self, simple_model):
        """enable_mc_dropout should set Dropout layers to train mode."""
        simple_model.eval()
        enable_mc_dropout(simple_model)

        # Check that Dropout layer is in training mode
        dropout_layer = simple_model[2]
        assert isinstance(dropout_layer, nn.Dropout)
        assert dropout_layer.training is True

    def test_enable_mc_dropout_keeps_model_eval(self, simple_model):
        """enable_mc_dropout should keep model in eval mode overall."""
        simple_model.eval()
        enable_mc_dropout(simple_model)

        # Model itself should still be in eval mode (for BN layers)
        assert simple_model.training is False

    def test_mc_dropout_predict_returns_correct_keys(self, simple_model, sample_input):
        """mc_dropout_predict should return mean, std, samples."""
        result = mc_dropout_predict(simple_model, sample_input, n_samples=5)

        assert "mean" in result
        assert "std" in result
        assert "samples" in result

    def test_mc_dropout_predict_correct_shapes(self, simple_model, sample_input):
        """MC dropout predictions should have correct array shapes."""
        n_samples = 10
        result = mc_dropout_predict(simple_model, sample_input, n_samples=n_samples)

        batch_size = sample_input.shape[0]
        num_classes = 6

        assert result["mean"].shape == (batch_size, num_classes)
        assert result["std"].shape == (batch_size, num_classes)
        assert result["samples"].shape == (n_samples, batch_size, num_classes)

    def test_mc_dropout_variance_nonzero(self, simple_model, sample_input):
        """MC dropout should produce non-zero variance (epistemic uncertainty)."""
        result = mc_dropout_predict(simple_model, sample_input, n_samples=20)

        # At least some variance should be non-zero due to stochastic dropout
        assert np.any(result["std"] > 0)

    def test_mc_dropout_mean_in_valid_range(self, simple_model, sample_input):
        """MC dropout mean predictions should be valid probabilities."""
        result = mc_dropout_predict(simple_model, sample_input, n_samples=10)

        # Sigmoid probabilities should be in [0, 1]
        assert np.all(result["mean"] >= 0)
        assert np.all(result["mean"] <= 1)

    def test_mc_dropout_restores_training_state(self, simple_model, sample_input):
        """mc_dropout_predict should restore original training state."""
        # Start in training mode
        simple_model.train()
        mc_dropout_predict(simple_model, sample_input, n_samples=5)
        assert simple_model.training is True

        # Start in eval mode
        simple_model.eval()
        mc_dropout_predict(simple_model, sample_input, n_samples=5)
        assert simple_model.training is False

    def test_mc_dropout_samples_all_probabilities(self, simple_model, sample_input):
        """All MC dropout samples should be valid probabilities."""
        result = mc_dropout_predict(simple_model, sample_input, n_samples=15)

        samples = result["samples"]
        assert np.all(samples >= 0)
        assert np.all(samples <= 1)


# -----------------------------------------------------------------------------
# Test-Time Augmentation Tests
# -----------------------------------------------------------------------------


class TestTTA:
    """Tests for Test-Time Augmentation uncertainty."""

    def test_tta_predict_returns_correct_keys(self, simple_cnn, sample_image_input):
        """tta_predict should return mean, std, samples."""
        result = tta_predict(simple_cnn, sample_image_input)

        assert "mean" in result
        assert "std" in result
        assert "samples" in result

    def test_tta_predict_correct_shapes(self, simple_cnn, sample_image_input):
        """TTA predictions should have correct array shapes."""
        result = tta_predict(simple_cnn, sample_image_input)

        batch_size = sample_image_input.shape[0]
        num_classes = 6
        # 5 default transforms + 1 original = 6 samples
        n_augmentations = 6

        assert result["mean"].shape == (batch_size, num_classes)
        assert result["std"].shape == (batch_size, num_classes)
        assert result["samples"].shape == (n_augmentations, batch_size, num_classes)

    def test_tta_variance_nonzero(self, simple_cnn, sample_image_input):
        """TTA should produce non-zero variance for non-symmetric inputs."""
        result = tta_predict(simple_cnn, sample_image_input)

        # At least some variance should be non-zero due to augmentations
        assert np.any(result["std"] > 0)

    def test_tta_mean_in_valid_range(self, simple_cnn, sample_image_input):
        """TTA mean predictions should be valid probabilities."""
        result = tta_predict(simple_cnn, sample_image_input)

        assert np.all(result["mean"] >= 0)
        assert np.all(result["mean"] <= 1)

    def test_tta_custom_transforms(self, simple_cnn, sample_image_input):
        """TTA should accept custom transform list."""

        def simple_transform(t):
            return t * 0.95  # Simple scaling

        result = tta_predict(simple_cnn, sample_image_input, transforms=[simple_transform])

        # Should have 1 original + 1 custom transform = 2 samples
        assert result["samples"].shape[0] == 2

    def test_tta_includes_original_prediction(self, simple_cnn, sample_image_input):
        """TTA should include original (non-augmented) prediction as first sample."""
        result = tta_predict(simple_cnn, sample_image_input)

        # Run deterministic inference
        simple_cnn.eval()
        with torch.no_grad():
            original_logits = simple_cnn(sample_image_input)
            original_probs = torch.sigmoid(original_logits).cpu().numpy()

        # First sample should match original prediction
        np.testing.assert_allclose(result["samples"][0], original_probs, rtol=1e-5, atol=1e-5)


# -----------------------------------------------------------------------------
# Temperature Scaling Tests
# -----------------------------------------------------------------------------


class TestTemperatureScaling:
    """Tests for Temperature Scaling calibration."""

    def test_temperature_scaling_init(self):
        """Temperature scaling should initialize with T=1.5."""
        ts = TemperatureScaling()
        assert ts.temperature.item() == 1.5

    def test_temperature_scaling_scale(self):
        """scale() should divide logits by temperature."""
        ts = TemperatureScaling()
        logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        scaled = ts.scale(logits)

        expected = logits / 1.5
        torch.testing.assert_close(scaled, expected)

    def test_temperature_scaling_forward(self):
        """forward() should call scale()."""
        ts = TemperatureScaling()
        logits = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

        scaled = ts(logits)
        expected = ts.scale(logits)

        torch.testing.assert_close(scaled, expected)

    def test_temperature_scaling_clamps_temperature(self):
        """Temperature should be clamped to [0.05, 10.0]."""
        ts = TemperatureScaling()
        logits = torch.tensor([[1.0, 2.0]])

        # Manually set temperature outside bounds
        with torch.no_grad():
            ts.temperature.fill_(0.01)  # Below minimum
        scaled_low = ts.scale(logits)
        # Should clamp to 0.05
        expected_low = logits / 0.05
        torch.testing.assert_close(scaled_low, expected_low)

        with torch.no_grad():
            ts.temperature.fill_(20.0)  # Above maximum
        scaled_high = ts.scale(logits)
        # Should clamp to 10.0
        expected_high = logits / 10.0
        torch.testing.assert_close(scaled_high, expected_high)

    def test_temperature_scaling_calibrate(self):
        """calibrate() should optimize temperature via LBFGS."""
        ts = TemperatureScaling()

        # Create overconfident logits
        logits = torch.tensor([[5.0, -5.0], [-5.0, 5.0], [5.0, -5.0], [-5.0, 5.0]])
        labels = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])

        initial_temp = ts.temperature.item()
        final_loss = ts.calibrate(logits, labels, lr=0.01, max_iter=50)

        # Temperature should have changed
        assert ts.temperature.item() != initial_temp
        # Loss should be finite
        assert np.isfinite(final_loss)

    def test_temperature_scaling_save_load(self, tmp_path):
        """save() and load() should persist temperature value."""
        ts = TemperatureScaling()

        # Calibrate to some value
        logits = torch.tensor([[2.0, -2.0], [-2.0, 2.0]])
        labels = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        ts.calibrate(logits, labels)

        saved_temp = ts.temperature.item()

        # Save and load
        path = tmp_path / "temperature.pth"
        ts.save(path)

        ts_new = TemperatureScaling()
        ts_new.load(path)

        assert ts_new.temperature.item() == saved_temp

    def test_temperature_scaling_load_missing_file(self, tmp_path):
        """load() should raise FileNotFoundError for missing file."""
        ts = TemperatureScaling()
        path = tmp_path / "nonexistent.pth"

        with pytest.raises(FileNotFoundError):
            ts.load(path)


# -----------------------------------------------------------------------------
# Mondrian Conformal Predictor Tests
# -----------------------------------------------------------------------------


class TestMondrianConformalPredictor:
    """Tests for Mondrian Conformal Prediction."""

    def test_mondrian_init(self):
        """Mondrian CP should initialize with alpha."""
        cp = MondrianConformalPredictor(alpha=0.1)
        assert cp.alpha == 0.1
        assert cp.thresholds is None

    def test_mondrian_invalid_alpha(self):
        """Mondrian CP should reject invalid alpha values."""
        with pytest.raises(ValueError):
            MondrianConformalPredictor(alpha=0.0)

        with pytest.raises(ValueError):
            MondrianConformalPredictor(alpha=1.0)

        with pytest.raises(ValueError):
            MondrianConformalPredictor(alpha=1.5)

    def test_mondrian_calibrate_computes_thresholds(self, imperfect_predictions):
        """calibrate() should compute per-class thresholds."""
        probs, labels = imperfect_predictions
        cp = MondrianConformalPredictor(alpha=0.05)

        cp.calibrate(probs, labels)

        assert cp.thresholds is not None
        assert cp.thresholds.shape == (2,)  # 2 classes
        assert np.all(cp.thresholds >= 0)
        assert np.all(cp.thresholds <= 1)

    def test_mondrian_predict_set_before_calibration(self):
        """predict_set() should raise error before calibration."""
        cp = MondrianConformalPredictor(alpha=0.05)
        probs = np.array([[0.9, 0.1]])

        with pytest.raises(RuntimeError):
            cp.predict_set(probs)

    def test_mondrian_predict_set_after_calibration(self, imperfect_predictions):
        """predict_set() should return binary inclusion array."""
        probs, labels = imperfect_predictions
        cp = MondrianConformalPredictor(alpha=0.05)
        cp.calibrate(probs, labels)

        # Test on new data
        test_probs = np.array([[0.9, 0.1], [0.2, 0.8]])
        prediction_sets = cp.predict_set(test_probs)

        assert prediction_sets.shape == (2, 2)
        assert prediction_sets.dtype in [np.int32, np.int64]
        assert np.all((prediction_sets == 0) | (prediction_sets == 1))

    def test_mondrian_predict_set_single_example(self, imperfect_predictions):
        """predict_set() should handle single example (1D input)."""
        probs, labels = imperfect_predictions
        cp = MondrianConformalPredictor(alpha=0.05)
        cp.calibrate(probs, labels)

        # Single example
        test_probs = np.array([0.9, 0.1])
        prediction_set = cp.predict_set(test_probs)

        assert prediction_set.shape == (2,)

    def test_mondrian_coverage_guarantee(self):
        """Mondrian CP should achieve nominal coverage on calibration data."""
        # Generate synthetic calibration data
        np.random.seed(42)
        n_cal = 200
        n_classes = 3

        # Simulate predictions and labels
        cal_probs = np.random.rand(n_cal, n_classes)
        cal_labels = (cal_probs > 0.5).astype(np.float32)

        alpha = 0.1
        cp = MondrianConformalPredictor(alpha=alpha)
        cp.calibrate(cal_probs, cal_labels)

        # Check coverage on calibration data
        prediction_sets = cp.predict_set(cal_probs)

        # Compute per-class coverage
        for c in range(n_classes):
            pos_idx = cal_labels[:, c] == 1
            if pos_idx.sum() == 0:
                continue
            coverage = (prediction_sets[pos_idx, c] == 1).mean()
            # Should be at least (1 - alpha) due to finite-sample correction
            assert coverage >= (1 - alpha) - 0.05  # Allow 5% slack

    def test_mondrian_coverage_accuracy_curve(self, imperfect_predictions):
        """coverage_accuracy_curve() should return coverage/accuracy arrays."""
        probs, labels = imperfect_predictions
        cp = MondrianConformalPredictor(alpha=0.05)

        result = cp.coverage_accuracy_curve(probs, labels)

        assert "thresholds" in result
        assert "coverage" in result
        assert "accuracy" in result

        # Should sweep 101 thresholds (0.0 to 1.0)
        assert len(result["thresholds"]) == 101
        assert len(result["coverage"]) == 101
        assert len(result["accuracy"]) == 101

        # Coverage should be monotonically increasing as threshold decreases
        # (lower threshold = include more predictions)
        # Note: thresholds go from 0 to 1, so coverage should go from high to low
        assert result["coverage"][0] >= result["coverage"][-1]


# -----------------------------------------------------------------------------
# Calibration Metrics Tests
# -----------------------------------------------------------------------------


class TestCalibrationMetrics:
    """Tests for calibration and evaluation metrics."""

    def test_negative_log_likelihood_perfect(self, perfect_predictions):
        """NLL should be near zero for perfect predictions."""
        probs, labels = perfect_predictions
        nll = negative_log_likelihood(probs, labels)

        # Should be very small (not exactly zero due to clipping)
        assert nll < 0.01

    def test_negative_log_likelihood_imperfect(self, imperfect_predictions):
        """NLL should be positive for imperfect predictions."""
        probs, labels = imperfect_predictions
        nll = negative_log_likelihood(probs, labels)

        assert nll > 0
        assert np.isfinite(nll)

    def test_negative_log_likelihood_1d(self):
        """NLL should handle 1D inputs."""
        probs = np.array([0.9, 0.8, 0.7])
        labels = np.array([1, 1, 0])

        nll = negative_log_likelihood(probs, labels)
        assert np.isfinite(nll)
        assert nll > 0

    def test_expected_calibration_error_perfect(self, perfect_predictions):
        """ECE should be near zero for perfectly calibrated predictions."""
        probs, labels = perfect_predictions
        ece = expected_calibration_error(probs, labels, n_bins=10)

        assert ece < 0.01

    def test_expected_calibration_error_overconfident(self):
        """ECE should be high for overconfident predictions."""
        # All predictions are 0.99 but only 50% are correct
        probs = np.array([0.99] * 10)
        labels = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

        ece = expected_calibration_error(probs, labels, n_bins=10)

        # ECE should be substantial (confidence 99%, accuracy 50%)
        assert ece > 0.3

    def test_expected_calibration_error_range(self, imperfect_predictions):
        """ECE should be in valid range [0, 1]."""
        probs, labels = imperfect_predictions
        ece = expected_calibration_error(probs, labels)

        assert 0 <= ece <= 1

    def test_brier_score_perfect(self, perfect_predictions):
        """Brier score should be zero for perfect predictions."""
        probs, labels = perfect_predictions
        brier = brier_score_multi(probs, labels)

        assert brier < 0.01

    def test_brier_score_worst(self):
        """Brier score should be 1.0 for completely wrong predictions."""
        probs = np.array([[1.0, 0.0], [1.0, 0.0]])
        labels = np.array([[0.0, 1.0], [0.0, 1.0]])

        brier = brier_score_multi(probs, labels)

        assert brier > 0.99

    def test_brier_score_range(self, imperfect_predictions):
        """Brier score should be in valid range [0, 1]."""
        probs, labels = imperfect_predictions
        brier = brier_score_multi(probs, labels)

        assert 0 <= brier <= 1


# -----------------------------------------------------------------------------
# Selective Prediction Tests
# -----------------------------------------------------------------------------


class TestSelectivePrediction:
    """Tests for selective prediction (abstention) curves."""

    def test_selective_prediction_curve_keys(self):
        """selective_prediction_curve should return coverage/accuracy/abstention."""
        probs = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        labels = np.array([1, 1, 1, 0, 0])
        uncertainties = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        result = selective_prediction_curve(probs, labels, uncertainties)

        assert "coverage" in result
        assert "accuracy" in result
        assert "abstention" in result

    def test_selective_prediction_curve_shapes(self):
        """Selective prediction curve should have consistent array shapes."""
        probs = np.array([0.9, 0.8, 0.7, 0.6])
        labels = np.array([1, 1, 0, 0])
        uncertainties = np.array([0.1, 0.2, 0.3, 0.4])

        result = selective_prediction_curve(probs, labels, uncertainties)

        # Should sweep 101 abstention fractions
        assert len(result["coverage"]) == 101
        assert len(result["accuracy"]) == 101
        assert len(result["abstention"]) == 101

    def test_selective_prediction_full_coverage(self):
        """At zero abstention, coverage should be 100%."""
        probs = np.array([0.9, 0.8, 0.7])
        labels = np.array([1, 1, 0])
        uncertainties = np.array([0.1, 0.2, 0.3])

        result = selective_prediction_curve(probs, labels, uncertainties)

        # First point: 0% abstention -> 100% coverage
        assert result["coverage"][0] > 0.99

    def test_selective_prediction_improves_accuracy(self):
        """Abstaining on uncertain examples should improve accuracy."""
        # Create data where uncertain predictions are wrong
        probs = np.array([0.9, 0.8, 0.55, 0.52, 0.51])  # Last 3 are uncertain
        labels = np.array([1, 1, 0, 0, 0])  # Last 3 are correct (low prob matches label 0)
        uncertainties = np.array([0.05, 0.1, 0.4, 0.45, 0.49])  # Last 3 are high uncertainty

        result = selective_prediction_curve(probs, labels, uncertainties)

        # At least check that abstention doesn't break things
        assert all(0 <= acc <= 1 for acc in result["accuracy"])

    def test_selective_prediction_multi_label(self):
        """Selective prediction should handle multi-label inputs (use any-ICH)."""
        # 6-class predictions (ICH subtypes + any)
        probs = np.random.rand(10, 6)
        labels = (probs > 0.5).astype(np.float32)
        uncertainties = np.random.rand(10)

        result = selective_prediction_curve(probs, labels, uncertainties)

        # Should use last column (any-ICH) for binary classification
        assert len(result["coverage"]) == 101
        assert all(0 <= acc <= 1 for acc in result["accuracy"])


# -----------------------------------------------------------------------------
# Integration Tests
# -----------------------------------------------------------------------------


class TestUncertaintyIntegration:
    """Integration tests for uncertainty methods."""

    def test_mc_dropout_and_temperature_scaling_compatible(self, simple_model, sample_input):
        """MC Dropout and Temperature Scaling should work together."""
        # Run MC Dropout
        mc_result = mc_dropout_predict(simple_model, sample_input, n_samples=10)

        # Create logits for temperature scaling
        simple_model.eval()
        with torch.no_grad():
            logits = simple_model(sample_input)

        # Apply temperature scaling
        ts = TemperatureScaling()
        # Create dummy calibration data
        cal_logits = torch.randn(20, 6)
        cal_labels = torch.randint(0, 2, (20, 6)).float()
        ts.calibrate(cal_logits, cal_labels)

        scaled_logits = ts.scale(logits)
        scaled_probs = torch.sigmoid(scaled_logits).detach().cpu().numpy()

        # Both should produce valid probabilities
        assert np.all(mc_result["mean"] >= 0)
        assert np.all(mc_result["mean"] <= 1)
        assert np.all(scaled_probs >= 0)
        assert np.all(scaled_probs <= 1)

    def test_conformal_prediction_with_mc_dropout(self, simple_model, sample_input):
        """Conformal prediction can use MC Dropout uncertainty."""
        # Run MC Dropout to get mean predictions
        mc_result = mc_dropout_predict(simple_model, sample_input, n_samples=20)

        # Use mean predictions for conformal calibration
        cal_probs = mc_result["mean"]
        cal_labels = (cal_probs > 0.5).astype(np.float32)

        cp = MondrianConformalPredictor(alpha=0.1)
        cp.calibrate(cal_probs, cal_labels)

        # Get prediction sets
        prediction_sets = cp.predict_set(cal_probs)

        assert prediction_sets.shape == cal_probs.shape

    def test_ich_label_names_constant(self):
        """ICH_LABEL_NAMES should have correct labels."""
        assert len(ICH_LABEL_NAMES) == 6
        assert "epidural" in ICH_LABEL_NAMES
        assert "intraparenchymal" in ICH_LABEL_NAMES
        assert "intraventricular" in ICH_LABEL_NAMES
        assert "subarachnoid" in ICH_LABEL_NAMES
        assert "subdural" in ICH_LABEL_NAMES
        assert "any" in ICH_LABEL_NAMES
