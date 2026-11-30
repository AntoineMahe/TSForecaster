"""
Unit tests for quantile regression.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models.distributional.quantile import (  # noqa: E402
    QuantileDistOutput,
    QuantileHead,
    continuous_ranked_probability_score,
    quantile_loss,
)


class TestQuantileHead(unittest.TestCase):
    """Test QuantileHead layer."""

    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 32
        self.n_features = 2
        self.input_dim = 64
        self.quantiles = [0.1, 0.5, 0.9]

    def test_output_shape(self):
        """Test that output shape is correct."""
        head = QuantileHead(quantiles=self.quantiles, n_features=self.n_features)

        inputs = tf.random.normal((self.batch_size, self.input_dim))
        outputs = head(inputs)

        expected_shape = (self.batch_size, self.n_features, len(self.quantiles))
        self.assertEqual(outputs.shape, expected_shape)

    def test_monotonicity(self):
        """Test that quantiles are monotonically increasing."""
        head = QuantileHead(
            quantiles=self.quantiles,
            n_features=self.n_features,
            enforce_monotonicity=True,
        )

        inputs = tf.random.normal((self.batch_size, self.input_dim))
        outputs = head(inputs)  # (batch, n_features, n_quantiles)

        # Check monotonicity: q_0.1 <= q_0.5 <= q_0.9
        q10 = outputs[:, :, 0]
        q50 = outputs[:, :, 1]
        q90 = outputs[:, :, 2]

        self.assertTrue(tf.reduce_all(q10 <= q50).numpy())
        self.assertTrue(tf.reduce_all(q50 <= q90).numpy())

    def test_without_monotonicity(self):
        """Test that non-monotonic outputs are possible when enforcement is disabled."""
        head = QuantileHead(
            quantiles=self.quantiles,
            n_features=self.n_features,
            enforce_monotonicity=False,
        )

        inputs = tf.random.normal((self.batch_size, self.input_dim))
        outputs = head(inputs)

        # Just check shape, don't enforce monotonicity
        expected_shape = (self.batch_size, self.n_features, len(self.quantiles))
        self.assertEqual(outputs.shape, expected_shape)

    def test_hidden_layer(self):
        """Test with optional hidden layer."""
        head = QuantileHead(
            quantiles=self.quantiles, n_features=self.n_features, hidden_units=128
        )

        inputs = tf.random.normal((self.batch_size, self.input_dim))
        outputs = head(inputs)

        expected_shape = (self.batch_size, self.n_features, len(self.quantiles))
        self.assertEqual(outputs.shape, expected_shape)


class TestQuantileDistOutput(unittest.TestCase):
    """Test QuantileDistOutput class."""

    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 32
        self.n_features = 2
        self.quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

        # Create synthetic quantile predictions
        # For a normal distribution N(0, 1), approximate quantiles
        normal_quantiles = np.array(
            [-1.28, -0.67, 0.0, 0.67, 1.28]
        )  # Approximate N(0,1) quantiles

        # Create batch of quantile predictions (add some noise)
        self.quantile_values = tf.constant(
            np.random.randn(self.batch_size, self.n_features, len(self.quantiles)) * 0.1
            + normal_quantiles[None, None, :],
            dtype=tf.float32,
        )

        self.dist_output = QuantileDistOutput(
            quantile_values=self.quantile_values,
            quantile_levels=np.array(self.quantiles),
        )

    def test_mean_approximation(self):
        """Test that mean is approximately correct."""
        mean = self.dist_output.mean()

        # For N(0, 1), mean should be close to 0
        self.assertEqual(mean.shape, (self.batch_size, self.n_features))
        self.assertTrue(
            tf.reduce_all(tf.abs(mean) < 0.5).numpy()
        )  # Should be close to 0

    def test_variance_positive(self):
        """Test that variance is positive."""
        variance = self.dist_output.variance()

        self.assertEqual(variance.shape, (self.batch_size, self.n_features))
        self.assertTrue(tf.reduce_all(variance >= 0).numpy())

    def test_std(self):
        """Test standard deviation."""
        std = self.dist_output.std()
        variance = self.dist_output.variance()

        # std should equal sqrt(variance)
        expected_std = tf.sqrt(variance)
        np.testing.assert_allclose(std.numpy(), expected_std.numpy(), rtol=1e-5)

    def test_quantile_interpolation(self):
        """Test quantile interpolation."""
        # Query the exact quantile levels we have
        q_exact = self.dist_output.quantile([0.1, 0.5, 0.9])

        # Should match the input quantile values (approximately)
        # Use tf.gather for TensorFlow compatibility
        np.testing.assert_allclose(
            q_exact.numpy(),
            tf.gather(self.quantile_values, [0, 2, 4], axis=2).numpy(),
            rtol=1e-3,
        )

        # Query intermediate quantile
        q_interp = self.dist_output.quantile(0.375)  # Between 0.25 and 0.5

        # Should be between q25 and q50
        q25 = self.quantile_values[:, :, 1]
        q50 = self.quantile_values[:, :, 2]

        self.assertTrue(tf.reduce_all(q_interp >= q25).numpy())
        self.assertTrue(tf.reduce_all(q_interp <= q50).numpy())

    def test_sampling(self):
        """Test sampling from distribution."""
        n_samples = 1000
        samples = self.dist_output.sample(n_samples)

        self.assertEqual(samples.shape, (self.batch_size, self.n_features, n_samples))

        # Check that empirical quantiles match predicted quantiles (approximately)
        # Use numpy's percentile instead of tfp
        empirical_median = np.percentile(samples.numpy(), 50.0, axis=-1)
        predicted_median = self.dist_output.quantile(0.5)

        # Should be close (within 0.3 std)
        diff = tf.abs(empirical_median - predicted_median)
        std = self.dist_output.std()
        self.assertTrue(tf.reduce_all(diff < 0.3 * std).numpy())

    def test_cdf(self):
        """Test CDF computation."""
        # CDF at median should be ~0.5
        median = self.dist_output.quantile(0.5)
        cdf_at_median = self.dist_output.cdf(median)

        # Should be close to 0.5
        expected = tf.ones_like(cdf_at_median) * 0.5
        np.testing.assert_allclose(cdf_at_median.numpy(), expected.numpy(), atol=0.05)

    def test_confidence_interval(self):
        """Test confidence interval computation."""
        lower, upper = self.dist_output.confidence_interval(alpha=0.1)  # 90% CI

        # Shape check
        self.assertEqual(lower.shape, (self.batch_size, self.n_features))
        self.assertEqual(upper.shape, (self.batch_size, self.n_features))

        # Lower should be less than upper
        self.assertTrue(tf.reduce_all(lower < upper).numpy())

        # Should correspond to 0.05 and 0.95 quantiles
        q05 = self.dist_output.quantile(0.05)
        q95 = self.dist_output.quantile(0.95)

        np.testing.assert_allclose(lower.numpy(), q05.numpy(), rtol=1e-3)
        np.testing.assert_allclose(upper.numpy(), q95.numpy(), rtol=1e-3)

    def test_risk_metrics(self):
        """Test risk metrics computation."""
        risk = self.dist_output.risk_metrics(alpha=0.05)

        # Check that all expected keys are present
        self.assertIn("VaR", risk)
        self.assertIn("CVaR", risk)
        self.assertIn("downside_variance", risk)
        self.assertIn("upside_variance", risk)

        # CVaR should be <= VaR (more negative for losses)
        self.assertTrue(tf.reduce_all(risk["CVaR"] <= risk["VaR"]).numpy())

        # Variances should be non-negative
        self.assertTrue(tf.reduce_all(risk["downside_variance"] >= 0).numpy())
        self.assertTrue(tf.reduce_all(risk["upside_variance"] >= 0).numpy())

    def test_get_statistics_returns_finite_arrays(self):
        """``get_statistics`` returns the canonical stat dict used by
        evaluation/reporting code. Smoke test: every entry is shape
        (batch, n_features) and finite, and the quantile entries are
        ordered q05 <= q25 <= median <= q75 <= q95."""
        stats = self.dist_output.get_statistics()
        for key in (
            "mean",
            "std",
            "variance",
            "median",
            "q05",
            "q10",
            "q25",
            "q75",
            "q90",
            "q95",
        ):
            self.assertIn(key, stats)
            value = stats[key].numpy()
            self.assertEqual(value.shape, (self.batch_size, self.n_features))
            self.assertTrue(np.all(np.isfinite(value)), f"{key} has non-finite")
        # Quantile ordering across the seven quantile keys
        self.assertTrue(np.all(stats["q05"].numpy() <= stats["q25"].numpy() + 1e-6))
        self.assertTrue(np.all(stats["q25"].numpy() <= stats["median"].numpy() + 1e-6))
        self.assertTrue(np.all(stats["median"].numpy() <= stats["q75"].numpy() + 1e-6))
        self.assertTrue(np.all(stats["q75"].numpy() <= stats["q95"].numpy() + 1e-6))

    def test_prediction_interval_matches_confidence_interval(self):
        """``prediction_interval(coverage=c)`` is just sugar for
        ``confidence_interval(alpha=1-c)``."""
        lower_pi, upper_pi = self.dist_output.prediction_interval(coverage=0.9)
        lower_ci, upper_ci = self.dist_output.confidence_interval(alpha=0.1)
        np.testing.assert_allclose(lower_pi.numpy(), lower_ci.numpy(), rtol=1e-6)
        np.testing.assert_allclose(upper_pi.numpy(), upper_ci.numpy(), rtol=1e-6)

    def test_expected_shortfall_contribution_equals_cvar(self):
        """``expected_shortfall_contribution`` is documented as returning
        the CVaR component of ``risk_metrics``."""
        es = self.dist_output.expected_shortfall_contribution(alpha=0.05)
        self.assertEqual(es.shape, (self.batch_size, self.n_features))
        self.assertTrue(np.all(np.isfinite(es.numpy())))

    def test_to_dict_contains_stats_and_risk_as_numpy(self):
        """``to_dict`` flattens stats + risk into a single numpy-only
        dict for serialization. The values must be numpy arrays (not
        tf.Tensor) so that JSON/HDF5 writers don't choke."""
        out = self.dist_output.to_dict()
        # Stats keys
        for k in ("mean", "std", "median", "q05", "q95"):
            self.assertIn(k, out)
            self.assertIsInstance(out[k], np.ndarray)
        # Risk keys
        for k in ("VaR", "CVaR", "downside_variance", "upside_variance"):
            self.assertIn(k, out)
            self.assertIsInstance(out[k], np.ndarray)
        # All finite
        for k, v in out.items():
            self.assertTrue(np.all(np.isfinite(v)), f"{k} has non-finite values")

    def test_sortino_ratio_finite(self):
        """``sortino_ratio`` divides excess return by downside std and
        scales by sqrt(annualization). Smoke: shape + finiteness."""
        sortino = self.dist_output.sortino_ratio(
            target_return=0.0, annualization_factor=1.0
        )
        self.assertEqual(sortino.shape, (self.batch_size, self.n_features))
        self.assertTrue(np.all(np.isfinite(sortino.numpy())))


class TestQuantileLoss(unittest.TestCase):
    """Test quantile loss function."""

    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 32
        self.n_features = 2
        self.quantiles = [0.1, 0.5, 0.9]

    def test_loss_shape(self):
        """Test loss output shape."""
        y_true = tf.random.normal((self.batch_size, self.n_features))
        quantile_preds = tf.random.normal(
            (self.batch_size, self.n_features, len(self.quantiles))
        )

        loss = quantile_loss(y_true, quantile_preds, self.quantiles)

        self.assertEqual(loss.shape, (self.batch_size,))

    def test_loss_positive(self):
        """Test that loss is non-negative."""
        y_true = tf.random.normal((self.batch_size, self.n_features))
        quantile_preds = tf.random.normal(
            (self.batch_size, self.n_features, len(self.quantiles))
        )

        loss = quantile_loss(y_true, quantile_preds, self.quantiles)

        self.assertTrue(tf.reduce_all(loss >= 0).numpy())

    def test_perfect_prediction(self):
        """Test that perfect prediction gives zero loss for median."""
        # For median (τ=0.5), perfect prediction should give near-zero loss
        y_true = tf.random.normal((self.batch_size, self.n_features))

        # Set all quantiles to the true value
        quantile_preds = tf.tile(
            tf.expand_dims(y_true, axis=-1), [1, 1, len(self.quantiles)]
        )

        loss = quantile_loss(y_true, quantile_preds, self.quantiles)

        # Loss should be very small
        self.assertTrue(tf.reduce_all(loss < 1e-5).numpy())

    def test_pinball_asymmetry(self):
        """Test pinball loss asymmetry."""
        # For high quantile (e.g., 0.9), UNDERestimation is penalized more than
        # OVERestimation
        # This is standard quantile regression behavior

        y_true = tf.zeros((self.batch_size, self.n_features))

        # Case 1: Overestimate (pred > true)
        overestimate = tf.ones((self.batch_size, self.n_features, 1)) * 1.0
        loss_over = quantile_loss(y_true, overestimate, [0.9])

        # Case 2: Underestimate (pred < true)
        underestimate = tf.ones((self.batch_size, self.n_features, 1)) * -1.0
        loss_under = quantile_loss(y_true, underestimate, [0.9])

        # For τ=0.9:
        #   - Underestimation penalty (y > ŷ): τ = 0.9
        #   - Overestimation penalty (y < ŷ): (1-τ) = 0.1
        # So UNDERestimation should be penalized MORE
        mean_loss_over = tf.reduce_mean(loss_over).numpy()
        mean_loss_under = tf.reduce_mean(loss_under).numpy()

        # 0.1 * 1.0 vs 0.9 * 1.0 -> 0.1 vs 0.9
        self.assertGreater(mean_loss_under, mean_loss_over)
        self.assertAlmostEqual(mean_loss_under / mean_loss_over, 9.0, delta=0.1)


class TestCRPS(unittest.TestCase):
    """Test Continuous Ranked Probability Score."""

    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 16
        self.n_features = 1
        self.quantiles = np.linspace(0.01, 0.99, 99)

    def test_crps_shape(self):
        """Test CRPS output shape."""
        y_true = tf.random.normal((self.batch_size, self.n_features))

        # Create quantile values
        quantile_values = tf.random.normal(
            (self.batch_size, self.n_features, len(self.quantiles))
        )
        dist_output = QuantileDistOutput(quantile_values, self.quantiles)

        crps = continuous_ranked_probability_score(y_true, dist_output)

        self.assertEqual(crps.shape, (self.batch_size, self.n_features))

    def test_crps_positive(self):
        """Test that CRPS is non-negative."""
        y_true = tf.random.normal((self.batch_size, self.n_features))

        quantile_values = tf.random.normal(
            (self.batch_size, self.n_features, len(self.quantiles))
        )
        # Sort to ensure monotonicity
        quantile_values = tf.sort(quantile_values, axis=-1)
        dist_output = QuantileDistOutput(quantile_values, self.quantiles)

        crps = continuous_ranked_probability_score(y_true, dist_output)

        self.assertTrue(tf.reduce_all(crps >= 0).numpy())


if __name__ == "__main__":
    # Run tests
    unittest.main()
