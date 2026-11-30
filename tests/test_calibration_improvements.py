#!/usr/bin/env python3
"""
Unit tests for calibration improvements.

Tests new features added in feature/calibration-improvements:
1. Quantile crossing penalty
2. Loss-based GRAD sampling
3. Configurable quantiles and crossing penalty weight
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest  # noqa: E402

import tensorflow as tf  # noqa: E402

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from models.distributional.quantile import quantile_loss  # noqa: E402


class TestQuantileCrossingPenalty(unittest.TestCase):
    """Test quantile crossing penalty functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 32
        self.n_features = 5
        self.quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

    def test_no_crossing_no_penalty(self):
        """Test that well-ordered quantiles have zero crossing penalty."""
        # Create properly ordered quantile predictions
        y_true = tf.zeros((self.batch_size, self.n_features))

        # Create predictions where quantiles increase: q_0.05 < q_0.1 < ... < q_0.95
        base_pred = tf.zeros((self.batch_size, self.n_features, 1))
        offsets = tf.constant(
            [[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]], dtype=tf.float32
        )
        quantile_preds = base_pred + offsets  # (batch, features, n_quantiles)

        # Compute loss with and without penalty
        loss_no_penalty = quantile_loss(
            y_true, quantile_preds, self.quantiles, crossing_penalty_weight=0.0
        )
        loss_with_penalty = quantile_loss(
            y_true, quantile_preds, self.quantiles, crossing_penalty_weight=0.1
        )

        # Difference should be negligible (no crossings)
        diff = tf.reduce_mean(loss_with_penalty - loss_no_penalty).numpy()
        self.assertAlmostEqual(diff, 0.0, places=6)

    def test_crossing_adds_penalty(self):
        """Test that crossed quantiles incur penalty."""
        y_true = tf.zeros((self.batch_size, self.n_features))

        # Create crossed predictions (reverse order)
        base_pred = tf.zeros((self.batch_size, self.n_features, 1))
        offsets = tf.constant(
            [[3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]], dtype=tf.float32
        )  # REVERSED
        crossed_preds = base_pred + offsets

        # Compute loss with and without penalty
        loss_no_penalty = quantile_loss(
            y_true, crossed_preds, self.quantiles, crossing_penalty_weight=0.0
        )
        loss_with_penalty = quantile_loss(
            y_true, crossed_preds, self.quantiles, crossing_penalty_weight=0.1
        )

        # Penalty should be added
        diff = tf.reduce_mean(loss_with_penalty - loss_no_penalty).numpy()
        self.assertGreater(diff, 0.0)
        print(f"  Crossing penalty added: {diff:.4f}")

    def test_penalty_weight_scaling(self):
        """Test that penalty scales with weight parameter."""
        y_true = tf.zeros((self.batch_size, self.n_features))

        # Create crossed predictions
        base_pred = tf.zeros((self.batch_size, self.n_features, 1))
        offsets = tf.constant(
            [[3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]], dtype=tf.float32
        )
        crossed_preds = base_pred + offsets

        # Test different penalty weights
        weights = [0.0, 0.1, 0.5, 1.0]
        losses = []
        for weight in weights:
            loss = quantile_loss(
                y_true, crossed_preds, self.quantiles, crossing_penalty_weight=weight
            )
            mean_loss = tf.reduce_mean(loss).numpy()
            losses.append(mean_loss)

        # Losses should increase monotonically with weight
        for i in range(len(losses) - 1):
            self.assertGreater(losses[i + 1], losses[i])

        print(f"  Losses with different weights: {losses}")

    def test_single_quantile_no_penalty(self):
        """Test that single quantile doesn't trigger penalty (edge case)."""
        y_true = tf.zeros((self.batch_size, self.n_features))
        single_quantile_pred = tf.ones((self.batch_size, self.n_features, 1))

        # Should not crash or produce NaN
        loss = quantile_loss(
            y_true, single_quantile_pred, [0.5], crossing_penalty_weight=0.1
        )

        self.assertFalse(tf.reduce_any(tf.math.is_nan(loss)).numpy())
        self.assertTrue(tf.reduce_all(tf.math.is_finite(loss)).numpy())

    def test_partial_crossing(self):
        """Test that partial crossings are penalized proportionally."""
        # Create predictions where only some quantiles cross
        predictions = tf.constant(
            [
                # Sample 1: Well-ordered (no crossing)
                [[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]] * self.n_features,
                # Sample 2: Partial crossing (q[2] > q[3])
                [[-3.0, -2.0, 0.5, 0.0, 1.0, 2.0, 3.0]] * self.n_features,
            ],
            dtype=tf.float32,
        )

        y_true = tf.zeros((2, self.n_features))

        loss_with_penalty = quantile_loss(
            y_true, predictions, self.quantiles, crossing_penalty_weight=0.1
        )

        # Sample 2 should have higher loss than sample 1
        self.assertGreater(loss_with_penalty[1].numpy(), loss_with_penalty[0].numpy())


class TestLossBasedGRAD(unittest.TestCase):
    """Test loss-based GRAD sampling."""

    def setUp(self):
        """Set up test fixtures."""
        # Create minimal config
        self.config = Config(
            data=DataConfig(
                product="test_product",
                sequence_length=10,
                forecast_horizon=1,
                target_columns=["close"],
            ),
            model=ModelConfig(
                model_type="MLP",
                hidden_units=[32],
                use_distributional=True,
                quantiles=[0.1, 0.5, 0.9],
                crossing_penalty_weight=0.1,
            ),
            training=TrainingConfig(
                epochs=1,
                batch_size=32,
                learning_rate=0.001,
                training_scheme="grad",
                superbatch_size=128,
                grad_use_loss_based=True,  # Enable loss-based GRAD
            ),
            logging=LoggingConfig(
                log_dir=Path("logs"), checkpoint_dir=Path("checkpoints")
            ),
        )

    def test_loss_based_method_exists(self):
        """Test that loss-based priority computation method exists."""
        # This would require creating a full trainer with model
        # For now, just verify the config option exists
        self.assertTrue(hasattr(self.config.training, "grad_use_loss_based"))
        self.assertTrue(self.config.training.grad_use_loss_based)

    def test_gradient_based_method_option(self):
        """Test that gradient-based method is still available."""
        config = Config(
            data=DataConfig(
                product="test_product",
                sequence_length=10,
                forecast_horizon=1,
                target_columns=["close"],
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[32]),
            training=TrainingConfig(
                epochs=1,
                batch_size=32,
                training_scheme="grad",
                superbatch_size=128,
                grad_use_loss_based=False,  # Use gradient-based
            ),
            logging=LoggingConfig(
                log_dir=Path("logs"), checkpoint_dir=Path("checkpoints")
            ),
        )

        self.assertFalse(config.training.grad_use_loss_based)


class TestConfigurableQuantiles(unittest.TestCase):
    """Test configurable quantiles and crossing penalty weight."""

    def test_default_quantiles(self):
        """Test default quantiles include 0.05 and 0.95."""
        config = ModelConfig(model_type="MLP", use_distributional=True)

        # Default should include 7 quantiles
        self.assertEqual(len(config.quantiles), 7)
        self.assertIn(0.05, config.quantiles)
        self.assertIn(0.95, config.quantiles)
        self.assertIn(0.5, config.quantiles)  # Median

    def test_custom_quantiles(self):
        """Test custom quantile configuration."""
        custom_quantiles = [0.1, 0.3, 0.5, 0.7, 0.9]
        config = ModelConfig(
            model_type="MLP", use_distributional=True, quantiles=custom_quantiles
        )

        self.assertEqual(config.quantiles, custom_quantiles)

    def test_default_crossing_penalty_weight(self):
        """Test default crossing penalty weight."""
        config = ModelConfig(model_type="MLP", use_distributional=True)

        # Default is 1.0 (increased from 0.1 for better quantile ordering)
        self.assertEqual(config.crossing_penalty_weight, 1.0)

    def test_custom_crossing_penalty_weight(self):
        """Test custom crossing penalty weight."""
        config = ModelConfig(
            model_type="MLP", use_distributional=True, crossing_penalty_weight=0.5
        )

        self.assertEqual(config.crossing_penalty_weight, 0.5)

    def test_disable_crossing_penalty(self):
        """Test disabling crossing penalty."""
        config = ModelConfig(
            model_type="MLP", use_distributional=True, crossing_penalty_weight=0.0
        )

        self.assertEqual(config.crossing_penalty_weight, 0.0)


if __name__ == "__main__":
    unittest.main()
