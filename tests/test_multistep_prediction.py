"""
Tests for multi-step prediction behavior in MultiGranularityAttention model.

These tests verify that predictions differ across forecast horizon steps,
which is essential for meaningful multi-step forecasting.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402
import tensorflow as tf  # noqa: E402

from models.multi_granularity_attention import MultiGranularityAttention  # noqa: E402


class TestMultiStepPredictions:
    """Tests for multi-step prediction functionality."""

    def test_predictions_differ_across_horizon_distributional(self):
        """
        Verify predictions are different for different horizon steps (distributional
        mode).

        BUG: Without positional encoding, all horizon steps receive identical input,
        resulting in identical predictions. This test should FAIL before the fix.
        """
        # Create model with multiple horizon steps
        model = MultiGranularityAttention(
            granularities=["1m", "1h"],
            attention_dim=64,
            hidden_units=[64, 32],
            forecast_horizon=5,  # Multiple steps
            output_dim=4,  # OHLC
            dropout=0.1,
            use_distributional=True,
            quantiles=[0.1, 0.25, 0.5, 0.75, 0.9],
        )

        # Create sample input
        batch_size = 8
        sample_input = {
            "1m": tf.random.normal((batch_size, 120, 4)),
            "1h": tf.random.normal((batch_size, 24, 4)),
        }

        # Build model
        _ = model(sample_input, training=False)

        # Get predictions
        predictions = model(sample_input, training=False)

        # Shape check: (batch, horizon=5, features=4, quantiles=5)
        assert predictions.shape == (
            batch_size,
            5,
            4,
            5,
        ), f"Expected shape (8, 5, 4, 5), got {predictions.shape}"

        # Check that predictions differ across horizon steps
        # Compare first step vs last step for each sample
        step1 = predictions[:, 0, :, :]  # (batch, features, quantiles)
        step5 = predictions[:, 4, :, :]  # (batch, features, quantiles)

        # Calculate mean absolute difference
        differences = tf.abs(step1 - step5)
        mean_diff = tf.reduce_mean(differences).numpy()

        # With the bug, predictions are identical (diff ~0)
        # With the fix, predictions should differ significantly
        assert mean_diff > 0.01, (
            "Predictions across horizon steps are nearly identical (mean "
            f"diff={mean_diff:.6f}). "
            "This indicates the bug where all steps receive identical input."
        )

    def test_predictions_differ_across_horizon_point_estimate(self):
        """
        Verify predictions differ across horizon steps (point estimate mode).
        """
        model = MultiGranularityAttention(
            granularities=["1m"],
            attention_dim=64,
            hidden_units=[64, 32],
            forecast_horizon=3,
            output_dim=1,  # Single feature
            dropout=0.1,
            use_distributional=False,  # Point estimates
            quantiles=None,
        )

        batch_size = 4
        sample_input = {"1m": tf.random.normal((batch_size, 60, 1))}

        # Build model
        _ = model(sample_input, training=False)

        # Get predictions
        predictions = model(sample_input, training=False)

        # Shape check: (batch, horizon=3, features=1)
        assert predictions.shape == (batch_size, 3, 1)

        # Check differences
        step1 = predictions[:, 0, :]
        step3 = predictions[:, 2, :]

        differences = tf.abs(step1 - step3)
        mean_diff = tf.reduce_mean(differences).numpy()

        assert mean_diff > 0.01, (
            "Point estimate predictions are identical across horizon "
            f"(diff={mean_diff:.6f})"
        )

    def test_position_embeddings_exist_and_trainable(self):
        """
        Verify that position embeddings are added to the model and are trainable.

        This test will FAIL before the fix is implemented.
        """
        model = MultiGranularityAttention(
            granularities=["1m"],
            attention_dim=64,
            hidden_units=[64, 32],
            forecast_horizon=5,
            output_dim=4,
            dropout=0.1,
            use_distributional=True,
            quantiles=[0.5],
        )

        # Build model
        sample_input = {"1m": tf.random.normal((2, 60, 4))}
        _ = model(sample_input, training=False)

        # Check for position embeddings in trainable weights
        weight_names = [w.name for w in model.trainable_weights]

        has_position_embeddings = any(
            "position_embedding" in name.lower() for name in weight_names
        )

        assert has_position_embeddings, (
            "Model does not have position embeddings. This is required for "
            "multi-step predictions to differ across horizon steps."
        )

    def test_prediction_shapes_unchanged(self):
        """
        Ensure fix doesn't break output shapes.
        """
        model = MultiGranularityAttention(
            granularities=["1m", "1h"],
            attention_dim=64,
            hidden_units=[64, 32],
            forecast_horizon=3,
            output_dim=5,
            dropout=0.1,
            use_distributional=True,
            quantiles=[0.1, 0.5, 0.9],
        )

        batch_size = 4
        sample_input = {
            "1m": tf.random.normal((batch_size, 120, 5)),
            "1h": tf.random.normal((batch_size, 24, 5)),
        }

        predictions = model(sample_input, training=False)

        expected_shape = (batch_size, 3, 5, 3)  # (batch, horizon, features, quantiles)
        assert predictions.shape == expected_shape, (
            f"Expected shape {expected_shape}, got {predictions.shape}"
        )

    def test_predictions_vary_with_different_inputs(self):
        """
        Verify that different inputs produce different outputs (sanity check).
        """
        model = MultiGranularityAttention(
            granularities=["1m"],
            attention_dim=64,
            hidden_units=[64, 32],
            forecast_horizon=3,
            output_dim=1,
            dropout=0.1,
            use_distributional=True,
            quantiles=[0.5],
        )

        # Build model
        input1 = {"1m": tf.random.normal((2, 60, 1))}
        _ = model(input1, training=False)

        # Two very different inputs (large difference in mean)
        input1 = {"1m": tf.random.normal((2, 60, 1), mean=10.0, stddev=1.0, seed=42)}
        input2 = {"1m": tf.random.normal((2, 60, 1), mean=-10.0, stddev=1.0, seed=43)}

        pred1 = model(input1, training=False)
        pred2 = model(input2, training=False)

        # Predictions should be different (relaxed threshold for untrained model)
        diff = tf.reduce_mean(tf.abs(pred1 - pred2)).numpy()
        assert diff > 0.001, (
            f"Vastly different inputs produce identical outputs (diff={diff:.6f})"
        )


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
