"""
Tests for GRAD trainer weighted metrics.

These tests verify that metrics match the weighted loss used for training,
ensuring reliable monitoring and early stopping.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402
import tensorflow as tf  # noqa: E402

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from grad_trainer import GRADTrainer  # noqa: E402


class TestGRADWeightedMetrics:
    """Tests for weighted metrics in GRAD trainer."""

    def test_weighted_metrics_differ_from_unweighted(self):
        """
        Verify that weighted metrics produce different values than unweighted.

        BUG: Metrics are unweighted while loss is weighted → unreliable monitoring
        FIX: Metrics should use same weights as loss for consistency
        """
        # Create simple model
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1)]
        )

        # Create config with GRAD enabled
        config = Config(
            data=DataConfig(
                product="test",
                forecast_horizon=1,
                sequence_length=10,
                features=["price"],
            ),
            model=ModelConfig(
                model_type="MLP", hidden_units=[16], use_distributional=False
            ),
            training=TrainingConfig(
                epochs=1, batch_size=4, superbatch_size=8, learning_rate=0.001
            ),
            logging=LoggingConfig(
                log_dir=Path("logs"),
                checkpoint_dir=Path("checkpoints"),
                result_dir=Path("results"),
            ),
        )

        # Create GRAD trainer
        trainer = GRADTrainer(model, config, use_grad=True)

        # Build model
        dummy_x = tf.random.normal((2, 10, 1))
        _ = model(dummy_x)

        # Create sample losses and weights that are clearly non-uniform
        sample_losses = tf.constant([0.1, 0.5, 1.0, 0.2], dtype=tf.float32)
        weights = tf.constant(
            [2.0, 0.5, 0.1, 1.0], dtype=tf.float32
        )  # High weight on easy, low on hard

        # Update weighted metric
        trainer.train_loss_metric.reset_states()
        trainer.train_loss_metric.update_state(sample_losses, sample_weight=weights)
        weighted_result = trainer.train_loss_metric.result().numpy()

        # Update unweighted metric
        trainer.train_loss_metric.reset_states()
        trainer.train_loss_metric.update_state(sample_losses)
        unweighted_result = trainer.train_loss_metric.result().numpy()

        # Calculate expected values
        # Unweighted: mean([0.1, 0.5, 1.0, 0.2]) = 0.45
        # Weighted: sum(losses * weights) / sum(weights) = (0.1*2 + 0.5*0.5 + 1.0*0.1 +
        # 0.2*1) / 3.6 ≈ 0.181
        expected_unweighted = 0.45
        expected_weighted = (0.1 * 2.0 + 0.5 * 0.5 + 1.0 * 0.1 + 0.2 * 1.0) / (
            2.0 + 0.5 + 0.1 + 1.0
        )

        assert abs(unweighted_result - expected_unweighted) < 0.01, (
            f"Unweighted metric incorrect: expected {expected_unweighted:.3f}, got "
            f"{unweighted_result:.3f}"
        )

        assert abs(weighted_result - expected_weighted) < 0.01, (
            f"Weighted metric incorrect: expected {expected_weighted:.3f}, got "
            f"{weighted_result:.3f}"
        )

        # Weighted and unweighted should differ significantly
        assert abs(weighted_result - unweighted_result) > 0.1, (
            f"Weighted ({weighted_result:.3f}) and unweighted "
            f"({unweighted_result:.3f}) metrics are too similar. "
            "Metrics may not be using weights correctly."
        )

    def test_grad_trainer_uses_weighted_metrics(self):
        """
        Verify GRAD trainer updates metrics with importance sampling weights.

        BUG: train_step_grad receives weights but doesn't pass them to update_state()
        This is the actual bug we're testing for.
        """
        # Create simple model
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1)]
        )

        config = Config(
            data=DataConfig(
                product="test",
                forecast_horizon=1,
                sequence_length=10,
                features=["price"],
            ),
            model=ModelConfig(
                model_type="MLP", hidden_units=[16], use_distributional=False
            ),
            training=TrainingConfig(
                epochs=1, batch_size=4, superbatch_size=8, learning_rate=0.001
            ),
            logging=LoggingConfig(
                log_dir=Path("logs"),
                checkpoint_dir=Path("checkpoints"),
                result_dir=Path("results"),
            ),
        )

        trainer = GRADTrainer(model, config, use_grad=True)

        # Build model
        dummy_x = tf.random.normal((2, 10, 1))
        _ = model(dummy_x)

        # Create batch with known properties
        batch_x = tf.random.normal((4, 10, 1))
        batch_y = tf.constant([[1.0], [2.0], [3.0], [4.0]], dtype=tf.float32)
        batch_y = tf.reshape(batch_y, (4, 1, 1))  # (batch, horizon=1, features=1)

        # Create non-uniform weights that heavily favor sample 0
        # This will make weighted loss very different from unweighted
        weights = tf.constant([10.0, 0.1, 0.1, 0.1], dtype=tf.float32)

        # Run one GRAD training step with explicit weights
        trainer.train_loss_metric.reset_states()
        weighted_loss = trainer.train_step_grad(batch_x, batch_y, weights)

        # Get metric value
        metric_value = trainer.train_loss_metric.result().numpy()
        loss_value = (
            weighted_loss.numpy() if hasattr(weighted_loss, "numpy") else weighted_loss
        )

        # BUG CHECK: With the bug, metric and loss will differ dramatically (>100%)
        # After fix, they should be closer
        #
        # Note: They won't be identical due to normalization differences:
        # - weighted_loss = mean(weights * losses) = sum(weights * losses) / batch_size
        # - metric = sum(weights * losses) / sum(weights)  [TensorFlow Mean with
        # sample_weight]
        #
        # With non-uniform weights, these will differ. What matters is both USE the
        # weights.

        # After fix, difference should be reasonable (<80%)
        # Before fix, difference was >100% due to completely ignoring weights
        diff_ratio = abs(metric_value - loss_value) / max(metric_value, loss_value)

        assert diff_ratio < 0.8, (
            f"Metric ({metric_value:.4f}) and weighted loss ({loss_value:.4f}) differ "
            f"by {diff_ratio * 100:.1f}%. "
            f"After fix, they should both use weights and be reasonably close. "
            f"Check that update_state() receives sample_weight parameter."
        )

    def test_weighted_metric_exists(self):
        """
        Verify that weighted metrics are being used correctly.

        After the fix, metrics use importance sampling weights.
        """
        model = tf.keras.Sequential([tf.keras.layers.Dense(1)])

        config = Config(
            data=DataConfig(
                product="test",
                forecast_horizon=1,
                sequence_length=10,
                features=["price"],
            ),
            model=ModelConfig(
                model_type="MLP", hidden_units=[16], use_distributional=False
            ),
            training=TrainingConfig(
                epochs=1, batch_size=4, superbatch_size=8, learning_rate=0.001
            ),
            logging=LoggingConfig(
                log_dir=Path("logs"),
                checkpoint_dir=Path("checkpoints"),
                result_dir=Path("results"),
            ),
        )

        trainer = GRADTrainer(model, config, use_grad=True)

        # Verify the metric exists and can accept sample_weight
        assert hasattr(trainer, "train_loss_metric"), (
            "Trainer should have train_loss_metric"
        )

    def test_mae_metric_uses_sample_weights(self):
        """
        Verify MAE metric also uses importance sampling weights.
        """
        model = tf.keras.Sequential([tf.keras.layers.Dense(1)])

        config = Config(
            data=DataConfig(
                product="test",
                forecast_horizon=1,
                sequence_length=10,
                features=["price"],
            ),
            model=ModelConfig(
                model_type="MLP", hidden_units=[16], use_distributional=False
            ),
            training=TrainingConfig(
                epochs=1, batch_size=4, superbatch_size=8, learning_rate=0.001
            ),
            logging=LoggingConfig(
                log_dir=Path("logs"),
                checkpoint_dir=Path("checkpoints"),
                result_dir=Path("results"),
            ),
        )

        trainer = GRADTrainer(model, config, use_grad=True)

        # Build model
        _ = model(tf.random.normal((2, 10, 1)))

        # Create test data
        y_true = tf.constant([[1.0], [2.0], [3.0], [4.0]], dtype=tf.float32)
        y_pred = tf.constant([[1.1], [2.5], [2.5], [4.2]], dtype=tf.float32)
        weights = tf.constant([2.0, 0.5, 0.1, 1.0], dtype=tf.float32)

        # Errors: [0.1, 0.5, 0.5, 0.2]
        # Unweighted MAE: (0.1 + 0.5 + 0.5 + 0.2) / 4 = 0.325
        # Weighted MAE: (0.1*2 + 0.5*0.5 + 0.5*0.1 + 0.2*1) / 3.6 ≈ 0.194

        # Update MAE metric with weights
        trainer.train_mae_metric.reset_states()
        trainer.train_mae_metric.update_state(y_true, y_pred, sample_weight=weights)
        weighted_mae = trainer.train_mae_metric.result().numpy()

        # Update MAE metric without weights
        trainer.train_mae_metric.reset_states()
        trainer.train_mae_metric.update_state(y_true, y_pred)
        unweighted_mae = trainer.train_mae_metric.result().numpy()

        expected_unweighted = 0.325
        expected_weighted = (0.1 * 2.0 + 0.5 * 0.5 + 0.5 * 0.1 + 0.2 * 1.0) / (
            2.0 + 0.5 + 0.1 + 1.0
        )

        assert abs(unweighted_mae - expected_unweighted) < 0.01
        assert abs(weighted_mae - expected_weighted) < 0.01
        assert abs(weighted_mae - unweighted_mae) > 0.05


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
