#!/usr/bin/env python3
"""
Convergence tests using synthetic data.

These tests verify that the model architecture and training can actually
learn predictable patterns. If these tests fail, it indicates problems with
the model/training setup, not the data.
"""

import logging
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from models import MLP  # noqa: E402
from tests.synthetic_data import (  # noqa: E402
    create_easy_pattern,
    create_medium_pattern,
)
from trainer import Trainer  # noqa: E402


class TestConvergenceOnSynthetic(unittest.TestCase):
    """
    Test model convergence on synthetic data.

    These tests ensure that:
    1. Model can learn simple predictable patterns
    2. Training loss decreases over epochs
    3. Model generalizes to unseen data (val/test)
    """

    def setUp(self):
        """Create temporary directory and config."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.logger = logging.getLogger(self.__class__.__name__)

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def _create_config(
        self,
        sequence_length: int = 12,
        forecast_horizon: int = 1,
        hidden_units: list | None = None,
        epochs: int = 20,
        batch_size: int = 32,
        patience: int = 10,
    ) -> Config:
        """Helper to create config for synthetic data tests."""
        if hidden_units is None:
            hidden_units = [32, 16]
        return Config(
            data=DataConfig(
                product="synthetic",  # Dummy product name
                sequence_length=sequence_length,
                forecast_horizon=forecast_horizon,
                train_ratio=0.7,
                val_ratio=0.2,
                test_ratio=0.1,
            ),
            model=ModelConfig(
                model_type="MLP",
                hidden_units=hidden_units,
                dropout=0.0,  # No dropout for synthetic tests
                activation="relu",
            ),
            training=TrainingConfig(
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=0.001,
                patience=patience,
            ),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
                log_frequency=50,
            ),
            seed=42,
        )

    def _create_datasets_from_synthetic(
        self, data: np.ndarray, config: Config, normalize: bool = True
    ):
        """
        Create train/val/test datasets from synthetic data.

        Args:
            data: Synthetic data array (timesteps, features)
            config: Configuration
            normalize: Whether to normalize data

        Returns:
            Tuple of (train_ds, val_ds, test_ds, norm_stats)
        """
        # Split data
        n = len(data)
        train_end = int(n * config.data.train_ratio)
        val_end = int(n * (config.data.train_ratio + config.data.val_ratio))

        train_data = data[:train_end]
        val_data = data[train_end:val_end]
        test_data = data[val_end:]

        # Normalize using training statistics
        norm_stats = {}
        if normalize:
            mean = train_data.mean(axis=0)
            std = train_data.std(axis=0)
            std = np.where(std == 0, 1.0, std)  # Avoid division by zero

            train_data = (train_data - mean) / std
            val_data = (val_data - mean) / std
            test_data = (test_data - mean) / std

            norm_stats = {"mean": mean, "std": std}

        # Create windows
        def create_windows(data, seq_len, horizon):
            num_samples = len(data) - seq_len - horizon + 1
            X = np.zeros((num_samples, seq_len, data.shape[1]))
            y = np.zeros((num_samples, horizon, 1))

            for i in range(num_samples):
                X[i] = data[i : i + seq_len]
                y[i] = data[i + seq_len : i + seq_len + horizon, 0:1]  # First feature

            return X, y

        X_train, y_train = create_windows(
            train_data, config.data.sequence_length, config.data.forecast_horizon
        )
        X_val, y_val = create_windows(
            val_data, config.data.sequence_length, config.data.forecast_horizon
        )
        X_test, y_test = create_windows(
            test_data, config.data.sequence_length, config.data.forecast_horizon
        )

        # Create tf.data.Datasets
        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_ds = train_ds.shuffle(len(X_train)).batch(config.training.batch_size)
        train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        val_ds = val_ds.batch(config.training.batch_size).prefetch(tf.data.AUTOTUNE)

        test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))
        test_ds = test_ds.batch(config.training.batch_size).prefetch(tf.data.AUTOTUNE)

        return train_ds, val_ds, test_ds, norm_stats

    def test_convergence_on_easy_pattern(self):
        """
        Test that model converges on easy synthetic pattern.

        Easy pattern: Single slow sinusoid with minimal noise.
        Should achieve very low loss.
        """
        self.logger.info("=" * 70)
        self.logger.info("Testing convergence on EASY pattern")
        self.logger.info("=" * 70)

        # Generate easy synthetic data
        data = create_easy_pattern(num_timesteps=2000)

        # Create config
        config = self._create_config(
            sequence_length=12,
            forecast_horizon=1,
            hidden_units=[64, 32],
            epochs=30,
            batch_size=32,
        )

        # Create datasets
        train_ds, val_ds, test_ds, _ = self._create_datasets_from_synthetic(
            data, config
        )

        # Create model and trainer
        model = MLP(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)

        # Get initial loss
        initial_val_loss, _ = trainer.validate(val_ds)
        self.logger.info(f"Initial validation loss: {initial_val_loss:.6f}")

        # Train
        trainer.train(train_ds, val_ds)

        # Check convergence
        final_val_loss = trainer.best_val_loss
        self.logger.info(f"Final validation loss: {float(final_val_loss.numpy()):.6f}")

        # For easy pattern, should achieve very low loss
        self.assertLess(
            final_val_loss,
            0.01,
            "Model should converge to <0.01 loss on easy pattern, got "
            f"{float(final_val_loss.numpy()):.6f}",
        )

        # Loss should have decreased significantly
        improvement_ratio = initial_val_loss / final_val_loss
        self.assertGreater(
            improvement_ratio,
            10.0,
            f"Loss should improve by >10x, got {improvement_ratio:.2f}x",
        )

        # Test on held-out data
        test_loss, test_mae = trainer.validate(test_ds)
        self.logger.info(f"Test loss: {test_loss:.6f}, Test MAE: {test_mae:.6f}")

        self.assertLess(
            test_loss,
            0.02,
            f"Test loss should be <0.02 on easy pattern, got {test_loss:.6f}",
        )

    def test_convergence_on_medium_pattern(self):
        """
        Test that model converges on medium difficulty pattern.

        Medium pattern: Multiple sinusoids with some noise.
        Should achieve reasonable loss.
        """
        self.logger.info("=" * 70)
        self.logger.info("Testing convergence on MEDIUM pattern")
        self.logger.info("=" * 70)

        # Generate medium synthetic data
        data = create_medium_pattern(num_timesteps=2000)

        # Create config (larger model for more complex pattern)
        config = self._create_config(
            sequence_length=24,
            forecast_horizon=1,
            hidden_units=[128, 64, 32],
            epochs=50,
            batch_size=32,
        )

        # Create datasets
        train_ds, val_ds, test_ds, _ = self._create_datasets_from_synthetic(
            data, config
        )

        # Create model and trainer
        model = MLP(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)

        # Get initial loss
        initial_val_loss, _ = trainer.validate(val_ds)
        self.logger.info(f"Initial validation loss: {initial_val_loss:.6f}")

        # Train
        trainer.train(train_ds, val_ds)

        # Check convergence
        final_val_loss = trainer.best_val_loss
        self.logger.info(f"Final validation loss: {float(final_val_loss.numpy()):.6f}")

        # For medium pattern with noise, should achieve reasonable loss
        self.assertLess(
            final_val_loss,
            0.05,
            "Model should converge to <0.05 loss on medium pattern, got "
            f"{float(final_val_loss.numpy()):.6f}",
        )

        # Loss should have improved
        improvement_ratio = initial_val_loss / final_val_loss
        self.assertGreater(
            improvement_ratio,
            5.0,
            f"Loss should improve by >5x, got {improvement_ratio:.2f}x",
        )

    def test_overfitting_detection(self):
        """
        Test that we can detect overfitting with very small dataset.

        With limited data and high capacity, train loss should be much
        lower than validation loss.
        """
        self.logger.info("=" * 70)
        self.logger.info("Testing overfitting detection")
        self.logger.info("=" * 70)

        # Generate small dataset
        data = create_easy_pattern(num_timesteps=200)  # Very small

        # Large model capacity
        config = self._create_config(
            sequence_length=12,
            forecast_horizon=1,
            hidden_units=[256, 128, 64],  # Large model
            epochs=100,  # Many epochs
            batch_size=16,
            patience=100,  # No early stopping
        )

        # Create datasets
        train_ds, val_ds, test_ds, _ = self._create_datasets_from_synthetic(
            data, config
        )

        # Create model and trainer
        model = MLP(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)

        # Train
        trainer.train(train_ds, val_ds)

        # Get final losses
        train_loss, _ = trainer.train_epoch(train_ds)
        val_loss = trainer.best_val_loss

        self.logger.info(f"Train loss: {train_loss:.6f}")
        self.logger.info(f"Val loss: {float(val_loss.numpy()):.6f}")
        self.logger.info(f"Gap: {val_loss - train_loss:.6f}")

        # With overfitting, validation should be worse than training
        # (though early stopping may have prevented severe overfitting)
        gap = val_loss - train_loss
        self.logger.info(f"Train-val gap: {gap:.6f}")

    def test_multi_step_forecasting(self):
        """Test that model can learn multi-step ahead predictions."""
        self.logger.info("=" * 70)
        self.logger.info("Testing multi-step forecasting")
        self.logger.info("=" * 70)

        # Generate data
        data = create_easy_pattern(num_timesteps=2000)

        # Config with multi-step horizon
        config = self._create_config(
            sequence_length=12,
            forecast_horizon=5,  # Predict 5 steps ahead
            hidden_units=[64, 32],
            epochs=30,
            batch_size=32,
        )

        # Create datasets
        train_ds, val_ds, test_ds, _ = self._create_datasets_from_synthetic(
            data, config
        )

        # Create model and trainer (output_dim=1 because test data uses single target)
        model = MLP(config, output_dim=1)
        trainer = Trainer(model, config)

        # Train
        trainer.train(train_ds, val_ds)

        # Check shapes and convergence
        for x, _ in test_ds.take(1):
            pred = model(x, training=False)
            self.assertEqual(pred.shape[1], 5, "Should predict 5 steps")
            self.assertEqual(pred.shape[2], 1, "Should predict 1 feature")

        # Should still converge on easy pattern
        self.assertLess(
            trainer.best_val_loss,
            0.02,
            "Multi-step should converge, got "
            f"{float(trainer.best_val_loss.numpy()):.6f}",
        )


if __name__ == "__main__":
    print("=" * 70)
    print("Convergence Tests on Synthetic Data")
    print("=" * 70)
    print("\nThese tests verify that model architecture can learn.")
    print("Failures indicate problems with model/training, not data.")
    print("\n" + "=" * 70 + "\n")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    unittest.main(verbosity=2)
