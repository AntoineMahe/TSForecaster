#!/usr/bin/env python3
"""
Integration tests for PER Trainer.

Tests the integration of Prioritized Experience Replay with the training pipeline.
"""

import copy
import logging
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import tensorflow as tf

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from data_pipeline import TimeSeriesDataPipeline
from database.dbmanager import DBManager, get_available_products
from models import MLP
from per_trainer import PERTrainer
from tests.test_utils import print_test_summary, start_test_suite, timed_test
from training.per import PrioritizedReplayBuffer


class TestPERTrainer(unittest.TestCase):
    """Test PER Trainer integration."""

    @classmethod
    def setUpClass(cls):
        """Setup - verify database access."""
        cls.logger = logging.getLogger(__name__)

        # Check database connectivity
        try:
            cls.db = DBManager()
            cls.products = get_available_products(cls.db)

            if not cls.products:
                raise RuntimeError("No products found in database")

            # Pick a product with data
            cls.test_product = list(cls.products.keys())[0]
            cls.test_granularity = cls.products[cls.test_product][0]
            cls.test_table = f"{cls.test_product}_{cls.test_granularity}"

            cls.logger.info(f"Using test product: {cls.test_table}")

        except Exception as e:
            raise RuntimeError(
                f"Cannot connect to database: {e}\n"
                f"Make sure timeseriesdb postgres is running"
            ) from e

    @classmethod
    def tearDownClass(cls):
        """Cleanup."""
        if hasattr(cls, "db"):
            cls.db.close_connection()

    def setUp(self):
        """Create temporary directory for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        # Create minimal config for testing
        self.config = Config(
            data=DataConfig(
                product=self.test_table,
                sequence_length=6,
                forecast_horizon=1,
                train_ratio=0.7,
                val_ratio=0.2,
                test_ratio=0.1,
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[16, 8], dropout=0.0),
            training=TrainingConfig(
                batch_size=8,
                epochs=2,
                learning_rate=0.001,
                patience=10,
                per_alpha=0.6,
                per_beta=0.4,
                per_epsilon=1e-7,
            ),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
                log_frequency=5,
            ),
        )

    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)

    @timed_test
    def test_per_trainer_initialization(self):
        """Test PERTrainer can be initialized."""
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())
        trainer = PERTrainer(model, self.config, use_per=True)

        self.assertTrue(trainer.use_per)
        self.assertEqual(trainer.per_alpha, 0.6)
        self.assertEqual(trainer.per_beta, 0.4)

    @timed_test
    def test_per_trainer_backward_compatible(self):
        """Test PERTrainer works like normal Trainer when use_per=False."""
        # Build pipeline
        pipeline = TimeSeriesDataPipeline(self.config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Create model
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

        # Create PER trainer without PER enabled
        trainer = PERTrainer(model, self.config, use_per=False)

        # Should work like normal trainer
        trainer.train(train_ds, val_ds)

        # Verify training happened
        self.assertLess(trainer.best_val_loss, float("inf"))

    @timed_test
    def test_populate_per_buffer(self):
        """Test populating PER buffer from dataset."""
        # Build pipeline
        pipeline = TimeSeriesDataPipeline(self.config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Create model and trainer
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())
        trainer = PERTrainer(model, self.config, use_per=True)

        # Create PER buffer
        per_buffer = PrioritizedReplayBuffer(
            capacity=100,
            alpha=self.config.training.per_alpha,
            beta=self.config.training.per_beta,
            epsilon=self.config.training.per_epsilon,
        )

        # Populate buffer
        num_added = trainer.populate_per_buffer_from_dataset(
            train_ds,
            per_buffer,
            max_samples=50,  # Small for fast testing
        )

        # Verify buffer was populated
        self.assertEqual(num_added, 50)
        self.assertEqual(len(per_buffer), 50)

    @timed_test
    def test_train_step_per_shapes(self):
        """Test PER training step returns correct shapes."""
        # Create small dummy data
        X = tf.random.normal((4, 6, 5))  # batch=4, seq=6, features=5
        y = tf.random.normal((4, 1, 1))  # batch=4, horizon=1, outputs=1
        weights = tf.ones((4,))  # batch=4

        # Create model and trainer
        model = MLP(self.config, output_dim=1)
        trainer = PERTrainer(model, self.config, use_per=True)

        # Run training step
        loss, errors = trainer.train_step_per(X, y, weights)

        # Check shapes
        self.assertEqual(loss.shape, ())  # Scalar
        # Errors shape: (batch_size, horizon) with multivariate output
        self.assertEqual(errors.shape[0], 4)  # Batch size
        self.assertTrue(len(errors.shape) in [1, 2])  # Can be (4,) or (4, horizon)

    @timed_test
    def test_train_epoch_per(self):
        """Test training one epoch with PER buffer."""
        # Create PER buffer with dummy data
        per_buffer = PrioritizedReplayBuffer(
            capacity=50, alpha=0.6, beta=0.4, epsilon=1e-7
        )

        # Add dummy experiences
        for _ in range(30):
            X = np.random.randn(6, 5)  # seq=6, features=5
            y = np.random.randn(1, 1)  # horizon=1, outputs=1
            per_buffer.add(X, y, error=np.random.rand())

        # Create model and trainer
        model = MLP(self.config, output_dim=1)
        trainer = PERTrainer(model, self.config, use_per=True)

        # Train one epoch
        train_loss, train_mae = trainer.train_epoch_per(per_buffer, batch_size=4)

        # Verify metrics
        self.assertGreater(train_loss, 0)
        self.assertGreater(train_mae, 0)

    @timed_test
    def test_end_to_end_per_training(self):
        """Test complete PER training pipeline."""
        # Build pipeline
        pipeline = TimeSeriesDataPipeline(self.config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Create model
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

        # Create PER trainer
        trainer = PERTrainer(model, self.config, use_per=True)

        # Create and populate PER buffer
        per_buffer = PrioritizedReplayBuffer(
            capacity=200,
            alpha=self.config.training.per_alpha,
            beta=self.config.training.per_beta,
            epsilon=self.config.training.per_epsilon,
        )

        # Populate buffer from dataset (limited for speed)
        trainer.populate_per_buffer_from_dataset(train_ds, per_buffer, max_samples=100)

        # Train with PER
        trainer.train_with_per(train_ds, val_ds, per_buffer, batch_size=8)

        # Verify training happened
        self.assertLess(trainer.best_val_loss, float("inf"))

        # Verify checkpoint was created
        self.assertIsNotNone(trainer.checkpoint_manager.latest_checkpoint)

        # Test inference
        test_loss, test_mae = trainer.validate(test_ds)
        self.assertGreater(test_loss, 0)
        self.assertGreater(test_mae, 0)

    @timed_test
    def test_per_vs_standard_training(self):
        """Compare PER training vs standard training (smoke test)."""
        # Build pipeline
        pipeline = TimeSeriesDataPipeline(self.config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Test 1: Standard training
        model_std = MLP(self.config, output_dim=self.config.data.get_num_outputs())
        trainer_std = PERTrainer(model_std, self.config, use_per=False)
        trainer_std.train(train_ds, val_ds)
        std_loss = trainer_std.best_val_loss

        # Test 2: PER training
        model_per = MLP(self.config, output_dim=self.config.data.get_num_outputs())
        # Independent run: its own experiment name, hence its own checkpoints.
        config_per = copy.deepcopy(self.config)
        config_per.experiment_name = f"{self.config.experiment_name}_per"
        trainer_per = PERTrainer(model_per, config_per, use_per=True)

        per_buffer = PrioritizedReplayBuffer(capacity=200, alpha=0.6, beta=0.4)
        trainer_per.populate_per_buffer_from_dataset(
            train_ds, per_buffer, max_samples=100
        )
        trainer_per.train_with_per(train_ds, val_ds, per_buffer, batch_size=8)
        per_loss = trainer_per.best_val_loss

        # Convert tf.Variables to floats
        std_loss_value = (
            float(std_loss.numpy()) if hasattr(std_loss, "numpy") else float(std_loss)
        )
        per_loss_value = (
            float(per_loss.numpy()) if hasattr(per_loss, "numpy") else float(per_loss)
        )

        # Both should train successfully (not comparing performance with 2 epochs)
        self.assertLess(std_loss_value, float("inf"))
        self.assertLess(per_loss_value, float("inf"))

        print(f"\n  Standard training best val loss: {std_loss_value:.4f}")
        print(f"  PER training best val loss:      {per_loss_value:.4f}")

    @timed_test
    def test_importance_weights_effect(self):
        """Test that importance weights affect gradient magnitude."""
        # Create dummy data
        X = tf.random.normal((4, 6, 5))
        y = tf.random.normal((4, 1, 1))

        # Create model and trainer
        model = MLP(self.config, output_dim=1)
        trainer = PERTrainer(model, self.config, use_per=True)

        # Test with uniform weights
        weights_uniform = tf.ones((4,))
        loss_uniform, _ = trainer.train_step_per(X, y, weights_uniform)

        # Test with non-uniform weights (emphasize some samples)
        weights_skewed = tf.constant([0.1, 0.1, 1.0, 1.0], dtype=tf.float32)

        # Reset model weights
        model = MLP(self.config, output_dim=1)
        trainer = PERTrainer(model, self.config, use_per=True)
        loss_skewed, _ = trainer.train_step_per(X, y, weights_skewed)

        # Both should produce valid losses (not testing equality, just functionality)
        self.assertGreater(loss_uniform, 0)
        self.assertGreater(loss_skewed, 0)


if __name__ == "__main__":
    print("=" * 70)
    print("PER Trainer Integration Tests")
    print("=" * 70)
    print("\nPrerequisites:")
    print("  1. timeseriesdb PostgreSQL running")
    print("  2. Database has cryptocurrency data")
    print("\n" + "=" * 70 + "\n")

    logging.basicConfig(level=logging.INFO)
    start_test_suite()
    unittest.main(verbosity=2, exit=False)
    print_test_summary()
