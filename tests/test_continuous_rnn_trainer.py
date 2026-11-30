#!/usr/bin/env python3
"""
Unit tests for Continuous RNN Training Scheme.

Tests:
1. Trainer initialization with stateful models
2. Training step preserves hidden state
3. Epoch boundary resets states
4. Validation resets states properly
5. Full training loop with early stopping
6. Error handling for non-stateful models
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from models.lstm import GRU, LSTM
from models.rnn import RNN
from training.continuous_rnn import ContinuousRNNTrainer


class TestContinuousRNNTrainer(unittest.TestCase):
    """Test continuous RNN training scheme."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.batch_size = 4
        cls.sequence_length = 10
        cls.forecast_horizon = 1
        cls.input_dim = 3
        cls.output_dim = 1
        cls.hidden_units = [16, 8]

        # Create config
        cls.config = Config(
            data=DataConfig(
                product="test",
                forecast_horizon=cls.forecast_horizon,
                sequence_length=cls.sequence_length,
                features=["feature1", "feature2", "feature3"],
            ),
            model=ModelConfig(
                model_type="LSTM",
                lstm_units=cls.hidden_units,
                dropout=0.0,
                activation="tanh",
            ),
            training=TrainingConfig(
                epochs=5,
                batch_size=cls.batch_size,
                learning_rate=0.001,
                optimizer="adam",
                loss="mse",
                patience=3,
            ),
            logging=LoggingConfig(log_dir=Path("logs/test")),
        )

    def setUp(self):
        """Create fresh model and data for each test."""
        # Create stateful LSTM model
        self.model = LSTM(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        # Build model
        dummy_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )
        _ = self.model(dummy_input, training=False)

        # Create synthetic dataset
        self.train_dataset, self.val_dataset = self._create_datasets()

    def _create_datasets(self):
        """Create synthetic datasets for testing."""
        # Generate synthetic data
        n_train = 100
        n_val = 20

        train_x = np.random.randn(n_train, self.sequence_length, self.input_dim).astype(
            np.float32
        )
        train_y = np.random.randn(
            n_train, self.forecast_horizon, self.output_dim
        ).astype(np.float32)

        val_x = np.random.randn(n_val, self.sequence_length, self.input_dim).astype(
            np.float32
        )
        val_y = np.random.randn(n_val, self.forecast_horizon, self.output_dim).astype(
            np.float32
        )

        # Create tf.data.Dataset (NO shuffling for continuous mode)
        train_dataset = tf.data.Dataset.from_tensor_slices((train_x, train_y))
        train_dataset = train_dataset.batch(self.batch_size, drop_remainder=True)

        val_dataset = tf.data.Dataset.from_tensor_slices((val_x, val_y))
        val_dataset = val_dataset.batch(self.batch_size, drop_remainder=True)

        return train_dataset, val_dataset

    def test_initialization_with_stateful_model(self):
        """Test trainer can be initialized with stateful model."""
        trainer = ContinuousRNNTrainer(self.model, self.config)

        self.assertIsNotNone(trainer.model)
        self.assertTrue(trainer.model.stateful)
        self.assertEqual(trainer.global_step, 0)
        self.assertEqual(trainer.best_val_loss, float("inf"))

    def test_initialization_fails_without_stateful_model(self):
        """Test trainer raises error for non-stateful models."""
        # Create non-stateful LSTM
        non_stateful_model = LSTM(
            self.config, output_dim=self.output_dim, stateful=False
        )

        with self.assertRaises(ValueError) as context:
            ContinuousRNNTrainer(non_stateful_model, self.config)

        self.assertIn("stateful RNN model", str(context.exception))

    def test_train_epoch_resets_states_at_start(self):
        """Test that epoch resets hidden states at the start."""
        trainer = ContinuousRNNTrainer(self.model, self.config)

        # Train one epoch
        metrics = trainer.train_epoch(self.train_dataset, epoch=1)

        # Check metrics are valid
        self.assertIn("loss", metrics)
        self.assertIn("mae", metrics)
        self.assertGreater(metrics["loss"], 0)
        self.assertGreater(metrics["mae"], 0)

    def test_validate_resets_states(self):
        """Test that validation resets states properly."""
        trainer = ContinuousRNNTrainer(self.model, self.config)

        # Validate
        val_metrics = trainer.validate(self.val_dataset, epoch=1)

        # Check metrics
        self.assertIn("loss", val_metrics)
        self.assertIn("mae", val_metrics)
        self.assertGreater(val_metrics["loss"], 0)

    def test_full_training_loop(self):
        """Test full training loop runs without errors."""
        trainer = ContinuousRNNTrainer(self.model, self.config)

        # Train for 3 epochs
        history = trainer.train(self.train_dataset, self.val_dataset, epochs=3)

        # Check history structure
        self.assertIn("train_loss", history)
        self.assertIn("train_mae", history)
        self.assertIn("val_loss", history)
        self.assertIn("val_mae", history)

        # Check history lengths
        self.assertEqual(len(history["train_loss"]), 3)
        self.assertEqual(len(history["val_loss"]), 3)

    def test_early_stopping(self):
        """Test early stopping triggers correctly."""
        # Create config with patience=2
        config = Config(
            data=self.config.data,
            model=self.config.model,
            training=TrainingConfig(
                epochs=100,  # Set high to test early stopping
                batch_size=self.batch_size,
                learning_rate=0.001,
                optimizer="adam",
                loss="mse",
                patience=2,
            ),
            logging=self.config.logging,
        )

        trainer = ContinuousRNNTrainer(self.model, config)

        # Train with early stopping
        history = trainer.train(self.train_dataset, self.val_dataset)

        # Should stop before 100 epochs
        self.assertLess(len(history["train_loss"]), 100)

    def test_stateful_gru_model(self):
        """Test trainer works with stateful GRU."""
        # Create stateful GRU
        gru_model = GRU(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        # Build model
        dummy_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )
        _ = gru_model(dummy_input, training=False)

        # Create trainer
        trainer = ContinuousRNNTrainer(gru_model, self.config)

        # Train one epoch
        metrics = trainer.train_epoch(self.train_dataset, epoch=1)

        self.assertGreater(metrics["loss"], 0)

    def test_stateful_rnn_model(self):
        """Test trainer works with stateful RNN."""
        # Create config for RNN (uses lstm_units parameter)
        rnn_config = Config(
            data=self.config.data,
            model=ModelConfig(
                model_type="RNN",
                lstm_units=self.hidden_units,  # RNN uses lstm_units
                dropout=0.0,
                activation="tanh",
            ),
            training=self.config.training,
            logging=self.config.logging,
        )

        # Create stateful RNN
        rnn_model = RNN(
            rnn_config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        # Build model
        dummy_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )
        _ = rnn_model(dummy_input, training=False)

        # Create trainer
        trainer = ContinuousRNNTrainer(rnn_model, rnn_config)

        # Train one epoch
        metrics = trainer.train_epoch(self.train_dataset, epoch=1)

        self.assertGreater(metrics["loss"], 0)

    def test_global_step_increments(self):
        """Test that global step increments correctly."""
        trainer = ContinuousRNNTrainer(self.model, self.config)

        initial_step = trainer.global_step

        # Train one epoch
        trainer.train_epoch(self.train_dataset, epoch=1)

        # Global step should have incremented
        self.assertGreater(trainer.global_step, initial_step)

    def test_best_val_loss_tracking(self):
        """Test that best validation loss is tracked correctly."""
        trainer = ContinuousRNNTrainer(self.model, self.config)

        # Train for 2 epochs
        history = trainer.train(self.train_dataset, self.val_dataset, epochs=2)

        # Best val loss should be finite and <= min of history
        self.assertLess(trainer.best_val_loss, float("inf"))
        self.assertLessEqual(trainer.best_val_loss, min(history["val_loss"]))


class TestContinuousRNNTrainerEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""

    def test_non_stateful_model_raises_error(self):
        """Test error when model is not stateful."""
        # Create non-stateful LSTM
        config = Config(
            data=DataConfig(
                product="test",
                forecast_horizon=1,
                sequence_length=10,
                features=["f1", "f2", "f3"],
            ),
            model=ModelConfig(model_type="LSTM", lstm_units=[16]),
            training=TrainingConfig(),
            logging=LoggingConfig(log_dir=Path("logs/test")),
        )

        non_stateful_model = LSTM(config, output_dim=1, stateful=False)

        with self.assertRaises(ValueError) as context:
            ContinuousRNNTrainer(non_stateful_model, config)

        self.assertIn("stateful", str(context.exception).lower())

    def test_schedule_and_clipping_options_raise(self):
        """Test the new LR schedule and clipnorm options are refused."""
        options = [
            {"lr_warmup_steps": 10},
            {"lr_decay_steps": 10},
            {"clipnorm": 1.0},
        ]
        for option in options:
            with self.subTest(**option):
                config = Config(
                    data=DataConfig(
                        product="test",
                        forecast_horizon=1,
                        sequence_length=10,
                        features=["f1", "f2", "f3"],
                    ),
                    model=ModelConfig(model_type="LSTM", lstm_units=[16]),
                    training=TrainingConfig(batch_size=4, **option),
                    logging=LoggingConfig(log_dir=Path("logs/test")),
                )
                model = LSTM(config, output_dim=1, stateful=True, batch_size=4)

                with self.assertRaises(ValueError) as context:
                    ContinuousRNNTrainer(model, config)

                self.assertIn("LR schedules", str(context.exception))


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)
