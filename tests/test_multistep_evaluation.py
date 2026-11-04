#!/usr/bin/env python3
"""
Unit tests for multi-step prediction and trajectory evaluation.

Tests:
1. Autoregressive trajectory prediction
2. Direct multi-step prediction
3. Trajectory dataset creation
4. Metrics computation
5. Batch trajectory evaluation
6. Stateful RNN trajectory prediction
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from evaluation.multistep import MultiStepEvaluator, create_trajectory_dataset
from models.lstm import LSTM
from models.mlp import MLP


class TestMultiStepEvaluator(unittest.TestCase):
    """Test multi-step prediction evaluator."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.batch_size = 4
        cls.sequence_length = 10
        cls.forecast_horizon = 5
        cls.trajectory_length = 20
        cls.input_dim = 3
        cls.output_dim = 2

        # Create config
        cls.config = Config(
            data=DataConfig(
                product="test",
                forecast_horizon=cls.forecast_horizon,
                sequence_length=cls.sequence_length,
                features=["f1", "f2", "f3"],
            ),
            model=ModelConfig(
                model_type="MLP", hidden_units=[32, 16], dropout=0.0, activation="relu"
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(log_dir=Path("logs/test")),
        )

    def setUp(self):
        """Create fresh model for each test."""
        # Create MLP model (simpler than RNN for testing)
        self.model = MLP(self.config, output_dim=self.output_dim)

        # Build model
        dummy_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )
        _ = self.model(dummy_input, training=False)

        # Create evaluator
        self.evaluator = MultiStepEvaluator(self.model, self.config)

    def test_evaluator_initialization(self):
        """Test evaluator initializes correctly."""
        self.assertIsNotNone(self.evaluator.model)
        self.assertEqual(self.evaluator.sequence_length, self.sequence_length)
        self.assertEqual(self.evaluator.forecast_horizon, self.forecast_horizon)
        self.assertEqual(self.evaluator.output_dim, self.output_dim)

    def test_predict_trajectory_shape(self):
        """Test trajectory prediction returns correct shape."""
        # Create initial sequence
        initial_seq = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )

        # Predict trajectory
        predictions, metrics = self.evaluator.predict_trajectory(
            initial_sequence=initial_seq, trajectory_length=self.trajectory_length
        )

        # Check shape
        self.assertEqual(
            predictions.shape,
            (self.batch_size, self.trajectory_length, self.output_dim),
        )

    def test_predict_trajectory_with_ground_truth(self):
        """Test trajectory prediction computes metrics with ground truth."""
        # Create data
        initial_seq = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )
        ground_truth = tf.random.normal(
            (self.batch_size, self.trajectory_length, self.output_dim)
        )

        # Predict with ground truth
        predictions, metrics = self.evaluator.predict_trajectory(
            initial_sequence=initial_seq,
            trajectory_length=self.trajectory_length,
            ground_truth=ground_truth,
        )

        # Check metrics exist
        self.assertIsNotNone(metrics)
        self.assertIn("rmse", metrics)
        self.assertIn("mae", metrics)
        self.assertIn("rmse_std", metrics)
        self.assertIn("worst_case_rmse", metrics)

        # Check metric values are valid
        self.assertGreater(metrics["rmse"], 0)
        self.assertGreater(metrics["mae"], 0)

    def test_trajectory_metrics_computation(self):
        """Test trajectory metrics are computed correctly."""
        # Create predictions and ground truth
        predictions = tf.constant(
            [
                [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]],  # Trajectory 1
                [[3.0, 4.0], [3.1, 4.1], [3.2, 4.2]],  # Trajectory 2
            ]
        )
        ground_truth = tf.constant(
            [
                [[1.1, 2.1], [1.2, 2.2], [1.3, 2.3]],  # Close to predictions
                [[3.1, 4.1], [3.2, 4.2], [3.3, 4.3]],
            ]
        )

        metrics = self.evaluator._compute_trajectory_metrics(predictions, ground_truth)

        # RMSE should be small (predictions are close to ground truth)
        self.assertLess(metrics["rmse"], 0.5)
        self.assertLess(metrics["mae"], 0.5)

    def test_create_trajectory_dataset(self):
        """Test trajectory dataset creation."""
        # Create synthetic time series
        n_samples = 200
        x_data = np.random.randn(n_samples, self.input_dim).astype(np.float32)
        y_data = np.random.randn(n_samples, self.output_dim).astype(np.float32)

        # Create dataset
        dataset = create_trajectory_dataset(
            x_data=x_data,
            y_data=y_data,
            sequence_length=self.sequence_length,
            trajectory_length=self.trajectory_length,
            batch_size=self.batch_size,
            stride=5,
        )

        # Get one batch
        for x_batch, y_batch in dataset.take(1):
            # Check shapes
            self.assertEqual(
                x_batch.shape, (self.batch_size, self.sequence_length, self.input_dim)
            )
            self.assertEqual(
                y_batch.shape,
                (self.batch_size, self.trajectory_length, self.output_dim),
            )

    def test_evaluate_on_trajectories(self):
        """Test batch trajectory evaluation."""
        # Create dataset
        n_samples = 200
        x_data = np.random.randn(n_samples, self.input_dim).astype(np.float32)
        y_data = np.random.randn(n_samples, self.output_dim).astype(np.float32)

        dataset = create_trajectory_dataset(
            x_data=x_data,
            y_data=y_data,
            sequence_length=self.sequence_length,
            trajectory_length=self.trajectory_length,
            batch_size=self.batch_size,
        )

        # Evaluate on trajectories
        metrics = self.evaluator.evaluate_on_trajectories(
            dataset=dataset,
            trajectory_length=self.trajectory_length,
            num_trajectories=20,  # Limit for speed
        )

        # Check metrics
        self.assertIn("rmse", metrics)
        self.assertIn("mae", metrics)
        self.assertIn("num_trajectories", metrics)
        self.assertEqual(metrics["num_trajectories"], 20)

    def test_evaluate_direct_multistep(self):
        """Test direct multi-step evaluation."""
        # Create dataset with forecast_horizon length targets
        n_samples = 100
        x_data = np.random.randn(n_samples, self.input_dim).astype(np.float32)
        y_data = np.random.randn(n_samples, self.output_dim).astype(np.float32)

        dataset = create_trajectory_dataset(
            x_data=x_data,
            y_data=y_data,
            sequence_length=self.sequence_length,
            trajectory_length=self.forecast_horizon,  # Match forecast horizon
            batch_size=self.batch_size,
        )

        # Evaluate direct multi-step
        metrics = self.evaluator.evaluate_direct_multistep(
            dataset=dataset, num_batches=3
        )

        # Check metrics
        self.assertIn("rmse", metrics)
        self.assertIn("mae", metrics)
        self.assertIn("forecast_horizon", metrics)
        self.assertEqual(metrics["forecast_horizon"], self.forecast_horizon)


class TestMultiStepWithStatefulRNN(unittest.TestCase):
    """Test multi-step prediction with stateful RNNs."""

    def setUp(self):
        """Create stateful LSTM for testing."""
        self.batch_size = 4
        self.sequence_length = 10
        self.forecast_horizon = 5
        self.trajectory_length = 15
        self.input_dim = 3
        self.output_dim = 2

        config = Config(
            data=DataConfig(
                product="test",
                forecast_horizon=self.forecast_horizon,
                sequence_length=self.sequence_length,
                features=["f1", "f2", "f3"],
            ),
            model=ModelConfig(
                model_type="LSTM", lstm_units=[16, 8], dropout=0.0, activation="tanh"
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(log_dir=Path("logs/test")),
        )

        # Create stateful LSTM
        self.model = LSTM(
            config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        # Build model
        dummy_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )
        _ = self.model(dummy_input, training=False)

        self.evaluator = MultiStepEvaluator(self.model, config)

    def test_stateful_trajectory_prediction(self):
        """Test trajectory prediction with stateful RNN."""
        # Create initial sequence
        initial_seq = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )

        # Predict trajectory with stateful mode
        predictions, metrics = self.evaluator.predict_trajectory(
            initial_sequence=initial_seq,
            trajectory_length=self.trajectory_length,
            use_stateful=True,
        )

        # Check shape
        self.assertEqual(
            predictions.shape,
            (self.batch_size, self.trajectory_length, self.output_dim),
        )

    def test_stateful_model_resets_states(self):
        """Test that stateful model resets states properly."""
        initial_seq = tf.random.normal(
            (self.batch_size, self.sequence_length, self.input_dim)
        )

        # First prediction
        pred1, _ = self.evaluator.predict_trajectory(
            initial_sequence=initial_seq, trajectory_length=5, use_stateful=True
        )

        # Second prediction (states should be reset)
        pred2, _ = self.evaluator.predict_trajectory(
            initial_sequence=initial_seq, trajectory_length=5, use_stateful=True
        )

        # Predictions should be identical (same input, reset states)
        np.testing.assert_allclose(pred1.numpy(), pred2.numpy(), rtol=1e-5)


class TestTrajectoryMetrics(unittest.TestCase):
    """Test trajectory metrics computation in detail."""

    def test_perfect_predictions(self):
        """Test metrics when predictions match ground truth."""
        predictions = tf.constant([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
        ground_truth = predictions  # Perfect match

        config = Config(
            data=DataConfig(product="test", forecast_horizon=2, sequence_length=10),
            model=ModelConfig(model_type="MLP", hidden_units=[16]),
            training=TrainingConfig(),
            logging=LoggingConfig(log_dir=Path("logs/test")),
        )
        model = MLP(config, output_dim=2)
        evaluator = MultiStepEvaluator(model, config)

        metrics = evaluator._compute_trajectory_metrics(predictions, ground_truth)

        # RMSE and MAE should be zero
        self.assertAlmostEqual(metrics["rmse"], 0.0, places=6)
        self.assertAlmostEqual(metrics["mae"], 0.0, places=6)

    def test_per_step_error_growth(self):
        """Test that per-step errors can be tracked."""
        # Create predictions with increasing error
        predictions = tf.constant(
            [
                [
                    [1.0],
                    [1.1],
                    [1.3],
                    [1.6],
                    [2.0],
                ],  # Error grows: 0.0, 0.1, 0.3, 0.6, 1.0
            ]
        )
        ground_truth = tf.constant(
            [
                [[1.0], [1.0], [1.0], [1.0], [1.0]],
            ]
        )

        config = Config(
            data=DataConfig(product="test", forecast_horizon=5, sequence_length=10),
            model=ModelConfig(model_type="MLP", hidden_units=[16]),
            training=TrainingConfig(),
            logging=LoggingConfig(log_dir=Path("logs/test")),
        )
        model = MLP(config, output_dim=1)
        evaluator = MultiStepEvaluator(model, config)

        metrics = evaluator._compute_trajectory_metrics(predictions, ground_truth)

        # Per-step errors should grow
        per_step_rmse = np.array(metrics["per_step_rmse"]).flatten()
        self.assertLess(per_step_rmse[0], per_step_rmse[-1])  # Error grows over time


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)
