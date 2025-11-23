#!/usr/bin/env python3
"""
Unit tests for model architectures.
"""

import unittest
import sys
from pathlib import Path
import tempfile
import shutil
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf
from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from models import BaseForecaster, MLP


class TestBaseForecaster(unittest.TestCase):
    """Test BaseForecaster abstract class."""

    def setUp(self):
        """Create temporary directory and config."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='TestModel'),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_base_forecaster_cannot_instantiate(self):
        """Test that BaseForecaster cannot be used directly."""
        # BaseForecaster requires call() to be implemented
        model = BaseForecaster(self.config)

        # Should raise NotImplementedError when calling
        with self.assertRaises(NotImplementedError):
            dummy_input = tf.random.normal((1, 12, 5))
            model(dummy_input)

    def test_get_config(self):
        """Test get_config method."""
        model = BaseForecaster(self.config)
        config_dict = model.get_config()

        self.assertIn('model_type', config_dict)
        self.assertIn('hidden_units', config_dict)
        self.assertIn('dropout', config_dict)
        self.assertIn('activation', config_dict)


class TestMLP(unittest.TestCase):
    """Test MLP model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product='btc_eur_5m',
                sequence_length=12,
                forecast_horizon=1
            ),
            model=ModelConfig(
                model_type='MLP',
                hidden_units=[64, 32],
                dropout=0.1,
                activation='relu'
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_mlp_initialization(self):
        """Test MLP model can be initialized."""
        model = MLP(self.config, output_dim=1)

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, 1)
        self.assertEqual(model.forecast_horizon, 1)

    def test_mlp_forward_pass_shape(self):
        """Test MLP forward pass produces correct output shape."""
        model = MLP(self.config, output_dim=1)

        # Input: (batch=4, sequence=12, features=5)
        batch_size = 4
        sequence_length = 12
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        # Forward pass
        output = model(x, training=False)

        # Output should be (batch=4, horizon=1, output_dim=1)
        expected_shape = (batch_size, self.config.data.forecast_horizon, 1)
        self.assertEqual(output.shape, expected_shape)

    def test_mlp_multi_step_forecast(self):
        """Test MLP with multi-step forecasting."""
        # Config with forecast_horizon=3
        config = Config(
            data=DataConfig(
                product='btc_eur_5m',
                sequence_length=12,
                forecast_horizon=3
            ),
            model=ModelConfig(model_type='MLP', hidden_units=[64, 32]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

        model = MLP(config, output_dim=1)

        batch_size = 4
        x = tf.random.normal((batch_size, 12, 5))
        output = model(x, training=False)

        # Output: (batch=4, horizon=3, output_dim=1)
        expected_shape = (batch_size, 3, 1)
        self.assertEqual(output.shape, expected_shape)

    def test_mlp_multivariate_output(self):
        """Test MLP with multivariate output."""
        model = MLP(self.config, output_dim=3)  # Predict 3 features

        batch_size = 4
        x = tf.random.normal((batch_size, 12, 5))
        output = model(x, training=False)

        # Output: (batch=4, horizon=1, output_dim=3)
        expected_shape = (batch_size, 1, 3)
        self.assertEqual(output.shape, expected_shape)

    def test_mlp_training_mode(self):
        """Test MLP behavior in training vs inference mode."""
        model = MLP(self.config, output_dim=1)

        x = tf.random.normal((4, 12, 5))

        # Training mode - dropout should be active
        output_train = model(x, training=True)
        self.assertEqual(output_train.shape, (4, 1, 1))

        # Inference mode - dropout should be inactive
        output_infer = model(x, training=False)
        self.assertEqual(output_infer.shape, (4, 1, 1))

    def test_mlp_different_hidden_units(self):
        """Test MLP with different hidden layer configurations."""
        # Single layer
        config1 = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='MLP', hidden_units=[128]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )
        model1 = MLP(config1, output_dim=1)
        x = tf.random.normal((2, 12, 5))
        output1 = model1(x)
        self.assertEqual(output1.shape, (2, 1, 1))

        # Three layers
        config2 = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='MLP', hidden_units=[128, 64, 32]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )
        model2 = MLP(config2, output_dim=1)
        output2 = model2(x)
        self.assertEqual(output2.shape, (2, 1, 1))

    def test_mlp_get_config(self):
        """Test MLP get_config method."""
        model = MLP(self.config, output_dim=1)
        config_dict = model.get_config()

        self.assertEqual(config_dict['model_type'], 'MLP')
        self.assertEqual(config_dict['output_dim'], 1)
        self.assertEqual(config_dict['forecast_horizon'], 1)
        self.assertEqual(config_dict['hidden_units'], [64, 32])

    def test_mlp_gradient_flow(self):
        """Test that gradients flow through MLP correctly."""
        model = MLP(self.config, output_dim=1)

        x = tf.random.normal((4, 12, 5))
        y_true = tf.random.normal((4, 1, 1))

        with tf.GradientTape() as tape:
            y_pred = model(x, training=True)
            loss = tf.reduce_mean(tf.square(y_true - y_pred))

        gradients = tape.gradient(loss, model.trainable_variables)

        # Check that all gradients are not None
        for grad in gradients:
            self.assertIsNotNone(grad)

        # Check that at least some gradients are non-zero
        non_zero_grads = sum(1 for grad in gradients if tf.reduce_sum(tf.abs(grad)) > 0)
        self.assertGreater(non_zero_grads, 0)

    def test_mlp_deterministic_with_same_input(self):
        """Test that MLP produces same output for same input in inference mode."""
        model = MLP(self.config, output_dim=1)

        x = tf.constant([[1.0, 2.0, 3.0, 4.0, 5.0]] * 12)
        x = tf.reshape(x, (1, 12, 5))

        output1 = model(x, training=False)
        output2 = model(x, training=False)

        # Should be identical in inference mode
        tf.debugging.assert_near(output1, output2)


if __name__ == '__main__':
    print("=" * 70)
    print("Model Architecture Unit Tests")
    print("=" * 70)
    unittest.main(verbosity=2)
