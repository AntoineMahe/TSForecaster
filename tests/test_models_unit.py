#!/usr/bin/env python3
"""
Unit tests for model architectures.
"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Force CPU for tests to avoid CUDA errors
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from models import (
    CNN,
    GRU,
    LSTM,
    MLP,
    Attention,
    BaseForecaster,
    Informer,
    MultiHeadAttention,
    TransformerDecoder,
)


class TestBaseForecaster(unittest.TestCase):
    """Test BaseForecaster abstract class."""

    def setUp(self):
        """Create temporary directory and config."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(product="btc_eur_5m"),
            model=ModelConfig(model_type="TestModel"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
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

        self.assertIn("model_type", config_dict)
        self.assertIn("hidden_units", config_dict)
        self.assertIn("dropout", config_dict)
        self.assertIn("activation", config_dict)


class TestMLP(unittest.TestCase):
    """Test MLP model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=12, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="MLP", hidden_units=[64, 32], dropout=0.1, activation="relu"
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_mlp_initialization(self):
        """Test MLP model can be initialized."""
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, self.config.data.get_num_outputs())
        self.assertEqual(model.forecast_horizon, self.config.data.forecast_horizon)

    def test_mlp_forward_pass_shape(self):
        """Test MLP forward pass produces correct output shape."""
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

        # Input: (batch=4, sequence=12, features=5)
        batch_size = 4
        sequence_length = 12
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        # Forward pass
        output = model(x, training=False)

        # Output should be (batch=4, horizon=1,
        # output_dim=self.config.data.get_num_outputs())
        expected_shape = (
            batch_size,
            self.config.data.forecast_horizon,
            self.config.data.get_num_outputs(),
        )
        self.assertEqual(output.shape, expected_shape)

    def test_mlp_multi_step_forecast(self):
        """Test MLP with multi-step forecasting."""
        # Config with forecast_horizon=3
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=12, forecast_horizon=3
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[64, 32]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = MLP(config, output_dim=config.data.get_num_outputs())

        batch_size = 4
        x = tf.random.normal((batch_size, 12, 5))
        output = model(x, training=False)

        # Output: (batch=4, horizon=3, output_dim=config.data.get_num_outputs())
        expected_shape = (batch_size, 3, config.data.get_num_outputs())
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
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

        x = tf.random.normal((4, 12, 5))

        # Training mode - dropout should be active
        output_train = model(x, training=True)
        self.assertEqual(output_train.shape, (4, 1, self.config.data.get_num_outputs()))

        # Inference mode - dropout should be inactive
        output_infer = model(x, training=False)
        self.assertEqual(output_infer.shape, (4, 1, self.config.data.get_num_outputs()))

    def test_mlp_different_hidden_units(self):
        """Test MLP with different hidden layer configurations."""
        # Single layer
        config1 = Config(
            data=DataConfig(product="btc_eur_5m"),
            model=ModelConfig(model_type="MLP", hidden_units=[128]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )
        model1 = MLP(config1, output_dim=config1.data.get_num_outputs())
        x = tf.random.normal((2, 12, 5))
        output1 = model1(x)
        self.assertEqual(output1.shape, (2, 1, config1.data.get_num_outputs()))

        # Three layers
        config2 = Config(
            data=DataConfig(product="btc_eur_5m"),
            model=ModelConfig(model_type="MLP", hidden_units=[128, 64, 32]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )
        model2 = MLP(config2, output_dim=config2.data.get_num_outputs())
        output2 = model2(x)
        self.assertEqual(output2.shape, (2, 1, config2.data.get_num_outputs()))

    def test_mlp_get_config(self):
        """Test MLP get_config method."""
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())
        config_dict = model.get_config()

        self.assertEqual(config_dict["model_type"], "MLP")
        self.assertEqual(config_dict["output_dim"], self.config.data.get_num_outputs())
        self.assertEqual(config_dict["forecast_horizon"], 1)
        self.assertEqual(config_dict["hidden_units"], [64, 32])

    def test_mlp_gradient_flow(self):
        """Test that gradients flow through MLP correctly."""
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

        x = tf.random.normal((4, 12, 5))
        y_true = tf.random.normal((4, 1, self.config.data.get_num_outputs()))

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
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

        x = tf.constant([[1.0, 2.0, 3.0, 4.0, 5.0]] * 12)
        x = tf.reshape(x, (1, 12, 5))

        output1 = model(x, training=False)
        output2 = model(x, training=False)

        # Should be identical in inference mode
        tf.debugging.assert_near(output1, output2)


class TestCNN(unittest.TestCase):
    """Test CNN model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="CNN",
                conv_filters=[32, 64, 128],
                hidden_units=[64, 32],
                dropout=0.1,
                activation="relu",
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_cnn_initialization(self):
        """Test CNN model can be initialized."""
        model = CNN(self.config, output_dim=self.config.data.get_num_outputs())

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, self.config.data.get_num_outputs())
        self.assertEqual(model.forecast_horizon, 1)
        self.assertEqual(model.conv_filters, [32, 64, 128])
        self.assertEqual(model.kernel_size, 3)
        self.assertEqual(model.pool_size, 2)

    def test_cnn_forward_pass_shape(self):
        """Test CNN forward pass produces correct output shape."""
        model = CNN(self.config, output_dim=self.config.data.get_num_outputs())

        batch_size = 4
        sequence_length = 24
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        output = model(x, training=False)

        expected_shape = (
            batch_size,
            self.config.data.forecast_horizon,
            self.config.data.get_num_outputs(),
        )
        self.assertEqual(output.shape, expected_shape)

    def test_cnn_multi_step_forecast(self):
        """Test CNN with multi-step forecasting."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=5
            ),
            model=ModelConfig(
                model_type="CNN", conv_filters=[32, 64], hidden_units=[64, 32]
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = CNN(config, output_dim=config.data.get_num_outputs())

        batch_size = 4
        x = tf.random.normal((batch_size, 24, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 5, config.data.get_num_outputs())
        self.assertEqual(output.shape, expected_shape)

    def test_cnn_multivariate_output(self):
        """Test CNN with multivariate output."""
        model = CNN(self.config, output_dim=3)

        batch_size = 4
        x = tf.random.normal((batch_size, 24, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 1, 3)
        self.assertEqual(output.shape, expected_shape)

    def test_cnn_gradient_flow(self):
        """Test that gradients flow through CNN correctly."""
        model = CNN(self.config, output_dim=self.config.data.get_num_outputs())

        x = tf.random.normal((4, 24, 5))
        y_true = tf.random.normal((4, 1, self.config.data.get_num_outputs()))

        with tf.GradientTape() as tape:
            y_pred = model(x, training=True)
            loss = tf.reduce_mean(tf.square(y_true - y_pred))

        gradients = tape.gradient(loss, model.trainable_variables)

        for grad in gradients:
            self.assertIsNotNone(grad)

        non_zero_grads = sum(1 for grad in gradients if tf.reduce_sum(tf.abs(grad)) > 0)
        self.assertGreater(non_zero_grads, 0)

    def test_cnn_get_config(self):
        """Test CNN get_config method."""
        model = CNN(self.config, output_dim=self.config.data.get_num_outputs())
        config_dict = model.get_config()

        self.assertEqual(config_dict["model_type"], "CNN")
        self.assertEqual(config_dict["output_dim"], self.config.data.get_num_outputs())
        self.assertEqual(config_dict["forecast_horizon"], 1)


class TestLSTM(unittest.TestCase):
    """Test LSTM model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="LSTM",
                lstm_units=[64, 32],
                hidden_units=[64, 32],
                dropout=0.1,
                activation="relu",
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_lstm_initialization(self):
        """Test LSTM model can be initialized."""
        model = LSTM(self.config, output_dim=self.config.data.get_num_outputs())

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, self.config.data.get_num_outputs())
        self.assertEqual(model.forecast_horizon, 1)
        self.assertEqual(model.lstm_units, [64, 32])

    def test_lstm_forward_pass_shape(self):
        """Test LSTM forward pass produces correct output shape."""
        model = LSTM(self.config, output_dim=self.config.data.get_num_outputs())

        batch_size = 4
        sequence_length = 24
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        output = model(x, training=False)

        expected_shape = (
            batch_size,
            self.config.data.forecast_horizon,
            self.config.data.get_num_outputs(),
        )
        self.assertEqual(output.shape, expected_shape)

    def test_lstm_multi_step_forecast(self):
        """Test LSTM with multi-step forecasting."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=5
            ),
            model=ModelConfig(
                model_type="LSTM", lstm_units=[64, 32], hidden_units=[64, 32]
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = LSTM(config, output_dim=config.data.get_num_outputs())

        batch_size = 4
        x = tf.random.normal((batch_size, 24, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 5, config.data.get_num_outputs())
        self.assertEqual(output.shape, expected_shape)

    def test_lstm_multivariate_output(self):
        """Test LSTM with multivariate output."""
        model = LSTM(self.config, output_dim=3)

        batch_size = 4
        x = tf.random.normal((batch_size, 24, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 1, 3)
        self.assertEqual(output.shape, expected_shape)

    def test_lstm_gradient_flow(self):
        """Test that gradients flow through LSTM correctly."""
        model = LSTM(self.config, output_dim=self.config.data.get_num_outputs())

        x = tf.random.normal((4, 24, 5))
        y_true = tf.random.normal((4, 1, self.config.data.get_num_outputs()))

        with tf.GradientTape() as tape:
            y_pred = model(x, training=True)
            loss = tf.reduce_mean(tf.square(y_true - y_pred))

        gradients = tape.gradient(loss, model.trainable_variables)

        for grad in gradients:
            self.assertIsNotNone(grad)

        non_zero_grads = sum(1 for grad in gradients if tf.reduce_sum(tf.abs(grad)) > 0)
        self.assertGreater(non_zero_grads, 0)

    def test_lstm_single_layer(self):
        """Test LSTM with single layer."""
        config = Config(
            data=DataConfig(product="btc_eur_5m", sequence_length=24),
            model=ModelConfig(model_type="LSTM", lstm_units=[128], hidden_units=[16]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = LSTM(config, output_dim=config.data.get_num_outputs())
        self.assertEqual(len(model.lstm_units), 1)

        x = tf.random.normal((2, 24, 5))
        output = model(x)
        self.assertEqual(output.shape, (2, 1, config.data.get_num_outputs()))

    def test_lstm_get_config(self):
        """Test LSTM get_config method."""
        model = LSTM(self.config, output_dim=self.config.data.get_num_outputs())
        config_dict = model.get_config()

        self.assertEqual(config_dict["model_type"], "LSTM")
        self.assertEqual(config_dict["output_dim"], self.config.data.get_num_outputs())
        self.assertEqual(config_dict["forecast_horizon"], 1)
        self.assertEqual(config_dict["lstm_units"], [64, 32])


class TestGRU(unittest.TestCase):
    """Test GRU model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="GRU",
                lstm_units=[64, 32],  # GRU reuses lstm_units config
                hidden_units=[64, 32],
                dropout=0.1,
                activation="relu",
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_gru_initialization(self):
        """Test GRU model can be initialized."""
        model = GRU(self.config, output_dim=self.config.data.get_num_outputs())

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, self.config.data.get_num_outputs())
        self.assertEqual(model.forecast_horizon, 1)
        self.assertEqual(model.gru_units, [64, 32])

    def test_gru_forward_pass_shape(self):
        """Test GRU forward pass produces correct output shape."""
        model = GRU(self.config, output_dim=self.config.data.get_num_outputs())

        batch_size = 4
        sequence_length = 24
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        output = model(x, training=False)

        expected_shape = (
            batch_size,
            self.config.data.forecast_horizon,
            self.config.data.get_num_outputs(),
        )
        self.assertEqual(output.shape, expected_shape)

    def test_gru_multi_step_forecast(self):
        """Test GRU with multi-step forecasting."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=5
            ),
            model=ModelConfig(
                model_type="GRU", lstm_units=[64, 32], hidden_units=[64, 32]
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = GRU(config, output_dim=config.data.get_num_outputs())

        batch_size = 4
        x = tf.random.normal((batch_size, 24, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 5, config.data.get_num_outputs())
        self.assertEqual(output.shape, expected_shape)

    def test_gru_gradient_flow(self):
        """Test that gradients flow through GRU correctly."""
        model = GRU(self.config, output_dim=self.config.data.get_num_outputs())

        x = tf.random.normal((4, 24, 5))
        y_true = tf.random.normal((4, 1, self.config.data.get_num_outputs()))

        with tf.GradientTape() as tape:
            y_pred = model(x, training=True)
            loss = tf.reduce_mean(tf.square(y_true - y_pred))

        gradients = tape.gradient(loss, model.trainable_variables)

        for grad in gradients:
            self.assertIsNotNone(grad)

        non_zero_grads = sum(1 for grad in gradients if tf.reduce_sum(tf.abs(grad)) > 0)
        self.assertGreater(non_zero_grads, 0)

    def test_gru_get_config(self):
        """Test GRU get_config method."""
        model = GRU(self.config, output_dim=self.config.data.get_num_outputs())
        config_dict = model.get_config()

        self.assertEqual(config_dict["model_type"], "GRU")
        self.assertEqual(config_dict["output_dim"], self.config.data.get_num_outputs())
        self.assertEqual(config_dict["forecast_horizon"], 1)
        self.assertEqual(config_dict["gru_units"], [64, 32])


class TestAttention(unittest.TestCase):
    """Test Attention model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="Attention",
                hidden_units=[64, 32],
                dropout=0.1,
                activation="relu",
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_attention_initialization(self):
        """Test Attention model can be initialized."""
        model = Attention(self.config, output_dim=self.config.data.get_num_outputs())

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, self.config.data.get_num_outputs())
        self.assertEqual(model.forecast_horizon, 1)
        self.assertEqual(model.attention_dim, 64)
        self.assertEqual(model.sequence_length, 24)

    def test_attention_forward_pass_shape(self):
        """Test Attention forward pass produces correct output shape."""
        model = Attention(self.config, output_dim=self.config.data.get_num_outputs())

        batch_size = 4
        sequence_length = 24
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        output = model(x, training=False)

        expected_shape = (
            batch_size,
            self.config.data.forecast_horizon,
            self.config.data.get_num_outputs(),
        )
        self.assertEqual(output.shape, expected_shape)

    def test_attention_multi_step_forecast(self):
        """Test Attention with multi-step forecasting."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=5
            ),
            model=ModelConfig(model_type="Attention", hidden_units=[64, 32]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = Attention(config, output_dim=config.data.get_num_outputs())

        batch_size = 4
        x = tf.random.normal((batch_size, 24, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 5, config.data.get_num_outputs())
        self.assertEqual(output.shape, expected_shape)

    def test_attention_multivariate_output(self):
        """Test Attention with multivariate output."""
        model = Attention(self.config, output_dim=3)

        batch_size = 4
        x = tf.random.normal((batch_size, 24, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 1, 3)
        self.assertEqual(output.shape, expected_shape)

    def test_attention_gradient_flow(self):
        """Test that gradients flow through Attention correctly."""
        model = Attention(self.config, output_dim=self.config.data.get_num_outputs())

        x = tf.random.normal((4, 24, 5))
        y_true = tf.random.normal((4, 1, self.config.data.get_num_outputs()))

        with tf.GradientTape() as tape:
            y_pred = model(x, training=True)
            loss = tf.reduce_mean(tf.square(y_true - y_pred))

        gradients = tape.gradient(loss, model.trainable_variables)

        for grad in gradients:
            self.assertIsNotNone(grad)

        non_zero_grads = sum(1 for grad in gradients if tf.reduce_sum(tf.abs(grad)) > 0)
        self.assertGreater(non_zero_grads, 0)

    def test_attention_causal_mask(self):
        """Test that causal mask is properly created."""
        model = Attention(self.config, output_dim=self.config.data.get_num_outputs())

        self.assertIsNotNone(model.causal_mask)
        self.assertEqual(model.causal_mask.shape, (24, 24))

        mask_np = model.causal_mask.numpy()
        self.assertTrue(np.all(np.tril(mask_np) == mask_np))

    def test_attention_positional_encoding(self):
        """Test positional encoding."""
        model = Attention(self.config, output_dim=self.config.data.get_num_outputs())

        batch_size = 2
        sequence_length = 24
        embedded = tf.random.normal((batch_size, sequence_length, model.attention_dim))

        pos_encoded = model.positional_encoding(embedded)

        self.assertEqual(pos_encoded.shape, embedded.shape)

    def test_attention_get_config(self):
        """Test Attention get_config method."""
        model = Attention(self.config, output_dim=self.config.data.get_num_outputs())
        config_dict = model.get_config()

        self.assertEqual(config_dict["model_type"], "Attention")
        self.assertEqual(config_dict["output_dim"], self.config.data.get_num_outputs())
        self.assertEqual(config_dict["forecast_horizon"], 1)
        self.assertEqual(config_dict["attention_dim"], 64)


class TestMultiHeadAttention(unittest.TestCase):
    """Test MultiHeadAttention model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="MultiHeadAttention",
                hidden_units=[64, 32],
                dropout=0.1,
                activation="relu",
                attention_dim=64,
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_multihead_attention_initialization(self):
        """Test MultiHeadAttention model can be initialized."""
        model = MultiHeadAttention(
            self.config, output_dim=self.config.data.get_num_outputs(), num_heads=4
        )

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, self.config.data.get_num_outputs())
        self.assertEqual(model.forecast_horizon, 1)
        self.assertEqual(model.attention_dim, 64)
        self.assertEqual(model.num_heads, 4)
        self.assertEqual(model.head_dim, 16)  # 64 / 4
        self.assertEqual(model.sequence_length, 24)

    def test_multihead_attention_head_dim_divisibility(self):
        """Test that attention_dim must be divisible by num_heads."""
        # attention_dim=64, num_heads=5 should fail
        with self.assertRaises(ValueError):
            MultiHeadAttention(
                self.config, output_dim=self.config.data.get_num_outputs(), num_heads=5
            )

    def test_multihead_attention_forward_pass_shape(self):
        """Test MultiHeadAttention forward pass produces correct output shape."""
        model = MultiHeadAttention(
            self.config, output_dim=self.config.data.get_num_outputs(), num_heads=4
        )

        batch_size = 4
        sequence_length = 24
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        output = model(x, training=False)

        expected_shape = (
            batch_size,
            self.config.data.forecast_horizon,
            self.config.data.get_num_outputs(),
        )
        self.assertEqual(output.shape, expected_shape)

    def test_multihead_attention_multi_step_forecast(self):
        """Test MultiHeadAttention with multi-step forecasting."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=5
            ),
            model=ModelConfig(
                model_type="MultiHeadAttention", hidden_units=[64, 32], attention_dim=64
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = MultiHeadAttention(
            config, output_dim=config.data.get_num_outputs(), num_heads=4
        )

        batch_size = 4
        x = tf.random.normal((batch_size, 24, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 5, config.data.get_num_outputs())
        self.assertEqual(output.shape, expected_shape)

    def test_multihead_attention_different_num_heads(self):
        """Test MultiHeadAttention with different numbers of heads."""
        for num_heads in [1, 2, 4, 8]:
            model = MultiHeadAttention(
                self.config,
                output_dim=self.config.data.get_num_outputs(),
                num_heads=num_heads,
            )

            self.assertEqual(model.num_heads, num_heads)
            self.assertEqual(model.head_dim, 64 // num_heads)

            # Test forward pass
            x = tf.random.normal((4, 24, 5))
            output = model(x, training=False)
            self.assertEqual(output.shape, (4, 1, self.config.data.get_num_outputs()))

    def test_multihead_attention_trainable_params(self):
        """Test that MultiHeadAttention has trainable parameters."""
        model = MultiHeadAttention(
            self.config, output_dim=self.config.data.get_num_outputs(), num_heads=4
        )

        # Build model by calling it
        x = tf.random.normal((4, 24, 5))
        _ = model(x)

        # Check that model has trainable parameters
        trainable_params = model.trainable_variables
        self.assertGreater(len(trainable_params), 0)

        # MultiHeadAttention should have more parameters than single-head
        # due to multiple Q/K/V projections per head


class TestInformer(unittest.TestCase):
    """Test Informer model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=48, forecast_horizon=12
            ),
            model=ModelConfig(
                model_type="Informer",
                hidden_units=[64, 32],
                dropout=0.1,
                activation="gelu",
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_informer_initialization(self):
        """Test Informer model can be initialized."""
        model = Informer(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=128,
            n_heads=4,
            e_layers=2,
            d_layers=1,
        )

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, self.config.data.get_num_outputs())
        self.assertEqual(model.forecast_horizon, 12)
        self.assertEqual(model.d_model, 128)
        self.assertEqual(model.n_heads, 4)

    def test_informer_forward_pass_shape(self):
        """Test Informer forward pass produces correct output shape."""
        model = Informer(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=128,
            n_heads=4,
            e_layers=2,
            d_layers=1,
        )

        batch_size = 4
        sequence_length = 48
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        output = model(x, training=False)

        expected_shape = (batch_size, 12, self.config.data.get_num_outputs())
        self.assertEqual(output.shape, expected_shape)

    def test_informer_single_step_forecast(self):
        """Test Informer with single-step forecasting."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=48, forecast_horizon=1
            ),
            model=ModelConfig(model_type="Informer", hidden_units=[64]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = Informer(
            config, output_dim=config.data.get_num_outputs(), d_model=64, n_heads=4
        )

        batch_size = 4
        x = tf.random.normal((batch_size, 48, 5))
        output = model(x, training=False)

        expected_shape = (batch_size, 1, config.data.get_num_outputs())
        self.assertEqual(output.shape, expected_shape)

    def test_informer_gradient_flow(self):
        """Test that gradients flow through Informer correctly."""
        model = Informer(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=64,
            n_heads=4,
            e_layers=1,
            d_layers=1,
        )

        x = tf.random.normal((4, 48, 5))
        y_true = tf.random.normal((4, 12, self.config.data.get_num_outputs()))

        with tf.GradientTape() as tape:
            y_pred = model(x, training=True)
            loss = tf.reduce_mean(tf.square(y_true - y_pred))

        gradients = tape.gradient(loss, model.trainable_variables)

        for grad in gradients:
            self.assertIsNotNone(grad)

        non_zero_grads = sum(1 for grad in gradients if tf.reduce_sum(tf.abs(grad)) > 0)
        self.assertGreater(non_zero_grads, 0)

    def test_informer_with_distilling(self):
        """Test Informer with distilling enabled."""
        model = Informer(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=64,
            n_heads=4,
            e_layers=3,
            d_layers=1,
            distil=True,
        )

        x = tf.random.normal((4, 48, 5))
        output = model(x, training=False)

        self.assertEqual(output.shape, (4, 12, self.config.data.get_num_outputs()))

    def test_informer_without_distilling(self):
        """Test Informer without distilling."""
        model = Informer(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=64,
            n_heads=4,
            e_layers=2,
            d_layers=1,
            distil=False,
        )

        x = tf.random.normal((4, 48, 5))
        output = model(x, training=False)

        self.assertEqual(output.shape, (4, 12, self.config.data.get_num_outputs()))


class TestTransformerDecoder(unittest.TestCase):
    """Test TransformerDecoder model architecture."""

    def setUp(self):
        """Create config and model."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=48, forecast_horizon=12
            ),
            model=ModelConfig(
                model_type="TransformerDecoder",
                hidden_units=[64, 32],
                dropout=0.1,
                activation="gelu",
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_transformer_decoder_initialization(self):
        """Test TransformerDecoder model can be initialized."""
        model = TransformerDecoder(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=128,
            n_heads=4,
            n_layers=4,
        )

        self.assertIsNotNone(model)
        self.assertEqual(model.output_dim, self.config.data.get_num_outputs())
        self.assertEqual(model.forecast_horizon, 12)
        self.assertEqual(model.d_model, 128)
        self.assertEqual(model.n_heads, 4)
        self.assertEqual(model.n_layers, 4)

    def test_transformer_decoder_forward_pass_shape(self):
        """Test TransformerDecoder forward pass produces correct output shape."""
        model = TransformerDecoder(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=64,
            n_heads=4,
            n_layers=2,
        )

        batch_size = 4
        sequence_length = 48
        features = 5
        x = tf.random.normal((batch_size, sequence_length, features))

        output = model(x, training=False)

        expected_shape = (batch_size, 12, self.config.data.get_num_outputs())
        self.assertEqual(output.shape, expected_shape)

    def test_transformer_decoder_single_step(self):
        """Test TransformerDecoder with single-step forecasting."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=48, forecast_horizon=1
            ),
            model=ModelConfig(model_type="TransformerDecoder"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        model = TransformerDecoder(config, output_dim=config.data.get_num_outputs())

        x = tf.random.normal((4, 48, 5))
        output = model(x, training=False)

        self.assertEqual(output.shape, (4, 1, config.data.get_num_outputs()))

    def test_transformer_decoder_gradient_flow(self):
        """Test that gradients flow through TransformerDecoder correctly."""
        model = TransformerDecoder(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=64,
            n_heads=4,
            n_layers=2,
        )

        x = tf.random.normal((4, 48, 5))
        y_true = tf.random.normal((4, 12, self.config.data.get_num_outputs()))

        with tf.GradientTape() as tape:
            y_pred = model(x, training=True)
            loss = tf.reduce_mean(tf.square(y_true - y_pred))

        gradients = tape.gradient(loss, model.trainable_variables)

        for grad in gradients:
            self.assertIsNotNone(grad)

        non_zero_grads = sum(1 for grad in gradients if tf.reduce_sum(tf.abs(grad)) > 0)
        self.assertGreater(non_zero_grads, 0)

    def test_transformer_decoder_with_patching(self):
        """Test TransformerDecoder with patch embedding."""
        model = TransformerDecoder(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=64,
            n_heads=4,
            n_layers=2,
            use_patching=True,
            patch_len=8,
        )

        x = tf.random.normal((4, 48, 5))
        output = model(x, training=False)

        # With patching, sequence is divided into patches (48/8=6 patches)
        # Output will take last forecast_horizon from available patches
        # Since we have only 6 patches and need 12, it will take last 6
        expected_output_len = min(self.config.data.forecast_horizon, 48 // 8)
        self.assertEqual(
            output.shape, (4, expected_output_len, self.config.data.get_num_outputs())
        )

    def test_transformer_decoder_without_patching(self):
        """Test TransformerDecoder without patch embedding."""
        model = TransformerDecoder(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=64,
            n_heads=4,
            n_layers=2,
            use_patching=False,
        )

        x = tf.random.normal((4, 48, 5))
        output = model(x, training=False)

        self.assertEqual(output.shape, (4, 12, self.config.data.get_num_outputs()))

    def test_transformer_decoder_causal_mask(self):
        """Test that causal mask is created correctly."""
        model = TransformerDecoder(
            self.config,
            output_dim=self.config.data.get_num_outputs(),
            d_model=64,
            n_heads=4,
        )

        # Test the mask creation method directly
        test_seq_len = 10
        mask = model._create_causal_mask(test_seq_len)

        # Check mask shape
        self.assertEqual(mask.shape, (test_seq_len, test_seq_len))

        # Check that mask is lower triangular (causal)
        # Upper triangle should be -inf, lower triangle should be 0
        mask_np = mask.numpy()

        # Check diagonal and below (should be 0 for "attend")
        for i in range(test_seq_len):
            for j in range(i + 1):
                self.assertEqual(mask_np[i, j], 0.0)

        # Check above diagonal (should be -1e9 for "mask out")
        for i in range(test_seq_len - 1):
            for j in range(i + 1, test_seq_len):
                self.assertLess(mask_np[i, j], -1e8)


if __name__ == "__main__":
    print("=" * 70)
    print("Model Architecture Unit Tests")
    print("=" * 70)
    unittest.main(verbosity=2)
