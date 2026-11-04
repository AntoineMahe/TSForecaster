#!/usr/bin/env python3
"""
Unit tests for stateful RNN models (LSTM, GRU, RNN).

Tests stateful mode support added for RSS paper reproduction.
"""

import sys
import unittest
from pathlib import Path

import tensorflow as tf

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from models.lstm import GRU, LSTM
from models.rnn import RNN


class TestStatefulRNN(unittest.TestCase):
    """Test stateful mode for RNN models."""

    @classmethod
    def setUpClass(cls):
        """Set up test configuration."""
        cls.config = Config(
            data=DataConfig(product="test", forecast_horizon=1, sequence_length=10),
            model=ModelConfig(
                model_type="LSTM",
                lstm_units=[32, 16],
                hidden_units=[16],
                dropout=0.0,
                activation="relu",
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(log_dir=Path("logs/test")),
        )

        # Fixed batch size for stateful models
        cls.batch_size = 8
        cls.sequence_length = 10
        cls.features = 5
        cls.output_dim = 2

    def test_lstm_stateful_initialization(self):
        """Test LSTM can be initialized with stateful=True."""
        model = LSTM(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        self.assertTrue(model.stateful)
        self.assertEqual(model.batch_size, self.batch_size)

    def test_gru_stateful_initialization(self):
        """Test GRU can be initialized with stateful=True."""
        model = GRU(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        self.assertTrue(model.stateful)
        self.assertEqual(model.batch_size, self.batch_size)

    def test_rnn_stateful_initialization(self):
        """Test SimpleRNN can be initialized with stateful=True."""
        model = RNN(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        self.assertTrue(model.stateful)
        self.assertEqual(model.batch_size, self.batch_size)

    def test_stateful_requires_batch_size(self):
        """Test that stateful=True requires batch_size."""
        with self.assertRaises(ValueError):
            LSTM(self.config, output_dim=self.output_dim, stateful=True)

        with self.assertRaises(ValueError):
            GRU(self.config, output_dim=self.output_dim, stateful=True)

        with self.assertRaises(ValueError):
            RNN(self.config, output_dim=self.output_dim, stateful=True)

    def test_non_stateful_default(self):
        """Test that models are non-stateful by default."""
        lstm = LSTM(self.config, output_dim=self.output_dim)
        gru = GRU(self.config, output_dim=self.output_dim)
        rnn = RNN(self.config, output_dim=self.output_dim)

        self.assertFalse(lstm.stateful)
        self.assertFalse(gru.stateful)
        self.assertFalse(rnn.stateful)

    def test_lstm_reset_states(self):
        """Test LSTM reset_states method."""
        model = LSTM(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        # Build the model
        dummy_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.features)
        )
        _ = model(dummy_input, training=False)

        # Should not raise error
        model.reset_states()

    def test_gru_reset_states(self):
        """Test GRU reset_states method."""
        model = GRU(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        # Build the model
        dummy_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.features)
        )
        _ = model(dummy_input, training=False)

        # Should not raise error
        model.reset_states()

    def test_rnn_reset_states(self):
        """Test SimpleRNN reset_states method."""
        model = RNN(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        # Build the model
        dummy_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.features)
        )
        _ = model(dummy_input, training=False)

        # Should not raise error
        model.reset_states()

    def test_non_stateful_reset_states_safe(self):
        """Test reset_states is safe to call on non-stateful models."""
        lstm = LSTM(self.config, output_dim=self.output_dim)
        gru = GRU(self.config, output_dim=self.output_dim)
        rnn = RNN(self.config, output_dim=self.output_dim)

        # Should not raise error even though not stateful
        lstm.reset_states()
        gru.reset_states()
        rnn.reset_states()

    def test_get_config_includes_stateful(self):
        """Test that get_config includes stateful and batch_size."""
        model = LSTM(
            self.config,
            output_dim=self.output_dim,
            stateful=True,
            batch_size=self.batch_size,
        )

        config = model.get_config()

        self.assertIn("stateful", config)
        self.assertIn("batch_size", config)
        self.assertTrue(config["stateful"])
        self.assertEqual(config["batch_size"], self.batch_size)


if __name__ == "__main__":
    unittest.main()
