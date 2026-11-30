#!/usr/bin/env python3
"""
Simple RNN model for time-series forecasting.

This is a vanilla RNN using simple tanh cells without LSTM/GRU gates.
Used as a baseline comparison in the RSS boat paper to demonstrate whether
the memory mechanisms in LSTM/GRU are necessary.
"""

import tensorflow as tf

from ._rnn_compat import USE_UNROLL
from .base import BaseForecaster


def create_sequence_mask(inputs):
    """
    Create a mask for variable-length sequences.
    For fixed-length sequences, returns all True.

    Args:
        inputs: Tensor of shape (batch, sequence_length, features)

    Returns:
        Mask tensor of shape (batch, sequence_length) with True values
    """
    batch_size = tf.shape(inputs)[0]
    sequence_length = tf.shape(inputs)[1]
    return tf.ones((batch_size, sequence_length), dtype=tf.bool)


class RNN(BaseForecaster):
    """
    Simple RNN network for time-series forecasting.

    Architecture:
        Input (batch, sequence_length, features)
        → Simple RNN layers (stacked) - only tanh, no gates
        → Dense layers with dropout
        → Output (batch, forecast_horizon * output_dim)
        → Reshape to (batch, forecast_horizon, output_dim)

    This is a control model used in the RSS boat paper to demonstrate
    whether LSTM/GRU memory mechanisms are necessary. The simple RNN
    cell only contains a tanh layer without input/forget/output gates.

    According to the paper results:
        LSTM ≈ GRU > RNN > MLP

    Simple RNNs performed better than MLPs but worse than LSTM/GRU,
    suggesting that the gating mechanisms are beneficial.
    """

    def __init__(
        self,
        config,
        output_dim=1,
        name="RNN",
        stateful=False,
        batch_size=None,
        **kwargs,
    ):
        """
        Initialize Simple RNN model.

        Args:
            config: Configuration object with:
                - model.lstm_units: List of RNN hidden state sizes [64, 32]
                                   (reuses lstm_units config for consistency)
                - model.hidden_units: Dense layer units after RNN
                - model.dropout: Dropout rate
                - model.recurrent_dropout: Dropout for recurrent connections
            output_dim: Dimension of output features (default: 1)
            name: Model name
            stateful: If True, maintain hidden state across batches (for continuous RNN)
            batch_size: Required if stateful=True, fixed batch size for stateful RNN
        """
        super().__init__(config, name=name, **kwargs)

        self.output_dim = output_dim
        self.forecast_horizon = config.data.forecast_horizon
        self.stateful = stateful
        self.batch_size = batch_size

        # RNN configuration - reuses lstm_units config for consistency
        # lstm_units should have default in config.py
        self.rnn_units = config.model.lstm_units
        self.recurrent_dropout = config.model.recurrent_dropout

        # Validate stateful configuration
        if self.stateful and self.batch_size is None:
            raise ValueError("batch_size must be specified when stateful=True")

        # Build RNN layers
        self.rnn_layers = []
        for i, units in enumerate(self.rnn_units):
            # Return sequences for all but last RNN layer
            return_sequences = i < len(self.rnn_units) - 1

            # For stateful mode, need to specify batch_input_shape
            if self.stateful:
                self.rnn_layers.append(
                    tf.keras.layers.SimpleRNN(
                        units=units,
                        stateful=True,
                        return_sequences=return_sequences,
                        dropout=0.0,
                        recurrent_dropout=0.0,
                        time_major=False,
                        unroll=False,
                        name=f"rnn_{i}",
                    )
                )
            else:
                # SimpleRNN doesn't dispatch to cuDNN, so the TF 2.17 ↔ cuDNN 9
                # bug doesn't affect it — but we honour USE_UNROLL for behavioural
                # parity with LSTM/GRU under the same env override.
                self.rnn_layers.append(
                    tf.keras.layers.SimpleRNN(
                        units=units,
                        return_sequences=return_sequences,
                        dropout=0.0,
                        recurrent_dropout=0.0,
                        time_major=False,
                        unroll=USE_UNROLL,
                        name=f"rnn_{i}",
                    )
                )

            # Apply dropout after RNN layer if needed
            if config.model.dropout > 0 and i < len(self.rnn_units) - 1:
                self.rnn_layers.append(
                    tf.keras.layers.Dropout(
                        config.model.dropout, name=f"rnn_dropout_{i}"
                    )
                )

        # Dense decoder layers
        self.dense_layers = []
        for i, units in enumerate(config.model.hidden_units):
            self.dense_layers.append(
                tf.keras.layers.Dense(
                    units, activation=config.model.activation, name=f"dense_{i}"
                )
            )
            if config.model.dropout > 0:
                self.dense_layers.append(
                    tf.keras.layers.Dropout(config.model.dropout, name=f"dropout_{i}")
                )

        # Output layer
        self.output_layer = tf.keras.layers.Dense(
            self.forecast_horizon * self.output_dim, name="output"
        )

        self.logger.info(
            f"SimpleRNN initialized with {len(self.rnn_units)} RNN layers: "
            f"units={self.rnn_units}, dense={config.model.hidden_units}, "
            f"dropout={config.model.dropout}, "
            f"recurrent_dropout={self.recurrent_dropout}, "
            f"output_dim={output_dim}, forecast_horizon={self.forecast_horizon}, "
            f"stateful={self.stateful}"
            + (f", batch_size={self.batch_size}" if self.stateful else "")
        )

    def reset_states(self):
        """
        Reset hidden states for stateful RNNs.

        This should be called:
        - At the beginning of each epoch for continuous RNN training
        - When starting a new sequence during inference
        """
        if self.stateful:
            for layer in self.rnn_layers:
                if isinstance(layer, tf.keras.layers.SimpleRNN):
                    layer.reset_states()

    def call(self, inputs, training=False):
        """
        Forward pass.

        Args:
            inputs: Tensor of shape (batch, sequence_length, features)
            training: Boolean for training mode

        Returns:
            Predictions of shape (batch, forecast_horizon, output_dim)
        """
        x = inputs

        # Create mask for compatibility
        mask = create_sequence_mask(inputs)

        # Pass through RNN layers
        for layer in self.rnn_layers:
            if isinstance(layer, tf.keras.layers.SimpleRNN):
                x = layer(x, mask=mask, training=training)
            else:
                x = layer(x, training=training)

        # x is now (batch, rnn_units[-1]) after last RNN

        # Pass through dense layers
        for layer in self.dense_layers:
            x = layer(x, training=training)

        # Output layer: (batch, forecast_horizon * output_dim)
        x = self.output_layer(x)

        # Reshape to (batch, forecast_horizon, output_dim)
        batch_size = tf.shape(inputs)[0]
        outputs = tf.reshape(x, [batch_size, self.forecast_horizon, self.output_dim])

        return outputs

    def get_config(self):
        """Get model configuration."""
        config = super().get_config()
        config.update(
            {
                "output_dim": self.output_dim,
                "forecast_horizon": self.forecast_horizon,
                "rnn_units": self.rnn_units,
                "recurrent_dropout": self.recurrent_dropout,
                "stateful": self.stateful,
                "batch_size": self.batch_size,
            }
        )
        return config
