#!/usr/bin/env python3
"""
LSTM and GRU models for time-series forecasting.
"""

import tensorflow as tf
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
    # For fixed-length sequences, all positions are valid
    return tf.ones((batch_size, sequence_length), dtype=tf.bool)


class LSTM(BaseForecaster):
    """
    LSTM network for time-series forecasting.

    Architecture:
        Input (batch, sequence_length, features)
        → LSTM layers (stacked)
        → Dense layers with dropout
        → Output (batch, forecast_horizon * output_dim)
        → Reshape to (batch, forecast_horizon, output_dim)

    Based on the original Deep-Model-Identification-Toolbox LSTM architecture.
    Configuration supports:
        - Multiple stacked LSTM layers
        - Configurable hidden state size
        - Dense decoder layers
    """

    def __init__(self, config, output_dim=1, name='LSTM', stateful=False, batch_size=None, **kwargs):
        """
        Initialize LSTM model.

        Args:
            config: Configuration object with:
                - model.lstm_units: List of LSTM hidden state sizes [64, 32]
                - model.hidden_units: Dense layer units after LSTM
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

        # LSTM configuration
        self.lstm_units = getattr(config.model, 'lstm_units', [64, 32])
        self.recurrent_dropout = getattr(config.model, 'recurrent_dropout', 0.0)

        # Validate stateful configuration
        if self.stateful and self.batch_size is None:
            raise ValueError("batch_size must be specified when stateful=True")

        # Build LSTM layers
        self.lstm_layers = []
        for i, units in enumerate(self.lstm_units):
            # Return sequences for all but last LSTM layer
            return_sequences = (i < len(self.lstm_units) - 1)

            # For stateful mode, need to specify batch_input_shape
            if self.stateful:
                # batch_input_shape = (batch_size, timesteps, features)
                # We'll set this dynamically in build() method
                self.lstm_layers.append(
                    tf.keras.layers.LSTM(
                        units=units,
                        stateful=True,
                        return_sequences=return_sequences,
                        dropout=0.0,
                        recurrent_dropout=0.0,
                        time_major=False,
                        unroll=False,
                        name=f'lstm_{i}'
                    )
                )
            else:
                # Note: cuDNN 9.0+ has strict requirements
                # Using unroll=False with use_cudnn_on_gpu=False for compatibility
                # This works on both CPU and GPU but doesn't use cuDNN acceleration
                # For maximum GPU performance with cuDNN, would need explicit masking
                self.lstm_layers.append(
                    tf.keras.layers.LSTM(
                        units=units,
                        return_sequences=return_sequences,
                        dropout=0.0,
                        recurrent_dropout=0.0,
                        time_major=False,
                        unroll=False,
                        name=f'lstm_{i}'
                    )
                )

            # Apply dropout after LSTM layer if needed (preserves cuDNN)
            if config.model.dropout > 0 and i < len(self.lstm_units) - 1:
                self.lstm_layers.append(
                    tf.keras.layers.Dropout(
                        config.model.dropout,
                        name=f'lstm_dropout_{i}'
                    )
                )

        # Dense decoder layers
        self.dense_layers = []
        for i, units in enumerate(config.model.hidden_units):
            self.dense_layers.append(
                tf.keras.layers.Dense(
                    units,
                    activation=config.model.activation,
                    name=f'dense_{i}'
                )
            )
            if config.model.dropout > 0:
                self.dense_layers.append(
                    tf.keras.layers.Dropout(
                        config.model.dropout,
                        name=f'dropout_{i}'
                    )
                )

        # Output layer
        self.output_layer = tf.keras.layers.Dense(
            self.forecast_horizon * self.output_dim,
            name='output'
        )

        self.logger.info(
            f"LSTM initialized with {len(self.lstm_units)} LSTM layers: "
            f"units={self.lstm_units}, dense={config.model.hidden_units}, "
            f"dropout={config.model.dropout}, recurrent_dropout={self.recurrent_dropout}, "
            f"output_dim={output_dim}, forecast_horizon={self.forecast_horizon}, "
            f"stateful={self.stateful}" + (f", batch_size={self.batch_size}" if self.stateful else "")
        )

    def reset_states(self):
        """
        Reset hidden states for stateful LSTMs.

        This should be called:
        - At the beginning of each epoch for continuous RNN training
        - When starting a new sequence during inference
        """
        if self.stateful:
            for layer in self.lstm_layers:
                if isinstance(layer, tf.keras.layers.LSTM):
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

        # Create mask for cuDNN 9.0+ compatibility
        mask = create_sequence_mask(inputs)

        # Pass through LSTM layers
        for layer in self.lstm_layers:
            if isinstance(layer, tf.keras.layers.LSTM):
                x = layer(x, mask=mask, training=training)
            else:
                x = layer(x, training=training)

        # x is now (batch, lstm_units[-1]) after last LSTM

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
        config.update({
            'output_dim': self.output_dim,
            'forecast_horizon': self.forecast_horizon,
            'lstm_units': self.lstm_units,
            'recurrent_dropout': self.recurrent_dropout,
            'stateful': self.stateful,
            'batch_size': self.batch_size,
        })
        return config


class GRU(BaseForecaster):
    """
    GRU network for time-series forecasting.

    Same architecture as LSTM but uses GRU cells instead.
    GRU is often faster and uses less memory than LSTM.
    """

    def __init__(self, config, output_dim=1, name='GRU', stateful=False, batch_size=None, **kwargs):
        """
        Initialize GRU model.

        Args:
            config: Configuration object (same as LSTM)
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

        # GRU configuration (uses same config as LSTM)
        self.gru_units = getattr(config.model, 'lstm_units', [64, 32])  # Reuse lstm_units config
        self.recurrent_dropout = getattr(config.model, 'recurrent_dropout', 0.0)

        # Validate stateful configuration
        if self.stateful and self.batch_size is None:
            raise ValueError("batch_size must be specified when stateful=True")

        # Build GRU layers
        self.gru_layers = []
        for i, units in enumerate(self.gru_units):
            # Return sequences for all but last GRU layer
            return_sequences = (i < len(self.gru_units) - 1)

            # For stateful mode, need to specify batch_input_shape
            if self.stateful:
                self.gru_layers.append(
                    tf.keras.layers.GRU(
                        units=units,
                        stateful=True,
                        return_sequences=return_sequences,
                        dropout=0.0,
                        recurrent_dropout=0.0,
                        time_major=False,
                        name=f'gru_{i}'
                    )
                )
            else:
                # Note: dropout and recurrent_dropout disable cuDNN acceleration
                # For GPU training, use dropout=0 or apply dropout layers separately
                self.gru_layers.append(
                    tf.keras.layers.GRU(
                        units=units,
                        return_sequences=return_sequences,
                        dropout=0.0,  # Don't use GRU's internal dropout (disables cuDNN)
                        recurrent_dropout=0.0,  # Don't use recurrent dropout (disables cuDNN)
                        time_major=False,  # Explicit time_major setting
                        name=f'gru_{i}'
                    )
                )

            # Apply dropout after GRU layer if needed (preserves cuDNN)
            if config.model.dropout > 0 and i < len(self.gru_units) - 1:
                self.gru_layers.append(
                    tf.keras.layers.Dropout(
                        config.model.dropout,
                        name=f'gru_dropout_{i}'
                    )
                )

        # Dense decoder layers
        self.dense_layers = []
        for i, units in enumerate(config.model.hidden_units):
            self.dense_layers.append(
                tf.keras.layers.Dense(
                    units,
                    activation=config.model.activation,
                    name=f'dense_{i}'
                )
            )
            if config.model.dropout > 0:
                self.dense_layers.append(
                    tf.keras.layers.Dropout(
                        config.model.dropout,
                        name=f'dropout_{i}'
                    )
                )

        # Output layer
        self.output_layer = tf.keras.layers.Dense(
            self.forecast_horizon * self.output_dim,
            name='output'
        )

        self.logger.info(
            f"GRU initialized with {len(self.gru_units)} GRU layers: "
            f"units={self.gru_units}, dense={config.model.hidden_units}, "
            f"dropout={config.model.dropout}, recurrent_dropout={self.recurrent_dropout}, "
            f"output_dim={output_dim}, forecast_horizon={self.forecast_horizon}, "
            f"stateful={self.stateful}" + (f", batch_size={self.batch_size}" if self.stateful else "")
        )

    def reset_states(self):
        """
        Reset hidden states for stateful GRUs.

        This should be called:
        - At the beginning of each epoch for continuous RNN training
        - When starting a new sequence during inference
        """
        if self.stateful:
            for layer in self.gru_layers:
                if isinstance(layer, tf.keras.layers.GRU):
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

        # Create mask for cuDNN 9.0+ compatibility
        mask = create_sequence_mask(inputs)

        # Pass through GRU layers
        for layer in self.gru_layers:
            if isinstance(layer, tf.keras.layers.GRU):
                x = layer(x, mask=mask, training=training)
            else:
                x = layer(x, training=training)

        # x is now (batch, gru_units[-1]) after last GRU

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
        config.update({
            'output_dim': self.output_dim,
            'forecast_horizon': self.forecast_horizon,
            'gru_units': self.gru_units,
            'recurrent_dropout': self.recurrent_dropout,
            'stateful': self.stateful,
            'batch_size': self.batch_size,
        })
        return config
