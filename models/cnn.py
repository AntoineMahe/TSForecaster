#!/usr/bin/env python3
"""
Convolutional Neural Network (CNN) model for time-series forecasting.
"""

import tensorflow as tf
from .base import BaseForecaster


class CNN(BaseForecaster):
    """
    1D CNN for time-series forecasting.

    Architecture:
        Input (batch, sequence_length, features)
        → Conv1D layers with pooling
        → Flatten
        → Dense layers with dropout
        → Output (batch, forecast_horizon * output_dim)
        → Reshape to (batch, forecast_horizon, output_dim)

    Based on the original Deep-Model-Identification-Toolbox CNN architecture.
    Configuration supports:
        - Multiple conv layers with different kernel sizes and filters
        - Optional pooling layers
        - Dense decoder layers
    """

    def __init__(self, config, output_dim=1, name='CNN', **kwargs):
        """
        Initialize CNN model.

        Args:
            config: Configuration object with:
                - model.conv_filters: List of filter counts [32, 64, 128]
                - model.kernel_size: Kernel size for conv layers (default: 3)
                - model.pool_size: Pool size for pooling (default: 2, 0 = no pooling)
                - model.hidden_units: Dense layer units after conv layers
                - model.dropout: Dropout rate
            output_dim: Dimension of output features (default: 1)
            name: Model name
        """
        super().__init__(config, name=name, **kwargs)

        self.output_dim = output_dim
        self.forecast_horizon = config.data.forecast_horizon

        # Conv layers configuration
        # Use config values if provided, otherwise use model-specific defaults
        self.conv_filters = config.model.conv_filters if config.model.conv_filters is not None else [32, 64, 128]
        self.kernel_size = config.model.kernel_size
        self.pool_size = config.model.pool_size

        # Build conv layers
        self.conv_layers = []
        for i, filters in enumerate(self.conv_filters):
            self.conv_layers.append(
                tf.keras.layers.Conv1D(
                    filters=filters,
                    kernel_size=self.kernel_size,
                    activation=config.model.activation,
                    padding='same',
                    name=f'conv1d_{i}'
                )
            )

            # Add pooling if pool_size > 1
            if self.pool_size > 1:
                self.conv_layers.append(
                    tf.keras.layers.MaxPooling1D(
                        pool_size=self.pool_size,
                        padding='same',
                        name=f'pool_{i}'
                    )
                )

        # Flatten layer
        self.flatten = tf.keras.layers.Flatten()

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
            f"CNN initialized with {len(self.conv_filters)} conv layers: "
            f"filters={self.conv_filters}, kernel={self.kernel_size}, "
            f"pool={self.pool_size}, dense={config.model.hidden_units}, "
            f"output_dim={output_dim}, forecast_horizon={self.forecast_horizon}"
        )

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

        # Pass through conv layers
        for layer in self.conv_layers:
            x = layer(x, training=training)

        # Flatten: (batch, flattened_features)
        x = self.flatten(x)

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
            'conv_filters': self.conv_filters,
            'kernel_size': self.kernel_size,
            'pool_size': self.pool_size,
        })
        return config
