#!/usr/bin/env python3
"""
Multi-Layer Perceptron (MLP) model for time-series forecasting.
"""

import tensorflow as tf
from .base import BaseForecaster


class MLP(BaseForecaster):
    """
    Simple feed-forward MLP for time-series forecasting.

    Architecture:
        Input (batch, sequence_length, features)
        → Flatten
        → Dense layers with dropout
        → Output (batch, forecast_horizon * output_dim)
        → Reshape to (batch, forecast_horizon, output_dim)
    """

    def __init__(self, config, output_dim=1, name='MLP', **kwargs):
        """
        Initialize MLP model.

        Args:
            config: Configuration object
            output_dim: Dimension of output features (default: 1 for univariate)
            name: Model name
            **kwargs: Additional arguments
        """
        super().__init__(config, name=name, **kwargs)

        self.output_dim = output_dim
        self.forecast_horizon = config.data.forecast_horizon

        # Flatten layer
        self.flatten = tf.keras.layers.Flatten()

        # Build dense layers from config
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
            f"MLP initialized with {len(config.model.hidden_units)} hidden layers: "
            f"{config.model.hidden_units}, output_dim={output_dim}, "
            f"forecast_horizon={self.forecast_horizon}"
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
        # Flatten input: (batch, sequence_length * features)
        x = self.flatten(inputs)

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
        })
        return config
