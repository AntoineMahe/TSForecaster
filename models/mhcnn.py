#!/usr/bin/env python3
"""
Multi-Head Convolutional Neural Network (MH-CNN) for time-series forecasting.

Based on the RSS boat paper architecture. MH-CNNs have multiple parallel
conv branches ("heads") with different kernel sizes, allowing the network
to capture patterns at different temporal scales simultaneously.
"""

import tensorflow as tf
from .base import BaseForecaster


class MHCNN(BaseForecaster):
    """
    Multi-Head CNN for time-series forecasting.

    Architecture:
        Input (batch, sequence_length, features)
        → Multiple parallel Conv1D branches (heads) with different kernels
        → Concatenate head outputs
        → Dense layers with dropout
        → Output (batch, forecast_horizon * output_dim)
        → Reshape to (batch, forecast_horizon, output_dim)

    From the RSS boat paper:
        "MH-CNNs are attractive because of their ability to decouple each input
        since each head processes one input while the kernel size of the
        convolution (and their depth) can be adjusted to match the 'rhythm'
        of the data."

    Paper tested 48 MH-CNN variations with:
        - 4 branches with kernel sizes [3, 4, 5, 6]
        - Each branch processes ALL input (not per-variable)
        - Network "chooses" which kernel to use automatically

    Performance: MH-CNN > CNN but < MLP in single-step accuracy.
    Trade-off: More parameters and slower inference than simple CNN.
    """

    def __init__(self, config, output_dim=1, name='MHCNN', **kwargs):
        """
        Initialize Multi-Head CNN model.

        Args:
            config: Configuration object with:
                - model.conv_filters: Filters per head (default: [32])
                - model.kernel_sizes: List of kernel sizes for heads (default: [3,4,5,6])
                - model.hidden_units: Dense layer units after concatenation
                - model.dropout: Dropout rate
                - model.pool_size: Pool size (0 = no pooling)
            output_dim: Dimension of output features (default: 1)
            name: Model name
        """
        super().__init__(config, name=name, **kwargs)

        self.output_dim = output_dim
        self.forecast_horizon = config.data.forecast_horizon

        # Multi-head configuration
        # Use config values if provided, otherwise use model-specific defaults
        self.kernel_sizes = config.model.kernel_sizes if config.model.kernel_sizes is not None else [3, 4, 5, 6]
        self.conv_filters = config.model.conv_filters if config.model.conv_filters is not None else [32]
        self.pool_size = config.model.pool_size

        # Build multiple heads (one per kernel size)
        self.heads = []
        for kernel_size in self.kernel_sizes:
            head_layers = []

            # Each head has its own conv stack
            for i, filters in enumerate(self.conv_filters):
                head_layers.append(
                    tf.keras.layers.Conv1D(
                        filters=filters,
                        kernel_size=kernel_size,
                        activation=config.model.activation,
                        padding='same',
                        name=f'head_k{kernel_size}_conv_{i}'
                    )
                )

                # Add pooling if specified
                if self.pool_size > 1:
                    head_layers.append(
                        tf.keras.layers.MaxPooling1D(
                            pool_size=self.pool_size,
                            padding='same',
                            name=f'head_k{kernel_size}_pool_{i}'
                        )
                    )

            # Flatten each head's output
            head_layers.append(
                tf.keras.layers.Flatten(name=f'head_k{kernel_size}_flatten')
            )

            self.heads.append(head_layers)

        # Concatenation layer
        self.concat = tf.keras.layers.Concatenate(name='concat_heads')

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
            f"MHCNN initialized with {len(self.heads)} heads: "
            f"kernels={self.kernel_sizes}, filters={self.conv_filters}, "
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
        # Process each head independently
        head_outputs = []
        for head_layers in self.heads:
            x = inputs
            for layer in head_layers:
                x = layer(x, training=training)
            head_outputs.append(x)

        # Concatenate all head outputs
        x = self.concat(head_outputs)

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
            'kernel_sizes': self.kernel_sizes,
            'conv_filters': self.conv_filters,
            'pool_size': self.pool_size,
        })
        return config
