#!/usr/bin/env python3
"""
Attention-based models for time-series forecasting.
"""

import numpy as np
import tensorflow as tf
from .base import BaseForecaster


class Attention(BaseForecaster):
    """
    Attention-based network for time-series forecasting (ATTNSP variant).

    Architecture:
        Input (batch, sequence_length, features)
        → Embedding
        → Positional encoding
        → Q/K/V projections
        → Causal self-attention
        → Feed-forward layers with dropout
        → Output (batch, forecast_horizon, output_dim)

    Based on the original Deep-Model-Identification-Toolbox ATTNSP architecture.
    Uses causal (masked) self-attention to prevent information leakage from future.
    """

    def __init__(self, config, output_dim=1, name='Attention', **kwargs):
        """
        Initialize Attention model.

        Args:
            config: Configuration object with:
                - model.attention_dim: Dimension for attention embeddings (default: 64)
                - model.hidden_units: Dense layer units after attention
                - model.dropout: Dropout rate
            output_dim: Dimension of output features (default: 1)
            name: Model name
        """
        super().__init__(config, name=name, **kwargs)

        self.output_dim = output_dim
        self.forecast_horizon = config.data.forecast_horizon
        self.sequence_length = config.data.sequence_length

        # Attention configuration
        self.attention_dim = getattr(config.model, 'attention_dim', 64)

        # Embedding layer (project input features to attention dimension)
        self.embedding = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(self.attention_dim, use_bias=False, activation=None),
            name='embedding'
        )

        # Q/K/V projection layers
        self.query_proj = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(self.attention_dim, activation=config.model.activation),
            name='query_projection'
        )
        self.key_proj = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(self.attention_dim, activation=config.model.activation),
            name='key_projection'
        )
        self.value_proj = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(self.attention_dim, activation=config.model.activation),
            name='value_projection'
        )

        # Feed-forward layers after attention
        self.dense_layers = []
        for i, units in enumerate(config.model.hidden_units):
            self.dense_layers.append(
                tf.keras.layers.TimeDistributed(
                    tf.keras.layers.Dense(
                        units,
                        activation=config.model.activation,
                        name=f'dense_{i}'
                    )
                )
            )
            if config.model.dropout > 0:
                self.dense_layers.append(
                    tf.keras.layers.Dropout(
                        config.model.dropout,
                        name=f'dropout_{i}'
                    )
                )

        # Output layer (applied to each time step)
        self.output_dense = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(self.output_dim, activation=None),
            name='output_projection'
        )

        # Create causal mask (lower triangular matrix)
        # This prevents attending to future time steps
        self.causal_mask = tf.linalg.band_part(
            tf.ones((self.sequence_length, self.sequence_length)), -1, 0
        )

        self.logger.info(
            f"Attention initialized with attention_dim={self.attention_dim}, "
            f"dense={config.model.hidden_units}, dropout={config.model.dropout}, "
            f"output_dim={output_dim}, forecast_horizon={self.forecast_horizon}"
        )

    def positional_encoding(self, embedded, max_len=5000):
        """
        Add positional encoding to embedded sequences.

        Args:
            embedded: Tensor of shape (batch, sequence_length, attention_dim)
            max_len: Maximum sequence length for encoding

        Returns:
            Tensor with positional encoding added
        """
        # Create positional encoding
        position = np.arange(max_len, dtype=np.float32)[:, np.newaxis]
        div_term = np.exp(
            np.arange(0, self.attention_dim, 2, dtype=np.float32) *
            (-np.log(10000.0) / self.attention_dim)
        )

        encoding = np.zeros([max_len, self.attention_dim], np.float32)
        encoding[:, 0::2] = np.sin(position * div_term)
        encoding[:, 1::2] = np.cos(position * div_term)

        # Add positional encoding to embeddings
        encoding_tensor = tf.cast(encoding, dtype=tf.float32)
        return embedded + encoding_tensor[:tf.shape(embedded)[1], :]

    def scaled_dot_product_attention(self, query, key, value, mask):
        """
        Compute scaled dot-product attention.

        Args:
            query: Query tensor (batch, sequence_length, attention_dim)
            key: Key tensor (batch, sequence_length, attention_dim)
            value: Value tensor (batch, sequence_length, attention_dim)
            mask: Causal mask (sequence_length, sequence_length)

        Returns:
            Attention output tensor (batch, sequence_length, attention_dim)
        """
        # Compute attention scores: (batch, seq_len, seq_len)
        d_k = tf.cast(tf.shape(key)[-1], tf.float32)
        scores = tf.matmul(query, key, transpose_b=True) / tf.math.sqrt(d_k)

        # Apply causal mask (set future positions to -inf)
        mask = tf.expand_dims(mask, 0)  # (1, seq_len, seq_len)
        masked_scores = scores * mask - (1 - mask) * 1e9

        # Compute attention weights
        attention_weights = tf.nn.softmax(masked_scores, axis=-1)

        # Apply attention to values
        output = tf.matmul(attention_weights, value)

        return output

    def call(self, inputs, training=False):
        """
        Forward pass.

        Args:
            inputs: Tensor of shape (batch, sequence_length, features)
            training: Boolean for training mode

        Returns:
            Predictions of shape (batch, forecast_horizon, output_dim)
        """
        # Embedding: (batch, sequence_length, attention_dim)
        embedded = self.embedding(inputs)

        # Add positional encoding
        pos_encoded = self.positional_encoding(embedded)

        # Q/K/V projections
        query = self.query_proj(pos_encoded)
        key = self.key_proj(pos_encoded)
        value = self.value_proj(pos_encoded)

        # Apply attention
        attn_output = self.scaled_dot_product_attention(query, key, value, self.causal_mask)

        # Feed-forward layers
        x = attn_output
        for layer in self.dense_layers:
            x = layer(x, training=training)

        # Output projection: (batch, sequence_length, output_dim)
        all_predictions = self.output_dense(x)

        # Take last forecast_horizon predictions
        # For single-step: take last time step [-1]
        # For multi-step: take last forecast_horizon steps
        if self.forecast_horizon == 1:
            outputs = all_predictions[:, -1:, :]  # (batch, 1, output_dim)
        else:
            outputs = all_predictions[:, -self.forecast_horizon:, :]  # (batch, forecast_horizon, output_dim)

        return outputs

    def get_config(self):
        """Get model configuration."""
        config = super().get_config()
        config.update({
            'output_dim': self.output_dim,
            'forecast_horizon': self.forecast_horizon,
            'attention_dim': self.attention_dim,
            'sequence_length': self.sequence_length,
        })
        return config
