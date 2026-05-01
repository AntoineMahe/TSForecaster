#!/usr/bin/env python3
"""
Multi-Granularity Attention Model for Time-Series Forecasting.

Architecture with separate attention heads per temporal granularity,
enabling the model to learn patterns at different time scales.
"""

import tensorflow as tf
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class MultiGranularityAttention(tf.keras.Model):
    """
    Multi-granularity attention model with separate heads per timeframe.

    Architecture:
        Input: Dict of {granularity: (batch, seq_len, features)}
        ├─ Head 1: Attention on 5m data  (short-term patterns)
        ├─ Head 2: Attention on 15m data (medium-term patterns)
        ├─ Head 3: Attention on 1h data  (long-term trends)
        └─ Combine → Dense → Prediction

    Each attention head processes its granularity independently,
    then outputs are concatenated and passed through dense layers
    for final multi-step predictions.
    """

    def __init__(
        self,
        granularities: List[str],
        attention_dim: int,
        hidden_units: List[int],
        forecast_horizon: int,
        output_dim: int,
        dropout: float = 0.1,
        l2_reg: float = 1e-4,
        use_distributional: bool = False,
        quantiles: Optional[List[float]] = None,
        combiner_type: str = "dense",
        **kwargs,
    ):
        """
        Initialize multi-granularity attention model.

        Args:
            granularities: List of granularities (e.g., ['5m', '15m', '1h'])
            attention_dim: Attention dimension for each head
            hidden_units: List of hidden layer sizes for combiner network
            forecast_horizon: Number of steps to predict
            output_dim: Number of output features
            dropout: Dropout rate
            l2_reg: L2 regularization weight for all Dense layers
            use_distributional: Whether to use quantile regression
            quantiles: Quantiles for distributional forecasting
            combiner_type: Type of combiner network ('dense', 'deep_dense', 'residual', 'gru')
        """
        super().__init__(**kwargs)

        self.granularities = granularities
        self.attention_dim = attention_dim
        self.hidden_units = hidden_units
        self.forecast_horizon = forecast_horizon
        self.output_dim = output_dim
        self.dropout_rate = dropout
        self.l2_reg = l2_reg
        self.use_distributional = use_distributional
        self.quantiles_list = quantiles or [0.1, 0.25, 0.5, 0.75, 0.9]
        self.n_quantiles = len(self.quantiles_list) if use_distributional else 1
        self.combiner_type = combiner_type

        # Separate attention head for each granularity
        self.attention_heads = {}
        for gran in granularities:
            self.attention_heads[gran] = AttentionHead(
                attention_dim=attention_dim,
                dropout=dropout,
                l2_reg=l2_reg,
                name=f"attention_head_{gran}",
            )

        # Build combiner network
        self._build_combiner(hidden_units, dropout, l2_reg)

        # Build position embeddings and output layer
        self._build_output(
            hidden_units,
            l2_reg,
            forecast_horizon,
            output_dim,
            use_distributional,
            granularities,
            attention_dim,
        )

    def _build_combiner(self, hidden_units: List[int], dropout: float, l2_reg: float):
        """Build combiner network based on combiner_type."""
        regularizer = tf.keras.regularizers.L2(l2_reg) if l2_reg > 0 else None
        self.combiner_layers = []

        if self.combiner_type == "dense":
            for i, units in enumerate(hidden_units):
                self.combiner_layers.append(
                    tf.keras.layers.Dense(
                        units,
                        activation="relu",
                        kernel_regularizer=regularizer,
                        name=f"combiner_{i}",
                    )
                )
                if dropout > 0:
                    self.combiner_layers.append(
                        tf.keras.layers.Dropout(dropout, name=f"combiner_dropout_{i}")
                    )

        elif self.combiner_type == "deep_dense":
            for i, units in enumerate(hidden_units):
                self.combiner_layers.append(
                    tf.keras.layers.Dense(
                        units,
                        activation="relu",
                        kernel_regularizer=regularizer,
                        name=f"combiner_{i}",
                    )
                )
                self.combiner_layers.append(
                    tf.keras.layers.LayerNormalization(name=f"combiner_ln_{i}")
                )
                if dropout > 0:
                    self.combiner_layers.append(
                        tf.keras.layers.Dropout(dropout, name=f"combiner_dropout_{i}")
                    )

        elif self.combiner_type == "residual":
            # Skip connection projects concat_dim -> final hidden dim
            self.combiner_skip_projection = tf.keras.layers.Dense(
                hidden_units[-1],
                kernel_regularizer=regularizer,
                name="combiner_skip_proj",
            )
            for i, units in enumerate(hidden_units):
                self.combiner_layers.append(
                    tf.keras.layers.Dense(
                        units,
                        activation="relu",
                        kernel_regularizer=regularizer,
                        name=f"combiner_{i}",
                    )
                )
                if dropout > 0:
                    self.combiner_layers.append(
                        tf.keras.layers.Dropout(dropout, name=f"combiner_dropout_{i}")
                    )

        elif self.combiner_type == "gru":
            # Use GRUCell to avoid cuDNN issues with seq_len=1
            self.combiner_gru_cell = tf.keras.layers.GRUCell(
                hidden_units[0], name="combiner_gru_cell"
            )
            self.combiner_layers.append(
                tf.keras.layers.Dense(
                    hidden_units[-1],
                    activation="relu",
                    kernel_regularizer=regularizer,
                    name="combiner_gru_dense",
                )
            )
            if dropout > 0:
                self.combiner_layers.append(
                    tf.keras.layers.Dropout(dropout, name="combiner_gru_dropout")
                )

        else:
            raise ValueError(
                f"Unknown combiner_type: {self.combiner_type}. "
                f"Supported: dense, deep_dense, residual, gru"
            )

    def _build_output(
        self,
        hidden_units,
        l2_reg,
        forecast_horizon,
        output_dim,
        use_distributional,
        granularities,
        attention_dim,
    ):
        """Build position embeddings and output layer (called from __init__)."""
        regularizer = tf.keras.regularizers.L2(l2_reg) if l2_reg > 0 else None

        # Position embeddings for multi-step forecasting
        # Each forecast horizon step gets a unique learnable embedding
        # This allows the model to produce different predictions for different future timesteps
        self.position_embeddings = self.add_weight(
            name="position_embeddings",
            shape=(forecast_horizon, hidden_units[-1]),
            initializer="glorot_uniform",
            regularizer=regularizer,
            trainable=True,
        )

        # Output layer
        if use_distributional:
            from models.distributional import QuantileHead

            self.output_layer = QuantileHead(
                n_features=output_dim,
                quantiles=self.quantiles_list,
                name="distributional_output",
            )
            # For compatibility with trainers that expect dist_head
            self.dist_head = self.output_layer
        else:
            # Point estimate - outputs single step prediction
            # Will be called once per horizon step with position embeddings
            self.output_layer = tf.keras.layers.Dense(
                output_dim, activation=None, name="point_output"
            )

        logger.info(
            f"Initialized MultiGranularityAttention: "
            f"granularities={granularities}, "
            f"attention_dim={attention_dim}, "
            f"hidden_units={hidden_units}, "
            f"distributional={use_distributional}"
        )

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False):
        """
        Forward pass.

        Args:
            inputs: Dict mapping granularity -> (batch, seq_len, features)
            training: Whether in training mode

        Returns:
            If distributional: (batch, horizon, output_dim, n_quantiles)
            Otherwise: (batch, horizon, output_dim)
        """
        # Validate inputs cover every expected granularity
        missing = [g for g in self.granularities if g not in inputs]
        if missing:
            raise ValueError(
                f"inputs dict missing granularity keys: {missing}. "
                f"Expected {list(self.granularities)}, got {list(inputs.keys())}."
            )

        # Process each granularity through its attention head
        attention_outputs = []
        for gran in self.granularities:
            x = inputs[gran]  # (batch, seq_len, features)
            attended = self.attention_heads[gran](x, training=training)
            attention_outputs.append(attended)

        # Concatenate all attention outputs
        combined = tf.concat(attention_outputs, axis=-1)  # (batch, concat_dim)

        # Pass through combiner network
        if self.combiner_type == "gru":
            # Single-step GRU: use cell directly with zero initial state
            batch_size = tf.shape(combined)[0]
            initial_state = tf.zeros((batch_size, self.combiner_gru_cell.units))
            x, _ = self.combiner_gru_cell(
                combined, states=[initial_state], training=training
            )
            for layer in self.combiner_layers:
                x = layer(x, training=training)
        else:
            x = combined
            for layer in self.combiner_layers:
                x = layer(x, training=training)
            if self.combiner_type == "residual":
                x = x + self.combiner_skip_projection(combined)

        # Generate predictions for each time step
        if self.use_distributional:
            # For multi-step, we need to apply the quantile head to each step
            # Create separate outputs for each horizon step

            # Add positional encoding for each horizon step to create step-specific inputs
            # x shape: (batch, hidden_dim)
            # position_embeddings shape: (forecast_horizon, hidden_dim)
            all_predictions = []
            for h in range(self.forecast_horizon):
                # Add position embedding to make input step-specific
                x_h = x + self.position_embeddings[h]  # Broadcast over batch dimension

                # Apply quantile head - outputs (batch, output_dim, n_quantiles)
                step_pred = self.output_layer(x_h, training=training)
                all_predictions.append(step_pred)

            # Stack along horizon dimension
            # Each is (batch, output_dim, n_quantiles)
            # Stack to (batch, horizon, output_dim, n_quantiles)
            output = tf.stack(all_predictions, axis=1)

        else:
            # Point estimate with position embeddings for each horizon step
            # This ensures different forecast steps produce different predictions
            all_predictions = []
            for h in range(self.forecast_horizon):
                # Add position embedding to make input step-specific
                x_h = x + self.position_embeddings[h]  # Broadcast over batch dimension

                # Apply output layer - outputs (batch, horizon * output_dim)
                # But we only want one step, so use a per-step output size
                step_pred = self.output_layer(
                    x_h, training=training
                )  # (batch, output_dim)
                all_predictions.append(step_pred)

            # Stack along horizon dimension: (batch, horizon, output_dim)
            output = tf.stack(all_predictions, axis=1)

        return output

    def get_config(self):
        """Return model configuration for serialization."""
        config = super().get_config()
        config.update(
            {
                "granularities": self.granularities,
                "attention_dim": self.attention_dim,
                "hidden_units": self.hidden_units,
                "forecast_horizon": self.forecast_horizon,
                "output_dim": self.output_dim,
                "dropout": self.dropout_rate,
                "use_distributional": self.use_distributional,
                "quantiles": self.quantiles_list,
                "combiner_type": self.combiner_type,
            }
        )
        return config


class AttentionHead(tf.keras.layers.Layer):
    """
    Single attention head for one granularity.

    Applies self-attention to a time series sequence and outputs
    a fixed-size representation.
    """

    def __init__(
        self, attention_dim: int, dropout: float = 0.1, l2_reg: float = 1e-4, **kwargs
    ):
        """
        Initialize attention head.

        Args:
            attention_dim: Dimension of attention mechanism
            dropout: Dropout rate
            l2_reg: L2 regularization weight for Dense layers
        """
        super().__init__(**kwargs)
        self.attention_dim = attention_dim
        self.dropout_rate = dropout
        self.l2_reg = l2_reg

    def build(self, input_shape):
        """Build layer."""
        # input_shape: (batch, seq_len, features)

        # Create regularizer if needed
        regularizer = tf.keras.regularizers.L2(self.l2_reg) if self.l2_reg > 0 else None

        # Query, Key, Value projections
        self.query_dense = tf.keras.layers.Dense(
            self.attention_dim, kernel_regularizer=regularizer, name="query"
        )
        self.key_dense = tf.keras.layers.Dense(
            self.attention_dim, kernel_regularizer=regularizer, name="key"
        )
        self.value_dense = tf.keras.layers.Dense(
            self.attention_dim, kernel_regularizer=regularizer, name="value"
        )

        # Dropout (guarded — None when disabled, matches other models' pattern)
        self.dropout = (
            tf.keras.layers.Dropout(self.dropout_rate)
            if self.dropout_rate > 0
            else None
        )

        # Output projection
        self.output_dense = tf.keras.layers.Dense(
            self.attention_dim,
            activation="relu",
            kernel_regularizer=regularizer,
            name="output",
        )

        super().build(input_shape)

    def call(self, inputs, training: bool = False):
        """
        Apply attention mechanism.

        Args:
            inputs: (batch, seq_len, features)
            training: Whether in training mode

        Returns:
            (batch, attention_dim) - aggregated representation
        """
        # Project to Q, K, V
        Q = self.query_dense(inputs)  # (batch, seq_len, attention_dim)
        K = self.key_dense(inputs)  # (batch, seq_len, attention_dim)
        V = self.value_dense(inputs)  # (batch, seq_len, attention_dim)

        # Scaled dot-product attention
        # Scores: Q * K^T / sqrt(d_k)
        scores = tf.matmul(Q, K, transpose_b=True)  # (batch, seq_len, seq_len)
        scores = scores / tf.math.sqrt(tf.cast(self.attention_dim, tf.float32))

        # Softmax to get attention weights
        attention_weights = tf.nn.softmax(scores, axis=-1)  # (batch, seq_len, seq_len)

        # Apply dropout (skipped when rate is 0)
        if self.dropout is not None:
            attention_weights = self.dropout(attention_weights, training=training)

        # Apply attention to values
        attended = tf.matmul(attention_weights, V)  # (batch, seq_len, attention_dim)

        # Aggregate across sequence - HYBRID APPROACH
        # Combine last timestep (recency) with mean (overall context)
        # This preserves temporal trajectory information while maintaining context
        last_step = attended[:, -1, :]  # (batch, attention_dim) - most recent timestep
        mean_context = tf.reduce_mean(
            attended, axis=1
        )  # (batch, attention_dim) - overall trend
        aggregated = tf.concat(
            [last_step, mean_context], axis=-1
        )  # (batch, 2*attention_dim)

        # Output projection - now projects from doubled dimension back to attention_dim
        output = self.output_dense(aggregated)  # (batch, attention_dim)

        return output

    def get_config(self):
        """Return layer configuration."""
        config = super().get_config()
        config.update(
            {
                "attention_dim": self.attention_dim,
                "dropout": self.dropout_rate,
                "l2_reg": self.l2_reg,
            }
        )
        return config
