#!/usr/bin/env python3
"""
Transformer Decoder-only model for time-series forecasting.

Implements a decoder-only transformer architecture similar to GPT-style models
and TimesFM (Time Series Foundation Model). Useful for autoregressive forecasting
and can be pretrained on large-scale time series data.
"""

import tensorflow as tf

from .base import BaseForecaster


class TransformerDecoderLayer(tf.keras.layers.Layer):
    """
    Single transformer decoder layer with causal self-attention and FFN.
    """

    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        dropout=0.1,
        activation="gelu",
        norm_first=False,
        name="transformer_decoder_layer",
        **kwargs,
    ):
        """
        Initialize decoder layer.

        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            d_ff: Feed-forward network dimension
            dropout: Dropout rate
            activation: Activation function name
            norm_first: If True use pre-LN (normalise before each sub-block,
                residual stream left un-normalised); if False use post-LN
            name: Layer name
        """
        super().__init__(name=name, **kwargs)

        self.norm_first = norm_first

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff

        # Multi-head self-attention
        self.self_attention = tf.keras.layers.MultiHeadAttention(
            num_heads=n_heads,
            key_dim=d_model // n_heads,
            dropout=dropout,
            name="self_attention",
        )

        # Feed-forward network
        ffn_layers = [
            tf.keras.layers.Dense(d_ff, activation=activation, name="ffn_dense1")
        ]
        if dropout > 0:
            ffn_layers.append(tf.keras.layers.Dropout(dropout))
        ffn_layers.append(tf.keras.layers.Dense(d_model, name="ffn_dense2"))
        if dropout > 0:
            ffn_layers.append(tf.keras.layers.Dropout(dropout))
        self.ffn = tf.keras.Sequential(ffn_layers, name="ffn")

        # Layer normalization
        self.layernorm1 = tf.keras.layers.LayerNormalization(
            epsilon=1e-6, name="layernorm1"
        )
        self.layernorm2 = tf.keras.layers.LayerNormalization(
            epsilon=1e-6, name="layernorm2"
        )

        self.dropout1 = (
            tf.keras.layers.Dropout(dropout)
            if dropout > 0
            else lambda x, training=False: x
        )
        self.dropout2 = (
            tf.keras.layers.Dropout(dropout)
            if dropout > 0
            else lambda x, training=False: x
        )

    def call(self, x, training=False, attention_mask=None):
        """
        Forward pass.

        Args:
            x: Input tensor (batch, seq_len, d_model)
            training: Training mode flag
            attention_mask: Causal attention mask

        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        if self.norm_first:
            # Pre-LN: normalise the sub-block input, add to the raw residual.
            h = self.layernorm1(x)
            attn_output = self.self_attention(
                query=h,
                value=h,
                key=h,
                attention_mask=attention_mask,
                training=training,
            )
            x = x + self.dropout1(attn_output, training=training)
            return x + self.ffn(self.layernorm2(x), training=training)

        # Self-attention with residual connection
        attn_output = self.self_attention(
            query=x, value=x, key=x, attention_mask=attention_mask, training=training
        )
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)

        # Feed-forward network with residual connection
        ffn_output = self.ffn(out1, training=training)
        out2 = self.layernorm2(out1 + ffn_output)

        return out2


class PositionalEmbedding(tf.keras.layers.Layer):
    """
    Learnable positional embedding layer.
    """

    def __init__(self, max_len, d_model, name="positional_embedding", **kwargs):
        super().__init__(name=name, **kwargs)
        self.max_len = max_len
        self.d_model = d_model

        # Learnable positional embeddings
        self.pos_emb = self.add_weight(
            name="position_embeddings",
            shape=[max_len, d_model],
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, x):
        """Add positional embeddings to input."""
        seq_len = tf.shape(x)[1]
        return x + self.pos_emb[:seq_len, :]


class PatchEmbedding(tf.keras.layers.Layer):
    """
    Patch embedding for time series data.

    Divides the input sequence into patches and embeds each patch.
    Similar to Vision Transformer approach but for time series.
    """

    def __init__(self, patch_len, d_model, name="patch_embedding", **kwargs):
        super().__init__(name=name, **kwargs)
        self.patch_len = patch_len
        self.d_model = d_model

        self.projection = tf.keras.layers.Dense(d_model, name="patch_projection")

    def call(self, x):
        """
        Convert input to patches and project.

        Args:
            x: Input tensor (batch, seq_len, features)

        Returns:
            Patched tensor (batch, n_patches, d_model)
        """
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]
        features = tf.shape(x)[2]

        # Calculate number of patches
        n_patches = seq_len // self.patch_len

        # Reshape to patches: (batch, n_patches, patch_len * features)
        x = tf.reshape(
            x[:, : n_patches * self.patch_len, :],
            [batch_size, n_patches, self.patch_len * features],
        )

        # Project to d_model
        x = self.projection(x)

        return x


class TransformerDecoder(BaseForecaster):
    """
    Transformer Decoder-only model for time-series forecasting.

    Architecture:
        Input (batch, sequence_length, features)
        → Input projection
        → Positional embedding
        → Stack of decoder layers with causal self-attention
        → Output projection
        → Predictions (batch, forecast_horizon, output_dim)

    Similar to GPT-style models and TimesFM. Useful for:
    - Autoregressive forecasting
    - Transfer learning / foundation models
    - Large-scale pretraining
    """

    def __init__(
        self,
        config,
        output_dim=1,
        d_model=256,
        n_heads=8,
        n_layers=6,
        d_ff=1024,
        use_patching=False,
        patch_len=16,
        norm_first=False,
        name="TransformerDecoder",
        **kwargs,
    ):
        """
        Initialize Transformer Decoder model.

        Args:
            config: Configuration object
            output_dim: Output dimension (number of features to predict)
            d_model: Model dimension (default: 256)
            n_heads: Number of attention heads (default: 8)
            n_layers: Number of decoder layers (default: 6)
            d_ff: Feed-forward network dimension (default: 1024)
            use_patching: Whether to use patch embedding (default: False)
            patch_len: Length of each patch if using patching (default: 16)
            norm_first: Use pre-LN decoder layers instead of post-LN
                (default: False). The final layer norm is applied either way.
            name: Model name
        """
        super().__init__(config, name=name, **kwargs)

        self.output_dim = output_dim
        self.forecast_horizon = config.data.forecast_horizon
        self.sequence_length = config.data.sequence_length
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.use_patching = use_patching
        self.patch_len = patch_len
        self.norm_first = norm_first

        # Get input dimension from config features list
        self.input_dim = len(config.data.features)

        # Input embedding
        if use_patching:
            self.input_embedding = PatchEmbedding(
                patch_len=patch_len, d_model=d_model, name="patch_embedding"
            )
            max_len = (self.sequence_length // patch_len) + self.forecast_horizon
        else:
            self.input_embedding = tf.keras.layers.Dense(
                d_model, name="input_projection"
            )
            max_len = self.sequence_length + self.forecast_horizon

        # Positional embedding
        self.pos_embedding = PositionalEmbedding(
            max_len=max_len, d_model=d_model, name="positional_embedding"
        )

        # Dropout after embedding
        self.embedding_dropout = (
            tf.keras.layers.Dropout(config.model.dropout)
            if config.model.dropout > 0
            else lambda x, training=False: x
        )

        # Decoder layers
        self.decoder_layers = []
        for i in range(n_layers):
            self.decoder_layers.append(
                TransformerDecoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=config.model.dropout,
                    activation=config.model.activation,
                    norm_first=norm_first,
                    name=f"decoder_layer_{i}",
                )
            )

        # Final layer normalization
        self.final_layernorm = tf.keras.layers.LayerNormalization(
            epsilon=1e-6, name="final_layernorm"
        )

        # Output projection
        self.output_projection = tf.keras.layers.Dense(
            self.forecast_horizon * output_dim, name="output_projection"
        )

        # Create causal mask for autoregressive generation
        self.causal_mask = None

        self.logger.info(
            f"TransformerDecoder initialized: d_model={d_model}, n_heads={n_heads}, "
            f"n_layers={n_layers}, d_ff={d_ff}, use_patching={use_patching}, "
            f"patch_len={patch_len if use_patching else 'N/A'}, "
            f"norm_first={norm_first}, output_dim={output_dim}"
        )

    def _create_causal_mask(self, seq_len):
        """Create causal attention mask for autoregressive generation (for testing)."""
        # Use numpy to create causal mask
        import numpy as np

        # This method is for testing only (when seq_len is a Python int)
        mask = np.tril(np.ones((seq_len, seq_len), dtype=np.float32))
        # Convert to attention mask format (0 for attend, -inf for mask)
        mask = (1.0 - mask) * -1e9
        return tf.constant(mask, dtype=tf.float32)

    def _get_causal_mask(self, seq_len):
        """Get causal attention mask (compatible with @tf.function)."""
        # Use TensorFlow operations that work with symbolic tensors
        # Create a range tensor for indices
        i = tf.range(seq_len)[:, tf.newaxis]
        j = tf.range(seq_len)
        # Create causal mask: 1 where i >= j (lower triangle), 0 elsewhere
        mask = tf.cast(i >= j, tf.float32)
        # Convert to attention mask format (0 for attend, -1e9 for mask)
        mask = (1.0 - mask) * -1e9
        return mask

    def call(self, inputs, training=False):
        """
        Forward pass.

        Args:
            inputs: Input tensor of shape (batch, sequence_length, features)
            training: Training mode flag

        Returns:
            Predictions of shape (batch, forecast_horizon, output_dim)
        """
        # Input embedding
        x = self.input_embedding(inputs)
        seq_len = tf.shape(x)[1]

        # Add positional embedding
        x = self.pos_embedding(x)
        x = self.embedding_dropout(x, training=training)

        # Create causal attention mask
        # We need to handle this carefully for @tf.function compatibility
        # Create mask using TensorFlow ops that work with symbolic tensors
        causal_mask = self._get_causal_mask(seq_len)

        # Pass through decoder layers
        for decoder_layer in self.decoder_layers:
            x = decoder_layer(x, training=training, attention_mask=causal_mask)

        # Final layer normalization
        x = self.final_layernorm(x)

        # Direct multi-step head on the last position, the only one that
        # sees the whole input under the causal mask:
        # (batch, 1, horizon * output_dim) -> (batch, horizon, output_dim).
        # (Reading the last `horizon` positions instead would forecast
        # step 1 from a position that cannot see the latest inputs.)
        last = self.output_projection(x[:, -1:, :])
        return tf.reshape(last, [-1, self.forecast_horizon, self.output_dim])

    def forecast_autoregressive(self, inputs, training=False):
        """
        Autoregressive forecasting for multi-step prediction.

        Generates future steps one at a time by feeding predictions back as input.

        Args:
            inputs: Input tensor (batch, sequence_length, features)
            training: Training mode flag

        Returns:
            Predictions (batch, forecast_horizon, output_dim)
        """
        predictions = []

        # Start with input sequence
        current_input = inputs

        for _ in range(self.forecast_horizon):
            # Get prediction for next step
            pred = self(current_input, training=training)
            next_step = pred[:, -1:, :]  # Take last prediction

            predictions.append(next_step)

            # Append prediction to input for next iteration
            # For simplicity, we assume output_dim == input_dim
            # In practice, you might need to handle dimension mismatch
            current_input = tf.concat([current_input[:, 1:, :], next_step], axis=1)

        # Stack all predictions
        output = tf.concat(predictions, axis=1)

        return output

    def get_config(self):
        """Get model configuration."""
        config = super().get_config()
        config.update(
            {
                "output_dim": self.output_dim,
                "forecast_horizon": self.forecast_horizon,
                "sequence_length": self.sequence_length,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
                "d_ff": self.d_ff,
                "use_patching": self.use_patching,
                "patch_len": self.patch_len,
                "norm_first": self.norm_first,
            }
        )
        return config
