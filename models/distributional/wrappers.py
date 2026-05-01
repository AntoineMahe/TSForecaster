"""
Distributional wrappers for existing forecasting models.

Converts point-estimate models to distributional forecasters by replacing
the final output layer with a distributional head (e.g., QuantileHead).
"""

import tensorflow as tf
import logging
from typing import Optional, List
from models.distributional.base import DistributionalOutput, DistributionalModel
from models.distributional.quantile import QuantileHead, QuantileDistOutput


class DistributionalForecaster(DistributionalModel):
    """
    Generic wrapper to convert any forecasting model to distributional.

    Takes a base model and replaces its final output layer with a
    distributional head.
    """

    def __init__(
        self,
        base_model,
        dist_head,
        dist_type='quantile',
        feature_names=None,
        name='distributional_forecaster'
    ):
        """
        Args:
            base_model: Base forecasting model (without final output layer)
            dist_head: Distributional head (QuantileHead, MDNHead, etc.)
            dist_type: Type of distribution
            feature_names: Names of predicted features
            name: Model name
        """
        super().__init__(
            base_model=base_model,
            dist_head=dist_head,
            dist_type=dist_type,
            feature_names=feature_names,
            name=name
        )

        self.logger = logging.getLogger(self.__class__.__name__)

    def call(self, inputs, training=False):
        """
        Forward pass.

        Args:
            inputs: Input tensor (batch, seq_len, features)
            training: Training mode flag

        Returns:
            Distribution parameters (format depends on dist_type)
        """
        # Get features from base model
        features = self.base_model(inputs, training=training)

        # Apply distributional head
        # features shape: (batch, forecast_horizon, hidden_dim)
        # We need to apply dist_head to each time step

        batch_size = tf.shape(features)[0]
        horizon = tf.shape(features)[1]
        hidden_dim = features.shape[-1]

        # Reshape to (batch * horizon, hidden_dim)
        features_flat = tf.reshape(features, (-1, hidden_dim))

        # Apply distributional head
        dist_params_flat = self.dist_head(features_flat, training=training)

        # Reshape back to (batch, horizon, n_features, n_quantiles) for quantile
        if self.dist_type == 'quantile':
            n_features = dist_params_flat.shape[1]
            n_quantiles = dist_params_flat.shape[2]
            dist_params = tf.reshape(
                dist_params_flat,
                (batch_size, horizon, n_features, n_quantiles)
            )
        else:
            # For other distribution types, reshape appropriately
            dist_params = dist_params_flat

        return dist_params

    def predict_distribution(self, inputs):
        """
        Predict distribution for inputs.

        Args:
            inputs: Input tensor

        Returns:
            DistributionalOutput object (or list of them for multi-step)
        """
        dist_params = self(inputs, training=False)

        if self.dist_type == 'quantile':
            # For multi-step, return list of distributions
            horizon = dist_params.shape[1]

            if horizon == 1:
                # Single-step: return single distribution
                quantile_values = dist_params[:, 0, :, :]  # (batch, n_features, n_quantiles)
                return QuantileDistOutput(
                    quantile_values=quantile_values,
                    quantile_levels=self.dist_head.quantiles,
                    feature_names=self.feature_names
                )
            else:
                # Multi-step: return list of distributions
                distributions = []
                for h in range(horizon):
                    quantile_values = dist_params[:, h, :, :]
                    dist_output = QuantileDistOutput(
                        quantile_values=quantile_values,
                        quantile_levels=self.dist_head.quantiles,
                        feature_names=self.feature_names
                    )
                    distributions.append(dist_output)
                return distributions
        else:
            raise NotImplementedError(f"Distribution type {self.dist_type} not yet implemented")


def make_distributional_attention(
    config,
    output_dim=1,
    quantiles=None,
    num_heads=None,
    attention_type='single',
    name='DistributionalAttention'
):
    """
    Create distributional Attention model.

    Args:
        config: Configuration object
        output_dim: Number of features to predict
        quantiles: Quantile levels (default: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
        num_heads: Number of attention heads (for MultiHeadAttention)
        attention_type: 'single' or 'multi' head attention
        name: Model name

    Returns:
        DistributionalForecaster wrapping Attention model
    """
    from models.attention import Attention, MultiHeadAttention

    if quantiles is None:
        quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

    # Create base model WITHOUT final output layer
    # We'll need to modify the model construction

    if attention_type == 'single':
        # Create Attention model but override output layer
        base_model = Attention(config, output_dim=config.model.attention_dim, name='attention_base')
        # Remove final output layer
        base_model.output_dense = tf.keras.layers.Lambda(lambda x: x)  # Identity
    else:
        # Create MultiHeadAttention
        if num_heads is None:
            num_heads = 4
        base_model = MultiHeadAttention(
            config,
            output_dim=config.model.attention_dim,
            num_heads=num_heads,
            name='multihead_attention_base'
        )
        base_model.output_dense = tf.keras.layers.Lambda(lambda x: x)  # Identity

    # Create quantile head
    dist_head = QuantileHead(
        quantiles=quantiles,
        n_features=output_dim,
        hidden_units=64,  # Small hidden layer
        enforce_monotonicity=True,
        name='quantile_head'
    )

    # Create distributional model
    dist_model = DistributionalForecaster(
        base_model=base_model,
        dist_head=dist_head,
        dist_type='quantile',
        feature_names=[f'feature_{i}' for i in range(output_dim)],
        name=name
    )

    logging.info(
        f"Created {name} with {attention_type}-head attention, "
        f"{len(quantiles)} quantiles, output_dim={output_dim}"
    )

    return dist_model


def make_distributional_informer(
    config,
    output_dim=1,
    quantiles=None,
    d_model=512,
    n_heads=8,
    e_layers=3,
    d_layers=2,
    d_ff=2048,
    factor=5,
    distil=True,
    name='DistributionalInformer'
):
    """
    Create distributional Informer model.

    Args:
        config: Configuration object
        output_dim: Number of features to predict
        quantiles: Quantile levels
        d_model: Model dimension
        n_heads: Number of attention heads
        e_layers: Number of encoder layers
        d_layers: Number of decoder layers
        d_ff: Feed-forward dimension
        factor: ProbSparse sampling factor
        distil: Whether to use distilling
        name: Model name

    Returns:
        DistributionalForecaster wrapping Informer model
    """
    from models.informer import Informer

    if quantiles is None:
        quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

    # Create Informer WITHOUT final projection layer
    base_model = Informer(
        config=config,
        output_dim=d_model,  # Keep as d_model (will be replaced by dist_head)
        d_model=d_model,
        n_heads=n_heads,
        e_layers=e_layers,
        d_layers=d_layers,
        d_ff=d_ff,
        factor=factor,
        distil=distil,
        name='informer_base'
    )

    # Replace final projection with identity
    base_model.projection = tf.keras.layers.Lambda(lambda x: x)

    # Create quantile head
    dist_head = QuantileHead(
        quantiles=quantiles,
        n_features=output_dim,
        hidden_units=128,  # Larger hidden layer for complex model
        enforce_monotonicity=True,
        name='quantile_head'
    )

    # Create distributional model
    dist_model = DistributionalForecaster(
        base_model=base_model,
        dist_head=dist_head,
        dist_type='quantile',
        feature_names=[f'feature_{i}' for i in range(output_dim)],
        name=name
    )

    logging.info(
        f"Created {name}: d_model={d_model}, n_heads={n_heads}, "
        f"e_layers={e_layers}, d_layers={d_layers}, {len(quantiles)} quantiles"
    )

    return dist_model


def make_distributional_decoder(
    config,
    output_dim=1,
    quantiles=None,
    d_model=256,
    n_heads=8,
    n_layers=6,
    d_ff=1024,
    use_patching=False,
    patch_len=16,
    name='DistributionalDecoder'
):
    """
    Create distributional Transformer Decoder model.

    Args:
        config: Configuration object
        output_dim: Number of features to predict
        quantiles: Quantile levels
        d_model: Model dimension
        n_heads: Number of attention heads
        n_layers: Number of decoder layers
        d_ff: Feed-forward dimension
        use_patching: Whether to use patch embedding
        patch_len: Patch length if using patching
        name: Model name

    Returns:
        DistributionalForecaster wrapping TransformerDecoder model
    """
    from models.decoder import TransformerDecoder

    if quantiles is None:
        quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

    # Create TransformerDecoder WITHOUT final projection
    base_model = TransformerDecoder(
        config=config,
        output_dim=d_model,  # Keep as d_model
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        use_patching=use_patching,
        patch_len=patch_len,
        name='decoder_base'
    )

    # Replace final projection with identity
    base_model.output_projection = tf.keras.layers.Lambda(lambda x: x)

    # Create quantile head
    dist_head = QuantileHead(
        quantiles=quantiles,
        n_features=output_dim,
        hidden_units=128,
        enforce_monotonicity=True,
        name='quantile_head'
    )

    # Create distributional model
    dist_model = DistributionalForecaster(
        base_model=base_model,
        dist_head=dist_head,
        dist_type='quantile',
        feature_names=[f'feature_{i}' for i in range(output_dim)],
        name=name
    )

    logging.info(
        f"Created {name}: d_model={d_model}, n_heads={n_heads}, "
        f"n_layers={n_layers}, use_patching={use_patching}, {len(quantiles)} quantiles"
    )

    return dist_model


# Convenience function for creating any distributional model
def create_distributional_model(
    model_type: str,
    config,
    output_dim: int = 1,
    quantiles: Optional[List[float]] = None,
    **model_kwargs
):
    """
    Create a distributional model of specified type.

    Args:
        model_type: Type of model ('attention', 'multihead', 'informer', 'decoder')
        config: Configuration object
        output_dim: Number of features to predict
        quantiles: Quantile levels
        **model_kwargs: Additional model-specific arguments

    Returns:
        DistributionalForecaster instance
    """
    model_type = model_type.lower()

    if model_type in ['attention', 'attn', 'attnsp']:
        return make_distributional_attention(
            config=config,
            output_dim=output_dim,
            quantiles=quantiles,
            attention_type='single',
            **model_kwargs
        )
    elif model_type in ['multiheadattention', 'mha', 'multihead']:
        return make_distributional_attention(
            config=config,
            output_dim=output_dim,
            quantiles=quantiles,
            attention_type='multi',
            **model_kwargs
        )
    elif model_type == 'informer':
        return make_distributional_informer(
            config=config,
            output_dim=output_dim,
            quantiles=quantiles,
            **model_kwargs
        )
    elif model_type in ['decoder', 'transformerdecoder', 'tfmdecoder']:
        return make_distributional_decoder(
            config=config,
            output_dim=output_dim,
            quantiles=quantiles,
            **model_kwargs
        )
    else:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported: attention, multihead, informer, decoder"
        )
