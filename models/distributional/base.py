"""
Base classes for distributional forecasting.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import tensorflow as tf


class DistributionalOutput(ABC):
    """
    Base class for distributional model outputs.

    Provides a unified interface for different distribution types
    to compute statistics, quantiles, samples, and risk metrics.
    """

    def __init__(self, feature_names=None):
        """
        Args:
            feature_names: List of feature names being predicted
        """
        self.feature_names = feature_names or ["feature_0"]

    @abstractmethod
    def mean(self) -> tf.Tensor:
        """
        Expected value E[Y].

        Returns:
            Tensor of shape (batch, n_features)
        """
        pass

    @abstractmethod
    def variance(self) -> tf.Tensor:
        """
        Variance Var[Y].

        Returns:
            Tensor of shape (batch, n_features)
        """
        pass

    @abstractmethod
    def std(self) -> tf.Tensor:
        """
        Standard deviation sqrt(Var[Y]).

        Returns:
            Tensor of shape (batch, n_features)
        """
        pass

    @abstractmethod
    def sample(self, n_samples: int = 1000) -> tf.Tensor:
        """
        Draw samples from the distribution.

        Args:
            n_samples: Number of samples to draw

        Returns:
            Tensor of shape (batch, n_features, n_samples)
        """
        pass

    @abstractmethod
    def quantile(self, q: float | list[float]) -> tf.Tensor:
        """
        Compute quantile(s).

        Args:
            q: Quantile level(s) in [0, 1]

        Returns:
            If q is float: Tensor of shape (batch, n_features)
            If q is list: Tensor of shape (batch, n_features, len(q))
        """
        pass

    @abstractmethod
    def pdf(self, y: tf.Tensor) -> tf.Tensor:
        """
        Probability density at y.

        Args:
            y: Values to evaluate, shape (batch, n_features) or (batch, n_features,
            n_points)

        Returns:
            Tensor of same shape as y
        """
        pass

    @abstractmethod
    def cdf(self, y: tf.Tensor) -> tf.Tensor:
        """
        Cumulative probability at y.

        Args:
            y: Values to evaluate, shape (batch, n_features) or (batch, n_features,
            n_points)

        Returns:
            Tensor of same shape as y
        """
        pass

    def confidence_interval(self, alpha: float = 0.05) -> tuple[tf.Tensor, tf.Tensor]:
        """
        Compute (alpha/2, 1-alpha/2) confidence interval.

        Args:
            alpha: Significance level (default 0.05 for 95% CI)

        Returns:
            Tuple of (lower, upper) bounds, each shape (batch, n_features)
        """
        lower = self.quantile(alpha / 2)
        upper = self.quantile(1 - alpha / 2)
        return lower, upper

    def prediction_interval(
        self, coverage: float = 0.95
    ) -> tuple[tf.Tensor, tf.Tensor]:
        """
        Compute prediction interval with specified coverage.

        Args:
            coverage: Desired coverage probability (e.g., 0.95 for 95%)

        Returns:
            Tuple of (lower, upper) bounds, each shape (batch, n_features)
        """
        alpha = 1 - coverage
        return self.confidence_interval(alpha)

    def risk_metrics(self, alpha: float = 0.05) -> dict[str, tf.Tensor]:
        """
        Compute financial risk metrics.

        Args:
            alpha: Significance level for VaR/CVaR (default 0.05 for 95% confidence)

        Returns:
            Dictionary containing:
                - 'VaR': Value at Risk (alpha-quantile)
                - 'CVaR': Conditional VaR (expected shortfall)
                - 'downside_variance': Variance of returns below mean
                - 'upside_variance': Variance of returns above mean
        """
        # Value at Risk: alpha-quantile of the distribution
        var = self.quantile(alpha)

        # Conditional VaR: expected value below VaR
        # Sample from distribution and compute conditional expectation
        samples = self.sample(n_samples=10000)  # (batch, n_features, n_samples)

        # CVaR = E[Y | Y <= VaR]
        var_expanded = tf.expand_dims(var, axis=-1)  # (batch, n_features, 1)
        mask = samples <= var_expanded  # (batch, n_features, n_samples)

        # Compute mean of samples below VaR
        cvar = tf.reduce_mean(tf.where(mask, samples, 0.0), axis=-1, keepdims=False) / (
            tf.reduce_mean(tf.cast(mask, tf.float32), axis=-1) + 1e-8
        )

        # Downside/upside variance
        mean_val = self.mean()
        mean_expanded = tf.expand_dims(mean_val, axis=-1)

        downside_mask = samples < mean_expanded
        upside_mask = samples >= mean_expanded

        downside_samples = tf.where(downside_mask, samples - mean_expanded, 0.0)
        upside_samples = tf.where(upside_mask, samples - mean_expanded, 0.0)

        downside_variance = tf.reduce_mean(tf.square(downside_samples), axis=-1)
        upside_variance = tf.reduce_mean(tf.square(upside_samples), axis=-1)

        return {
            "VaR": var,
            "CVaR": cvar,
            "downside_variance": downside_variance,
            "upside_variance": upside_variance,
            "downside_std": tf.sqrt(downside_variance),
            "upside_std": tf.sqrt(upside_variance),
        }

    def sortino_ratio(
        self, target_return: float = 0.0, annualization_factor: float = 1.0
    ) -> tf.Tensor:
        """
        Compute Sortino ratio (downside risk-adjusted return).

        Sortino = (E[R] - target) / sqrt(downside_variance)

        Args:
            target_return: Minimum acceptable return (default 0)
            annualization_factor: Factor to annualize returns (e.g., 252 for daily to
            annual)

        Returns:
            Sortino ratio, shape (batch, n_features)
        """
        mean_return = self.mean()
        risk_metrics = self.risk_metrics()
        downside_std = risk_metrics["downside_std"]

        sortino = (mean_return - target_return) / (downside_std + 1e-8)
        return sortino * np.sqrt(annualization_factor)

    def expected_shortfall_contribution(self, alpha: float = 0.05) -> tf.Tensor:
        """
        Compute contribution to expected shortfall (for portfolio analysis).

        Args:
            alpha: Significance level

        Returns:
            ES contribution, shape (batch, n_features)
        """
        risk_metrics = self.risk_metrics(alpha=alpha)
        return risk_metrics["CVaR"]

    def get_statistics(self) -> dict[str, tf.Tensor]:
        """
        Get comprehensive statistics for the distribution.

        Returns:
            Dictionary with keys: mean, std, variance, median, q05, q25, q75, q95
        """
        return {
            "mean": self.mean(),
            "std": self.std(),
            "variance": self.variance(),
            "median": self.quantile(0.5),
            "q05": self.quantile(0.05),
            "q10": self.quantile(0.10),
            "q25": self.quantile(0.25),
            "q75": self.quantile(0.75),
            "q90": self.quantile(0.90),
            "q95": self.quantile(0.95),
        }

    def to_dict(self) -> dict[str, Any]:
        """
        Convert distribution to dictionary (for serialization/reporting).

        Returns:
            Dictionary with numpy arrays
        """
        stats = self.get_statistics()
        risk = self.risk_metrics()

        result = {}
        for key, value in {**stats, **risk}.items():
            result[key] = value.numpy() if hasattr(value, "numpy") else value

        return result


class DistributionalModel(tf.keras.Model):
    """
    Base class for models with distributional outputs.

    Wraps a base feature extractor with a distributional head.
    """

    def __init__(
        self,
        base_model: tf.keras.Model,
        dist_head: tf.keras.layers.Layer,
        dist_type: str = "quantile",
        feature_names: list | None = None,
        name: str = "distributional_model",
    ):
        """
        Args:
            base_model: Feature extraction model (e.g., LSTM, CNN)
            dist_head: Distribution-specific output head
            dist_type: Type of distribution ('quantile', 'categorical', 'mdn',
            'evidential')
            feature_names: Names of predicted features
            name: Model name
        """
        super().__init__(name=name)
        self.base_model = base_model
        self.dist_head = dist_head
        self.dist_type = dist_type
        self.feature_names = feature_names or ["feature_0"]

    def call(self, inputs, training=False):
        """
        Forward pass.

        Args:
            inputs: Input tensor
            training: Training mode flag

        Returns:
            Distribution parameters (format depends on dist_type)
        """
        features = self.base_model(inputs, training=training)
        dist_params = self.dist_head(features, training=training)
        return dist_params

    @abstractmethod
    def predict_distribution(self, inputs) -> DistributionalOutput:
        """
        Predict distribution for inputs.

        Args:
            inputs: Input tensor

        Returns:
            DistributionalOutput object
        """
        pass

    def get_architecture_summary(self) -> dict[str, Any]:
        """
        Get detailed architecture information for model card.

        Returns:
            Dictionary with architecture details
        """
        # Count parameters
        total_params = self.count_params()
        trainable_params = sum([tf.size(w).numpy() for w in self.trainable_weights])
        non_trainable_params = total_params - trainable_params

        # Get layer information
        def extract_layer_info(model):
            layers = []
            for layer in model.layers:
                layer_info = {
                    "name": layer.name,
                    "type": layer.__class__.__name__,
                    "params": layer.count_params(),
                }

                # Add specific layer details
                if hasattr(layer, "units"):
                    layer_info["units"] = layer.units
                if hasattr(layer, "filters"):
                    layer_info["filters"] = layer.filters
                if hasattr(layer, "kernel_size"):
                    layer_info["kernel_size"] = layer.kernel_size
                if hasattr(layer, "activation"):
                    activation = layer.activation
                    if activation is not None:
                        layer_info["activation"] = (
                            activation.__name__
                            if hasattr(activation, "__name__")
                            else str(activation)
                        )

                layers.append(layer_info)
            return layers

        base_layers = extract_layer_info(self.base_model)
        head_layers = extract_layer_info(self.dist_head)

        return {
            "model_type": self.__class__.__name__,
            "distribution_type": self.dist_type,
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "non_trainable_parameters": int(non_trainable_params),
            "base_model": {
                "type": self.base_model.__class__.__name__,
                "layers": base_layers,
                "parameter_count": sum([layer["params"] for layer in base_layers]),
            },
            "distribution_head": {
                "type": self.dist_head.__class__.__name__,
                "layers": head_layers,
                "parameter_count": sum([layer["params"] for layer in head_layers]),
            },
            "feature_names": self.feature_names,
        }
