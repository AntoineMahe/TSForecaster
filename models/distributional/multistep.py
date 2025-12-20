"""
Multi-step prediction strategies for distributional forecasting.

Supports:
1. Independent: Predict each horizon independently
2. Autoregressive: Sample from t+1 to predict t+2, etc.
"""

import tensorflow as tf
import numpy as np
from typing import List, Tuple, Callable
from models.distributional.base import DistributionalOutput


class MultiStepPredictor:
    """
    Multi-step forecasting with distributional outputs.

    Supports two strategies:
    1. Independent: Each horizon predicted separately
    2. Autoregressive: Recursively sample and feed back predictions
    """

    def __init__(
        self,
        model,
        horizon: int,
        strategy: str = 'independent',
        n_samples: int = 100
    ):
        """
        Args:
            model: DistributionalModel instance
            horizon: Number of steps ahead to forecast
            strategy: 'independent' or 'autoregressive'
            n_samples: Number of samples for autoregressive strategy
        """
        self.model = model
        self.horizon = horizon
        self.strategy = strategy
        self.n_samples = n_samples

        if strategy not in ['independent', 'autoregressive']:
            raise ValueError(f"Unknown strategy: {strategy}. Must be 'independent' or 'autoregressive'")

    def predict(
        self,
        inputs: tf.Tensor,
        return_distributions: bool = False
    ) -> Tuple[tf.Tensor, ...]:
        """
        Multi-step prediction.

        Args:
            inputs: Input sequence, shape (batch, seq_len, n_features)
            return_distributions: If True, return DistributionalOutput objects

        Returns:
            If strategy == 'independent':
                - predictions: Mean predictions, shape (batch, horizon, n_features)
                - distributions: List of DistributionalOutput (if return_distributions=True)

            If strategy == 'autoregressive':
                - predictions: Mean predictions, shape (batch, n_samples, horizon, n_features)
                - samples: Full sample paths, shape (batch, n_samples, horizon, n_features)
                - distributions: List of DistributionalOutput (if return_distributions=True)
        """
        if self.strategy == 'independent':
            return self._predict_independent(inputs, return_distributions)
        else:  # autoregressive
            return self._predict_autoregressive(inputs, return_distributions)

    def _predict_independent(
        self,
        inputs: tf.Tensor,
        return_distributions: bool
    ) -> Tuple:
        """
        Independent multi-step prediction.

        Each horizon is predicted separately using the same input.
        This is faster but doesn't capture temporal dependencies between steps.
        """
        batch_size = tf.shape(inputs)[0]
        n_features = inputs.shape[-1]

        predictions = []
        distributions = [] if return_distributions else None

        for h in range(self.horizon):
            # Predict distribution for this horizon
            # NOTE: Model should be trained with targets at different horizons
            # or we need to shift the input window
            dist_output = self.model.predict_distribution(inputs)

            # Get mean prediction
            pred_mean = dist_output.mean()  # (batch, n_features)
            predictions.append(pred_mean)

            if return_distributions:
                distributions.append(dist_output)

        # Stack predictions
        predictions = tf.stack(predictions, axis=1)  # (batch, horizon, n_features)

        if return_distributions:
            return predictions, distributions
        else:
            return predictions

    def _predict_autoregressive(
        self,
        inputs: tf.Tensor,
        return_distributions: bool
    ) -> Tuple:
        """
        Autoregressive multi-step prediction.

        Sample from p(y_{t+1} | x_t), then use sampled y_{t+1} to predict p(y_{t+2} | y_{t+1}, x_t), etc.

        This captures temporal dependencies but requires sampling and is slower.
        """
        batch_size = tf.shape(inputs)[0]
        seq_len = tf.shape(inputs)[1]
        n_features = inputs.shape[-1]

        # Store all sample paths
        all_samples = []  # Will be (n_samples, horizon) list
        distributions = [] if return_distributions else None

        for sample_idx in range(self.n_samples):
            sample_path = []  # Samples for this trajectory
            current_input = inputs  # (batch, seq_len, n_features)

            for h in range(self.horizon):
                # Predict distribution
                dist_output = self.model.predict_distribution(current_input)

                # Sample from distribution
                sampled = dist_output.sample(n_samples=1)  # (batch, n_features, 1)
                sampled = tf.squeeze(sampled, axis=-1)  # (batch, n_features)

                sample_path.append(sampled)

                # Store distribution (only for first sample to save memory)
                if return_distributions and sample_idx == 0:
                    distributions.append(dist_output)

                # Update input: shift window and append sampled value
                # Remove first time step, append sampled value
                current_input = tf.concat([
                    current_input[:, 1:, :],  # (batch, seq_len-1, n_features)
                    tf.expand_dims(sampled, axis=1)  # (batch, 1, n_features)
                ], axis=1)  # (batch, seq_len, n_features)

            # Stack this sample path
            sample_path = tf.stack(sample_path, axis=1)  # (batch, horizon, n_features)
            all_samples.append(sample_path)

        # Stack all samples
        all_samples = tf.stack(all_samples, axis=1)  # (batch, n_samples, horizon, n_features)

        # Compute mean across samples
        predictions = tf.reduce_mean(all_samples, axis=1)  # (batch, horizon, n_features)

        if return_distributions:
            return predictions, all_samples, distributions
        else:
            return predictions, all_samples


class MultiStepDistributionalOutput(DistributionalOutput):
    """
    Distributional output for multi-step forecasts.

    Aggregates distributions across multiple horizons.
    """

    def __init__(
        self,
        samples: tf.Tensor,
        horizon: int,
        feature_names: List[str] = None
    ):
        """
        Args:
            samples: Sample paths, shape (batch, n_samples, horizon, n_features)
            horizon: Forecast horizon
            feature_names: Feature names
        """
        super().__init__(feature_names=feature_names)

        self.samples_tensor = samples
        self.horizon = horizon
        self.n_samples = samples.shape[1]

    def mean(self) -> tf.Tensor:
        """Mean at each horizon, shape (batch, horizon, n_features)"""
        return tf.reduce_mean(self.samples_tensor, axis=1)

    def variance(self) -> tf.Tensor:
        """Variance at each horizon, shape (batch, horizon, n_features)"""
        return tf.math.reduce_variance(self.samples_tensor, axis=1)

    def std(self) -> tf.Tensor:
        """Std at each horizon, shape (batch, horizon, n_features)"""
        return tf.sqrt(self.variance())

    def sample(self, n_samples: int = None) -> tf.Tensor:
        """
        Return existing samples or resample.

        Args:
            n_samples: If None, return all existing samples. Otherwise, randomly select n_samples.

        Returns:
            shape (batch, n_samples, horizon, n_features)
        """
        if n_samples is None or n_samples >= self.n_samples:
            return self.samples_tensor
        else:
            # Randomly select n_samples
            indices = tf.random.uniform((n_samples,), 0, self.n_samples, dtype=tf.int32)
            return tf.gather(self.samples_tensor, indices, axis=1)

    def quantile(self, q: float | List[float]) -> tf.Tensor:
        """
        Empirical quantiles from samples.

        Args:
            q: Quantile level(s)

        Returns:
            If q is float: (batch, horizon, n_features)
            If q is list: (batch, horizon, n_features, len(q))
        """
        if isinstance(q, (int, float)):
            q = [q]
            squeeze = True
        else:
            squeeze = False

        # Compute empirical quantiles
        # tf.nn.quantile requires sorted input along the quantile dimension (axis=1)
        samples_sorted = tf.sort(self.samples_tensor, axis=1)  # (batch, n_samples, horizon, n_features)

        # Compute quantile indices
        q_array = np.array(q)
        indices = q_array * (self.n_samples - 1)

        quantiles = []
        for idx in indices:
            # Linear interpolation between floor and ceil
            idx_lower = int(np.floor(idx))
            idx_upper = int(np.ceil(idx))
            weight = idx - idx_lower

            if idx_lower == idx_upper:
                q_value = samples_sorted[:, idx_lower, :, :]
            else:
                q_value = (1 - weight) * samples_sorted[:, idx_lower, :, :] + \
                         weight * samples_sorted[:, idx_upper, :, :]

            quantiles.append(q_value)

        result = tf.stack(quantiles, axis=-1)  # (batch, horizon, n_features, len(q))

        if squeeze:
            result = tf.squeeze(result, axis=-1)  # (batch, horizon, n_features)

        return result

    def pdf(self, y: tf.Tensor) -> tf.Tensor:
        """
        Empirical PDF using kernel density estimation.

        Args:
            y: shape (batch, horizon, n_features)

        Returns:
            shape (batch, horizon, n_features)
        """
        # Simple histogram-based density
        # For each (batch, horizon, feature), compute density at y

        # This is a placeholder - proper KDE would be better
        # For now, return uniform probability
        batch_size = tf.shape(y)[0]
        return tf.ones_like(y) / tf.cast(self.n_samples, tf.float32)

    def cdf(self, y: tf.Tensor) -> tf.Tensor:
        """
        Empirical CDF from samples.

        Args:
            y: shape (batch, horizon, n_features)

        Returns:
            shape (batch, horizon, n_features)
        """
        # Count fraction of samples <= y
        y_expanded = tf.expand_dims(y, axis=1)  # (batch, 1, horizon, n_features)
        samples = self.samples_tensor  # (batch, n_samples, horizon, n_features)

        indicator = tf.cast(samples <= y_expanded, tf.float32)
        cdf = tf.reduce_mean(indicator, axis=1)  # (batch, horizon, n_features)

        return cdf

    def horizon_statistics(self) -> List[dict]:
        """
        Get statistics for each forecast horizon.

        Returns:
            List of dicts, one per horizon, each containing mean, std, quantiles, etc.
        """
        stats = []

        for h in range(self.horizon):
            h_samples = self.samples_tensor[:, :, h, :]  # (batch, n_samples, n_features)

            h_stats = {
                'horizon': h + 1,
                'mean': tf.reduce_mean(h_samples, axis=1).numpy(),
                'std': tf.math.reduce_std(h_samples, axis=1).numpy(),
                'median': tfp.stats.percentile(h_samples, 50.0, axis=1).numpy() if 'tfp' in dir() else None,
                'q05': tfp.stats.percentile(h_samples, 5.0, axis=1).numpy() if 'tfp' in dir() else None,
                'q95': tfp.stats.percentile(h_samples, 95.0, axis=1).numpy() if 'tfp' in dir() else None,
            }

            stats.append(h_stats)

        return stats


def compute_horizon_performance(
    y_true: tf.Tensor,
    predictions: tf.Tensor,
    metrics: List[str] = None
) -> dict:
    """
    Compute performance metrics at each forecast horizon.

    Args:
        y_true: True values, shape (batch, horizon, n_features)
        predictions: Predicted values (mean), shape (batch, horizon, n_features)
        metrics: List of metric names ['mae', 'rmse', 'mape']

    Returns:
        Dictionary with keys:
            - 'mae_per_horizon': (horizon,) array
            - 'rmse_per_horizon': (horizon,) array
            - etc.
    """
    if metrics is None:
        metrics = ['mae', 'rmse']

    horizon = y_true.shape[1]
    n_features = y_true.shape[2]

    results = {}

    for metric_name in metrics:
        per_horizon = []

        for h in range(horizon):
            y_h = y_true[:, h, :]  # (batch, n_features)
            pred_h = predictions[:, h, :]  # (batch, n_features)

            if metric_name == 'mae':
                error = tf.reduce_mean(tf.abs(y_h - pred_h))
            elif metric_name == 'rmse':
                error = tf.sqrt(tf.reduce_mean(tf.square(y_h - pred_h)))
            elif metric_name == 'mape':
                error = tf.reduce_mean(tf.abs((y_h - pred_h) / (y_h + 1e-8))) * 100
            else:
                raise ValueError(f"Unknown metric: {metric_name}")

            per_horizon.append(error.numpy())

        results[f'{metric_name}_per_horizon'] = np.array(per_horizon)

    return results
