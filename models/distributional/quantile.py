"""
Quantile regression for distributional forecasting.

Predicts multiple quantiles of the target distribution,
enabling non-parametric uncertainty quantification and risk metrics.
"""

import numpy as np
import tensorflow as tf

from models.distributional.base import DistributionalOutput


class QuantileHead(tf.keras.layers.Layer):
    """
    Output head for quantile regression.

    Predicts multiple quantiles with monotonicity enforcement.
    """

    def __init__(
        self,
        quantiles: list[float] = None,
        n_features: int = 1,
        hidden_units: int = None,
        enforce_monotonicity: bool = True,
        name: str = "quantile_head",
        **kwargs,
    ):
        """
        Args:
            quantiles: List of quantile levels in [0, 1] (default: [0.1, 0.25, 0.5,
            0.75, 0.9])
            n_features: Number of features to predict
            hidden_units: Optional hidden layer before quantile outputs
            enforce_monotonicity: If True, enforce q_τ1 <= q_τ2 if τ1 <= τ2
            name: Layer name
        """
        super().__init__(name=name, **kwargs)

        if quantiles is None:
            quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

        # Sort quantiles to ensure monotonicity
        self.quantiles = sorted(quantiles)
        self.n_quantiles = len(self.quantiles)
        self.n_features = n_features
        self.enforce_monotonicity = enforce_monotonicity
        self.hidden_units = hidden_units

        # Optional hidden layer
        if hidden_units is not None:
            self.hidden = tf.keras.layers.Dense(
                hidden_units, activation="relu", name="quantile_hidden"
            )
        else:
            self.hidden = None

        # Output layer
        self.dense = tf.keras.layers.Dense(
            n_features * self.n_quantiles, name="quantile_output"
        )

    def call(self, inputs, training=False):
        """
        Forward pass.

        Args:
            inputs: Input tensor, shape (batch, features)
            training: Training mode flag

        Returns:
            Quantile predictions, shape (batch, n_features, n_quantiles)
        """
        x = inputs

        if self.hidden is not None:
            x = self.hidden(x, training=training)

        # Get raw outputs
        outputs = self.dense(x, training=training)

        # Reshape to (batch, n_features, n_quantiles)
        outputs = tf.reshape(outputs, (-1, self.n_features, self.n_quantiles))

        if self.enforce_monotonicity:
            # Enforce monotonicity: each quantile is the sum of positive increments
            # This ensures q_τ1 <= q_τ2 if τ1 <= τ2
            #
            # Method: q_i = q_0 + Σ_{j=1}^{i} softplus(Δq_j)
            # where q_0 is the first quantile (unconstrained)

            # First quantile is unconstrained
            q0 = outputs[:, :, 0:1]  # (batch, n_features, 1)

            # Remaining outputs are increments (must be non-negative)
            if self.n_quantiles > 1:
                increments = outputs[:, :, 1:]  # (batch, n_features, n_quantiles-1)
                increments = tf.nn.softplus(increments)  # Ensure non-negative

                # Cumulative sum to get monotonically increasing quantiles
                cumulative_increments = tf.cumsum(increments, axis=-1)
                quantiles = tf.concat([q0, q0 + cumulative_increments], axis=-1)
            else:
                quantiles = q0

            return quantiles
        else:
            return outputs

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "quantiles": self.quantiles,
                "n_features": self.n_features,
                "hidden_units": self.hidden_units,
                "enforce_monotonicity": self.enforce_monotonicity,
            }
        )
        return config


class QuantileDistOutput(DistributionalOutput):
    """
    Distributional output based on quantile predictions.

    Uses interpolation to construct CDF/PDF from quantile predictions.
    """

    def __init__(
        self,
        quantile_values: tf.Tensor,
        quantile_levels: np.ndarray,
        feature_names: list[str] = None,
    ):
        """
        Args:
            quantile_values: Predicted quantile values, shape (batch, n_features,
            n_quantiles)
            quantile_levels: Quantile levels (e.g., [0.1, 0.25, 0.5, 0.75, 0.9])
            feature_names: Names of predicted features
        """
        super().__init__(feature_names=feature_names)

        self.quantile_values = quantile_values
        self.quantile_levels = np.array(quantile_levels)
        self.n_quantiles = len(quantile_levels)

        # Ensure quantile_levels are sorted
        if not np.all(self.quantile_levels[:-1] <= self.quantile_levels[1:]):
            raise ValueError("quantile_levels must be sorted in ascending order")

    def mean(self) -> tf.Tensor:
        """
        Approximate mean using trapezoidal integration of quantiles.

        E[X] ≈ ∫ Q(u) du where Q is the quantile function
        """
        # Trapezoidal rule: ∫ f(x)dx ≈ Σ (f(x_i) + f(x_{i+1})) * Δx / 2
        q_values = self.quantile_values  # (batch, n_features, n_quantiles)
        q_levels = self.quantile_levels  # (n_quantiles,)

        # Compute trapezoid areas
        dq = q_levels[1:] - q_levels[:-1]  # (n_quantiles-1,)
        avg_values = (
            q_values[:, :, :-1] + q_values[:, :, 1:]
        ) / 2  # (batch, n_features, n_quantiles-1)

        # Weighted sum
        dq_tensor = tf.constant(dq, dtype=tf.float32)
        mean = tf.reduce_sum(avg_values * dq_tensor, axis=-1)  # (batch, n_features)

        return mean

    def variance(self) -> tf.Tensor:
        """
        Approximate variance using numerical integration.

        Var[X] = E[X²] - E[X]²
        """
        q_values = self.quantile_values
        q_levels = self.quantile_levels

        # E[X²] using trapezoidal rule
        dq = q_levels[1:] - q_levels[:-1]
        avg_squared = (
            tf.square(q_values[:, :, :-1]) + tf.square(q_values[:, :, 1:])
        ) / 2

        dq_tensor = tf.constant(dq, dtype=tf.float32)
        e_x_squared = tf.reduce_sum(avg_squared * dq_tensor, axis=-1)

        # Var[X] = E[X²] - E[X]²
        mean = self.mean()
        variance = e_x_squared - tf.square(mean)

        # Ensure non-negative (numerical errors might make it slightly negative)
        variance = tf.maximum(variance, 0.0)

        return variance

    def std(self) -> tf.Tensor:
        """Standard deviation."""
        return tf.sqrt(self.variance())

    def sample(self, n_samples: int = 1000) -> tf.Tensor:
        """
        Draw samples by inverse transform sampling.

        Sample u ~ Uniform(0,1), then X = Q(u) where Q is quantile function.
        """
        batch_size = tf.shape(self.quantile_values)[0]
        n_features = self.quantile_values.shape[1]

        # Sample uniform random variables
        u = tf.random.uniform(
            (batch_size, n_features, n_samples), 0, 1
        )  # (batch, n_features, n_samples)

        # Interpolate quantile function Q(u)
        # For each batch/feature, interpolate between known quantiles
        samples = self._inverse_cdf_interpolate(u)

        return samples

    def quantile(self, q: float | list[float]) -> tf.Tensor:
        """
        Compute quantile(s) by linear interpolation.

        Args:
            q: Quantile level(s) in [0, 1]

        Returns:
            If q is float: Tensor of shape (batch, n_features)
            If q is list: Tensor of shape (batch, n_features, len(q))
        """
        if isinstance(q, (int, float)):
            q = [q]
            squeeze = True
        else:
            squeeze = False

        q = np.array(q)

        # Get batch and feature dimensions
        batch_size = tf.shape(self.quantile_values)[0]
        n_features = self.quantile_values.shape[1]
        n_points = len(q)

        # Create tensor with shape (batch, n_features, n_points) by broadcasting
        q_tensor = tf.constant(q, dtype=tf.float32)  # (n_points,)
        q_tensor = tf.reshape(q_tensor, (1, 1, n_points))  # (1, 1, n_points)
        q_tensor = tf.tile(
            q_tensor, [batch_size, n_features, 1]
        )  # (batch, n_features, n_points)

        # Interpolate
        result = self._inverse_cdf_interpolate(
            q_tensor
        )  # (batch, n_features, n_points)

        if squeeze:
            result = tf.squeeze(result, axis=-1)  # (batch, n_features)

        return result

    def _inverse_cdf_interpolate(self, u: tf.Tensor) -> tf.Tensor:
        """
        Interpolate inverse CDF (quantile function) at values u.

        Args:
            u: Values in [0, 1], shape (batch, n_features, n_points)

        Returns:
            Interpolated quantile values, shape (batch, n_features, n_points)
        """
        # Use tf.searchsorted + linear interpolation
        # Find indices where u would be inserted in quantile_levels

        q_levels = tf.constant(self.quantile_levels, dtype=tf.float32)  # (n_quantiles,)
        q_values = self.quantile_values  # (batch, n_features, n_quantiles)

        batch_size = tf.shape(q_values)[0]
        n_features = q_values.shape[1]
        n_points = tf.shape(u)[-1]

        # For each (batch, feature, point), find where it falls in q_levels
        # Flatten to (batch * n_features * n_points,)
        u_flat = tf.reshape(u, [-1])  # (batch * n_features * n_points,)

        # searchsorted: sorted_sequence must be 1D, values can be any shape
        # q_levels: (n_quantiles,), u_flat: (batch * n_features * n_points,)
        indices_flat = tf.searchsorted(
            q_levels, u_flat, side="right"
        )  # (batch * n_features * n_points,)

        # Clip to valid range [1, n_quantiles-1]
        indices_flat = tf.clip_by_value(indices_flat, 1, self.n_quantiles - 1)

        # Reshape back to (batch, n_features, n_points)
        indices = tf.reshape(indices_flat, (batch_size, n_features, n_points))

        # Get lower and upper indices
        indices_lower = indices - 1  # (batch, n_features, n_points)
        indices_upper = indices  # (batch, n_features, n_points)

        # Gather quantile levels for lower and upper bounds
        q_levels_lower = tf.gather(
            q_levels, indices_lower
        )  # (batch, n_features, n_points)
        q_levels_upper = tf.gather(
            q_levels, indices_upper
        )  # (batch, n_features, n_points)

        # Gather quantile values
        # We need to gather from q_values (batch, n_features, n_quantiles)
        # using indices (batch, n_features, n_points)

        # Use tf.gather_nd for multi-dimensional gathering
        # Create indices for gather_nd: (batch, n_features, n_points, 3)
        # where the last dimension is [batch_idx, feature_idx, quantile_idx]

        batch_indices = tf.range(batch_size)[:, None, None]  # (batch, 1, 1)
        batch_indices = tf.tile(
            batch_indices, [1, n_features, n_points]
        )  # (batch, n_features, n_points)

        feature_indices = tf.range(n_features)[None, :, None]  # (1, n_features, 1)
        feature_indices = tf.tile(
            feature_indices, [batch_size, 1, n_points]
        )  # (batch, n_features, n_points)

        # Stack to create gather indices
        gather_indices_lower = tf.stack(
            [batch_indices, feature_indices, indices_lower], axis=-1
        )  # (batch, n_features, n_points, 3)
        gather_indices_upper = tf.stack(
            [batch_indices, feature_indices, indices_upper], axis=-1
        )  # (batch, n_features, n_points, 3)

        q_values_lower = tf.gather_nd(
            q_values, gather_indices_lower
        )  # (batch, n_features, n_points)
        q_values_upper = tf.gather_nd(
            q_values, gather_indices_upper
        )  # (batch, n_features, n_points)

        # Linear interpolation
        # Q(u) = Q_lower + (u - q_lower) / (q_upper - q_lower) * (Q_upper - Q_lower)
        denom = q_levels_upper - q_levels_lower + 1e-8
        weight = (u - q_levels_lower) / denom
        interpolated = q_values_lower + weight * (q_values_upper - q_values_lower)

        return interpolated

    def pdf(self, y: tf.Tensor) -> tf.Tensor:
        """
        Approximate PDF by numerical differentiation of CDF.

        PDF(y) ≈ dF(y)/dy

        Args:
            y: Values to evaluate, shape (batch, n_features) or (batch, n_features,
            n_points)

        Returns:
            PDF values, same shape as y
        """
        # Use numerical differentiation with small epsilon
        eps = 0.001

        # Compute CDF at y and y+eps
        cdf_y = self.cdf(y)
        cdf_y_eps = self.cdf(y + eps)

        # PDF ≈ (F(y+eps) - F(y)) / eps
        pdf = (cdf_y_eps - cdf_y) / eps

        return pdf

    def cdf(self, y: tf.Tensor) -> tf.Tensor:
        """
        Compute CDF by linear interpolation of quantiles.

        Given quantiles Q(p) at levels p, find F(y) = p such that Q(p) = y.

        Args:
            y: Values to evaluate, shape (batch, n_features) or (batch, n_features,
            n_points)

        Returns:
            CDF values in [0, 1], same shape as y

        Note:
            For ``y`` outside the predicted quantile envelope (i.e. below
            the smallest predicted quantile or above the largest), the
            interpolated value is clipped to ``[0, 1]``. The numerical
            derivative used by ``log_prob``/``pdf`` is therefore ~0 outside
            the envelope. Treat the predicted distribution as informative
            only within ``[Q(min_level), Q(max_level)]``.
        """
        # CDF is the inverse of the quantile function
        # F(y) = p such that Q(p) = y
        # Use searchsorted + interpolation

        q_values = self.quantile_values  # (batch, n_features, n_quantiles)
        q_levels = tf.constant(self.quantile_levels, dtype=tf.float32)

        # Handle different input shapes
        original_shape = tf.shape(y)
        if len(y.shape) == 2:
            y = tf.expand_dims(y, axis=-1)  # (batch, n_features, 1)

        batch_size = tf.shape(y)[0]
        n_features = y.shape[1]
        n_points = tf.shape(y)[-1]

        # For each y, find where it falls in q_values
        # Use searchsorted: find idx such that q_values[idx-1] <= y < q_values[idx]

        # Reshape for batch processing
        y_flat = tf.reshape(y, (batch_size * n_features, n_points))
        q_values_flat = tf.reshape(
            q_values, (batch_size * n_features, self.n_quantiles)
        )

        # Find indices
        indices = tf.searchsorted(
            q_values_flat, y_flat, side="right"
        )  # (batch*n_features, n_points)
        indices = tf.clip_by_value(indices, 1, self.n_quantiles - 1)

        indices_lower = indices - 1
        indices_upper = indices

        # Gather quantile values and levels
        q_values_lower = tf.gather(q_values_flat, indices_lower, batch_dims=1)
        q_values_upper = tf.gather(q_values_flat, indices_upper, batch_dims=1)

        q_levels_lower = tf.gather(q_levels, indices_lower)
        q_levels_upper = tf.gather(q_levels, indices_upper)

        # Linear interpolation for CDF
        # F(y) = p_lower + (y - Q_lower) / (Q_upper - Q_lower) * (p_upper - p_lower)
        denom = q_values_upper - q_values_lower + 1e-8
        weight = (y_flat - q_values_lower) / denom
        cdf_flat = q_levels_lower + weight * (q_levels_upper - q_levels_lower)

        # Clip to [0, 1]
        cdf_flat = tf.clip_by_value(cdf_flat, 0.0, 1.0)

        # Reshape back
        cdf = tf.reshape(cdf_flat, (batch_size, n_features, n_points))

        # Match original shape
        if len(original_shape) == 2:
            cdf = tf.squeeze(cdf, axis=-1)

        return cdf


def quantile_loss(y_true, quantile_preds, quantile_levels, crossing_penalty_weight=0.1):
    """
    Quantile loss (pinball loss) for quantile regression with optional crossing penalty.

    L_τ(y, q) = (τ - 1) * (y - q)  if y < q
                τ * (y - q)         if y >= q

    Optionally adds a penalty term to prevent quantile crossing:
    L_crossing = mean(max(0, q[i] - q[i+1])) where i < i+1

    This ensures quantiles are properly ordered: q_0.1 < q_0.25 < q_0.5 < ...

    Args:
        y_true: True values, shape (batch, n_features)
        quantile_preds: Predicted quantiles, shape (batch, n_features, n_quantiles)
        quantile_levels: Quantile levels, shape (n_quantiles,)
        crossing_penalty_weight: Weight for crossing penalty (default: 0.1)
                                Set to 0 to disable crossing penalty.
                                Note: this term is identically zero when the
                                upstream quantile head enforces monotonicity
                                (the default ``QuantileHead(enforce_monotonicity=True)``
                                produces a strictly non-decreasing sequence by
                                construction). Tune this only when the head's
                                monotonicity is disabled.

    Returns:
        Loss tensor, shape (batch,)
    """
    # Ensure consistent dtypes (cast to float32)
    y_true = tf.cast(y_true, tf.float32)
    quantile_preds = tf.cast(quantile_preds, tf.float32)

    # Expand y_true to match quantile dimension
    y_true = tf.expand_dims(y_true, axis=-1)  # (batch, n_features, 1)

    # Compute errors
    errors = y_true - quantile_preds  # (batch, n_features, n_quantiles)

    # Quantile levels as tensor
    tau = tf.constant(quantile_levels, dtype=tf.float32)  # (n_quantiles,)

    # Pinball loss
    pinball_loss = tf.where(errors >= 0, tau * errors, (tau - 1) * errors)

    # Average over features and quantiles
    pinball_loss = tf.reduce_mean(pinball_loss, axis=[1, 2])  # (batch,)

    # Add crossing penalty if enabled (only for 2+ quantiles)
    if crossing_penalty_weight > 0 and len(quantile_levels) > 1:
        # Compute differences between consecutive quantiles
        # quantile_preds[:, :, 1:] - quantile_preds[:, :, :-1] should be >= 0
        quantile_diffs = quantile_preds[:, :, 1:] - quantile_preds[:, :, :-1]

        # Penalty for any negative differences (crossings)
        crossing_violations = tf.maximum(
            0.0, -quantile_diffs
        )  # (batch, features, n_quantiles-1)

        # Average crossing penalty per sample
        crossing_penalty = tf.reduce_mean(crossing_violations, axis=[1, 2])  # (batch,)

        # Combine losses
        total_loss = pinball_loss + crossing_penalty_weight * crossing_penalty
    else:
        total_loss = pinball_loss

    return total_loss


def quantile_score(y_true, quantile_preds, quantile_levels):
    """
    Compute quantile score (lower is better).

    This is the same as quantile loss but averaged over the batch.

    Args:
        y_true: True values, shape (batch, n_features)
        quantile_preds: Predicted quantiles, shape (batch, n_features, n_quantiles)
        quantile_levels: Quantile levels

    Returns:
        Scalar score
    """
    loss = quantile_loss(y_true, quantile_preds, quantile_levels)
    return tf.reduce_mean(loss)


def continuous_ranked_probability_score(y_true, dist_output: QuantileDistOutput):
    """
    Continuous Ranked Probability Score (CRPS) for distributional forecasts.

    CRPS(F, y) = ∫ (F(x) - 1{x >= y})² dx     (definition, units of y)

    Equivalent identity (Gneiting & Raftery, 2007) used here for a
    quantile-based estimator:

        CRPS(F, y) = 2 ∫_0^1 pinball(y, F⁻¹(τ), τ) dτ

    where pinball(y, q, τ) = max(τ·(y - q), (τ - 1)·(y - q)). For a
    discrete set of predicted quantiles {(τ_i, q_i)} the integral is
    approximated by the trapezoid rule over τ. Units are those of ``y``,
    making CRPS comparable to MAE.

    Lower is better. CRPS is a proper scoring rule.

    Args:
        y_true: True values, shape (batch, n_features)
        dist_output: QuantileDistOutput object

    Returns:
        CRPS score per sample, shape (batch, n_features)
    """
    q_values = dist_output.quantile_values  # (batch, n_features, n_quantiles)
    q_levels_np = np.asarray(dist_output.quantile_levels, dtype=np.float32)
    q_levels = tf.constant(q_levels_np)  # (n_quantiles,)

    y_true = tf.cast(y_true, tf.float32)
    y_expanded = tf.expand_dims(y_true, axis=-1)  # (batch, n_features, 1)

    errors = y_expanded - q_values  # (batch, n_features, n_quantiles)
    pinball = tf.where(
        errors >= 0, q_levels * errors, (q_levels - 1.0) * errors
    )  # (batch, n_features, n_quantiles)

    # Trapezoid rule over τ ∈ [τ_0, τ_n-1]:
    #   ∫_{τ_0}^{τ_n-1} f(τ) dτ ≈ Σ ((f_i + f_{i+1}) / 2) · (τ_{i+1} - τ_i)
    dq = tf.constant(q_levels_np[1:] - q_levels_np[:-1])  # (n_quantiles-1,)
    avg_pinball = (pinball[:, :, :-1] + pinball[:, :, 1:]) / 2.0
    integral = tf.reduce_sum(avg_pinball * dq, axis=-1)  # (batch, n_features)

    # Factor of 2 from the Gneiting–Raftery identity.
    crps = 2.0 * integral

    return crps
