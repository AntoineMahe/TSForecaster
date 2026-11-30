#!/usr/bin/env python3
"""
Distributional Forecasting Metrics

Implements proper scoring rules and calibration metrics for distributional models:
- CRPS (Continuous Ranked Probability Score)
- Interval Score
- Calibration Error
- Sharpness
"""

import numpy as np
import tensorflow as tf


def compute_crps(
    y_true: np.ndarray, quantile_predictions: np.ndarray, quantile_levels: list[float]
) -> float:
    """
    Compute Continuous Ranked Probability Score (CRPS).

    CRPS is a proper scoring rule that evaluates the entire predicted distribution
    against the observed value. Lower is better.

    For quantile-based predictions, we use the trapezoidal rule to approximate:
    CRPS = ∫₀¹ (F(x) - 1{y ≤ x})² dx

    Args:
        y_true: Ground truth values, shape (n_samples, n_features)
        quantile_predictions: Predicted quantiles, shape (n_samples, n_features,
        n_quantiles)
        quantile_levels: List of quantile levels (e.g., [0.1, 0.25, 0.5, 0.75, 0.9])

    Returns:
        Average CRPS across all samples and features
    """
    n_samples, n_features, n_quantiles = quantile_predictions.shape

    # Ensure quantile levels are sorted
    sorted_indices = np.argsort(quantile_levels)
    quantile_levels = np.array(quantile_levels)[sorted_indices]
    quantile_predictions = quantile_predictions[:, :, sorted_indices]

    crps_values = []

    for i in range(n_samples):
        for j in range(n_features):
            y = y_true[i, j]
            quantiles = quantile_predictions[i, j, :]

            # Compute CRPS using trapezoidal rule
            # CRPS = ∫ (F(x) - H(x - y))² dx
            # where H is the Heaviside function

            # Create extended grid including y
            grid_points = np.concatenate([quantiles, [y]])
            grid_points = np.unique(np.sort(grid_points))

            crps = 0.0
            for k in range(len(grid_points) - 1):
                x1 = grid_points[k]
                x2 = grid_points[k + 1]

                # CDF value at x1
                F_x1 = (
                    np.sum(quantile_levels[quantiles <= x1]) / len(quantile_levels)
                    if np.any(quantiles <= x1)
                    else 0
                )
                # CDF value at x2
                F_x2 = (
                    np.sum(quantile_levels[quantiles <= x2]) / len(quantile_levels)
                    if np.any(quantiles <= x2)
                    else 0
                )

                # Heaviside at x1 and x2
                H_x1 = 1.0 if y <= x1 else 0.0
                H_x2 = 1.0 if y <= x2 else 0.0

                # Trapezoidal rule
                crps += 0.5 * (x2 - x1) * ((F_x1 - H_x1) ** 2 + (F_x2 - H_x2) ** 2)

            crps_values.append(crps)

    return float(np.mean(crps_values))


def compute_interval_score(
    y_true: np.ndarray,
    quantile_predictions: np.ndarray,
    quantile_levels: list[float],
    alpha: float = 0.1,
) -> float:
    """
    Compute Interval Score for prediction intervals.

    The interval score is a proper scoring rule for interval forecasts:
    IS_α = (U - L) + (2/α)*(L - y)*1{y < L} + (2/α)*(y - U)*1{y > U}

    where [L, U] is the (1-α) prediction interval.

    Args:
        y_true: Ground truth values, shape (n_samples, n_features)
        quantile_predictions: Predicted quantiles, shape (n_samples, n_features,
        n_quantiles)
        quantile_levels: List of quantile levels
        alpha: Miscoverage rate (default: 0.1 for 90% interval)

    Returns:
        Average interval score
    """
    # Find quantiles closest to alpha/2 and 1-alpha/2
    lower_q = alpha / 2
    upper_q = 1 - alpha / 2

    lower_idx = np.argmin(np.abs(np.array(quantile_levels) - lower_q))
    upper_idx = np.argmin(np.abs(np.array(quantile_levels) - upper_q))

    lower_pred = quantile_predictions[:, :, lower_idx]
    upper_pred = quantile_predictions[:, :, upper_idx]

    # Compute interval score
    width = upper_pred - lower_pred
    lower_penalty = (2 / alpha) * np.maximum(0, lower_pred - y_true)
    upper_penalty = (2 / alpha) * np.maximum(0, y_true - upper_pred)

    interval_scores = width + lower_penalty + upper_penalty

    return float(np.mean(interval_scores))


def compute_calibration_error(
    y_true: np.ndarray,
    quantile_predictions: np.ndarray,
    quantile_levels: list[float],
    confidence_levels: list[float] | None = None,
) -> dict[str, float]:
    """
    Compute calibration error for prediction intervals.

    A well-calibrated model should have empirical coverage matching
    the nominal coverage. For example, a 90% interval should contain
    the true value approximately 90% of the time.

    Args:
        y_true: Ground truth values, shape (n_samples, n_features)
        quantile_predictions: Predicted quantiles, shape (n_samples, n_features,
        n_quantiles)
        quantile_levels: List of quantile levels
        confidence_levels: List of confidence levels to evaluate (default: [0.5, 0.8,
        0.9])

    Returns:
        Dictionary with calibration errors for each confidence level
    """
    if confidence_levels is None:
        confidence_levels = [0.5, 0.8, 0.9]

    calibration_errors = {}
    n_samples, n_features = y_true.shape

    for conf_level in confidence_levels:
        # Find quantiles for this confidence level
        lower_q = (1 - conf_level) / 2
        upper_q = 1 - lower_q

        lower_idx = np.argmin(np.abs(np.array(quantile_levels) - lower_q))
        upper_idx = np.argmin(np.abs(np.array(quantile_levels) - upper_q))

        lower_pred = quantile_predictions[:, :, lower_idx]
        upper_pred = quantile_predictions[:, :, upper_idx]

        # Compute empirical coverage
        in_interval = (y_true >= lower_pred) & (y_true <= upper_pred)
        empirical_coverage = np.mean(in_interval)

        # Calibration error = |expected - observed|
        calibration_error = abs(conf_level - empirical_coverage)

        calibration_errors[f"calibration_error_{int(conf_level * 100)}"] = float(
            calibration_error
        )
        calibration_errors[f"coverage_{int(conf_level * 100)}"] = float(
            empirical_coverage
        )

    # Overall calibration error (average across all levels)
    avg_error = np.mean([v for k, v in calibration_errors.items() if "error" in k])
    calibration_errors["avg_calibration_error"] = float(avg_error)

    return calibration_errors


def compute_sharpness(
    quantile_predictions: np.ndarray,
    quantile_levels: list[float],
    confidence_level: float = 0.9,
) -> float:
    """
    Compute sharpness of prediction intervals.

    Sharpness measures the average width of prediction intervals.
    Lower is better (tighter intervals), but this should be balanced
    with calibration (wider intervals are easier to calibrate).

    Args:
        quantile_predictions: Predicted quantiles, shape (n_samples, n_features,
        n_quantiles)
        quantile_levels: List of quantile levels
        confidence_level: Confidence level to evaluate (default: 0.9)

    Returns:
        Average interval width
    """
    # Find quantiles for this confidence level
    lower_q = (1 - confidence_level) / 2
    upper_q = 1 - lower_q

    lower_idx = np.argmin(np.abs(np.array(quantile_levels) - lower_q))
    upper_idx = np.argmin(np.abs(np.array(quantile_levels) - upper_q))

    lower_pred = quantile_predictions[:, :, lower_idx]
    upper_pred = quantile_predictions[:, :, upper_idx]

    # Compute average width
    widths = upper_pred - lower_pred
    sharpness = np.mean(widths)

    return float(sharpness)


def compute_quantile_score(
    y_true: np.ndarray, quantile_predictions: np.ndarray, quantile_levels: list[float]
) -> float:
    """
    Compute average quantile score (pinball loss).

    This is the same as the training loss, useful for evaluation.

    Args:
        y_true: Ground truth values, shape (n_samples, n_features)
        quantile_predictions: Predicted quantiles, shape (n_samples, n_features,
        n_quantiles)
        quantile_levels: List of quantile levels

    Returns:
        Average quantile score
    """
    n_samples, n_features, n_quantiles = quantile_predictions.shape

    total_loss = 0.0
    for q_idx, tau in enumerate(quantile_levels):
        q_pred = quantile_predictions[:, :, q_idx]
        errors = y_true - q_pred

        # Pinball loss
        loss = np.where(errors >= 0, tau * errors, (tau - 1) * errors)
        total_loss += np.mean(loss)

    return float(total_loss / n_quantiles)


def compute_all_distributional_metrics(
    y_true: np.ndarray, quantile_predictions: np.ndarray, quantile_levels: list[float]
) -> dict[str, float]:
    """
    Compute all distributional metrics.

    Args:
        y_true: Ground truth values, shape (n_samples, n_features)
        quantile_predictions: Predicted quantiles, shape (n_samples, n_features,
        n_quantiles)
        quantile_levels: List of quantile levels

    Returns:
        Dictionary with all metrics
    """
    metrics = {}

    # CRPS
    metrics["crps"] = compute_crps(y_true, quantile_predictions, quantile_levels)

    # Interval scores for different confidence levels
    for alpha in [0.1, 0.2, 0.5]:
        conf = int((1 - alpha) * 100)
        metrics[f"interval_score_{conf}"] = compute_interval_score(
            y_true, quantile_predictions, quantile_levels, alpha=alpha
        )

    # Calibration errors
    calibration = compute_calibration_error(
        y_true, quantile_predictions, quantile_levels
    )
    metrics.update(calibration)

    # Sharpness
    for conf in [0.5, 0.8, 0.9]:
        metrics[f"sharpness_{int(conf * 100)}"] = compute_sharpness(
            quantile_predictions, quantile_levels, confidence_level=conf
        )

    # Quantile score
    metrics["quantile_score"] = compute_quantile_score(
        y_true, quantile_predictions, quantile_levels
    )

    return metrics


def evaluate_distributional_model(
    model, dataset: tf.data.Dataset, quantile_levels: list[float]
) -> dict[str, float]:
    """
    Evaluate distributional model on a dataset.

    Args:
        model: Trained distributional model
        dataset: tf.data.Dataset with (X, y) batches
        quantile_levels: List of quantile levels the model predicts

    Returns:
        Dictionary with all distributional metrics
    """
    # Collect predictions
    all_actual = []
    all_predicted = []

    for x_batch, y_batch in dataset:
        pred_batch = model(x_batch, training=False)
        all_actual.append(y_batch.numpy())
        all_predicted.append(pred_batch.numpy())

    actual = np.concatenate(all_actual, axis=0)
    predicted = np.concatenate(all_predicted, axis=0)

    # Handle multi-step predictions (use first horizon for simplicity)
    if len(actual.shape) == 3:
        actual = actual[:, 0, :]  # (samples, features)
    if len(predicted.shape) == 4:
        predicted = predicted[:, 0, :, :]  # (samples, features, quantiles)

    # Compute metrics
    metrics = compute_all_distributional_metrics(actual, predicted, quantile_levels)

    return metrics
