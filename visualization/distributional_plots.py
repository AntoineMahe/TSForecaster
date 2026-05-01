#!/usr/bin/env python3
"""
Visualization tools for distributional forecasting.

Provides fan charts, calibration plots, and other distributional visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Union
import logging

logger = logging.getLogger(__name__)


def plot_fan_chart(
    actual: np.ndarray,
    quantile_predictions: np.ndarray,
    quantile_levels: List[float],
    time_index: Optional[np.ndarray] = None,
    feature_names: Optional[List[str]] = None,
    confidence_levels: Optional[List[float]] = None,
    title: str = "Distributional Forecast - Fan Chart",
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (14, 10),
    colors: Optional[Dict[str, str]] = None,
    show_legend: bool = True,
    max_points: int = 500,
) -> plt.Figure:
    """
    Create fan chart showing quantile-based uncertainty bands.

    Fan charts display multiple shaded bands representing different confidence levels,
    providing a visual representation of forecast uncertainty over time.

    Args:
        actual: Ground truth values, shape (n_timesteps, n_features)
        quantile_predictions: Predicted quantiles, shape (n_timesteps, n_features, n_quantiles)
        quantile_levels: List of quantile levels (e.g., [0.1, 0.25, 0.5, 0.75, 0.9])
        time_index: Optional time indices for x-axis, shape (n_timesteps,)
        feature_names: Optional names for each feature
        confidence_levels: List of confidence levels to plot (e.g., [0.5, 0.8, 0.9])
                          If None, uses [0.5, 0.8, 0.9] for 50%, 80%, 90% intervals
        title: Plot title
        save_path: Path to save the figure
        figsize: Figure size (width, height)
        colors: Optional color scheme dict with keys 'actual', 'median', 'bands'
        show_legend: Whether to show legend
        max_points: Maximum points to plot (subsamples if exceeded)

    Returns:
        matplotlib Figure object

    Example:
        >>> # Get predictions from distributional model
        >>> dist_outputs = model.predict_distribution(test_data)
        >>>
        >>> # For multi-step, use first horizon
        >>> dist = dist_outputs[0]  # First forecast step
        >>>
        >>> # Get quantile predictions
        >>> quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        >>> quantile_preds = np.stack([
        ...     dist.quantile(q).numpy() for q in quantiles
        ... ], axis=-1)  # (batch, features, n_quantiles)
        >>>
        >>> # Plot fan chart
        >>> fig = plot_fan_chart(
        ...     actual=y_test,
        ...     quantile_predictions=quantile_preds,
        ...     quantile_levels=quantiles,
        ...     feature_names=['close', 'volume'],
        ...     save_path='results/fan_chart.png'
        ... )
    """
    # Input validation
    if actual.ndim != 2:
        raise ValueError(
            f"actual must be 2D (n_timesteps, n_features), got shape {actual.shape}"
        )
    if quantile_predictions.ndim != 3:
        raise ValueError(
            f"quantile_predictions must be 3D (n_timesteps, n_features, n_quantiles), "
            f"got shape {quantile_predictions.shape}"
        )

    n_timesteps, n_features = actual.shape
    n_quantiles = quantile_predictions.shape[2]

    if (
        quantile_predictions.shape[0] != n_timesteps
        or quantile_predictions.shape[1] != n_features
    ):
        raise ValueError(
            f"Shape mismatch: actual {actual.shape} vs quantile_predictions {quantile_predictions.shape}"
        )

    if len(quantile_levels) != n_quantiles:
        raise ValueError(
            f"Number of quantile_levels ({len(quantile_levels)}) must match last dim of "
            f"quantile_predictions ({n_quantiles})"
        )

    # Default confidence levels (50%, 80%, 90%)
    if confidence_levels is None:
        confidence_levels = [0.5, 0.8, 0.9]

    # Default colors
    if colors is None:
        colors = {
            "actual": "#2E86AB",  # Blue
            "median": "#A23B72",  # Purple
            "bands": "#F18F01",  # Orange
        }

    # Feature names
    if feature_names is None:
        feature_names = [f"Feature {i+1}" for i in range(n_features)]

    # Time index
    if time_index is None:
        time_index = np.arange(n_timesteps)

    # Subsample if too many points
    if n_timesteps > max_points:
        indices = np.linspace(0, n_timesteps - 1, max_points, dtype=int)
        time_index = time_index[indices]
        actual = actual[indices]
        quantile_predictions = quantile_predictions[indices]
        n_timesteps = max_points
        logger.info(f"Subsampled to {max_points} points for visualization")

    # Sort quantile levels to ensure proper ordering
    sorted_indices = np.argsort(quantile_levels)
    quantile_levels = np.array(quantile_levels)[sorted_indices]
    quantile_predictions = quantile_predictions[:, :, sorted_indices]

    # Find median index
    median_idx = np.argmin(np.abs(quantile_levels - 0.5))

    # Create subplots
    n_cols = min(2, n_features)
    n_rows = (n_features + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    # Plot each feature
    for feat_idx in range(n_features):
        ax = axes[feat_idx]

        # Get predictions for this feature
        preds = quantile_predictions[:, feat_idx, :]  # (n_timesteps, n_quantiles)
        y_true = actual[:, feat_idx]

        # Plot confidence bands (from widest to narrowest)
        for conf_level in sorted(confidence_levels, reverse=True):
            # Find quantile indices for this confidence level
            lower_q = (1 - conf_level) / 2
            upper_q = 1 - lower_q

            # Find closest quantile indices
            lower_idx = np.argmin(np.abs(quantile_levels - lower_q))
            upper_idx = np.argmin(np.abs(quantile_levels - upper_q))

            # If the closest available quantiles don't actually bracket
            # ``conf_level``, the band would be mislabeled. Compute the
            # *actual* coverage of the picked indices and use that for
            # the legend so the figure caption can't accidentally claim
            # an 80% CI when the model only outputs the 90% one.
            actual_conf = float(quantile_levels[upper_idx] - quantile_levels[lower_idx])
            if abs(actual_conf - conf_level) > 0.02 and feat_idx == 0:
                logger.warning(
                    "fan-chart: requested %.0f%% CI but closest quantile pair gives "
                    "%.0f%% — labeling band with the actual level.",
                    conf_level * 100,
                    actual_conf * 100,
                )

            lower_band = preds[:, lower_idx]
            upper_band = preds[:, upper_idx]

            # Create shaded region
            alpha = 0.15 + (1 - conf_level) * 0.3  # Darker for narrower bands
            ax.fill_between(
                time_index,
                lower_band,
                upper_band,
                alpha=alpha,
                color=colors["bands"],
                label=f"{int(round(actual_conf * 100))}% CI" if feat_idx == 0 else None,
            )

        # Plot median prediction
        median_pred = preds[:, median_idx]
        ax.plot(
            time_index,
            median_pred,
            color=colors["median"],
            linewidth=2,
            label="Median Prediction" if feat_idx == 0 else None,
            zorder=5,
        )

        # Plot actual values
        ax.plot(
            time_index,
            y_true,
            color=colors["actual"],
            linewidth=2,
            label="Actual" if feat_idx == 0 else None,
            alpha=0.8,
            zorder=6,
        )

        # Formatting
        ax.set_title(f"{feature_names[feat_idx]}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3, linestyle="--")

        # Add legend to first subplot
        if feat_idx == 0 and show_legend:
            ax.legend(loc="upper left", framealpha=0.9)

    # Hide extra subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis("off")

    # Overall title
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.995)
    plt.tight_layout()

    # Save if path provided
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Fan chart saved to: {save_path}")

    return fig


def plot_multi_step_fan_chart(
    actual: np.ndarray,
    multi_step_quantile_predictions: List[np.ndarray],
    quantile_levels: List[float],
    horizon_steps: Optional[List[int]] = None,
    feature_names: Optional[List[str]] = None,
    feature_idx: int = 0,
    confidence_levels: Optional[List[float]] = None,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (14, 8),
    max_examples: int = 6,
) -> plt.Figure:
    """
    Create fan charts for multi-step ahead predictions.

    Shows multiple forecast trajectories with uncertainty bands.

    Args:
        actual: Ground truth values, shape (n_samples, horizon, n_features)
        multi_step_quantile_predictions: List of quantile predictions per horizon step
                                         Each element: (n_samples, n_features, n_quantiles)
        quantile_levels: List of quantile levels
        horizon_steps: List of horizon step numbers (e.g., [1, 2, 3, ...])
        feature_names: Optional names for each feature
        feature_idx: Which feature to plot (default: 0)
        confidence_levels: Confidence levels to plot
        title: Plot title
        save_path: Path to save the figure
        figsize: Figure size
        max_examples: Maximum number of example trajectories to plot

    Returns:
        matplotlib Figure object
    """
    if confidence_levels is None:
        confidence_levels = [0.5, 0.8, 0.9]

    n_samples = actual.shape[0]
    horizon = actual.shape[1]
    n_features = actual.shape[2]

    if feature_idx >= n_features:
        raise ValueError(
            f"feature_idx {feature_idx} out of range for {n_features} features"
        )

    if horizon_steps is None:
        horizon_steps = list(range(1, horizon + 1))

    if feature_names is None:
        feature_names = [f"Feature {i+1}" for i in range(n_features)]

    if title is None:
        title = f"Multi-Step Forecast Fan Chart - {feature_names[feature_idx]}"

    # Select random examples to plot
    n_examples = min(max_examples, n_samples)
    example_indices = np.random.choice(n_samples, n_examples, replace=False)

    # Create figure
    n_cols = 3
    n_rows = (n_examples + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    # Find median index
    sorted_indices = np.argsort(quantile_levels)
    quantile_levels_sorted = np.array(quantile_levels)[sorted_indices]
    median_idx = np.argmin(np.abs(quantile_levels_sorted - 0.5))

    # Plot each example
    for plot_idx, sample_idx in enumerate(example_indices):
        ax = axes[plot_idx]

        # Get actual trajectory for this sample
        y_true = actual[sample_idx, :, feature_idx]

        # Collect quantile predictions across horizons
        horizon_quantiles = []
        for h in range(horizon):
            preds_h = multi_step_quantile_predictions[h][
                sample_idx, feature_idx, :
            ]  # (n_quantiles,)
            preds_h_sorted = preds_h[sorted_indices]
            horizon_quantiles.append(preds_h_sorted)

        horizon_quantiles = np.array(horizon_quantiles)  # (horizon, n_quantiles)

        # Plot confidence bands
        for conf_level in sorted(confidence_levels, reverse=True):
            lower_q = (1 - conf_level) / 2
            upper_q = 1 - lower_q

            lower_idx = np.argmin(np.abs(quantile_levels_sorted - lower_q))
            upper_idx = np.argmin(np.abs(quantile_levels_sorted - upper_q))

            lower_band = horizon_quantiles[:, lower_idx]
            upper_band = horizon_quantiles[:, upper_idx]

            alpha = 0.15 + (1 - conf_level) * 0.3
            ax.fill_between(
                horizon_steps,
                lower_band,
                upper_band,
                alpha=alpha,
                color="#F18F01",
                label=f"{int(conf_level * 100)}% CI" if plot_idx == 0 else None,
            )

        # Plot median prediction
        median_pred = horizon_quantiles[:, median_idx]
        ax.plot(
            horizon_steps,
            median_pred,
            color="#A23B72",
            linewidth=2,
            marker="o",
            markersize=4,
            label="Median Forecast" if plot_idx == 0 else None,
            zorder=5,
        )

        # Plot actual values
        ax.plot(
            horizon_steps,
            y_true,
            color="#2E86AB",
            linewidth=2,
            marker="s",
            markersize=4,
            label="Actual" if plot_idx == 0 else None,
            alpha=0.8,
            zorder=6,
        )

        # Calculate MAE for this example
        mae = np.mean(np.abs(y_true - median_pred))

        ax.set_title(f"Example {sample_idx+1} (MAE: {mae:.3f})", fontsize=10)
        ax.set_xlabel("Horizon Step")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3, linestyle="--")

        if plot_idx == 0:
            ax.legend(loc="best", framealpha=0.9, fontsize=9)

    # Hide extra subplots
    for idx in range(n_examples, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Multi-step fan chart saved to: {save_path}")

    return fig


def compute_coverage_statistics(
    actual: np.ndarray,
    quantile_predictions: np.ndarray,
    quantile_levels: List[float],
    confidence_levels: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute empirical coverage statistics for calibration assessment.

    Args:
        actual: Ground truth values, shape (n_samples, n_features)
        quantile_predictions: Predicted quantiles, shape (n_samples, n_features, n_quantiles)
        quantile_levels: List of quantile levels
        confidence_levels: Confidence levels to evaluate (default: [0.5, 0.8, 0.9])

    Returns:
        Dictionary with coverage statistics:
        - 'expected_{CI}': Expected coverage for each CI
        - 'observed_{CI}': Observed coverage for each CI
        - 'coverage_error_{CI}': Difference between expected and observed
        - 'is_calibrated_{CI}': Boolean indicating if well-calibrated (within 5%)

    Example:
        >>> stats = compute_coverage_statistics(y_test, quantile_preds, quantiles)
        >>> print(f"90% CI coverage: {stats['observed_90']:.2%} (expected: {stats['expected_90']:.2%})")
    """
    if confidence_levels is None:
        confidence_levels = [0.5, 0.8, 0.9]

    quantile_levels = np.array(quantile_levels)

    # Sort quantiles
    sorted_indices = np.argsort(quantile_levels)
    quantile_levels_sorted = quantile_levels[sorted_indices]
    quantile_predictions_sorted = quantile_predictions[:, :, sorted_indices]

    stats = {}

    for conf_level in confidence_levels:
        # Find quantile indices for this confidence level
        lower_q = (1 - conf_level) / 2
        upper_q = 1 - lower_q

        lower_idx = np.argmin(np.abs(quantile_levels_sorted - lower_q))
        upper_idx = np.argmin(np.abs(quantile_levels_sorted - upper_q))

        lower_band = quantile_predictions_sorted[:, :, lower_idx]
        upper_band = quantile_predictions_sorted[:, :, upper_idx]

        # Check if actual values fall within bands
        within_band = (actual >= lower_band) & (actual <= upper_band)
        observed_coverage = np.mean(within_band)

        ci_label = int(conf_level * 100)
        stats[f"expected_{ci_label}"] = conf_level
        stats[f"observed_{ci_label}"] = observed_coverage
        stats[f"coverage_error_{ci_label}"] = observed_coverage - conf_level
        stats[f"is_calibrated_{ci_label}"] = abs(observed_coverage - conf_level) < 0.05

    return stats


def print_coverage_statistics(stats: Dict[str, float]):
    """
    Print coverage statistics in a formatted table.

    Args:
        stats: Dictionary from compute_coverage_statistics()
    """
    print("\n" + "=" * 70)
    print("  DISTRIBUTIONAL FORECAST CALIBRATION".center(70))
    print("=" * 70)

    # Extract confidence levels
    conf_levels = sorted(
        set(
            int(key.split("_")[1])
            for key in stats.keys()
            if key.startswith("expected_")
        )
    )

    print(
        f"\n{'Confidence':<12} {'Expected':<12} {'Observed':<12} {'Error':<12} {'Calibrated':<12}"
    )
    print("-" * 70)

    for ci in conf_levels:
        expected = stats[f"expected_{ci}"]
        observed = stats[f"observed_{ci}"]
        error = stats[f"coverage_error_{ci}"]
        calibrated = stats[f"is_calibrated_{ci}"]

        calibrated_str = "✓ Yes" if calibrated else "✗ No"
        error_sign = "+" if error >= 0 else ""

        print(
            f"{ci}%{' ':<9} {expected:>6.1%}{' ':<5} {observed:>6.1%}{' ':<5} "
            f"{error_sign}{error:>5.1%}{' ':<5} {calibrated_str:<12}"
        )

    print("=" * 70)

    # Overall calibration assessment
    all_calibrated = all(stats[f"is_calibrated_{ci}"] for ci in conf_levels)
    if all_calibrated:
        print("\n✓ Model is well-calibrated across all confidence levels!")
    else:
        miscalibrated = [ci for ci in conf_levels if not stats[f"is_calibrated_{ci}"]]
        print(
            f"\n✗ Model is miscalibrated at: {', '.join(map(str, miscalibrated))}% confidence levels"
        )

    print("=" * 70 + "\n")
