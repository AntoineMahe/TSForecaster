#!/usr/bin/env python3
"""
Comprehensive prediction visualization for time-series forecasting.

Provides detailed post-training analysis of model predictions including:
- Single-step and multi-step predictions
- Feature-wise analysis for multivariate predictions
- Error distributions and residual analysis
- Trajectory forecasting visualization
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .plot_utils import (
    create_2subplot_figure,
    create_top_subplot_label,
    detect_volume_feature,
    format_datetime_axis,
    generate_feature_colors,
)

logger = logging.getLogger(__name__)

# Set matplotlib style
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")


def plot_single_step_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
    title: str = "Single-Step Predictions",
    feature_names: list[str] | None = None,
    save_path: Path | None = None,
    show: bool = False,
    max_points: int = 1000,
    timestamps: np.ndarray | None = None,
) -> plt.Figure:
    """
    Plot single-step predictions with ground truth comparison.

    Args:
        actual: Ground truth values (n_samples, n_features) or (n_samples,) or
        (n_samples, 1, n_features)
        predicted: Predicted values (n_samples, n_features) or (n_samples,) or
        (n_samples, 1, n_features)
        title: Plot title
        feature_names: Names of features for multivariate case
        save_path: Path to save figure
        show: Whether to display the plot
        max_points: Maximum points to plot (subsampling for performance)
        timestamps: Optional timestamps for x-axis

    Returns:
        matplotlib Figure object
    """
    # Handle 3D case (samples, 1, features) - squeeze out the middle dimension
    if len(actual.shape) == 3:
        if actual.shape[1] == 1:
            actual = actual.squeeze(1)  # (samples, 1, features) -> (samples, features)
        else:
            logger.warning(
                f"Single-step plot called with horizon={actual.shape[1]} > 1. Use "
                "plot_multi_step_trajectories instead."
            )
            return None

    if len(predicted.shape) == 3:
        if predicted.shape[1] == 1:
            predicted = predicted.squeeze(1)
        else:
            logger.warning(
                f"Single-step plot called with horizon={predicted.shape[1]} > 1. Use "
                "plot_multi_step_trajectories instead."
            )
            return None

    # Ensure 2D shape
    if len(actual.shape) == 1:
        actual = actual.reshape(-1, 1)
    if len(predicted.shape) == 1:
        predicted = predicted.reshape(-1, 1)

    n_samples, n_features = actual.shape

    # Subsample if too many points
    if n_samples > max_points:
        indices = np.linspace(0, n_samples - 1, max_points, dtype=int)
        actual = actual[indices]
        predicted = predicted[indices]
        if timestamps is not None:
            timestamps = timestamps[indices]
        n_samples = max_points

    # Generate feature names if not provided
    if feature_names is None:
        feature_names = [f"Feature {i + 1}" for i in range(n_features)]

    # Create figure
    n_rows = n_features
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 4 * n_rows))

    if n_features == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        # Plot predictions vs actual
        if timestamps is not None:
            # Use actual timestamps for x-axis
            logger.info(
                f"Using timestamps for x-axis: {len(timestamps)} timestamps, "
                f"type={type(timestamps)}, "
                f"first={timestamps[0] if len(timestamps) > 0 else 'N/A'}"
            )
            x_values = (
                pd.to_datetime(timestamps)
                if not isinstance(timestamps[0], pd.Timestamp)
                else timestamps
            )
            ax.plot(
                x_values,
                actual[:, i],
                label="Ground Truth",
                linewidth=2,
                alpha=0.7,
                color="blue",
            )
            ax.plot(
                x_values,
                predicted[:, i],
                label="Predicted",
                linewidth=2,
                alpha=0.7,
                color="orange",
            )
            # Format x-axis as dates
            import matplotlib.dates as mdates

            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
            xlabel = "Date"
            logger.info(f"Configured x-axis with date formatting for feature {i}")
        else:
            # Fallback to indices
            logger.warning("timestamps is None - using indices for x-axis")
            timesteps = np.arange(n_samples)
            ax.plot(
                timesteps,
                actual[:, i],
                label="Ground Truth",
                linewidth=2,
                alpha=0.7,
                color="blue",
            )
            ax.plot(
                timesteps,
                predicted[:, i],
                label="Predicted",
                linewidth=2,
                alpha=0.7,
                color="orange",
            )
            xlabel = "Time Step"

        # Calculate metrics
        mae = np.mean(np.abs(actual[:, i] - predicted[:, i]))
        rmse = np.sqrt(np.mean((actual[:, i] - predicted[:, i]) ** 2))

        # Correlation
        corr = np.corrcoef(actual[:, i], predicted[:, i])[0, 1]

        ax.set_title(
            f"{feature_names[i]} - MAE: {mae:.6f}, RMSE: {rmse:.6f}, Corr: {corr:.4f}",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Value", fontsize=11)
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight="bold", y=1.00)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved single-step predictions to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_multi_step_trajectories(
    actual: np.ndarray,
    predicted: np.ndarray,
    title: str = "Multi-Step Trajectory Predictions",
    feature_names: list[str] | None = None,
    num_examples: int = 6,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot multiple examples of multi-step trajectory predictions.

    Args:
        actual: Ground truth (n_samples, horizon, n_features)
        predicted: Predictions (n_samples, horizon, n_features)
        title: Plot title
        feature_names: Names of features
        num_examples: Number of trajectory examples to plot
        save_path: Path to save figure
        show: Whether to display

    Returns:
        matplotlib Figure object
    """
    n_samples, horizon, n_features = actual.shape

    # Generate feature names if not provided
    if feature_names is None:
        feature_names = [f"Feature {i + 1}" for i in range(n_features)]

    # Limit examples
    num_examples = min(num_examples, n_samples)

    # Select examples (evenly spaced)
    example_indices = np.linspace(0, n_samples - 1, num_examples, dtype=int)

    # Create subplots (2 columns)
    n_cols = 2
    n_rows = (num_examples + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten() if num_examples > 1 else [axes]

    for idx, example_idx in enumerate(example_indices):
        ax = axes[idx]

        # Plot each feature
        timesteps = np.arange(horizon)

        for feat_idx in range(n_features):
            # Actual trajectory
            ax.plot(
                timesteps,
                actual[example_idx, :, feat_idx],
                "o-",
                label=f"{feature_names[feat_idx]} (actual)",
                linewidth=2,
                markersize=6,
                alpha=0.7,
            )

            # Predicted trajectory
            ax.plot(
                timesteps,
                predicted[example_idx, :, feat_idx],
                "s--",
                label=f"{feature_names[feat_idx]} (pred)",
                linewidth=2,
                markersize=6,
                alpha=0.7,
            )

        # Calculate MAE for this example
        mae = np.mean(np.abs(actual[example_idx] - predicted[example_idx]))

        ax.set_title(
            f"Example {idx + 1} (Sample {example_idx}) - MAE: {mae:.6f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Forecast Horizon Step", fontsize=10)
        ax.set_ylabel("Value", fontsize=10)
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(num_examples, len(axes)):
        axes[idx].axis("off")

    plt.suptitle(title, fontsize=16, fontweight="bold", y=1.00)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved multi-step trajectories to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_error_analysis(
    actual: np.ndarray,
    predicted: np.ndarray,
    title: str = "Error Analysis",
    feature_names: list[str] | None = None,
    save_path: Path | None = None,
    show: bool = False,
    timestamps: np.ndarray | None = None,
) -> plt.Figure:
    """
    Comprehensive error analysis with distributions and residuals.

    Args:
        actual: Ground truth values
        predicted: Predicted values
        title: Plot title
        feature_names: Names of features
        save_path: Path to save figure
        show: Whether to display
        timestamps: Optional timestamps for x-axis of error time series

    Returns:
        matplotlib Figure object
    """
    # Check if data is multi-step (will be flattened)
    is_multi_step = len(actual.shape) > 2

    # Flatten to 2D if needed
    actual_flat = (
        actual.reshape(-1, actual.shape[-1]) if len(actual.shape) > 2 else actual
    )
    predicted_flat = (
        predicted.reshape(-1, predicted.shape[-1])
        if len(predicted.shape) > 2
        else predicted
    )

    # If multi-step, timestamps don't match flattened data length, so disable them
    # (flattening creates samples*horizon rows, but timestamps only has samples)
    if is_multi_step and timestamps is not None:
        logger.warning(
            "Multi-step predictions detected: disabling timestamps for error analysis "
            "(flattened data has different length than timestamp array)"
        )
        timestamps = None

    if len(actual_flat.shape) == 1:
        actual_flat = actual_flat.reshape(-1, 1)
        predicted_flat = predicted_flat.reshape(-1, 1)

    n_features = actual_flat.shape[1]

    # Generate feature names
    if feature_names is None:
        feature_names = [f"Feature {i + 1}" for i in range(n_features)]

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 4 * n_features))
    gs = fig.add_gridspec(n_features, 3, hspace=0.3, wspace=0.3)

    for i in range(n_features):
        errors = actual_flat[:, i] - predicted_flat[:, i]

        # 1. Error time series
        ax1 = fig.add_subplot(gs[i, 0])

        # Use timestamps if available
        if timestamps is not None:
            x_values = (
                pd.to_datetime(timestamps)
                if not isinstance(timestamps[0], pd.Timestamp)
                else timestamps
            )
            ax1.plot(x_values, errors, linewidth=1, alpha=0.7, color="red")
            ax1.axhline(y=0, color="black", linestyle="--", linewidth=1)
            ax1.fill_between(x_values, errors, 0, alpha=0.3, color="red")
            # Format x-axis as dates
            import matplotlib.dates as mdates

            ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right")
            xlabel = "Date"
        else:
            ax1.plot(errors, linewidth=1, alpha=0.7, color="red")
            ax1.axhline(y=0, color="black", linestyle="--", linewidth=1)
            ax1.fill_between(range(len(errors)), errors, 0, alpha=0.3, color="red")
            xlabel = "Sample Index"

        ax1.set_title(
            f"{feature_names[i]} - Error Over Time", fontsize=11, fontweight="bold"
        )
        ax1.set_xlabel(xlabel)
        ax1.set_ylabel("Error (Actual - Predicted)")
        ax1.grid(True, alpha=0.3)

        # Add metrics. When the input was multi-step, the errors are
        # pooled across both samples and horizons (the flattening above);
        # label them as such so a paper figure can't be misread as
        # per-step error.
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))
        metric_label = (
            f"MAE: {mae:.6f}\nRMSE: {rmse:.6f}\n(pooled over horizon)"
            if is_multi_step
            else f"MAE: {mae:.6f}\nRMSE: {rmse:.6f}"
        )
        ax1.text(
            0.02,
            0.98,
            metric_label,
            transform=ax1.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7),
            fontsize=9,
        )

        # 2. Error distribution (histogram + KDE)
        ax2 = fig.add_subplot(gs[i, 1])
        ax2.hist(
            errors, bins=50, density=True, alpha=0.6, color="skyblue", edgecolor="black"
        )

        # Fit normal distribution
        from scipy import stats

        mu, std = stats.norm.fit(errors)
        x = np.linspace(errors.min(), errors.max(), 100)
        ax2.plot(
            x,
            stats.norm.pdf(x, mu, std),
            "r-",
            linewidth=2,
            label=f"Normal(μ={mu:.4f}, σ={std:.4f})",
        )

        ax2.axvline(x=0, color="black", linestyle="--", linewidth=1)
        ax2.set_title(
            f"{feature_names[i]} - Error Distribution", fontsize=11, fontweight="bold"
        )
        ax2.set_xlabel("Error")
        ax2.set_ylabel("Density")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        # 3. Scatter plot: Actual vs Predicted
        ax3 = fig.add_subplot(gs[i, 2])
        ax3.scatter(
            actual_flat[:, i], predicted_flat[:, i], alpha=0.3, s=10, color="blue"
        )

        # Perfect prediction line
        min_val = min(actual_flat[:, i].min(), predicted_flat[:, i].min())
        max_val = max(actual_flat[:, i].max(), predicted_flat[:, i].max())
        ax3.plot(
            [min_val, max_val],
            [min_val, max_val],
            "r--",
            linewidth=2,
            label="Perfect Prediction",
        )

        # R² score
        from sklearn.metrics import r2_score

        r2 = r2_score(actual_flat[:, i], predicted_flat[:, i])

        ax3.set_title(
            f"{feature_names[i]} - Actual vs Predicted (R²={r2:.4f})",
            fontsize=11,
            fontweight="bold",
        )
        ax3.set_xlabel("Actual")
        ax3.set_ylabel("Predicted")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        ax3.set_aspect("equal", adjustable="datalim")

    plt.suptitle(title, fontsize=16, fontweight="bold", y=0.995)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved error analysis to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_horizon_performance(
    actual: np.ndarray,
    predicted: np.ndarray,
    title: str = "Performance Across Forecast Horizon",
    feature_names: list[str] | None = None,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """
    Plot how prediction performance degrades across forecast horizon.

    Args:
        actual: Ground truth (n_samples, horizon, n_features)
        predicted: Predictions (n_samples, horizon, n_features)
        title: Plot title
        feature_names: Names of features
        save_path: Path to save figure
        show: Whether to display

    Returns:
        matplotlib Figure object
    """
    if len(actual.shape) < 3:
        logger.warning(
            "Horizon performance requires 3D data (samples, horizon, features)"
        )
        return None

    n_samples, horizon, n_features = actual.shape

    # Generate feature names
    if feature_names is None:
        feature_names = [f"Feature {i + 1}" for i in range(n_features)]

    # Calculate MAE and RMSE per horizon step
    mae_per_step = np.zeros((horizon, n_features))
    rmse_per_step = np.zeros((horizon, n_features))

    for h in range(horizon):
        for f in range(n_features):
            errors = actual[:, h, f] - predicted[:, h, f]
            mae_per_step[h, f] = np.mean(np.abs(errors))
            rmse_per_step[h, f] = np.sqrt(np.mean(errors**2))

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    timesteps = np.arange(1, horizon + 1)

    # MAE per horizon
    for f in range(n_features):
        ax1.plot(
            timesteps,
            mae_per_step[:, f],
            "o-",
            label=feature_names[f],
            linewidth=2,
            markersize=6,
            alpha=0.7,
        )

    ax1.set_title("MAE Across Forecast Horizon", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Forecast Horizon Step", fontsize=11)
    ax1.set_ylabel("Mean Absolute Error (MAE)", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # RMSE per horizon
    for f in range(n_features):
        ax2.plot(
            timesteps,
            rmse_per_step[:, f],
            "s-",
            label=feature_names[f],
            linewidth=2,
            markersize=6,
            alpha=0.7,
        )

    ax2.set_title("RMSE Across Forecast Horizon", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Forecast Horizon Step", fontsize=11)
    ax2.set_ylabel("Root Mean Squared Error (RMSE)", fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved horizon performance to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_prediction_intervals(
    actual: np.ndarray,
    predicted: np.ndarray,
    confidence: float = 0.95,
    title: str = "Predictions with Confidence Intervals",
    feature_names: list[str] | None = None,
    save_path: Path | None = None,
    show: bool = False,
    max_points: int = 500,
    timestamps: np.ndarray | None = None,
) -> plt.Figure:
    """
    Plot predictions with empirical confidence intervals.

    Args:
        actual: Ground truth values
        predicted: Predicted values
        confidence: Confidence level (default: 0.95 for 95%)
        title: Plot title
        feature_names: Names of features
        save_path: Path to save figure
        show: Whether to display
        max_points: Maximum points to plot
        timestamps: Optional timestamps for x-axis

    Returns:
        matplotlib Figure object
    """
    # Flatten if needed
    actual_flat = (
        actual.reshape(-1, actual.shape[-1]) if len(actual.shape) > 2 else actual
    )
    predicted_flat = (
        predicted.reshape(-1, predicted.shape[-1])
        if len(predicted.shape) > 2
        else predicted
    )

    if len(actual_flat.shape) == 1:
        actual_flat = actual_flat.reshape(-1, 1)
        predicted_flat = predicted_flat.reshape(-1, 1)

    n_samples, n_features = actual_flat.shape

    # Subsample if needed
    if n_samples > max_points:
        indices = np.linspace(0, n_samples - 1, max_points, dtype=int)
        actual_flat = actual_flat[indices]
        predicted_flat = predicted_flat[indices]
        if timestamps is not None:
            timestamps = timestamps[indices]
        n_samples = max_points

    # Generate feature names
    if feature_names is None:
        feature_names = [f"Feature {i + 1}" for i in range(n_features)]

    # Calculate empirical confidence intervals from residuals
    errors = actual_flat - predicted_flat
    alpha = (1 - confidence) / 2
    lower_percentile = alpha * 100
    upper_percentile = (1 - alpha) * 100

    # Create figure
    fig, axes = plt.subplots(n_features, 1, figsize=(14, 4 * n_features))
    if n_features == 1:
        axes = [axes]

    # Prepare x-axis values
    if timestamps is not None:
        logger.info(
            "plot_prediction_intervals: Using timestamps for x-axis: "
            f"{len(timestamps)} timestamps"
        )
        x_values = (
            pd.to_datetime(timestamps)
            if not isinstance(timestamps[0], pd.Timestamp)
            else timestamps
        )
        xlabel = "Date"
    else:
        logger.warning("plot_prediction_intervals: timestamps is None - using indices")
        x_values = np.arange(n_samples)
        xlabel = "Time Step"

    for i, ax in enumerate(axes):
        # Confidence intervals (empirical, based on residual distribution)
        _error_std = np.std(errors[:, i])
        lower_bound = predicted_flat[:, i] + np.percentile(
            errors[:, i], lower_percentile
        )
        upper_bound = predicted_flat[:, i] + np.percentile(
            errors[:, i], upper_percentile
        )

        # Plot
        ax.fill_between(
            x_values,
            lower_bound,
            upper_bound,
            alpha=0.3,
            color="orange",
            label=f"{confidence * 100:.0f}% Confidence Interval",
        )
        ax.plot(
            x_values,
            actual_flat[:, i],
            linewidth=2,
            alpha=0.7,
            color="blue",
            label="Ground Truth",
        )
        ax.plot(
            x_values,
            predicted_flat[:, i],
            linewidth=2,
            alpha=0.7,
            color="orange",
            label="Predicted",
        )

        # Format x-axis as dates if timestamps provided
        if timestamps is not None:
            import matplotlib.dates as mdates

            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

        ax.set_title(
            f"{feature_names[i]} - Predictions with {confidence * 100:.0f}% CI",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Value", fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    # Add note about confidence interval source
    fig.text(
        0.99,
        0.01,
        f"Note: {confidence * 100:.0f}% CI computed from empirical residual "
        "distribution",
        ha="right",
        va="bottom",
        fontsize=8,
        style="italic",
        alpha=0.7,
    )

    plt.suptitle(title, fontsize=16, fontweight="bold", y=1.00)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved prediction intervals to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def compute_prediction_metrics(
    actual: np.ndarray, predicted: np.ndarray, feature_names: list[str] | None = None
) -> dict[str, float]:
    """
    Compute comprehensive prediction metrics.

    Args:
        actual: Ground truth values
        predicted: Predicted values
        feature_names: Names of features

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    # Flatten if needed
    actual_flat = (
        actual.reshape(-1, actual.shape[-1]) if len(actual.shape) > 2 else actual
    )
    predicted_flat = (
        predicted.reshape(-1, predicted.shape[-1])
        if len(predicted.shape) > 2
        else predicted
    )

    if len(actual_flat.shape) == 1:
        actual_flat = actual_flat.reshape(-1, 1)
        predicted_flat = predicted_flat.reshape(-1, 1)

    n_features = actual_flat.shape[1]

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    metrics = {}

    # Overall metrics
    metrics["overall_mae"] = mean_absolute_error(actual_flat, predicted_flat)
    metrics["overall_rmse"] = np.sqrt(mean_squared_error(actual_flat, predicted_flat))
    metrics["overall_r2"] = r2_score(actual_flat, predicted_flat)

    # Per-feature metrics
    for i, name in enumerate(feature_names):
        metrics[f"{name}_mae"] = mean_absolute_error(
            actual_flat[:, i], predicted_flat[:, i]
        )
        metrics[f"{name}_rmse"] = np.sqrt(
            mean_squared_error(actual_flat[:, i], predicted_flat[:, i])
        )
        metrics[f"{name}_r2"] = r2_score(actual_flat[:, i], predicted_flat[:, i])

        # MAPE (Mean Absolute Percentage Error) - avoid division by zero
        mape = (
            np.mean(
                np.abs(
                    (actual_flat[:, i] - predicted_flat[:, i])
                    / (actual_flat[:, i] + 1e-8)
                )
            )
            * 100
        )
        metrics[f"{name}_mape"] = mape

    return metrics


def generate_autoregressive_predictions(
    model,
    initial_data: dict,
    n_steps: int = 10,
    target_indices: list[int] | None = None,
) -> tuple:
    """
    Generate autoregressive multi-step predictions.

    Uses model's own predictions iteratively:
    1. Predict step 1 from initial data
    2. Append prediction, remove oldest timestep
    3. Predict step 2 from updated data
    4. Repeat for n_steps

    This simulates real-world deployment where future ground truth is unavailable.

    Args:
        model: Trained model (must have predict() method)
        initial_data: Dictionary of input data by granularity
                     {' 1m': (batch, seq, features), ...}
        n_steps: Number of steps to predict autoregressively (default: 10)
        target_indices: Indices of target features (None = all features)

    Returns:
        tuple: (autoregressive_predictions, ground_truth)
               Both have shape: (batch, n_steps, n_features)
    """

    logger.info(f"Generating {n_steps}-step autoregressive predictions...")

    # Determine if multi-granularity or single input
    # Note: Even with 1 granularity, MultiGranularityAttention models expect dict input
    is_multi_gran = isinstance(initial_data, dict)

    if is_multi_gran:
        # Get base granularity (finest) for predictions
        base_gran = sorted(initial_data.keys())[0]
        batch_size = initial_data[base_gran].shape[0]
        n_features = initial_data[base_gran].shape[-1]
    else:
        # Single input
        if isinstance(initial_data, dict):
            initial_data = list(initial_data.values())[0]
        batch_size = initial_data.shape[0]
        n_features = initial_data.shape[-1]

    # Target indices default to all features
    if target_indices is None:
        target_indices = list(range(n_features))
    n_targets = len(target_indices)

    # Initialize output
    autoregressive_preds = np.zeros((batch_size, n_steps, n_targets))

    # Copy initial data (we'll modify it) - convert TF tensors to numpy
    import tensorflow as tf

    if is_multi_gran:
        current_data = {}
        for k, v in initial_data.items():
            if isinstance(v, (tf.Tensor, tf.Variable)):
                current_data[k] = v.numpy().copy()
            else:
                current_data[k] = np.array(v).copy()
    else:
        if isinstance(initial_data, (tf.Tensor, tf.Variable)):
            current_data = initial_data.numpy().copy()
        else:
            current_data = np.array(initial_data).copy()

    # Autoregressive loop
    for step in range(n_steps):
        # Predict next step
        if is_multi_gran:
            pred = model.predict(current_data, verbose=0)
        else:
            pred = model.predict(current_data, verbose=0)

        # Handle distributional models (extract median)
        if len(pred.shape) == 4:  # (batch, horizon, features, quantiles)
            median_idx = pred.shape[-1] // 2
            pred = pred[:, :, :, median_idx]  # Extract median quantile

        # Extract first step prediction
        # pred is (batch, horizon, features) or (batch, features)
        pred_step = pred[:, 0, :] if len(pred.shape) == 3 else pred

        # Extract target features
        pred_targets = pred_step[:, target_indices]

        # Store prediction
        autoregressive_preds[:, step, :] = pred_targets

        # Update input data for next prediction
        # Shift window: remove oldest, append prediction
        if is_multi_gran:
            # For multi-granularity, update base granularity
            base_data = current_data[base_gran]  # (batch, seq, features)

            # Create new timestep with prediction + other features
            new_timestep = base_data[:, -1, :].copy()  # Copy last timestep
            new_timestep[:, target_indices] = pred_targets  # Update targets

            # Shift: [1:] removes first timestep, append adds new
            current_data[base_gran] = np.concatenate(
                [base_data[:, 1:, :], new_timestep[:, np.newaxis, :]], axis=1
            )

            # For other granularities, we'd need resampling logic
            # For now, keep them as-is (approximation)
        else:
            # Single input case
            new_timestep = current_data[:, -1, :].copy()
            new_timestep[:, target_indices] = pred_targets
            current_data = np.concatenate(
                [current_data[:, 1:, :], new_timestep[:, np.newaxis, :]], axis=1
            )

    logger.info(f"Generated autoregressive predictions: {autoregressive_preds.shape}")

    return autoregressive_preds


def plot_autoregressive_predictions(
    autoregressive_preds: np.ndarray,
    ground_truth: np.ndarray,
    input_history: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    n_examples: int = 1,
    timestamps: np.ndarray | None = None,
    save_path: Path | None = None,
    title: str = "Autoregressive Multi-Step Predictions (10-step horizon)",
) -> plt.Figure | None:
    """
    Plot autoregressive prediction trajectories with input history context.

    Shows how model performs when using its own predictions iteratively,
    simulating real-world deployment scenario. Displays input history,
    prediction start marker, and iterative predictions.

    Args:
        autoregressive_preds: Autoregressive predictions (batch, n_steps, n_features)
        ground_truth: Ground truth values (batch, n_steps, n_features)
        input_history: Input sequence used to start predictions (batch, seq_len,
        n_features)
        feature_names: Feature names
        n_examples: Number of trajectory examples to show (default: 1 for single
        consolidated view)
        timestamps: Optional timestamps for x-axis
        save_path: Path to save figure
        title: Plot title

    Returns:
        matplotlib Figure if save_path is None
    """
    n_steps = autoregressive_preds.shape[1]
    n_features = autoregressive_preds.shape[2]

    if feature_names is None:
        feature_names = [f"Feature {i + 1}" for i in range(n_features)]

    # Two-subplot layout: prices on top, volume on bottom (shared x-axis)
    fig, ax_price, ax_volume = create_2subplot_figure(figsize=(16, 10))

    # Color palette for features
    colors = generate_feature_colors(n_features)

    # Use first sample
    sample_idx = 0

    # Compute MAE for this sample
    mae = np.mean(np.abs(ground_truth[sample_idx] - autoregressive_preds[sample_idx]))

    # Prepare x-axis values
    if input_history is not None:
        seq_len = input_history.shape[1]
        total_len = seq_len + n_steps

        if timestamps is not None and len(timestamps) >= total_len:
            # Use actual timestamps
            hist_x = timestamps[:seq_len]
            pred_x = timestamps[seq_len:total_len]
            x_label = "Time"
            use_dates = True
        else:
            # Use step indices
            hist_x = np.arange(0, seq_len)
            pred_x = np.arange(seq_len, seq_len + n_steps)
            x_label = "Time Step"
            use_dates = False
    else:
        # No history - just predictions
        seq_len = 0
        if timestamps is not None and len(timestamps) >= n_steps:
            pred_x = timestamps[:n_steps]
            x_label = "Time"
            use_dates = True
        else:
            pred_x = np.arange(1, n_steps + 1)
            x_label = "Prediction Step"
            use_dates = False
        hist_x = None

    # Detect volume feature (case-insensitive check)
    volume_idx = detect_volume_feature(feature_names)

    # Plot each feature
    for feat_idx, (_, color) in enumerate(zip(feature_names, colors, strict=False)):
        # Use bottom subplot for volume, top for everything else
        ax = (
            ax_volume
            if (volume_idx is not None and feat_idx == volume_idx)
            else ax_price
        )

        # Add labels only for first feature (for legend)
        history_label = (
            "Input History" if feat_idx == 0 and input_history is not None else None
        )
        actual_label = "Actual" if feat_idx == 0 else None
        pred_label = "Predicted (Autoregressive)" if feat_idx == 0 else None

        # Plot input history (if available)
        if input_history is not None:
            ax.plot(
                hist_x,
                input_history[sample_idx, :, feat_idx],
                color=color,
                linewidth=2.5,
                linestyle="-",
                alpha=0.6,
                label=history_label,
            )

        # Plot ground truth for prediction period
        ax.plot(
            pred_x,
            ground_truth[sample_idx, :, feat_idx],
            color=color,
            linewidth=2.5,
            linestyle="-",
            alpha=0.8,
            marker="o",
            markersize=4,
            label=actual_label,
        )

        # Plot autoregressive predictions
        ax.plot(
            pred_x,
            autoregressive_preds[sample_idx, :, feat_idx],
            color=color,
            linewidth=2.5,
            linestyle="--",
            alpha=0.9,
            marker="s",
            markersize=4,
            label=pred_label,
        )

    # Add vertical line separator between history and predictions
    if input_history is not None:
        sep_x = hist_x[-1] if use_dates else seq_len - 0.5
        ax_price.axvline(
            x=sep_x, color="red", linestyle="--", linewidth=2, alpha=0.7, zorder=10
        )
        if volume_idx is not None:
            ax_volume.axvline(
                x=sep_x,
                color="red",
                linestyle="--",
                linewidth=2,
                alpha=0.7,
                zorder=10,
                label="Prediction Start",
            )

    # Set axis labels with generic names
    top_label = create_top_subplot_label(feature_names, volume_idx, max_shown=3)
    ax_price.set_ylabel(top_label, fontsize=12, fontweight="bold")
    ax_price.set_title(
        f"Autoregressive Prediction | MAE: {mae:.4f}",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    ax_price.grid(True, alpha=0.3)
    ax_price.legend(fontsize=10, loc="upper left", ncol=3)

    if volume_idx is not None:
        volume_label = feature_names[volume_idx]
        ax_volume.set_ylabel(volume_label, fontsize=12, fontweight="bold")
        ax_volume.grid(True, alpha=0.3)
        # Don't show legend on bottom subplot to avoid duplication
    else:
        # If no volume subplot, just label generically
        ax_volume.set_ylabel("", fontsize=12, fontweight="bold")
        ax_volume.grid(True, alpha=0.3)

    ax_volume.set_xlabel(x_label, fontsize=12, fontweight="bold")

    # Format dates if using timestamps
    if use_dates and timestamps is not None:
        format_datetime_axis(ax_volume, date_format="%Y-%m-%d %H:%M")

    fig.suptitle(
        title,
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved autoregressive predictions to {save_path}")
        plt.close()
    else:
        return fig
