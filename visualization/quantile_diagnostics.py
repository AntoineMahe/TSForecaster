"""
Quantile prediction diagnostic plots.

Provides detailed evaluation of distributional forecast quality:
- Calibration: Are quantiles properly calibrated?
- Sharpness: How narrow are prediction intervals?
- Reliability: Quantile-quantile plots
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, List, Union
import logging

logger = logging.getLogger(__name__)


def plot_quantile_diagnostics(
    actual: np.ndarray,
    quantile_predictions: np.ndarray,
    quantile_levels: List[float],
    feature_names: Optional[List[str]] = None,
    save_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (20, 12),
):
    """
    Comprehensive quantile diagnostic plots.

    Args:
        actual: Ground truth, shape (n_samples, horizon, n_features)
        quantile_predictions: Quantile predictions, shape (n_samples, horizon, n_features, n_quantiles)
        quantile_levels: List of quantile levels (e.g., [0.1, 0.25, 0.5, 0.75, 0.9])
        feature_names: Names of features
        save_path: Path to save figure
        figsize: Figure size
    """
    n_samples, horizon, n_features, n_quantiles = quantile_predictions.shape

    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(n_features)]

    # Create figure with subplots
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, n_features, hspace=0.3, wspace=0.3)

    for feat_idx, feat_name in enumerate(feature_names):
        # Extract data for this feature
        actual_feat = actual[:, :, feat_idx].flatten()  # (n_samples * horizon,)
        preds_feat = quantile_predictions[:, :, feat_idx, :].reshape(
            -1, n_quantiles
        )  # (n_samples*horizon, n_quantiles)

        # Row 1: Calibration Plot (PIT histogram)
        ax1 = fig.add_subplot(gs[0, feat_idx])
        plot_calibration(ax1, actual_feat, preds_feat, quantile_levels, feat_name)

        # Row 2: Coverage vs Nominal Plot
        ax2 = fig.add_subplot(gs[1, feat_idx])
        plot_coverage_analysis(ax2, actual_feat, preds_feat, quantile_levels, feat_name)

        # Row 3: Interval Width Analysis
        ax3 = fig.add_subplot(gs[2, feat_idx])
        plot_interval_width(ax3, actual_feat, preds_feat, quantile_levels, feat_name)

    plt.suptitle(
        "Quantile Prediction Diagnostics", fontsize=16, fontweight="bold", y=0.995
    )

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved quantile diagnostics to {save_path}")
    else:
        plt.tight_layout()

    return fig


def plot_calibration(ax, actual, predictions, quantile_levels, feature_name):
    """
    Plot PIT (Probability Integral Transform) histogram for calibration.

    A well-calibrated model should have a uniform PIT distribution.
    """
    # Sort levels and predictions by quantile level so the bracketing
    # search below is well-defined for any caller-supplied ordering.
    levels = np.asarray(quantile_levels, dtype=float)
    order = np.argsort(levels)
    levels_sorted = levels[order]
    preds_sorted = np.asarray(predictions)[:, order]
    # Enforce monotonicity per-sample — small quantile heads occasionally
    # produce crossing quantiles, which would make the bracket search
    # leave ``pit`` undefined and the divisor zero.
    preds_mono = np.maximum.accumulate(preds_sorted, axis=1)

    pit_values = []
    n_levels = len(levels_sorted)
    for i in range(len(actual)):
        quantiles = preds_mono[i, :]
        actual_val = actual[i]

        if actual_val <= quantiles[0]:
            pit = levels_sorted[0] / 2.0
        elif actual_val >= quantiles[-1]:
            pit = (1.0 + levels_sorted[-1]) / 2.0
        else:
            # Default fallback in case the bracket search misses (e.g. a
            # numerical equality edge): land on the upper end.
            pit = levels_sorted[-1]
            for j in range(n_levels - 1):
                if quantiles[j] <= actual_val <= quantiles[j + 1]:
                    denom = max(quantiles[j + 1] - quantiles[j], 1e-12)
                    alpha = (actual_val - quantiles[j]) / denom
                    pit = levels_sorted[j] + alpha * (
                        levels_sorted[j + 1] - levels_sorted[j]
                    )
                    break

        pit_values.append(pit)

    # Plot histogram
    ax.hist(
        pit_values,
        bins=20,
        density=True,
        alpha=0.7,
        color="steelblue",
        edgecolor="black",
    )
    ax.axhline(
        y=1.0, color="red", linestyle="--", linewidth=2, label="Perfect calibration"
    )
    ax.set_xlabel("PIT Value", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title(
        f"{feature_name}: PIT Histogram\n(Should be uniform if calibrated)",
        fontsize=10,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(alpha=0.3)


def plot_coverage_analysis(ax, actual, predictions, quantile_levels, feature_name):
    """
    Plot empirical coverage vs nominal coverage.

    Shows if prediction intervals contain the actual values at the expected rate.
    """
    # Sort by quantile level so the lower/upper pairing below is the
    # mirror around the median regardless of caller ordering. Asymmetric
    # quantile sets are still plotted, just paired by index from each end.
    levels = np.asarray(quantile_levels, dtype=float)
    order = np.argsort(levels)
    levels_sorted = levels[order]
    preds_sorted = np.asarray(predictions)[:, order]

    empirical_coverages = []
    nominal_coverages = []
    median_idx = len(levels_sorted) // 2

    for lower_idx in range(median_idx):
        upper_idx = len(levels_sorted) - 1 - lower_idx

        lower_quantile = preds_sorted[:, lower_idx]
        upper_quantile = preds_sorted[:, upper_idx]

        # Count how many actuals fall within interval
        in_interval = (actual >= lower_quantile) & (actual <= upper_quantile)
        empirical_coverage = np.mean(in_interval) * 100

        # Nominal coverage
        nominal_coverage = (levels_sorted[upper_idx] - levels_sorted[lower_idx]) * 100

        empirical_coverages.append(empirical_coverage)
        nominal_coverages.append(nominal_coverage)

    # Plot
    ax.scatter(
        nominal_coverages,
        empirical_coverages,
        s=100,
        alpha=0.7,
        color="steelblue",
        edgecolors="black",
        linewidths=1.5,
    )
    ax.plot([0, 100], [0, 100], "r--", linewidth=2, label="Perfect calibration")

    # Add tolerance bands (±5%)
    x_range = np.array([0, 100])
    ax.fill_between(
        x_range,
        x_range - 5,
        x_range + 5,
        alpha=0.2,
        color="green",
        label="±5% tolerance",
    )

    ax.set_xlabel("Nominal Coverage (%)", fontsize=10)
    ax.set_ylabel("Empirical Coverage (%)", fontsize=10)
    ax.set_title(
        f"{feature_name}: Coverage Reliability\n(Points should align with red line)",
        fontsize=10,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)


def plot_interval_width(ax, actual, predictions, quantile_levels, feature_name):
    """
    Plot prediction interval widths.

    Shows sharpness of predictions - narrower is better if calibrated.
    """
    # Same sort-by-level guard as plot_coverage_analysis — paired by
    # index from each end of the sorted set.
    levels = np.asarray(quantile_levels, dtype=float)
    order = np.argsort(levels)
    levels_sorted = levels[order]
    preds_sorted = np.asarray(predictions)[:, order]
    median_idx = len(levels_sorted) // 2

    interval_names = []
    interval_widths = []

    for lower_idx in range(median_idx):
        upper_idx = len(levels_sorted) - 1 - lower_idx

        lower_quantile = preds_sorted[:, lower_idx]
        upper_quantile = preds_sorted[:, upper_idx]

        width = upper_quantile - lower_quantile
        coverage = (levels_sorted[upper_idx] - levels_sorted[lower_idx]) * 100

        interval_names.append(f"{coverage:.0f}%")
        interval_widths.append(width)

    # Create box plots
    positions = np.arange(len(interval_names))
    bp = ax.boxplot(
        interval_widths,
        positions=positions,
        widths=0.6,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        boxprops=dict(facecolor="lightblue", alpha=0.7),
        medianprops=dict(color="red", linewidth=2),
        meanprops=dict(color="green", linewidth=2, linestyle="--"),
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(interval_names)
    ax.set_xlabel("Prediction Interval", fontsize=10)
    ax.set_ylabel("Interval Width (Denormalized Units)", fontsize=10)
    ax.set_title(
        f"{feature_name}: Prediction Interval Sharpness\n(Narrower = sharper, if calibrated)",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)

    # Add legend for box plot elements
    ax.legend([bp["medians"][0], bp["means"][0]], ["Median", "Mean"], loc="upper left")


def compute_calibration_metrics(
    actual: np.ndarray, quantile_predictions: np.ndarray, quantile_levels: List[float]
) -> dict:
    """
    Compute numerical calibration metrics.

    Returns:
        Dictionary with calibration metrics
    """
    n_samples, horizon, n_features, n_quantiles = quantile_predictions.shape

    metrics = {"feature_metrics": []}

    for feat_idx in range(n_features):
        actual_feat = actual[:, :, feat_idx].flatten()
        preds_feat = quantile_predictions[:, :, feat_idx, :].reshape(-1, n_quantiles)

        # Compute coverage errors
        median_idx = len(quantile_levels) // 2
        coverage_errors = []

        for lower_idx in range(median_idx):
            upper_idx = len(quantile_levels) - 1 - lower_idx

            lower_quantile = preds_feat[:, lower_idx]
            upper_quantile = preds_feat[:, upper_idx]

            in_interval = (actual_feat >= lower_quantile) & (
                actual_feat <= upper_quantile
            )
            empirical = np.mean(in_interval)
            nominal = quantile_levels[upper_idx] - quantile_levels[lower_idx]

            coverage_errors.append(abs(empirical - nominal))

        metrics["feature_metrics"].append(
            {
                "feature_idx": feat_idx,
                "mean_coverage_error": np.mean(coverage_errors),
                "max_coverage_error": np.max(coverage_errors),
            }
        )

    return metrics
