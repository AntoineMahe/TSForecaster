#!/usr/bin/env python3
"""
Simple visualization utilities for time-series forecasting.

Easy-to-use functions for plotting predictions, losses, and analysis.
"""

import logging
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def plot_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
    title: str = "Predictions vs Actual",
    save_path: Path | None = None,
    show: bool = True,
    max_points: int = 500,
):
    """
    Plot actual vs predicted values.

    Args:
        actual: Actual values (timesteps,)
        predicted: Predicted values (timesteps,)
        title: Plot title
        save_path: Path to save figure (optional)
        show: Whether to display the plot
        max_points: Maximum number of points to plot (for performance)
    """
    # Flatten if needed
    actual = actual.flatten()
    predicted = predicted.flatten()

    # Subsample if too many points
    if len(actual) > max_points:
        indices = np.linspace(0, len(actual) - 1, max_points, dtype=int)
        actual = actual[indices]
        predicted = predicted[indices]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Top: Actual vs Predicted
    ax1.plot(actual, label="Actual", linewidth=1.5, alpha=0.8)
    ax1.plot(predicted, label="Predicted", linewidth=1.5, alpha=0.8)
    ax1.set_title(title, fontsize=14, fontweight="bold")
    ax1.set_xlabel("Time Step")
    ax1.set_ylabel("Value")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Bottom: Prediction Error
    error = actual - predicted
    ax2.plot(error, label="Error", color="red", linewidth=1, alpha=0.8)
    ax2.axhline(y=0, color="black", linestyle="--", linewidth=0.8)
    ax2.fill_between(range(len(error)), error, 0, alpha=0.3, color="red")
    ax2.set_title("Prediction Error", fontsize=12)
    ax2.set_xlabel("Time Step")
    ax2.set_ylabel("Error")
    ax2.grid(True, alpha=0.3)

    # Add metrics
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    ax2.text(
        0.02,
        0.98,
        f"MAE: {mae:.6f}\nRMSE: {rmse:.6f}",
        transform=ax2.transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        fontsize=10,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_multi_step_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
    num_examples: int = 4,
    title: str = "Multi-Step Predictions",
    save_path: Path | None = None,
    show: bool = True,
):
    """
    Plot multiple examples of multi-step predictions.

    Args:
        actual: Actual values (batch, horizon, 1)
        predicted: Predicted values (batch, horizon, 1)
        num_examples: Number of examples to plot
        title: Plot title
        save_path: Path to save figure
        show: Whether to display
    """
    # Ensure correct shape
    if len(actual.shape) == 3:
        actual = actual.squeeze(-1)  # (batch, horizon)
    if len(predicted.shape) == 3:
        predicted = predicted.squeeze(-1)

    num_examples = min(num_examples, len(actual))
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i in range(num_examples):
        ax = axes[i]
        horizon = actual.shape[1]

        ax.plot(
            range(horizon),
            actual[i],
            "o-",
            label="Actual",
            linewidth=2,
            markersize=6,
            alpha=0.8,
        )
        ax.plot(
            range(horizon),
            predicted[i],
            "s-",
            label="Predicted",
            linewidth=2,
            markersize=6,
            alpha=0.8,
        )

        ax.set_title(f"Example {i + 1}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Forecast Horizon")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add MAE for this example
        mae = np.mean(np.abs(actual[i] - predicted[i]))
        ax.text(
            0.98,
            0.02,
            f"MAE: {mae:.6f}",
            transform=ax.transAxes,
            horizontalalignment="right",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.7),
            fontsize=9,
        )

    plt.suptitle(title, fontsize=16, fontweight="bold", y=1.00)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_training_history(
    history_file: Path,
    metrics: list[str] | None = None,
    save_path: Path | None = None,
    show: bool = True,
):
    """
    Plot training history from TensorBoard event files or CSV.

    Args:
        history_file: Path to history CSV or TensorBoard logs
        metrics: Metrics to plot
        save_path: Path to save figure
        show: Whether to display
    """
    # TODO: Implement TensorBoard event file parsing
    # For now, support CSV format
    if history_file.suffix == ".csv":
        df = pd.read_csv(history_file)
    else:
        logger.warning(
            "TensorBoard event parsing not yet implemented. Use CSV for now."
        )
        return None

    if metrics is None:
        metrics = ["loss", "mae"]

    num_metrics = len(metrics)
    fig, axes = plt.subplots(num_metrics, 1, figsize=(12, 4 * num_metrics))

    if num_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics, strict=False):
        train_col = f"train_{metric}"
        val_col = f"val_{metric}"

        if train_col in df.columns:
            ax.plot(df["epoch"], df[train_col], label=f"Train {metric}", linewidth=2)
        if val_col in df.columns:
            ax.plot(df["epoch"], df[val_col], label=f"Val {metric}", linewidth=2)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{metric.upper()} over Training", fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_loss_landscape(
    train_losses: np.ndarray,
    val_losses: np.ndarray,
    title: str = "Loss Landscape",
    save_path: Path | None = None,
    show: bool = True,
):
    """
    Simple plot of train vs validation loss over epochs.

    Args:
        train_losses: Training losses per epoch
        val_losses: Validation losses per epoch
        title: Plot title
        save_path: Path to save figure
        show: Whether to display
    """
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        epochs,
        train_losses,
        "o-",
        label="Training Loss",
        linewidth=2,
        markersize=4,
        alpha=0.8,
    )
    ax.plot(
        epochs,
        val_losses,
        "s-",
        label="Validation Loss",
        linewidth=2,
        markersize=4,
        alpha=0.8,
    )

    # Mark best validation loss
    best_epoch = np.argmin(val_losses) + 1
    best_loss = np.min(val_losses)
    ax.plot(best_epoch, best_loss, "r*", markersize=15, label="Best Model")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Add text annotation for best model
    ax.annotate(
        f"Best: Epoch {best_epoch}\nLoss: {best_loss:.6f}",
        xy=(best_epoch, best_loss),
        xytext=(10, 20),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.7),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
        fontsize=10,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def quick_analysis(
    model,
    test_dataset,
    experiment_name: str,
    result_dir: Path,
    denormalize_fn: Callable | None = None,
):
    """
    Quick analysis with multiple plots saved to result directory.

    Args:
        model: Trained model
        test_dataset: Test tf.data.Dataset
        experiment_name: Name of experiment
        result_dir: Directory to save plots
        denormalize_fn: Optional function to denormalize predictions
    """

    result_dir = Path(result_dir) / experiment_name
    result_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Running quick analysis for {experiment_name}")
    logger.info(f"Results will be saved to {result_dir}")

    # Collect predictions
    all_actual = []
    all_predicted = []

    for x_batch, y_batch in test_dataset:
        pred_batch = model(x_batch, training=False)
        all_actual.append(y_batch.numpy())
        all_predicted.append(pred_batch.numpy())

    actual = np.concatenate(all_actual, axis=0)
    predicted = np.concatenate(all_predicted, axis=0)

    logger.info(f"Collected {len(actual)} predictions")

    # Denormalize if function provided
    if denormalize_fn is not None:
        actual = denormalize_fn(actual)
        predicted = denormalize_fn(predicted)

    # Plot 1: Overall predictions (flatten if single-step)
    if actual.shape[1] == 1:
        plot_predictions(
            actual.flatten(),
            predicted.flatten(),
            title=f"{experiment_name} - Predictions vs Actual",
            save_path=result_dir / "predictions.png",
            show=False,
        )
    else:
        # Multi-step: plot examples
        plot_multi_step_predictions(
            actual,
            predicted,
            num_examples=4,
            title=f"{experiment_name} - Multi-Step Predictions",
            save_path=result_dir / "multi_step_predictions.png",
            show=False,
        )

    # Plot 2: Scatter plot (actual vs predicted)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(actual.flatten(), predicted.flatten(), alpha=0.5, s=10)

    # Perfect prediction line
    min_val = min(actual.min(), predicted.min())
    max_val = max(actual.max(), predicted.max())
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        label="Perfect Prediction",
    )

    ax.set_xlabel("Actual", fontsize=12)
    ax.set_ylabel("Predicted", fontsize=12)
    ax.set_title(f"{experiment_name} - Scatter Plot", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    plt.savefig(result_dir / "scatter.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Compute and save metrics
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-8))) * 100

    metrics_text = f"""
Experiment: {experiment_name}
=================================

Metrics:
--------
MAE:   {mae:.6f}
RMSE:  {rmse:.6f}
MAPE:  {mape:.2f}%

Dataset:
--------
Test samples: {len(actual)}
Forecast horizon: {actual.shape[1]}
    """

    with open(result_dir / "metrics.txt", "w") as f:
        f.write(metrics_text)

    logger.info("Analysis complete!")
    logger.info(f"  MAE: {mae:.6f}")
    logger.info(f"  RMSE: {rmse:.6f}")
    logger.info(f"  Plots saved to {result_dir}")

    return {"mae": mae, "rmse": rmse, "mape": mape, "result_dir": result_dir}


if __name__ == "__main__":
    """Demo of visualization tools."""
    print("Visualization Tools Demo")
    print("=" * 50)

    # Generate demo data
    t = np.linspace(0, 10, 200)
    actual = np.sin(t) + np.random.normal(0, 0.1, len(t))
    predicted = np.sin(t) + np.random.normal(0, 0.15, len(t))

    # Demo single-step prediction plot
    plot_predictions(
        actual,
        predicted,
        title="Demo: Single-Step Predictions",
        save_path=Path("demo_predictions.png"),
        show=False,
    )

    # Demo multi-step
    actual_multi = np.random.randn(10, 5)
    predicted_multi = actual_multi + np.random.randn(10, 5) * 0.2

    plot_multi_step_predictions(
        actual_multi,
        predicted_multi,
        title="Demo: Multi-Step Predictions",
        save_path=Path("demo_multi_step.png"),
        show=False,
    )

    # Demo loss landscape
    train_losses = 1.0 / (np.arange(1, 21) + 1) + np.random.randn(20) * 0.01
    val_losses = 1.0 / (np.arange(1, 21) + 1) + np.random.randn(20) * 0.02

    plot_loss_landscape(
        train_losses,
        val_losses,
        title="Demo: Training History",
        save_path=Path("demo_loss.png"),
        show=False,
    )

    print("Demo plots saved:")
    print("  - demo_predictions.png")
    print("  - demo_multi_step.png")
    print("  - demo_loss.png")
