#!/usr/bin/env python3
"""
Visualization Package for TSForecaster Time-Series Forecasting.

Provides comprehensive visualization tools for:
- Real-time training monitoring (Grafana/Prometheus)
- Post-training prediction analysis (static plots)
- HTML report generation

Usage:
    from visualization import analyze_predictions, generate_report

    # Quick analysis with all plots
    analyze_predictions(
        model, test_dataset,
        experiment_name="my_experiment",
        output_dir="results/",
        feature_names=["close", "volume"]
    )

    # Generate HTML report
    generate_report(
        experiment_name="my_experiment",
        actual=actual_values,
        predicted=predicted_values,
        output_dir="results/",
        metadata={"model": "LSTM", "epochs": 100}
    )
"""

from .prediction_plots import (
    plot_single_step_predictions,
    plot_multi_step_trajectories,
    plot_error_analysis,
    plot_horizon_performance,
    plot_prediction_intervals,
    compute_prediction_metrics
)

from .report_generator import (
    PredictionReportGenerator,
    generate_prediction_report
)

from .distributional_plots import (
    plot_fan_chart,
    plot_multi_step_fan_chart,
    compute_coverage_statistics,
    print_coverage_statistics
)

# Import old visualize.py functions for backward compatibility
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from visualize import (
    plot_predictions,
    plot_loss_landscape,
    quick_analysis
)

__all__ = [
    # New prediction plotting functions
    'plot_single_step_predictions',
    'plot_multi_step_trajectories',
    'plot_error_analysis',
    'plot_horizon_performance',
    'plot_prediction_intervals',
    'compute_prediction_metrics',

    # Report generation
    'PredictionReportGenerator',
    'generate_prediction_report',

    # Distributional plotting
    'plot_fan_chart',
    'plot_multi_step_fan_chart',
    'compute_coverage_statistics',
    'print_coverage_statistics',

    # Backward compatibility
    'plot_predictions',
    'plot_loss_landscape',
    'quick_analysis',

    # Main interface functions
    'analyze_predictions',
    'generate_report'
]


def analyze_predictions(
    model,
    test_dataset,
    experiment_name: str,
    output_dir,
    feature_names=None,
    denormalize_fn=None,
    save_html_report=True
):
    """
    Comprehensive prediction analysis with all visualizations.

    Args:
        model: Trained TensorFlow model
        test_dataset: Test tf.data.Dataset
        experiment_name: Name of experiment
        output_dir: Directory to save outputs
        feature_names: List of feature names
        denormalize_fn: Optional denormalization function
        save_html_report: Whether to generate HTML report (default: True)

    Returns:
        Dictionary with metrics and paths to generated files
    """
    import tensorflow as tf
    import numpy as np
    from pathlib import Path

    output_dir = Path(output_dir) / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect predictions
    all_actual = []
    all_predicted = []

    for x_batch, y_batch in test_dataset:
        pred_batch = model(x_batch, training=False)
        all_actual.append(y_batch.numpy())
        all_predicted.append(pred_batch.numpy())

    actual = np.concatenate(all_actual, axis=0)
    predicted = np.concatenate(all_predicted, axis=0)

    # Denormalize if function provided
    if denormalize_fn is not None:
        actual = denormalize_fn(actual)
        predicted = denormalize_fn(predicted)

    # Determine if single-step or multi-step
    # Shape can be: (samples, features), (samples, 1, features), or (samples, horizon, features)
    is_multi_step = len(actual.shape) == 3 and actual.shape[1] > 1

    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"Visualization: actual shape={actual.shape}, predicted shape={predicted.shape}, is_multi_step={is_multi_step}")

    # Generate plots
    if is_multi_step:
        # Multi-step prediction plots
        plot_multi_step_trajectories(
            actual, predicted,
            feature_names=feature_names,
            num_examples=6,
            save_path=output_dir / "multi_step_predictions.png",
            show=False
        )

        plot_horizon_performance(
            actual, predicted,
            feature_names=feature_names,
            save_path=output_dir / "horizon_performance.png",
            show=False
        )
    else:
        # Single-step prediction plots
        plot_single_step_predictions(
            actual, predicted,
            feature_names=feature_names,
            save_path=output_dir / "single_step_predictions.png",
            show=False
        )

        plot_prediction_intervals(
            actual, predicted,
            feature_names=feature_names,
            save_path=output_dir / "prediction_intervals.png",
            show=False
        )

    # Always generate error analysis
    plot_error_analysis(
        actual, predicted,
        feature_names=feature_names,
        save_path=output_dir / "error_analysis.png",
        show=False
    )

    # Compute metrics
    metrics = compute_prediction_metrics(actual, predicted, feature_names)

    # Save metrics to text file
    metrics_text = f"Experiment: {experiment_name}\n"
    metrics_text += "=" * 50 + "\n\n"
    for key, value in metrics.items():
        metrics_text += f"{key}: {value:.6f}\n"

    with open(output_dir / "metrics.txt", 'w') as f:
        f.write(metrics_text)

    result = {
        'metrics': metrics,
        'output_dir': output_dir,
        'plots': {
            'error_analysis': output_dir / "error_analysis.png"
        }
    }

    if is_multi_step:
        result['plots']['multi_step'] = output_dir / "multi_step_predictions.png"
        result['plots']['horizon'] = output_dir / "horizon_performance.png"
    else:
        result['plots']['single_step'] = output_dir / "single_step_predictions.png"
        result['plots']['intervals'] = output_dir / "prediction_intervals.png"

    # Generate HTML report
    if save_html_report:
        report_path = generate_report(
            experiment_name=experiment_name,
            actual=actual,
            predicted=predicted,
            output_dir=output_dir,
            feature_names=feature_names
        )
        result['html_report'] = report_path

    return result


def generate_report(
    experiment_name: str,
    actual,
    predicted,
    output_dir,
    feature_names=None,
    metadata=None
):
    """
    Generate HTML report for prediction analysis.

    Args:
        experiment_name: Name of experiment
        actual: Ground truth values
        predicted: Predicted values
        output_dir: Directory to save report
        feature_names: List of feature names
        metadata: Dictionary of experiment metadata

    Returns:
        Path to generated HTML report
    """
    from pathlib import Path

    output_dir = Path(output_dir)

    return generate_prediction_report(
        experiment_name=experiment_name,
        actual=actual,
        predicted=predicted,
        output_dir=output_dir,
        feature_names=feature_names,
        metadata=metadata
    )
