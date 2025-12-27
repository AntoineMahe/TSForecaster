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
    compute_prediction_metrics,
)

from .report_generator import PredictionReportGenerator, generate_prediction_report

from .distributional_plots import (
    plot_fan_chart,
    plot_multi_step_fan_chart,
    compute_coverage_statistics,
    print_coverage_statistics,
)

from .enhanced_plots import plot_architecture_diagram

# Standard library imports
import sys
from pathlib import Path

# Third-party imports
import numpy as np

# Import old visualize.py functions for backward compatibility
sys.path.insert(0, str(Path(__file__).parent.parent))
from visualize import plot_predictions, plot_loss_landscape, quick_analysis  # noqa: E402

__all__ = [
    # New prediction plotting functions
    "plot_single_step_predictions",
    "plot_multi_step_trajectories",
    "plot_error_analysis",
    "plot_horizon_performance",
    "plot_prediction_intervals",
    "compute_prediction_metrics",
    # Report generation
    "PredictionReportGenerator",
    "generate_prediction_report",
    # Distributional plotting
    "plot_fan_chart",
    "plot_multi_step_fan_chart",
    "compute_coverage_statistics",
    "print_coverage_statistics",
    # Architecture visualization
    "plot_architecture_diagram",
    # Backward compatibility
    "plot_predictions",
    "plot_loss_landscape",
    "quick_analysis",
    # Main interface functions
    "analyze_predictions",
    "generate_report",
]


def validate_and_fix_timestamps(
    timestamps, data_length, logger, context="visualization"
):
    """
    Validate and fix timestamps to ensure they match data length.

    This function is critical for preventing shape mismatch errors in visualizations.

    Args:
        timestamps: Array of timestamps or None
        data_length: Expected length of data
        logger: Logger instance
        context: Context string for error messages

    Returns:
        Valid timestamps array or None if validation fails
    """
    if timestamps is None:
        return None

    try:
        timestamps = np.asarray(timestamps)

        # Check shape
        if len(timestamps.shape) != 1:
            logger.warning(
                f"{context}: Timestamps must be 1D, got shape {timestamps.shape}. "
                "Disabling timestamps."
            )
            return None

        # Check length match
        if len(timestamps) == data_length:
            return timestamps
        elif len(timestamps) > data_length:
            # Slice from end (windowing removes samples from beginning)
            timestamps_fixed = timestamps[-data_length:]
            logger.info(
                f"{context}: Adjusted timestamps from {len(timestamps)} to {data_length} "
                "(trimmed excess from beginning)"
            )
            return timestamps_fixed
        else:
            # Not enough timestamps
            logger.warning(
                f"{context}: Timestamps ({len(timestamps)}) < data ({data_length}). "
                "Disabling timestamps."
            )
            return None

    except Exception as e:
        logger.warning(
            f"{context}: Failed to validate timestamps: {e}. Disabling timestamps."
        )
        return None


def safe_plot(plot_func, plot_name, logger, *args, **kwargs):
    """
    Safely execute a plotting function with error handling.

    Args:
        plot_func: Function to call
        plot_name: Name of the plot for error messages
        logger: Logger instance
        *args, **kwargs: Arguments to pass to plot_func

    Returns:
        tuple: (success: bool, result: Any, error_msg: str or None)
    """
    try:
        result = plot_func(*args, **kwargs)
        logger.info(f"✓ Generated {plot_name}")
        return True, result, None
    except Exception as e:
        import traceback

        error_msg = f"Failed to generate {plot_name}: {str(e)}"
        traceback_str = traceback.format_exc()
        logger.error(f"✗ {error_msg}")
        logger.debug(f"Traceback:\n{traceback_str}")
        return False, None, error_msg


def analyze_predictions(
    model,
    test_dataset,
    experiment_name: str,
    output_dir,
    feature_names=None,
    denormalize_fn=None,
    save_html_report=True,
    model_config=None,
    training_config=None,
    data_config=None,
    timestamps_data=None,
    input_sequence_length=None,
    data_statistics=None,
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
        model_config: Model architecture configuration for model card
        training_config: Training parameters for model card
        timestamps_data: Timestamps for x-axis
        input_sequence_length: Length of input sequence for context plots
        data_statistics: Dataset statistics (sample counts, date ranges)

    Returns:
        Dictionary with metrics and paths to generated files
    """
    import numpy as np
    from pathlib import Path

    output_dir = Path(output_dir) / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect predictions and inputs
    all_inputs = []
    all_actual = []
    all_predicted = []

    for x_batch, y_batch in test_dataset:
        pred_batch = model(x_batch, training=False)

        # Handle multi-granularity models (dict inputs)
        if isinstance(x_batch, dict):
            # For multi-granularity, use the base granularity (first key, typically '5m')
            # This provides the historical context for visualization
            base_granularity = list(x_batch.keys())[0]
            all_inputs.append(x_batch[base_granularity].numpy())
        else:
            all_inputs.append(x_batch.numpy())

        all_actual.append(y_batch.numpy())
        all_predicted.append(pred_batch.numpy())

    # Concatenate inputs (works for both single and multi-granularity)
    inputs = np.concatenate(all_inputs, axis=0)

    actual = np.concatenate(all_actual, axis=0)
    predicted = np.concatenate(all_predicted, axis=0)

    import logging

    logger = logging.getLogger(__name__)
    logger.info(
        f"Raw predictions: actual shape={actual.shape}, predicted shape={predicted.shape}"
    )

    # Validate and adjust timestamps to match actual prediction count
    timestamps_data = validate_and_fix_timestamps(
        timestamps_data,
        data_length=actual.shape[0],
        logger=logger,
        context="analyze_predictions",
    )

    # Detect if distributional model (has quantile dimension)
    # Distributional: (samples, horizon, features, n_quantiles)
    # Point estimate: (samples, horizon, features)
    is_distributional = len(predicted.shape) == 4
    quantiles_data = None

    if is_distributional:
        logger.info(
            f"Distributional model detected with {predicted.shape[-1]} quantiles"
        )
        # Store full quantile predictions for distributional plots
        quantiles_data = predicted.copy()

        # Extract median quantile for point estimate plots
        # Assume quantiles are symmetric around 0.5
        median_idx = predicted.shape[-1] // 2
        predicted = predicted[:, :, :, median_idx]
        logger.info(
            f"Extracted median quantile (index {median_idx}) for point plots: shape={predicted.shape}"
        )

    # Denormalize if function provided
    if denormalize_fn is not None:
        inputs = denormalize_fn(inputs)
        actual = denormalize_fn(actual)
        predicted = denormalize_fn(predicted)
        if quantiles_data is not None:
            # Denormalize all quantiles
            # Shape: (samples, horizon, features, n_quantiles)
            # Need to reshape to (samples * horizon * n_quantiles, features), denormalize, then reshape back
            original_shape = quantiles_data.shape
            n_quantiles = original_shape[-1]
            n_features = original_shape[-2]

            # Move quantiles to second-to-last position: (samples, horizon, n_quantiles, features)
            quantiles_transposed = np.transpose(quantiles_data, (0, 1, 3, 2))
            # Reshape to (samples * horizon * n_quantiles, features)
            quantiles_flat = quantiles_transposed.reshape(-1, n_features)
            # Denormalize
            quantiles_denorm = denormalize_fn(quantiles_flat)
            # Reshape back to (samples, horizon, n_quantiles, features)
            quantiles_reshaped = quantiles_denorm.reshape(
                original_shape[0], original_shape[1], n_quantiles, n_features
            )
            # Transpose back to (samples, horizon, features, n_quantiles)
            quantiles_data = np.transpose(quantiles_reshaped, (0, 1, 3, 2))

    # Determine if single-step or multi-step
    # Shape: (samples, features), (samples, 1, features), or (samples, horizon, features)
    is_multi_step = len(actual.shape) == 3 and actual.shape[1] > 1

    logger.info(
        f"Visualization: actual shape={actual.shape}, predicted shape={predicted.shape}, is_multi_step={is_multi_step}, is_distributional={is_distributional}"
    )

    # Track which plots were successfully generated
    successful_plots = []
    failed_plots = []

    # Generate plots with error handling
    if is_multi_step:
        # Enhanced multi-step prediction with historical context
        from visualization.enhanced_plots import (
            plot_multistep_with_context,
            plot_multiple_samples_enhanced,
        )

        # Infer quantile levels if distributional
        quantile_levels = None
        if is_distributional and quantiles_data is not None:
            n_quantiles = quantiles_data.shape[-1]
            if n_quantiles == 5:
                quantile_levels = [0.1, 0.25, 0.5, 0.75, 0.9]
            elif n_quantiles == 3:
                quantile_levels = [0.1, 0.5, 0.9]
            else:
                quantile_levels = np.linspace(0.1, 0.9, n_quantiles).tolist()

        # Generate enhanced context plot for best sample
        plot_multistep_with_context(
            input_sequence=inputs,
            actual_future=actual,
            predicted_future=predicted,
            quantiles_future=quantiles_data,
            quantile_levels=quantile_levels,
            timestamps=timestamps_data,
            feature_names=feature_names,
            sample_idx=0,
            save_path=output_dir / "enhanced_prediction_with_context.png",
        )

        # Generate multiple samples overview
        # Create timestamp list (same timestamps for all samples since they share time grid structure)
        timestamps_list_for_samples = None
        if timestamps_data is not None:
            # Each sample needs its own timestamp array (though they're typically the same structure)
            timestamps_list_for_samples = [
                timestamps_data for _ in range(min(6, inputs.shape[0]))
            ]

        plot_multiple_samples_enhanced(
            input_sequence=inputs,
            actual_future=actual,
            predicted_future=predicted,
            quantiles_future=quantiles_data,
            quantile_levels=quantile_levels,
            timestamps_list=timestamps_list_for_samples,
            feature_names=feature_names,
            num_samples=6,
            save_path=output_dir / "multi_sample_overview.png",
        )

        # Keep original trajectory plot for compatibility
        plot_multi_step_trajectories(
            actual,
            predicted,
            feature_names=feature_names,
            num_examples=6,
            save_path=output_dir / "multi_step_predictions.png",
            show=False,
        )

        plot_horizon_performance(
            actual,
            predicted,
            feature_names=feature_names,
            save_path=output_dir / "horizon_performance.png",
            show=False,
        )
    else:
        # Single-step prediction plots
        plot_single_step_predictions(
            actual,
            predicted,
            feature_names=feature_names,
            save_path=output_dir / "single_step_predictions.png",
            show=False,
            timestamps=timestamps_data,
        )

        # Only show prediction intervals for distributional models
        # Point estimate models don't output uncertainty, so empirical intervals are meaningless
        if is_distributional and quantiles_data is not None:
            plot_prediction_intervals(
                actual,
                predicted,
                feature_names=feature_names,
                save_path=output_dir / "prediction_intervals.png",
                show=False,
                timestamps=timestamps_data,
            )

    # Always generate error analysis
    plot_error_analysis(
        actual,
        predicted,
        feature_names=feature_names,
        save_path=output_dir / "error_analysis.png",
        show=False,
        timestamps=timestamps_data,
    )

    # Distributional-specific plots
    if is_distributional and quantiles_data is not None:
        logger.info("Generating distributional visualizations (fan charts)...")

        # Infer quantile levels (assuming symmetric around 0.5)
        n_quantiles = quantiles_data.shape[-1]
        if n_quantiles == 5:
            quantile_levels = [0.1, 0.25, 0.5, 0.75, 0.9]
        elif n_quantiles == 3:
            quantile_levels = [0.1, 0.5, 0.9]
        else:
            # Generic symmetric quantiles
            quantile_levels = np.linspace(0.1, 0.9, n_quantiles).tolist()

        logger.info(f"Using quantile levels: {quantile_levels}")

        # Multi-step fan chart
        if is_multi_step:
            # Transform data: (samples, horizon, features, quantiles) -> List[horizon] of (samples, features, quantiles)
            horizon = quantiles_data.shape[1]
            multi_step_preds = [quantiles_data[:, h, :, :] for h in range(horizon)]

            plot_multi_step_fan_chart(
                actual=actual,
                multi_step_quantile_predictions=multi_step_preds,
                quantile_levels=quantile_levels,
                feature_names=feature_names,
                max_examples=6,
                save_path=output_dir / "distributional_fan_chart.png",
            )
        else:
            # Single-step: (samples, features, quantiles)
            # The plot_fan_chart expects (n_samples, n_features, n_quantiles)
            plot_fan_chart(
                actual=actual.squeeze() if len(actual.shape) == 3 else actual,
                quantile_predictions=quantiles_data.squeeze()
                if len(quantiles_data.shape) == 4
                else quantiles_data,
                quantile_levels=quantile_levels,
                feature_names=feature_names,
                time_index=timestamps_data,
                save_path=output_dir / "distributional_fan_chart.png",
            )

        # Generate quantile diagnostics (calibration, coverage, sharpness)
        logger.info("Generating quantile diagnostics...")
        from visualization.quantile_diagnostics import plot_quantile_diagnostics

        plot_quantile_diagnostics(
            actual=actual,
            quantile_predictions=quantiles_data,
            quantile_levels=quantile_levels,
            feature_names=feature_names,
            save_path=output_dir / "quantile_diagnostics.png",
        )

        # Compute and print coverage statistics
        # Reshape multi-step data for coverage computation
        if is_multi_step:
            # Flatten horizon dimension: (samples, horizon, features, quantiles) -> (samples*horizon, features, quantiles)
            actual_flat = actual.reshape(-1, actual.shape[-1])
            quantiles_flat = quantiles_data.reshape(
                -1, quantiles_data.shape[-2], quantiles_data.shape[-1]
            )
            coverage_stats = compute_coverage_statistics(
                actual_flat, quantiles_flat, quantile_levels
            )
        else:
            # Single-step: squeeze horizon dimension if present
            # From (samples, 1, features) -> (samples, features)
            # From (samples, 1, features, quantiles) -> (samples, features, quantiles)
            actual_squeezed = (
                actual.squeeze(axis=1) if len(actual.shape) == 3 else actual
            )
            quantiles_squeezed = (
                quantiles_data.squeeze(axis=1)
                if len(quantiles_data.shape) == 4
                else quantiles_data
            )
            coverage_stats = compute_coverage_statistics(
                actual_squeezed, quantiles_squeezed, quantile_levels
            )

        logger.info("Coverage Statistics:")
        print_coverage_statistics(coverage_stats)

        # Save coverage stats to metrics
        with open(output_dir / "distributional_coverage.txt", "w") as f:
            f.write("Distributional Model Coverage Statistics\n")
            f.write("=" * 50 + "\n\n")
            for key, value in coverage_stats.items():
                if isinstance(value, (int, float)):
                    f.write(f"{key}: {value:.4f}\n")
                else:
                    f.write(f"{key}: {value}\n")

    # Store coverage stats to pass to report later
    stored_coverage_stats = (
        coverage_stats if is_distributional and "coverage_stats" in locals() else None
    )

    # Compute metrics
    metrics = compute_prediction_metrics(actual, predicted, feature_names)

    # Save metrics to text file
    metrics_text = f"Experiment: {experiment_name}\n"
    metrics_text += "=" * 50 + "\n\n"
    for key, value in metrics.items():
        metrics_text += f"{key}: {value:.6f}\n"

    with open(output_dir / "metrics.txt", "w") as f:
        f.write(metrics_text)

    result = {
        "metrics": metrics,
        "output_dir": output_dir,
        "plots": {"error_analysis": output_dir / "error_analysis.png"},
    }

    if is_multi_step:
        result["plots"]["multi_step"] = output_dir / "multi_step_predictions.png"
        result["plots"]["horizon"] = output_dir / "horizon_performance.png"
        result["plots"]["enhanced_context"] = (
            output_dir / "enhanced_prediction_with_context.png"
        )
        result["plots"]["multi_sample"] = output_dir / "multi_sample_overview.png"
    else:
        result["plots"]["single_step"] = output_dir / "single_step_predictions.png"
        result["plots"]["intervals"] = output_dir / "prediction_intervals.png"

    # Add distributional plots if available
    if is_distributional:
        result["plots"]["fan_chart"] = output_dir / "distributional_fan_chart.png"
        result["plots"]["coverage"] = output_dir / "distributional_coverage.txt"
        result["is_distributional"] = True
        # Add coverage stats for report
        if stored_coverage_stats is not None:
            result["coverage_stats"] = stored_coverage_stats

    # Generate architecture diagram with CORRECT information
    architecture_diagram_path = None
    if model is not None and model_config is not None:
        logger.info("Generating model architecture diagram...")
        architecture_diagram_path = output_dir / "architecture_diagram.png"

        # Get actual granularities from data_config, not hardcoded defaults
        actual_granularities = (
            data_config.get("granularities", ["1m", "1h", "1d"])
            if data_config
            else model_config.get("granularities", ["1m", "1h", "1d"])
        )
        actual_steps = (
            data_config.get("steps_per_granularity", {}) if data_config else {}
        )

        # Create enhanced config for diagram with actual data
        # CRITICAL: forecast_horizon and target_columns are in data_config, not model_config
        diagram_model_config = {
            **model_config,
            "granularities": actual_granularities,
            "forecast_horizon": (
                data_config.get("forecast_horizon", 5)
                if data_config
                else model_config.get("forecast_horizon", 5)
            ),
            "target_columns": (
                data_config.get("target_columns", ["close"])
                if data_config
                else model_config.get("target_columns", ["close"])
            ),
        }
        diagram_training_config = (
            {
                **training_config,
                "granularities": actual_granularities,
                "steps_per_granularity": actual_steps,
            }
            if training_config
            else {}
        )

        # Use the visual diagram function with correct data
        from visualization.enhanced_plots import plot_architecture_diagram

        plot_architecture_diagram(
            model_config=diagram_model_config,
            training_config=diagram_training_config,
            save_path=architecture_diagram_path,
        )

        result["plots"]["architecture"] = architecture_diagram_path
        logger.info(
            f"✓ Model architecture diagram saved to {architecture_diagram_path}"
        )

    # Generate detailed model card if config provided
    if model_config is not None and training_config is not None:
        from visualization.enhanced_plots import create_model_card

        logger.info("Generating detailed model card...")
        model_card_path = output_dir / f"{experiment_name}_model_card.html"

        # Calculate total trainable parameters if model is available
        if model is not None:
            total_params = sum([np.prod(v.shape) for v in model.trainable_variables])
            model_config_with_params = {
                **model_config,
                "total_parameters": int(total_params),
            }
        else:
            model_config_with_params = model_config

        create_model_card(
            experiment_id=experiment_name,
            model_config=model_config_with_params,
            training_config=training_config,
            data_config=data_config,
            metrics=metrics,
            output_path=model_card_path,
        )
        result["model_card"] = model_card_path
        logger.info(f"✓ Model card saved to {model_card_path}")

    # Generate HTML report
    if save_html_report:
        # Build metadata for report with model info
        report_metadata = {
            "is_distributional": is_distributional,
            "n_quantiles": quantiles_data.shape[-1]
            if quantiles_data is not None
            else None,
        }
        # Extract model type from config if available
        if model_config is not None:
            report_metadata["model_type"] = model_config.get("model_type", "Unknown")

        # Add data statistics to metadata
        if data_statistics is not None:
            report_metadata["data_statistics"] = data_statistics

        # Add coverage statistics for distributional models
        if is_distributional and "coverage_stats" in result:
            report_metadata["coverage_stats"] = result["coverage_stats"]

        report_path = generate_report(
            experiment_name=experiment_name,
            actual=actual,
            predicted=predicted,
            output_dir=output_dir,
            feature_names=feature_names,
            metadata=report_metadata,
            model_config=model_config,
            training_config=training_config,
            data_config=data_config,
            timestamps_data=timestamps_data,
        )
        result["html_report"] = report_path

    return result


def generate_report(
    experiment_name: str,
    actual,
    predicted,
    output_dir,
    feature_names=None,
    metadata=None,
    model_config=None,
    training_config=None,
    data_config=None,
    timestamps_data=None,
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
        model_config: Model architecture configuration (optional)
        training_config: Training parameters (optional)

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
        metadata=metadata,
        model_config=model_config,
        training_config=training_config,
        data_config=data_config,
        timestamps_data=timestamps_data,
    )
