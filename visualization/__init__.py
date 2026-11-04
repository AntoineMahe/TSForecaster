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

# Standard library imports
import sys
from pathlib import Path

# Third-party imports
import numpy as np

from .distributional_plots import (
    compute_coverage_statistics,
    plot_fan_chart,
    plot_multi_step_fan_chart,
    print_coverage_statistics,
)
from .enhanced_plots import plot_architecture_diagram
from .prediction_plots import (
    compute_prediction_metrics,
    generate_autoregressive_predictions,
    plot_autoregressive_predictions,
    plot_error_analysis,
    plot_horizon_performance,
    plot_multi_step_trajectories,
    plot_prediction_intervals,
    plot_single_step_predictions,
)
from .report_generator import PredictionReportGenerator, generate_prediction_report

# Import old visualize.py functions for backward compatibility
sys.path.insert(0, str(Path(__file__).parent.parent))
from visualize import (  # noqa: E402
    plot_loss_landscape,
    plot_predictions,
    quick_analysis,
)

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
    # Helper functions for regenerate scripts
    "create_denormalization_function",
    "prepare_model_config",
    "prepare_training_config",
    "prepare_data_config",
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
                f"{context}: Adjusted timestamps from {len(timestamps)} to "
                f"{data_length} "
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
    from pathlib import Path

    import numpy as np

    output_dir = Path(output_dir) / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect predictions and a small input sample for context plots.
    # Inputs are only needed for a few visualization samples, so we avoid
    # accumulating the full test set (~3 GB for multi-granularity) by only
    # keeping the first batch.
    input_sample = None
    all_actual = []
    all_predicted = []

    for x_batch, y_batch in test_dataset:
        pred_batch = model(x_batch, training=False)

        # Keep only the first batch of inputs for context visualization
        if input_sample is None:
            if isinstance(x_batch, dict):
                base_granularity = list(x_batch.keys())[0]
                input_sample = x_batch[base_granularity].numpy()
            else:
                input_sample = x_batch.numpy()

        all_actual.append(y_batch.numpy())
        all_predicted.append(pred_batch.numpy())

    actual = np.concatenate(all_actual, axis=0)
    predicted = np.concatenate(all_predicted, axis=0)
    del all_actual, all_predicted

    import logging

    logger = logging.getLogger(__name__)
    logger.info(
        f"Raw predictions: actual shape={actual.shape}, predicted "
        f"shape={predicted.shape}"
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
        # Keep full quantile predictions; extract median as the point estimate.
        # Avoid .copy() — just reassign names so the original array stays as
        # quantiles_data.
        quantiles_data = predicted
        median_idx = predicted.shape[-1] // 2
        predicted = predicted[:, :, :, median_idx].copy()
        logger.info(
            f"Extracted median quantile (index {median_idx}) for point plots: "
            f"shape={predicted.shape}"
        )

    # Denormalize if function provided
    if denormalize_fn is not None:
        input_sample = denormalize_fn(input_sample)
        actual = denormalize_fn(actual)
        predicted = denormalize_fn(predicted)
        if quantiles_data is not None:
            # Denormalize all quantiles in-place where possible.
            # Shape: (samples, horizon, features, n_quantiles)
            original_shape = quantiles_data.shape
            n_quantiles = original_shape[-1]
            n_features = original_shape[-2]

            # Reshape: (samples, horizon, n_quantiles, features) -> flat -> denorm ->
            # reshape back
            quantiles_flat = np.transpose(quantiles_data, (0, 1, 3, 2)).reshape(
                -1, n_features
            )
            del quantiles_data
            quantiles_denorm = denormalize_fn(quantiles_flat)
            del quantiles_flat
            quantiles_data = np.transpose(
                quantiles_denorm.reshape(
                    original_shape[0], original_shape[1], n_quantiles, n_features
                ),
                (0, 1, 3, 2),
            )
            del quantiles_denorm

    # Determine if single-step or multi-step
    # Shape: (samples, features), (samples, 1, features), or (samples, horizon,
    # features)
    is_multi_step = len(actual.shape) == 3 and actual.shape[1] > 1

    logger.info(
        f"Visualization: actual shape={actual.shape}, predicted "
        f"shape={predicted.shape}, is_multi_step={is_multi_step}, "
        f"is_distributional={is_distributional}"
    )

    # Track which plots were successfully generated
    successful_plots = []
    failed_plots = []

    # Generate plots with error handling
    if is_multi_step:
        # Enhanced multi-step prediction with historical context
        from visualization.enhanced_plots import plot_multistep_with_context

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
            input_sequence=input_sample,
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
        # Create timestamp list (same timestamps for all samples since they share time
        # grid structure)
        timestamps_list_for_samples = None
        if timestamps_data is not None:
            # Each sample needs its own timestamp array (though they're typically the
            # same structure)
            timestamps_list_for_samples = [
                timestamps_data for _ in range(min(6, actual.shape[0]))
            ]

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
        # Point estimate models don't output uncertainty, so empirical intervals are
        # meaningless
        if is_distributional and quantiles_data is not None:
            plot_prediction_intervals(
                actual,
                predicted,
                feature_names=feature_names,
                save_path=output_dir / "prediction_intervals.png",
                show=False,
                timestamps=timestamps_data,
            )

    # ALWAYS generate 10-step autoregressive predictions for ALL experiments
    # This allows comparing how horizon=1, 3, and 5 models perform when iteratively
    # predicting
    logger.info("Generating 10-step autoregressive predictions for model comparison...")

    # Get initial data for autoregressive predictions
    # We need enough consecutive samples to build ground truth for 10-step prediction
    # Since dataset windows shift by 1 timestep, sample[i]'s prediction of step j
    # corresponds to sample[i+j-1]'s target (for horizon=1 models)
    import tensorflow as tf

    n_autoreg_steps = 10
    n_prediction_samples = 10  # How many starting points to predict from
    n_samples_needed = (
        n_prediction_samples + n_autoreg_steps
    )  # Need extra samples for ground truth

    # Collect samples from dataset
    all_x_batches = []
    all_y_batches = []
    samples_collected = 0

    for x_batch, y_batch in test_dataset:
        batch_size = y_batch.shape[0] if hasattr(y_batch, "shape") else len(y_batch)
        all_x_batches.append(x_batch)
        all_y_batches.append(y_batch)
        samples_collected += batch_size
        if samples_collected >= n_samples_needed:
            break

    # Concatenate batches
    if isinstance(all_x_batches[0], dict):
        # Multi-granularity case
        combined_x = {}
        for key in all_x_batches[0]:
            combined_x[key] = tf.concat([b[key] for b in all_x_batches], axis=0)[
                :n_samples_needed
            ]
        initial_batch = {k: v[:n_prediction_samples] for k, v in combined_x.items()}
        base_gran = max(combined_x.keys(), key=lambda k: combined_x[k].shape[1])
        test_data_array = combined_x[base_gran][:n_prediction_samples]
    else:
        # Single granularity case
        combined_x = tf.concat(all_x_batches, axis=0)[:n_samples_needed]
        initial_batch = combined_x[:n_prediction_samples]
        test_data_array = combined_x[:n_prediction_samples]

    combined_y = tf.concat(all_y_batches, axis=0)[:n_samples_needed]

    # Generate autoregressive predictions (10 steps)
    autoreg_preds = generate_autoregressive_predictions(
        model=model,
        initial_data=initial_batch,
        n_steps=n_autoreg_steps,
        target_indices=None,  # All features
    )

    # Build CORRECT ground truth from consecutive target values
    # For sample i predicting steps [1..10], ground truth comes from y_batch[i:i+10]
    # Since windows shift by 1, sample[i+j]'s target is the true future value at step
    # j+1
    combined_y_np = (
        combined_y.numpy()
        if isinstance(combined_y, (tf.Tensor, tf.Variable))
        else np.array(combined_y)
    )

    # y_batch shape is (samples, horizon, features) where horizon=1,3,or 5
    # For ground truth, we need (n_prediction_samples, n_autoreg_steps, features)
    horizon = combined_y_np.shape[1]
    n_features = combined_y_np.shape[2]

    ground_truth = np.zeros((n_prediction_samples, n_autoreg_steps, n_features))
    for i in range(n_prediction_samples):
        for step in range(n_autoreg_steps):
            # Sample i's prediction at step 'step' corresponds to the target of sample
            # i+step
            # Use the first horizon step of that target (step 0)
            if i + step < len(combined_y_np):
                ground_truth[i, step, :] = combined_y_np[
                    i + step, 0, :
                ]  # First target step

    # Convert test_data_array for input history visualization
    if isinstance(test_data_array, (tf.Tensor, tf.Variable)):
        test_data_array = test_data_array.numpy()

    input_history = test_data_array  # Full input sequence for visualization context

    # Denormalize autoregressive predictions if denormalize function provided
    if denormalize_fn is not None:
        autoreg_preds_denorm = denormalize_fn(autoreg_preds)
        ground_truth_denorm = denormalize_fn(ground_truth)
        input_history_denorm = denormalize_fn(input_history)
    else:
        autoreg_preds_denorm = autoreg_preds
        ground_truth_denorm = ground_truth
        input_history_denorm = input_history

    # Plot autoregressive predictions with 2-subplot layout
    model_name = (
        model_config.get("model_name", experiment_name)
        if model_config
        else experiment_name
    )
    plot_autoregressive_predictions(
        autoregressive_preds=autoreg_preds_denorm,
        ground_truth=ground_truth_denorm,
        input_history=input_history_denorm,
        feature_names=feature_names,
        n_examples=1,
        timestamps=timestamps_data if timestamps_data is not None else None,
        save_path=output_dir / "autoregressive_10step.png",
        title=f"Autoregressive Multi-Step Predictions (10-step horizon) - {model_name}",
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
            # Transform data: (samples, horizon, features, quantiles) -> List[horizon]
            # of (samples, features, quantiles)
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
            # Single-step: collapse the horizon=1 axis specifically. The
            # naive ``.squeeze()`` (no axis) would also collapse the
            # feature axis when n_features=1, breaking single-feature
            # distributional runs because plot_fan_chart asserts
            # ``actual.ndim == 2``.
            actual_for_fan = actual.squeeze(axis=1) if actual.ndim == 3 else actual
            quantiles_for_fan = (
                quantiles_data.squeeze(axis=1)
                if quantiles_data.ndim == 4
                else quantiles_data
            )
            plot_fan_chart(
                actual=actual_for_fan,
                quantile_predictions=quantiles_for_fan,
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
            # Flatten horizon dimension: (samples, horizon, features, quantiles) ->
            # (samples*horizon, features, quantiles)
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

    # ALWAYS include autoregressive plot (for comparing different horizons)
    result["plots"]["autoregressive"] = output_dir / "autoregressive_10step.png"

    if is_multi_step:
        result["plots"]["horizon"] = output_dir / "horizon_performance.png"
        result["plots"]["enhanced_context"] = (
            output_dir / "enhanced_prediction_with_context.png"
        )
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
        # CRITICAL: forecast_horizon and target_columns are in data_config, not
        # model_config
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


# ============================================================================
# Helper Functions for Regenerate Scripts
# ============================================================================


def create_denormalization_function(pipeline, target_indices=None):
    """
    Create a denormalization function from a data pipeline.

    Args:
        pipeline: Data pipeline with normalization parameters
        target_indices: Optional sequence of indices into the
            normalization stats that correspond to the predicted
            features. When provided and the input ``data`` has the same
            number of features, the function uses ``mean[target_indices]``
            and ``std[target_indices]`` instead of the leading-N slice.
            Required when targets aren't the leading features (e.g.
            predicting ``volume`` over ``[open, high, low, close, volume]``)
            — without it, denormalization picks the wrong stats.

    Returns:
        Function that denormalizes data
    """
    import logging

    logger = logging.getLogger(__name__)

    # Get normalization params from pipeline
    # Case 1: Multi-granularity pipeline with denormalize method and normalization_stats
    if (
        hasattr(pipeline, "denormalize")
        and hasattr(pipeline, "normalization_stats")
        and hasattr(pipeline, "base_granularity")
    ):
        logger.info(
            "Denormalization: Using pipeline.denormalize() method from "
            f"{type(pipeline).__name__}"
        )
        logger.info(
            "Denormalization: normalization_stats "
            f"keys={list(pipeline.normalization_stats.keys())}"
        )

        # Get base granularity for denormalization (typically the finest granularity
        # used for outputs)
        base_gran = pipeline.base_granularity
        if base_gran not in pipeline.normalization_stats:
            # Fallback to first available granularity
            base_gran = list(pipeline.normalization_stats.keys())[0]

        logger.info(
            f"Denormalization: Using base_granularity='{base_gran}' for denormalization"
        )

        # Create wrapper that denormalizes all features at once
        def denormalize_multi_gran(data):
            """Denormalize multi-feature data using base granularity stats."""
            import numpy as np

            # Get normalization stats for base granularity
            stats = pipeline.normalization_stats[base_gran]
            mean = np.array(stats["mean"])
            std = np.array(stats["std"])

            # Handle case where data has fewer features than normalization stats
            # (e.g., predicting OHLC but normalized with OHLCV)
            if len(data.shape) >= 2:
                n_features_data = data.shape[-1]
                n_features_stats = len(mean)

                if n_features_data < n_features_stats:
                    if (
                        target_indices is not None
                        and len(target_indices) == n_features_data
                    ):
                        idx = list(target_indices)
                        logger.info(
                            "Data has %d features and normalization stats have %d. "
                            "Using target_indices=%s for stats slice.",
                            n_features_data,
                            n_features_stats,
                            idx,
                        )
                        mean = mean[idx]
                        std = std[idx]
                    else:
                        logger.warning(
                            "Data has %d features but normalization stats have %d, "
                            "and target_indices was not supplied. Using leading-%d "
                            "stats — this is only correct when the predicted features "
                            "are the leading columns of the normalization stats.",
                            n_features_data,
                            n_features_stats,
                            n_features_data,
                        )
                        mean = mean[:n_features_data]
                        std = std[:n_features_data]

            # Denormalize: data * std + mean (broadcast across appropriate dimensions)
            # Supports shapes: (samples, features), (samples, horizon, features),
            # (samples, seq, features), etc.
            result = data * std + mean

            logger.debug(
                f"Denormalized (multi-gran): input range=[{np.min(data):.4f}, "
                f"{np.max(data):.4f}] -> output range=[{np.min(result):.4f}, "
                f"{np.max(result):.4f}]"
            )
            return result

        return denormalize_multi_gran
    # Case 2: Single-granularity pipeline with normalizer object
    elif hasattr(pipeline, "normalizer") and pipeline.normalizer is not None:
        full_mean = pipeline.normalizer.mean
        full_std = pipeline.normalizer.std
        logger.info(
            "Denormalization: Using pipeline.normalizer - mean "
            f"shape={full_mean.shape}, std shape={full_std.shape}"
        )

        def denormalize(data):
            """Denormalize data using mean and std (target_indices-aware)."""
            import numpy as np

            mean, std = full_mean, full_std
            if data.ndim >= 2 and data.shape[-1] != len(mean):
                if target_indices is not None and len(target_indices) == data.shape[-1]:
                    mean = full_mean[list(target_indices)]
                    std = full_std[list(target_indices)]
                else:
                    mean = full_mean[: data.shape[-1]]
                    std = full_std[: data.shape[-1]]
            result = data * std + mean
            logger.debug(
                f"Denormalized data: input range=[{np.min(data):.4f}, "
                f"{np.max(data):.4f}] -> output range=[{np.min(result):.4f}, "
                f"{np.max(result):.4f}]"
            )
            return result

        return denormalize
    # Case 3: Pipeline with direct mean/std attributes
    elif hasattr(pipeline, "mean") and hasattr(pipeline, "std"):
        full_mean = pipeline.mean
        full_std = pipeline.std
        logger.info(
            f"Denormalization: Using pipeline.mean/std - mean shape={full_mean.shape}, "
            f"std shape={full_std.shape}"
        )

        def denormalize(data):
            """Denormalize data using mean and std (target_indices-aware)."""
            import numpy as np

            mean, std = full_mean, full_std
            if data.ndim >= 2 and data.shape[-1] != len(mean):
                if target_indices is not None and len(target_indices) == data.shape[-1]:
                    mean = full_mean[list(target_indices)]
                    std = full_std[list(target_indices)]
                else:
                    mean = full_mean[: data.shape[-1]]
                    std = full_std[: data.shape[-1]]
            result = data * std + mean
            logger.debug(
                f"Denormalized data: input range=[{np.min(data):.4f}, "
                f"{np.max(data):.4f}] -> output range=[{np.min(result):.4f}, "
                f"{np.max(result):.4f}]"
            )
            return result

        return denormalize
    else:
        # No normalization params - return identity function
        logger.warning(
            "⚠️ NO NORMALIZATION PARAMS FOUND - returning identity function (no "
            "denormalization will occur)!"
        )
        logger.warning(f"Pipeline type: {type(pipeline)}")
        logger.warning(
            f"Pipeline has denormalize method: {hasattr(pipeline, 'denormalize')}"
        )
        logger.warning(f"Pipeline has normalizer: {hasattr(pipeline, 'normalizer')}")
        logger.warning(
            "Pipeline has mean/std: "
            f"{hasattr(pipeline, 'mean')}/{hasattr(pipeline, 'std')}"
        )
        return lambda x: x


def prepare_model_config(exp, config, include_extended_fields=False):
    """
    Prepare model configuration dictionary for visualization.

    Args:
        exp: Experiment object with model info
        config: Config object
        include_extended_fields: Whether to include extended fields

    Returns:
        Dictionary with model configuration
    """
    model_cfg = {
        "type": exp.model_type,
        "architecture_size": exp.architecture_size,
        "params": exp.model_params if hasattr(exp, "model_params") else {},
    }

    if include_extended_fields and hasattr(config, "model"):
        model_cfg["distributional"] = getattr(config.model, "use_distributional", False)
        model_cfg["quantiles"] = getattr(config.model, "quantiles", None)

    return model_cfg


def prepare_training_config(exp, config):
    """
    Prepare training configuration dictionary for visualization.

    Args:
        exp: Experiment object with training info
        config: Config object

    Returns:
        Dictionary with training configuration
    """
    training_cfg = {
        # FIXED: use 'training_scheme' not 'scheme'
        "training_scheme": exp.training_scheme,
        "params": exp.training_params if hasattr(exp, "training_params") else {},
    }

    if hasattr(config, "training"):
        training_cfg["epochs"] = getattr(config.training, "epochs", None)
        training_cfg["batch_size"] = getattr(config.training, "batch_size", None)
        training_cfg["learning_rate"] = getattr(config.training, "learning_rate", None)

    return training_cfg


def prepare_data_config(exp, config, include_dataset_sizes=False, dataset_sizes=None):
    """
    Prepare data configuration dictionary for visualization.

    Args:
        exp: Experiment object
        config: Config object
        include_dataset_sizes: Whether to include dataset sizes
        dataset_sizes: Dict with train/val/test sizes

    Returns:
        Dictionary with data configuration
    """
    data_cfg = {}

    if hasattr(config, "data"):
        data_cfg["product"] = getattr(config.data, "product", None)
        data_cfg["forecast_horizon"] = getattr(config.data, "forecast_horizon", 1)
        data_cfg["sequence_length"] = getattr(config.data, "sequence_length", None)
        data_cfg["target_columns"] = getattr(config.data, "target_columns", [])
        data_cfg["use_multi_granularity"] = getattr(
            config.data, "use_multi_granularity", False
        )

        if data_cfg["use_multi_granularity"]:
            data_cfg["granularities"] = getattr(config.data, "granularities", [])
            data_cfg["steps_per_granularity"] = getattr(
                config.data, "steps_per_granularity", {}
            )

        data_cfg["use_stratified_sampling"] = getattr(
            config.data, "use_stratified_sampling", False
        )
        if data_cfg["use_stratified_sampling"]:
            data_cfg["stratified_ratio"] = getattr(
                config.data, "stratified_ratio", None
            )
            data_cfg["stratified_periods"] = getattr(
                config.data, "stratified_periods", None
            )

        data_cfg["use_kfold"] = getattr(config.data, "use_kfold", False)
        if data_cfg["use_kfold"]:
            data_cfg["n_folds"] = getattr(config.data, "n_folds", None)
            if hasattr(exp, "test_idx"):
                data_cfg["test_idx"] = exp.test_idx
            if hasattr(exp, "val_idx"):
                data_cfg["val_idx"] = exp.val_idx

    if include_dataset_sizes and dataset_sizes:
        data_cfg["dataset_sizes"] = dataset_sizes

    return data_cfg
