# Visualization Package

Comprehensive visualization tools for time-series forecasting prediction analysis.

## Overview

The visualization package provides two-tier visualization system:

### Tier 1: **Real-Time Monitoring** (Grafana + Prometheus)
- Training/validation loss curves
- Learning rate schedules
- GPU/CPU usage and power consumption
- Training speed metrics
- System resource monitoring

**Access**: `http://localhost:3000` (Grafana) after `docker compose up grafana`

### Tier 2: **Post-Training Prediction Analysis** (This Package)
- Ground truth vs predictions
- Multi-step trajectory forecasts
- Error analysis and distributions
- Feature-wise performance (multivariate)
- Confidence intervals
- HTML reports

**Automatically generated** after training completes in `results/{experiment_name}/`

## Quick Start

### Automatic Analysis (Recommended)

Training scripts automatically generate comprehensive visualizations:

```python
# train.py already includes visualization
python train.py --product btc_eur_5m --model LSTM --epochs 50

# Results saved to: results/{experiment_name}/
#   - single_step_predictions.png
#   - error_analysis.png
#   - prediction_intervals.png
#   - metrics.txt
#   - {experiment_name}_report.html  # ← Interactive HTML report
```

### Manual Analysis

```python
from visualization import analyze_predictions

vis_results = analyze_predictions(
    model=trained_model,
    test_dataset=test_dataset,
    experiment_name="my_lstm_experiment",
    output_dir="results/",
    feature_names=["close", "volume"],
    denormalize_fn=denormalize_function,  # Optional
    save_html_report=True
)

print(f"Results: {vis_results['output_dir']}")
print(f"HTML Report: {vis_results['html_report']}")
print(f"Metrics: {vis_results['metrics']}")
```

## Generated Visualizations

### 1. Single-Step Predictions
**File**: `single_step_predictions.png`

Shows ground truth vs predicted values for each feature with:
- Time series overlay
- MAE, RMSE, and correlation metrics
- Feature-wise breakdown (multivariate)

### 2. Multi-Step Trajectory Predictions
**File**: `multi_step_predictions.png`

Multiple examples of forecast trajectories showing:
- Actual vs predicted for each horizon step
- Per-example MAE
- All features overlaid for comparison

### 3. Error Analysis
**File**: `error_analysis.png`

Comprehensive error diagnostics:
- **Error time series**: Residuals over time
- **Error distribution**: Histogram with fitted normal distribution
- **Actual vs Predicted scatter**: With perfect prediction line and R² score

Generated for each feature separately.

### 4. Horizon Performance
**File**: `horizon_performance.png`

Performance degradation across forecast horizon:
- MAE per horizon step
- RMSE per horizon step
- Feature-wise comparison

### 5. Prediction Intervals
**File**: `prediction_intervals.png`

Predictions with empirical confidence intervals:
- 95% confidence bands (configurable)
- Ground truth overlay
- Prediction mean

### 6. HTML Report
**File**: `{experiment_name}_report.html`

Self-contained interactive report with:
- All visualizations embedded (base64)
- Experiment configuration
- Performance metrics table
- Summary statistics
- Styled, professional presentation

**Open in browser for best experience!**

## API Reference

### Main Functions

#### `analyze_predictions()`

Complete prediction analysis with all plots.

```python
from visualization import analyze_predictions

results = analyze_predictions(
    model,                # Trained TensorFlow model
    test_dataset,         # tf.data.Dataset
    experiment_name,      # str
    output_dir,           # Path or str
    feature_names=None,   # List[str], optional
    denormalize_fn=None,  # callable, optional
    save_html_report=True # bool
)

# Returns:
{
    'metrics': {...},          # Dict of computed metrics
    'output_dir': Path(...),   # Output directory
    'plots': {...},            # Dict of plot paths
    'html_report': Path(...)   # HTML report path
}
```

#### `generate_report()`

Generate HTML report from predictions.

```python
from visualization import generate_report

report_path = generate_report(
    experiment_name="lstm_forecast",
    actual=actual_values,         # np.ndarray
    predicted=predicted_values,   # np.ndarray
    output_dir="results/",
    feature_names=["close", "volume"],
    metadata={                     # Optional
        "model": "LSTM",
        "epochs": 100,
        "batch_size": 32
    }
)
```

### Individual Plot Functions

#### `plot_single_step_predictions()`

```python
from visualization import plot_single_step_predictions

fig = plot_single_step_predictions(
    actual,                      # (n_samples, n_features)
    predicted,                   # (n_samples, n_features)
    title="Predictions",
    feature_names=["f1", "f2"],
    save_path="predictions.png",
    show=False,
    max_points=1000             # Subsample for performance
)
```

#### `plot_multi_step_trajectories()`

```python
from visualization import plot_multi_step_trajectories

fig = plot_multi_step_trajectories(
    actual,                     # (n_samples, horizon, n_features)
    predicted,                  # (n_samples, horizon, n_features)
    title="Multi-Step Forecasts",
    feature_names=["close"],
    num_examples=6,
    save_path="trajectories.png",
    show=False
)
```

#### `plot_error_analysis()`

```python
from visualization import plot_error_analysis

fig = plot_error_analysis(
    actual,
    predicted,
    title="Error Analysis",
    feature_names=None,
    save_path="errors.png",
    show=False
)
```

#### `plot_horizon_performance()`

```python
from visualization import plot_horizon_performance

fig = plot_horizon_performance(
    actual,                    # Must be 3D (samples, horizon, features)
    predicted,
    title="Horizon Performance",
    feature_names=None,
    save_path="horizon.png",
    show=False
)
```

#### `plot_prediction_intervals()`

```python
from visualization import plot_prediction_intervals

fig = plot_prediction_intervals(
    actual,
    predicted,
    confidence=0.95,          # 95% confidence interval
    title="Predictions with CI",
    feature_names=None,
    save_path="intervals.png",
    show=False,
    max_points=500
)
```

#### `compute_prediction_metrics()`

```python
from visualization import compute_prediction_metrics

metrics = compute_prediction_metrics(
    actual,
    predicted,
    feature_names=["close", "volume"]
)

# Returns:
{
    'overall_mae': 0.052,
    'overall_rmse': 0.073,
    'overall_r2': 0.892,
    'close_mae': 0.048,
    'close_rmse': 0.067,
    'close_r2': 0.905,
    'close_mape': 2.34,
    'volume_mae': 0.056,
    ...
}
```

## Output Structure

After training, your results directory will look like:

```
results/
└── LSTM_btc_eur_5m_20251213_143022/
    ├── single_step_predictions.png      # Single-step forecast plot
    ├── error_analysis.png               # Error diagnostics
    ├── prediction_intervals.png         # Predictions with CI
    ├── metrics.txt                      # Text metrics summary
    └── LSTM_btc_eur_5m_20251213_143022_report.html  # HTML report
```

For multi-step predictions:

```
results/
└── LSTM_btc_eur_5m_20251213_143022/
    ├── multi_step_predictions.png       # Trajectory examples
    ├── horizon_performance.png          # Performance vs horizon
    ├── error_analysis.png
    ├── metrics.txt
    └── LSTM_btc_eur_5m_20251213_143022_report.html
```

## Customization

### Custom Denormalization

```python
def my_denormalize(data):
    """Custom denormalization function."""
    # data shape: (samples, horizon, features) or (samples, features)
    mean = np.array([100.0, 50000.0])  # Feature means
    std = np.array([10.0, 5000.0])     # Feature stds

    return data * std + mean

analyze_predictions(
    model, test_dataset,
    experiment_name="custom",
    output_dir="results/",
    denormalize_fn=my_denormalize
)
```

### Custom Metadata in Reports

```python
from visualization import generate_report

report_path = generate_report(
    experiment_name="experiment_v2",
    actual=actual_values,
    predicted=predicted_values,
    output_dir="results/",
    feature_names=["close", "volume"],
    metadata={
        "model_type": "LSTM",
        "hidden_units": "128, 64, 32",
        "training_scheme": "PER",
        "per_alpha": 0.6,
        "per_beta": 0.4,
        "epochs": 100,
        "batch_size": 32,
        "learning_rate": 0.001,
        "dataset": "btc_eur_5m",
        "train_samples": 50000,
        "test_samples": 10000
    }
)
```

## Integration with Training Scripts

### Standard Training

```bash
python train.py --product btc_eur_5m --model LSTM --epochs 50
```

Visualizations automatically generated at the end.

### K-Fold Cross-Validation

```bash
python train_kfold.py --product btc_eur_5m --model MLP --use-kfold --n-folds 5 --run-all-folds
```

Generates aggregated k-fold results with summary statistics.

## Dependencies

- matplotlib >= 3.7.0
- seaborn >= 0.13.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- scipy (for statistical distributions)
- scikit-learn (for metrics)

All dependencies are included in `requirements.txt`.

## Tips & Best Practices

1. **Always denormalize** predictions before visualization for interpretable scales
2. **Use HTML reports** for sharing results with collaborators
3. **Limit max_points** for large datasets to avoid slow rendering
4. **Check error distributions** - should be approximately normal for well-calibrated models
5. **Monitor horizon performance** - degradation indicates forecast difficulty
6. **Use confidence intervals** to understand prediction uncertainty

## Troubleshooting

**Issue**: "No module named 'visualization'"
**Solution**: Ensure you're running from the Forcast directory or add to PYTHONPATH

**Issue**: Plots are empty or all zeros
**Solution**: Check denormalization function - might be incorrect scaling

**Issue**: HTML report shows broken images
**Solution**: This shouldn't happen (base64 embedded), but check file write permissions

**Issue**: Memory error with large datasets
**Solution**: Reduce `max_points` parameter or process in batches

## Examples

See `examples/visualization_demo.py` for complete working examples.
