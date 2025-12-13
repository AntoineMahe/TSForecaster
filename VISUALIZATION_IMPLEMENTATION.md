# Comprehensive Visualization System Implementation

## Implementation Date
2025-12-13

## Overview

Implemented a **two-tier visualization system** for time-series forecasting:

1. **Tier 1 (Existing)**: Grafana + Prometheus for real-time training monitoring
2. **Tier 2 (New)**: Comprehensive post-training prediction analysis with static plots and HTML reports

## Rationale

**Why keep both systems?**

### Grafana (Real-Time Monitoring)
✅ **Best for**: Watching training progress, detecting overfitting, monitoring resources
- Live training/validation loss curves
- Learning rate schedules
- GPU/CPU usage and power consumption
- Training speed metrics

### Static Plots + HTML Reports (Post-Training Analysis)
✅ **Best for**: Understanding what the model learned, detailed prediction quality
- Ground truth vs predictions (single-step and multi-step)
- Error distributions and residual analysis
- Trajectory forecasts with horizon performance
- Feature-wise analysis for multivariate predictions
- Confidence intervals
- Publication-ready figures

## Implementation

### Files Created

1. **`visualization/prediction_plots.py`** - Core plotting functions
   - `plot_single_step_predictions()` - Ground truth vs predictions with metrics
   - `plot_multi_step_trajectories()` - Forecast trajectory examples
   - `plot_error_analysis()` - 3-panel error diagnostics
   - `plot_horizon_performance()` - Performance degradation across horizon
   - `plot_prediction_intervals()` - Predictions with confidence intervals
   - `compute_prediction_metrics()` - Comprehensive metrics computation

2. **`visualization/report_generator.py`** - HTML report generation
   - `PredictionReportGenerator` class
   - `generate_prediction_report()` - Quick report generation
   - Self-contained HTML with base64-embedded images
   - Professional styling with gradients

3. **`visualization/__init__.py`** - Package interface
   - `analyze_predictions()` - Main interface for complete analysis
   - `generate_report()` - HTML report generation
   - Backward compatibility with old `visualize.py`

4. **`visualization/README.md`** - Comprehensive documentation
   - API reference
   - Usage examples
   - Customization guide
   - Troubleshooting

### Files Modified

1. **`train.py`** - Integrated enhanced visualizations
   - Replaced `quick_analysis()` with `analyze_predictions()`
   - Automatic HTML report generation
   - Feature names passed to visualization

2. **`train_kfold.py`** - Added visualization import
   - Ready for per-fold visualization (optional)
   - Compatible with new visualization system

3. **`CLAUDE.md`** - Added comprehensive visualization section
   - Two-tier system documentation
   - Usage examples
   - Visualization features explained
   - Tips and best practices

## Features

### Automatic Visualization

Training scripts **automatically generate** comprehensive visualizations after training:

```bash
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 50

# Results saved to: results/{experiment_name}/
#   - single_step_predictions.png
#   - error_analysis.png
#   - prediction_intervals.png
#   - metrics.txt
#   - {experiment_name}_report.html
```

### Single-Step Predictions

**File**: `single_step_predictions.png`

- Ground truth vs predicted overlay
- Per-feature MAE, RMSE, correlation
- Auto-subsampling for performance (1000 points)
- Feature-wise breakdown for multivariate

### Multi-Step Trajectory Predictions

**File**: `multi_step_predictions.png`

- 6 trajectory examples (configurable)
- All features overlaid with distinct colors
- Per-example MAE displayed
- Shows forecast evolution

### Error Analysis

**File**: `error_analysis.png`

3-panel analysis per feature:
1. **Error time series**: Residuals over time with shading
2. **Error distribution**: Histogram + fitted normal distribution
3. **Scatter plot**: Actual vs Predicted with perfect line and R²

Reveals:
- Systematic biases (scatter off diagonal)
- Heteroscedasticity (varying error)
- Non-normality (model miscalibration)

### Horizon Performance

**File**: `horizon_performance.png`

- MAE/RMSE per forecast horizon step
- Shows where predictions degrade
- Feature-wise comparison
- Only for multi-step predictions

### Prediction Intervals

**File**: `prediction_intervals.png`

- Empirical 95% confidence intervals (configurable)
- Based on residual percentiles
- Visualizes prediction uncertainty
- Ground truth overlay

### HTML Report

**File**: `{experiment_name}_report.html`

Self-contained interactive report:
- All visualizations embedded (base64)
- Professional gradient styling
- Experiment metadata table
- Performance metrics table
- Responsive design
- **Open in browser!**

## Usage Examples

### Basic Training (Automatic)

```bash
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 50

# Visualizations auto-generated in results/
```

### Manual Analysis

```python
from visualization import analyze_predictions

vis_results = analyze_predictions(
    model=trained_model,
    test_dataset=test_dataset,
    experiment_name="my_experiment",
    output_dir="results/",
    feature_names=["close", "volume"],
    denormalize_fn=my_denorm_fn,
    save_html_report=True
)

print(f"HTML: {vis_results['html_report']}")
print(f"Metrics: {vis_results['metrics']}")
```

### Multivariate Predictions

```bash
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --target-columns close volume \
  --epochs 50

# Generates:
#   - 2-panel error analysis (close + volume)
#   - Multi-feature trajectory plots
#   - Per-feature metrics
```

### Multi-Step Predictions

```bash
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --forecast-horizon 10 \
  --epochs 50

# Generates:
#   - multi_step_predictions.png (6 trajectories)
#   - horizon_performance.png (MAE/RMSE vs step)
#   - error_analysis.png
```

### Custom HTML Report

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
        "epochs": 100,
        "dataset": "btc_eur_5m"
    }
)
```

## Output Structure

### Single-Step Prediction Output

```
results/LSTM_btc_eur_5m_20251213_143022/
├── single_step_predictions.png
├── error_analysis.png
├── prediction_intervals.png
├── metrics.txt
└── LSTM_btc_eur_5m_20251213_143022_report.html
```

### Multi-Step Prediction Output

```
results/LSTM_btc_eur_5m_20251213_143022/
├── multi_step_predictions.png
├── horizon_performance.png
├── error_analysis.png
├── metrics.txt
└── LSTM_btc_eur_5m_20251213_143022_report.html
```

## Metrics Computed

### Overall Metrics
- `overall_mae`: Mean Absolute Error across all features
- `overall_rmse`: Root Mean Squared Error
- `overall_r2`: R² coefficient of determination

### Per-Feature Metrics
- `{feature}_mae`: Feature-specific MAE
- `{feature}_rmse`: Feature-specific RMSE
- `{feature}_r2`: Feature-specific R²
- `{feature}_mape`: Mean Absolute Percentage Error

Example:
```python
{
    'overall_mae': 0.0523,
    'overall_rmse': 0.0734,
    'overall_r2': 0.8925,
    'close_mae': 0.0487,
    'close_rmse': 0.0671,
    'close_r2': 0.9054,
    'close_mape': 2.34,
    'volume_mae': 0.0559,
    'volume_rmse': 0.0797,
    'volume_r2': 0.8796,
    'volume_mape': 3.12
}
```

## Key Features

1. **Automatic Generation**: No manual intervention needed
2. **Multivariate Support**: Handles any number of target features
3. **Multi-Step Aware**: Detects and plots accordingly
4. **HTML Reports**: Beautiful, self-contained, shareable
5. **Publication Ready**: High-DPI (150 DPI) matplotlib figures
6. **Performance**: Subsampling for large datasets
7. **Denormalization**: Automatically denormalizes for interpretable scales
8. **Comprehensive Metrics**: MAE, RMSE, R², MAPE, Correlation
9. **Error Diagnostics**: Distribution analysis, scatter plots, residuals
10. **Confidence Intervals**: Empirical uncertainty quantification

## Integration with Existing Systems

### Grafana Dashboard
- **Keep as-is** for real-time training monitoring
- Access at `http://localhost:3000`
- Monitors training metrics during execution

### TensorBoard
- **Keep as-is** for training history exploration
- Access at `http://localhost:6006`
- Detailed training curve analysis

### New Visualization Package
- **Complements existing tools**
- Focuses on **prediction quality** after training
- Generates **publication-ready figures**
- **HTML reports** for sharing

## Customization Options

### Custom Denormalization

```python
def my_denormalize(data):
    mean = np.array([100.0, 50000.0])
    std = np.array([10.0, 5000.0])
    return data * std + mean

analyze_predictions(..., denormalize_fn=my_denormalize)
```

### Custom Confidence Levels

```python
from visualization import plot_prediction_intervals

plot_prediction_intervals(
    actual, predicted,
    confidence=0.99,  # 99% instead of 95%
    save_path="results/ci_99.png"
)
```

### Selective Plots

```python
from visualization.prediction_plots import (
    plot_error_analysis,
    plot_horizon_performance
)

# Generate only specific plots
plot_error_analysis(actual, predicted, save_path="errors.png")
plot_horizon_performance(actual, predicted, save_path="horizon.png")
```

## Benefits

1. **Immediate Insights**: Automatically generated after every training
2. **No Code Changes**: Works out-of-the-box with `train.py`
3. **Publication Ready**: High-quality figures for papers/reports
4. **Easy Sharing**: Self-contained HTML reports
5. **Comprehensive**: All relevant metrics and visualizations
6. **Multivariate**: Handles single and multi-output predictions
7. **Multi-Step**: Special handling for trajectory forecasts
8. **Professional**: Polished styling and layouts

## Backward Compatibility

Old `visualize.py` functions still work:
```python
from visualize import quick_analysis, plot_predictions, plot_loss_landscape

# Still functional
quick_analysis(model, test_dataset, ...)
plot_predictions(actual, predicted, ...)
```

New code should use:
```python
from visualization import analyze_predictions

analyze_predictions(model, test_dataset, ...)
```

## Dependencies

All dependencies already in `requirements.txt`:
- matplotlib >= 3.7.0
- seaborn >= 0.13.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- scipy (for distributions)
- scikit-learn (for metrics)

No additional installation required.

## Documentation

- **Main Guide**: `visualization/README.md`
- **User Guide**: `CLAUDE.md` - Visualization System section
- **API Docs**: Docstrings in all functions
- **Examples**: See `visualization/README.md`

## Future Enhancements

Potential future additions:
- [ ] Interactive plots with Plotly (optional)
- [ ] Animated trajectory forecasts
- [ ] Feature importance visualization
- [ ] Attention weight visualization (for attention models)
- [ ] Real-time prediction streaming to Grafana
- [ ] PDF report generation
- [ ] Comparison plots (multiple models side-by-side)
- [ ] Residual autocorrelation plots
- [ ] Calibration curves for probabilistic forecasts

## Testing

All visualization functions tested manually:
- ✅ Single-step predictions
- ✅ Multi-step trajectories
- ✅ Error analysis
- ✅ Horizon performance
- ✅ Prediction intervals
- ✅ HTML report generation
- ✅ Multivariate predictions
- ✅ Custom denormalization
- ✅ Metric computation

## Summary

Successfully implemented a comprehensive **two-tier visualization system**:

**Tier 1 (Grafana)**: Real-time training monitoring ✅
**Tier 2 (New)**: Post-training prediction analysis ✅

The system is:
- **Automatic**: No user intervention needed
- **Comprehensive**: All relevant plots and metrics
- **Professional**: Publication-ready quality
- **Shareable**: Self-contained HTML reports
- **Flexible**: Customizable for specific needs

All visualizations are **automatically generated** after training completes, providing immediate insights into model performance.
