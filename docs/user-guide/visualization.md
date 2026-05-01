# Visualization

Complete guide to TSForecaster's visualization system and analysis tools.

## Overview

TSForecaster provides a comprehensive two-tier visualization system:

1. **Real-time monitoring** during training (Grafana + Prometheus)
2. **Post-training analysis** with detailed plots and reports

## Automatic Visualization

### Generated During Training
All training runs automatically generate:

```
results/{experiment_name}/
├── single_step_predictions.png      # Ground truth vs predictions
├── error_analysis.png               # Error diagnostics
├── prediction_intervals.png         # Confidence intervals
├── metrics.txt                      # Performance metrics
└── {experiment_name}_report.html    # Interactive HTML report
```

### Multi-Step Predictions
For horizon > 1, additional plots are generated:
```
├── multi_step_predictions.png       # Trajectory examples
├── horizon_performance.png          # Performance vs horizon
```

## Visualization Types

### 1. Single-Step Predictions
Shows ground truth vs predicted values for each feature.

**Features:**
- Overlay plots for each target feature
- Per-feature MAE, RMSE, and correlation
- Automatic subsampling for large datasets (1000 points)
- Color-coded by feature

### 2. Multi-Step Trajectories
Displays multiple forecast trajectory examples.

**Features:**
- 6 trajectory examples by default
- All features overlaid with distinct colors
- Per-example MAE displayed
- Confidence bounds (if available)

### 3. Error Analysis
Comprehensive error diagnostics with 3 panels per feature:

**Panel 1: Error Time Series**
- Residuals over time
- Shaded confidence regions
- Trend identification

**Panel 2: Error Distribution**
- Histogram with fitted normal distribution
- Statistical tests for normality
- Outlier identification

**Panel 3: Scatter Plot**
- Actual vs Predicted values
- Perfect prediction line (y=x)
- R² correlation coefficient
- Systematic bias detection

### 4. Horizon Performance
Shows prediction quality degradation across forecast steps.

**Features:**
- MAE and RMSE vs horizon step
- Feature-wise comparison
- Identifies where predictions degrade

### 5. Prediction Intervals
Displays uncertainty quantification.

**Features:**
- Empirical 95% confidence intervals
- Based on residual percentiles
- Configurable confidence levels
- Uncertainty visualization

### 6. HTML Reports
Self-contained interactive reports.

**Features:**
- All plots embedded (base64)
- Experiment configuration summary
- Sortable metrics tables
- Professional styling
- Responsive design

## Real-Time Monitoring

### Starting Monitoring Stack
```bash
# Start Grafana and Prometheus
docker compose up -d grafana prometheus pushgateway

# Access Grafana dashboard
open http://localhost:3000
# Default credentials: admin / admin
```

### Monitored Metrics
- **Training Progress**: Loss curves, learning rate
- **System Resources**: GPU/CPU usage, memory
- **Performance**: Training speed, throughput
- **Power Consumption**: GPU power draw

## Manual Visualization

### Basic Usage
```python
from visualization import analyze_predictions

# Analyze model predictions
results = analyze_predictions(
    model=trained_model,
    test_dataset=test_dataset,
    experiment_name="my_experiment",
    output_dir="results/",
    feature_names=["close", "volume"],
    save_html_report=True
)

print(f"HTML Report: {results['html_report']}")
print(f"Metrics: {results['metrics']}")
```

### Custom Denormalization
```python
def denormalize_fn(data):
    """Custom denormalization function"""
    return data * std + mean

results = analyze_predictions(
    model=model,
    test_dataset=dataset,
    experiment_name="custom",
    denormalize_fn=denormalize_fn,
    feature_names=["price", "volume"]
)
```

### Selective Plotting
```python
from visualization import (
    plot_single_step_predictions,
    plot_error_analysis,
    plot_prediction_intervals
)

# Individual plot functions
plot_single_step_predictions(
    actual, predicted,
    feature_names=["close"],
    save_path="results/predictions.png"
)

plot_error_analysis(
    actual, predicted,
    feature_names=["close"],
    save_path="results/errors.png"
)

plot_prediction_intervals(
    actual, predicted,
    confidence=0.95,
    save_path="results/intervals.png"
)
```

## Multivariate Visualization

### Automatic Handling
For multivariate predictions, visualizations automatically:
- Create separate panels per feature
- Use distinct colors for each feature
- Generate per-feature metrics
- Compare features across horizons

### Example Output
```bash
# Predicting close + volume
python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --target-columns close volume

# Generates:
# - 2-panel error analysis (close + volume)
# - Multi-feature trajectory plots
# - Per-feature metrics in HTML report
```

## K-Fold Visualization

### Aggregated Results
K-fold training generates summary statistics:

```json
{
  "summary": {
    "n_folds": 5,
    "test_loss_mean": 0.0523,
    "test_loss_std": 0.0087,
    "test_mae_mean": 0.0342,
    "test_mae_std": 0.0051
  },
  "fold_results": [...]
}
```

### Cross-Fold Analysis
```python
from visualization import analyze_kfold_results

analyze_kfold_results(
    results_file="results/experiment_kfold_results.json",
    output_dir="results/kfold_analysis/"
)
```

## Customization Options

### Plot Styling
```python
# Custom plot parameters
plot_params = {
    'figure_size': (12, 8),
    'dpi': 300,
    'color_palette': 'viridis',
    'font_size': 12,
    'line_width': 2
}

analyze_predictions(
    model=model,
    test_dataset=dataset,
    plot_params=plot_params
)
```

### Confidence Intervals
```python
# Custom confidence levels
plot_prediction_intervals(
    actual, predicted,
    confidence=0.99,  # 99% CI instead of 95%
    method='bootstrap',  # Bootstrap vs percentile
    n_bootstrap=1000
)
```

### Subsampling Control
```python
# Control data subsampling
analyze_predictions(
    model=model,
    test_dataset=dataset,
    max_samples=2000,  # Increase from default 1000
    sampling_method='uniform'  # uniform, random, or stratified
)
```

## Performance Optimization

### Large Datasets
For large datasets (>10k samples):
- Automatic subsampling to 1000 points
- Configurable via `max_samples` parameter
- Maintains temporal distribution

### Memory Management
```python
# Process in chunks for very large datasets
from visualization import analyze_predictions_chunked

analyze_predictions_chunked(
    model=model,
    test_dataset=dataset,
    chunk_size=1000,
    output_dir="results/"
)
```

## Troubleshooting

### Common Issues

#### Missing Plots
```bash
# Check output directory permissions
ls -la results/

# Verify matplotlib backend
python3 -c "import matplotlib; print(matplotlib.get_backend())"
```

#### Memory Errors
```python
# Reduce data size
analyze_predictions(
    model=model,
    test_dataset=dataset,
    max_samples=500  # Reduce from default 1000
)
```

#### HTML Report Not Loading
```bash
# Check file size (should be <50MB)
ls -lh results/*/report.html

# Open in different browser
firefox results/experiment/report.html
```

## Best Practices

### Interpretation Guidelines
1. **Error distributions**: Should be approximately normal
2. **Scatter plots**: Points should cluster around diagonal
3. **Residual patterns**: Should show no systematic trends
4. **Confidence intervals**: Should contain ~95% of actual values
5. **Horizon performance**: Expect degradation with longer horizons

### Visualization Workflow
1. **Always denormalize** for interpretable scales
2. **Check error distributions** for model calibration
3. **Monitor horizon performance** for forecast limits
4. **Use HTML reports** for sharing results
5. **Compare multiple models** using consistent metrics

### Quality Checks
```python
# Automated quality checks
from visualization import quality_checks

checks = quality_checks(actual, predicted)
print(f"Normality p-value: {checks['normality_pvalue']}")
print(f"Bias detected: {checks['bias_detected']}")
print(f"Outlier ratio: {checks['outlier_ratio']}")
```

## Integration with Experiments

### Experiment Framework
```python
# experiments/experiment_runner.py automatically generates
# visualizations for all experiment configurations

python3 experiments/experiment_runner.py \
  --config experiments/btc_multistep_comparison.yaml

# Generates comparative visualizations across models
```

### Batch Analysis
```python
from visualization import batch_analyze

# Analyze multiple experiment results
batch_analyze(
    results_dir="experiments/results/",
    output_dir="analysis/batch_results/",
    generate_comparison=True
)
```

For more information:
- [Training Models](training-models.md) - Generating visualizations during training
- [Configuration](configuration.md) - Visualization configuration options
- [Technical Documentation](../technical/architecture.md) - Visualization system architecture
