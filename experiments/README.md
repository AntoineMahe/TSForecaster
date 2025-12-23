# Experiment Framework for TSForecaster

Comprehensive experiment framework for comparing time series forecasting models with:
- Automatic checkpoint/resume for interruption tolerance
- Time estimation before starting long experiments
- K-fold cross-validation support
- Distributional and point estimate models
- Multiple training schemes (Uniform, GRAD, PER)
- Comprehensive results analysis and visualization

## Quick Start

### 1. Time Estimation (Dry Run)

**ALWAYS run this first** to estimate total training time before committing to a full experiment:

```bash
docker compose exec tsforecastertraining python3 experiments/experiment_runner.py \
  --config experiments/btc_multistep_comparison.yaml \
  --dry-run
```

**Output**:
```
TIME ESTIMATION SUMMARY
================================================================================
Benchmarked 6 configurations with 1 epoch(s)
Average time per epoch: 12.3s

Total experiments: 480
Epochs per experiment: 100
Total epochs: 48,000

Estimated total time:
  590,400 seconds
  164.0 hours
  6.8 days

Estimated completion: 2025-12-28 15:30:00
================================================================================
```

This tells you:
- **How long the full experiment will take** (hours/days)
- **When it will finish** (estimated completion time)
- **Whether it's feasible** to run with your available resources

### 2. Start Experiment

After reviewing time estimates, start the full experiment:

```bash
docker compose exec tsforecastertraining python3 experiments/experiment_runner.py \
  --config experiments/btc_multistep_comparison.yaml
```

**Progress Tracking**:
```
================================================================================
Starting exp_0012: informer_large + grad + distributional
Fold: test_idx=2, val_idx=1
================================================================================

Progress: 13/480 (Total: 13/480)
Estimated time remaining: 6.5 hours (ETA: 2025-12-21 22:30)

✓ Completed exp_0012 in 142.3s
  Test Loss: 0.001234, Test MAE: 0.023456
```

The experiment runner:
- **Saves state after each configuration** (safe to interrupt)
- **Shows estimated time remaining** (updated based on actual performance)
- **Logs all results** to `experiments/results/{experiment_name}/`

### 3. Resume Interrupted Experiment

If the experiment is interrupted (power failure, manual stop, etc.), resume it:

```bash
docker compose exec tsforecastertraining python3 experiments/experiment_runner.py \
  --config experiments/btc_multistep_comparison.yaml \
  --resume
```

The runner will:
- Load previous state from `experiment_state.json`
- Skip completed experiments
- Continue from where it left off
- Preserve all previous results

### 4. Analyze Results

After experiments complete (or even while running), analyze results:

```bash
docker compose exec tsforecastertraining python3 experiments/compare_results.py \
  --experiment btc_eur_5m_multistep_comparison
```

**Generated Files**:
```
experiments/results/btc_eur_5m_multistep_comparison/comparisons/
├── performance_comparison.png          # Overall model comparison
├── architecture_comparison.png         # Small vs large architectures
├── distributional_analysis.png         # Distributional metrics analysis
├── training_time_analysis.png          # Time vs performance trade-offs
└── summary_report.html                 # Interactive HTML report
```

**Terminal Output**:
```
================================================================================
                        BEST MODELS BY CATEGORY
================================================================================

Overall Best (Test MAE):
--------------------------------------------------------------------------------
  exp_0234     | informer_large      | grad       | MAE: 0.012345 | Loss: 0.000234 | Params: 1,234,567
                   | CRPS: 0.008765 | CalErr: 0.023456 | Sharp: 0.045678

Best Distributional:
--------------------------------------------------------------------------------
  exp_0234     | informer_large      | grad       | MAE: 0.012345 | Loss: 0.000234 | Params: 1,234,567
  exp_0156     | decoder_large       | grad       | MAE: 0.013456 | Loss: 0.000345 | Params: 987,654
  ...
```

## Experiment Configuration

### Configuration File Structure

`experiments/btc_multistep_comparison.yaml`:

```yaml
experiment:
  name: "btc_eur_5m_multistep_comparison"

  # Data settings
  data:
    product: "btc_eur_5m"
    sequence_length: 60      # 5 hours of 5-min data
    forecast_horizon: 10     # Predict 10 steps (50 minutes)
    target_columns: ["close"]
    batch_size: 32

  # K-fold settings
  kfold:
    enabled: true
    n_folds: 5
    run_all_folds: true      # Run all k*(k-1) = 20 combinations

  # Training settings
  training:
    epochs: 100
    learning_rate: 0.001
    early_stopping_patience: 15

  # Models to compare
  models:
    - name: "attention_small"
      type: "Attention"
      architecture_size: "small"
      params:
        attention_dim: 64
        hidden_units: [64, 32]

    - name: "informer_large"
      type: "Informer"
      architecture_size: "large"
      params:
        d_model: 128
        n_heads: 8
        e_layers: 3
        d_layers: 2

  # Training schemes
  training_schemes:
    - name: "uniform"
      type: "uniform"
      params: {}

    - name: "grad"
      type: "grad"
      params:
        superbatch_size: 256
        batch_size: 64

  # Distribution types
  distribution_types:
    - name: "point"
      enabled: false
      params: {}

    - name: "distributional"
      enabled: true
      params:
        quantiles: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
```

### Total Experiment Count

The framework generates all combinations:

```
Total = (# models) × (# training schemes) × (# distribution types) × (# folds)
      = 8 models × 2 schemes × 2 dist types × 20 folds
      = 640 training runs
```

**Important**: This can take **days or weeks**. Always run `--dry-run` first!

## Customizing Experiments

### 1. Smaller Experiment (Quick Test)

For initial testing, create a small configuration:

```yaml
# experiments/btc_quick_test.yaml
experiment:
  name: "btc_quick_test"

  training:
    epochs: 10  # Reduced from 100

  kfold:
    enabled: true
    n_folds: 3  # Reduced from 5
    run_all_folds: false  # Single fold only

  models:
    - name: "attention_small"  # Single model
      type: "Attention"
      architecture_size: "small"
      params:
        attention_dim: 64
        hidden_units: [64, 32]

  training_schemes:
    - name: "uniform"  # Single scheme

  distribution_types:
    - name: "distributional"  # Single type
      params:
        quantiles: [0.1, 0.5, 0.9]  # Fewer quantiles
```

**Result**: 1 model × 1 scheme × 1 dist type × 1 fold = **1 training run** (~15 minutes)

### 2. Focused Comparison (Specific Models)

Compare only your best candidates:

```yaml
models:
  # Only compare Informer vs Decoder
  - name: "informer_optimized"
    type: "Informer"
    architecture_size: "large"
    params:
      d_model: 256
      n_heads: 8
      e_layers: 4

  - name: "decoder_optimized"
    type: "TransformerDecoder"
    architecture_size: "large"
    params:
      d_model: 256
      n_heads: 8
      num_layers: 4

training_schemes:
  - name: "grad"  # Only GRAD (best performer)
    params:
      superbatch_size: 256

kfold:
  n_folds: 5
  run_all_folds: true  # Full k-fold for robust comparison
```

**Result**: 2 models × 1 scheme × 1 dist type × 20 folds = **40 training runs** (~8 hours)

### 3. Architecture Search

Test different hyperparameters for a single model:

```yaml
models:
  # Informer with different sizes
  - name: "informer_xs"
    params: {d_model: 32, n_heads: 2, e_layers: 1}

  - name: "informer_s"
    params: {d_model: 64, n_heads: 4, e_layers: 2}

  - name: "informer_m"
    params: {d_model: 128, n_heads: 8, e_layers: 3}

  - name: "informer_l"
    params: {d_model: 256, n_heads: 8, e_layers: 4}

  - name: "informer_xl"
    params: {d_model: 512, n_heads: 16, e_layers: 6}
```

## Distributional Metrics

For distributional models, the framework computes:

### 1. CRPS (Continuous Ranked Probability Score)
- **What**: Proper scoring rule for entire distribution
- **Interpretation**: Lower is better
- **Use case**: Overall distributional forecast quality

### 2. Calibration Error
- **What**: |Expected coverage - Observed coverage|
- **Interpretation**: Lower is better (< 5% is well-calibrated)
- **Use case**: Are prediction intervals reliable?

### 3. Sharpness
- **What**: Average width of prediction intervals
- **Interpretation**: Lower is better (tighter intervals)
- **Use case**: Precision of uncertainty estimates

### 4. Interval Score
- **What**: Proper scoring rule for prediction intervals
- **Interpretation**: Lower is better
- **Use case**: Rewards narrow, well-calibrated intervals

## File Organization

```
experiments/
├── btc_multistep_comparison.yaml          # Main experiment config
├── experiment_runner.py                   # Experiment orchestrator
├── distributional_metrics.py              # Metrics computation
├── compare_results.py                     # Results analysis
├── README.md                              # This file
│
└── results/
    └── btc_eur_5m_multistep_comparison/   # Per-experiment results
        ├── experiment_state.json          # Resume state
        ├── experiment_summary.json        # All results
        ├── time_estimates.json            # Benchmark timings
        │
        ├── logs/
        │   ├── exp_0001/                  # Per-config logs
        │   ├── exp_0002/
        │   └── ...
        │
        ├── checkpoints/
        │   ├── exp_0001/                  # Saved model weights
        │   │   └── best_model
        │   ├── exp_0002/
        │   └── ...
        │
        └── comparisons/
            ├── performance_comparison.png
            ├── distributional_analysis.png
            └── summary_report.html
```

## Best Practices

### 1. Always Start with Dry Run

```bash
# NEVER skip this step!
python experiments/experiment_runner.py \
  --config experiments/my_experiment.yaml \
  --dry-run
```

**Why**: Prevents wasting GPU time on experiments that would take weeks

### 2. Start Small, Scale Up

```
1. Quick test (1 model, 10 epochs, 1 fold) → 15 minutes
2. Small experiment (3 models, 50 epochs, 3 folds) → 2 hours
3. Medium experiment (5 models, 100 epochs, 5 folds) → 1 day
4. Full experiment (8 models, 100 epochs, 20 folds) → 1 week
```

### 3. Use Grafana for Monitoring

The experiment runner integrates with Grafana for real-time monitoring:

```bash
# Start monitoring
docker compose up -d grafana prometheus

# Access dashboard
open http://localhost:3000
```

**Monitor**:
- GPU utilization (should be 80-95% during training)
- Training loss curves
- Estimated time remaining
- Memory usage

### 4. Save Intermediate Results

The experiment runner automatically saves state after each configuration. You can:
- Review partial results anytime
- Stop early if one model clearly dominates
- Resume if resources become available

### 5. Analyze While Running

Results analysis works even with incomplete experiments:

```bash
# Check progress
python experiments/compare_results.py \
  --experiment btc_eur_5m_multistep_comparison
```

**Useful for**:
- Identifying poorly-performing configs to skip
- Spotting trends early
- Deciding if you need to continue

## Troubleshooting

### Problem: Out of Memory

**Solution**: Reduce batch size or model size

```yaml
data:
  batch_size: 16  # Reduce from 32

models:
  - name: "informer_small"
    params:
      d_model: 64  # Reduce from 128
      n_heads: 4   # Reduce from 8
```

### Problem: Experiment Too Slow

**Solutions**:

1. **Reduce folds**:
   ```yaml
   kfold:
     n_folds: 3  # Instead of 5
     run_all_folds: false
   ```

2. **Reduce epochs with early stopping**:
   ```yaml
   training:
     epochs: 50  # Instead of 100
     early_stopping_patience: 10  # Stop if no improvement
   ```

3. **Use fewer models**:
   Focus on best candidates from initial experiments

### Problem: Resume Not Working

**Check**:
1. `experiment_state.json` exists in results directory
2. Using **same config file** as original run
3. Experiment name matches

**Fix**:
```bash
# Verify state file
ls experiments/results/btc_eur_5m_multistep_comparison/experiment_state.json

# Resume with correct config
python experiments/experiment_runner.py \
  --config experiments/btc_multistep_comparison.yaml \
  --resume
```

## Example Workflow

### Goal: Find Best Model for BTC-EUR 5m Forecasting

#### Step 1: Quick Sanity Check (15 min)
```yaml
# experiments/btc_sanity_check.yaml
models: [attention_small]
training_schemes: [uniform]
distribution_types: [distributional]
training:
  epochs: 10
kfold:
  n_folds: 3
  run_all_folds: false
```

```bash
python experiment_runner.py --config experiments/btc_sanity_check.yaml
```

**Result**: Verify pipeline works end-to-end

#### Step 2: Model Selection (4 hours)
```yaml
# experiments/btc_model_selection.yaml
models: [attention_small, informer_small, decoder_small]
training_schemes: [uniform, grad]
distribution_types: [distributional]
training:
  epochs: 50
kfold:
  n_folds: 3
  run_all_folds: true
```

```bash
python experiment_runner.py --config experiments/btc_model_selection.yaml --dry-run
# Expected: ~4 hours
python experiment_runner.py --config experiments/btc_model_selection.yaml
```

**Result**: Informer + GRAD performs best

#### Step 3: Architecture Tuning (12 hours)
```yaml
# experiments/btc_informer_tuning.yaml
models:
  - informer_small:  {d_model: 64, n_heads: 4, e_layers: 2}
  - informer_medium: {d_model: 128, n_heads: 8, e_layers: 3}
  - informer_large:  {d_model: 256, n_heads: 8, e_layers: 4}
training_schemes: [grad]
distribution_types: [distributional]
training:
  epochs: 100
kfold:
  n_folds: 5
  run_all_folds: true
```

```bash
python experiment_runner.py --config experiments/btc_informer_tuning.yaml
```

**Result**: Informer_large with d_model=256 achieves best CRPS

#### Step 4: Final Validation (20 hours)
```yaml
# experiments/btc_final.yaml
models: [informer_optimized]
training_schemes: [grad]
distribution_types: [distributional]
training:
  epochs: 200  # Longer training
kfold:
  n_folds: 10  # More robust validation
  run_all_folds: true
```

**Result**: Best model with robust performance estimates

**Total Time**: ~36 hours (1.5 days) instead of weeks with manual experimentation

## Advanced Features

### Custom Evaluation Metrics

Add custom metrics by modifying `distributional_metrics.py`:

```python
def compute_sortino_ratio(y_true, quantile_predictions, quantile_levels):
    """Compute Sortino ratio for financial forecasting."""
    # Your implementation
    return sortino
```

### Multi-GPU Training

The experiment runner supports multi-GPU training:

```python
# In experiment_runner.py, add:
strategy = tf.distribute.MirroredStrategy()
with strategy.scope():
    model = create_model(...)
```

### Early Stopping Based on Custom Criteria

```python
# In experiment_runner.py, modify:
class CustomCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs['crps'] < threshold:
            self.model.stop_training = True
```

## References

- **Quantile Regression**: Koenker & Hallock (2001)
- **CRPS**: Gneiting & Raftery (2007) - "Strictly Proper Scoring Rules"
- **Distributional RL**: Bellemare et al. (2017)
- **Informer**: Zhou et al. (2021) - "Informer: Beyond Efficient Transformer"
- **K-Fold CV**: Deep-Model-Identification-Toolbox implementation

## Support

For issues:
1. Check logs in `experiments/results/{experiment_name}/logs/`
2. Review `experiment_state.json` for failed configurations
3. Test with small `--dry-run` first
4. Open issue with experiment config and error logs
