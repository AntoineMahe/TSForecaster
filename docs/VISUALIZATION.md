# Visualization Guide for Forcast

Simple guide for visualizing your training experiments and predictions.

## Quick Start

### 1. TensorBoard (Real-time Training Monitoring)

**Easiest way:**
```bash
./tensorboard.sh
```

Then open your browser to: `http://localhost:6006`

**Custom port:**
```bash
./tensorboard.sh 8080  # Use port 8080
```

**What you'll see:**
- Training loss curves (updated in real-time)
- Validation loss curves
- Learning rate schedules
- Model graph
- Compare multiple experiments side-by-side

### 2. Post-Training Analysis

After training, use the `visualize.py` utilities:

```python
from visualize import quick_analysis

# Automatic analysis with plots
quick_analysis(
    model=your_model,
    test_dataset=test_ds,
    experiment_name="MLP_btc_eur_5m",
    result_dir=Path("results")
)
```

This creates:
- `predictions.png` - Actual vs Predicted over time
- `scatter.png` - Scatter plot showing prediction quality
- `multi_step_predictions.png` - Multi-horizon predictions (if applicable)
- `metrics.txt` - MAE, RMSE, MAPE

### 3. Custom Plots

```python
from visualize import plot_predictions, plot_loss_landscape

# Plot predictions
plot_predictions(
    actual=actual_values,
    predicted=predicted_values,
    title="My Experiment",
    save_path="my_plot.png"
)

# Plot training history
plot_loss_landscape(
    train_losses=[0.5, 0.3, 0.2, 0.1],
    val_losses=[0.6, 0.4, 0.25, 0.15],
    title="Training Progress",
    save_path="loss_curve.png"
)
```

## Directory Structure

After training, your files will be organized:

```
TSForecaster/
├── logs/
│   ├── tensorboard/           # TensorBoard event files
│   │   ├── MLP_btc_eur_5m_20251123_171831/
│   │   │   ├── train/
│   │   │   └── val/
│   │   └── LSTM_eth_eur_1h_.../
│   └── *.log                  # Text logs
├── checkpoints/               # Model checkpoints
│   └── MLP_btc_eur_5m_.../
│       ├── ckpt-1
│       ├── ckpt-2
│       └── ckpt-3
└── results/                   # Analysis plots
    └── MLP_btc_eur_5m_.../
        ├── predictions.png
        ├── scatter.png
        └── metrics.txt
```

## Available Plots

### 1. Predictions vs Actual
Shows your model's predictions overlaid on actual data, with error visualization.

**Use when:** You want to see how well your model tracks the real data.

### 2. Scatter Plot
Actual values (x-axis) vs Predicted values (y-axis). Perfect predictions = diagonal line.

**Use when:** You want to see if predictions are biased (over/under-predicting).

### 3. Multi-Step Predictions
For models predicting multiple timesteps ahead, shows several examples.

**Use when:** You have `forecast_horizon > 1`.

### 4. Loss Landscape
Training and validation loss over epochs, with best model marked.

**Use when:** You want to check for overfitting or convergence issues.

## Tips

### For Human Sanity

1. **Always check TensorBoard during training** - Catch issues early
2. **Compare experiments side-by-side** - TensorBoard lets you overlay multiple runs
3. **Look at predictions, not just loss** - A low loss doesn't mean useful predictions
4. **Check scatter plots for bias** - Points above diagonal = overestimating, below = underestimating

### Common Patterns

**Good convergence:**
- Loss decreases smoothly
- Train and val losses track together
- Predictions follow actual data closely

**Overfitting:**
- Train loss much lower than val loss
- Val loss starts increasing while train decreases
- Predictions look "jumpy" or over-confident

**Underfitting:**
- Both losses high and flat
- Predictions are too smooth (missing detail)
- Model not capturing patterns

### Performance Tips

- Use `max_points` parameter in `plot_predictions()` to limit points (faster rendering)
- Set `show=False` when generating many plots
- Use PNG format for faster saving

## Examples

### Example 1: Monitor Training in Real-Time

```bash
# Terminal 1: Start training
python train.py --product btc_eur_5m --model MLP --epochs 100

# Terminal 2: Launch TensorBoard
./tensorboard.sh
```

### Example 2: Analyze After Training

```python
import tensorflow as tf
from pathlib import Path
from config import parse_args
from models import MLP
from trainer import Trainer
from data_pipeline import TimeSeriesDataPipeline
from visualize import quick_analysis

# Load your trained model
config = parse_args()
model = MLP(config, output_dim=1)
trainer = Trainer(model, config)
trainer.restore_best_checkpoint()

# Build test dataset
pipeline = TimeSeriesDataPipeline(config)
_, _, test_ds = pipeline.build_datasets()

# Analyze!
results = quick_analysis(
    model=model,
    test_dataset=test_ds,
    experiment_name=config.experiment_name,
    result_dir=Path("results")
)

print(f"MAE: {results['mae']:.6f}")
print(f"Plots saved to: {results['result_dir']}")
```

### Example 3: Compare Models

In TensorBoard, you can select multiple experiments and compare them directly:

1. Start TensorBoard: `./tensorboard.sh`
2. Click the "Runs" sidebar
3. Check multiple experiments
4. All plots update to show all selected runs

## Troubleshooting

**TensorBoard shows no data:**
- Make sure you've run training first
- Check that `logs/tensorboard/` directory exists
- Verify experiment directories have files inside

**Plots look weird:**
- Check data normalization - are predictions on the same scale as actual?
- Try plotting fewer points: `plot_predictions(..., max_points=200)`
- Check for NaN values in your data

**Out of memory when plotting:**
- Reduce `max_points` parameter
- Close plots when done: `plt.close('all')`
- Use `show=False` and save to file instead

## For More Help

- TensorBoard docs: https://www.tensorflow.org/tensorboard
- Matplotlib docs: https://matplotlib.org/
- See `visualize.py` for all available functions
