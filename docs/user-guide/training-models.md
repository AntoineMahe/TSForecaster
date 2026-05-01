# Training Models

Complete guide to training models with TSForecaster.

## Quick Start

### Basic Training
```bash
# Train LSTM with default settings
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 50
```

### Using Your Own Data
```bash
# CSV data
docker compose exec tsforecastertraining python3 train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product your_dataset \
  --model CNN \
  --epochs 100

# Synthetic data (for testing)
docker compose exec tsforecastertraining python3 train.py \
  --source-type synthetic \
  --model MLP \
  --epochs 20
```

## Available Models

| Model | Type | Description | Use Case |
|-------|------|-------------|----------|
| MLP | Feed-forward | Multi-Layer Perceptron | Simple baseline |
| CNN | Convolutional | 1D convolutions | Pattern recognition |
| MHCNN | Convolutional | Multi-Head CNN | Parallel features |
| RNN | Recurrent | Basic RNN | Short sequences |
| LSTM | Recurrent | Long Short-Term Memory | Long sequences |
| GRU | Recurrent | Gated Recurrent Unit | Efficient sequences |
| Attention | Attention | Single-head attention | Focus mechanisms |
| MHA | Attention | Multi-head attention | Complex relationships |
| Informer | Transformer | Encoder-decoder | Long-range forecasting |
| TransformerDecoder | Transformer | GPT-style decoder | Autoregressive |

## Training Schemes

### Uniform (Default)
Standard random sampling from training data.
```bash
python3 train.py --model LSTM --training-scheme uniform
```

### PER (Prioritized Experience Replay)
Samples based on training loss priority.
```bash
python3 train.py --model LSTM --training-scheme per \
  --per-alpha 0.6 --per-beta 0.4
```

### GRAD (Gradient-Based Sampling)
Per-sample priorities via the Katharopoulos & Fleuret (2018) gradient
upper-bound `‖∂L/∂ŷ‖₂`, computed in one batched backward pass per
superbatch. This is the v0.2 default; pass `--grad-use-loss-based` to
fall back to the v0.1 loss-magnitude proxy.
```bash
python3 train.py --model LSTM --training-scheme grad \
  --superbatch-size 256 --batch-size 64
```

## Configuration Options

### Model Parameters
```bash
--model LSTM                    # Model architecture
--hidden-units 128 64 32        # Layer sizes
--dropout 0.1                   # Dropout rate
--activation relu               # Activation function
```

### Training Parameters
```bash
--epochs 100                    # Training epochs
--batch-size 32                 # Batch size
--learning-rate 0.001           # Learning rate
--early-stopping-patience 10    # Early stopping
```

### Data Parameters
```bash
--sequence-length 60            # Input sequence length
--horizon 1                     # Prediction horizon
--target-columns close volume   # Prediction targets
--train-ratio 0.7               # Training split
--val-ratio 0.2                 # Validation split
```

## K-Fold Cross-Validation

### Single Fold
```bash
python3 train_kfold.py \
  --product btc_eur_5m \
  --model LSTM \
  --use-kfold \
  --n-folds 5 \
  --test-idx 4 \
  --val-idx 3 \
  --epochs 50
```

### All Folds (Exhaustive)
```bash
python3 train_kfold.py \
  --product btc_eur_5m \
  --model CNN \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds \
  --epochs 100
```

## Advanced Features

### Distributional Forecasting
Predict full probability distributions instead of point estimates.
```bash
python3 train.py \
  --model LSTM \
  --use-distributional \
  --quantiles 0.1 0.25 0.5 0.75 0.9
```

### Multi-Granularity Learning
Combine multiple time scales for better predictions.
```bash
python3 train.py \
  --model MultiGranularityAttention \
  --use-multi-granularity \
  --granularities 5m 1h 1d
```

### Multivariate Prediction
Predict multiple features simultaneously.
```bash
python3 train.py \
  --model LSTM \
  --target-columns close high low volume \
  --multivariate
```

## Monitoring Training

### TensorBoard
```bash
# Start TensorBoard
docker compose exec tsforecastertraining tensorboard \
  --logdir=logs/tensorboard --host=0.0.0.0 --port=6006

# Access at http://localhost:6006
```

### Training Logs
```bash
# Follow training progress
docker compose logs -f tsforecastertraining

# View specific experiment
tail -f logs/LSTM_btc_eur_5m_20251227_154812.log
```

## Results and Visualization

Training automatically generates:
- **Prediction plots**: Ground truth vs predictions
- **Error analysis**: Residual diagnostics
- **Performance metrics**: MAE, RMSE, R², MAPE
- **HTML report**: Interactive results summary

Results saved to: `results/{model}_{product}_{timestamp}/`

## Troubleshooting

### Common Issues

#### Out of Memory
```bash
# Reduce batch size
--batch-size 16

# Use smaller model
--hidden-units 32 16

# Reduce sequence length
--sequence-length 30
```

#### Poor Performance
```bash
# Increase model capacity
--hidden-units 128 64 32

# More training epochs
--epochs 200

# Try different model
--model Attention
```

#### Training Too Slow
```bash
# Use GRAD training scheme
--training-scheme grad --superbatch-size 256 --batch-size 64

# Reduce data size
--train-ratio 0.5

# Use GPU
# (automatically detected if available)
```

## Best Practices

### Model Selection
1. **Start simple**: Begin with MLP baseline
2. **Try CNN**: Good for pattern recognition
3. **Use LSTM/GRU**: For sequential dependencies
4. **Consider Attention**: For complex relationships
5. **Transformers**: For long-range dependencies

### Hyperparameter Tuning
1. **Batch size**: Start with 32, adjust based on memory
2. **Learning rate**: Start with 0.001, reduce if unstable
3. **Hidden units**: Start small, increase if underfitting
4. **Sequence length**: Balance context vs computation

### Training Strategy
1. **Use early stopping**: Prevent overfitting
2. **Monitor validation loss**: Check for overfitting
3. **Try different schemes**: PER/GRAD for efficiency
4. **Use K-fold**: For robust evaluation

### Data Preparation
1. **Check data quality**: Handle missing values
2. **Normalize features**: Improves training stability
3. **Choose targets carefully**: Predict what matters
4. **Validate splits**: Ensure chronological order

For more details, see:
- [Data Formats](data-formats.md) - Data preparation
- [Configuration](configuration.md) - Advanced settings
- [Visualization](visualization.md) - Results analysis
