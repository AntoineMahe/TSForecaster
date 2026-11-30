# Configuration

Complete guide to TSForecaster configuration options and settings.

## Configuration Methods

### 1. Command Line Arguments (Recommended)
```bash
docker compose exec tsforecastertraining python3 train.py \
  --model LSTM \
  --epochs 100 \
  --batch-size 32 \
  --learning-rate 0.001
```

### 2. Environment Variables (.env)
```bash
# .env file
DEFAULT_EPOCHS=50
DEFAULT_BATCH_SIZE=32
DEFAULT_LEARNING_RATE=0.001
POSTGRES_HOST=postgres
POSTGRES_PASSWORD=your_password
```

### 3. YAML Configuration Files
```yaml
# config.yaml
model:
  name: LSTM
  hidden_units: [128, 64, 32]
  dropout: 0.1

training:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001

data:
  sequence_length: 60
  horizon: 1
  target_columns: [close]
```

## Model Configuration

### Architecture Parameters
```bash
# Model selection
--model LSTM                    # Architecture type

# Layer configuration
--hidden-units 128 64 32        # Layer sizes (space-separated)
--dropout 0.1                   # Dropout rate (0.0-1.0)
--activation relu               # Activation function

# Model-specific parameters
--num-heads 8                   # Multi-head attention heads
--conv-filters 32 64 128        # CNN filter sizes
--kernel-size 3                 # CNN kernel size
```

### Available Models
| Model | Parameters | Description |
|-------|------------|-------------|
| MLP | hidden_units, dropout | Feed-forward network |
| CNN | conv_filters, kernel_size, hidden_units | 1D convolutions |
| MHCNN | conv_filters, num_heads | Multi-head CNN |
| LSTM | hidden_units, dropout | Long short-term memory |
| GRU | hidden_units, dropout | Gated recurrent unit |
| Attention | hidden_units, num_heads | Self-attention |
| MHA | hidden_units, num_heads | Multi-head attention |
| Informer | d_model, num_heads, num_layers | Transformer encoder-decoder |
| TransformerDecoder | d_model, num_heads, num_layers | GPT-style decoder |

## Training Configuration

### Basic Training Parameters
```bash
--epochs 100                    # Number of training epochs
--batch-size 32                 # Training batch size
--learning-rate 0.001           # Initial learning rate
--optimizer adam                # Optimizer (adam, sgd, rmsprop)
--loss mse                      # Loss function (mse, mae, huber)
```

### Advanced Training Options
```bash
--early-stopping-patience 10    # Early stopping patience
--reduce-lr-patience 5          # Learning rate reduction patience
--reduce-lr-factor 0.5          # Learning rate reduction factor
--min-lr 1e-7                   # Minimum learning rate
--gradient-clip-norm 1.0        # Gradient clipping norm
```

### Training Schemes
```bash
# Uniform sampling (default)
--training-scheme uniform

# Prioritized Experience Replay
--training-scheme per \
  --per-alpha 0.6 \
  --per-beta 0.4 \
  --per-epsilon 1e-6 \
  --per-refresh-rate 3000   # paper protocol: refresh priorities every 3k iters

# Gradient-based sampling (default uses Katharopoulos & Fleuret ∂L/∂ŷ
# upper-bound; opt into the v0.1 loss-magnitude proxy with
# --grad-use-loss-based)
--training-scheme grad \
  --superbatch-size 256 \
  --batch-size 64
```

### Memory & data-pipeline knobs (v0.2+)

The `TrainingConfig` exposes two OOM-prevention knobs that ship with
paper-safe defaults; tune them when your dataset or hardware is at the
edges of those defaults.

```python
@dataclass
class TrainingConfig:
    # ... other fields ...
    pin_dataset_to_cpu: bool = True
    shuffle_buffer_size: int = 100_000
    grad_use_loss_based: bool = False
    lr_warmup_steps: int = 0
    lr_decay_steps: int = 0
    lr_min_fraction: float = 0.0
    clipnorm: float | None = None
```

- **`pin_dataset_to_cpu`** (default `True`) — when True, source tensors
  for `tf.data.Dataset.from_tensor_slices` are created on `/CPU:0` so
  multi-million-window datasets don't get uploaded to the GPU as one
  block and OOM. Streamed batches still go to the GPU at iteration
  time via `prefetch`. Set False if you have a small dataset and a big
  GPU and want the (modest) speedup from GPU-resident sources.
- **`shuffle_buffer_size`** (default `100_000`) — cap on the
  `tf.data.shuffle` buffer. There's no quality benefit beyond
  ~hundreds of thousands of items, and the buffer consumes
  proportional host memory. Set to `0` for "no cap, buffer = full
  dataset" (only do that if it fits in RAM).
- **`grad_use_loss_based`** (default `False`) — see the
  [training schemes algorithms doc](../technical/training-schemes.md)
  for the full discussion.
- **`lr_warmup_steps`** / **`lr_decay_steps`** / **`lr_min_fraction`**
  (default `0` / `0` / `0.0`, schedule off) — linear warm-up over
  `lr_warmup_steps` optimizer steps, then cosine decay over
  `lr_decay_steps` down to `learning_rate * lr_min_fraction`. Cannot be
  combined with reduce-on-plateau: set `reduce_lr_patience` above
  `patience` and `epochs`, or the Trainer raises.
- **`clipnorm`** (default `None`, off) — global gradient-norm clipping
  threshold; must be > 0 when set.

These four keys can also be set in the `training:` section of an
experiment YAML. `ContinuousRNNTrainer` refuses them.

## Data Configuration

### Data Source Settings
```bash
--source-type csv               # Data source (csv, hdf5, postgres, synthetic)
--data-dir /app/data/csv        # Data directory
--product dataset_name          # Dataset identifier
```

### Sequence Configuration
```bash
--sequence-length 60            # Input sequence length
--horizon 1                     # Prediction horizon (steps ahead)
--stride 1                      # Sampling stride
--overlap 0.5                   # Sequence overlap ratio
```

### Target Configuration
```bash
# Single target (univariate)
--target-columns close

# Multiple targets (multivariate)  
--target-columns close volume

# All features as targets
--multivariate

# Feature selection
--feature-columns open high low close volume
```

### Data Splits
```bash
--train-ratio 0.7               # Training data ratio
--val-ratio 0.2                 # Validation data ratio
--test-ratio 0.1                # Test data ratio
--shuffle-data                  # Shuffle before splitting
```

## Advanced Features

### Distributional Forecasting
```bash
--use-distributional            # Enable quantile regression
--quantiles 0.1 0.25 0.5 0.75 0.9  # Quantile levels
--crossing-penalty 1.0          # Quantile crossing penalty weight
```

### Multi-Granularity Learning
```bash
--use-multi-granularity         # Enable multi-granularity
--granularities 5m 1h 1d        # Time granularities
--granularity-weights 0.5 0.3 0.2  # Granularity importance weights
```

### K-Fold Cross-Validation
```bash
--use-kfold                     # Enable k-fold CV
--n-folds 5                     # Number of folds
--test-idx 4                    # Test fold index
--val-idx 3                     # Validation fold index
--run-all-folds                 # Run all fold combinations
```

## Database Configuration

### PostgreSQL Settings (.env)
```bash
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_DB=tsforecaster
POSTGRES_USER=tsforecaster_user
POSTGRES_PASSWORD=your_secure_password
POSTGRES_SSLMODE=prefer
```

### Connection Pool Settings
```bash
POSTGRES_POOL_SIZE=5
POSTGRES_MAX_OVERFLOW=10
POSTGRES_POOL_TIMEOUT=30
POSTGRES_POOL_RECYCLE=3600
```

## Output Configuration

### Logging Settings
```bash
--log-level INFO                # Logging level (DEBUG, INFO, WARNING, ERROR)
--log-file logs/training.log    # Log file path
--tensorboard-dir logs/tensorboard  # TensorBoard directory
```

### Checkpoint Settings
```bash
--checkpoint-dir checkpoints    # Checkpoint directory
--save-best-only                # Save only best model
--checkpoint-frequency 10       # Save every N epochs
--max-checkpoints 5             # Maximum checkpoints to keep
```

### Results Settings
```bash
--results-dir results           # Results output directory
--save-predictions              # Save prediction arrays
--generate-plots                # Generate visualization plots
--save-html-report              # Generate HTML report
```

## Performance Configuration

### GPU Settings
```bash
# Environment variables
CUDA_VISIBLE_DEVICES=0          # GPU device ID
TF_FORCE_GPU_ALLOW_GROWTH=true  # Allow GPU memory growth
TF_GPU_MEMORY_LIMIT=8192        # GPU memory limit (MB)
```

### Memory Management
```bash
--prefetch-buffer 2             # Data prefetch buffer size
--num-parallel-calls 4          # Parallel data loading calls
--cache-dataset                 # Cache dataset in memory
```

### Distributed Training
```bash
--strategy mirrored             # Distribution strategy
--num-gpus 2                    # Number of GPUs to use
--mixed-precision               # Enable mixed precision training
```

## Configuration Files

### YAML Configuration Example
```yaml
# experiment_config.yaml
experiment:
  name: "lstm_btc_experiment"
  description: "LSTM model on BTC data"

model:
  name: "LSTM"
  hidden_units: [128, 64, 32]
  dropout: 0.1
  activation: "relu"

training:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001
  optimizer: "adam"
  loss: "mse"
  early_stopping_patience: 10

data:
  source_type: "postgres"
  product: "btc_eur_5m"
  sequence_length: 60
  horizon: 1
  target_columns: ["close"]
  train_ratio: 0.7
  val_ratio: 0.2
  test_ratio: 0.1

output:
  results_dir: "results"
  checkpoint_dir: "checkpoints"
  generate_plots: true
  save_html_report: true
```

### Using Configuration Files
```bash
# Load from YAML file
docker compose exec tsforecastertraining python3 train.py \
  --config experiment_config.yaml

# Override specific parameters
docker compose exec tsforecastertraining python3 train.py \
  --config experiment_config.yaml \
  --epochs 200 \
  --batch-size 64
```

## Environment-Specific Configuration

### Development Settings
```bash
# .env.development
DEBUG=true
LOG_LEVEL=DEBUG
SAVE_CHECKPOINTS=true
GENERATE_PLOTS=true
TENSORBOARD_ENABLED=true
```

### Production Settings
```bash
# .env.production
DEBUG=false
LOG_LEVEL=INFO
SAVE_CHECKPOINTS=false
GENERATE_PLOTS=false
TENSORBOARD_ENABLED=false
MIXED_PRECISION=true
```

### Testing Settings
```bash
# .env.testing
EPOCHS=5
BATCH_SIZE=16
SEQUENCE_LENGTH=10
QUICK_TEST=true
```

## Validation and Defaults

### Parameter Validation
TSForecaster automatically validates:
- Model architecture compatibility
- Data format requirements
- Parameter value ranges
- Resource availability (GPU, memory)

### Default Values
```python
# Default configuration
DEFAULT_CONFIG = {
    'epochs': 50,
    'batch_size': 32,
    'learning_rate': 0.001,
    'sequence_length': 60,
    'horizon': 1,
    'hidden_units': [64, 32],
    'dropout': 0.1,
    'train_ratio': 0.7,
    'val_ratio': 0.2,
    'test_ratio': 0.1
}
```

## Configuration Best Practices

### Model Selection
1. **Start simple**: Begin with MLP or LSTM
2. **Increase complexity**: Add layers/units if underfitting
3. **Regularization**: Use dropout to prevent overfitting
4. **Architecture matching**: Match model to data characteristics

### Training Optimization
1. **Batch size**: Start with 32, adjust based on memory
2. **Learning rate**: Start with 0.001, use learning rate scheduling
3. **Early stopping**: Prevent overfitting with patience
4. **Gradient clipping**: Stabilize training with clipping

### Data Configuration
1. **Sequence length**: Balance context vs computation
2. **Train/val/test splits**: Maintain chronological order
3. **Target selection**: Choose meaningful prediction targets
4. **Feature engineering**: Include relevant features only

### Performance Tuning
1. **GPU utilization**: Enable mixed precision for speed
2. **Memory management**: Use data prefetching and caching
3. **Parallel processing**: Utilize multiple CPU cores
4. **Batch optimization**: Find optimal batch size for hardware

For more information:
- [Training Models](training-models.md) - Model-specific configuration
- [Data Formats](data-formats.md) - Data configuration options
- [Docker Setup](../getting-started/docker-setup.md) - Environment configuration
