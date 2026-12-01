# CLI Reference

Complete command-line interface reference for TSForecaster.

## Main Training Commands

### train.py
Primary training script for single model training.

```bash
python3 train.py [OPTIONS]
```

#### Model Selection
```bash
--model MODEL_NAME          # Model architecture (required)
```

**Available Models:**
- `MLP` - Multi-Layer Perceptron
- `CNN` - Convolutional Neural Network
- `MHCNN` - Multi-Head CNN
- `RNN` - Recurrent Neural Network
- `LSTM` - Long Short-Term Memory
- `GRU` - Gated Recurrent Unit
- `Attention` - Single-head attention
- `MHA` - Multi-head attention
- `Informer` - Informer transformer
- `TransformerDecoder` - Decoder-only transformer

#### Data Configuration
```bash
--source-type TYPE          # Data source: postgres, csv, hdf5, synthetic
--product PRODUCT           # Dataset identifier (e.g., btc_eur_5m)
--data-dir PATH             # Data directory (for csv/hdf5)
--start-date DATE           # Start date (YYYY-MM-DD)
--end-date DATE             # End date (YYYY-MM-DD)
```

#### Training Parameters
```bash
--epochs INT                # Number of training epochs (default: 50)
--batch-size INT            # Training batch size (default: 32)
--learning-rate FLOAT       # Initial learning rate (default: 0.001)
--optimizer NAME            # Optimizer: adam, sgd, rmsprop (default: adam)
--loss NAME                 # Loss function: mse, mae, huber (default: mse)
```

#### Model Architecture
```bash
--hidden-units INT [INT...] # Layer sizes (space-separated)
--dropout FLOAT             # Dropout rate (default: 0.1)
--activation NAME           # Activation function (default: relu)
--num-heads INT             # Attention heads (default: 8)
--d-model INT               # Model dimension (default: 128)
--num-layers INT            # Number of layers (default: 3)
```

#### Data Processing
```bash
--sequence-length INT       # Input sequence length (default: 60)
--horizon INT               # Prediction horizon (default: 1)
--target-columns COL [COL...] # Target columns (space-separated)
--feature-columns COL [COL...] # Feature columns (space-separated)
--multivariate              # Predict all features
--train-ratio FLOAT         # Training data ratio (default: 0.7)
--val-ratio FLOAT           # Validation data ratio (default: 0.2)
--test-ratio FLOAT          # Test data ratio (default: 0.1)
```

#### Training Schemes
```bash
--training-scheme SCHEME    # Training scheme: uniform, per, grad
--per-alpha FLOAT           # PER priority exponent (default: 0.6)
--per-beta FLOAT            # PER importance sampling (default: 0.4)
--per-epsilon FLOAT         # PER priority offset (default: 1e-6)
--per-refresh-rate INT      # Refresh PER priorities every N iterations
                            # (paper's protocol uses 3000)
--superbatch-size INT       # GRAD superbatch size (default: 256)
--grad-alpha FLOAT          # GRAD priority exponent (default: 1.0)
--grad-beta FLOAT           # GRAD importance sampling (default: 0.4)
--grad-use-loss-based       # Use the v0.1 loss-magnitude proxy instead of
                            # the v0.2 default (Katharopoulos & Fleuret
                            # ∂L/∂ŷ upper-bound). Faster but theoretically
                            # weaker; produces ~PER-like behaviour.
```

#### Memory & data-pipeline
```bash
--pin-dataset-to-cpu        # (default ON) Pin source tensors of
                            # `tf.data.Dataset.from_tensor_slices` to /CPU:0
                            # so large windowed arrays don't OOM the GPU.
                            # Set the TrainingConfig knob to False if you
                            # have a small dataset and want GPU-resident
                            # sources.
--shuffle-buffer-size INT   # (default 100_000) Cap for the shuffle buffer.
                            # 0 = use the full dataset size (only do this
                            # if it fits comfortably in host memory).
```

#### Advanced Features
```bash
--use-distributional        # Enable quantile regression
--quantiles FLOAT [FLOAT...] # Quantile levels (default: 0.05 0.25 0.5 0.75 0.95)
--crossing-penalty FLOAT    # Quantile crossing penalty (default: 1.0)
--use-multi-granularity     # Enable multi-granularity learning
--granularities GRAN [GRAN...] # Time granularities (e.g., 5m 1h 1d)
```

#### Output Configuration
```bash
--experiment-name NAME      # Custom experiment name
--resume                    # Continue an existing run of this experiment name
                            # (default: error if its checkpoint exists)
--results-dir PATH          # Results directory (default: results)
--checkpoint-dir PATH       # Checkpoint directory (default: checkpoints)
--log-level LEVEL           # Logging level: DEBUG, INFO, WARNING, ERROR
--save-predictions          # Save prediction arrays
--generate-plots            # Generate visualization plots
--save-html-report          # Generate HTML report
```

#### Examples
```bash
# Basic LSTM training
python3 train.py --model LSTM --product btc_eur_5m --epochs 50

# Advanced CNN with custom parameters
python3 train.py \
  --model CNN \
  --product eth_eur_1h \
  --conv-filters 64 128 256 \
  --hidden-units 128 64 \
  --epochs 100 \
  --batch-size 64

# PER training with distributional forecasting
python3 train.py \
  --model MHA \
  --product btc_eur_5m \
  --training-scheme per \
  --per-alpha 0.6 \
  --use-distributional \
  --quantiles 0.1 0.25 0.5 0.75 0.9

# GRAD training with custom data
python3 train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product my_dataset \
  --model LSTM \
  --training-scheme grad \
  --superbatch-size 256 \
  --batch-size 64
```

### train_kfold.py
K-fold cross-validation training script.

```bash
python3 train_kfold.py [OPTIONS]
```

#### K-Fold Specific Options
```bash
--use-kfold                 # Enable k-fold CV (required)
--n-folds INT               # Number of folds (default: 5)
--test-idx INT              # Test fold index (default: 4)
--val-idx INT               # Validation fold index (default: 3)
--run-all-folds             # Run all fold combinations
--fold-results-file PATH    # Results output file
```

#### Examples
```bash
# Single fold configuration
python3 train_kfold.py \
  --model LSTM \
  --product btc_eur_5m \
  --use-kfold \
  --n-folds 5 \
  --test-idx 4 \
  --val-idx 3

# Exhaustive k-fold evaluation
python3 train_kfold.py \
  --model CNN \
  --product eth_eur_1h \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds \
  --epochs 100
```

## Utility Commands

### run_unit_tests.py
Run the complete test suite.

```bash
python3 run_unit_tests.py [OPTIONS]
```

#### Options
```bash
--verbose                   # Verbose output
--pattern PATTERN          # Test file pattern (default: test_*.py)
--failfast                  # Stop on first failure
--buffer                    # Buffer stdout/stderr
```

#### Examples
```bash
# Run all tests
python3 run_unit_tests.py

# Run specific test pattern
python3 run_unit_tests.py --pattern "test_models_*.py"

# Verbose output with fail-fast
python3 run_unit_tests.py --verbose --failfast
```

### Individual Test Files
```bash
# Model tests
python3 tests/test_models_unit.py
python3 tests/test_models_gpu.py

# Data tests
python3 tests/test_data_sources.py
python3 tests/test_pipeline_integration.py

# Training tests
python3 tests/test_trainer_unit.py
python3 tests/test_per_trainer.py
python3 tests/test_grad_trainer.py

# Database tests
python3 tests/test_database_integration.py
```

### tools/validate_data.py
Validate data format and quality.

```bash
python3 tools/validate_data.py [OPTIONS]
```

#### Options
```bash
--source-type TYPE          # Data source type
--data-dir PATH             # Data directory
--product PRODUCT           # Dataset identifier
--check-gaps                # Check for time gaps
--check-quality             # Check data quality
--output-report             # Generate validation report
```

#### Examples
```bash
# Validate CSV data
python3 tools/validate_data.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product my_dataset \
  --check-gaps \
  --check-quality

# Validate PostgreSQL product
python3 tools/validate_data.py \
  --source-type postgres \
  --product btc_eur_5m \
  --output-report
```

## Experiment Framework

### experiments/experiment_runner.py
Run batch experiments from YAML configuration.

```bash
python3 experiments/experiment_runner.py [OPTIONS]
```

#### Options
```bash
--config PATH               # YAML configuration file (required)
--experiment-id ID          # Specific experiment ID to run
--parallel                  # Run experiments in parallel
--max-workers INT           # Maximum parallel workers
--resume                    # Resume interrupted experiments
--dry-run                   # Show what would be run without executing
```

#### Examples
```bash
# Run experiment configuration
python3 experiments/experiment_runner.py \
  --config experiments/btc_multistep_comparison.yaml

# Run specific experiment
python3 experiments/experiment_runner.py \
  --config experiments/model_comparison.yaml \
  --experiment-id lstm_baseline

# Parallel execution
python3 experiments/experiment_runner.py \
  --config experiments/hyperparameter_sweep.yaml \
  --parallel \
  --max-workers 4
```

### experiments/compare_results.py
Compare and analyze experiment results.

```bash
python3 experiments/compare_results.py [OPTIONS]
```

#### Options
```bash
--results-dir PATH          # Results directory
--experiments EXP [EXP...]  # Specific experiments to compare
--metrics METRIC [METRIC...] # Metrics to compare
--output-format FORMAT     # Output format: table, json, html
--save-plots                # Generate comparison plots
```

## Visualization Commands

### TensorBoard
```bash
# Start TensorBoard server
tensorboard --logdir=logs/tensorboard --host=0.0.0.0 --port=6006

# With specific experiment
tensorboard --logdir=logs/tensorboard/LSTM_btc_eur_5m_20251227_154812
```

### generate_html_report.py
Generate standalone HTML reports.

```bash
python3 generate_html_report.py [OPTIONS]
```

#### Options
```bash
--experiment-name NAME      # Experiment name (required)
--results-dir PATH          # Results directory
--output-file PATH          # Output HTML file
--include-plots             # Include all plots
--template TEMPLATE         # HTML template
```

## Docker Commands

### Container Management
```bash
# Start services
docker compose up -d

# Execute training command
docker compose exec tsforecastertraining python3 train.py --model LSTM

# Interactive shell
docker compose exec tsforecastertraining bash

# View logs
docker compose logs -f tsforecastertraining

# Stop services
docker compose down
```

### Build and Maintenance
```bash
# Build containers
docker compose build

# Rebuild without cache
docker compose build --no-cache

# Pull latest images
docker compose pull

# Clean up
docker system prune -a
```

## Environment Variables

### Database Configuration
```bash
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_DB=tsforecaster
POSTGRES_USER=tsforecaster_user
POSTGRES_PASSWORD=your_password
```

### Training Defaults
```bash
DEFAULT_EPOCHS=50
DEFAULT_BATCH_SIZE=32
DEFAULT_LEARNING_RATE=0.001
DEFAULT_SEQUENCE_LENGTH=60
```

### System Configuration
```bash
CUDA_VISIBLE_DEVICES=0
TF_FORCE_GPU_ALLOW_GROWTH=true
LOG_LEVEL=INFO
RESULTS_DIR=results
CHECKPOINT_DIR=checkpoints
```

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error |
| 2 | Configuration error |
| 3 | Data loading error |
| 4 | Model creation error |
| 5 | Training error |
| 6 | Validation error |
| 7 | GPU/CUDA error |
| 8 | Database connection error |

## Common Usage Patterns

### Quick Testing
```bash
# Fast test with synthetic data
python3 train.py --source-type synthetic --model MLP --epochs 5

# Quick validation with small dataset
python3 train.py --product btc_eur_5m --model LSTM --epochs 10 --train-ratio 0.1
```

### Production Training
```bash
# Full training with checkpointing
python3 train.py \
  --model LSTM \
  --product btc_eur_5m \
  --epochs 200 \
  --batch-size 64 \
  --early-stopping-patience 20 \
  --save-best-only \
  --generate-plots \
  --save-html-report
```

### Hyperparameter Tuning
```bash
# Grid search with different configurations
for lr in 0.001 0.0001 0.00001; do
  for bs in 32 64 128; do
    python3 train.py \
      --model LSTM \
      --learning-rate $lr \
      --batch-size $bs \
      --experiment-name "lstm_lr${lr}_bs${bs}"
  done
done
```

### Model Comparison
```bash
# Compare different models on same data
for model in MLP CNN LSTM GRU Attention; do
  python3 train.py \
    --model $model \
    --product btc_eur_5m \
    --epochs 100 \
    --experiment-name "${model}_comparison"
done
```

For more information:
- [Training Models](../user-guide/training-models.md) - Detailed usage examples
- [Configuration](../user-guide/configuration.md) - Configuration options
- [API Reference](api.md) - Python API documentation
