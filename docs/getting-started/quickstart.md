# Quick Start Guide

Get up and running with TSForecaster in minutes.

## Prerequisites

- Docker and Docker Compose installed
- NVIDIA GPU with nvidia-docker2 (for GPU training, optional)
- Git for cloning repositories

## Installation

### 1. Clone Repository
```bash
git clone https://github.com/AntoineMahe/TSForecaster.git
cd TSForecaster
```

### 2. Start Database (Optional)
If using PostgreSQL data source:
```bash
# Clone and start timeseriesdb
git clone https://github.com/AntoineMahe/timeseriesdb.git ../timeseriesdb
cd ../timeseriesdb && docker compose up -d postgres
cd ../TSForecaster
```

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env with your settings (database credentials, etc.)
```

### 4. Start TSForecaster
```bash
docker compose up -d
```

## First Training Run

### Run the End-to-End Tutorial (recommended first step)
The newcomer-friendly walkthrough trains four models on synthetic data
and produces a fan chart + calibration table — no setup beyond the
container:

```bash
docker compose exec tsforecastertraining python3 examples/tutorial.py
# Outputs: results/tutorial/{metrics.txt, attention_fan_chart_h1.png}
```

The tutorial uses the real `Config` + `TimeSeriesDataPipeline` + `Trainer`
path, so it doubles as a working reference for the framework's intended
usage.

### Using Built-in Data
```bash
# Train LSTM model with synthetic data
docker compose exec tsforecastertraining python3 train.py \
  --source-type synthetic \
  --model LSTM \
  --epochs 10

# Results saved to: results/LSTM_synthetic_YYYYMMDD_HHMMSS/
```

### Using Your Own CSV Data
```bash
# 1. Prepare your CSV file (see USER_DATA_GUIDE.md for format)
mkdir -p user_data/csv
cp /path/to/your/data.csv user_data/csv/

# 2. Train model
docker compose exec tsforecastertraining python3 train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product your_data_filename \
  --model MLP \
  --epochs 20
```

### Using PostgreSQL Data
```bash
# Train with cryptocurrency data (requires timeseriesdb)
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model CNN \
  --epochs 50
```

## View Results

### Training Logs
```bash
# Follow training progress
docker compose logs -f tsforecastertraining

# View specific experiment log
ls logs/
cat logs/LSTM_synthetic_20251227_143022.log
```

### Visualizations
```bash
# Results are automatically generated in results/ directory
ls results/LSTM_synthetic_20251227_143022/
# Contains:
# - single_step_predictions.png
# - error_analysis.png  
# - prediction_intervals.png
# - metrics.txt
# - HTML report
```

### TensorBoard (Optional)
```bash
# Start TensorBoard
docker compose exec tsforecastertraining tensorboard --logdir=logs/tensorboard --host=0.0.0.0 --port=6006

# Access at http://localhost:6006
```

## Available Models

| Model | Description | Use Case |
|-------|-------------|----------|
| MLP | Multi-Layer Perceptron | Simple baseline |
| CNN | Convolutional Neural Network | Pattern recognition |
| MHCNN | Multi-Head CNN | Parallel feature extraction |
| RNN | Recurrent Neural Network | Basic sequences |
| LSTM | Long Short-Term Memory | Long sequences |
| GRU | Gated Recurrent Unit | Efficient sequences |
| Attention | Single-head attention | Focus mechanisms |
| MHA | Multi-head attention | Complex relationships |
| Informer | Encoder-decoder transformer | Long-range forecasting |
| TransformerDecoder | GPT-style decoder | Autoregressive prediction |

## Training Options

### Basic Parameters
```bash
--model LSTM              # Model architecture
--epochs 50               # Training epochs
--batch-size 32           # Batch size
--learning-rate 0.001     # Learning rate
--hidden-units 64 32      # Layer sizes
```

### Advanced Training Schemes
```bash
# Prioritized Experience Replay
--training-scheme per --per-alpha 0.6 --per-beta 0.4

# Gradient-Based Sampling  
--training-scheme grad --superbatch-size 256 --batch-size 64
```

### Data Configuration
```bash
--source-type csv         # Data source: csv, hdf5, synthetic, postgres
--data-dir /path/to/data  # Data directory
--product dataset_name    # Dataset identifier
--target-columns close    # Prediction targets
--sequence-length 60      # Input sequence length
--horizon 1               # Prediction horizon
```

## Next Steps

1. **Explore Models**: Try different architectures with your data
2. **Advanced Training**: Experiment with PER and GRAD training schemes
3. **K-Fold Validation**: Use `train_kfold.py` for robust evaluation
4. **Custom Data**: Follow the [User Data Guide](../USER_DATA_GUIDE.md)
5. **Configuration**: Learn about [configuration options](../user-guide/configuration.md)

## Common Issues

### Container Won't Start
```bash
# Check Docker status
docker compose ps

# View container logs
docker compose logs tsforecastertraining
```

### Database Connection Issues
```bash
# Verify timeseriesdb is running
cd ../timeseriesdb && docker compose ps

# Test connection
docker compose exec tsforecastertraining python3 test_docker_db.py
```

### GPU Not Detected
```bash
# Check GPU access
docker compose exec tsforecastertraining python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Ensure nvidia-docker2 is installed
nvidia-smi
```

### Out of Memory
```bash
# Reduce batch size
--batch-size 16

# Use smaller model
--hidden-units 32 16
```

## Getting Help

- Check the [User Guide](../user-guide/) for detailed usage
- Review [Technical Documentation](../technical/) for architecture details
- See [Development Guide](../development/) for contributing
- Open an issue on GitHub for bugs or questions

## Quick Reference

```bash
# Start services
docker compose up -d

# Train model
docker compose exec tsforecastertraining python3 train.py --model LSTM --epochs 10

# Run tests  
docker compose exec tsforecastertraining python3 run_unit_tests.py

# Interactive shell
docker compose exec tsforecastertraining bash

# Stop services
docker compose down
```

Ready to dive deeper? Check out the [Training Models](../user-guide/training-models.md) guide for advanced usage patterns.
