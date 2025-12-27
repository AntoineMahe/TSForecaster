# Forcast Quick Start Guide

## Setup (One-Time)

### 1. Prerequisites
- Docker & Docker Compose installed
- NVIDIA GPU with nvidia-docker2 (for GPU training)
- timeseriesdb PostgreSQL running:
  ```bash
  cd ../timeseriesdb
  docker compose up -d postgres
  cd ../Forcast
  ```

### 2. Configuration
Create `.env` file:
```bash
POSTGRES_PASSWORD=your_password_here
POSTGRES_USER=forcast_user
POSTGRES_DB=tsforecaster
```

### 3. Start Services
```bash
docker compose up -d
```

This starts both:
- `tsforecaster_training` - Main training container
- `tsforecaster_tensorboard` - TensorBoard visualization (http://localhost:6006)

Containers install dependencies and stay running in background.

---

## Daily Usage

### Train Models

```bash
# Using helper script (easiest)
./train.sh --product btc_eur_5m --model LSTM --epochs 50

# Direct docker exec
docker exec tsforecaster_training python train.py --product btc_eur_5m --model CNN --epochs 100

# Interactive session
docker exec -it tsforecaster_training bash
python train.py --product btc_eur_5m --model GRU --epochs 50
```

### Available Models
- **MLP** - Simple feed-forward baseline
- **CNN** - 1D convolutions for temporal patterns
- **LSTM** - Long short-term memory for sequences
- **GRU** - Faster LSTM variant
- **Attention** - Self-attention mechanism

### Run Tests

```bash
# All tests
./test.sh

# Specific test
./test.sh tests/test_database_integration.py
```

### View Results

```bash
# TensorBoard (auto-started with docker compose up)
# Just open: http://localhost:6006
# Or use helper: ./tensorboard.sh

# Check results directory
ls -lh results/

# View logs
docker logs tsforecaster_training -f
docker logs tsforecaster_tensorboard -f
```

---

## Common Workflows

### Quick Experiment
```bash
# 1. Start container (if not running)
docker compose up -d

# 2. Quick test with CNN
./train.sh --product btc_eur_5m --model CNN --epochs 5

# 3. View results
ls results/CNN_btc_eur_5m_*/
```

### Model Comparison
```bash
# Train multiple models
./train.sh --product btc_eur_5m --model MLP --epochs 50
./train.sh --product btc_eur_5m --model CNN --epochs 50
./train.sh --product btc_eur_5m --model LSTM --epochs 50
./train.sh --product btc_eur_5m --model GRU --epochs 50
./train.sh --product btc_eur_5m --model ATTENTION --epochs 50

# View all in TensorBoard
./tensorboard.sh
```

### After Code Changes
```bash
# Most changes are live (container mounts ./:/app)
# Just run training again!

./train.sh --product btc_eur_5m --model LSTM --epochs 10

# If you changed requirements.txt or Dockerfile:
docker compose down
docker compose build
docker compose up -d
```

---

## Container Management

```bash
# Status
docker ps                        # Check if running

# Logs
docker logs tsforecaster_training     # View logs
docker logs tsforecaster_training -f  # Follow logs

# Restart
docker compose restart

# Stop
docker compose down              # Stop and remove
docker compose stop              # Stop but keep

# Rebuild
docker compose build             # After Dockerfile changes
```

---

## Training Options

### Data Configuration
```bash
--product btc_eur_5m              # Required: which data product
--sequence-length 12              # Input window size
--forecast-horizon 1              # Steps ahead to predict
--train-ratio 0.7                 # Training split
--val-ratio 0.2                   # Validation split
--test-ratio 0.1                  # Test split
```

### Model Architecture
```bash
--model LSTM                      # Model type
--hidden-units 64 32              # Layer sizes
--dropout 0.1                     # Dropout rate
--activation relu                 # Activation function
```

### Training Parameters
```bash
--epochs 100                      # Training epochs
--batch-size 32                   # Batch size
--learning-rate 0.001             # Learning rate
--optimizer adam                  # Optimizer
--patience 10                     # Early stopping patience
```

### Advanced Training Schemes
```bash
--training-scheme uniform         # Default
--training-scheme per             # Prioritized Experience Replay
--training-scheme grad            # Gradient-based sampling
--training-scheme coteaching      # Co-teaching
```

---

## Output Files

After training, find results in `results/EXPERIMENT_NAME/`:

```
results/CNN_btc_eur_5m_20251123_180019/
├── predictions.png    # Time series plot
├── scatter.png        # Prediction scatter plot
└── metrics.txt        # MAE, RMSE, MAPE

checkpoints/CNN_btc_eur_5m_20251123_180019/
└── best_model        # Best model weights

logs/tensorboard/CNN_btc_eur_5m_20251123_180019/
└── ...               # TensorBoard logs

logs/CNN_btc_eur_5m_20251123_180019.log  # Training log
```

---

## Troubleshooting

### Container Won't Start
```bash
docker logs tsforecaster_training
# Check for:
# - Missing POSTGRES_PASSWORD in .env
# - timeseriesdb network doesn't exist
# - GPU driver issues
```

### Database Connection Failed
```bash
# Ensure timeseriesdb postgres is running
cd ../timeseriesdb && docker compose ps

# Restart if needed
cd ../timeseriesdb && docker compose up -d postgres
```

### "Module not found" Error
```bash
# Rebuild container
docker compose down
docker compose build
docker compose up -d
```

### Out of GPU Memory
```bash
# Use smaller batch size
./train.sh --product btc_eur_5m --model LSTM --batch-size 16 --epochs 50
```

---

## Examples

### Minimal Training Run
```bash
./train.sh --product btc_eur_5m --model MLP --epochs 10
```

### Full Configuration
```bash
./train.sh \
  --product btc_eur_5m \
  --model LSTM \
  --sequence-length 24 \
  --forecast-horizon 1 \
  --hidden-units 128 64 32 \
  --dropout 0.2 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --patience 15
```

### Interactive Development
```bash
# Enter container
docker exec -it tsforecaster_training bash

# Now you're inside - run anything:
python train.py --product btc_eur_5m --model CNN --epochs 5
pytest tests/ -v
python -c "from models import CNN; print('OK')"
nvidia-smi

# Exit when done
exit
```

---

## Next Steps

- Read `MODELS.md` for detailed model architectures
- Read `DOCKER.md` for advanced Docker usage
- Check `TODO.md` for planned features
- See `CLAUDE.md` for project architecture

---

## Quick Reference

```bash
# Start
docker compose up -d

# Train
./train.sh --product btc_eur_5m --model LSTM --epochs 50

# Test
./test.sh

# TensorBoard
./tensorboard.sh

# Stop
docker compose down
```

That's it! The container handles all dependencies and GPU access automatically.
