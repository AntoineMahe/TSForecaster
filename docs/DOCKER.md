# Docker Workflow Guide

## Architecture

Forcast uses a **long-running container** approach for efficient development:

- **tsforecaster_training**: Long-running GPU-enabled container that stays alive
- **tsforecaster_tensorboard**: Lightweight visualization container (auto-started)
- **postgres**: External database from timeseriesdb project (shared)

## Quick Start

### 1. Start All Services

```bash
docker compose up -d
```

This starts both containers:
- **tsforecaster_training**: Installs timeseriesdb, stays running
- **tsforecaster_tensorboard**: TensorBoard on port 6006

All code is mounted for live development.

### 2. Run Training

**Option A: Using helper script (recommended)**
```bash
./train.sh --product btc_eur_5m --model LSTM --epochs 50
```

**Option B: Direct docker exec**
```bash
docker exec tsforecaster_training python train.py --product btc_eur_5m --model LSTM --epochs 50
```

**Option C: Interactive shell**
```bash
docker exec -it tsforecaster_training bash
# Now you're inside the container
python train.py --product btc_eur_5m --model CNN --epochs 10
```

### 3. Run Tests

**Option A: Using helper script**
```bash
./test.sh                                    # Run all tests
./test.sh tests/test_database_integration.py # Run specific test
```

**Option B: Direct docker exec**
```bash
docker exec tsforecaster_training pytest tests/ -v
```

### 4. View Logs

```bash
docker logs tsforecaster_training -f  # Follow container logs
docker logs tsforecaster_training     # View all logs
```

### 5. Stop Container

```bash
docker compose down              # Stop and remove container
docker compose stop              # Stop but keep container
```

---

## Container Management

### Check Container Status
```bash
docker ps                        # See running containers
docker compose ps                # See compose services
```

### Restart After Code Changes

The container has `/app` mounted, so **most code changes are live**. No restart needed!

However, restart if you:
- Changed `requirements.txt`
- Modified `docker-compose.yaml`
- Updated the Dockerfile

```bash
docker compose down
docker compose build             # Rebuild image
docker compose up -d             # Start fresh
```

### Quick Rebuild Workflow
```bash
docker compose down && docker compose build && docker compose up -d
```

---

## TensorBoard

TensorBoard runs in a **separate lightweight container** that auto-starts with `docker compose up`:

```bash
# TensorBoard is already running!
# Just open: http://localhost:6006

# Or use helper script for status:
./tensorboard.sh

# Manage TensorBoard:
docker compose stop tensorboard      # Stop only TensorBoard
docker compose restart tensorboard   # Restart TensorBoard
docker logs tsforecaster_tensorboard -f   # View logs
```

---

## Helper Scripts

### `train.sh`
Automatically starts container if needed, then runs training.

```bash
./train.sh --product btc_eur_5m --model MLP --epochs 50
./train.sh --product btc_eur_5m --model CNN --epochs 100 --batch_size 64
```

### `test.sh`
Automatically starts container if needed, then runs tests.

```bash
./test.sh                                    # All tests
./test.sh tests/test_database_integration.py # Specific test
./test.sh tests/test_models.py::TestMLP      # Specific test class
```

### `tensorboard.sh`
Starts TensorBoard in separate container.

```bash
./tensorboard.sh         # Default port 6006
./tensorboard.sh 8080    # Custom port
```

---

## Development Workflow

### Typical Session

```bash
# 1. Start container (once)
docker compose up -d

# 2. Edit code in your editor
vim models/lstm.py

# 3. Run training (code is live-mounted, no restart needed)
./train.sh --product btc_eur_5m --model LSTM --epochs 10

# 4. Run tests
./test.sh

# 5. View results in TensorBoard
./tensorboard.sh

# 6. When done
docker compose down
```

### After Dependency Changes

```bash
# If you modified requirements.txt or Dockerfile
docker compose down
docker compose build
docker compose up -d
```

---

## Advanced Usage

### Run Arbitrary Commands

```bash
# Python REPL
docker exec -it tsforecaster_training python

# IPython
docker exec -it tsforecaster_training ipython

# Check installed packages
docker exec tsforecaster_training pip list

# Database connection test
docker exec tsforecaster_training python -c "from database.dbmanager import DBManager; print('DB OK')"
```

### Access GPU Info

```bash
docker exec tsforecaster_training nvidia-smi
```

### File Operations

```bash
# Copy results out of container
docker cp tsforecaster_training:/app/results/experiment_name ./local_results

# Copy file into container
docker cp local_file.py tsforecaster_training:/app/
```

---

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker compose logs forcasttraining

# Common issues:
# 1. POSTGRES_PASSWORD not set in .env
# 2. timeseriesdb network doesn't exist
# 3. GPU driver issues
```

### Database Connection Failed

```bash
# Ensure timeseriesdb postgres is running
cd ../timeseriesdb
docker compose ps

# If not running:
cd ../timeseriesdb
docker compose up -d postgres
```

### GPU Not Available

```bash
# Check nvidia-docker setup
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi

# If that fails, check:
# 1. nvidia-docker2 installed?
# 2. Docker daemon restarted after nvidia-docker install?
```

### "Container already exists" Error

```bash
# Remove old container
docker rm -f tsforecaster_training

# Start fresh
docker compose up -d
```

---

## Comparison: Old vs New Workflow

### Old Workflow (docker compose run)
```bash
# Created NEW container every time
docker compose run --rm forcasttraining python train.py --model MLP

# Problems:
# - Slow startup (reinstalls packages every time)
# - Creates temporary containers
# - Can't easily exec into running training
```

### New Workflow (long-running container)
```bash
# Start once
docker compose up -d

# Run many times (fast!)
./train.sh --model MLP
./train.sh --model LSTM
./train.sh --model CNN

# Benefits:
# - Fast (container already running)
# - Persistent (same container, proper lifecycle)
# - Interactive (can exec in anytime)
# - Clean logs (docker logs tsforecaster_training)
```

---

## Network Architecture

```
┌─────────────────────────────────────────────────┐
│  timeseriesdb_network (external)                │
│                                                  │
│  ┌──────────────────┐      ┌─────────────────┐ │
│  │ tsforecaster_training │─────→│ postgres        │ │
│  │ (this project)   │      │ (timeseriesdb)  │ │
│  └──────────────────┘      └─────────────────┘ │
└─────────────────────────────────────────────────┘

┌─────────────────────┐
│ tsforecaster_tensorboard │  (separate network)
│ http://localhost:6006
└─────────────────────┘
```

---

## Files Overview

- `docker-compose.yaml` - Main training container definition
- `docker-compose.tensorboard.yaml` - Separate TensorBoard service
- `docker/Dockerfile` - Training container image
- `train.sh` - Helper to run training
- `test.sh` - Helper to run tests
- `tensorboard.sh` - Helper to start TensorBoard
- `.env` - Environment variables (POSTGRES_PASSWORD, etc.)

---

## Best Practices

1. **Keep container running** during development
2. **Use helper scripts** for common tasks
3. **Rebuild only when needed** (dependencies, Dockerfile)
4. **Check logs** if something fails: `docker logs tsforecaster_training`
5. **Use exec -it** for interactive debugging
6. **Stop cleanly** with `docker compose down` when done
