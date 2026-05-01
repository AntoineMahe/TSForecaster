# AI Assistant Guidelines (CLAUDE.md)

**Quick Reference**: For detailed documentation, see [docs/development/ai-assistant.md](docs/development/ai-assistant.md)

## Essential Workflow

### Docker-First Development
```bash
# Start services (once per session)
cd ../timeseriesdb && docker compose up -d postgres
cd /home/nol/Workspace/projects/ml/TSForecaster && docker compose up -d

# Execute commands via docker exec
docker compose exec tsforecastertraining python3 train.py --model LSTM --product btc_eur_5m
docker compose exec tsforecastertraining python3 run_unit_tests.py
docker compose exec tsforecastertraining bash  # Interactive shell

# Stop when done
docker compose down
```

## Project Overview

TSForecaster is an experimental time-series forecasting framework with 13+ model architectures, distributional forecasting, and advanced training schemes.

**Key Features:**
- Models: MLP, CNN, RNN/LSTM/GRU, Attention, Transformers (Informer, Decoder)
- Training: Uniform, PER (Prioritized Experience Replay), GRAD (Gradient-Based Sampling)
- Data: PostgreSQL, CSV, HDF5, Synthetic sources
- Evaluation: K-fold cross-validation, distributional metrics

**Status**: Publication-ready (v0.2.0) — 443+ tests passing; JINT paper claim quantitatively reproduced (see `experiments/paper_reproduction_jint/REPORT.md`).

## Quick Commands

### Training
```bash
# Basic training
docker compose exec tsforecastertraining python3 train.py --product btc_eur_5m --model LSTM --epochs 50

# Advanced training schemes
docker compose exec tsforecastertraining python3 train.py --product btc_eur_5m --model MHA --training-scheme grad --superbatch-size 256 --batch-size 64

# K-fold cross-validation
docker compose exec tsforecastertraining python3 train_kfold.py --product btc_eur_5m --model CNN --use-kfold --n-folds 5 --run-all-folds
```

### Testing
```bash
# All tests
docker compose exec tsforecastertraining python3 run_unit_tests.py

# Specific test suites
docker compose exec tsforecastertraining python3 tests/test_models_unit.py
docker compose exec tsforecastertraining python3 tests/test_models_gpu.py
```

## Available Models

- **MLP**: Multi-Layer Perceptron
- **CNN**: Convolutional Neural Network  
- **MHCNN**: Multi-Head CNN
- **RNN/LSTM/GRU**: Recurrent networks
- **Attention/MHA**: Attention mechanisms
- **Informer**: Encoder-decoder transformer
- **TransformerDecoder**: GPT-style decoder

## Training Schemes

- **Uniform**: Standard random sampling
- **PER**: Prioritized Experience Replay (`--training-scheme per --per-alpha 0.6 --per-beta 0.4`)
- **GRAD**: Gradient-Based Sampling (`--training-scheme grad --superbatch-size 256 --batch-size 64`)

## Database Integration

Uses timeseriesdb package for PostgreSQL:
```python
from database.dbmanager import DBManager, get_training_data

with DBManager() as db:
    train_df, val_df, test_df = get_training_data(db, 'btc_eur_5m', start, end)
```

## Code Standards

- **Type hints** for all functions
- **Docstrings** for public methods  
- **Tests** for new functionality
- **Logging** using Python logging module
- **Error handling** with appropriate exceptions

## Development Guidelines

1. **Test-driven development** - Write tests first
2. **Minimal changes** - Implement only what's needed
3. **Follow patterns** - Use existing code patterns
4. **Update docs** - Keep documentation current
5. **Docker workflow** - Use containers for consistency

## Common Tasks

### Adding Models
1. Create model class in `models/` directory
2. Register in `models/__init__.py`
3. Add tests in `tests/test_models_unit.py`
4. Update documentation

### Adding Training Schemes
1. Implement in `training/` directory
2. Integrate with `trainer.py`
3. Add CLI arguments in `train.py`
4. Write comprehensive tests

## Troubleshooting

```bash
# Database connection
docker compose exec tsforecastertraining python3 test_docker_db.py

# GPU access
docker compose exec tsforecastertraining python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Interactive debugging
docker compose exec tsforecastertraining python3 -i
```

## Documentation Structure

- [Getting Started](docs/getting-started/) - Installation and quick start
- [User Guide](docs/user-guide/) - Training and configuration
- [Technical Docs](docs/technical/) - Architecture and algorithms
- [Development](docs/development/) - Contributing and testing
- [Reference](docs/reference/) - API and CLI documentation

**For complete guidelines, see [docs/development/ai-assistant.md](docs/development/ai-assistant.md)**
