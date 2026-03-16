# AI Assistant Guidelines

This document provides concise guidelines for AI assistants working with TSForecaster.

## Core Workflow

### Docker-First Development
Always use Docker for consistency and reproducibility:

```bash
# Start services (once per session)
cd ../timeseriesdb && docker compose up -d postgres
cd /home/nol/Workspace/projects/ml/TSForecaster && docker compose up -d

# Execute commands via docker exec
docker compose exec tsforecastertraining python3 train.py --model LSTM --product btc_eur_5m
docker compose exec tsforecastertraining python3 run_unit_tests.py
docker compose exec tsforecastertraining bash  # Interactive shell
```

### Development Principles
1. **Test-driven development** - Write tests first
2. **Minimal viable changes** - Implement only what's needed
3. **Type safety** - Use type hints throughout
4. **Documentation** - Update docs with code changes

## Project Structure

```
TSForecaster/
├── models/              # Neural network architectures
├── training/            # Training schemes (PER, GRAD, etc.)
├── data_pipeline.py     # Data loading and preprocessing
├── trainer.py           # Main training loop
├── experiments/         # Experiment framework
├── visualization/       # Plotting and reporting
└── tests/              # 242+ unit tests
```

## Key Commands

### Testing
```bash
# All tests
docker compose exec tsforecastertraining python3 run_unit_tests.py

# Specific test suites
docker compose exec tsforecastertraining python3 tests/test_models_unit.py
docker compose exec tsforecastertraining python3 tests/test_models_gpu.py
```

### Training
```bash
# Basic training
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m --model LSTM --epochs 50

# Advanced training schemes
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m --model MHA --training-scheme grad \
  --superbatch-size 256 --batch-size 64

# K-fold cross-validation
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m --model CNN --use-kfold --n-folds 5 --run-all-folds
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
- **PER**: Prioritized Experience Replay
- **GRAD**: Gradient-Based Sampling (~50x speedup)

## Database Integration

Uses timeseriesdb package for PostgreSQL integration:
```python
from database.dbmanager import DBManager, get_training_data

with DBManager() as db:
    train_df, val_df, test_df = get_training_data(
        db, 'btc_eur_5m', start, end,
        train_ratio=0.7, val_ratio=0.2, test_ratio=0.1
    )
```

## Code Quality Standards

### Required Practices
- **Type hints** for all functions
- **Docstrings** for public methods
- **Error handling** with appropriate exceptions
- **Logging** using Python logging module
- **Tests** for new functionality

### Code Style
```python
import logging
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)

def train_model(
    model_name: str,
    product: str,
    epochs: int = 50,
    batch_size: int = 32
) -> Dict[str, Any]:
    """Train a model with specified parameters.

    Args:
        model_name: Name of model architecture
        product: Data product identifier
        epochs: Number of training epochs
        batch_size: Training batch size

    Returns:
        Dictionary containing training results

    Raises:
        ValueError: If model_name is not supported
    """
    logger.info(f"Training {model_name} on {product}")
    # Implementation here
    return {"status": "complete"}
```

## Common Tasks

### Adding New Models
1. Create model class in `models/` directory
2. Register in `models/__init__.py`
3. Add tests in `tests/test_models_unit.py`
4. Update documentation

### Adding Training Schemes
1. Implement in `training/` directory
2. Integrate with `trainer.py`
3. Add CLI arguments in `train.py`
4. Write comprehensive tests

### Data Pipeline Changes
1. Modify `data_pipeline.py`
2. Update data loaders in `data_loaders/`
3. Test with all supported formats (PostgreSQL, CSV, HDF5)
4. Validate with existing experiments

## Troubleshooting

### Common Issues
- **Database connection**: Ensure timeseriesdb postgres is running
- **GPU issues**: Check NVIDIA Docker runtime installation
- **Import errors**: Verify all dependencies in requirements.txt
- **Test failures**: Run individual test files to isolate issues

### Debug Commands
```bash
# Check database connectivity
docker compose exec tsforecastertraining python3 test_docker_db.py

# Verify GPU access
docker compose exec tsforecastertraining python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Interactive debugging
docker compose exec tsforecastertraining python3 -i
```

## Performance Guidelines

### Optimization Priorities
1. **Vectorized operations** over loops
2. **Batch processing** for data operations
3. **GPU utilization** for model training
4. **Efficient data loading** with tf.data
5. **Memory management** for large datasets

### Monitoring
- Use TensorBoard for training metrics
- Monitor GPU utilization during training
- Profile memory usage for large experiments
- Track experiment results in structured format

## Best Practices

### Code Organization
- Keep functions under 50 lines
- Use descriptive variable names
- Separate concerns (data, model, training)
- Follow existing patterns and conventions

### Testing Strategy
- Unit tests for individual components
- Integration tests for full workflows
- GPU tests for model training
- Database tests for data operations

### Documentation
- Update docstrings with code changes
- Maintain README files in subdirectories
- Document configuration options
- Provide usage examples

This guide focuses on practical, actionable information for efficient development. For detailed technical information, consult the full documentation in the `docs/` directory.
