# Model Architectures

Forcast supports multiple deep learning architectures for time-series forecasting. All models follow a consistent interface and configuration system.

## Available Models

### 1. MLP (Multi-Layer Perceptron)
Simple feed-forward network.

**Architecture**: Input → Flatten → Dense layers → Output

**Usage**:
```bash
python train.py --product btc_eur_5m --model MLP --epochs 50
```

**Configuration** (default):
- `hidden_units`: [64, 32] - Dense layer sizes
- `dropout`: 0.1
- `activation`: 'relu'

---

### 2. CNN (Convolutional Neural Network)
1D convolutions for temporal pattern extraction.

**Architecture**: Input → Conv1D layers → Pooling → Flatten → Dense layers → Output

**Usage**:
```bash
python train.py --product btc_eur_5m --model CNN --epochs 50
```

**Configuration** (defaults in ModelConfig):
- `conv_filters`: [32, 64, 128] - Number of filters per conv layer
- `kernel_size`: 3 - Convolutional kernel size
- `pool_size`: 2 - Max pooling size (0 = no pooling)
- `hidden_units`: [64, 32] - Dense decoder layers
- `dropout`: 0.1
- `activation`: 'relu'

---

### 3. LSTM (Long Short-Term Memory)
Recurrent network with long-term memory capabilities.

**Architecture**: Input → Stacked LSTM layers → Dense layers → Output

**Usage**:
```bash
python train.py --product btc_eur_5m --model LSTM --epochs 50
```

**Configuration** (defaults in ModelConfig):
- `lstm_units`: [64, 32] - Hidden state sizes for each LSTM layer
- `hidden_units`: [64, 32] - Dense decoder layers
- `dropout`: 0.1 - Dropout rate
- `recurrent_dropout`: 0.0 - Dropout for recurrent connections
- `activation`: 'relu'

---

### 4. GRU (Gated Recurrent Unit)
Faster variant of LSTM with fewer parameters.

**Architecture**: Input → Stacked GRU layers → Dense layers → Output

**Usage**:
```bash
python train.py --product btc_eur_5m --model GRU --epochs 50
```

**Configuration** (same as LSTM):
- `lstm_units`: [64, 32] - Reused for GRU hidden state sizes
- `hidden_units`: [64, 32] - Dense decoder layers
- `dropout`: 0.1
- `recurrent_dropout`: 0.0
- `activation`: 'relu'

---

### 5. Attention (Self-Attention / Transformer-style)
Attention mechanism for capturing long-range dependencies.

**Architecture**: Input → Embedding → Positional Encoding → Q/K/V Projections → Causal Self-Attention → Feed-Forward → Output

**Usage**:
```bash
python train.py --product btc_eur_5m --model ATTENTION --epochs 50
# Aliases: ATTN, ATTNSP
```

**Configuration** (defaults in ModelConfig):
- `attention_dim`: 64 - Embedding/attention dimension
- `hidden_units`: [64, 32] - Feed-forward layers after attention
- `dropout`: 0.1
- `activation`: 'relu'

**Features**:
- Positional encoding for temporal information
- Causal masking (prevents future information leakage)
- Based on original toolbox ATTNSP architecture

---

## Model Comparison

| Model | Parameters | Speed | Memory | Best For |
|-------|------------|-------|--------|----------|
| MLP | Low | Fast | Low | Baseline, simple patterns |
| CNN | Medium | Fast | Low | Local temporal patterns |
| LSTM | High | Medium | High | Long-term dependencies |
| GRU | Medium-High | Medium | Medium | Long-term deps (faster than LSTM) |
| Attention | High | Slow | High | Complex dependencies, long sequences |

---

## Configuration Notes

### Adding Model-Specific Parameters

Models can access additional configuration via `config.model.*` attributes with defaults:

```python
# In model code
self.some_param = getattr(config.model, 'some_param', default_value)
```

### Extending ModelConfig

To add parameters persistently, edit `/home/nol/Workspace/TSForecaster/config.py`:

```python
@dataclass
class ModelConfig:
    model_type: str
    hidden_units: List[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.1
    activation: str = 'relu'

    # CNN-specific
    conv_filters: List[int] = field(default_factory=lambda: [32, 64, 128])
    kernel_size: int = 3
    pool_size: int = 2

    # LSTM/GRU-specific
    lstm_units: List[int] = field(default_factory=lambda: [64, 32])
    recurrent_dropout: float = 0.0

    # Attention-specific
    attention_dim: int = 64
```

---

## Training Examples

### Quick test (5 epochs):
```bash
python train.py --product btc_eur_5m --model CNN --epochs 5
```

### Full training with custom parameters:
```bash
python train.py --product btc_eur_5m --model LSTM --epochs 100 --batch_size 64 --lr 0.001
```

### Using Docker:
```bash
docker compose run --rm forcasttraining python train.py --product btc_eur_5m --model GRU --epochs 50
```

---

## Visualization

All models automatically generate:
- `predictions.png` - Time series plot
- `scatter.png` - Prediction scatter plot
- `metrics.txt` - Performance metrics (MAE, RMSE, MAPE)

TensorBoard logs are saved to `./logs/tensorboard/`.

Launch TensorBoard:
```bash
./tensorboard.sh
# Access at http://localhost:6006
```

---

## Implementation Details

All models inherit from `BaseForecaster` (models/base.py) which provides:
- Consistent `call(inputs, training=False)` interface
- Automatic logging via `self.logger`
- Configuration serialization via `get_config()`

### Adding a New Model

1. Create `models/your_model.py`:
```python
from .base import BaseForecaster

class YourModel(BaseForecaster):
    def __init__(self, config, output_dim=1, name='YourModel', **kwargs):
        super().__init__(config, name=name, **kwargs)
        # Build layers

    def call(self, inputs, training=False):
        # Forward pass
        return outputs
```

2. Add to `models/__init__.py`:
```python
from .your_model import YourModel
__all__ = [..., 'YourModel']
```

3. Add to `train.py` create_model():
```python
elif model_type == 'YOURMODEL':
    model = YourModel(config, output_dim=1)
```

---

## References

Based on the original **Deep-Model-Identification-Toolbox** TensorFlow 1.x implementation, migrated to TensorFlow 2.x with modern best practices.
