# Models

Complete reference for TSForecaster's neural network architectures.

## Model Overview

TSForecaster supports 13+ model architectures across different paradigms:

| Category | Models | Description |
|----------|--------|-------------|
| **Feed-forward** | MLP, CNN, MHCNN | Simple to complex pattern recognition |
| **Recurrent** | RNN, LSTM, GRU | Sequential dependencies |
| **Attention** | Attention, MHA | Focus mechanisms |
| **Transformers** | Informer, TransformerDecoder | Long-range dependencies |
| **Distributional** | All + Quantile heads | Uncertainty quantification |

## Feed-Forward Models

### MLP (Multi-Layer Perceptron)
Simple baseline model with fully connected layers.

**Architecture:**
```
Input → Flatten → Dense(64) → Dropout → Dense(32) → Dense(output)
```

**Usage:**
```bash
python3 train.py --model MLP --hidden-units 64 32 --dropout 0.1
```

**Parameters:**
- `hidden_units`: Layer sizes (default: [64, 32])
- `dropout`: Dropout rate (default: 0.1)
- `activation`: Activation function (default: 'relu')

**Best for:** Simple baselines, non-sequential data

### CNN (Convolutional Neural Network)
1D convolutions for temporal pattern extraction.

**Architecture:**
```
Input → Conv1D(32,3) → Conv1D(64,3) → Conv1D(128,3) →
GlobalMaxPool → Dense(64) → Dense(32) → Dense(output)
```

**Usage:**
```bash
python3 train.py --model CNN --conv-filters 32 64 128 --kernel-size 3
```

**Parameters:**
- `conv_filters`: Filter sizes per layer (default: [32, 64, 128])
- `kernel_size`: Convolution kernel size (default: 3)
- `pool_size`: Max pooling size (default: 2, 0=no pooling)
- `hidden_units`: Dense layer sizes (default: [64, 32])

**Best for:** Pattern recognition, feature extraction

### MHCNN (Multi-Head CNN)
Parallel CNN branches with different kernel sizes.

**Architecture:**
```
Input → [Conv1D(k=3), Conv1D(k=5), Conv1D(k=7)] →
Concatenate → Dense layers → Output
```

**Usage:**
```bash
python3 train.py --model MHCNN --num-heads 3 --conv-filters 32 64
```

**Parameters:**
- `num_heads`: Number of parallel branches (default: 3)
- `conv_filters`: Filters per head (default: [32, 64])
- `kernel_sizes`: Kernel size per head (default: [3, 5, 7])

**Best for:** Multi-scale pattern recognition

## Recurrent Models

### RNN (Recurrent Neural Network)
Basic recurrent network for sequential modeling.

**Architecture:**
```
Input → SimpleRNN(64) → SimpleRNN(32) → Dense(output)
```

**Usage:**
```bash
python3 train.py --model RNN --hidden-units 64 32
```

**Parameters:**
- `hidden_units`: RNN layer sizes (default: [64, 32])
- `dropout`: Recurrent dropout (default: 0.1)
- `return_sequences`: Return full sequence (default: False)

**Best for:** Simple sequential patterns, baselines

### LSTM (Long Short-Term Memory)
Advanced recurrent network with memory cells.

**Architecture:**
```
Input → LSTM(128) → Dropout → LSTM(64) → Dropout → Dense(32) → Dense(output)
```

**Usage:**
```bash
python3 train.py --model LSTM --hidden-units 128 64 32 --dropout 0.1
```

**Parameters:**
- `hidden_units`: LSTM + Dense layer sizes (default: [64, 32])
- `dropout`: Dropout rate (default: 0.1)
- `recurrent_dropout`: Recurrent dropout (default: 0.0)
- `return_sequences`: For stacked LSTMs (auto-configured)

**Best for:** Long sequences, complex temporal dependencies

### GRU (Gated Recurrent Unit)
Efficient alternative to LSTM with fewer parameters.

**Architecture:**
```
Input → GRU(128) → Dropout → GRU(64) → Dropout → Dense(32) → Dense(output)
```

**Usage:**
```bash
python3 train.py --model GRU --hidden-units 128 64 32
```

**Parameters:**
- Same as LSTM but more efficient
- Typically 25% fewer parameters than LSTM
- Faster training and inference

**Best for:** Efficient sequential modeling, resource constraints

## Attention Models

### Attention (Single-Head)
Self-attention mechanism for focus learning.

**Architecture:**
```
Input → MultiHeadAttention(1 head) → LayerNorm →
FeedForward → LayerNorm → GlobalAvgPool → Dense(output)
```

**Usage:**
```bash
python3 train.py --model Attention --hidden-units 64 32 --num-heads 1
```

**Parameters:**
- `hidden_units`: Dense layer sizes (default: [64, 32])
- `d_model`: Attention dimension (default: 64)
- `dropout`: Attention dropout (default: 0.1)

**Best for:** Learning important time steps

### MHA (Multi-Head Attention)
Multiple parallel attention heads for complex relationships.

**Architecture:**
```
Input → MultiHeadAttention(8 heads) → LayerNorm →
FeedForward → LayerNorm → GlobalAvgPool → Dense(output)
```

**Usage:**
```bash
python3 train.py --model MHA --num-heads 8 --hidden-units 64 32
```

**Parameters:**
- `num_heads`: Number of attention heads (default: 8)
- `d_model`: Model dimension (default: 64)
- `d_ff`: Feed-forward dimension (default: 256)
- `dropout`: Dropout rate (default: 0.1)

**Best for:** Complex temporal relationships, multiple patterns

## Transformer Models

### Informer
Encoder-decoder transformer optimized for long sequences.

**Architecture:**
```
Input → Encoder(ProbSparse Attention) →
Decoder(Self + Cross Attention) → Output Projection
```

**Usage:**
```bash
python3 train.py --model Informer --num-heads 8 --num-layers 3 --d-model 128
```

**Parameters:**
- `d_model`: Model dimension (default: 128)
- `num_heads`: Attention heads (default: 8)
- `num_layers`: Encoder/decoder layers (default: 3)
- `d_ff`: Feed-forward dimension (default: 512)
- `factor`: ProbSparse attention factor (default: 5)

**Best for:** Long-range forecasting, complex patterns

### TransformerDecoder
GPT-style decoder-only transformer for autoregressive prediction.

**Architecture:**
```
Input → Positional Encoding →
N × [Masked Self-Attention → LayerNorm → FeedForward → LayerNorm] →
Output Projection
```

**Usage:**
```bash
python3 train.py --model TransformerDecoder --num-heads 8 --num-layers 6
```

**Parameters:**
- `d_model`: Model dimension (default: 128)
- `num_heads`: Attention heads (default: 8)
- `num_layers`: Decoder layers (default: 6)
- `d_ff`: Feed-forward dimension (default: 512)
- `max_seq_len`: Maximum sequence length (default: 1000)

**Best for:** Autoregressive forecasting, language model-style prediction

## Distributional Models

### Quantile Regression
Any base model can be extended with quantile regression for uncertainty quantification.

**Usage:**
```bash
python3 train.py --model LSTM --use-distributional --quantiles 0.1 0.25 0.5 0.75 0.9
```

**Features:**
- Predicts multiple quantiles simultaneously
- Quantile crossing penalty ensures valid ordering
- Calibration metrics for uncertainty assessment
- Works with any base architecture

**Parameters:**
- `quantiles`: Quantile levels (default: [0.05, 0.25, 0.5, 0.75, 0.95])
- `crossing_penalty`: Penalty weight for crossing (default: 1.0)

## Model Selection Guide

### By Data Characteristics

**Short sequences (< 50 steps):**
- MLP: Simple patterns
- CNN: Local patterns
- RNN/GRU: Basic sequences

**Medium sequences (50-200 steps):**
- LSTM: Complex patterns
- Attention: Important steps
- CNN: Pattern recognition

**Long sequences (> 200 steps):**
- Informer: Long-range dependencies
- TransformerDecoder: Autoregressive
- LSTM with attention: Hybrid approach

### By Complexity

**Simple (< 100k parameters):**
```bash
--model MLP --hidden-units 32 16
--model CNN --conv-filters 16 32 --hidden-units 32
--model LSTM --hidden-units 32 16
```

**Medium (100k-1M parameters):**
```bash
--model LSTM --hidden-units 128 64 32
--model MHA --num-heads 4 --d-model 64
--model CNN --conv-filters 64 128 256 --hidden-units 128 64
```

**Large (> 1M parameters):**
```bash
--model Informer --d-model 256 --num-layers 6 --num-heads 16
--model TransformerDecoder --d-model 512 --num-layers 12
--model LSTM --hidden-units 512 256 128 64
```

### By Use Case

**Financial forecasting:**
- LSTM: Price sequences
- Attention: Market regime detection
- Informer: Long-term trends

**Sensor data:**
- CNN: Signal processing
- LSTM: Temporal dependencies
- MHA: Multi-sensor fusion

**System dynamics:**
- RNN/LSTM: State evolution
- CNN: Control patterns
- Attention: Critical states

## Performance Comparison

### Training Speed (relative to MLP=1.0)
- MLP: 1.0x (fastest)
- CNN: 1.2x
- RNN: 1.5x
- LSTM: 2.0x
- GRU: 1.7x
- Attention: 2.5x
- MHA: 3.0x
- Informer: 4.0x
- TransformerDecoder: 3.5x

### Memory Usage (relative to MLP=1.0)
- MLP: 1.0x (lowest)
- CNN: 1.3x
- RNN: 1.2x
- LSTM: 1.8x
- GRU: 1.5x
- Attention: 2.0x
- MHA: 2.5x
- Informer: 3.5x
- TransformerDecoder: 3.0x

### Accuracy Potential (dataset dependent)
- MLP: Baseline
- CNN: Good for patterns
- LSTM: Excellent for sequences
- Attention: Excellent for focus
- Transformers: State-of-the-art

## Custom Models

### Adding New Models
```python
# models/custom_model.py
from models.base import BaseModel
import tensorflow as tf

class CustomModel(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        self.custom_param = config.model.custom_param

    def build_model(self):
        inputs = tf.keras.Input(shape=self.input_shape)
        # Custom architecture
        x = tf.keras.layers.Dense(64)(inputs)
        outputs = tf.keras.layers.Dense(self.output_dim)(x)

        return tf.keras.Model(inputs, outputs)

# Register model
from models import register_model
register_model("CustomModel", CustomModel)
```

### Model Configuration
```python
@dataclass
class ModelConfig:
    name: str = "LSTM"
    hidden_units: List[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.1
    activation: str = "relu"

    # Model-specific parameters
    num_heads: int = 8
    d_model: int = 128
    num_layers: int = 3

    # Custom parameters
    custom_param: float = 1.0
```

For more information:
- [Training Models](../user-guide/training-models.md) - Using models for training
- [Configuration](../user-guide/configuration.md) - Model configuration options
- [Architecture](architecture.md) - System architecture overview
