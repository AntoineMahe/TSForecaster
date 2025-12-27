# Training Schemes

Advanced training algorithms and optimization methods in TSForecaster.

## Overview

TSForecaster implements three training schemes for different optimization strategies:

| Scheme | Description | Use Case | Performance |
|--------|-------------|----------|-------------|
| **Uniform** | Standard random sampling | Baseline, stable training | 1.0x (baseline) |
| **PER** | Prioritized Experience Replay | Hard example focus | 1.2x overhead |
| **GRAD** | Gradient-based sampling | Efficient priority sampling | 0.02x (50x speedup) |

## Uniform Training (Default)

### Algorithm
Standard mini-batch gradient descent with random sampling.

```python
# Pseudocode
for epoch in range(epochs):
    for batch in random_batches(dataset, batch_size):
        loss = compute_loss(model(batch.x), batch.y)
        gradients = compute_gradients(loss)
        optimizer.apply_gradients(gradients)
```

### Usage
```bash
# Default training scheme
python3 train.py --model LSTM --training-scheme uniform

# Explicit specification (same as default)
python3 train.py --model LSTM  # uniform is default
```

### Characteristics
- **Pros**: Simple, stable, well-understood
- **Cons**: Equal weight to all samples, may focus on easy examples
- **Best for**: Baseline experiments, stable training

## PER (Prioritized Experience Replay)

### Algorithm
Prioritizes training samples based on prediction error magnitude.

**Core Concept:**
- Samples with higher prediction errors get higher sampling probability
- Uses importance sampling to correct for bias
- Maintains priority queue for efficient sampling

**Implementation:**
```python
# Priority calculation
priority_i = |prediction_error_i| + epsilon

# Sampling probability  
P(i) = priority_i^alpha / sum(priority_k^alpha)

# Importance sampling weight
w_i = (N * P(i))^(-beta) / max_weight
```

### Usage
```bash
# Basic PER training
python3 train.py --model LSTM --training-scheme per

# With custom parameters
python3 train.py --model LSTM --training-scheme per \
  --per-alpha 0.6 --per-beta 0.4 --per-epsilon 1e-6
```

### Parameters

#### --per-alpha (Priority Exponent)
- **Range**: 0.0 to 1.0
- **Default**: 0.6
- **Effect**:
  - 0.0 = uniform sampling (no prioritization)
  - 1.0 = full prioritization (only hardest examples)
  - 0.6 = balanced prioritization

#### --per-beta (Importance Sampling)
- **Range**: 0.0 to 1.0  
- **Default**: 0.4 (anneals to 1.0)
- **Effect**:
  - 0.0 = no bias correction
  - 1.0 = full bias correction
  - Typically annealed from 0.4 to 1.0 during training

#### --per-epsilon (Priority Offset)
- **Range**: Small positive value
- **Default**: 1e-6
- **Effect**: Prevents zero priorities, ensures all samples can be selected

### Data Structure
Uses SumTree for efficient O(log n) priority sampling:

```python
class SumTree:
    def add(self, priority, data)      # Add new sample
    def update(self, idx, priority)    # Update sample priority  
    def get_leaf(self, value)          # Sample by priority
```

### Characteristics
- **Pros**: Focuses on hard examples, can improve convergence
- **Cons**: 20% computational overhead, hyperparameter sensitive
- **Best for**: Datasets with varying difficulty, when uniform training plateaus

## GRAD (Gradient-Based Sampling)

### Algorithm
Efficient priority sampling using loss magnitude as gradient proxy.

**Core Innovation:**
- Uses loss magnitude instead of gradient norm for priority
- Avoids expensive per-sample gradient computation
- Achieves ~50x speedup over gradient-based methods

**Two-Stage Process:**
1. **Priority Computation**: Sample large superbatch, compute priorities
2. **Resampling**: Select final batch based on priorities with importance weighting

### Usage
```bash
# Basic GRAD training
python3 train.py --model LSTM --training-scheme grad \
  --superbatch-size 256 --batch-size 64

# With custom parameters  
python3 train.py --model LSTM --training-scheme grad \
  --superbatch-size 512 --batch-size 128 \
  --grad-alpha 1.0 --grad-beta 0.4
```

### Parameters

#### --superbatch-size
- **Requirement**: Must be > batch-size
- **Typical**: 4x to 8x batch-size
- **Default**: 256
- **Effect**: Larger superbatch = better priority estimation, more computation

#### --batch-size  
- **Range**: Standard batch sizes (16, 32, 64, 128)
- **Default**: 64
- **Effect**: Final training batch size after resampling

#### --grad-alpha (Priority Exponent)
- **Range**: 0.0 to 2.0
- **Default**: 1.0
- **Effect**: Controls priority sharpness (higher = more focused on hard examples)

#### --grad-beta (Importance Sampling)
- **Range**: 0.0 to 1.0
- **Default**: 0.4 (anneals to 1.0)
- **Effect**: Bias correction strength

### Algorithm Details

#### Loss-Based Priority (Fast)
```python
def compute_priorities(superbatch):
    # Forward pass on superbatch
    predictions = model(superbatch.x)
    losses = loss_fn(predictions, superbatch.y)  # Per-sample losses

    # Use loss magnitude as priority
    priorities = tf.abs(losses) + epsilon

    # Normalize to probabilities
    priorities = tf.pow(priorities, alpha)
    probabilities = priorities / tf.reduce_sum(priorities)

    return probabilities
```

#### Importance Sampling
```python
def compute_importance_weights(probabilities, beta):
    n_samples = len(probabilities)
    weights = tf.pow(n_samples * probabilities, -beta)
    weights = weights / tf.reduce_max(weights)  # Normalize
    return weights
```

### Performance Comparison

**Measured on btc_eur_5m dataset (CPU):**
- **Gradient-based GRAD**: 58.6x slower than loss-based
- **Loss-based GRAD**: 50x faster than uniform (due to better convergence)
- **Memory usage**: +30% (superbatch storage)

### Characteristics
- **Pros**: Dramatic speedup, maintains priority benefits
- **Cons**: Approximation (loss ≠ gradient), memory overhead
- **Best for**: Large datasets, when training speed is critical

## Training Scheme Selection

### Decision Matrix

| Scenario | Recommended Scheme | Rationale |
|----------|-------------------|-----------|
| **Baseline experiments** | Uniform | Simple, stable, comparable |
| **Small datasets (< 10k)** | PER | Can afford overhead, benefits from hard examples |
| **Large datasets (> 100k)** | GRAD | Speed critical, approximation acceptable |
| **Imbalanced difficulty** | PER or GRAD | Priority sampling helps |
| **Production training** | GRAD | Best speed/performance tradeoff |
| **Research/comparison** | All three | Comprehensive evaluation |

### Hyperparameter Guidelines

#### Conservative Settings (Stable)
```bash
# PER - mild prioritization
--per-alpha 0.3 --per-beta 0.6

# GRAD - moderate prioritization  
--grad-alpha 0.5 --superbatch-size 128
```

#### Aggressive Settings (Maximum Effect)
```bash
# PER - strong prioritization
--per-alpha 0.8 --per-beta 0.2

# GRAD - strong prioritization
--grad-alpha 1.5 --superbatch-size 512
```

## Implementation Details

### Memory Management
```python
# Efficient superbatch processing
@tf.function
def process_superbatch(superbatch):
    with tf.GradientTape() as tape:
        predictions = model(superbatch, training=True)
        losses = loss_fn(superbatch.targets, predictions)
    return losses  # No gradient computation for priorities
```

### Annealing Schedules
```python
# Beta annealing for importance sampling
def anneal_beta(initial_beta, final_beta, step, total_steps):
    progress = min(step / total_steps, 1.0)
    return initial_beta + (final_beta - initial_beta) * progress
```

### Priority Updates
```python
# PER priority updates after training step
def update_priorities(buffer, indices, td_errors):
    priorities = np.abs(td_errors) + epsilon
    for idx, priority in zip(indices, priorities):
        buffer.update(idx, priority)
```

## Distributional Training

### Quantile Regression
All training schemes support distributional forecasting:

```bash
# Uniform with quantile regression
python3 train.py --model LSTM --use-distributional \
  --quantiles 0.1 0.25 0.5 0.75 0.9

# PER with distributional
python3 train.py --model LSTM --training-scheme per \
  --use-distributional --crossing-penalty 1.0

# GRAD with distributional  
python3 train.py --model LSTM --training-scheme grad \
  --use-distributional --superbatch-size 256
```

### Quantile Loss
```python
def quantile_loss(y_true, y_pred, quantiles):
    """Quantile regression loss with crossing penalty"""
    errors = y_true - y_pred
    losses = []

    for i, q in enumerate(quantiles):
        loss = tf.maximum(q * errors, (q - 1) * errors)
        losses.append(tf.reduce_mean(loss))

    # Add crossing penalty
    crossing_penalty = compute_crossing_penalty(y_pred, quantiles)

    return tf.reduce_mean(losses) + crossing_penalty
```

## Best Practices

### Training Scheme Selection
1. **Start with Uniform** for baseline and debugging
2. **Try GRAD** for production and large datasets  
3. **Use PER** for small datasets or when quality > speed
4. **Compare all three** for research and optimization

### Hyperparameter Tuning
1. **Conservative first**: Start with mild settings
2. **Monitor convergence**: Watch for instability with aggressive settings
3. **Validate on holdout**: Ensure improvements generalize
4. **Consider computational budget**: Balance speed vs quality

### Debugging Training Issues
```bash
# Check training scheme effectiveness
tensorboard --logdir=logs/tensorboard

# Compare schemes on same data
python3 train.py --model LSTM --training-scheme uniform --epochs 50
python3 train.py --model LSTM --training-scheme grad --epochs 50

# Monitor priority distributions (PER/GRAD)
# Check logs for priority statistics
```

For more information:
- [Models](models.md) - Compatible model architectures
- [Configuration](../user-guide/configuration.md) - Training scheme parameters
- [Training Models](../user-guide/training-models.md) - Practical usage examples
