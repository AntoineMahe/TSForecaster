# Training Schemes

Advanced training algorithms and optimization methods in TSForecaster.

## Overview

TSForecaster implements three training schemes for different optimization strategies:

| Scheme | Description | Use Case | Performance |
|--------|-------------|----------|-------------|
| **Uniform** | Standard random sampling | Baseline, stable training | 1.0x (baseline) |
| **PER** | Prioritized Experience Replay | Hard example focus | ~1.2x overhead; warm-starts from STD-trained checkpoint |
| **GRAD** | Gradient-upper-bound sampling | Paper-correct importance sampling | one extra batched backward / superbatch |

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
Per-sample priorities via the gradient-upper-bound from
Katharopoulos & Fleuret (2018).

**Core method (default since v0.2):**
- Priority is `‖∂L/∂ŷ‖₂` — the L2 norm of the gradient of each sample's
  loss with respect to its predicted output (last activation layer).
- Computed in a single batched forward + single batched backward pass
  using `tape.watch(predictions)`. Linear in superbatch size, not in
  superbatch × #parameters.
- Theoretically upper-bounds the per-parameter gradient norm `‖∂L/∂θ‖₂`,
  so it produces the same sample ranking up to a constant — without the
  cost of backproping through the full model per sample.

**Two-Stage Process:**
1. **Priority Computation**: forward the superbatch once, take ∂L/∂ŷ once,
   normalize the per-sample norms into a sampling distribution.
2. **Resampling**: draw the training batch from the superbatch with
   probability ∝ priority, then apply importance-sampling weights to
   debias the gradient.

**Loss-based fast mode (opt-in, v0.1 default):**
A cheap proxy that uses `|L_i|` instead of `‖∂L/∂ŷᵢ‖₂` is still available
via ``grad_use_loss_based=True`` (or ``--grad-use-loss-based``). It avoids
the backward pass entirely but has weaker theoretical guarantees and
makes GRAD essentially equivalent to PER-with-importance-weights. The
v0.2 default is the paper-correct upper-bound.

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

#### Gradient Upper-Bound (default, v0.2+)
```python
def compute_sample_gradients(self, x, y):
    with tf.GradientTape() as tape:
        predictions = self.model(x, training=True)
        tape.watch(predictions)
        # Per-sample loss reduced over all non-batch axes
        sq = tf.square(tf.cast(y, predictions.dtype) - predictions)
        per_sample_losses = tf.reduce_mean(sq, axis=list(range(1, len(sq.shape))))
        # Sum-then-tape: each sample's loss is independent of other
        # samples' predictions, so gradient w.r.t. predictions
        # partitions cleanly along the batch axis.
        scalar_loss = tf.reduce_sum(per_sample_losses)

    grad_wrt_pred = tape.gradient(scalar_loss, predictions)
    norm_axes = list(range(1, len(grad_wrt_pred.shape)))
    grad_norms = tf.sqrt(
        tf.reduce_sum(tf.square(grad_wrt_pred), axis=norm_axes) + 1e-12
    )
    return grad_norms  # shape: (batch,)
```

#### Loss-Based Priority (opt-in fast mode)
```python
def compute_sample_priorities_loss_based(self, x, y):
    predictions = self.model(x, training=True)
    sq = tf.square(tf.cast(y, predictions.dtype) - predictions)
    return tf.reduce_mean(sq, axis=list(range(1, len(sq.shape))))
```

#### Importance Sampling
```python
def compute_importance_weights(probabilities, beta):
    n_samples = len(probabilities)
    weights = tf.pow(n_samples * probabilities, -beta)
    weights = weights / tf.reduce_max(weights)  # Normalize
    return weights
```

### Cost Comparison

The v0.2 paper-exact mode and the v0.1 loss-based proxy have very
different cost profiles. Numbers are illustrative; benchmark on your
own data.

- **Gradient-upper-bound (default)**: one extra batched backward per
  superbatch. Negligible overhead when superbatch_size is reasonable
  (~512), and does not scale with #parameters.
- **Loss-based proxy (opt-in)**: no extra backward — only the forward
  needed to compute the loss. Faster per superbatch, but produces a
  different priority signal that empirically tracks PER's behavior
  rather than the paper's GRAD method.
- **Memory usage**: +30% (superbatch storage), independent of mode.

### Characteristics
- **Pros**: Implements the actual paper algorithm; maintains priority
  benefits without the per-sample cost of the parameter-gradient norm.
- **Cons**: Memory overhead from superbatching; iteration accounting
  must be scheme-aware (GRAD does fewer train_steps per epoch than
  uniform/PER for the same dataset size — see
  `experiments/paper_reproduction_jint/reproduce.py`).
- **Best for**: Imbalanced datasets where prioritization helps surface
  rare-region samples; matches paper's evaluation protocol.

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
