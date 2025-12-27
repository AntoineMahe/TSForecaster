# Algorithm Sources and Implementation Details

This document provides detailed attribution for algorithms implemented in TSForecaster, including their sources, original papers, and how they were adapted.

---

## Training Schemes

### 1. Prioritized Experience Replay (PER)

**Original Paper**: Schaul et al. (2015) - "Prioritized Experience Replay"
**Source Implementation**: Deep-Model-Identification-Toolbox
**TSForecaster Implementation**: `training/per.py`

**Algorithm Overview**:
Prioritizes samples based on their prediction error, focusing training on "hard" examples.

**Key Components**:

1. **SumTree Data Structure** (`SumTree` class, lines 20-88)
   - Binary tree for O(log n) priority sampling
   - Stores priorities at leaves, sums at internal nodes
   - Operations: `add()`, `update()`, `get_leaf()`

2. **Prioritized Replay Buffer** (`PrioritizedReplayBuffer` class, lines 91-182)
   - Stores experiences with priorities
   - Priority calculation: `p_i = |error_i| + ε`
   - Stochastic prioritization: `P(i) = p_i^α / Σ p_k^α`
   - Importance sampling: `w_i = (N * P(i))^(-β) / max_w`

**Parameters**:
- `alpha` (α): Priority exponent (0=uniform, 1=full priority). Default: 0.6
- `beta` (β): Importance sampling weight, anneals to 1.0. Default: 0.4 → 1.0
- `epsilon` (ε): Small constant to avoid zero priority. Default: 1e-6

**Adaptation for Time-Series**:
- Original: Reinforcement learning (TD-error for priority)
- TSForecaster: Supervised learning (prediction error for priority)
- Used in: `train.py` with `--training-scheme per`

**Citation**: See `references.bib` - `schaul2015prioritized`

---

### 2. GRAD (Gradient-Based Sampling)

**Source Implementation**: Deep-Model-Identification-Toolbox (`networks/samplers.py` - `GRADSampler`)
**TSForecaster Implementation**: `grad_trainer.py`

**Algorithm Overview**:
Samples large superbatch, computes per-sample priorities (gradient or loss), resamples batch based on priorities with importance weighting.

**Two Variants**:

#### 2a. Gradient-Based GRAD (Original)

**Implementation**: `compute_sample_gradients()` (lines 266-330)

**Algorithm**:
```
1. Sample superbatch (e.g., 256 samples)
2. For each sample i:
   a. Compute loss L_i
   b. Compute gradient: g_i = ∇_θ L_i
   c. Compute priority: p_i = ||g_i||_2 (L2 norm)
3. Normalize priorities: P(i) = p_i^α / Σ p_k^α
4. Resample batch (e.g., 64 samples) based on P(i)
5. Compute importance weights: w_i = (N * P(i))^(-β)
6. Train on weighted batch
```

**Performance**: Slow due to per-sample gradient computation (autograd overhead)

#### 2b. Loss-Based GRAD (Fast Variant)

**Implementation**: `compute_sample_priorities_loss_based()` (lines 332-369)

**Algorithm**:
```
1. Sample superbatch (e.g., 256 samples)
2. Compute batch loss for all samples
3. Use loss magnitude as priority proxy: p_i = |L_i|
4. Normalize priorities: P(i) = p_i^α / Σ p_k^α
5. Resample batch based on P(i)
6. Compute importance weights: w_i = (N * P(i))^(-β)
7. Train on weighted batch
```

**Performance**: **58.6x speedup on CPU** compared to gradient-based (measured on btc_eur_5m)

**Rationale**:
- High loss ≈ High gradient magnitude (for convex-like regions)
- Avoids expensive per-sample gradient computation
- Empirically effective for time-series forecasting

**Parameters**:
- `superbatch_size`: Large batch for priority computation (e.g., 256)
- `batch_size`: Final training batch size (e.g., 64)
- `alpha` (α): Priority exponent. Default: 1.0
- `beta` (β): Importance sampling weight. Default: 0.4 → 1.0

**Usage**: `python3 train.py --training-scheme grad --superbatch-size 256 --batch-size 64`

**Citation**: Deep-Model-Identification-Toolbox (see `references.bib` - `forgi86_deep_model_identification`)

---

### 3. K-Fold Cross-Validation with Two-Stage Splitting

**Source Implementation**: Deep-Model-Identification-Toolbox
**TSForecaster Implementation**: `kfold.py`

**Algorithm Overview**:
Maintains chronological ordering for time-series while providing robust cross-validation.

**Two-Stage Splitting Algorithm**:
```python
def two_stage_split(data, n_folds, test_idx, val_idx):
    """
    Stage 1: Split into k folds
    Stage 2: Select test fold
    Stage 3: Re-split remaining (k-1) folds
    Stage 4: Select validation fold
    Stage 5: Remaining folds = training
    """
    # Stage 1: Split into k folds
    folds = split_into_k_folds(data, n_folds)

    # Stage 2: Select test fold
    test_fold = folds[test_idx]
    remaining_folds = folds[:test_idx] + folds[test_idx+1:]  # k-1 folds

    # Stage 3 & 4: Select validation from remaining
    val_fold = remaining_folds[val_idx]

    # Stage 5: Training = all remaining folds
    train_folds = remaining_folds[:val_idx] + remaining_folds[val_idx+1:]

    return train_folds, val_fold, test_fold
```

**Example** (k=5, test_idx=4, val_idx=3):
```
Original folds:     [0, 1, 2, 3, 4]
Test fold:          4
Remaining folds:    [0, 1, 2, 3]
Validation fold:    3 (index 3 in remaining)
Training folds:     [0, 1, 2]
```

**Why Two-Stage?**:
- Maintains strict chronological ordering within folds
- Prevents data leakage (test is always "future")
- Allows exhaustive evaluation: k × (k-1) configurations with `--run-all-folds`

**Implementation**: `KFoldSplitter` class (lines 18-145)

**Usage**:
```bash
# Single fold configuration
python3 train_kfold.py --use-kfold --n-folds 5 --test-idx 4 --val-idx 3

# Exhaustive k-fold (all 20 configurations for k=5)
python3 train_kfold.py --use-kfold --n-folds 5 --run-all-folds
```

**Citation**: Deep-Model-Identification-Toolbox (see `references.bib` - `forgi86_deep_model_identification`)

---

## Model Architectures

### 1. Informer (ProbSparse Attention)

**Original Paper**: Zhou et al. (2021) - AAAI Best Paper
**Official Code**: [https://github.com/zhouhaoyi/Informer2020](https://github.com/zhouhaoyi/Informer2020)
**TSForecaster Implementation**: `models/informer.py`

**Key Innovations**:

#### ProbSparse Self-Attention
**Implementation**: `ProbSparseAttention` class (lines 21-179)

**Algorithm**:
```
1. Compute query sparsity measurement:
   M(q_i) = max(Q_i K^T / √d) - mean(Q_i K^T / √d)

2. Select top-u queries (u = c * ln L):
   top_queries = argsort(M)[:u]

3. Compute attention only for top queries:
   Attention(Q_top, K, V) = softmax(Q_top K^T / √d) V

4. For other queries, use mean value:
   V_lazy = mean(V)
```

**Complexity**: O(L log L) vs O(L²) for standard attention

#### Self-Attention Distilling
**Implementation**: `EncoderLayer` (lines 208-263)

**Architecture**:
```
Input → ProbSparse Attention → Conv1D(stride=2) → MaxPool → Output
```

**Purpose**: Reduces memory footprint by halving sequence length at each encoder layer

#### Generative Decoder
**Implementation**: `DecoderLayer` (lines 265-323)

**Features**:
- ProbSparse self-attention on decoder input
- Standard cross-attention with encoder output
- One-shot multi-step prediction (not autoregressive)

**Full Architecture**: `Informer` class (lines 380-568)

**Usage**:
```bash
python3 train.py --model Informer --hidden-units 512 --num-heads 8 --epochs 100
```

**Citation**: See `references.bib` - `zhou2021informer`

---

### 2. Multi-Head CNN (MH-CNN)

**Source**: RSS robotics paper (boat dataset experiments)
**TSForecaster Implementation**: `models/mhcnn.py`

**Architecture**:
```
Input → [Conv1D(k=3) → BN → ReLU → Pool]
     ↘ [Conv1D(k=5) → BN → ReLU → Pool]
     ↘ [Conv1D(k=7) → BN → ReLU → Pool]
     → Concatenate → Dense → Output
```

**Multi-Scale Feature Extraction**:
- Small kernels (k=3): High-frequency patterns
- Medium kernels (k=5): Mid-frequency patterns
- Large kernels (k=7): Low-frequency patterns
- Concatenation combines all scales

**Implementation Details**:
- Class: `MultiHeadCNN` (lines 41-228)
- Configurable number of heads and kernel sizes
- Batch normalization for training stability
- Separate conv heads for each kernel size

**Original Research**:
- 48 variations tested in RSS paper
- Compared against simple CNN, RNN, LSTM
- Effective for boat telemetry prediction

**Usage**:
```bash
python3 train.py --model MHCNN --hidden-units 64 32 --epochs 100
```

**Citation**: RSS paper (specific citation pending - see `REFERENCES.md`)

---

### 3. Continuous RNN

**Source**: RSS robotics paper
**TSForecaster Implementation**: `training/continuous_rnn.py`, `evaluation/multistep.py`

**Concept**:
Stateful RNN where hidden state persists across batches, enabling long-term temporal dependencies.

**Standard RNN**:
```python
for batch in dataset:
    h_0 = zeros()  # Reset hidden state each batch
    predictions = rnn(batch, h_0)
```

**Continuous RNN**:
```python
h = zeros()  # Initialize once
for batch in dataset:
    predictions, h = rnn(batch, h)  # Persist hidden state
```

**Use Cases**:
- Multi-step trajectory prediction
- Long sequences that don't fit in memory
- Modeling very long-term dependencies

**Implementation**:
- `ContinuousRNNTrainer` class (`training/continuous_rnn.py`)
- `evaluate_multistep()` function (`evaluation/multistep.py`)
- Requires `stateful=True` in LSTM/GRU layers

**Dataset Format** (RSS Boat):
- HDF5 with 125-timestep trajectories
- 40ms sampling (25 Hz)
- `RSSBoatDataSource` class (`data_sources.py`, lines 394-555)

**Usage**: Currently integrated in multi-step evaluation pipelines

**Citation**: RSS paper (specific citation pending - see `REFERENCES.md`)

---

## Distributional Forecasting

### Quantile Regression for Uncertainty Quantification

**Foundational Paper**: Koenker & Bassett (1978)
**Neural Network Extensions**: Cannon (2011), Rodrigues & Pereira (2018)
**TSForecaster Implementation**: `models/distributional/quantile.py`

**Quantile Loss (Pinball Loss)**:
```python
def quantile_loss(y_true, y_pred, quantiles):
    """
    L_τ(y, ŷ) = (y - ŷ) * (τ - 𝟙{y < ŷ})

    Where:
    - τ is the target quantile (e.g., 0.25, 0.5, 0.75)
    - 𝟙{·} is the indicator function
    """
    errors = y_true - y_pred
    loss = tf.where(
        errors >= 0,
        quantiles * errors,
        (quantiles - 1) * errors
    )
    return tf.reduce_mean(loss)
```

**Monotonicity Enforcement**:
```python
def crossing_penalty(quantile_predictions, quantiles):
    """
    Penalize when q_0.25 > q_0.5 or q_0.5 > q_0.75

    Ensures valid quantile ordering
    """
    penalty = 0.0
    for i in range(len(quantiles) - 1):
        diff = quantile_predictions[:, i] - quantile_predictions[:, i+1]
        penalty += tf.reduce_mean(tf.nn.relu(diff))  # Penalize positive diff
    return penalty
```

**Full Loss**:
```python
total_loss = quantile_loss(y_true, y_pred, quantiles) + λ * crossing_penalty(y_pred, quantiles)
```

**Default Quantiles**: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
- Median: 0.5
- Interquartile range: 0.25 - 0.75 (50% interval)
- 90% prediction interval: 0.05 - 0.95

**Usage**:
```bash
python3 train.py --use-distributional --quantiles 0.1 0.5 0.9 --epochs 100
```

**Important Note**: This is **NOT** the same as distributional reinforcement learning (Bellemare et al., 2017):
- **This implementation**: Quantile regression for uncertainty in supervised learning
- **Distributional RL**: C51, QR-DQN, IQN for value distribution in RL
- Implementing distributional RL methods is a future research direction

**Citations**:
- Koenker & Bassett (1978): `references.bib` - `koenker1978regression`
- Cannon (2011): `references.bib` - `cannon2011quantile`
- Rodrigues & Pereira (2018): `references.bib` - `rodrigues2018beyond`

---

## Model Architectures from Original Toolbox

The following models were ported from Deep-Model-Identification-Toolbox (TensorFlow 1.x → 2.x):

### MLP (Multi-Layer Perceptron)
- **File**: `models/mlp.py`
- **Source**: Original toolbox
- **Changes**: Migrated to `tf.keras.Sequential`, added configurable hidden units

### CNN (Convolutional Neural Network)
- **File**: `models/cnn.py`
- **Source**: Original toolbox
- **Architecture**: Conv1D → MaxPool → Flatten → Dense
- **Changes**: Added batch normalization, configurable filters

### RNN (Simple Recurrent Neural Network)
- **File**: `models/rnn.py`
- **Source**: Original toolbox
- **Purpose**: Baseline to compare against LSTM/GRU
- **Implementation**: `tf.keras.layers.SimpleRNN`

### LSTM (Long Short-Term Memory)
- **File**: `models/lstm.py`
- **Source**: Original toolbox + Hochreiter & Schmidhuber (1997)
- **Features**: Stateful mode for continuous RNN
- **Implementation**: `tf.keras.layers.LSTM`

### GRU (Gated Recurrent Unit)
- **File**: `models/lstm.py` (GRU class)
- **Source**: Original toolbox + Cho et al. (2014)
- **Features**: Faster than LSTM (fewer parameters)
- **Implementation**: `tf.keras.layers.GRU`

### Attention (Single-Head)
- **File**: `models/attention.py`
- **Source**: Original toolbox (ATTNSP)
- **Foundation**: Vaswani et al. (2017)
- **Implementation**: Single attention head for time-series

### Multi-Head Attention
- **File**: `models/attention.py` (`MultiHeadAttention` class)
- **Source**: Vaswani et al. (2017)
- **Enhancements**: Multi-head attention adapted for time-series forecasting

---

## New Architectures (Not in Original Toolbox)

### 1. TransformerDecoder (GPT-Style for Time Series)
- **File**: `models/decoder.py`
- **Inspiration**: GPT architecture, TimesFM
- **Features**: Decoder-only transformer with causal masking
- **Components**:
  - Learnable positional embeddings
  - Patch embedding (ViT-inspired)
  - Multi-head self-attention
  - Feed-forward networks

### 2. MultiGranularityAttention
- **File**: `models/multi_granularity_attention.py`
- **Purpose**: Combine multiple time scales (5m, 1h, 1d)
- **Architecture**: Separate encoders per granularity → attention fusion → prediction
- **Usage**: `--use-multi-granularity --granularities 5m 1h 1d`

---

## Data Pipeline

### PostgreSQL Integration (timeseriesdb)
- **Package**: [https://github.com/AntoineMahe/timeseriesdb](https://github.com/AntoineMahe/timeseriesdb)
- **Features**:
  - OHLCV schema
  - Train/val/test splitting with `get_training_data()`
  - Gap detection
  - Connection pooling (SQLAlchemy 2.0 + psycopg 3.2)

### WindowGenerator
- **File**: `data_pipeline.py`
- **Purpose**: Sliding window creation for time-series
- **Features**:
  - Configurable `input_width`, `label_width`, `shift`
  - Normalization (StandardScaler)
  - Batching with `tf.data.Dataset`

---

## Experiment Framework

### YAML-Based Experiments
- **File**: `experiments/experiment_runner.py`
- **Features**:
  - Configuration via YAML
  - Checkpoint/resume support
  - Hyperparameter grid search
  - Automatic result logging

**Example**:
```yaml
experiment_name: btc_multistep_comparison
models:
  - MLP
  - LSTM
  - Informer
training:
  epochs: 100
  batch_size: 32
```

**Usage**: `python3 experiments/experiment_runner.py --config config.yaml`

---

## Visualization

### Comprehensive Post-Training Analysis
- **Files**: `visualization/*.py`
- **Features**:
  - Multi-step prediction plots
  - Error distribution analysis
  - Prediction intervals
  - Calibration plots (for quantile regression)
  - Interactive HTML reports

**Automatic Generation**: All visualizations created after training completes

---

## Summary

**From Original Toolbox**:
- PER (Schaul et al., 2015)
- GRAD (gradient/loss-based sampling)
- K-Fold (two-stage splitting)
- MLP, CNN, RNN, LSTM, GRU, Attention
- Multi-Head CNN, Continuous RNN (RSS paper)

**New in TSForecaster**:
- Informer (Zhou et al., 2021)
- TransformerDecoder (GPT-style)
- Quantile Regression (Koenker & Bassett, 1978)
- Multi-Granularity Attention
- Enhanced experiment framework
- Comprehensive visualization suite
- PostgreSQL integration (timeseriesdb)

**Future Directions**:
- Distributional RL (Bellemare et al., 2017) - C51, QR-DQN, IQN
- CoTeaching
- Seq2Seq variants
- Physics-informed models (MLP_PHY, ATTNMPMH_PHY)

---

**Last Updated**: 2025-12-24
**TSForecaster Version**: 0.1.0
