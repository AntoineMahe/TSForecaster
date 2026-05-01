# Algorithms

Algorithm sources, implementations, and academic references for TSForecaster.

## Training Algorithms

### Prioritized Experience Replay (PER)

**Source Paper:**
Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2015). Prioritized experience replay. *arXiv preprint arXiv:1511.05952*.

**Original Context:** Reinforcement Learning (Deep Q-Networks)
**TSForecaster Adaptation:** Supervised time-series forecasting

**Algorithm Overview:**
Prioritizes training samples based on prediction error magnitude, focusing learning on "hard" examples.

**Key Components:**
1. **SumTree Data Structure** - O(log n) priority sampling
2. **Priority Calculation** - `priority = |prediction_error| + ε`
3. **Stochastic Sampling** - `P(i) = priority_i^α / Σ priority_k^α`
4. **Importance Sampling** - `weight_i = (N × P(i))^(-β) / max_weight`

**Implementation:** `training/per.py`

**Parameters:**
- `alpha` (α): Priority exponent (0=uniform, 1=full priority)
- `beta` (β): Importance sampling weight (anneals to 1.0)
- `epsilon` (ε): Small constant to avoid zero priority

**Adaptation Details:**
- **Original:** Uses TD-error for priority in RL
- **TSForecaster:** Uses prediction error for priority in supervised learning
- **Memory structure:** Maintains replay buffer with priority queue
- **Bias correction:** Importance sampling weights correct for non-uniform sampling

### Gradient-Based Sampling (GRAD)

**Source Implementation:** Deep-Model-Identification-Toolbox (RSS-2020 branch)
**Reference:** Katharopoulos & Fleuret (2018), "Not All Samples Are Created Equal: Deep Learning with Importance Sampling"

**Algorithm Overview (default since v0.2):**
Two-stage sampling: a superbatch is forwarded once, the gradient of the
per-sample loss with respect to the *predicted output* (not the parameters)
is taken in a single batched backward pass, and that vector's L2 norm
is used as the per-sample priority. This is the Katharopoulos & Fleuret
gradient-upper-bound — it bounds the per-parameter gradient norm without
having to compute it per sample, making prioritization tractable.

```
1. Sample superbatch (e.g., 512 samples, paper default)
2. Forward + backward once: g_i = ∇_{ŷ_i} L_i
3. Priority: p_i = ||g_i||_2
4. Resample batch from superbatch with probability ∝ p_i
5. Apply importance sampling weights to debias the gradient
```

**Why ∂L/∂ŷ and not ∂L/∂θ:**
The actual per-sample parameter gradient norm requires N forward+backward
passes (slow, scales linearly with superbatch size). Katharopoulos & Fleuret
showed `‖∂L/∂ŷ‖` upper-bounds `‖∂L/∂θ‖` and induces the same ranking up to
a constant — so it's the right quantity to use for prioritization.

**Loss-based fast mode (opt-in):**
For experimentation / quick iteration, a loss-magnitude proxy is exposed:

```
2'. Compute per-sample losses: L_i
3'. Priority: p_i = |L_i| (cheaper but theoretically weaker)
```

This is what TSForecaster used as the default in v0.1; it makes the GRAD
trainer functionally similar to PER-with-importance-weights and is *not*
the paper algorithm. Enable explicitly with
``grad_use_loss_based=True`` (or ``--grad-use-loss-based`` on the CLI).

**Implementation:** `grad_trainer.py:GRADTrainer.compute_sample_gradients`
(uses `tape.watch(predictions)` + sum-then-tape pattern for the
upper-bound; one batched forward + one batched backward per superbatch).

**Default:** `grad_use_loss_based=False` (paper-correct ∂L/∂ŷ).

## Model Architectures

### Transformer Models

#### Informer
**Source Paper:**
Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W. (2021). Informer: Beyond efficient transformer for long sequence time-series forecasting. *Proceedings of AAAI*.

**Key Innovations:**
- **ProbSparse Attention:** O(L log L) complexity vs O(L²) in standard attention
- **Self-attention Distilling:** Reduces input size progressively
- **Generative Style Decoder:** Predicts long sequences in one forward pass

**Implementation:** `models/informer.py`

**Architecture Components:**
- Encoder with ProbSparse attention layers
- Decoder with masked self-attention and encoder-decoder attention
- Positional encoding for temporal information
- Feed-forward networks with residual connections

#### Transformer Decoder (GPT-style)
**Inspiration:** Radford, A., et al. (2019). Language models are unsupervised multitask learners. *OpenAI blog*.

**Adaptation for Time-Series:**
- Autoregressive prediction instead of language modeling
- Temporal positional encoding
- Causal masking for time-series causality
- Continuous values instead of discrete tokens

**Implementation:** `models/decoder.py`

### Attention Mechanisms

#### Multi-Head Attention
**Source Paper:**
Vaswani, A., et al. (2017). Attention is all you need. *Advances in neural information processing systems*.

**Time-Series Adaptation:**
- Applied to temporal sequences instead of text
- Learns which time steps are important for prediction
- Multiple heads capture different temporal patterns

**Implementation:** `models/attention.py`

#### Multi-Granularity Attention
**Original Concept:** TSForecaster innovation
**Inspiration:** Multi-scale analysis in signal processing

**Algorithm:**
```
1. Load data at multiple time granularities (5m, 1h, 1d)
2. Apply attention to each granularity separately
3. Combine representations with learned weights
4. Final prediction from fused representation
```

**Implementation:** `models/multi_granularity_attention.py`

## Distributional Forecasting

### Quantile Regression
**Source Papers:**
- Koenker, R., & Bassett Jr, G. (1978). Regression quantiles. *Econometrica*, 33-50.
- Wen, R., et al. (2017). A multi-horizon quantile recurrent forecaster. *arXiv preprint arXiv:1711.11053*.

**Algorithm:**
Predicts multiple quantiles simultaneously to capture prediction uncertainty.

**Loss Function:**
```
L_q(y, ŷ) = max(q(y - ŷ), (q-1)(y - ŷ))
```

**Quantile Crossing Penalty:**
```
penalty = Σ max(0, ŷ_q_lower - ŷ_q_upper)
```

**Implementation:** `models/distributional/quantile.py`

**Features:**
- Multiple quantile outputs (default: [0.05, 0.25, 0.5, 0.75, 0.95])
- Crossing penalty ensures valid quantile ordering
- Calibration metrics for uncertainty assessment

## Evaluation Methodologies

### K-Fold Cross-Validation for Time-Series
**Source:** Deep-Model-Identification-Toolbox adaptation

**Two-Stage Splitting Strategy:**
```
1. Split dataset into k folds chronologically
2. Select test fold at index test_idx
3. Re-split remaining (k-1) folds
4. Select validation fold at index val_idx
5. Remaining folds become training set
```

**Rationale:** Maintains chronological order within each fold, critical for time-series data.

**Implementation:** `train_kfold.py`

### Calibration Metrics
**Source Papers:**
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American statistical Association*.
- Guo, C., et al. (2017). On calibration of modern neural networks. *International conference on machine learning*.

**Metrics Implemented:**
- **Coverage:** Percentage of actual values within prediction intervals
- **Sharpness:** Average width of prediction intervals
- **Quantile Score:** Proper scoring rule for quantile predictions

**Implementation:** `experiments/distributional_metrics.py`

## Data Processing Algorithms

### Normalization Schemes
**Min-Max Scaling:**
```
x_normalized = (x - x_min) / (x_max - x_min)
```

**Z-Score Normalization:**
```
x_normalized = (x - μ) / σ
```

**Implementation:** `data_pipeline.py`

### Sequence Generation
**Sliding Window Approach:**
```
For sequence_length=60, horizon=1:
X[i] = data[i:i+60]
y[i] = data[i+60:i+61]
```

**Multi-Step Prediction:**
```
For horizon=5:
y[i] = data[i+60:i+65]
```

**Implementation:** `data_pipeline.py`

## Optimization Algorithms

### Learning Rate Scheduling
**Reduce on Plateau:**
```
if val_loss not improved for patience epochs:
    lr = lr × factor
```

**Exponential Decay:**
```
lr(t) = lr_initial × decay_rate^(t/decay_steps)
```

**Implementation:** `trainer.py`

### Early Stopping
**Algorithm:**
```
if val_loss not improved for patience epochs:
    restore best weights and stop training
```

**Implementation:** `trainer.py`

## Performance Optimizations

### TensorFlow 2.x Optimizations
- **@tf.function** compilation for graph optimization
- **Mixed precision training** (FP16/FP32) for GPU speedup
- **Data pipeline optimization** with prefetching and caching
- **Gradient accumulation** for large effective batch sizes

### Memory Management
- **Gradient checkpointing** for memory-efficient training
- **Dynamic GPU memory allocation**
- **Efficient data loading** with tf.data.Dataset

## Source Code Attribution

### Original Implementations
Files adapted from Deep-Model-Identification-Toolbox:
- `models/mlp.py` - Based on original MLP implementation
- `models/cnn.py` - Based on original CNN implementation  
- `models/lstm.py` - Based on original LSTM implementation
- `training/per.py` - Based on original PER implementation
- `grad_trainer.py` - Enhanced from original GRAD implementation

### Novel Implementations
TSForecaster-specific innovations:
- `models/informer.py` - New transformer implementation
- `models/decoder.py` - New GPT-style decoder
- `models/multi_granularity_attention.py` - Novel multi-scale approach
- `models/distributional/` - Complete distributional forecasting system
- `visualization/` - Comprehensive visualization system
- `experiments/` - Experiment management framework

## Academic References

### Core Papers
1. **Schaul, T., et al. (2015).** Prioritized experience replay. *arXiv:1511.05952*
2. **Katharopoulos, A., & Fleuret, F. (2018).** Not all samples are created equal: Deep learning with importance sampling. *ICML*. (Source for GRAD's ∂L/∂ŷ upper-bound priority.)
3. **Zhou, H., et al. (2021).** Informer: Beyond efficient transformer for long sequence time-series forecasting. *AAAI*
4. **Vaswani, A., et al. (2017).** Attention is all you need. *NIPS*
5. **Koenker, R., & Bassett Jr, G. (1978).** Regression quantiles. *Econometrica*
6. **Hochreiter, S., & Schmidhuber, J. (1997).** Long short-term memory. *Neural computation*

### Supporting Literature
6. **Wen, R., et al. (2017).** A multi-horizon quantile recurrent forecaster. *arXiv:1711.11053*
7. **Gneiting, T., & Raftery, A. E. (2007).** Strictly proper scoring rules. *JASA*
8. **Radford, A., et al. (2019).** Language models are unsupervised multitask learners. *OpenAI*
9. **Cho, K., et al. (2014).** Learning phrase representations using RNN encoder-decoder. *EMNLP*
10. **LeCun, Y., et al. (1998).** Gradient-based learning applied to document recognition. *IEEE*

### Implementation References
- **TensorFlow Team (2023).** TensorFlow 2.x documentation and tutorials
- **Keras Team (2023).** Keras API documentation and examples
- **PostgreSQL Global Development Group (2023).** PostgreSQL documentation

## License and Attribution

### Open Source Components
- **TensorFlow:** Apache 2.0 License
- **PostgreSQL:** PostgreSQL License
- **Docker:** Apache 2.0 License
- **Python:** Python Software Foundation License

### Original Work Attribution
TSForecaster builds upon the Deep-Model-Identification-Toolbox with explicit attribution and maintains the MIT license for compatibility. All enhancements and novel implementations are original contributions.

### Citation Recommendation
If using TSForecaster in research, please cite both the original toolbox and relevant algorithm papers:

```bibtex
@software{tsforecaster2025,
  title={TSForecaster: Comprehensive Time-Series Forecasting Framework},
  author={Mahe, Antoine},
  year={2025},
  url={https://github.com/AntoineMahe/TSForecaster}
}

@misc{deep_model_identification_toolbox,
  title={Deep-Model-Identification-Toolbox},
  author={Forgione, Marco and Piga, Dario},
  year={2021},
  url={https://github.com/forgi86/Deep-Model-Identification-Toolbox}
}
```

For more information:
- [Bibliography](bibliography.md) - Complete BibTeX references
- [Models](../technical/models.md) - Model implementation details
- [Training Schemes](../technical/training-schemes.md) - Training algorithm details
