# References and Citations

This document provides comprehensive citations for all papers, algorithms, and source projects used in TSForecaster.

---

## Source Projects

### Deep-Model-Identification-Toolbox

**Repository**: [https://github.com/forgi86/Deep-Model-Identification-Toolbox](https://github.com/forgi86/Deep-Model-Identification-Toolbox)
**Fork**: [https://github.com/AntoineMahe/Deep-Model-Identification-Toolbox](https://github.com/AntoineMahe/Deep-Model-Identification-Toolbox)
**License**: MIT
**Description**: Original TensorFlow 1.x implementation providing foundational model architectures, training schemes, and evaluation methodologies. TSForecaster is a complete TensorFlow 2.x migration with extensive enhancements.

**Models ported from original toolbox**:
- MLP (Multi-Layer Perceptron)
- CNN (Convolutional Neural Network)
- RNN (Simple Recurrent Neural Network)
- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Unit)
- ATTNSP (Single-head Attention)
- ATTNMP, ATTNMPMH (Multi-head Attention variants)

**Training schemes ported**:
- Uniform (standard random sampling)
- PER (Prioritized Experience Replay)
- GRAD (Gradient-Based Sampling)
- K-Fold Cross-Validation with two-stage splitting

**Location in TSForecaster**: `/home/nol/Workspace/Deep-Model-Identification-Toolbox` (reference copy)

---

### timeseriesdb

**Repository**: [https://github.com/AntoineMahe/timeseriesdb](https://github.com/AntoineMahe/timeseriesdb)
**Version**: v0.1.0
**License**: MIT
**Description**: PostgreSQL time-series database manager providing OHLCV (Open, High, Low, Close, Volume) data storage and retrieval. Shared with pytrading project.

**Features used**:
- DBManager for PostgreSQL connections
- `get_training_data()` for train/val/test splits
- `get_available_products()` for dataset discovery
- Data gap detection and validation

**Location**: `/home/nol/Workspace/timeseriesdb` (shared package)

---

## Academic Papers

### 1. Prioritized Experience Replay (PER)

**Paper**: "Prioritized Experience Replay"
**Authors**: Tom Schaul, John Quan, Ioannis Antonoglou, David Silver
**Published**: ICLR 2016
**arXiv**: [1511.05952](https://arxiv.org/abs/1511.05952)
**Year**: 2015

**Abstract**: Experience replay lets online reinforcement learning agents remember and reuse experiences from the past. In prior work, experience transitions were uniformly sampled from a replay memory. However, this approach simply replays transitions at the same frequency that they were originally experienced, regardless of their significance. We propose prioritized experience replay, a framework for prioritizing transitions based on their expected learning progress, and show that it leads to substantial improvements in learning.

**Implementation in TSForecaster**:
- File: `/home/nol/Workspace/TSForecaster/training/per.py`
- Classes: `PrioritizedReplayBuffer`, `SumTree`
- Features: Priority-based sampling with importance sampling weights
- Usage: Training scheme for focusing on high-error samples

**Key Concepts**:
- Priority calculation: `p_i = |δ_i| + ε` where δ is TD-error
- Stochastic prioritization: `P(i) = p_i^α / Σ p_k^α`
- Importance sampling weights: `w_i = (N * P(i))^(-β) / max_w`
- Annealing β from 0.4 to 1.0 over training

**BibTeX**: See `references.bib`

---

### 2. Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting

**Paper**: "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting"
**Authors**: Haoyi Zhou, Shanghang Zhang, Jieqi Peng, Shuai Zhang, Jianxin Li, Hui Xiong, Wancai Zhang
**Published**: AAAI 2021 (Best Paper Award)
**arXiv**: [2012.07436](https://arxiv.org/abs/2012.07436)
**Code**: [https://github.com/zhouhaoyi/Informer2020](https://github.com/zhouhaoyi/Informer2020)

**Abstract**: Many real-world applications require the prediction of long sequence time-series, such as electricity consumption planning. Long sequence time-series forecasting (LSTF) demands a high prediction capacity of the model, which is the ability to capture precise long-range dependency coupling between output and input efficiently. Recent studies have shown the potential of Transformer to increase the prediction capacity. However, there are several severe issues with Transformer that prevent it from being directly applicable to LSTF.

**Key Contributions**:
1. **ProbSparse Self-Attention**: Reduces complexity from O(L²) to O(L log L)
2. **Self-Attention Distilling**: Reduces memory footprint through feature map compression
3. **Generative Decoder**: Predicts long sequences in one forward pass (not iterative)

**Implementation in TSForecaster**:
- File: `/home/nol/Workspace/TSForecaster/models/informer.py`
- Classes: `Informer`, `ProbSparseAttention`, `DataEmbedding`, `EncoderLayer`, `DecoderLayer`
- Lines: 1-568 (complete implementation)

**Architecture Details**:
- ProbSparse attention with top-k query selection
- Conv1D distilling layers for encoder
- Encoder-decoder with cross-attention
- Positional encoding (sinusoidal + temporal)

**BibTeX**: See `references.bib`

---

### 3. Attention Is All You Need (Transformer)

**Paper**: "Attention Is All You Need"
**Authors**: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
**Published**: NeurIPS 2017
**arXiv**: [1706.03762](https://arxiv.org/abs/1706.03762)

**Abstract**: The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely.

**Key Concepts**:
- Multi-head self-attention
- Scaled dot-product attention: `Attention(Q,K,V) = softmax(QK^T / √d_k)V`
- Positional encoding (sinusoidal)
- Feed-forward networks with residual connections

**Implementation in TSForecaster**:
- File: `/home/nol/Workspace/TSForecaster/models/attention.py` (Multi-head attention)
- File: `/home/nol/Workspace/TSForecaster/models/decoder.py` (Decoder-only architecture)
- Classes: `MultiHeadAttention`, `TransformerDecoder`, `TransformerDecoderLayer`

**Usage**:
- Attention models for time-series forecasting
- Decoder-only transformer (GPT-style for time series)
- Cross-attention in Informer

**BibTeX**: See `references.bib`

---

### 4. Long Short-Term Memory (LSTM)

**Paper**: "Long Short-Term Memory"
**Authors**: Sepp Hochreiter, Jürgen Schmidhuber
**Published**: Neural Computation, 1997
**DOI**: [10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735)

**Abstract**: Learning to store information over extended time intervals by recurrent backpropagation takes a very long time, mostly because of insufficient, decaying error backflow. We briefly review Hochreiter's (1991) analysis of this problem, then address it by introducing a novel, efficient, gradient-based method called long short-term memory (LSTM).

**Key Concepts**:
- Forget gate: `f_t = σ(W_f · [h_{t-1}, x_t] + b_f)`
- Input gate: `i_t = σ(W_i · [h_{t-1}, x_t] + b_i)`
- Output gate: `o_t = σ(W_o · [h_{t-1}, x_t] + b_o)`
- Cell state: `C_t = f_t * C_{t-1} + i_t * tanh(W_C · [h_{t-1}, x_t] + b_C)`

**Implementation in TSForecaster**:
- File: `/home/nol/Workspace/TSForecaster/models/lstm.py`
- Uses: `tf.keras.layers.LSTM` (TensorFlow 2.x implementation)
- Features: Stateful mode for continuous hidden state across batches

**BibTeX**: See `references.bib`

---

### 5. Learning Phrase Representations using RNN Encoder-Decoder (GRU)

**Paper**: "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"
**Authors**: Kyunghyun Cho, Bart van Merrienboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, Yoshua Bengio
**Published**: EMNLP 2014
**arXiv**: [1406.1078](https://arxiv.org/abs/1406.1078)

**Abstract**: In this paper, we propose a novel neural network model called RNN Encoder-Decoder that consists of two recurrent neural networks (RNN). One RNN encodes a sequence of symbols into a fixed-length vector representation, and the other decodes the representation into another sequence of symbols. The encoder and decoder of the proposed model are jointly trained to maximize the conditional probability of a target sequence given a source sequence.

**Key Concepts (GRU)**:
- Update gate: `z_t = σ(W_z · [h_{t-1}, x_t])`
- Reset gate: `r_t = σ(W_r · [h_{t-1}, x_t])`
- Hidden state: `h_t = (1-z_t) * h_{t-1} + z_t * tanh(W · [r_t * h_{t-1}, x_t])`
- Simpler than LSTM (2 gates vs 3), fewer parameters

**Implementation in TSForecaster**:
- File: `/home/nol/Workspace/TSForecaster/models/lstm.py` (GRU class)
- Uses: `tf.keras.layers.GRU`

**BibTeX**: See `references.bib`

---

### 6. Quantile Regression

**Paper**: "Regression Quantiles"
**Authors**: Roger Koenker, Gilbert Bassett Jr.
**Published**: Econometrica, 1978
**DOI**: [10.2307/1913643](https://doi.org/10.2307/1913643)

**Abstract**: A simple minimization problem yielding the ordinary sample quantiles in the location model is shown to generalize naturally to the linear model generating a new class of statistics we term "regression quantiles."

**Key Concepts**:
- Quantile loss (pinball loss): `L_τ(y, ŷ) = (y - ŷ) * (τ - 𝟙{y < ŷ})`
- Non-parametric uncertainty quantification
- Prediction intervals from quantile forecasts

**Extensions for Neural Networks**:
- Cannon, A. J. (2011). "Quantile regression neural networks: Implementation in R and application to precipitation downscaling." Computers & Geosciences.
- Rodrigues, F., Pereira, F. (2018). "Beyond Expectation: Deep Joint Mean and Quantile Regression for Spatio-Temporal Problems." arXiv:1808.08798

**Implementation in TSForecaster**:
- File: `/home/nol/Workspace/TSForecaster/models/distributional/quantile.py`
- Functions: `quantile_loss()`, `monotone_quantiles()`
- Features:
  - Multi-quantile prediction
  - Crossing penalty for monotonicity enforcement
  - Configurable quantiles (default: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])

**Note**: This is distinct from **distributional reinforcement learning** (Bellemare et al., 2017), which uses categorical/quantile distributions for value functions in RL. Implementing distributional RL methods remains a future research direction.

**BibTeX**: See `references.bib`

---

## Future Research Directions

### Distributional Reinforcement Learning

**Paper**: "A Distributional Perspective on Reinforcement Learning"
**Authors**: Marc G. Bellemare, Will Dabney, Rémi Munos
**Published**: ICML 2017
**arXiv**: [1707.06887](https://arxiv.org/abs/1707.06887)

**Abstract**: In this paper we argue for the fundamental importance of the value distribution: the distribution of the random return received by a reinforcement learning agent. This is in contrast to the common approach to reinforcement learning which models the expectation of this return, or value. Although there is an established body of literature studying the value distribution, thus far it has always been used for a specific purpose such as implementing risk-aware behaviour.

**Key Concepts**:
- C51 algorithm (categorical distribution)
- Quantile regression DQN (QR-DQN)
- Implicit Quantile Networks (IQN)

**Status**: **NOT YET IMPLEMENTED** in TSForecaster. The current quantile regression implementation is for uncertainty quantification in supervised learning, not distributional RL. Implementing C51, QR-DQN, or IQN for time-series forecasting is a future research direction.

---

## Algorithm Sources

### GRAD (Gradient-Based Sampling)

**Source**: Deep-Model-Identification-Toolbox (`networks/samplers.py`)
**Implementation**: `/home/nol/Workspace/TSForecaster/grad_trainer.py`
**Description**: Sample large superbatch, compute per-sample gradients or losses, resample based on magnitude with importance sampling weights.

**Algorithm**:
1. Sample superbatch (e.g., 256 samples)
2. Compute priorities:
   - **Gradient-based** (slow): `||∇_θ L(x_i)||_2` - per-sample gradient norm
   - **Loss-based** (fast): `|L(x_i)|` - per-sample loss magnitude (58.6x faster on CPU)
3. Compute probabilities: `P(i) = priority_i^α / Σ priority_k^α`
4. Resample batch (e.g., 64 samples) based on probabilities
5. Apply importance sampling weights: `w_i = (N * P(i))^(-β)`

**Rationale**: Focus training on "hard" samples (high gradient = steep loss landscape = difficult examples).

---

### K-Fold Cross-Validation (Two-Stage Splitting)

**Source**: Deep-Model-Identification-Toolbox
**Implementation**: `/home/nol/Workspace/TSForecaster/kfold.py`
**Description**: Maintains chronological ordering for time-series data.

**Algorithm**:
1. Split entire dataset into k folds
2. Select test fold at index `test_idx` (0 to k-1)
3. Remove test fold from remaining folds
4. Re-split remaining (k-1) folds
5. Select validation fold at index `val_idx` (0 to k-2)
6. Remaining folds become training set

**Example** (k=5, test_idx=4, val_idx=3):
- Original folds: [0, 1, 2, 3, 4]
- Test fold: 4
- Remaining: [0, 1, 2, 3]
- Validation fold: 3 (index 3 in remaining)
- Training folds: [0, 1, 2]

---

### Multi-Head CNN

**Source**: RSS robotics paper (specific citation pending)
**Implementation**: `/home/nol/Workspace/TSForecaster/models/mhcnn.py`
**Description**: Multiple parallel convolutional branches with different kernel sizes for multi-scale temporal pattern extraction.

**Architecture**:
- Multiple conv heads (e.g., kernel sizes [3, 5, 7])
- Each head: Conv1D → BatchNorm → ReLU → Pooling
- Concatenate head outputs
- Dense layers for prediction

**Experiments**: 48 variations tested in original RSS paper.

---

### Continuous RNN

**Source**: RSS robotics paper (specific citation pending)
**Implementation**: `/home/nol/Workspace/TSForecaster/training/continuous_rnn.py`
**Description**: Stateful RNN where hidden state persists across batches, enabling long-term temporal dependencies.

**Usage**:
- Multi-step trajectory prediction (default: 20 steps)
- Boat telemetry forecasting
- Requires chronological data ordering

---

## Additional References

### Deep Learning Fundamentals

**Batch Normalization**:
- Ioffe, S., Szegedy, C. (2015). "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift." ICML 2015.

**Dropout**:
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., Salakhutdinov, R. (2014). "Dropout: A Simple Way to Prevent Neural Networks from Overfitting." JMLR.

**Convolutional Neural Networks**:
- LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). "Gradient-based learning applied to document recognition." Proceedings of the IEEE.

**Adam Optimizer**:
- Kingma, D. P., Ba, J. (2014). "Adam: A Method for Stochastic Optimization." ICLR 2015. arXiv:1412.6980

---

## Documentation Metadata

**Last Updated**: 2025-12-24
**TSForecaster Version**: 0.1.0
**Maintainer**: Antoine Mahe (antoine.mahe.89@proton.me)

For BibTeX entries, see `references.bib`.
