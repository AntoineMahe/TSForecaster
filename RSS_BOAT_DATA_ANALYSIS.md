# RSS Boat Paper Data Analysis

**Date**: 2025-11-26
**Status**: Initial inspection completed
**Purpose**: Understand data structure and paper requirements for reproduction

---

## Paper Summary

**Title**: "A Comprehensive Benchmark of Neural Networks for System Identification"
**Authors**: Antoine Richard, Antoine Mahé, Cédric Pradalier, Offer Rozenstein, Matthieu Geist
**Conference**: ICAR (International Conference on Advanced Robotics)

### Key Contributions

1. **Comprehensive benchmark** of 332+ neural network models for system identification
2. **6 architecture types**: MLP, CNN, MH-CNN, RNN, LSTM, GRU
3. **4 activation functions**: tanh, sigmoid, ReLU, Leaky-ReLU
4. **3 robotics datasets**: Simulated drone (Bebop), Simulated boat (Heron), Real drone (AscTec)

### Main Findings

**Architecture Ranking (Single-Step Accuracy)**:
```
LSTM ≈ GRU > RNN > MLP > MH-CNN > CNN
```

**Best Performance**:
- **LSTM/GRU**: ~50% improvement over best non-recurrent networks
- **MLP**: Simple, fast, easy to train - attractive for most applications
- **Leaky-ReLU**: Consistently outperforms other activation functions

---

## Data Structure

### Location Summary

| Type | Path | Description |
|------|------|-------------|
| **Paper Results** | `/home/nol/Data/bibliothèque/These_Home/ICARdata` | Trained models, graphs, logs |
| **Paper PDF** | `/home/nol/Data/bibliothèque/These_Home/Documents/MyWrittings/paper-ICAR/root.pdf` | Full paper |
| **Raw Data** | `/home/nol/Data/bibliothèque/These_Home/Workspace/rss_boat_paper/rss-kingfisher-drone/data` | HDF5 datasets |

### 1. Boat Data (DAISY-R / Kingfisher / Heron)

**Dataset Path**: `data/datasets_401/*/final_data.h5`
**Number of Datasets**: 14 experiments (different dates: 170223, 170303, 170307, etc.)

**HDF5 Structure**:
```python
Keys: ['train_X']
Shape: (83416, 1125)  # ~83k samples, 1125 features
Dtype: float64
```

**Feature Breakdown** (1125 features total):
- Based on sequence_length=16 (from paper: "fed sequences of sixteen states")
- State: 3 variables (vx, vy, ωz)
- Command: 2 variables (u1, u2 - left/right turbine)
- **Total per timestep**: 5 variables
- **Sequence encoding**: 16 timesteps × 5 variables = 80 features
- **Additional features**: Likely includes timestamps, derivatives, or engineered features

**Physical System**:
- Clearpath Heron USV (Unmanned Surface Vessel)
- Simulated in Gazebo with UUV Simulator
- Nonlinear turbine dynamics + water resistance
- Sampling rate: Not specified in paper (likely ~5-10 Hz)

### 2. Drone Data (Real AscTec)

**Dataset Path**: `data/datasets/drone/new_reel/*.h5`
**Number of Files**: 20+ files (odom and gps variations)

**HDF5 Structure**:
```python
Keys: ['train_X']
Shape: (3627, 8)  # Smaller dataset - only 2 minutes @ 100Hz
Dtype: float64
```

**Features** (8 total):
- Likely velocity commands (6D: vx, vy, vz, ωx, ωy, ωz)
- Or state observations (pose + velocity subset)
- High sampling rate: 100Hz (from EuRoC MAV Dataset Vicon Room)

**Physical System**:
- AscTec Hexarotor (6 motors)
- Real hardware in motion capture setup
- High-precision Vicon tracking @ 100Hz
- Command: 6 variables (one per rotor)
- State: 7 variables (vx, vy, vz, qx, qy, qz, qw)

---

## Paper Experiment Structure

### Training Schemes Tested

From ICARdata directory structure:

| Forecast Horizon | Training Scheme | Description |
|------------------|-----------------|-------------|
| **1s** | **STD** | Standard uniform sampling |
| **1s** | **PER** | Prioritized Experience Replay |
| **1s** | **GRAD** | Gradient-based sampling |
| **5s** | **STD** | Multi-step (5-step) uniform |
| **5s** | **PER** | Multi-step PER |
| **5s** | **GRAD** | Multi-step GRAD |

**Key Observation**: Paper tested both 1-step and 5-step (multi-step) prediction horizons.

### Result Directory Structure

```
ICARdata/
├── DAISY-R/           # Boat (Heron simulation)
│   ├── 1s_STD/        # 1-step, Standard training
│   │   ├── test_0/    # Test configuration 0
│   │   │   ├── r0/    # Run 0 (5 runs per config)
│   │   │   │   ├── final_NN.data-00000-of-00001
│   │   │   │   ├── final_NN.index
│   │   │   │   ├── final_NN.meta
│   │   │   │   ├── means.npy            # Normalization stats (2,) - vx, vy means
│   │   │   │   ├── std.npy              # Normalization stats (2,) - vx, vy stds
│   │   │   │   ├── result.npy           # Summary results (29,)
│   │   │   │   ├── train_loss_log.npy   # (2500, 3) - epoch, loss, ?
│   │   │   │   ├── test_single_step_loss_log.npy  # (500, 2)
│   │   │   │   └── test_multi_step_loss_log.npy   # (500, 4)
│   │   │   ├── r1/ ... r9/              # 10 runs total
│   │   ├── test_1/ ... test_4/          # 5 test configurations
│   ├── 1s_PER/
│   ├── 1s_GRAD/
│   ├── 5s_STD/
│   ├── 5s_PER/
│   └── 5s_GRAD/
├── DRONE-REAL-R/      # Real drone
│   ├── 1s_STD/
│   ├── 1s_PER/
│   └── 1s_GRAD/
└── DRONE-SIMU-R/      # Simulated drone
    ├── 1s_STD/
    ├── 1s_PER/
    └── 1s_GRAD/
```

**Normalization**:
- `means.npy`: (2,) → [1.179e-10, -8.696e-11] ≈ [0, 0] (velocity centered)
- `std.npy`: (2,) → [0.164, 0.275] (velocity scales)

**Training Details**:
- 2500 training steps logged
- Evaluation every 50 steps → 500 evaluation points
- Results averaged over 5 runs (r0-r4 in some cases, r0-r9 in others)

---

## Key Paper Specifications

### Training Configuration

**Sequence Length**: 16 timesteps
**Prediction Task**: Predict next state (t+1) from sequence [t-15, ..., t]

**Optimizer**: ADAM
- **Non-recurrent** (MLP, CNN, MH-CNN):
  - Loss: L2 (MSE)
  - Learning rate: 0.01
- **Recurrent** (RNN, LSTM, GRU):
  - Loss: Huber loss
  - Learning rate: 0.005

**No regularization**: Paper explicitly states MLPs are "shallow and simple enough not to require dropout or batch normalization"

### Evaluation Metrics

1. **Single-Step Accuracy**: MSE on validation set (instantaneous accuracy)
2. **Multi-Step Accuracy**: MSE on 50 trajectories of 20 elements
   - Simulated datasets: 4 seconds trajectories
   - Real drone: 200ms trajectories (20 steps @ 100Hz)

3. **Computational Metrics**:
   - Model size (RAM)
   - Parameter count
   - Inference time (CPU - Intel i7-4770)

### Data Splits

**Simulated Drone (Bebop)**:
- Total: 19 hours @ 5Hz → ~342,000 samples
- Train: 14h, Val: 2h, Test: 3h

**Simulated Boat (Heron)**:
- Total: 20 hours @ ~5Hz → ~360,000 samples
- Train: 15h, Val: 2h, Test: 3h

**Real Drone (AscTec)**:
- Total: 2 minutes @ 100Hz → 27,000 samples
- Train: 80%, Val: 10%, Test: 10%

---

## Architectures Tested in Paper

### 1. MLP (43 architectures)
- Layers: 1-4 layers
- Hidden units: 16, 32, 64, 128
- **Best**: 2-layer networks for single-step, 3-layer for multi-step

### 2. CNN (40 architectures)
- Kernel sizes: 3-6
- Channels: 1x to 4x input size
- Depth: up to 4 conv + 2 pooling layers
- Decoder: 2-layer MLP (128-64, 64-64, or 128-32)
- **Best**: Kernel size 3

### 3. MH-CNN (48 architectures)
- 4 branches with kernel sizes 3-6
- Each branch processes all input (not per-variable)
- Network "chooses" which kernel to use

### 4. RNN/LSTM/GRU (48 each = 144 total)
- Hidden state: 16, 32, 64
- Depth: 1-3 cells
- Decoder: 0-1 layer MLP (16, 32, or 64 units)

**CRITICAL**: Paper used **Continuous RNN** - hidden state persists across batches!
- Training: Sequences ordered chronologically, shifted by 1 at each epoch
- Inference: Hidden state maintained across sequence predictions

---

## Missing Architectures from Current Forcast

Comparing paper architectures to our current implementation:

| Architecture | Paper | Forcast | Notes |
|--------------|-------|---------|-------|
| MLP | ✅ | ✅ | **Implemented** |
| CNN | ✅ | ✅ | **Implemented** |
| MH-CNN | ✅ | ❌ | **MISSING** - Multi-head CNN |
| RNN (simple) | ✅ | ❌ | **MISSING** - Simple RNN cell |
| LSTM | ✅ | ✅ | **Implemented** |
| GRU | ✅ | ✅ | **Implemented** |
| Attention | ❌ | ✅ | We have, paper doesn't |

**Note**: Paper does NOT test Attention mechanisms - this is NEW in our toolbox!

---

## Missing Training Schemes from Current Forcast

| Training Scheme | Paper | Forcast | Description |
|----------------|-------|---------|-------------|
| **STD** (Uniform) | ✅ | ✅ | **Implemented** - Standard sampling |
| **PER** | ✅ | ❌ | **MISSING** - Prioritized Experience Replay [4] |
| **GRAD** | ✅ | ❌ | **MISSING** - Gradient-based sampling [5] |
| **Continuous RNN** | ✅ | ❌ | **MISSING** - Hidden state persistence |

**References from paper**:
- [4] Schaul et al., "Prioritized experience replay," arXiv:1511.05952, 2015
- [5] Katharopoulos & Fleuret, "Biased importance sampling for deep neural network training," arXiv:1706.00043, 2017

---

## Requirements for Paper Reproduction

### Data Preparation

1. **Convert HDF5 to our format**:
   - Current: Single key `train_X` with all features concatenated
   - Need: Separate sequences (X) and targets (y)
   - Need: Apply sequence windowing (16 timesteps input → 1 step output)

2. **Normalization**:
   - Paper uses per-variable normalization (means.npy, std.npy)
   - Our current: StandardScaler on all features
   - **Action**: Match paper's normalization scheme

3. **Data splits**:
   - Paper: Time-based splits (not random)
   - Boat: 14h train, 2h val, 3h test (or total samples: 75% / 10% / 15%)
   - **Action**: Chronological splits, not random

### Architecture Implementation

**Priority 1 - Missing from Paper**:
1. ✅ MH-CNN (Multi-Head CNN) - 48 variations
2. ✅ Simple RNN (control for LSTM/GRU comparison)

**Priority 2 - Training Schemes**:
3. ✅ PER (Prioritized Experience Replay)
4. ✅ GRAD (Gradient-based importance sampling)
5. ✅ Continuous RNN (hidden state persistence)

### Training Configuration

**Match paper settings**:
- Sequence length: 16 (currently configurable ✓)
- Forecast horizon: 1 or 5 (currently 1 ✓)
- Optimizer: ADAM ✓
- Learning rates: 0.01 (MLP/CNN), 0.005 (RNN/LSTM/GRU)
- Loss: L2 for feedforward, Huber for recurrent
- No dropout/batch-norm for shallow MLPs
- Evaluation frequency: Every 50 training steps

### Evaluation Protocol

**Metrics to implement**:
1. ✅ Single-step MSE (we have this)
2. ✅ Multi-step MSE on trajectories:
   - Sample 50 random trajectories of 20 elements
   - Model iterates on its own predictions
   - Per-trajectory MSE, then average
3. ⚠️  Inference time profiling (CPU-based)
4. ⚠️  Model size tracking

---

## Reproduction Roadmap

### Phase 1: Data Preparation (1 day)

- [ ] Create `scripts/prepare_boat_data.py`:
  - Load HDF5 from `datasets_401/*/final_data.h5`
  - Decode 1125 features back to time sequences
  - Apply windowing (16 → 1)
  - Save in our format (or adapt pipeline)
- [ ] Verify normalization matches paper
- [ ] Implement chronological train/val/test splits

### Phase 2: Missing Architectures (2-3 days)

- [ ] Implement MH-CNN:
  - 4 branches with kernel sizes [3, 4, 5, 6]
  - Each branch processes full input
  - Concatenate outputs → 2-layer MLP decoder
- [ ] Implement simple RNN:
  - Single tanh cell (no LSTM gates)
  - Control comparison for LSTM/GRU

### Phase 3: Training Schemes (3-4 days)

- [ ] Implement PER:
  - Priority buffer based on TD-error (prediction error)
  - Prioritized sampling with importance weights
- [ ] Implement GRAD:
  - Sample based on gradient magnitude
  - Biased importance sampling
- [ ] Implement Continuous RNN:
  - Modify data loader: chronological ordering
  - Persist hidden state across batches
  - Reset only at epoch boundaries

### Phase 4: Evaluation (1-2 days)

- [ ] Multi-step trajectory evaluation:
  - Sample 50 trajectories × 20 steps
  - Autoregressive prediction
  - Per-trajectory MSE
- [ ] Inference time profiling (CPU)
- [ ] Model size tracking

### Phase 5: Reproduction (1 week)

- [ ] Train all paper configurations:
  - 6 architectures × multiple sizes = ~300 models
  - 3 training schemes (STD, PER, GRAD)
  - 2 forecast horizons (1-step, 5-step)
  - 5 runs per configuration
- [ ] Generate comparison tables (Table I format)
- [ ] Validate results match paper

---

## Key Insights

### What Works Best (from paper)

1. **LSTM/GRU dominate** single-step accuracy (~50% better than MLP)
2. **MLP is practical**: Fast, simple, good enough for most applications
3. **Leaky-ReLU > ReLU > tanh/sigmoid** consistently
4. **Smaller models** better for single-step, **larger models** better for multi-step
5. **CNN kernel size 3** optimal (larger kernels don't help)
6. **Shallow is enough**: 2-3 layers often outperform deeper networks

### What to Avoid

1. **Sigmoid/tanh**: Vanishing gradients, slower convergence
2. **Deep VGG-like CNNs**: No benefit for 1D time series
3. **MH-CNN**: High complexity, marginal gains over simple CNN
4. **Over-parameterization**: More params ≠ better accuracy for single-step

### Open Questions

1. **Why no Attention?** Paper published 2019 (before Transformers boom)
   - Our Attention implementation is NEW - potential paper extension!
2. **Continuous RNN details**: How exactly is hidden state initialized/reset?
3. **Multi-step degradation**: Why do RNNs perform worse on Heron multi-step?
   - Paper suspects TensorFlow implementation issue
4. **Feature engineering**: What are the 1125 features in boat data?
   - 16 timesteps × 5 vars = 80 (expected)
   - 1125 features suggests heavy feature engineering or different encoding

---

## Next Steps

**Immediate Actions**:

1. ✅ Examine one boat HDF5 file in detail:
   - Decode the 1125 features
   - Understand sequence encoding
   - Check if it matches paper description

2. ✅ Read paper results sections carefully:
   - Note exact hyperparameters used for best models
   - Identify evaluation protocol details

3. ⏭️  Start with simplest missing piece:
   - Implement simple RNN (easiest)
   - Verify training works on our crypto data
   - Then tackle MH-CNN

4. ⏭️  Prepare boat data loader:
   - Critical for final reproduction
   - Can develop in parallel with architecture work

**Success Criteria**:
- Reproduce Table I results within 10% error
- Validate on boat data (DAISY-R)
- Demonstrate new results with Attention models
- Potential follow-up paper: "System Identification with Attention Mechanisms"

---

## References

**Paper**: `/home/nol/Data/bibliothèque/These_Home/Documents/MyWrittings/paper-ICAR/root.pdf`

**Data**:
- Boat: `/home/nol/Data/bibliothèque/These_Home/Workspace/rss_boat_paper/rss-kingfisher-drone/data/datasets_401/*/final_data.h5`
- Results: `/home/nol/Data/bibliothèque/These_Home/ICARdata/`

**Key Citations from Paper**:
- [4] Schaul et al., "Prioritized experience replay" (PER)
- [5] Katharopoulos & Fleuret, "Biased importance sampling" (GRAD)
- [13] Cho et al., "Learning phrase representations using RNN encoder-decoder" (GRU)
- [14] Hochreiter & Schmidhuber, "Long short-term memory" (LSTM)
