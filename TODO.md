# Forcast - TODO & Progress Tracker

**Last Updated**: 2025-11-27
**Project Status**: Phase 4 In Progress - Training Schemes (3/7 Complete) ✅

---

## Quick Status

**What Works** ✅:
- PostgreSQL integration (14 crypto products)
- Docker + GPU setup (NVIDIA TensorFlow 25.02)
- Data abstraction (PostgreSQL, CSV, HDF5, Synthetic)
- Domain-agnostic design (finance, dynamics, robotics)
- **Multivariate prediction** (predict 1, some, or ALL features - default: all)
- **8 core models: MLP, CNN, MHCNN, RNN, LSTM, GRU, Attention, MultiHeadAttention** ✅
- **3 training schemes: Uniform ✅, PER ✅, GRAD ✅** (Gradient-Based Sampling)
- Training infrastructure with early stopping, checkpointing, TensorBoard
- **106+ tests passing (100% pass rate)**
- CLI training with model/scheme selection

**What's Missing** ❌:
- 6 more architectures (CNN-LSTM, physics-informed, evidential)
- 4 more training schemes (Co-teaching, Seq2Seq variants)
- Paper reproduction validation

---

## Current TODO (Dependency-Aware Priority)

### 🎯 Phase 1: Immediate Actions (Can Start Now)

#### 1. Benchmark Current Models (1 day) - HIGH PRIORITY
- [ ] Compare MLP/CNN/LSTM/GRU/Attention on synthetic data
  - Run on easy/medium/hard patterns
  - Metrics: convergence speed, final loss, prediction quality
  - Create benchmark report
- [ ] Document baseline performance
- [ ] Identify best model per use case

**Status**: READY TO START
**Blocking**: Nothing
**Deliverable**: `BENCHMARK_REPORT.md`

---

#### 2. Inspect RSS Boat Paper Data (1 day) - HIGH PRIORITY
- [ ] Examine data structure at `/home/nol/Data/bibliothèque/These_Home/Workspace/rss_boat_paper/rss-kingfisher-drone/data`
  - `datasets_401/*/final_data.h5` (14+ boat experiments)
  - `datasets/drone/*/real_drone_teleop_*.h5` (drone data)
- [ ] Analyze HDF5 keys, shapes, feature names
- [ ] Identify which models/training schemes were used in paper
- [ ] Document requirements for paper reproduction

**Status**: READY TO START
**Blocking**: Nothing
**Deliverable**: `RSS_BOAT_DATA_ANALYSIS.md`

---

### 🔧 Phase 2: Missing Architectures (Required for Paper)

#### 3. Implement RNN (2 days) - HIGH PRIORITY
- [ ] Basic recurrent neural network
- [ ] Test on synthetic data
- [ ] Integration tests
- [ ] Compare with LSTM/GRU

**Status**: PENDING
**Blocking**: Nothing (can start after benchmark/data inspection)
**Deliverable**: `models/rnn.py`, tests

---

#### 4. Implement CNN-LSTM Hybrid (2 days) - HIGH PRIORITY
- [ ] Convolutional feature extraction + LSTM temporal modeling
- [ ] Test on multivariate time series
- [ ] Compare with pure CNN and pure LSTM

**Status**: PENDING
**Blocking**: RNN complete (optional, can be parallel)
**Deliverable**: `models/cnn_lstm.py`, tests

---

#### 5. Implement Multi-Head Attention (3 days) - HIGH PRIORITY
- [ ] **ATTNMP** - Multi-head attention (single position)
- [ ] **ATTNMPMH** - Multi-head attention (multi-position)
- [ ] Compare with current ATTNSP (single-head)
- [ ] Visualization of attention weights across heads

**Status**: PENDING
**Blocking**: RNN, CNN-LSTM (for full comparison)
**Deliverable**: `models/attention_multihead.py`, tests

**Checkpoint**: After this, we have **9/13 architectures (69%)**

---

### 🧬 Phase 3: Physics-Informed Models (Required for Paper)

#### 6. Implement MLP_PHY (3-4 days) - HIGH PRIORITY
- [ ] Linear state-space component: `A*X_t + B*U_t`
- [ ] Neural residual component: `F(X, U)`
- [ ] Combined: `X_{t+1} = A*X_t + B*U_t + F(X,U)`
- [ ] Dual loss function (physics + residual)
- [ ] Test on boat dynamics data

**Status**: PENDING
**Blocking**: Core architectures complete
**Deliverable**: `models/mlp_phy.py`, tests

---

#### 7. Implement ATTNMPMH_PHY (3-4 days) - HIGH PRIORITY
- [ ] Physics-informed multi-head attention
- [ ] State-space integration with attention
- [ ] Test on complex dynamics

**Status**: PENDING
**Blocking**: ATTNMPMH + MLP_PHY complete
**Deliverable**: `models/attention_phy.py`, tests

**Checkpoint**: After this, we have **11/13 architectures (85%)**

---

### 🎓 Phase 4: Training Schemes (Required for Paper)

#### 8. Implement PER - Prioritized Experience Replay ✅ COMPLETE
- [x] SumTree data structure for O(log n) priority sampling
- [x] PrioritizedReplayBuffer with importance sampling
- [x] Parameters: `per_alpha`, `per_beta`, `per_epsilon`
- [x] PERTrainer with train_step_per and train_with_per
- [x] CLI integration with --training-scheme per
- [x] 25 unit tests (100% passing)
- [x] Zero NumPy deprecation warnings
- [x] End-to-end training verified

**Status**: ✅ COMPLETE (2025-11-27)
**Deliverable**: `training/per.py`, `per_trainer.py`, tests ✅
**Usage**: `python3 train.py --training-scheme per --per-alpha 0.6 --per-beta 0.4`

---

#### 9. Implement GRAD - Gradient-Based Sampling ✅ COMPLETE
- [x] Superbatch sampling with per-sample gradient computation
- [x] Gradient-based probability weighting for batch resampling
- [x] Importance sampling weights to correct bias
- [x] Parameter: `superbatch_size` (must be > batch_size)
- [x] GRADTrainer with compute_sample_gradients and sample_batch_from_superbatch
- [x] CLI integration with --training-scheme grad
- [x] 8 unit tests (100% passing)
- [x] End-to-end training verified

**Status**: ✅ COMPLETE (2025-11-27)
**Deliverable**: `grad_trainer.py`, `tests/test_grad_trainer.py` ✅
**Usage**: `python3 train.py --training-scheme grad --superbatch-size 256 --batch-size 64`

---

#### 10. Implement Co-Teaching (2-3 days) - HIGH PRIORITY
- [ ] Dual model training for noise robustness
- [ ] Cross-teaching mechanism
- [ ] Parameters: `tau`, `k_iter`
- [ ] Test on noisy labels

**Status**: READY TO START
**Blocking**: None (GRAD complete ✅)
**Deliverable**: `training/coteaching_trainer.py`, tests

---

#### 11. Implement Seq2Seq Training Schemes (4-5 days) - HIGH PRIORITY
- [ ] **Seq2Seq** - Encoder-decoder architecture
- [ ] **RNN_Seq2Seq** - Recurrent encoder-decoder
- [ ] **Continuous_Seq2Seq** - Stateful sequence-to-sequence
- [ ] Test on long-horizon prediction

**Status**: PENDING
**Blocking**: Co-teaching complete
**Deliverable**: `training/seq2seq_trainer.py`, tests

---

#### 12. Implement Continuous RNN (3-4 days) - HIGH PRIORITY
- [ ] Hidden state persistence across batches
- [ ] Continuity flags to avoid state resets
- [ ] Data augmentation via sequence rolling
- [ ] Test long-term dependencies

**Status**: PENDING
**Blocking**: Seq2Seq complete
**Deliverable**: `training/continuous_rnn.py`, tests

**Checkpoint**: After this, we have **7/7 training schemes (100%)**

---

### 🎓 Phase 5: Paper Reproduction (FINAL VALIDATION)

#### 13. Reproduce RSS Boat Paper Results (3-5 days) - HIGHEST PRIORITY
**⚠️ BLOCKED BY**: All architectures + all training schemes complete

- [ ] Load boat/drone data with correct preprocessing
- [ ] Use original hyperparameters from paper
- [ ] Run experiments with same models/schemes as paper
- [ ] Compare TF2 results with TF1 published results
- [ ] Validate framework correctness (target: within 5%)
- [ ] Document discrepancies and explanations

**Status**: BLOCKED
**Blocking Dependencies**:
  - 11/13 architectures complete
  - 7/7 training schemes complete
  - Data inspection complete

**Success Criteria**: Match paper results within 5%
**Deliverable**: `PAPER_REPRODUCTION_REPORT.md`

---

### 🛠️ Phase 6: Enhancement Features (Lower Priority)

#### 14. Dataset Size Estimation Helper (1 day) - MEDIUM PRIORITY
- [ ] Calculate model parameters for each architecture
- [ ] Provide data requirements estimation
- [ ] Rule of thumb: 10x params → dataset size
- [ ] CLI helper: `python estimate_data.py --model LSTM --lstm-units 64 32`

**Status**: PENDING
**Blocking**: Nothing (can do anytime)
**Deliverable**: `tools/estimate_data_requirements.py`

---

#### 15. Multi-Granularity Data Support (2-3 days) - MEDIUM PRIORITY
- [ ] Design multi-granularity data loading
  - Combine 5m + 1h + 1d for same product
- [ ] Hierarchical time-series features
- [ ] Cross-granularity attention mechanisms
- [ ] Test on crypto data with multiple granularities

**Status**: PENDING
**Blocking**: Nothing (enhancement feature)
**Deliverable**: `data_pipeline_multigran.py`

---

#### 16. Implement EVDMLP - Evidential Deep Learning (3-4 days) - LOW PRIORITY
- [ ] DenseNormalGamma layer
- [ ] Normal-Inverse-Gamma loss
- [ ] Epistemic + aleatoric uncertainty
- [ ] Prediction intervals
- [ ] Uncertainty visualization

**Status**: PENDING
**Blocking**: Paper reproduction complete (nice-to-have)
**Deliverable**: `models/evdmlp.py`

---

#### 17. Grid Search Infrastructure (2-3 days) - MEDIUM PRIORITY
- [ ] Create `scripts/run_grid_search.py`
  - Hyperparameter grid specification
  - Parallel execution (multiprocessing or joblib)
  - Resource management (GPU allocation)
- [ ] YAML configuration support
  - Grid search config files
  - Model/training parameter ranges
  - Cross-validation setup
- [ ] Result aggregation and storage
  - SQLite database for results
  - CSV export
  - Best model tracking
- [ ] Visualization scripts
  - Hyperparameter importance plots
  - Convergence comparison across configs
  - Performance heatmaps
- [ ] Example configurations
  - LSTM grid search example
  - Attention hyperparameter tuning
  - Training scheme comparison

**Status**: PENDING
**Blocking**: Core architectures implemented (need models to grid search)
**Deliverable**: `scripts/run_grid_search.py`, `configs/grid_search_*.yaml`, `tools/visualize_grid_results.py`

---

#### 18. Learning Rate Schedules (1-2 days) - MEDIUM PRIORITY
- [ ] Implement 7 learning rate schedules from original toolbox:
  - Constant (already implemented)
  - Exponential decay
  - Step decay
  - Polynomial decay
  - Cosine annealing
  - Warm restarts
  - Reduce on plateau (already via early stopping)
- [ ] Add CLI arguments for schedule selection
- [ ] Test with different models

**Status**: PENDING
**Blocking**: Nothing (can implement anytime)
**Deliverable**: `training/lr_schedules.py`

---

#### 19. Additional Loss Functions (1 day) - LOW PRIORITY
- [ ] Implement additional loss functions:
  - Huber loss (robust to outliers)
  - Quantile loss (for prediction intervals)
  - Custom physics-informed losses
- [ ] Add loss function registry
- [ ] CLI support for loss selection

**Status**: PENDING
**Blocking**: Nothing (enhancement)
**Deliverable**: `training/losses.py`

---

#### 20. Model String Parser (2 days) - MEDIUM PRIORITY
- [ ] Network generator from original toolbox
  - Parse model strings: `LSTM_TANH_hs64_l2_d32`
  - Support all architecture types
  - Support activation functions
  - Support layer sizes and depths
- [ ] Model factory/registry pattern
  - Register all model classes
  - Create from config or string
- [ ] CLI support for string-based model specification
- [ ] Documentation with examples

**Status**: PENDING
**Blocking**: Most architectures implemented
**Deliverable**: `models/network_generator.py`

---

#### 21. Performance Benchmarking & Optimization (2-3 days) - LOW PRIORITY
- [ ] Benchmark TF1 vs TF2 performance
  - Training speed comparison
  - Memory usage profiling
  - GPU utilization
  - Inference speed
- [ ] Optimization techniques
  - Mixed precision training (if beneficial)
  - XLA compilation with `tf.function(jit_compile=True)`
  - Data pipeline optimization (prefetch, cache)
  - Batch size tuning
- [ ] Documentation of best practices
- [ ] Performance benchmark report

**Status**: PENDING
**Blocking**: Paper reproduction complete (final optimization)
**Deliverable**: `PERFORMANCE_BENCHMARK.md`

---

#### 22. Model Variants (2-3 days) - LOW PRIORITY
- [ ] **MLP_EN** - Ensemble MLP
  - Multiple MLPs with voting/averaging
  - Dropout as ensemble approximation
- [ ] **MLP_CPLX** - Complex-valued MLP
  - Custom layers for complex operations
  - Complex activation functions
- [ ] Tests and comparisons

**Status**: PENDING
**Blocking**: Paper reproduction (nice-to-have)
**Deliverable**: `models/mlp_en.py`, `models/mlp_cplx.py`

---

## Progress Tracking

### Architecture Completeness
| Category | Status | Count | Completion |
|----------|--------|-------|------------|
| **Feed-Forward** | 🟢 | 2/2 | 100% |
| MLP | ✅ | - | Done |
| CNN | ✅ | - | Done |
| **Recurrent** | 🟡 | 2/3 | 67% |
| LSTM | ✅ | - | Done |
| GRU | ✅ | - | Done |
| RNN | ❌ | - | **TODO** |
| **Attention** | 🟡 | 2/4 | 50% |
| ATTNSP (single-head) | ✅ | - | Done (2025-11-23) |
| MultiHeadAttention | ✅ | - | **Done (2025-11-27)** |
| ATTNMP | ❌ | - | **TODO** |
| ATTNMPMH_PHY | ❌ | - | **TODO** |
| **Hybrid** | 🔴 | 0/1 | 0% |
| CNN-LSTM | ❌ | - | **TODO** |
| **Physics-Informed** | 🔴 | 0/2 | 0% |
| MLP_PHY | ❌ | - | **TODO** |
| ATTNMPMH_PHY | ❌ | - | **TODO** |
| **Uncertainty** | 🔴 | 0/1 | 0% |
| EVDMLP | ❌ | - | TODO (low priority) |
| **TOTAL** | 🟡 | **6/13** | **46%** |

### Training Schemes Completeness
| Scheme | Status | Priority |
|--------|--------|----------|
| Uniform | ✅ | Done (2025-11-23) |
| **PER** | ✅ | **Done (2025-11-27)** |
| **GRAD** | ✅ | **Done (2025-11-27)** |
| Co-teaching | ❌ | **HIGH - Required for paper** |
| Seq2Seq | ❌ | **HIGH - Required for paper** |
| RNN_Seq2Seq | ❌ | **HIGH - Required for paper** |
| Continuous_Seq2Seq | ❌ | **HIGH - Required for paper** |
| **TOTAL** | 🟡 | **3/7 (43%)** |

### Test Coverage
| Test Suite | Status | Count |
|------------|--------|-------|
| Config Unit | ✅ | 14/14 |
| Models Unit | ✅ | 43/43 |
| Trainer Unit | ✅ | 16/16 |
| **PER Unit** | ✅ | **17/17** |
| **PER Trainer** | ✅ | **8/8** |
| **GRAD Trainer** | ✅ | **8/8** |
| Utils | ✅ | 0/0 |
| **TOTAL UNIT** | ✅ | **106/106 (100%)** |
| Data Sources | ✅ | 39/39 |
| Dynamics Data | ✅ | 3/3 |
| Multivariate | ✅ | 4/4 |
| Integration | ✅ | 10/10 |
| Database | ✅ | 8/8 |
| Convergence | ✅ | 5/5 |
| GPU | ✅ | 5/5 |
| **GRAND TOTAL** | ✅ | **180+/180+ (100%)** |

---

## Timeline Estimates

### Week 1 (Can Start Immediately)
- ✅ Benchmark 5 current models (1 day)
- ✅ Inspect RSS boat data (1 day)
- 🔧 Implement RNN (2 days)
- 🔧 Start CNN-LSTM (1 day)

**Deliverable**: Baseline benchmark + data requirements + 6/13 architectures

---

### Week 2
- 🔧 Complete CNN-LSTM (1 day)
- 🔧 Implement ATTNMP (2 days)
- 🔧 Start ATTNMPMH (2 days)

**Deliverable**: 8/13 architectures (62%)

---

### Week 3
- 🔧 Complete ATTNMPMH (1 day)
- 🔧 Implement MLP_PHY (3 days)
- 🔧 Start ATTNMPMH_PHY (1 day)

**Deliverable**: 10/13 architectures (77%)

---

### Week 4
- 🔧 Complete ATTNMPMH_PHY (2 days)
- 🔧 Implement PER (2 days)
- 🔧 Start GRAD (1 day)

**Deliverable**: 11/13 architectures + 2/7 training schemes

---

### Week 5
- 🔧 Complete GRAD (1-2 days)
- 🔧 Implement Co-teaching (2-3 days)

**Deliverable**: 4/7 training schemes (57%)

---

### Week 6
- 🔧 Implement Seq2Seq variants (4-5 days)

**Deliverable**: 6/7 training schemes (86%)

---

### Week 7
- 🔧 Implement Continuous RNN (3-4 days)
- 🧪 Integration testing (1 day)

**Deliverable**: 7/7 training schemes (100%)

---

### Week 8 (FINAL VALIDATION)
- 🎓 **Reproduce RSS boat paper results** (3-5 days)
- 📊 Compare TF1 vs TF2
- 📄 Document findings

**Deliverable**: Paper reproduction validation ✅

---

## Risk Assessment

### High Risk Items
- **Seq2Seq training schemes**: Require significant architectural changes
- **Physics-informed models**: State-space integration complex
- **Continuous RNN**: Stateful behavior may differ TF1→TF2
- **Paper hyperparameters**: May need original code inspection

### Medium Risk Items
- **Multi-head attention**: Implementation complexity
- **RSS boat data format**: May differ from expected structure
- **Co-teaching**: Dual model coordination

### Low Risk Items
- **RNN, CNN-LSTM**: Straightforward implementations
- **Benchmarking**: Current infrastructure sufficient
- **PER, GRAD**: Well-documented algorithms

---

## Known Issues

### Docker Argument Parsing (RESOLVED ✅)
**Issue**: `docker compose exec -T` causes parsing errors with multi-value arguments
**Solution**: Remove `-T` flag:
```bash
# ❌ WRONG
docker compose exec -T tsforecastertraining python3 train.py --hidden-units 64 32

# ✅ CORRECT
docker compose exec tsforecastertraining python3 train.py --hidden-units 64 32
```

See `KNOWN_ISSUES.md` for details.

---

## Quick Reference

### Data Locations
- **PostgreSQL**: 14 crypto products (BTC/ETH/LTC × 5m/1h/1d)
- **RSS Paper Data**: `/home/nol/Data/bibliothèque/These_Home/Workspace/rss_boat_paper/rss-kingfisher-drone/data`
- **Original Toolbox**: `/home/nol/Workspace/Deep-Model-Identification-Toolbox`
- **Database Package**: `/home/nol/Workspace/timeseriesdb`

### Running Training
```bash
# Financial data (single output)
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --target-column close \
  --epochs 50

# Dynamics data (multivariate - predict all by default)
docker compose exec tsforecastertraining python3 train.py \
  --source-type hdf5 \
  --data-dir /data \
  --product drone_data \
  --model Attention \
  --epochs 50

# Dynamics data (select specific outputs)
docker compose exec tsforecastertraining python3 train.py \
  --source-type csv \
  --data-dir /data \
  --product drone_dynamics \
  --model LSTM \
  --target-columns vel_x vel_y vel_z \
  --epochs 50
```

### Running Tests
```bash
# All tests
docker compose exec tsforecastertraining python3 -m pytest tests/ -v

# Specific test suite
docker compose exec tsforecastertraining python3 tests/test_multivariate.py
docker compose exec tsforecastertraining python3 tests/test_dynamics_data.py
```

---

## Summary

**Current State**:
- Strong foundation with 5 models, multivariate prediction, comprehensive data layer
- 95+ tests passing (100% pass rate)
- Infrastructure complete (PostgreSQL, Docker, GPU, data abstraction)
- Domain-agnostic design validated (finance, dynamics, robotics)

**TODO Summary**:
- **Items 1-2**: Immediate (benchmark + data inspection) - Can start now ✅
- **Items 3-7**: Core architectures - Required for paper
- **Items 8-12**: Training schemes - Required for paper
- **Item 13**: Paper reproduction - BLOCKED until above complete
- **Items 14-22**: Enhancement features - Lower priority

**Total Items**: 22 tasks
- **High Priority**: 13 items (paper requirements)
- **Medium Priority**: 5 items (infrastructure/utilities)
- **Low Priority**: 4 items (optimizations/variants)

**Goals**:
- **Immediate**: Benchmark + data inspection (can start now)
- **Main**: Complete all 13 architectures + 7 training schemes
- **Final**: Reproduce RSS boat paper results within 5%

**Estimated Timeline**:
- **Core features**: 7-8 weeks to paper reproduction
- **Full toolbox**: 10-12 weeks including all enhancements

**Next Steps**:
1. Run benchmark on current 5 models (1 day)
2. Inspect RSS boat data structure (1 day)
3. Implement RNN → CNN-LSTM → Multi-head Attention (1 week)
