  Step-by-Step Implementation Plan

  PHASE 0: Foundation & Setup (Week 1-2)

  Milestone 0.1: Project Infrastructure

  1. Create .env.example template with all required variables
  2. Update requirements.txt with all dependencies:
    - tensorflow>=2.15.0
    - sqlalchemy>=2.0
    - psycopg>=3.2
    - python-dotenv
    - pandas, numpy, matplotlib
    - pytest (for testing)
  3. Create directory structure:
  /database     # DBManager and migrations
  /model        # Model architectures
  /training     # Training loops and schemes
  /data         # Data utilities (WindowGenerator, etc.)
  /tests        # Test suite
  /configs      # YAML configs for experiments
  /logs         # Training logs
  /checkpoints  # Model checkpoints
  /results      # Plots and results
  4. Update docker-compose.yaml to include PostgreSQL service
  5. Create .gitignore (credentials, checkpoints, logs, data)

  Deliverable: Clean project structure with Docker + PostgreSQL working

  ---
  PHASE 1: Database Integration (Week 2-3)

  Milestone 1.1: DBManager Implementation

  1. Copy /home/nol/Workspace/pytrading/database/postremanager.py as starting point
  2. Adapt for time-series forecasting data (keep OHLCV schema initially)
  3. Implement core methods:
    - connect() - SQLAlchemy engine setup
    - select() - Query data returning pandas DataFrame
    - insert() - Bulk insert with conflict handling
    - getTimeWindow() - Get data range
    - get_data_gaps() - Detect missing data
    - Context manager support
  4. Add logging throughout

  Test: Create tests/test_database_integration.py
  - Test connection
  - Test data insertion
  - Test data retrieval
  - Test gap detection

  Milestone 1.2: Data Loading Pipeline

  1. Migrate existing data from HDF5 to PostgreSQL:
    - Script to load /data/LTC_EUR.h5 into ltc_eur tables
    - Support multiple granularities if needed
  2. Create data/data_loader.py:
    - Load data from PostgreSQL
    - Return pandas DataFrame
    - Handle missing data/gaps
  3. Integrate with existing WindowGenerator

  Test: Verify data integrity (HDF5 vs PostgreSQL results match)

  Deliverable: PostgreSQL database with cryptocurrency data, working data loader

  ---
  PHASE 2: Core TF2 Architecture (Week 3-5)

  Milestone 2.1: Settings & Configuration

  1. Port training/settings.py from original toolbox
  2. Convert to use .env + argparse
  3. Key parameters:
    - Data settings (sequence_length, forecast_horizon, features)
    - Training (batch_size, learning_rate, epochs, optimizer)
    - Model architecture string
    - Checkpoint/logging paths
  4. Fix indentation issues from original

  Test: Verify all arguments parse correctly

  Milestone 2.2: Basic Model Architecture (MLP)

  1. Create model/models.py with base class:
  class BaseForecaster(tf.keras.Model):
      def __init__(self, config):
          super().__init__()
          self.logger = logging.getLogger(self.__class__.__name__)

      def call(self, inputs, training=False):
          raise NotImplementedError
  2. Implement simple MLP as first model:
  class MLP(BaseForecaster):
      def __init__(self, config):
          super().__init__(config)
          self.dense_layers = [...]

      def call(self, inputs, training=False):
          x = inputs
          for layer in self.dense_layers:
              x = layer(x, training=training)
          return x
  3. Adapt existing WindowGenerator to work with new pipeline

  Test: tests/test_model_training_unit.py
  - Test MLP initialization
  - Test forward pass
  - Test output shapes

  Milestone 2.3: Training Loop (Uniform Sampling)

  1. Create training/trainer.py with basic training loop:
  class Trainer:
      def __init__(self, model, config):
          self.model = model
          self.optimizer = tf.keras.optimizers.Adam(config.learning_rate)
          self.loss_fn = tf.keras.losses.MeanSquaredError()
          self.logger = logging.getLogger(self.__class__.__name__)

      @tf.function
      def train_step(self, x, y):
          with tf.GradientTape() as tape:
              predictions = self.model(x, training=True)
              loss = self.loss_fn(y, predictions)
          gradients = tape.gradient(loss, self.model.trainable_variables)
          self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
          return loss

      def train(self, train_dataset, val_dataset, epochs):
          # Training loop with logging
  2. Implement checkpointing:
  checkpoint = tf.train.Checkpoint(optimizer=optimizer, model=model)
  manager = tf.train.CheckpointManager(checkpoint, directory, max_to_keep=3)
  3. Add TensorBoard integration (tf.summary v2):
  writer = tf.summary.create_file_writer(log_dir)
  with writer.as_default():
      tf.summary.scalar('loss', loss, step=step)

  Test: End-to-end training test with MLP on small dataset

  Deliverable: Working TF2 training pipeline with MLP model

  ---
  PHASE 3: Model Migration (Week 5-9)

  Milestone 3.1: Feed-Forward Models

  Port models in order of complexity:

  1. CNN (Week 5)
    - tf.keras.layers.Conv1D + Dense
    - Test on cryptocurrency data
  2. MLP_PHY (Week 6)
    - Physics-informed architecture
    - Separate linear (A, B matrices) + nonlinear components
    - Dual loss function
    - More complex but important for system identification

  Test each model: Unit tests + integration tests

  Milestone 3.2: Recurrent Models (Week 6-7)

  1. LSTM (simpler, start here)
    - tf.keras.layers.LSTM
    - Return sequences for multi-step
    - Stateful vs stateless
  2. GRU (similar to LSTM)
  3. RNN (basic)

  Critical: Test hidden state management, sequence handling

  Milestone 3.3: Attention Models (Week 8-9)

  1. ATTNSP - Single-head attention (sequence-to-point)
    - Implement scaled dot-product attention
    - Positional encoding
    - Test causal masking
  2. ATTNMP - Sequence-to-sequence variant
  3. ATTNMPMH - Multi-head attention
    - Separate state/command embeddings
    - More complex but powerful

  Defer: ATTNMPMH_PHY, EVDMLP, MLP_CPLX to Phase 4

  Test: Attention weights visualization, multi-step prediction accuracy

  Deliverable: 8+ working model architectures in TF2

  ---
  PHASE 4: Advanced Training Schemes (Week 10-12)

  Milestone 4.1: Network Generator

  1. Port network_generator.py - string-based model parser
  2. Support syntax: LSTM_TANH_hs64_l2_d32
  3. Create model registry/factory pattern
  4. Test parsing and model instantiation

  Milestone 4.2: Prioritized Experience Replay (PER)

  1. Port samplers.py - PERSampler class
  2. Implement priority computation based on prediction error
  3. Weighted sampling with α/β parameters
  4. Integrate with training loop

  Test: Verify prioritization improves learning on noisy data

  Milestone 4.3: Gradient-Based Prioritization (GRAD)

  1. Port GRADSampler
  2. Superbatch sampling with gradient upper-bound
  3. Integration with training loop

  Test: Compare convergence vs uniform sampling

  Milestone 4.4: Continuous RNN Training

  1. Implement Training_Continuous_Seq2Seq
  2. Hidden state persistence across batches
  3. Continuity flags to avoid state resets
  4. Data augmentation via sequence rolling

  Test: Verify long-term dependencies learned better

  Deliverable: Multiple training schemes working with different models

  ---
  PHASE 5: Testing & Validation (Week 13-14)

  Milestone 5.1: Comprehensive Test Suite

  Create tests following pytrading pattern:

  1. Unit Tests (tests/test_*_unit.py):
    - Data loading
    - WindowGenerator
    - Each model architecture
    - Each training scheme
    - Loss functions
    - Learning rate schedules
    - 50+ test cases total
  2. Integration Tests (tests/test_*_integration.py):
    - End-to-end training
    - Multi-product testing
    - Multi-granularity data
    - 20+ test cases
  3. Validation Tests (tests/test_tf1_vs_tf2.py):
    - Numerical equivalence checks (if possible)
    - Same data → similar predictions
    - Performance benchmarks

  Milestone 5.2: Documentation & Examples

  1. Create tests/README.md (like pytrading)
  2. Add examples in examples/:
    - Basic training script
    - Grid search example
    - Custom model example
    - Inference/deployment example
  3. Update CLAUDE.md with learnings

  Deliverable: Production-ready codebase with 70+ tests

  ---
  PHASE 6: Advanced Features (Week 15-17)

  Milestone 6.1: Remaining Models

  1. EVDMLP - Evidential Deep Learning
    - DenseNormalGamma layer
    - NIG-NLL loss
    - Uncertainty quantification
  2. MLP_CPLX - Complex-valued networks
    - Custom layers for complex operations
  3. MLP_EN - Energy-based
  4. ATTNMPMH_PHY - Physics-informed attention

  Test: Each model with appropriate metrics

  Milestone 6.2: Co-Teaching

  1. Port Training_CoTeaching
  2. Dual model training for noisy labels
  3. Cross-teaching mechanism

  Test: Verify robustness to label noise

  Milestone 6.3: Grid Search Infrastructure

  1. Create scripts/run_grid_search.py
  2. YAML configuration support
  3. Parallel execution (multiprocessing or joblib)
  4. Result aggregation
  5. Visualization scripts

  Test: Run small grid search, verify results collection

  Deliverable: Complete toolbox matching original features

  ---
  PHASE 7: Benchmarking & Optimization (Week 18-20)

  Milestone 7.1: Performance Benchmarking

  1. Compare training speed (TF1 vs TF2)
  2. Memory usage profiling
  3. GPU utilization
  4. Inference speed

  Milestone 7.2: Model Comparison Studies

  1. Run systematic benchmarks across:
    - All model architectures
    - Multiple datasets (BTC, ETH, LTC, etc.)
    - Different granularities
    - Various training schemes
  2. Generate comparison plots/tables
  3. Document best practices

  Milestone 7.3: Optimization

  1. Mixed precision training (if beneficial)
  2. XLA compilation with tf.function(jit_compile=True)
  3. Data pipeline optimization (prefetch, cache)
  4. Batch size tuning

  Deliverable: Benchmark report, optimized pipeline

  ---
  PHASE 8: Documentation & Paper (Week 21-22)

  Milestone 8.1: User Documentation

  1. Comprehensive README.md
  2. API documentation (docstrings)
  3. Tutorial notebooks
  4. Architecture diagrams

  Milestone 8.2: Research Output

  1. Technical report on migration
  2. Benchmark paper comparing architectures
  3. Open-source release preparation

  Deliverable: Publication-ready toolbox

  ---
  Prioritization & Risk Management

  Must-Have (MVP - Phases 0-3):

  - Database integration
  - Basic models (MLP, CNN, LSTM)
  - Uniform training
  - Testing framework
  - Timeline: 9 weeks

  Should-Have (Phases 4-5):

  - Advanced training schemes
  - More model architectures
  - Comprehensive tests
  - Timeline: +5 weeks (14 weeks total)

  Nice-to-Have (Phases 6-8):

  - Exotic models (evidential, complex-valued)
  - Grid search infrastructure
  - Benchmarking studies
  - Timeline: +8 weeks (22 weeks total)

  Risk Mitigation:

  1. Start with simple models - Validate TF2 pipeline early
  2. Test continuously - Catch issues early
  3. Keep TF1 reference - For validation
  4. Iterate - Don't try to port everything at once
  5. Document as you go - Update CLAUDE.md

  Key Decision Points:

  - Week 5: After MLP+CNN working, decide if architecture is solid
  - Week 9: After LSTM+Attention working, evaluate before advanced training
  - Week 14: After PER+GRAD, decide on remaining features vs optimization

  ---
  Suggested First Sprint (Next 2 Weeks)

  Focus: Get something working end-to-end

  Week 1:

  - Day 1-2: Setup infrastructure (directories, Docker, .env)
  - Day 3-4: Implement DBManager, load data to PostgreSQL
  - Day 5: Write database integration tests

  Week 2:

  - Day 1-2: Port settings.py, create config system
  - Day 3-4: Implement MLP model + basic training loop
  - Day 5: End-to-end test (PostgreSQL → MLP → checkpoints)

  Success Criteria: Train MLP on cryptocurrency data from PostgreSQL, save checkpoint, see loss decreasing on
  TensorBoard

  Would you like me to start with any specific phase or milestone?

