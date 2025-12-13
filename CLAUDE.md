# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Workflow - CRITICAL

**DOCKER WORKFLOW**: Start services once, execute commands as needed.

### Step 1: Start Services (Once per session)
```bash
# Start PostgreSQL (from timeseriesdb)
cd ../timeseriesdb && docker compose up -d postgres

# Start TSForecaster services
cd /home/nol/Workspace/TSForecaster
docker compose up -d  # Services stay running
```

### Step 2: Run Commands (via exec)
```bash
# Run tests (services already up)
docker compose exec tsforecastertraining python3 tests/test_models_unit.py         # CPU tests (37 tests)
docker compose exec tsforecastertraining python3 tests/test_models_gpu.py          # GPU tests (9 tests)
docker compose exec tsforecastertraining python3 tests/test_database_integration.py # DB tests
docker compose exec tsforecastertraining python3 tests/test_pipeline_integration.py # Full pipeline

# Train models
docker compose exec tsforecastertraining python3 train.py --model CNN --product btc_eur_5m

# Interactive shell
docker compose exec tsforecastertraining bash
```

### Why This Way?
- **Faster**: No container startup overhead each time
- **Efficient**: Services stay warm, imports cached
- **Better flow**: Like working with a running development server

### Stop Services
```bash
docker compose down  # When done for the day
```

## Project Mission

**TensorFlow 1.x → 2.x migration** of Deep-Model-Identification-Toolbox with PostgreSQL database and modern infrastructure. Goal: Comprehensive time-series forecasting benchmark framework supporting 13+ architectures and 7+ training schemes from literature.

**Source Projects:**
- Original TF1 codebase: `/home/nol/Workspace/Deep-Model-Identification-Toolbox`
- Shared database package: `/home/nol/Workspace/timeseriesdb` (PostgreSQL time series manager)

**Status**: Early stage - iterative development required with extensive testing.

## Original Toolbox Architecture

### Models (13 types)
**Feed-forward**: MLP, MLP_PHY (physics-informed), MLP_EN, MLP_CPLX, EVDMLP (uncertainty), CNN
**Recurrent**: RNN, LSTM, GRU
**Attention**: ATTNSP, ATTNMP, ATTNMPMH, ATTNMPMH_PHY

### Training Schemes (7 types)
- **Uniform** ✅ (implemented)
- **PER** (Prioritized Experience Replay) ✅ (implemented)
- **GRAD** (Gradient-Based Sampling) ✅ (implemented)
- CoTeaching
- Seq2Seq
- RNN_Seq2Seq
- Continuous_Seq2Seq

### Key Features
- String-based model generator: `LSTM_TANH_hs64_l2_d32` → 2-layer LSTM, 64 hidden units
- Physics-informed: Linear state-space + neural residual `X_{t+1} = A*X_t + B*U_t + F(X,U)`
- Continuous RNN: Hidden state persistence across batches
- Evidential DL: Normal-Inverse-Gamma for uncertainty
- 7 learning rate schedules, multiple loss functions, grid search support

### TF1→TF2 Migration Challenges
1. Placeholders → function arguments / `tf.keras` layers
2. `sess.run()` → eager execution / `tf.function`
3. `tf.nn.static_rnn()` → `tf.keras.layers.RNN`
4. Custom loops → `tf.GradientTape`
5. `tf.train.Saver` → `tf.train.Checkpoint`
6. Optimizers: `tf.train.*` → `tf.keras.optimizers.*`
7. Summary API v1 → v2

## Database (timeseriesdb package)

**Package**: `/home/nol/Workspace/timeseriesdb` - Shared PostgreSQL time series database manager

### Installation
```bash
pip install -e ../timeseriesdb
```

### Schema
```sql
CREATE TABLE {product}_{granularity} (
    time TIMESTAMP PRIMARY KEY,
    low NUMERIC(8,2), high NUMERIC(8,2),
    open NUMERIC(8,2), close NUMERIC(8,2),
    volume NUMERIC(20,8)
)
```

### Usage
```python
from database.dbmanager import DBManager, get_training_data, get_available_products

# Basic usage
with DBManager() as db:
    df = db.select('btc_eur_5m', start, end)  # Returns pandas DataFrame
    gaps = db.get_data_gaps('btc_eur_5m', start, end, 300)

# TSForecaster-specific helpers
with DBManager() as db:
    # Get train/val/test split (chronological)
    train_df, val_df, test_df = get_training_data(
        db, 'btc_eur_5m', start, end,
        train_ratio=0.7, val_ratio=0.2, test_ratio=0.1
    )

    # List available products
    products = get_available_products(db)
    # Returns: {'btc_eur': ['5m', '1h', '1d'], ...}
```

### Configuration
- SQLAlchemy 2.0 + psycopg 3.2
- Connection pooling (5 + 10 overflow)
- Env config: `.env` → `POSTGRES_HOST/PORT/DB/USER/PASSWORD`
- Shared database with pytrading project

## Logging (from pytrading)

```python
import logging
logger = logging.getLogger(__name__)  # Module-level
self.logger = logging.getLogger(self.__class__.__name__)  # Class-level

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/tsforecaster_{datetime.now():%Y%m%d_%H%M%S}.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
```

## Testing (from pytrading)

```python
import unittest
sys.path.insert(0, str(Path(__file__).parent.parent))

class TestDataLoading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = DBManager()
        if 'btc_eur_5m' not in cls.db.get_table_names():
            raise RuntimeError("Test data not available")
```

Run: `python3 tests/test_*.py` or `pytest tests/ -v`

## Docker Setup

**Status**: ✅ Fully operational (2025-11-23)

### Current Configuration

**Base Image**: `nvcr.io/nvidia/tensorflow:25.02-tf2-py3` (TensorFlow 2.x, Python 3.12.3, CUDA support)

**Architecture**: Single training container connecting to external timeseriesdb PostgreSQL database

```yaml
services:
    tsforecastertraining:
        build:
            context: ..  # Parent directory (contains both TSForecaster/ and timeseriesdb/)
            dockerfile: TSForecaster/docker/Dockerfile
        container_name: tsforecaster_training
        restart: "no"
        environment:
            POSTGRES_HOST: postgres  # References timeseriesdb_postgres container
            POSTGRES_PORT: 5432
            POSTGRES_DB: ${POSTGRES_DB:-tsforecaster}
            POSTGRES_USER: ${POSTGRES_USER:-tsforecaster_user}
            POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
        volumes:
            - ./:/app/TSForecaster  # Live code mounting for development
            - ./logs:/app/TSForecaster/logs
            - ./checkpoints:/app/TSForecaster/checkpoints
            - ./results:/app/TSForecaster/results
        networks:
            - timeseriesdb_network  # External network from timeseriesdb project
        deploy:
            resources:
                reservations:
                    devices:
                    - driver: "nvidia"
                      device_ids: ["0"]
                      capabilities: [gpu]

networks:
    timeseriesdb_network:
        external: true
        name: timeseriesdb_timeseriesdb_network
```

### Dockerfile Structure

```dockerfile
FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

WORKDIR /app

# 1. Install system dependencies (PostgreSQL client libraries)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# 2. Install psycopg[binary] standalone (includes libpq)
RUN pip install -U 'psycopg[binary]>=3.2.0'

# 3. Copy and install timeseriesdb package
COPY timeseriesdb /app/timeseriesdb
RUN pip install -e /app/timeseriesdb

# 4. Copy Forcast project and install requirements
COPY TSForecaster /app/TSForecaster
WORKDIR /app/TSForecaster
RUN pip install -U tensorflow>=2.15.0 keras>=3.0.0 \
    python-dotenv>=1.0.0 \
    numpy>=1.24.0 pandas>=2.0.0 scikit-learn>=1.3.0 \
    h5py>=3.10.0 tables>=3.9.0 \
    matplotlib>=3.7.0 seaborn>=0.13.0 \
    pytest>=7.4.0 pytest-cov>=4.1.0 \
    pyyaml>=6.0.0 tqdm>=4.66.0
```

**Critical Installation Order**:
1. System packages (`libpq-dev`) before Python packages
2. `psycopg[binary]` before timeseriesdb (provides standalone libpq)
3. timeseriesdb before TSForecaster requirements (dependency order)

### Prerequisites

1. **timeseriesdb PostgreSQL running**:
   ```bash
   cd ../timeseriesdb
   docker compose up -d postgres
   ```

2. **Environment variables** (`.env` in TSForecaster directory):
   ```bash
   POSTGRES_HOST=postgres  # Container name in timeseriesdb network
   POSTGRES_PORT=5432
   POSTGRES_DB=tsforecaster
   POSTGRES_USER=tsforecaster_user
   POSTGRES_PASSWORD=<your-password>
   ```

### Build and Run

```bash
# Build image (from TSForecaster directory)
docker compose build tsforecastertraining

# Test database connection
docker compose run --rm tsforecastertraining python3 test_docker_db.py

# Run integration tests
docker compose run --rm tsforecastertraining python3 tests/test_database_integration.py

# Start training (when implemented)
docker compose up tsforecastertraining
```

### Verified Capabilities

✅ **Database connectivity**: Connects to timeseriesdb_postgres via external network
✅ **Data access**: 14 cryptocurrency products available (BTC, ETH, LTC with 5m/1h/1d granularities)
✅ **Integration tests**: All 8 tests passing (connection, data retrieval, train/val/test split)
✅ **GPU support**: NVIDIA runtime with CUDA/cuDNN
✅ **Live development**: Code mounted as volume for iterative development

### Troubleshooting

**Problem**: `no pq wrapper available` error
**Solution**: Ensure `libpq-dev` installed and `psycopg[binary]` installed before timeseriesdb

**Problem**: `cannot import name 'TypeAliasType'` from typing_extensions
**Solution**: Use TensorFlow 25.02 (Python 3.12.3), not 23.03 (Python 3.8)

**Problem**: Cannot connect to database
**Solution**: Verify timeseriesdb postgres is running and network is created:
```bash
cd ../timeseriesdb && docker compose up -d postgres
docker network ls | grep timeseriesdb
```

## Migration Phases

**Phase 1 - Infrastructure**: ✅ timeseriesdb integration, logging, testing framework, `.env` config, Docker Compose
**Phase 2 - Core**: `tf.keras.Model` classes, data pipeline (PostgreSQL→pandas→WindowGenerator→tf.data), `tf.GradientTape`, checkpointing, TensorBoard v2
**Phase 3 - Models**: MLP → CNN → RNN/LSTM/GRU → Attention → Physics-informed → Evidential
**Phase 4 - Training**: Uniform ✅ → PER ✅ → GRAD → Continuous RNN → Co-teaching
**Phase 5 - Validation**: TF1 vs TF2 equivalence, multi-step prediction, grid search, benchmarks

## Current Status

**Implemented**:
- ✅ Database integration via timeseriesdb package
- ✅ Docker setup with NVIDIA TensorFlow 25.02 + GPU support
- ✅ Testing framework with 224 tests passing (99.5% pass rate)
- ✅ Database connectivity to external timeseriesdb PostgreSQL
- ✅ 10 models: MLP, CNN, MHCNN, RNN, LSTM, GRU, Attention, MultiHeadAttention, **Informer**, **TransformerDecoder**
- ✅ 3 training schemes: Uniform, PER (Prioritized Experience Replay), GRAD (Gradient-Based Sampling)
- ✅ K-Fold Cross-Validation (two-stage splitting, exhaustive evaluation support)
- ✅ Two-tier visualization system (Grafana real-time + comprehensive post-training analysis)
- ✅ Multivariate prediction (predict 1, some, or ALL features)
- ✅ CLI training with model/training scheme selection

**Data**: Available in PostgreSQL via timeseriesdb (14 products including BTC/ETH/LTC with 5m/1h/1d granularities)

## Quick Start Commands

### Setup
```bash
# 1. Start PostgreSQL
cd ../timeseriesdb && docker compose up -d postgres

# 2. Build TSForecaster image (one time)
cd /home/nol/Workspace/TSForecaster
docker compose build tsforecastertraining

# 3. Run all unit tests
docker compose exec tsforecastertraining python3 run_unit_tests.py
```

### Training

**Standard (Uniform) Training:**
```bash
# Basic training
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --epochs 50

# Multi-Head Attention
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model MHA \
  --epochs 100 \
  --hidden-units 64 32

# With hyperparameters
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --hidden-units 128 64 32 \
  --epochs 100 \
  --batch-size 32 \
  --learning-rate 0.001
```

**Available Models:**
- `MLP`: Multi-Layer Perceptron
- `CNN`: Convolutional Neural Network
- `MHCNN`: Multi-Head CNN (parallel conv layers)
- `RNN`: Recurrent Neural Network
- `LSTM`: Long Short-Term Memory
- `GRU`: Gated Recurrent Unit
- `Attention` (or `ATTN`, `ATTNSP`): Single-head attention
- `MultiHeadAttention` (or `MHA`, `MHATTN`): Multi-head attention (default: 4 heads)
- `Informer`: Encoder-decoder with ProbSparse attention for long-sequence forecasting
- `TransformerDecoder` (or `Decoder`, `TFMDECODER`): Decoder-only transformer (GPT-style for time series)

**PER (Prioritized Experience Replay) Training:**
```bash
# Basic PER training
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --epochs 50 \
  --training-scheme per \
  --per-alpha 0.6 \
  --per-beta 0.4

# PER with full config
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 100 \
  --training-scheme per \
  --per-alpha 0.6 \
  --per-beta 0.4 \
  --per-epsilon 1e-6 \
  --batch-size 32
```

**PER Parameters:**
- `--per-alpha`: Priority exponent (0=uniform, 1=full priority). Default: 0.6
- `--per-beta`: Importance sampling weight (anneals to 1.0). Default: 0.4
- `--per-epsilon`: Small constant to avoid zero priority. Default: 1e-6 (optional)

**GRAD (Gradient-Based Sampling) Training:**
```bash
# Basic GRAD training
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --epochs 50 \
  --training-scheme grad \
  --superbatch-size 256 \
  --batch-size 64

# GRAD with full config
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model CNN \
  --epochs 100 \
  --training-scheme grad \
  --superbatch-size 256 \
  --batch-size 64 \
  --learning-rate 0.001
```

**GRAD Parameters:**
- `--superbatch-size`: Large batch for gradient computation. Must be > batch-size. Typical: 4x batch size
- Algorithm: Sample superbatch → compute per-sample gradients → resample batch based on gradient magnitudes → apply importance weights

### K-Fold Cross-Validation

**K-Fold Cross-Validation Training:**

K-fold cross-validation provides robust model evaluation by training on multiple data splits. Following the Deep-Model-Identification-Toolbox implementation:

**Two-stage splitting strategy:**
1. Split entire dataset into k folds
2. Select test fold at index `test_idx`
3. Re-split remaining (k-1) folds and select validation fold at index `val_idx`
4. Remaining folds become training set

This maintains chronological ordering within each fold, critical for time-series data.

```bash
# Single fold configuration
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model MLP \
  --use-kfold \
  --n-folds 5 \
  --test-idx 4 \
  --val-idx 3 \
  --epochs 50

# Exhaustive k-fold CV (all fold combinations)
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model LSTM \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds \
  --epochs 100

# K-fold with PER training
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model CNN \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds \
  --training-scheme per \
  --per-alpha 0.6 \
  --per-beta 0.4 \
  --epochs 50

# K-fold with GRAD training
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model GRU \
  --use-kfold \
  --n-folds 5 \
  --test-idx 4 \
  --val-idx 3 \
  --training-scheme grad \
  --superbatch-size 256 \
  --batch-size 64 \
  --epochs 100
```

**K-Fold Parameters:**
- `--use-kfold`: Enable k-fold cross-validation (required)
- `--n-folds`: Number of folds (default: 5)
- `--test-idx`: Index of test fold, 0 to n_folds-1 (default: 4)
- `--val-idx`: Index of validation fold after test removal, 0 to n_folds-2 (default: 3)
- `--run-all-folds`: Run all k×(k-1) fold combinations for exhaustive evaluation

**Output:**
- Individual fold logs: `logs/{experiment_name}_fold{N}.log`
- Aggregated results: `results/{experiment_name}_kfold_results.json`
- Summary statistics: mean ± std for test/val loss and MAE across all folds

**Example Results Structure:**
```json
{
  "summary": {
    "n_folds": 5,
    "test_loss_mean": 0.0523,
    "test_loss_std": 0.0087,
    "test_mae_mean": 0.0342,
    "test_mae_std": 0.0051
  },
  "fold_results": [
    {
      "fold_number": 0,
      "test_idx": 4,
      "val_idx": 3,
      "test_loss": 0.0515,
      "test_mae": 0.0338,
      "val_loss": 0.0487,
      "val_mae": 0.0312
    },
    ...
  ]
}
```

## Visualization System

**Two-Tier Approach**: Real-time monitoring during training + comprehensive post-training prediction analysis.

### Tier 1: Real-Time Training Monitoring (Grafana + Prometheus)

Monitor training progress in real-time while models train.

```bash
# Start monitoring stack
docker compose up -d grafana prometheus pushgateway

# Access Grafana dashboard
open http://localhost:3000
# Default credentials: admin / admin
```

**Monitors**:
- Training/validation loss curves
- Learning rate schedules
- GPU/CPU usage and power consumption
- Training speed (samples/sec)
- System resource metrics

**Use case**: Watch training progress, detect overfitting early, monitor resource usage

### Tier 2: Post-Training Prediction Analysis (Automatic)

Comprehensive static plots and HTML reports generated **automatically** after training completes.

```bash
# Train any model - visualizations automatically generated
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 50

# Results saved to: results/{experiment_name}/
```

**Generated Files**:
```
results/LSTM_btc_eur_5m_20251213_143022/
├── single_step_predictions.png      # Ground truth vs predictions
├── error_analysis.png               # Error diagnostics (3 subplots per feature)
├── prediction_intervals.png         # Predictions with 95% confidence intervals
├── metrics.txt                      # Performance metrics (MAE, RMSE, R², MAPE)
└── LSTM_btc_eur_5m_20251213_143022_report.html  # Interactive HTML report
```

**For multi-step predictions** (horizon > 1):
```
results/LSTM_btc_eur_5m_20251213_143022/
├── multi_step_predictions.png       # 6 trajectory examples
├── horizon_performance.png          # MAE/RMSE vs forecast horizon
├── error_analysis.png               # Comprehensive error diagnostics
├── metrics.txt                      # Performance metrics
└── LSTM_btc_eur_5m_20251213_143022_report.html  # HTML report
```

### Visualization Features

**Single-Step Predictions**:
- Ground truth vs predicted overlay for each feature
- Per-feature MAE, RMSE, and correlation
- Automatic subsampling for large datasets (default: 1000 points)

**Multi-Step Trajectory Predictions**:
- Multiple forecast trajectory examples (default: 6)
- All features overlaid with distinct colors
- Per-example MAE displayed

**Error Analysis** (3-panel per feature):
1. **Error time series**: Residuals over time with shaded regions
2. **Error distribution**: Histogram with fitted normal distribution
3. **Scatter plot**: Actual vs Predicted with perfect prediction line and R²

**Horizon Performance**:
- MAE and RMSE degradation across forecast horizon steps
- Feature-wise comparison
- Identifies at which horizon step predictions degrade

**Prediction Intervals**:
- Empirical 95% confidence intervals (configurable)
- Based on residual percentiles
- Visualizes prediction uncertainty

**HTML Report**:
- Self-contained single file (all images base64-embedded)
- Professional styling with gradients and responsive design
- Experiment configuration summary
- All metrics in sortable tables
- All plots embedded
- **Open in browser for best experience!**

### Manual Visualization

```python
from visualization import analyze_predictions

vis_results = analyze_predictions(
    model=trained_model,
    test_dataset=test_dataset,
    experiment_name="my_experiment",
    output_dir="results/",
    feature_names=["close", "volume"],
    denormalize_fn=my_denorm_function,  # Optional
    save_html_report=True
)

print(f"HTML Report: {vis_results['html_report']}")
print(f"Metrics: {vis_results['metrics']}")
```

### Multivariate Prediction Visualization

For multivariate predictions (multiple target features), visualizations automatically handle:
- Feature-wise error analysis (separate panel per feature)
- Color-coded multi-feature trajectory plots
- Per-feature metrics (MAE, RMSE, R², MAPE)
- Feature comparison across forecast horizon

**Example** (predicting close + volume):
```bash
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --target-columns close volume \
  --epochs 50

# Generates:
#   - 2-panel error analysis (close + volume)
#   - Multi-feature trajectory plots (both overlaid)
#   - Per-feature metrics in HTML report
```

### K-Fold Cross-Validation Visualizations

K-fold training generates aggregated results across folds:

```bash
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model MLP \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds

# Generates:
#   results/{experiment_name}_kfold_results.json
#   - Summary statistics (mean ± std across folds)
#   - Per-fold metrics
#   - Best fold identification
```

### Customization

**Custom denormalization**:
```python
def denormalize_fn(data):
    # Your denormalization logic
    return data * std + mean

analyze_predictions(..., denormalize_fn=denormalize_fn)
```

**Custom confidence levels**:
```python
from visualization import plot_prediction_intervals

plot_prediction_intervals(
    actual, predicted,
    confidence=0.99,  # 99% CI instead of 95%
    save_path="results/ci_99.png"
)
```

**Selective plots**:
```python
from visualization import generate_report

generate_report(
    experiment_name="custom",
    actual=actual,
    predicted=predicted,
    output_dir="results/",
    feature_names=["close"],
    metadata={
        "model": "LSTM",
        "epochs": 100,
        "batch_size": 32
    }
)
```

### Visualization Tips

1. **Always denormalize** for interpretable scales
2. **Check error distributions** - should be ~normal for well-calibrated models
3. **Monitor horizon performance** - identifies where forecast difficulty begins
4. **Use HTML reports** for sharing with collaborators
5. **Confidence intervals** show prediction uncertainty
6. **Error scatter plots** reveal systematic biases (points off diagonal)

### Documentation

Detailed visualization documentation: `visualization/README.md`

## Design Principles

1. Iterative development with tests first
2. Keep TF1 reference during migration
3. Type hints + SQLAlchemy ORM (no raw SQL)
4. Docker + `.env` for reproducibility
5. Update this file as architecture evolves

## Known Issues

- Shape mismatches: `train_and_test.py:200-201, 236-237`
- Indentation: `training/settings.py:99-110`
- Hardcoded paths: `/data/LTC_EUR.h5`
- Missing StandardScaler save: `training/reader.py:93`

## References

- Original: `/home/nol/Workspace/Deep-Model-Identification-Toolbox`
- Database package: `/home/nol/Workspace/timeseriesdb` (shared PostgreSQL manager)
- TF2 tutorial: tensorflow.org/tutorials/structured_data/time_series
