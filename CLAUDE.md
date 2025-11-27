# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Workflow - CRITICAL

**DOCKER WORKFLOW**: Start services once, execute commands as needed.

### Step 1: Start Services (Once per session)
```bash
# Start PostgreSQL (from timeseriesdb)
cd ../timeseriesdb && docker compose up -d postgres

# Start Forcast services
cd /home/nol/Workspace/Forcast
docker compose up -d  # Services stay running
```

### Step 2: Run Commands (via exec)
```bash
# Run tests (services already up)
docker compose exec forcasttraining python3 tests/test_models_unit.py         # CPU tests (37 tests)
docker compose exec forcasttraining python3 tests/test_models_gpu.py          # GPU tests (9 tests)
docker compose exec forcasttraining python3 tests/test_database_integration.py # DB tests
docker compose exec forcasttraining python3 tests/test_pipeline_integration.py # Full pipeline

# Train models
docker compose exec forcasttraining python3 train.py --model CNN --product btc_eur_5m

# Interactive shell
docker compose exec forcasttraining bash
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

# Forcast-specific helpers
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
        logging.FileHandler(f'logs/forcast_{datetime.now():%Y%m%d_%H%M%S}.log'),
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
    forcasttraining:
        build:
            context: ..  # Parent directory (contains both Forcast/ and timeseriesdb/)
            dockerfile: Forcast/docker/Dockerfile
        container_name: forcast_training
        restart: "no"
        environment:
            POSTGRES_HOST: postgres  # References timeseriesdb_postgres container
            POSTGRES_PORT: 5432
            POSTGRES_DB: ${POSTGRES_DB:-forcast}
            POSTGRES_USER: ${POSTGRES_USER:-forcast_user}
            POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
        volumes:
            - ./:/app/Forcast  # Live code mounting for development
            - ./logs:/app/Forcast/logs
            - ./checkpoints:/app/Forcast/checkpoints
            - ./results:/app/Forcast/results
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
COPY Forcast /app/Forcast
WORKDIR /app/Forcast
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
3. timeseriesdb before Forcast requirements (dependency order)

### Prerequisites

1. **timeseriesdb PostgreSQL running**:
   ```bash
   cd ../timeseriesdb
   docker compose up -d postgres
   ```

2. **Environment variables** (`.env` in Forcast directory):
   ```bash
   POSTGRES_HOST=postgres  # Container name in timeseriesdb network
   POSTGRES_PORT=5432
   POSTGRES_DB=forcast
   POSTGRES_USER=forcast_user
   POSTGRES_PASSWORD=<your-password>
   ```

### Build and Run

```bash
# Build image (from Forcast directory)
docker compose build forcasttraining

# Test database connection
docker compose run --rm forcasttraining python3 test_docker_db.py

# Run integration tests
docker compose run --rm forcasttraining python3 tests/test_database_integration.py

# Start training (when implemented)
docker compose up forcasttraining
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
- ✅ Testing framework with 180+ tests passing (100% pass rate)
- ✅ Database connectivity to external timeseriesdb PostgreSQL
- ✅ 8 core models: MLP, CNN, MHCNN, RNN, LSTM, GRU, Attention, MultiHeadAttention
- ✅ 3 training schemes: Uniform, PER (Prioritized Experience Replay), GRAD (Gradient-Based Sampling)
- ✅ Multivariate prediction (predict 1, some, or ALL features)
- ✅ CLI training with model/training scheme selection

**Data**: Available in PostgreSQL via timeseriesdb (14 products including BTC/ETH/LTC with 5m/1h/1d granularities)

## Quick Start Commands

### Setup
```bash
# 1. Start PostgreSQL
cd ../timeseriesdb && docker compose up -d postgres

# 2. Build Forcast image (one time)
cd /home/nol/Workspace/Forcast
docker compose build forcasttraining

# 3. Run all unit tests
docker compose exec forcasttraining python3 run_unit_tests.py
```

### Training

**Standard (Uniform) Training:**
```bash
# Basic training
docker compose exec forcasttraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --epochs 50

# Multi-Head Attention
docker compose exec forcasttraining python3 train.py \
  --product btc_eur_5m \
  --model MHA \
  --epochs 100 \
  --hidden-units 64 32

# With hyperparameters
docker compose exec forcasttraining python3 train.py \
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

**PER (Prioritized Experience Replay) Training:**
```bash
# Basic PER training
docker compose exec forcasttraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --epochs 50 \
  --training-scheme per \
  --per-alpha 0.6 \
  --per-beta 0.4

# PER with full config
docker compose exec forcasttraining python3 train.py \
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
docker compose exec forcasttraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --epochs 50 \
  --training-scheme grad \
  --superbatch-size 256 \
  --batch-size 64

# GRAD with full config
docker compose exec forcasttraining python3 train.py \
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
