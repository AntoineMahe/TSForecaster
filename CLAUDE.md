# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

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
Uniform, PER (prioritized replay), GRAD (gradient-based), CoTeaching, Seq2Seq, RNN_Seq2Seq, Continuous_Seq2Seq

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

```yaml
services:
    postgres:
        image: postgres:latest
        volumes: [./postgres-data:/var/lib/postgresql/data]
        environment: {POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB}

    forcasttraining:
        build: {context: ., dockerfile: docker/Dockerfile}
        depends_on: [postgres]
        environment: {POSTGRES_HOST: postgres}
        volumes: [./logs:/log, ./checkpoints:/model, ./results:/result]
        deploy:
            resources:
                reservations:
                    devices: [{driver: nvidia, device_ids: ["0"], capabilities: [gpu]}]
```

## Migration Phases

**Phase 1 - Infrastructure**: ✅ timeseriesdb integration, logging, testing framework, `.env` config, Docker Compose
**Phase 2 - Core**: `tf.keras.Model` classes, data pipeline (PostgreSQL→pandas→WindowGenerator→tf.data), `tf.GradientTape`, checkpointing, TensorBoard v2
**Phase 3 - Models**: MLP → CNN → RNN/LSTM/GRU → Attention → Physics-informed → Evidential
**Phase 4 - Training**: Uniform → PER → GRAD → Continuous RNN → Co-teaching
**Phase 5 - Validation**: TF1 vs TF2 equivalence, multi-step prediction, grid search, benchmarks

## Current Status

**Implemented**:
- ✅ Database integration via timeseriesdb package
- ✅ Testing framework with database integration tests
- Tutorial code in `model/` (WindowGenerator, Baseline/ResidualWrapper/FeedBack, train_and_test.py)

**Data**: Currently HDF5 (`/data/LTC_EUR.h5`) → migrate to PostgreSQL via timeseriesdb

## Key Commands

```bash
# Setup
pip install -r requirements.txt  # Includes timeseriesdb package
cd ../timeseriesdb && docker-compose up -d postgres
# Data already available from timeseriesdb (shared with pytrading)

# Test database connection
python3 tests/test_database_integration.py
pytest tests/ -v

# Run training (when implemented)
python3 model/train_and_test.py --model LSTM --data btc_eur_5m --epochs 20
docker-compose up forcasttraining
```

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
