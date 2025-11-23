# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Mission**: Complete rewrite of the Deep-Model-Identification-Toolbox (TensorFlow 1.x → TensorFlow 2.x) with modern infrastructure and expanded capabilities for comprehensive time-series forecasting benchmarks.

This is a **major undertaking** requiring iterative development and extensive testing. The goal is to create a TensorFlow 2 framework for comprehensive benchmarking of time-series prediction across architectures and training schemes from recent literature.

### Key Improvements Over Original

1. **TensorFlow 1.x → 2.x Migration**: Convert from session-based/placeholder pattern to eager execution and `tf.keras` API
2. **Database Integration**: Replace HDF5 files with PostgreSQL database from pytrading project
3. **Modern Infrastructure**: Adopt logging and testing patterns from pytrading
4. **Expanded Scope**: Support latest architectures and training schemes from recent literature

### Source Projects

- **Original**: `/home/nol/Workspace/Deep-Model-Identification-Toolbox` (TF1.x codebase to migrate)
- **Database/Infrastructure Reference**: `/home/nol/Workspace/pytrading` (PostgreSQL, logging, testing patterns)
- **Current**: `/home/nol/Workspace/Forcast` (active development)

## Original Deep-Model-Identification-Toolbox Architecture

### Core Philosophy
- **System Identification Toolbox** for dynamic system modeling and MPC applications
- **Command-line driven** with 35+ configurable parameters for grid searches
- **Production-quality** research codebase with sophisticated training schemes

### Supported Models (13 Architectures)

**Feed-Forward (Sequence-to-Point):**
1. **MLP** - Multi-Layer Perceptron
2. **MLP_PHY** - Physics-informed MLP with linear state-space + nonlinear residual: `X_{t+1} = A*X_t + B*U_t + F(X,U)`
3. **MLP_EN** - Energy-based MLP
4. **MLP_CPLX** - Complex-valued MLP
5. **EVDMLP** - Evidential Deep Learning MLP (uncertainty quantification)
6. **CNN** - 1D Convolutional Neural Network

**Recurrent (Sequence-to-Sequence):**
7. **RNN** - Basic Recurrent Neural Network
8. **LSTM** - Long Short-Term Memory
9. **GRU** - Gated Recurrent Unit

**Attention-Based:**
10. **ATTNSP** - Single-head attention (sequence-to-point)
11. **ATTNMP** - Single-head attention (sequence-to-sequence)
12. **ATTNMPMH** - Multi-head attention with separate state/command embeddings
13. **ATTNMPMH_PHY** - Multi-head attention with physics-inspired linear + nonlinear split

### Training Schemes (7 Methods)

1. **Training_Uniform** - Standard uniform sampling
2. **Training_PER** - Prioritized Experience Replay (from DRL literature)
3. **Training_GRAD** - Gradient upper-bound prioritization
4. **Training_CoTeaching** - Co-teaching for noisy labels
5. **Training_Seq2Seq** - For attention models
6. **Training_RNN_Seq2Seq** - For RNNs with hidden state management
7. **Training_Continuous_Seq2Seq** - Maximizes temporal continuity for RNNs

### Advanced Features

- **Physics-Informed Networks**: Linear state-space model + neural residual
- **Continuous-Time RNN**: 2-step unrolling with hidden state persistence across batches
- **Attention Mechanisms**: Causal masking, positional encoding, multi-head with state/command separation
- **Evidential Deep Learning**: Normal-Inverse-Gamma for uncertainty quantification
- **Network Generator**: String-based model specification (e.g., `LSTM_TANH_hs64_l2_d32`)
- **Multiple Loss Functions**: MSE, RMSE, Gaussian NLL, Evidential Regression, weighted losses
- **Learning Rate Schedules**: 7 modes (exponential, polynomial, inverse time, natural exp, piecewise, gamma)
- **Grid Search Infrastructure**: Parallel execution support for hyperparameter optimization

### TensorFlow 1.x Patterns to Migrate

**Critical Migration Challenges:**
1. **Placeholders → Function Arguments**: All models built around `tf.placeholder()`
2. **Sessions → Eager Execution**: Replace all `sess.run()` calls
3. **RNN Unrolling**: Convert `tf.nn.static_rnn()` to `tf.keras.layers.RNN`
4. **Custom Training Loops**: Convert to `tf.GradientTape`
5. **Checkpointing**: `tf.train.Saver` → `tf.train.Checkpoint`
6. **Optimizers**: `tf.train.*Optimizer` → `tf.keras.optimizers.*`
7. **Summary Writers**: Convert to `tf.summary` v2 API
8. **Mixed Layer APIs**: Consolidate to `tf.keras.layers`

## Database Integration from pytrading

### PostgreSQL Schema

**OHLCV Tables** (per product and granularity):
```sql
CREATE TABLE {product}_{granularity} (
    time TIMESTAMP PRIMARY KEY,
    low NUMERIC(8,2) NOT NULL,
    high NUMERIC(8,2) NOT NULL,
    open NUMERIC(8,2) NOT NULL,
    close NUMERIC(8,2) NOT NULL,
    volume NUMERIC(20,8) NOT NULL
)
```

**Example Tables**: `btc_eur_5m`, `btc_eur_1h`, `btc_eur_1d`, `ltc_eur_5m`, etc.

### DBManager Pattern

**Location**: Adapt from `/home/nol/Workspace/pytrading/database/postremanager.py`

**Key Features**:
- SQLAlchemy 2.0+ ORM with psycopg 3.2+ driver
- Connection pooling (QueuePool: 5 connections, 10 overflow)
- Environment-based configuration (.env file + environment variables)
- Context manager support
- Methods: `connect()`, `select()`, `insert()`, `getTimeWindow()`, `get_data_gaps()`

**Configuration Priority**:
1. Environment variables (highest)
2. `.env` file (python-dotenv)
3. `database.ini` file (fallback)

**Environment Variables**:
```bash
POSTGRES_HOST=postgres  # or localhost
POSTGRES_PORT=5432
POSTGRES_DB=trader
POSTGRES_USER=trader
POSTGRES_PASSWORD=secure_password_min_32_chars
```

### Data Access Pattern

```python
from database.dbmanager import DBManager

# Context manager
with DBManager() as db:
    # Returns pandas DataFrame with datetime index
    df = db.select('btc_eur_5m', start_date, end_date)

    # Check data coverage
    first_time, last_time = db.getTimeWindow('btc_eur_5m')

    # Detect missing data
    gaps = db.get_data_gaps('btc_eur_5m', start, end, interval_seconds=300)

# Insert data (bulk upsert)
data = [(timestamp, low, high, open, close, volume), ...]
db.insert('btc_eur_5m', data)
```

## Logging Infrastructure from pytrading

### Standard Pattern

```python
import logging
from pathlib import Path
from datetime import datetime

# Module-level logger
logger = logging.getLogger(__name__)

# Class-level logger
class MyModel:
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initializing {self.__class__.__name__}")

# Application setup
logs_dir = Path('logs')
logs_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(
            logs_dir / f'forcast_{datetime.now():%Y%m%d_%H%M%S}.log'
        ),
        logging.StreamHandler(sys.stdout)
    ]
)
```

**Log Levels**:
- `DEBUG` - Detailed diagnostic information
- `INFO` - General informational messages (default)
- `WARNING` - Non-critical issues
- `ERROR` - Failures

**Log Organization**:
- `/logs/` directory at project root
- Timestamped files: `forcast_YYYYMMDD_HHMMSS.log`
- Separate logs per training run

## Testing Framework from pytrading

### Structure

```
/tests/
├── README.md                          # Comprehensive testing guide
├── test_data_loading_unit.py         # Unit tests for data pipeline
├── test_model_training_unit.py       # Unit tests for models
├── test_forecasting_integration.py   # End-to-end integration tests
└── test_database_integration.py      # Database tests
```

### Pattern

```python
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from database.dbmanager import DBManager
from model.forecaster import Forecaster

class TestDataLoading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Setup: Verify database connection and test data."""
        cls.db = DBManager()
        cls.available_tables = cls.db.get_table_names()

        if 'btc_eur_5m' not in cls.available_tables:
            raise RuntimeError("Test data not available")

    def test_load_training_data(self):
        """Test loading training data from database."""
        data = self.db.select('btc_eur_5m', start, end)
        self.assertIsNotNone(data)
        self.assertGreater(len(data), 0)

    def test_data_normalization(self):
        """Test data normalization."""
        pass

if __name__ == '__main__':
    unittest.main()
```

**Running Tests**:
```bash
# All tests
python3 tests/test_data_loading_unit.py

# With pytest
pytest tests/ -v
pytest tests/test_model_training_unit.py::TestLSTM -v

# Specific test
python3 -m unittest tests.test_forecasting_integration.TestEndToEnd.test_single_step_prediction
```

## Docker-Based Development

### Current Configuration

```yaml
# docker-compose.yaml
version: "3.6"
services:
    postgres:
        image: postgres:latest
        volumes:
            - ./postgres-data:/var/lib/postgresql/data
        ports:
            - "5432:5432"
        environment:
            POSTGRES_USER: ${POSTGRES_USER}
            POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
            POSTGRES_DB: ${POSTGRES_DB}
        env_file:
            - .env

    forcasttraining:
        build:
            context: .
            dockerfile: docker/Dockerfile
        deploy:
            resources:
                reservations:
                    devices:
                    - driver: "nvidia"
                      device_ids: ["0"]
                      capabilities: [gpu]
        depends_on:
            - postgres
        environment:
            POSTGRES_HOST: postgres
        volumes:
            - ./logs:/log
            - ./data:/data
            - ./checkpoints:/model
            - ./results:/result
        command: python3 model/train_and_test.py
```

**Running**:
```bash
# Start all services
docker-compose up

# Build and run training
docker-compose up --build forcasttraining

# Start only database
docker-compose up -d postgres
```

## Current Project Status

### Implemented (TensorFlow Tutorial Code)

**Files**:
- `model/data_utils.py` - WindowGenerator class, data splitting
- `model/model.py` - Baseline, ResidualWrapper, FeedBack models
- `model/train_and_test.py` - Training script with multiple model tests
- `tf_tutorials/time_series_forcast.py` - Complete TensorFlow tutorial
- `test/data_import.py` - Basic data loading and FFT analysis

**Current Data Format**: HDF5 files (to be replaced with PostgreSQL)

### To Be Implemented (Migration Priorities)

**Phase 1 - Infrastructure**:
1. PostgreSQL database integration (adopt DBManager from pytrading)
2. Logging framework (adopt from pytrading)
3. Testing framework (adopt from pytrading)
4. Configuration management (.env, argparse)
5. Update Docker Compose with postgres service

**Phase 2 - Core Architecture**:
1. Convert placeholder-based models to `tf.keras.Model` classes
2. Data pipeline: PostgreSQL → pandas → WindowGenerator → tf.data.Dataset
3. Training loop with `tf.GradientTape`
4. Model checkpointing with `tf.train.Checkpoint`
5. TensorBoard integration (tf.summary v2 API)

**Phase 3 - Model Migration** (in order of complexity):
1. MLP variants (simplest)
2. CNN (straightforward)
3. RNN/LSTM/GRU (complex state management)
4. Attention models (moderate complexity)
5. Physics-informed models (dual optimization)
6. Evidential DL models (custom layers)

**Phase 4 - Advanced Training**:
1. Uniform sampling baseline
2. PER (Prioritized Experience Replay)
3. GRAD (Gradient-based prioritization)
4. Continuous RNN with state persistence
5. Co-teaching (dual model training)

**Phase 5 - Validation & Benchmarking**:
1. Numerical equivalence testing (TF1 vs TF2)
2. Multi-step prediction validation
3. Grid search infrastructure
4. Performance benchmarking
5. Documentation and examples

## Common Development Tasks

### Setting Up Development Environment

```bash
# 1. Clone and enter directory
cd /home/nol/Workspace/Forcast

# 2. Create .env file (copy from .env.example)
cp .env.example .env
# Edit .env with secure credentials

# 3. Start PostgreSQL
docker-compose up -d postgres

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download test data (from pytrading)
cd ../pytrading/database
python yfinance_data_dl.py -p BTC-EUR -s 2020-01-01 --multi

# 6. Run tests
cd ../../Forcast
python3 tests/test_database_integration.py
```

### Adding a New Model

1. Create model class in `model/models.py` as `tf.keras.Model`
2. Add to model registry/generator
3. Create unit tests in `tests/test_model_training_unit.py`
4. Add training function in `model/train_and_test.py`
5. Document in model architecture section

### Running Training

```bash
# Local development
python3 model/train_and_test.py --model LSTM --data btc_eur_5m --epochs 20

# With Docker (GPU)
docker-compose up forcasttraining

# Grid search
python3 scripts/run_grid_search.py --config configs/lstm_grid.yaml
```

## Key Design Principles

1. **Iterative Development**: This is a large migration - implement incrementally with tests
2. **Backward Compatibility**: Keep TF1 reference implementations during migration
3. **Type Safety**: Use type hints and SQLAlchemy ORM (no raw SQL)
4. **Reproducibility**: Docker, environment configs, random seeds
5. **Testing First**: Write tests before migrating each component
6. **Documentation**: Update CLAUDE.md as architecture evolves

## Known Issues & TODOs

### Current Issues
- Shape mismatches in `train_and_test.py` (lines 200-201, 236-237)
- `training/settings.py` has indentation issues (lines 99-110)
- StandardScaler params not saved in `training/reader.py:93`
- HDF5 data hardcoded to `/data/LTC_EUR.h5`

### Migration TODOs
- [ ] Implement DBManager adapted from pytrading
- [ ] Replace HDF5 readers with PostgreSQL queries
- [ ] Convert all models to `tf.keras.Model` classes
- [ ] Implement custom training loops with `tf.GradientTape`
- [ ] Port network generator string parser
- [ ] Port all 7 training schemes
- [ ] Port all 13 model architectures
- [ ] Create comprehensive test suite (100+ tests)
- [ ] Set up TensorBoard logging
- [ ] Implement grid search infrastructure
- [ ] Write migration validation tests (TF1 vs TF2 numerical equivalence)

## References

- **Original Toolbox**: `/home/nol/Workspace/Deep-Model-Identification-Toolbox`
- **Database/Testing Reference**: `/home/nol/Workspace/pytrading`
- **TensorFlow 2 Time Series Tutorial**: https://www.tensorflow.org/tutorials/structured_data/time_series
- **SQLAlchemy 2.0 Docs**: https://docs.sqlalchemy.org/en/20/
