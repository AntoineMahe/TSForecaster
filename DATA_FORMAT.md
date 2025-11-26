# Data Format Specification

This document describes the expected data formats for all supported data sources in the Forcast framework.

## Overview

Forcast supports 4 data sources, each with specific format requirements:

1. **PostgreSQL** - Time-series database tables
2. **Synthetic** - Generated data (no format needed)
3. **CSV** - CSV files with time-series data
4. **HDF5** - HDF5 files with numpy arrays

All data sources must provide time-series data with consistent structure.

### Application Domains

Forcast is designed for **general time-series forecasting** and supports:

- **Financial markets**: OHLCV (Open-High-Low-Close-Volume) cryptocurrency/stock data
- **Dynamic systems**: State variables (positions, velocities) + control inputs (commands)
- **Robotics**: Joint positions, velocities, accelerations + motor commands
- **Custom domains**: Any multivariate time-series with arbitrary features

The examples below use financial data terminology, but the framework is **domain-agnostic**. Simply replace feature names with your domain-specific variables (e.g., `velocity_x`, `position_y`, `command_1`, etc.).

---

## Common Requirements

### Time Series Structure

All data sources must provide:

- **Temporal ordering**: Data sorted chronologically
- **Regular intervals**: Consistent time steps (e.g., 5min, 1h, 1d)
- **Numeric features**: All features must be numeric (float/int)
- **No gaps**: Missing data should be handled before ingestion

### Standard Feature Names

**Default (Financial)**: The default feature set for cryptocurrency/stock data is:

```python
['open', 'high', 'low', 'close', 'volume']
```

**Custom Features**: You can use **any** column names for your domain:

```python
# Example 1: Dynamic systems (7D velocity + commands)
config.data.features = [
    'vel_x', 'vel_y', 'vel_z',           # Linear velocities
    'vel_roll', 'vel_pitch', 'vel_yaw',  # Rotational velocities
    'vel_w',                              # Additional dimension
    'cmd_x', 'cmd_y', 'cmd_z',           # Control commands (optional)
    'cmd_roll', 'cmd_pitch', 'cmd_yaw', 'cmd_w'
]
config.data.target_column = 'vel_x'  # Predict x-velocity

# Example 2: Robotics (joint states)
config.data.features = [
    'joint1_pos', 'joint1_vel', 'joint1_torque',
    'joint2_pos', 'joint2_vel', 'joint2_torque'
]
config.data.target_column = 'joint1_pos'

# Example 3: Generic feature names
config.data.features = ['feature_0', 'feature_1', 'feature_2']
config.data.target_column = 'feature_0'
```

**Important**: Feature names are arbitrary - use whatever is meaningful for your domain!

---

## 1. PostgreSQL Format

### Table Schema

```sql
CREATE TABLE {product}_{granularity} (
    time TIMESTAMP PRIMARY KEY,
    low NUMERIC(8,2) NOT NULL,
    high NUMERIC(8,2) NOT NULL,
    open NUMERIC(8,2) NOT NULL,
    close NUMERIC(8,2) NOT NULL,
    volume NUMERIC(20,8) NOT NULL
);
```

### Column Requirements

| Column | Type | Description | Required |
|--------|------|-------------|----------|
| `time` | TIMESTAMP | Datetime index (PRIMARY KEY) | ✅ Yes |
| `open` | NUMERIC | Opening price | ✅ Yes |
| `high` | NUMERIC | Highest price | ✅ Yes |
| `low` | NUMERIC | Lowest price | ✅ Yes |
| `close` | NUMERIC | Closing price | ✅ Yes |
| `volume` | NUMERIC | Trading volume | ✅ Yes |

### Naming Convention

Table names follow the pattern: `{product}_{granularity}`

Examples:
- `btc_eur_5m` - Bitcoin/Euro 5-minute data
- `eth_usd_1h` - Ethereum/USD 1-hour data
- `ltc_gbp_1d` - Litecoin/GBP 1-day data

### Example Data

```sql
INSERT INTO btc_eur_5m (time, open, high, low, close, volume) VALUES
('2024-01-01 00:00:00', 42150.50, 42200.00, 42100.00, 42180.25, 125.5),
('2024-01-01 00:05:00', 42180.25, 42250.00, 42170.00, 42230.50, 98.3),
('2024-01-01 00:10:00', 42230.50, 42280.00, 42220.00, 42265.75, 110.7);
```

### Usage

```python
config = Config(
    data=DataConfig(
        source_type='postgres',
        product='btc_eur_5m',  # Table name
        features=['open', 'high', 'low', 'close', 'volume'],
        target_column='close'
    ),
    ...
)
```

```bash
python3 train.py --source-type postgres --product btc_eur_5m --model Attention
```

---

## 2. CSV Format

### File Structure

CSV files must have a header row with column names.

**Required**:
- One CSV file per product
- Filename: `{product}.csv`
- Must include a `time` column

### CSV Schema

```csv
time,open,high,low,close,volume
2024-01-01 00:00:00,42150.50,42200.00,42100.00,42180.25,125.5
2024-01-01 00:05:00,42180.25,42250.00,42170.00,42230.50,98.3
2024-01-01 00:10:00,42230.50,42280.00,42220.00,42265.75,110.7
```

### Column Requirements

| Column | Description | Required |
|--------|-------------|----------|
| `time` | Datetime string (ISO 8601 format) | ✅ Yes |
| `open` | Opening price | ✅ Yes |
| `high` | Highest price | ✅ Yes |
| `low` | Lowest price | ✅ Yes |
| `close` | Closing price | ✅ Yes |
| `volume` | Trading volume | ✅ Yes |
| `feature_N` | Additional features (optional) | ❌ No |

### Datetime Format

The `time` column accepts standard datetime formats:

```
✅ Good formats:
  - ISO 8601: "2024-01-01T00:00:00"
  - Common: "2024-01-01 00:00:00"
  - With timezone: "2024-01-01 00:00:00+00:00"

❌ Bad formats:
  - Epoch timestamps: "1704067200" (use datetime strings)
  - Ambiguous: "01/01/2024" (month/day confusion)
```

### Directory Structure

```
data/
├── btc_eur_5m.csv
├── eth_usd_1h.csv
└── custom_dataset.csv
```

### Custom Column Names

If your CSV has different column names:

```csv
timestamp,price_open,price_high,price_low,price_close,trade_volume
2024-01-01 00:00:00,42150.50,42200.00,42100.00,42180.25,125.5
```

You must rename columns or specify custom features:

```python
# Option 1: Rename columns in CSV to match expected names
# Option 2: Specify custom feature names in config
config.data.features = ['price_open', 'price_high', 'price_low', 'price_close', 'trade_volume']
config.data.target_column = 'price_close'
```

### Example Creation

```python
import pandas as pd
import numpy as np

# Create sample data
timestamps = pd.date_range('2024-01-01', periods=1000, freq='5min')
data = pd.DataFrame({
    'time': timestamps,
    'open': np.random.randn(1000) * 10 + 42000,
    'high': np.random.randn(1000) * 10 + 42100,
    'low': np.random.randn(1000) * 10 + 41900,
    'close': np.random.randn(1000) * 10 + 42000,
    'volume': np.random.randn(1000) * 50 + 100
})

# Save to CSV
data.to_csv('data/my_dataset.csv', index=False)
```

### Usage

```python
config = Config(
    data=DataConfig(
        source_type='csv',
        data_dir='./data',
        product='my_dataset',  # Filename without .csv
        features=['open', 'high', 'low', 'close', 'volume'],
        target_column='close'
    ),
    ...
)
```

```bash
python3 train.py --source-type csv --data-dir ./data --product my_dataset --model LSTM
```

---

## 3. HDF5 Format

### File Structure

HDF5 files store data as multi-dimensional arrays.

**Required**:
- One HDF5 file per product
- Filename: `{product}.h5`
- Dataset key: `train_X` (default) or other common keys

### HDF5 Schema

```python
# Structure (h5py):
{product}.h5
└── train_X (Dataset)
    └── shape: (num_timesteps, num_features)
    └── dtype: float32 or float64
```

### Array Format

Data must be a 2D numpy array:

```
Shape: (num_timesteps, num_features)

Example: (10000, 14) - 10,000 timesteps with 14 features each

Array layout:
[[feat_0,  feat_1,  feat_2,  ...,  feat_13],   # timestep 0
 [feat_0,  feat_1,  feat_2,  ...,  feat_13],   # timestep 1
 ...
 [feat_0,  feat_1,  feat_2,  ...,  feat_13]]   # timestep N
```

### Column Mapping (Domain-Agnostic)

The HDF5DataSource uses **generic feature names** by default:

| Num Columns | Column Names |
|-------------|--------------|
| Any number | `['feature_0', 'feature_1', 'feature_2', ...]` |

**You specify meaningful names** in `config.data.features`:

```python
# Example: 5 financial features
config.data.features = ['open', 'high', 'low', 'close', 'volume']

# Example: 14 dynamics features (7 velocities + 7 commands)
config.data.features = [
    'vel_x', 'vel_y', 'vel_z', 'vel_roll', 'vel_pitch', 'vel_yaw', 'vel_w',
    'cmd_x', 'cmd_y', 'cmd_z', 'cmd_roll', 'cmd_pitch', 'cmd_yaw', 'cmd_w'
]

# Example: 18 robot features (6 joints × 3 measurements)
config.data.features = [f'joint{i//3+1}_{["pos","vel","torque"][i%3]}'
                        for i in range(18)]
```

### Creating HDF5 Files

#### Using h5py (compatible with Deep-Model-Identification-Toolbox):

```python
import h5py
import numpy as np

# Create data array
num_timesteps = 10000
num_features = 5
data = np.random.randn(num_timesteps, num_features)

# Simulate OHLCV data
data[:, 0] = np.random.randn(num_timesteps) * 10 + 42000  # open
data[:, 1] = data[:, 0] + np.abs(np.random.randn(num_timesteps) * 10)  # high
data[:, 2] = data[:, 0] - np.abs(np.random.randn(num_timesteps) * 10)  # low
data[:, 3] = np.random.randn(num_timesteps) * 10 + 42000  # close
data[:, 4] = np.abs(np.random.randn(num_timesteps) * 50 + 100)  # volume

# Save to HDF5
with h5py.File('data/my_experiment.h5', 'w') as f:
    f.create_dataset('train_X', data=data, dtype='float32')

print(f"Created HDF5 file with shape: {data.shape}")
```

#### Using pandas (alternative format):

```python
import pandas as pd
import numpy as np

# Create DataFrame
timestamps = pd.date_range('2024-01-01', periods=10000, freq='5min')
data = pd.DataFrame({
    'open': np.random.randn(10000) * 10 + 42000,
    'high': np.random.randn(10000) * 10 + 42100,
    'low': np.random.randn(10000) * 10 + 41900,
    'close': np.random.randn(10000) * 10 + 42000,
    'volume': np.random.randn(10000) * 50 + 100
})

# Save to HDF5 (pandas format)
data.to_hdf('data/my_experiment.h5', key='train_X', mode='w')
```

### Dataset Keys

The HDF5DataSource tries these keys in order:

1. `train_X` (default, Deep-Model-Identification-Toolbox standard)
2. `data`
3. `dataset`
4. First available key

If you use a custom key, the data source will find it automatically.

### Directory Structure

```
data/
├── experiment_001.h5
├── experiment_002.h5
└── btc_historical.h5
```

### Backend Selection

**h5py backend** (use_pandas=False, default):
- ✅ Faster for simple arrays
- ✅ Lower memory usage
- ❌ Requires 'train_X' or common key

**pandas backend** (use_pandas=True):
- ✅ Supports pandas HDF5 format
- ✅ More flexible key handling
- ❌ Slightly slower
- ❌ Higher memory usage

### Usage

```python
# Using h5py backend (faster)
config = Config(
    data=DataConfig(
        source_type='hdf5',
        data_dir='./data',
        product='my_experiment',  # Filename without .h5
        use_pandas=False,
        features=['open', 'high', 'low', 'close', 'volume'],
        target_column='close'
    ),
    ...
)

# Using pandas backend
config = Config(
    data=DataConfig(
        source_type='hdf5',
        data_dir='./data',
        product='my_experiment',
        use_pandas=True,  # Use pandas.read_hdf()
        ...
    ),
    ...
)
```

```bash
# Using h5py
python3 train.py --source-type hdf5 --data-dir ./data --product my_experiment --model CNN

# Using pandas (add use_pandas to DataConfig programmatically)
python3 train.py --source-type h5 --data-dir ./data --product my_experiment --model GRU
```

---

## Domain-Specific Examples

### Dynamic Systems & Robotics

The original Deep-Model-Identification-Toolbox format for dynamic systems:

**Format**: `Time-stamp, Continuity-bit, States (1 or more), Commands (1 or more)`

#### Example: 7D Velocity System

A system with 7 velocity dimensions (3 linear + 4 rotational) and corresponding commands:

**CSV Format**:
```csv
time,continuity,vel_x,vel_y,vel_z,vel_roll,vel_pitch,vel_yaw,vel_w,cmd_x,cmd_y,cmd_z,cmd_roll,cmd_pitch,cmd_yaw,cmd_w
2024-01-01 00:00:00,1,0.5,0.3,-0.1,0.05,0.02,-0.03,0.01,0.1,0.05,0.0,0.02,0.01,-0.01,0.0
2024-01-01 00:00:01,1,0.52,0.31,-0.09,0.051,0.021,-0.029,0.011,0.1,0.05,0.0,0.02,0.01,-0.01,0.0
2024-01-01 00:00:02,1,0.54,0.32,-0.08,0.052,0.022,-0.028,0.012,0.1,0.05,0.0,0.02,0.01,-0.01,0.0
```

**HDF5 Format** (Deep-Model-Identification-Toolbox compatible):
```python
import h5py
import numpy as np

# Data structure: [timestamp, continuity, states..., commands...]
# Shape: (num_timesteps, 16)  # 1 time + 1 continuity + 7 states + 7 commands
data = np.random.randn(10000, 16)

# Save in toolbox format
with h5py.File('drone_dynamics.h5', 'w') as f:
    f.create_dataset('train_X', data=data, dtype='float32')
```

**Configuration**:
```python
config = Config(
    data=DataConfig(
        source_type='hdf5',
        data_dir='./dynamics_data',
        product='drone_dynamics',

        # Select which columns to use (skip timestamp and continuity)
        features=[
            'vel_x', 'vel_y', 'vel_z',
            'vel_roll', 'vel_pitch', 'vel_yaw', 'vel_w',
            'cmd_x', 'cmd_y', 'cmd_z',
            'cmd_roll', 'cmd_pitch', 'cmd_yaw', 'cmd_w'
        ],

        # Predict one of the velocity states
        target_column='vel_x',

        # Sequence length for dynamics
        sequence_length=50,  # 50 timesteps history
        forecast_horizon=10   # Predict 10 steps ahead
    ),
    ...
)
```

**Note on Continuity Bit**:
- Original toolbox used this to indicate data gaps (trajectory restarts)
- Current implementation: Ensure continuous data or split trajectories into separate files
- Future: May add explicit continuity handling

#### Example: Robot Manipulator

6-DOF robot arm with position, velocity, and torque for each joint:

```csv
time,joint1_pos,joint1_vel,joint1_torque,joint2_pos,joint2_vel,joint2_torque,...
2024-01-01 00:00:00,0.0,0.0,0.0,1.57,0.0,0.0,...
2024-01-01 00:00:01,0.01,0.01,0.5,1.58,0.01,0.3,...
```

```python
config.data.features = [
    'joint1_pos', 'joint1_vel', 'joint1_torque',
    'joint2_pos', 'joint2_vel', 'joint2_torque',
    # ... up to joint6
]
config.data.target_column = 'joint1_pos'  # Predict joint 1 position
```

#### Migration from Original Toolbox

**Old toolbox** (readers.py):
```python
reader = H5Reader(settings)
reader.sts.state_idx = [2, 3, 4, 5, 6, 7, 8]  # Indices of state variables
reader.sts.cmd_idx = [9, 10, 11, 12, 13, 14, 15]  # Indices of commands
```

**New Forcast**:
```python
# Simply list the column names explicitly
config.data.features = [
    'vel_x', 'vel_y', 'vel_z',  # States
    'vel_roll', 'vel_pitch', 'vel_yaw', 'vel_w',
    'cmd_x', 'cmd_y', 'cmd_z',  # Commands
    'cmd_roll', 'cmd_pitch', 'cmd_yaw', 'cmd_w'
]
```

The framework automatically handles any number of features!

---

## 4. Synthetic Format

### No File Required

Synthetic data is generated on-the-fly. No data preparation needed.

### Available Patterns

| Pattern | Description | Difficulty |
|---------|-------------|------------|
| `easy` | Single slow sinusoid, minimal noise | Very Easy |
| `medium` | Multiple sinusoids, some noise | Moderate |
| `hard` | Complex patterns, high noise | Challenging |

### Generated Format

Synthetic data automatically generates 5 features in OHLCV format:

```python
columns = ['open', 'high', 'low', 'close', 'volume']
```

### Usage

```python
config = Config(
    data=DataConfig(
        source_type='synthetic',
        product='easy',  # or 'medium', 'hard'
        num_timesteps=10000,  # Number of timesteps to generate
        features=['open', 'high', 'low', 'close', 'volume'],
        target_column='close'
    ),
    ...
)
```

```bash
python3 train.py --source-type synthetic --product easy --model Attention --epochs 30
```

---

## Data Quality Guidelines

### General Best Practices

1. **No Missing Values**
   - Fill or interpolate missing data before ingestion
   - Use forward-fill, backward-fill, or interpolation
   - Remove rows with critical missing values

2. **Consistent Intervals**
   - Ensure regular time steps (e.g., exactly 5 minutes)
   - Fill gaps in data to maintain consistency
   - Document the frequency in your dataset

3. **Data Types**
   - All features must be numeric (float or int)
   - Timestamps must be parseable datetime strings
   - Avoid mixed types in columns

4. **Outliers**
   - Review for unrealistic values
   - Consider winsorization or clipping
   - Document any preprocessing applied

5. **Scale**
   - Data will be normalized by the pipeline (z-score)
   - No need to pre-normalize
   - Avoid extreme scales (e.g., 1e-10 or 1e10)

### OHLCV Data Validation

For financial OHLCV data, ensure:

```python
# Sanity checks
assert all(df['high'] >= df['low'])  # High >= Low
assert all(df['high'] >= df['open'])  # High >= Open
assert all(df['high'] >= df['close'])  # High >= Close
assert all(df['low'] <= df['open'])  # Low <= Open
assert all(df['low'] <= df['close'])  # Low <= Close
assert all(df['volume'] >= 0)  # Volume >= 0
```

### Example Validation Script

```python
import pandas as pd
import numpy as np

def validate_ohlcv(df):
    """Validate OHLCV data format and consistency."""

    # Check required columns
    required_cols = ['time', 'open', 'high', 'low', 'close', 'volume']
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Check for missing values
    if df.isnull().any().any():
        print("⚠️  Warning: Missing values detected")
        print(df.isnull().sum())

    # Check OHLC relationships
    assert all(df['high'] >= df['low']), "High must be >= Low"
    assert all(df['high'] >= df['open']), "High must be >= Open"
    assert all(df['high'] >= df['close']), "High must be >= Close"
    assert all(df['low'] <= df['open']), "Low must be <= Open"
    assert all(df['low'] <= df['close']), "Low must be <= Close"

    # Check volume
    assert all(df['volume'] >= 0), "Volume must be >= 0"

    # Check time ordering
    df['time'] = pd.to_datetime(df['time'])
    assert df['time'].is_monotonic_increasing, "Time must be monotonically increasing"

    print("✅ Data validation passed")
    return df

# Usage
df = pd.read_csv('data/btc_eur_5m.csv')
df = validate_ohlcv(df)
```

---

## Configuration Reference

### Complete DataConfig Example

```python
from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig

config = Config(
    data=DataConfig(
        # Data source selection
        source_type='postgres',  # 'postgres', 'synthetic', 'csv', 'hdf5'

        # Source-specific parameters
        product='btc_eur_5m',  # Product/table/file name
        data_dir=None,  # For CSV/HDF5: directory path
        num_timesteps=10000,  # For synthetic: number of timesteps
        use_pandas=True,  # For HDF5: backend selection

        # Feature configuration
        features=['open', 'high', 'low', 'close', 'volume'],
        target_column='close',

        # Window configuration
        sequence_length=12,  # Input window size
        forecast_horizon=1,  # Number of steps to predict

        # Train/val/test split
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    ),
    model=ModelConfig(...),
    training=TrainingConfig(...),
    logging=LoggingConfig(...)
)
```

---

## Migration from Other Formats

### From Deep-Model-Identification-Toolbox

If you have data from the original toolbox:

1. **HDF5 files**: ✅ Work directly! Just use `source_type='hdf5'`
2. **Custom readers**: Adapt to save as HDF5 with 'train_X' key
3. **Directory structure**: Place all .h5 files in one directory

### From CSV with Custom Columns

```python
# Your CSV has different column names
# Option 1: Rename columns in CSV
df = pd.read_csv('original.csv')
df.rename(columns={
    'timestamp': 'time',
    'o': 'open',
    'h': 'high',
    'l': 'low',
    'c': 'close',
    'v': 'volume'
}, inplace=True)
df.to_csv('formatted.csv', index=False)

# Option 2: Use custom feature names (less recommended)
config.data.features = ['o', 'h', 'l', 'c', 'v']
config.data.target_column = 'c'
```

### From Database with Different Schema

```python
# Export from your database to expected format
import psycopg2
import pandas as pd

conn = psycopg2.connect(...)
query = """
    SELECT
        timestamp as time,
        price_open as open,
        price_high as high,
        price_low as low,
        price_close as close,
        trading_volume as volume
    FROM my_table
    ORDER BY timestamp
"""
df = pd.read_sql(query, conn)
df.to_csv('data/converted.csv', index=False)
```

---

## Troubleshooting

### Common Issues

1. **"Missing column: time"**
   - Ensure CSV has a 'time' column as the first column or in the header
   - Check column name spelling (case-sensitive)

2. **"Data directory does not exist"**
   - Verify the `data_dir` path is correct
   - Use absolute paths or paths relative to where you run the script

3. **"HDF5 file not found"**
   - Check filename matches product name: `{product}.h5`
   - Verify file is in the specified `data_dir`

4. **"No such table"**
   - For PostgreSQL, ensure table exists: `SELECT * FROM {product}_{granularity} LIMIT 1;`
   - Check database connection settings in `.env`

5. **Shape mismatches**
   - Ensure features list matches actual columns in data
   - For HDF5, verify array has expected number of columns

6. **"Cannot parse datetime"**
   - Use ISO 8601 format: "YYYY-MM-DD HH:MM:SS"
   - Avoid ambiguous formats like "MM/DD/YYYY"

---

## Contact & Support

For questions about data formats:
- Check existing datasets in the database using `test_docker_db.py`
- Review example files in `tests/test_data_sources.py`
- See working examples in `tests/test_convergence.py` (synthetic data)

For issues:
- Report at: https://github.com/anthropics/forcast/issues
