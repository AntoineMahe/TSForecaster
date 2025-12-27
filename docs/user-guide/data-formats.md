# Data Formats

Guide to supported data formats and requirements for TSForecaster.

## Supported Data Sources

TSForecaster supports multiple data sources for maximum flexibility:

| Source | Description | Use Case |
|--------|-------------|----------|
| **PostgreSQL** | Time-series database | Production, large datasets |
| **CSV** | Comma-separated files | Custom data, experimentation |
| **HDF5** | Binary format | Large datasets, performance |
| **Synthetic** | Generated data | Testing, development |

## CSV Format (Recommended for Custom Data)

### Basic Requirements
- **Time column**: First column with timestamps
- **Numeric features**: All other columns must be numeric
- **Chronological order**: Sorted by time
- **Regular intervals**: Consistent time steps

### Example Format
```csv
time,open,high,low,close,volume
2024-01-01 00:00:00,42150.50,42200.00,42100.00,42180.25,125.5
2024-01-01 00:05:00,42180.25,42250.00,42150.00,42220.75,98.3
2024-01-01 00:10:00,42220.75,42280.00,42200.00,42260.50,87.2
```

### Custom Features
You can use any column names for your domain:

```csv
# Robotics example
time,joint1_pos,joint1_vel,joint2_pos,joint2_vel,torque
2024-01-01 00:00:00,0.5,0.1,1.2,0.05,2.3

# Sensor data example  
time,temperature,humidity,pressure,wind_speed
2024-01-01 00:00:00,22.5,65.2,1013.25,5.8

# Generic features
time,feature_0,feature_1,feature_2,feature_3
2024-01-01 00:00:00,1.23,4.56,7.89,0.12
```

### Usage
```bash
# Place CSV file in user_data/csv/
mkdir -p user_data/csv
cp your_data.csv user_data/csv/

# Train model
docker compose exec tsforecastertraining python3 train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product your_data \
  --target-columns feature_0 \
  --model LSTM
```

## PostgreSQL Format

### Schema Requirements
```sql
CREATE TABLE {product}_{granularity} (
    time TIMESTAMP PRIMARY KEY,
    open NUMERIC(8,2) NOT NULL,
    high NUMERIC(8,2) NOT NULL,
    low NUMERIC(8,2) NOT NULL,
    close NUMERIC(8,2) NOT NULL,
    volume NUMERIC(20,8) NOT NULL
);
```

### Available Products
With timeseriesdb package:
- **BTC**: btc_eur_5m, btc_eur_1h, btc_eur_1d
- **ETH**: eth_eur_5m, eth_eur_1h, eth_eur_1d  
- **LTC**: ltc_eur_5m, ltc_eur_1h, ltc_eur_1d
- And more cryptocurrency pairs

### Usage
```bash
# Requires timeseriesdb PostgreSQL running
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM
```

## HDF5 Format

### Structure Requirements
```python
# HDF5 file structure
dataset.h5
├── data          # Main dataset (N, features)
├── timestamps    # Time indices (N,)
└── metadata      # Optional metadata
```

### Example Creation
```python
import h5py
import numpy as np
import pandas as pd

# Create HDF5 file
with h5py.File('dataset.h5', 'w') as f:
    # Time series data (1000 samples, 5 features)
    data = np.random.randn(1000, 5)
    f.create_dataset('data', data=data)

    # Timestamps
    timestamps = pd.date_range('2024-01-01', periods=1000, freq='5min')
    f.create_dataset('timestamps', data=timestamps.astype(str))

    # Metadata
    f.attrs['features'] = ['open', 'high', 'low', 'close', 'volume']
    f.attrs['frequency'] = '5min'
```

### Usage
```bash
docker compose exec tsforecastertraining python3 train.py \
  --source-type hdf5 \
  --data-dir /app/data/hdf5 \
  --product dataset \
  --model CNN
```

## Synthetic Data

### Generated Features
- **Trends**: Linear and non-linear trends
- **Seasonality**: Daily, weekly patterns
- **Noise**: Gaussian noise with configurable variance
- **Multivariate**: Correlated features

### Usage
```bash
# No data preparation needed
docker compose exec tsforecastertraining python3 train.py \
  --source-type synthetic \
  --model MLP \
  --epochs 20
```

## Data Validation

### Validation Tool
```bash
# Validate your data before training
docker compose exec tsforecastertraining python3 tools/validate_data.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product your_dataset
```

### Common Issues

#### Missing Values
```python
# Check for missing values
df.isnull().sum()

# Handle missing values
df = df.fillna(method='forward')  # Forward fill
df = df.dropna()                  # Drop missing
```

#### Irregular Timestamps
```python
# Check time intervals
df['time_diff'] = df['time'].diff()
print(df['time_diff'].describe())

# Resample to regular intervals
df = df.set_index('time').resample('5min').mean()
```

#### Non-numeric Data
```python
# Convert to numeric
df['price'] = pd.to_numeric(df['price'], errors='coerce')

# Check data types
print(df.dtypes)
```

## Configuration Options

### Target Selection
```bash
# Single target (univariate)
--target-columns close

# Multiple targets (multivariate)
--target-columns close volume

# All features as targets
--multivariate
```

### Data Splits
```bash
--train-ratio 0.7      # 70% training
--val-ratio 0.2        # 20% validation  
--test-ratio 0.1       # 10% testing
```

### Sequence Configuration
```bash
--sequence-length 60   # Input sequence length
--horizon 1            # Prediction horizon
--stride 1             # Sampling stride
```

## Best Practices

### Data Preparation
1. **Clean data**: Handle missing values and outliers
2. **Regular intervals**: Ensure consistent time steps
3. **Sufficient history**: Provide enough data for training
4. **Feature scaling**: TSForecaster handles normalization automatically

### File Organization
```
user_data/
├── csv/
│   ├── dataset1.csv
│   ├── dataset2.csv
│   └── README.md
├── hdf5/
│   ├── large_dataset.h5
│   └── processed_data.h5
└── metadata/
    └── feature_descriptions.txt
```

### Performance Tips
1. **Use HDF5** for large datasets (>1GB)
2. **Use CSV** for small-medium datasets (<1GB)
3. **Use PostgreSQL** for production systems
4. **Use synthetic** for testing and development

## Domain-Specific Examples

### Financial Data
```csv
time,open,high,low,close,volume,market_cap
2024-01-01 00:00:00,42150.50,42200.00,42100.00,42180.25,125.5,800000000
```

### Sensor Data
```csv
time,temperature,humidity,pressure,light,motion
2024-01-01 00:00:00,22.5,65.2,1013.25,450,0
```

### Robotics Data
```csv
time,joint1_pos,joint1_vel,joint2_pos,joint2_vel,gripper_force
2024-01-01 00:00:00,0.5,0.1,1.2,0.05,2.3
```

### System Dynamics
```csv
time,pos_x,pos_y,pos_z,vel_x,vel_y,vel_z,accel_x,accel_y,accel_z
2024-01-01 00:00:00,1.0,2.0,3.0,0.1,0.2,0.3,0.01,0.02,0.03
```

For more information:
- [Training Models](training-models.md) - Using your data for training
- [Configuration](configuration.md) - Advanced data configuration
- [Installation](../getting-started/installation.md) - Setting up data sources
