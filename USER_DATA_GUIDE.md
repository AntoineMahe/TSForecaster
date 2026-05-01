# Using Your Own Data with TSForecaster

This guide explains how to use TSForecaster with your own time-series data, without requiring PostgreSQL or the timeseriesdb package. This is the recommended approach for sharing and distributing the project.

## Table of Contents

- [Quick Start](#quick-start)
- [Data Format Requirements](#data-format-requirements)
- [Data Sources Supported](#data-sources-supported)
- [Setup Methods](#setup-methods)
  - [Method 1: Docker (Recommended)](#method-1-docker-recommended)
  - [Method 2: Local Python Environment](#method-2-local-python-environment)
- [Configuration Examples](#configuration-examples)
- [Data Validation](#data-validation)
- [Troubleshooting](#troubleshooting)

---

## Quick Start

**5-Minute Setup for CSV Data:**

```bash
# 1. Prepare your data
mkdir -p user_data/csv
cp /path/to/your/timeseries.csv user_data/csv/

# 2. Configure environment
cp .env.example .env
# Edit .env and set: USER_DATA_PATH=./user_data

# 3. Start TSForecaster (standalone, no database)
docker compose -f docker-compose.user-data.yaml up -d

# 4. Train a model
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product timeseries \
  --model LSTM \
  --epochs 50
```

---

## Data Format Requirements

### Time Series Data Structure

TSForecaster expects time-series data with:

1. **Time column**: First column containing timestamps
2. **Feature columns**: Numeric columns representing your time-series features
3. **Chronological order**: Data sorted by time (ascending)
4. **Regular intervals**: Consistent time steps (e.g., 5 min, 1 hour, 1 day)

### CSV Format

**Minimal Example** (single feature):
```csv
time,value
2024-01-01 00:00:00,100.5
2024-01-01 01:00:00,102.3
2024-01-01 02:00:00,101.8
```

**Recommended Format** (OHLCV - financial data):
```csv
time,open,high,low,close,volume
2024-01-01 00:00:00,42150.50,42200.00,42100.00,42180.25,125.5
2024-01-01 00:05:00,42180.25,42250.00,42150.00,42220.75,98.3
2024-01-01 00:10:00,42220.75,42280.00,42200.00,42265.50,110.7
```

**Multi-Feature Example** (sensor data):
```csv
time,temperature,pressure,humidity,wind_speed
2024-01-01 00:00:00,22.5,1013.2,65.3,4.2
2024-01-01 00:05:00,22.7,1013.1,65.8,4.5
2024-01-01 00:10:00,22.9,1013.0,66.1,4.3
```

### HDF5 Format

HDF5 files should contain:
- Dataset named `'data'` with shape `(n_samples, n_features)`
- Optional: `'timestamps'` dataset
- Optional: `'feature_names'` attribute

```python
# Example: Creating HDF5 file
import h5py
import numpy as np

with h5py.File('mydata.h5', 'w') as f:
    f.create_dataset('data', data=your_array)  # Shape: (n_samples, n_features)
    f.create_dataset('timestamps', data=timestamp_array)
    f.attrs['feature_names'] = ['feature1', 'feature2', ...]
```

### Data Quality Requirements

✅ **Required:**
- No missing values (fill gaps beforehand)
- Numeric data types for all features
- Valid timestamps (parseable by pandas)
- At least 100+ samples for meaningful training

⚠️ **Recommended:**
- 1000+ samples for basic models
- 10,000+ samples for deep learning models
- Consistent time intervals (no irregular gaps)
- Features on similar scales (or will be normalized automatically)

---

## Data Sources Supported

TSForecaster supports multiple data source types via the `--source-type` parameter:

| Source Type | Description | Use Case | File Location |
|-------------|-------------|----------|---------------|
| `csv` | Comma-separated values | General time-series data | `data_dir/product.csv` |
| `hdf5` | HDF5 binary format | Large datasets, numerical arrays | `data_dir/product.h5` |
| `synthetic` | Generated test data | Testing, development, examples | Built-in (no files needed) |
| `postgres` | PostgreSQL database | Production, shared database | Requires timeseriesdb setup |

---

## Setup Methods

### Method 1: Docker (Recommended)

**Advantages:**
- No Python environment setup required
- Guaranteed reproducibility
- GPU support out-of-the-box
- Isolated from system dependencies

**Step 1: Organize Your Data**

```bash
# Create data directory structure
mkdir -p user_data/csv
mkdir -p user_data/hdf5

# Copy your data files
cp /path/to/your/data.csv user_data/csv/mydata.csv
```

**Step 2: Configure Environment**

```bash
# Copy example environment file
cp .env.example .env

# Edit .env and set the data path
# USER_DATA_PATH=./user_data
```

**Step 3: Start Container**

```bash
# Build and start (first time)
docker compose -f docker-compose.user-data.yaml build
docker compose -f docker-compose.user-data.yaml up -d

# Verify container is running
docker ps | grep tsforecaster
```

**Step 4: Train Models**

```bash
# Basic training with CSV data
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata \
  --model LSTM \
  --epochs 50

# Advanced: Multi-step forecasting with specific features
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata \
  --model MultiHeadAttention \
  --target-columns close volume \
  --sequence-length 24 \
  --forecast-horizon 6 \
  --epochs 100 \
  --batch-size 32
```

**Step 5: Monitor Training**

```bash
# View TensorBoard (open browser to http://localhost:6006)
# Already running in the container

# Or stream logs
docker logs -f tsforecaster_training
```

**Step 6: Access Results**

```bash
# Results are automatically saved to ./results/
ls -lh results/

# View HTML report
xdg-open results/LSTM_mydata_*/LSTM_mydata_*_report.html
```

---

### Method 2: Local Python Environment

**Step 1: Install Dependencies**

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install core dependencies (without PostgreSQL)
pip install tensorflow>=2.15.0 keras>=3.0.0 \
  numpy>=1.24.0 pandas>=2.0.0 scikit-learn>=1.3.0 \
  h5py>=3.10.0 tables>=3.9.0 \
  matplotlib>=3.7.0 seaborn>=0.13.0 \
  pyyaml>=6.0.0 tqdm>=4.66.0 python-dotenv>=1.0.0
```

**Step 2: Prepare Data**

```bash
# Place data in project directory
mkdir -p data/csv
cp /path/to/your/data.csv data/csv/mydata.csv
```

**Step 3: Train Models**

```bash
# Direct Python execution
python train.py \
  --source-type csv \
  --data-dir ./data/csv \
  --product mydata \
  --model LSTM \
  --epochs 50
```

---

## Configuration Examples

### Example 1: Simple CSV Training

```bash
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product bitcoin_prices \
  --model MLP \
  --hidden-units 128 64 32 \
  --epochs 50 \
  --batch-size 64 \
  --learning-rate 0.001
```

**What this does:**
- Loads `bitcoin_prices.csv` from `/app/data/csv/`
- Trains a 3-layer MLP (128→64→32 units)
- Uses default prediction settings (predict all features, 1-step ahead)
- Saves results to `./results/MLP_bitcoin_prices_<timestamp>/`

---

### Example 2: Multi-Step Forecasting

```bash
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product sensor_data \
  --model LSTM \
  --target-columns temperature humidity \
  --sequence-length 24 \
  --forecast-horizon 6 \
  --epochs 100
```

**What this does:**
- Predicts `temperature` and `humidity` (ignoring other features)
- Uses 24 timesteps as input to predict 6 timesteps ahead
- Generates multi-step trajectory visualizations

---

### Example 3: K-Fold Cross-Validation

```bash
docker exec tsforecaster_training python train_kfold.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata \
  --model CNN \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds \
  --epochs 50
```

**What this does:**
- Runs all k×(k-1) = 20 fold combinations
- Computes mean ± std for test loss and MAE
- Saves aggregated results to `results/<experiment>_kfold_results.json`

---

### Example 4: Advanced Training Schemes

**PER (Prioritized Experience Replay):**
```bash
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata \
  --model GRU \
  --training-scheme per \
  --per-alpha 0.6 \
  --per-beta 0.4 \
  --epochs 100
```

**GRAD (Gradient-Based Sampling):**
```bash
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata \
  --model MultiHeadAttention \
  --training-scheme grad \
  --superbatch-size 256 \
  --batch-size 64 \
  --epochs 100
```

---

### Example 5: Using Synthetic Data (Testing)

```bash
# No data files needed - synthetic data generated automatically
docker exec tsforecaster_training python train.py \
  --source-type synthetic \
  --product easy \
  --model LSTM \
  --epochs 50

# Difficulty levels: easy, medium, hard
docker exec tsforecaster_training python train.py \
  --source-type synthetic \
  --product hard \
  --model Informer \
  --epochs 100
```

---

### Example 6: HDF5 Data

```bash
docker exec tsforecaster_training python train.py \
  --source-type hdf5 \
  --data-dir /app/data/hdf5 \
  --product my_timeseries \
  --model TransformerDecoder \
  --epochs 100
```

---

## Configuration File Alternative

Instead of command-line arguments, you can use a YAML configuration file:

**config_mydata.yaml:**
```yaml
data:
  source_type: csv
  data_dir: /app/data/csv
  product: mydata
  features:
    - open
    - high
    - low
    - close
    - volume
  target_columns:
    - close
  sequence_length: 24
  forecast_horizon: 1
  use_kfold: false

model:
  model_type: LSTM
  hidden_units: [128, 64, 32]
  dropout_rate: 0.2

training:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001
  training_scheme: uniform
```

**Run with config:**
```bash
docker exec tsforecaster_training python train.py --config config_mydata.yaml
```

---

## Data Validation

Before training, validate your data format:

```bash
# Run validation utility
docker exec tsforecaster_training python tools/validate_data.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata

# Expected output:
# ✓ File exists: /app/data/csv/mydata.csv
# ✓ Time column found: 'time'
# ✓ Chronological order: OK
# ✓ Data types: All numeric
# ✓ Missing values: None
# ✓ Data shape: (10000, 5) - 10000 samples, 5 features
# ✓ Time interval: 5 minutes (consistent)
#
# Ready for training!
```

---

## Troubleshooting

### Problem: "File not found" error

**Cause:** Incorrect path or file naming

**Solution:**
```bash
# Check mounted data inside container
docker exec tsforecaster_training ls -lh /app/data/csv/

# Verify your data is in the correct location
ls -lh user_data/csv/

# Ensure product name matches filename (without .csv extension)
# File: user_data/csv/bitcoin.csv
# Use: --product bitcoin
```

---

### Problem: "No column named 'time'" error

**Cause:** CSV missing time column or wrong column name

**Solution:**
```bash
# Check CSV header
head -n 1 user_data/csv/mydata.csv

# Should output something like:
# time,open,high,low,close,volume

# Rename column if needed:
sed -i '1s/timestamp/time/' user_data/csv/mydata.csv  # Rename 'timestamp' to 'time'
```

---

### Problem: Training fails with shape mismatch

**Cause:** Inconsistent number of features or data gaps

**Solution:**
```bash
# Validate data first
docker exec tsforecaster_training python tools/validate_data.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata

# Check for missing values
python -c "import pandas as pd; df = pd.read_csv('user_data/csv/mydata.csv'); print(df.isnull().sum())"

# Fill missing values before training
python -c "import pandas as pd; df = pd.read_csv('user_data/csv/mydata.csv'); df.fillna(method='ffill').to_csv('user_data/csv/mydata_clean.csv', index=False)"
```

---

### Problem: GPU not detected

**Cause:** Docker not configured for GPU or NVIDIA drivers missing

**Solution:**
```bash
# Check GPU availability
docker exec tsforecaster_training python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Should output: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]

# If empty, check NVIDIA Docker runtime:
docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi

# Install nvidia-docker2 if needed:
# https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html
```

---

### Problem: Out of memory (OOM)

**Cause:** Batch size too large or insufficient GPU memory

**Solution:**
```bash
# Reduce batch size
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata \
  --model LSTM \
  --batch-size 16  # Reduced from default 32
  --epochs 50

# Or enable mixed precision training (automatic in TF 2.x)
# Set in .env:
# TF_ENABLE_MIXED_PRECISION=1
```

---

## Advanced: Creating Custom Data Loaders

If your data requires custom preprocessing, you can create a custom DataSource:

**my_custom_source.py:**
```python
import pandas as pd
from typing import List, Tuple
from datetime import datetime
from data_sources import DataSource

class MyCustomDataSource(DataSource):
    def __init__(self, data_dir: str):
        super().__init__()
        self.data_dir = data_dir

    def load_data(
        self,
        product: str,
        start_time: datetime = None,
        end_time: datetime = None
    ) -> pd.DataFrame:
        """Load and preprocess your data"""
        # Your custom loading logic here
        file_path = f"{self.data_dir}/{product}.custom"

        # Load data (example)
        df = pd.read_csv(file_path, parse_dates=['time'])
        df.set_index('time', inplace=True)

        # Apply custom preprocessing
        df = self.custom_preprocessing(df)

        # Filter by time range
        if start_time:
            df = df[df.index >= start_time]
        if end_time:
            df = df[df.index <= end_time]

        return df

    def get_available_products(self) -> List[str]:
        """List available products"""
        import glob
        files = glob.glob(f"{self.data_dir}/*.custom")
        return [os.path.basename(f).replace('.custom', '') for f in files]

    def get_time_range(self, product: str) -> Tuple[datetime, datetime]:
        """Get time range for product"""
        df = self.load_data(product)
        return df.index.min(), df.index.max()

    def custom_preprocessing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Your custom preprocessing logic"""
        # Example: Remove outliers, fill gaps, etc.
        return df
```

**Register in data_sources.py:**
```python
# Add to DataSourceFactory.create():
elif source_type == 'custom':
    from my_custom_source import MyCustomDataSource
    return MyCustomDataSource(config.data.data_dir)
```

---

## Next Steps

1. ✅ Prepare your data in CSV or HDF5 format
2. ✅ Validate data format using `tools/validate_data.py`
3. ✅ Start with simple models (MLP, LSTM) to verify pipeline
4. ✅ Experiment with advanced models (Attention, Informer, TransformerDecoder)
5. ✅ Try different training schemes (PER, GRAD)
6. ✅ Use K-fold cross-validation for robust evaluation
7. ✅ Analyze results in generated HTML reports

---

## See Also

- **CLAUDE.md**: Development workflow and project architecture
- **README.md**: Project overview and features
- **example_data/csv/README.md**: Data format examples
- **visualization/README.md**: Visualization system details
- **data_sources.py**: Data source implementation reference

---

## Need Help?

- Check the [Troubleshooting](#troubleshooting) section above
- Run data validation: `python tools/validate_data.py`
- Open an issue on GitHub with:
  - Your data format (first few rows)
  - Command you're running
  - Error message
  - Output of `docker logs tsforecaster_training`
