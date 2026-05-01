# Example CSV Data Format

This directory contains example CSV files demonstrating the expected format for TSForecaster.

## Required Format

Your CSV file must have:

1. **Header row** with column names
2. **Time column** (first column, named `time` or `timestamp`)
3. **Feature columns** (remaining numeric columns; combine state and
   command channels here when modeling a controlled system)

## Examples

### 1. Robotics / system-identification (paper-aligned)

This is the format the JINT paper reproduction uses on the simulated
Heron USV: a row per sampled timestep with the system's *state*
(quantities the model predicts) followed by the *command* sent at
that timestep (treated as exogenous input). At evaluation time the
autoregressive rollout substitutes predicted state and re-injects the
ground-truth command — see
[`experiments/paper_reproduction_jint/ar_eval.py`](../../experiments/paper_reproduction_jint/ar_eval.py).

```csv
time,v_lin,v_lat,v_rot,cmd_lin,cmd_ang
2017-02-17 10:00:00.00,0.812,0.041,-0.013,0.900,0.000
2017-02-17 10:00:00.04,0.823,0.045,-0.012,0.900,0.000
2017-02-17 10:00:00.08,0.834,0.046,-0.012,0.900,0.000
2017-02-17 10:00:00.12,0.844,0.044,-0.013,0.900,-0.150
2017-02-17 10:00:00.16,0.851,0.039,-0.027,0.900,-0.300
```

- **Sampling rate**: regular (the paper uses 25 Hz / 40 ms for the
  boat dataset; pick a rate that matches your sensor cadence).
- **Targets**: typically the state columns
  (`target_columns=["v_lin","v_lat","v_rot"]` for the JINT setup).
- **Commands**: kept as input features but not predicted.
- **Dataset packaging**: one CSV per continuous trajectory / session;
  the data loader windows within a file rather than across files to
  avoid joining unrelated trajectories. See
  [`experiments/paper_reproduction_jint/data_loader.py`](../../experiments/paper_reproduction_jint/data_loader.py).

### 2. Financial / OHLCV

Standard time-series-of-prices layout — what crypto-style experiments
(`btc_eur_5m`, etc.) and the synthetic-data tutorials use:

```csv
time,open,high,low,close,volume
2024-01-01 00:00:00,42150.50,42200.00,42100.00,42180.25,125.5
2024-01-01 00:05:00,42180.25,42250.00,42150.00,42220.75,98.3
2024-01-01 00:10:00,42220.75,42280.00,42200.00,42265.50,110.7
```

### 3. Single-feature minimal

If you only need one channel (e.g., demo / smoke test):

```csv
time,close
2024-01-01 00:00:00,42150.50
2024-01-01 00:05:00,42180.25
2024-01-01 00:10:00,42220.75
```

## Requirements

1. **Time Format**: ISO 8601 format (`YYYY-MM-DD HH:MM:SS`) or any format parseable by pandas
2. **Chronological Order**: Data should be sorted by time (ascending)
3. **No Missing Values**: Fill gaps or handle missing data before importing
4. **Numeric Features**: All non-time columns must be numeric
5. **Consistent Intervals**: Regular time intervals (e.g., 5 minutes, 1 hour, 1 day)

## File Naming

Name your CSV file descriptively:
- `btc_usd_5min.csv` - Bitcoin/USD, 5-minute granularity
- `stock_prices_daily.csv` - Daily stock prices
- `sensor_data_1min.csv` - Sensor readings, 1-minute intervals

## Sample Files Provided

- **sample_timeseries.csv**: Full OHLCV example with 20 timesteps
- **minimal_example.csv**: Minimal single-feature example

## Usage

See `USER_DATA_GUIDE.md` in the project root for complete instructions on using your CSV data with TSForecaster.
