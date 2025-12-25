# Example CSV Data Format

This directory contains example CSV files demonstrating the expected format for TSForecaster.

## Required Format

### Time Series Data (OHLCV format)

Your CSV file must have:

1. **Header row** with column names
2. **Time column** (first column, named `time` or `timestamp`)
3. **Feature columns** (remaining columns with numeric data)

### Minimal Example

```csv
time,close
2024-01-01 00:00:00,42150.50
2024-01-01 00:05:00,42180.25
2024-01-01 00:10:00,42220.75
```

### Full OHLCV Example (Recommended)

```csv
time,open,high,low,close,volume
2024-01-01 00:00:00,42150.50,42200.00,42100.00,42180.25,125.5
2024-01-01 00:05:00,42180.25,42250.00,42150.00,42220.75,98.3
2024-01-01 00:10:00,42220.75,42280.00,42200.00,42265.50,110.7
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
