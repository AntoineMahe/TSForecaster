# Database Integration

Complete guide to TSForecaster's database integration and data management.

## Overview

TSForecaster integrates with PostgreSQL through the timeseriesdb package for production-grade time-series data management.

```
┌─────────────────────────────────────────────────────────────┐
│                    TSForecaster                             │
├─────────────────────────────────────────────────────────────┤
│  Training Container                                         │
│  ┌─────────────────┐    ┌─────────────────┐               │
│  │  Data Pipeline  │    │  timeseriesdb   │               │
│  │                 │◄──►│  Package        │               │
│  │ • Data loading  │    │ • Connection    │               │
│  │ • Normalization │    │ • Pooling       │               │
│  │ • Windowing     │    │ • ORM           │               │
│  └─────────────────┘    └─────────────────┘               │
└─────────────────────────────────────────────────────────────┘
                                │
                                ▼
                    ┌─────────────────────────┐
                    │    PostgreSQL Database  │
                    │                         │
                    │  ┌─────────────────┐   │
                    │  │ btc_eur_5m      │   │
                    │  │ btc_eur_1h      │   │
                    │  │ btc_eur_1d      │   │
                    │  │ eth_eur_5m      │   │
                    │  │ ...             │   │
                    │  └─────────────────┘   │
                    └─────────────────────────┘
```

## timeseriesdb Package

### Installation
The timeseriesdb package is automatically installed in the Docker container:

```dockerfile
# Dockerfile
COPY timeseriesdb /app/timeseriesdb
RUN pip install -e /app/timeseriesdb
```

For native installation:
```bash
git clone https://github.com/AntoineMahe/timeseriesdb.git ../timeseriesdb
pip install -e ../timeseriesdb
```

### Core Components

#### DBManager Class
Central database connection and query manager.

```python
from database.dbmanager import DBManager

# Context manager usage (recommended)
with DBManager() as db:
    df = db.select('btc_eur_5m', start_date, end_date)

# Direct usage
db = DBManager()
try:
    df = db.select('btc_eur_5m', start_date, end_date)
finally:
    db.close()
```

#### Helper Functions
Specialized functions for TSForecaster workflows.

```python
from database.dbmanager import get_training_data, get_available_products

# Get train/validation/test splits
with DBManager() as db:
    train_df, val_df, test_df = get_training_data(
        db, 'btc_eur_5m',
        start_date='2024-01-01',
        end_date='2024-12-31',
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )

# List available products
with DBManager() as db:
    products = get_available_products(db)
    # Returns: {'btc_eur': ['5m', '1h', '1d'], 'eth_eur': ['5m', '1h', '1d'], ...}
```

## Database Schema

### Table Structure
Each time-series product has its own table with standardized schema:

```sql
CREATE TABLE {product}_{granularity} (
    time TIMESTAMP PRIMARY KEY,
    open NUMERIC(8,2) NOT NULL,
    high NUMERIC(8,2) NOT NULL,
    low NUMERIC(8,2) NOT NULL,
    close NUMERIC(8,2) NOT NULL,
    volume NUMERIC(20,8) NOT NULL
);

-- Indexes for performance
CREATE INDEX idx_{product}_{granularity}_time ON {product}_{granularity} (time);
```

### Available Products

#### Cryptocurrency Data
| Product | Granularities | Description |
|---------|---------------|-------------|
| btc_eur | 5m, 1h, 1d | Bitcoin to Euro |
| btc_usd | 5m, 1h, 1d | Bitcoin to USD |
| eth_eur | 5m, 1h, 1d | Ethereum to Euro |
| eth_usd | 5m, 1h, 1d | Ethereum to USD |
| ltc_eur | 5m, 1h, 1d | Litecoin to Euro |
| ada_eur | 5m, 1h, 1d | Cardano to Euro |
| dot_eur | 5m, 1h, 1d | Polkadot to Euro |

#### Data Coverage
- **Time range**: 2020-present (varies by product)
- **Update frequency**: Real-time (5-minute intervals)
- **Data quality**: Cleaned, validated OHLCV data
- **Total records**: 10M+ across all products

### Column Specifications

| Column | Type | Description | Constraints |
|--------|------|-------------|-------------|
| time | TIMESTAMP | UTC timestamp | PRIMARY KEY, NOT NULL |
| open | NUMERIC(8,2) | Opening price | NOT NULL, > 0 |
| high | NUMERIC(8,2) | Highest price | NOT NULL, >= open |
| low | NUMERIC(8,2) | Lowest price | NOT NULL, <= open |
| close | NUMERIC(8,2) | Closing price | NOT NULL, > 0 |
| volume | NUMERIC(20,8) | Trading volume | NOT NULL, >= 0 |

## Configuration

### Environment Variables (.env)
```bash
# Database connection
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_DB=tsforecaster
POSTGRES_USER=tsforecaster_user
POSTGRES_PASSWORD=your_secure_password

# Connection pool settings
POSTGRES_POOL_SIZE=5
POSTGRES_MAX_OVERFLOW=10
POSTGRES_POOL_TIMEOUT=30
POSTGRES_POOL_RECYCLE=3600

# SSL settings
POSTGRES_SSLMODE=prefer
POSTGRES_SSLCERT=/path/to/client-cert.pem
POSTGRES_SSLKEY=/path/to/client-key.pem
POSTGRES_SSLROOTCERT=/path/to/ca-cert.pem
```

### Connection Pool Configuration
```python
# timeseriesdb/database/dbmanager.py
class DBManager:
    def __init__(self):
        self.engine = create_engine(
            connection_url,
            poolclass=QueuePool,
            pool_size=5,           # Base connections
            max_overflow=10,       # Additional connections
            pool_timeout=30,       # Connection timeout
            pool_recycle=3600,     # Connection lifetime
            pool_pre_ping=True     # Validate connections
        )
```

## Usage Patterns

### Basic Data Loading
```python
from database.dbmanager import DBManager
import pandas as pd
from datetime import datetime, timedelta

# Load recent BTC data
end_date = datetime.now()
start_date = end_date - timedelta(days=30)

with DBManager() as db:
    df = db.select(
        table='btc_eur_5m',
        start_date=start_date,
        end_date=end_date,
        columns=['time', 'close', 'volume']  # Optional column selection
    )

print(f"Loaded {len(df)} records")
print(df.head())
```

### Training Data Preparation
```python
from database.dbmanager import get_training_data

# Chronological train/val/test split
with DBManager() as db:
    train_df, val_df, test_df = get_training_data(
        db=db,
        product='eth_eur_1h',
        start_date='2023-01-01',
        end_date='2024-12-31',
        train_ratio=0.7,    # 70% for training
        val_ratio=0.2,      # 20% for validation  
        test_ratio=0.1      # 10% for testing
    )

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
```

### Data Quality Checks
```python
with DBManager() as db:
    # Check for data gaps
    gaps = db.get_data_gaps(
        table='btc_eur_5m',
        start_date='2024-01-01',
        end_date='2024-12-31',
        expected_interval=300  # 5 minutes in seconds
    )

    if gaps:
        print(f"Found {len(gaps)} data gaps:")
        for gap in gaps[:5]:  # Show first 5 gaps
            print(f"  {gap['start']} to {gap['end']} ({gap['duration']} seconds)")
    else:
        print("No data gaps found")
```

### Multi-Granularity Loading
```python
# Load multiple granularities for multi-scale analysis
granularities = ['5m', '1h', '1d']
data = {}

with DBManager() as db:
    for gran in granularities:
        table = f'btc_eur_{gran}'
        data[gran] = db.select(table, start_date, end_date)
        print(f"{gran}: {len(data[gran])} records")

# Align timestamps for multi-granularity training
aligned_data = align_multi_granularity(data)
```

## Performance Optimization

### Connection Pooling
```python
# Efficient connection reuse
class DataLoader:
    def __init__(self):
        self.db_manager = DBManager()  # Reuse connection

    def load_batch(self, product, start, end):
        return self.db_manager.select(product, start, end)

    def __del__(self):
        self.db_manager.close()
```

### Query Optimization
```python
# Efficient column selection
with DBManager() as db:
    # Good: Select only needed columns
    df = db.select('btc_eur_5m', start, end, columns=['time', 'close'])

    # Avoid: Loading all columns when not needed
    # df = db.select('btc_eur_5m', start, end)  # Loads all columns
```

### Batch Processing
```python
from datetime import timedelta

def load_data_in_chunks(product, start_date, end_date, chunk_days=30):
    """Load large date ranges in chunks to avoid memory issues"""
    chunks = []
    current_date = start_date

    with DBManager() as db:
        while current_date < end_date:
            chunk_end = min(current_date + timedelta(days=chunk_days), end_date)
            chunk = db.select(product, current_date, chunk_end)
            chunks.append(chunk)
            current_date = chunk_end

    return pd.concat(chunks, ignore_index=True)
```

## Integration with TSForecaster

### Data Pipeline Integration
```python
# data_pipeline.py
class DataPipeline:
    def load_postgres_data(self, config):
        with DBManager() as db:
            if config.use_kfold:
                # K-fold cross-validation data loading
                return self._load_kfold_data(db, config)
            else:
                # Standard train/val/test split
                return get_training_data(
                    db, config.product,
                    config.start_date, config.end_date,
                    config.train_ratio, config.val_ratio, config.test_ratio
                )
```

### Training Integration
```bash
# Use PostgreSQL data source
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 100

# Specify date range
docker compose exec tsforecastertraining python3 train.py \
  --product eth_eur_1h \
  --start-date 2024-01-01 \
  --end-date 2024-12-31 \
  --model CNN
```

## Monitoring and Maintenance

### Connection Health Monitoring
```python
def check_database_health():
    """Check database connection and performance"""
    try:
        with DBManager() as db:
            # Test basic connectivity
            result = db.execute("SELECT 1")

            # Check recent data availability
            latest = db.execute("""
                SELECT table_name, MAX(time) as latest_time
                FROM (
                    SELECT 'btc_eur_5m' as table_name, MAX(time) as time FROM btc_eur_5m
                    UNION ALL
                    SELECT 'eth_eur_5m' as table_name, MAX(time) as time FROM eth_eur_5m
                ) t
                GROUP BY table_name
            """)

            return {"status": "healthy", "latest_data": latest}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}
```

### Performance Monitoring
```python
import time
from contextlib import contextmanager

@contextmanager
def monitor_query_time(query_name):
    """Monitor database query performance"""
    start_time = time.time()
    try:
        yield
    finally:
        duration = time.time() - start_time
        print(f"Query '{query_name}' took {duration:.2f} seconds")

# Usage
with monitor_query_time("load_training_data"):
    with DBManager() as db:
        df = db.select('btc_eur_5m', start_date, end_date)
```

## Troubleshooting

### Common Issues

#### Connection Refused
```bash
# Check if PostgreSQL is running
docker compose -f ../timeseriesdb/docker-compose.yaml ps

# Check network connectivity
docker network ls | grep timeseriesdb

# Test connection manually
docker compose exec tsforecastertraining python3 -c "
from database.dbmanager import DBManager
try:
    with DBManager() as db:
        print('Connection successful')
except Exception as e:
    print(f'Connection failed: {e}')
"
```

#### Slow Queries
```sql
-- Check query performance
EXPLAIN ANALYZE SELECT * FROM btc_eur_5m
WHERE time BETWEEN '2024-01-01' AND '2024-12-31';

-- Check index usage
SELECT schemaname, tablename, indexname, idx_tup_read, idx_tup_fetch
FROM pg_stat_user_indexes
WHERE tablename LIKE '%_5m';
```

#### Memory Issues
```python
# Use chunked loading for large datasets
def load_large_dataset(product, start_date, end_date):
    chunk_size = timedelta(days=7)  # Load week by week
    current_date = start_date

    while current_date < end_date:
        chunk_end = min(current_date + chunk_size, end_date)

        with DBManager() as db:
            chunk = db.select(product, current_date, chunk_end)
            yield chunk  # Process chunk immediately

        current_date = chunk_end
```

### Debug Commands
```bash
# Test database connection
docker compose exec tsforecastertraining python3 test_docker_db.py

# Check available products
docker compose exec tsforecastertraining python3 -c "
from database.dbmanager import get_available_products, DBManager
with DBManager() as db:
    products = get_available_products(db)
    for product, granularities in products.items():
        print(f'{product}: {granularities}')
"

# Verify data quality
docker compose exec tsforecastertraining python3 -c "
from database.dbmanager import DBManager
from datetime import datetime, timedelta
with DBManager() as db:
    end_date = datetime.now()
    start_date = end_date - timedelta(days=1)
    df = db.select('btc_eur_5m', start_date, end_date)
    print(f'Records: {len(df)}')
    print(f'Date range: {df.time.min()} to {df.time.max()}')
    print(f'Columns: {list(df.columns)}')
"
```

## Security Considerations

### Connection Security
- Use SSL/TLS connections in production
- Store credentials in environment variables
- Implement connection timeouts
- Use connection pooling to limit concurrent connections

### Data Access Control
```sql
-- Create read-only user for TSForecaster
CREATE USER tsforecaster_readonly WITH PASSWORD 'secure_password'; <!-- pragma: allowlist secret -->
GRANT CONNECT ON DATABASE tsforecaster TO tsforecaster_readonly;
GRANT USAGE ON SCHEMA public TO tsforecaster_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO tsforecaster_readonly;
```

### Audit Logging
```python
import logging

# Configure database access logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

class AuditedDBManager(DBManager):
    def select(self, table, start_date, end_date, **kwargs):
        logger = logging.getLogger(__name__)
        logger.info(f"Database access: table={table}, start={start_date}, end={end_date}")
        return super().select(table, start_date, end_date, **kwargs)
```

For more information:
- [Data Formats](../user-guide/data-formats.md) - Alternative data sources
- [Configuration](../user-guide/configuration.md) - Database configuration options
- [Architecture](architecture.md) - System architecture overview
