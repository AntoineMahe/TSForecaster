# Forcast Project TODO

## High Priority

### Data Pipeline Abstraction (Future Work)
**Issue**: Currently tightly coupled to timeseriesdb PostgreSQL implementation  
**Goal**: Allow users to bring their own data sources without modifying core code

**Requirements**:
- Abstract interface for data loading (e.g., `DataLoader` protocol/ABC)
- Support multiple backends:
  - PostgreSQL (current timeseriesdb)
  - CSV files
  - HDF5 files
  - Custom databases
  - Cloud storage (S3, GCS, etc.)
- Pluggable architecture via configuration

**Proposed Design**:
```python
# Abstract interface
class DataSource(ABC):
    @abstractmethod
    def load_data(self, product: str, start: datetime, end: datetime) -> pd.DataFrame:
        pass

    @abstractmethod
    def get_available_products(self) -> List[str]:
        pass

# Implementations
class PostgresDataSource(DataSource):  # Current timeseriesdb
    ...

class CSVDataSource(DataSource):  # For users with local files
    ...

class HDF5DataSource(DataSource):  # For legacy compatibility
    ...

# Configuration-based selection
data_source = DataSourceFactory.create(config)
```

**Benefits**:
- Users can use their own data without learning timeseriesdb
- Easy testing with mock data sources
- Backward compatibility with HDF5 files
- Framework becomes more general-purpose

**Related Files**:
- `database/dbmanager.py` (current implementation)
- `model/data_utils.py` (future abstraction layer)
- `training/reader.py` (needs refactoring)

**Priority**: Medium (after Phase 2 TF2 migration complete)

---

## Current Sprint

- [x] Migrate to timeseriesdb package
- [ ] Test Docker build and deployment
- [ ] Update model training code to use PostgreSQL
- [ ] Implement data pipeline: PostgreSQL → WindowGenerator → tf.data

## Backlog

- Data pipeline abstraction (see above)
- Multi-GPU training support
- Model checkpointing improvements
- Hyperparameter tuning automation
