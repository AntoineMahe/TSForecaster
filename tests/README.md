# Tests

Comprehensive test suite for the Forcast time-series forecasting framework.

## Test Organization

- `test_database_integration.py` - Database connection and data operations
- `test_data_loading_unit.py` - Data loading and WindowGenerator tests
- `test_model_training_unit.py` - Individual model architecture tests
- `test_forecasting_integration.py` - End-to-end training and prediction tests

## Prerequisites

1. **PostgreSQL database running**:
   ```bash
   docker-compose up -d postgres
   ```

2. **Test data available**:
   ```bash
   # Download cryptocurrency data
   cd ../pytrading/database
   python yfinance_data_dl.py -p BTC-EUR -s 2020-01-01 --multi
   python yfinance_data_dl.py -p ETH-EUR -s 2020-01-01 --multi
   ```

3. **Environment configured**:
   ```bash
   cp .env.example .env
   # Edit .env with your database credentials
   ```

4. **Dependencies installed**:
   ```bash
   pip install -r requirements.txt
   ```

## Running Tests

### All tests
```bash
python3 -m pytest tests/ -v
```

### Specific test file
```bash
python3 tests/test_database_integration.py
pytest tests/test_data_loading_unit.py -v
```

### Specific test class or method
```bash
pytest tests/test_model_training_unit.py::TestLSTM -v
pytest tests/test_forecasting_integration.py::TestEndToEnd::test_single_step_prediction -v
```

### With coverage
```bash
pytest tests/ --cov=. --cov-report=html
```

## Writing New Tests

Follow the unittest pattern from pytrading:

```python
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from database.dbmanager import DBManager

class TestMyFeature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Setup test environment once for all tests."""
        cls.db = DBManager()
        # Verify prerequisites

    def setUp(self):
        """Setup before each test."""
        pass

    def test_feature_works(self):
        """Test that feature works correctly."""
        result = my_feature()
        self.assertIsNotNone(result)
        self.assertEqual(result, expected)

    def tearDown(self):
        """Cleanup after each test."""
        pass

    @classmethod
    def tearDownClass(cls):
        """Cleanup after all tests."""
        cls.db.close_connection()

if __name__ == '__main__':
    unittest.main()
```

## Troubleshooting

### Database connection fails
- Check PostgreSQL is running: `docker-compose ps`
- Verify .env credentials match docker-compose.yaml
- Check network: `docker network ls`

### Test data not found
- Run data download scripts from pytrading
- Verify tables exist: `psql -U forcast_user -d forcast -c "\dt"`

### Import errors
- Ensure you're running from project root
- Check PYTHONPATH includes project directory
- Verify all __init__.py files exist
