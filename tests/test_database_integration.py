#!/usr/bin/env python3
"""
Database Integration Tests

Tests connectivity to pytrading PostgreSQL database and
verifies that we can access existing cryptocurrency data.
"""

import logging
import sys
import unittest
from datetime import timedelta
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

try:
    from database.dbmanager import DBManager, get_available_products, get_training_data
except ImportError as e:
    print(f"ERROR: Cannot import from database.dbmanager: {e}")
    print("Make sure:")
    print("  1. timeseriesdb package is installed: pip install -e ../timeseriesdb")
    print(
        "  2. PostgreSQL is running: cd ../timeseriesdb && docker-compose up -d "
        "postgres"
    )
    sys.exit(1)


class TestDatabaseConnection(unittest.TestCase):
    """Test basic database connectivity."""

    @classmethod
    def setUpClass(cls):
        """Setup test environment - verify database connection."""
        cls.logger = logging.getLogger(__name__)
        cls.logger.info("Setting up database connection tests...")

        try:
            cls.db = DBManager()
            cls.logger.info("DBManager initialized successfully")
        except Exception as e:
            raise RuntimeError(
                f"Cannot connect to database: {e}\n"
                f"Make sure pytrading postgres is running:\n"
                f"  cd ../pytrading && docker-compose up -d postgres"
            ) from e

    @classmethod
    def tearDownClass(cls):
        """Cleanup after all tests."""
        if hasattr(cls, "db"):
            cls.db.close_connection()
            cls.logger.info("Database connection closed")

    def test_01_database_connection(self):
        """Test that we can connect to the database."""
        self.assertIsNotNone(self.db)
        self.logger.info("✓ Database connection established")

    def test_02_list_tables(self):
        """Test that we can list available tables."""
        tables = self.db.get_table_names()
        self.assertIsNotNone(tables)
        self.assertIsInstance(tables, list)
        self.assertGreater(len(tables), 0, "No tables found in database")
        self.logger.info(f"✓ Found {len(tables)} tables in database")
        self.logger.info(f"  Available tables: {tables[:10]}...")  # Show first 10

    def test_03_check_crypto_data_exists(self):
        """Test that cryptocurrency data tables exist."""
        tables = self.db.get_table_names()

        # Check for common crypto tables
        expected_products = ["btc_eur", "eth_eur", "ltc_eur"]
        expected_granularities = ["5m", "1h", "1d"]

        found_tables = []
        for product in expected_products:
            for granularity in expected_granularities:
                table_name = f"{product}_{granularity}"
                if table_name in tables:
                    found_tables.append(table_name)

        self.assertGreater(
            len(found_tables),
            0,
            "No cryptocurrency data tables found. Run pytrading data download scripts.",
        )
        self.logger.info(f"✓ Found {len(found_tables)} cryptocurrency tables")
        for table in found_tables:
            self.logger.info(f"  - {table}")


class TestDataRetrieval(unittest.TestCase):
    """Test data retrieval from existing tables."""

    @classmethod
    def setUpClass(cls):
        """Setup - find a table with data to test on."""
        cls.logger = logging.getLogger(__name__)
        cls.db = DBManager()

        # Find a table with data
        tables = cls.db.get_table_names()
        crypto_tables = [
            t for t in tables if any(crypto in t for crypto in ["btc", "eth", "ltc"])
        ]

        if not crypto_tables:
            raise RuntimeError("No cryptocurrency tables found for testing")

        cls.test_table = crypto_tables[0]
        cls.logger.info(f"Using table '{cls.test_table}' for data retrieval tests")

    @classmethod
    def tearDownClass(cls):
        """Cleanup."""
        cls.db.close_connection()

    def test_01_get_time_window(self):
        """Test getting time range of available data."""
        first_time, last_time = self.db.getTimeWindow(self.test_table)

        self.assertIsNotNone(first_time, "Could not get first timestamp")
        self.assertIsNotNone(last_time, "Could not get last timestamp")
        self.assertLess(first_time, last_time, "Invalid time range")

        self.logger.info(f"✓ Data range: {first_time} to {last_time}")
        self.logger.info(f"  Duration: {last_time - first_time}")

    def test_02_get_row_count(self):
        """Test getting row count."""
        count = self.db.get_row_count(self.test_table)
        self.assertIsNotNone(count)
        self.assertGreater(count, 0, "Table is empty")
        self.logger.info(f"✓ Table has {count:,} rows")

    def test_03_select_data(self):
        """Test selecting data from table."""
        # Get time window first
        first_time, last_time = self.db.getTimeWindow(self.test_table)

        # Get recent data (or whatever is available)
        end = last_time
        start = max(first_time, end - timedelta(days=7))  # Last 7 days or from start

        df = self.db.select(self.test_table, start, end)

        self.assertIsNotNone(df, "No data returned")
        self.assertGreater(len(df), 0, "DataFrame is empty")

        # Check expected columns
        expected_cols = ["low", "high", "open", "close", "volume"]
        for col in expected_cols:
            self.assertIn(col, df.columns, f"Missing column: {col}")

        self.logger.info(f"✓ Retrieved {len(df)} rows from {start} to {end}")
        self.logger.info(f"  Columns: {list(df.columns)}")
        self.logger.info(f"  Sample data:\n{df.head(3)}")


class TestForcastHelpers(unittest.TestCase):
    """Test TSForecaster-specific helper functions."""

    @classmethod
    def setUpClass(cls):
        """Setup."""
        cls.logger = logging.getLogger(__name__)
        cls.db = DBManager()

        # Find a table with data
        tables = cls.db.get_table_names()
        crypto_tables = [t for t in tables if "btc" in t.lower()]
        if not crypto_tables:
            raise RuntimeError("No BTC tables found")
        cls.test_table = crypto_tables[0]

    @classmethod
    def tearDownClass(cls):
        """Cleanup."""
        cls.db.close_connection()

    def test_01_get_training_data_split(self):
        """Test getting data split into train/val/test."""
        # Get available time window
        first_time, last_time = self.db.getTimeWindow(self.test_table)

        # Use recent 30 days or whatever is available
        end = last_time
        start = max(first_time, end - timedelta(days=30))

        train_df, val_df, test_df = get_training_data(
            self.db,
            self.test_table,
            start,
            end,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
        )

        self.assertIsNotNone(train_df, "Training data is None")
        self.assertIsNotNone(val_df, "Validation data is None")
        self.assertIsNotNone(test_df, "Test data is None")

        self.assertGreater(len(train_df), 0, "Training set is empty")
        self.assertGreater(len(val_df), 0, "Validation set is empty")
        self.assertGreater(len(test_df), 0, "Test set is empty")

        total = len(train_df) + len(val_df) + len(test_df)
        train_pct = len(train_df) / total
        val_pct = len(val_df) / total
        test_pct = len(test_df) / total

        self.logger.info("✓ Data split successfully")
        self.logger.info(f"  Train: {len(train_df)} rows ({train_pct:.1%})")
        self.logger.info(f"  Val:   {len(val_df)} rows ({val_pct:.1%})")
        self.logger.info(f"  Test:  {len(test_df)} rows ({test_pct:.1%})")

        # Verify chronological order
        self.assertLess(
            train_df.index[-1], val_df.index[0], "Training and validation sets overlap"
        )
        self.assertLess(
            val_df.index[-1], test_df.index[0], "Validation and test sets overlap"
        )
        self.logger.info("  ✓ Chronological split verified")

    def test_02_get_available_products(self):
        """Test getting available products and granularities."""
        products = get_available_products(self.db)

        self.assertIsNotNone(products)
        self.assertIsInstance(products, dict)
        self.assertGreater(len(products), 0, "No products found")

        self.logger.info(f"✓ Found {len(products)} products:")
        for product, granularities in products.items():
            self.logger.info(f"  {product}: {granularities}")


if __name__ == "__main__":
    print("=" * 70)
    print("Database Integration Tests")
    print("=" * 70)
    print("\nPrerequisites:")
    print("  1. timeseriesdb package installed: pip install -e ../timeseriesdb")
    print(
        "  2. PostgreSQL running: cd ../timeseriesdb && docker-compose up -d postgres"
    )
    print("  3. .env configured with database credentials")
    print("\n" + "=" * 70 + "\n")

    unittest.main(verbosity=2)
