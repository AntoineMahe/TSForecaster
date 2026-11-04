#!/usr/bin/env python3
"""
Unit tests for data source abstraction layer.

Tests verify that all data sources (Synthetic, PostgreSQL, CSV) correctly
implement the DataSource interface and provide consistent data formats.
"""

import shutil
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from data_sources import (  # noqa: E402
    CSVDataSource,
    DataSourceFactory,
    HDF5DataSource,
    PostgresDataSource,
    SyntheticDataSource,
)


class TestSyntheticDataSource(unittest.TestCase):
    """Test synthetic data source."""

    def setUp(self):
        """Create synthetic data source."""
        self.data_source = SyntheticDataSource(num_timesteps=1000)

    def test_available_patterns(self):
        """Test that all expected patterns are available."""
        products = self.data_source.get_available_products()

        expected_patterns = ["easy", "medium", "hard"]
        self.assertEqual(set(products), set(expected_patterns))

    def test_load_easy_pattern(self):
        """Test loading easy synthetic pattern."""
        df = self.data_source.load_data("easy")

        # Check shape
        self.assertEqual(len(df), 1000)
        self.assertEqual(len(df.columns), 5)

        # Check columns
        expected_cols = ["open", "high", "low", "close", "volume"]
        self.assertListEqual(list(df.columns), expected_cols)

        # Check index is datetime
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        self.assertEqual(df.index.name, "time")

    def test_load_medium_pattern(self):
        """Test loading medium synthetic pattern."""
        df = self.data_source.load_data("medium")

        self.assertEqual(len(df), 1000)
        self.assertEqual(len(df.columns), 5)

    def test_load_hard_pattern(self):
        """Test loading hard synthetic pattern."""
        df = self.data_source.load_data("hard")

        self.assertEqual(len(df), 1000)
        self.assertEqual(len(df.columns), 5)

    def test_unknown_pattern_raises_error(self):
        """Test that unknown pattern raises ValueError."""
        with self.assertRaises(ValueError) as context:
            self.data_source.load_data("unknown_pattern")

        self.assertIn("Unknown synthetic pattern", str(context.exception))

    def test_time_range(self):
        """Test get_time_range returns correct datetime range."""
        start_time, end_time = self.data_source.get_time_range("easy")

        # Check types
        self.assertIsInstance(start_time, pd.Timestamp)
        self.assertIsInstance(end_time, pd.Timestamp)

        # Check ordering
        self.assertLess(start_time, end_time)

        # Check matches loaded data
        df = self.data_source.load_data("easy")
        self.assertEqual(start_time, df.index.min())
        self.assertEqual(end_time, df.index.max())

    def test_time_filtering(self):
        """Test that time filtering works correctly."""
        # Get full data
        df_full = self.data_source.load_data("easy")

        # Filter to middle 50%
        start_time = df_full.index[250]
        end_time = df_full.index[750]

        df_filtered = self.data_source.load_data("easy", start_time, end_time)

        # Check filtered length
        self.assertLessEqual(len(df_filtered), 501)  # 750-250+1
        self.assertGreater(len(df_filtered), 400)  # Should be close

        # Check all timestamps within range
        self.assertGreaterEqual(df_filtered.index.min(), start_time)
        self.assertLessEqual(df_filtered.index.max(), end_time)

    def test_data_split(self):
        """Test chronological data splitting."""
        df = self.data_source.load_data("easy")

        train_df, val_df, test_df = self.data_source.split_data(
            df, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1
        )

        # Check splits sum to original
        total_len = len(train_df) + len(val_df) + len(test_df)
        self.assertEqual(total_len, len(df))

        # Check ratios approximately correct
        self.assertAlmostEqual(len(train_df) / len(df), 0.7, delta=0.01)
        self.assertAlmostEqual(len(val_df) / len(df), 0.2, delta=0.01)
        self.assertAlmostEqual(len(test_df) / len(df), 0.1, delta=0.01)

        # Check chronological ordering
        self.assertLess(train_df.index.max(), val_df.index.min())
        self.assertLess(val_df.index.max(), test_df.index.min())

    def test_caching(self):
        """Test that repeated loads use cache."""
        # Load twice
        df1 = self.data_source.load_data("easy")
        df2 = self.data_source.load_data("easy")

        # Should be identical (cache hit)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_timesteps(self):
        """Test creating source with different number of timesteps."""
        data_source_small = SyntheticDataSource(num_timesteps=100)
        df = data_source_small.load_data("easy")

        self.assertEqual(len(df), 100)


class TestPostgresDataSource(unittest.TestCase):
    """Test PostgreSQL data source."""

    @classmethod
    def setUpClass(cls):
        """Check if database is available."""
        try:
            cls.data_source = PostgresDataSource()
            products = cls.data_source.get_available_products()
            cls.db_available = len(products) > 0

            if cls.db_available:
                # Use first available product for testing
                cls.test_product = products[0] if products else None
        except Exception as e:
            cls.db_available = False
            cls.test_product = None
            print(f"\nWarning: PostgreSQL tests skipped - database not available ({e})")

    def setUp(self):
        """Skip tests if database not available."""
        if not self.db_available:
            self.skipTest("PostgreSQL database not available")

    def test_available_products(self):
        """Test that products are listed."""
        products = self.data_source.get_available_products()

        self.assertIsInstance(products, list)
        self.assertGreater(len(products), 0)

        # Each product should be a string
        for product in products:
            self.assertIsInstance(product, str)

    def test_load_data(self):
        """Test loading data from PostgreSQL."""
        if not self.test_product:
            self.skipTest("No test product available")

        # Get time range
        start_time, end_time = self.data_source.get_time_range(self.test_product)

        # Load subset of data
        mid_time = start_time + (end_time - start_time) / 2
        df = self.data_source.load_data(
            self.test_product, start_time=start_time, end_time=mid_time
        )

        # Check DataFrame format
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 0)

        # Check index is datetime
        self.assertIsInstance(df.index, pd.DatetimeIndex)

        # Check expected columns exist
        expected_cols = ["open", "high", "low", "close", "volume"]
        for col in expected_cols:
            self.assertIn(col, df.columns)

    def test_time_range(self):
        """Test get_time_range for PostgreSQL."""
        if not self.test_product:
            self.skipTest("No test product available")

        start_time, end_time = self.data_source.get_time_range(self.test_product)

        # Check types
        self.assertIsInstance(start_time, datetime)
        self.assertIsInstance(end_time, datetime)

        # Check ordering
        self.assertLess(start_time, end_time)

    def test_data_split(self):
        """Test data splitting on PostgreSQL data."""
        if not self.test_product:
            self.skipTest("No test product available")

        # Load small subset
        start_time, end_time = self.data_source.get_time_range(self.test_product)
        mid_time = start_time + (end_time - start_time) / 4

        df = self.data_source.load_data(self.test_product, start_time, mid_time)

        if len(df) < 100:
            self.skipTest("Not enough data for split test")

        train_df, val_df, test_df = self.data_source.split_data(
            df, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1
        )

        # Check chronological ordering
        self.assertLess(train_df.index.max(), val_df.index.min())
        self.assertLess(val_df.index.max(), test_df.index.min())


class TestCSVDataSource(unittest.TestCase):
    """Test CSV data source."""

    def setUp(self):
        """Create temporary directory with test CSV files."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        # Create test CSV file
        timestamps = pd.date_range("2020-01-01", periods=500, freq="5min")
        test_data = pd.DataFrame(
            {
                "time": timestamps,
                "open": np.random.randn(500) + 100,
                "high": np.random.randn(500) + 101,
                "low": np.random.randn(500) + 99,
                "close": np.random.randn(500) + 100,
                "volume": np.random.randn(500) + 1000,
            }
        )

        csv_file = self.temp_path / "test_product.csv"
        test_data.to_csv(csv_file, index=False)

        # Create data source
        self.data_source = CSVDataSource(data_dir=str(self.temp_path))

    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)

    def test_available_products(self):
        """Test that CSV files are listed as products."""
        products = self.data_source.get_available_products()

        self.assertIsInstance(products, list)
        self.assertIn("test_product", products)

    def test_load_data(self):
        """Test loading data from CSV."""
        df = self.data_source.load_data("test_product")

        # Check shape
        self.assertEqual(len(df), 500)
        self.assertEqual(len(df.columns), 5)

        # Check columns
        expected_cols = ["open", "high", "low", "close", "volume"]
        self.assertListEqual(list(df.columns), expected_cols)

        # Check index is datetime
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        self.assertEqual(df.index.name, "time")

    def test_time_range(self):
        """Test get_time_range for CSV."""
        start_time, end_time = self.data_source.get_time_range("test_product")

        # Check types
        self.assertIsInstance(start_time, pd.Timestamp)
        self.assertIsInstance(end_time, pd.Timestamp)

        # Check ordering
        self.assertLess(start_time, end_time)

    def test_time_filtering(self):
        """Test that time filtering works on CSV data."""
        df_full = self.data_source.load_data("test_product")

        # Filter to middle 50%
        start_time = df_full.index[125]
        end_time = df_full.index[375]

        df_filtered = self.data_source.load_data("test_product", start_time, end_time)

        # Check filtered length
        self.assertLessEqual(len(df_filtered), 251)  # 375-125+1
        self.assertGreater(len(df_filtered), 200)

        # Check all timestamps within range
        self.assertGreaterEqual(df_filtered.index.min(), start_time)
        self.assertLessEqual(df_filtered.index.max(), end_time)

    def test_missing_file_raises_error(self):
        """Test that missing CSV file raises ValueError."""
        with self.assertRaises(ValueError) as context:
            self.data_source.load_data("nonexistent_product")

        self.assertIn("CSV file not found", str(context.exception))

    def test_invalid_directory_raises_error(self):
        """Test that invalid directory raises ValueError."""
        with self.assertRaises(ValueError) as context:
            CSVDataSource(data_dir="/nonexistent/directory")

        self.assertIn("Data directory does not exist", str(context.exception))


class TestHDF5DataSource(unittest.TestCase):
    """Test HDF5 data source."""

    def setUp(self):
        """Create temporary directory with test HDF5 files."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        # Create test HDF5 file using h5py
        test_data = np.random.randn(500, 5) + [100, 101, 99, 100, 1000]

        h5_file = self.temp_path / "test_product.h5"
        with h5py.File(h5_file, "w") as f:
            f.create_dataset("train_X", data=test_data)

        # Create data source with h5py backend
        self.data_source_h5py = HDF5DataSource(
            data_dir=str(self.temp_path), use_pandas=False
        )

    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)

    def test_available_products(self):
        """Test that HDF5 files are listed as products."""
        products = self.data_source_h5py.get_available_products()

        self.assertIsInstance(products, list)
        self.assertIn("test_product", products)

    def test_load_data_h5py(self):
        """Test loading data from HDF5 using h5py."""
        df = self.data_source_h5py.load_data("test_product")

        # Check shape
        self.assertEqual(len(df), 500)
        self.assertEqual(len(df.columns), 5)

        # Check columns - generic feature names (domain-agnostic)
        expected_cols = [
            "feature_0",
            "feature_1",
            "feature_2",
            "feature_3",
            "feature_4",
        ]
        self.assertListEqual(list(df.columns), expected_cols)

        # Check index is datetime
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        self.assertEqual(df.index.name, "time")

    def test_load_data_pandas(self):
        """Test loading data from HDF5 using pandas."""
        # Create HDF5 file using pandas format
        test_data = pd.DataFrame(
            np.random.randn(500, 5) + [100, 101, 99, 100, 1000],
            columns=["open", "high", "low", "close", "volume"],
        )

        h5_file_pandas = self.temp_path / "test_pandas.h5"
        test_data.to_hdf(h5_file_pandas, key="train_X", mode="w")

        # Create data source with pandas backend
        data_source_pandas = HDF5DataSource(
            data_dir=str(self.temp_path), use_pandas=True
        )
        df = data_source_pandas.load_data("test_pandas")

        # Check shape
        self.assertEqual(len(df), 500)
        self.assertEqual(len(df.columns), 5)

    def test_time_range(self):
        """Test get_time_range for HDF5."""
        start_time, end_time = self.data_source_h5py.get_time_range("test_product")

        # Check types
        self.assertIsInstance(start_time, pd.Timestamp)
        self.assertIsInstance(end_time, pd.Timestamp)

        # Check ordering
        self.assertLess(start_time, end_time)

    def test_time_filtering(self):
        """Test that time filtering works on HDF5 data."""
        df_full = self.data_source_h5py.load_data("test_product")

        # Filter to middle 50%
        start_time = df_full.index[125]
        end_time = df_full.index[375]

        df_filtered = self.data_source_h5py.load_data(
            "test_product", start_time, end_time
        )

        # Check filtered length
        self.assertLessEqual(len(df_filtered), 251)  # 375-125+1
        self.assertGreater(len(df_filtered), 200)

        # Check all timestamps within range
        self.assertGreaterEqual(df_filtered.index.min(), start_time)
        self.assertLessEqual(df_filtered.index.max(), end_time)

    def test_missing_file_raises_error(self):
        """Test that missing HDF5 file raises ValueError when no files exist."""
        # Create an empty temporary directory with no HDF5 files
        empty_temp_dir = tempfile.mkdtemp()
        try:
            data_source_empty = HDF5DataSource(
                data_dir=empty_temp_dir, use_pandas=False
            )
            with self.assertRaises(ValueError) as context:
                data_source_empty.load_data("nonexistent_product")

            self.assertIn("HDF5 file not found", str(context.exception))
        finally:
            shutil.rmtree(empty_temp_dir)

    def test_invalid_directory_raises_error(self):
        """Test that invalid directory raises ValueError."""
        with self.assertRaises(ValueError) as context:
            HDF5DataSource(data_dir="/nonexistent/directory")

        self.assertIn("Data directory does not exist", str(context.exception))

    def test_data_split(self):
        """Test data splitting on HDF5 data."""
        df = self.data_source_h5py.load_data("test_product")

        train_df, val_df, test_df = self.data_source_h5py.split_data(
            df, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1
        )

        # Check chronological ordering
        self.assertLess(train_df.index.max(), val_df.index.min())
        self.assertLess(val_df.index.max(), test_df.index.min())

    def test_different_column_counts(self):
        """Test HDF5 with different number of columns."""
        # Create file with 3 columns
        test_data_3col = np.random.randn(100, 3)
        h5_file_3col = self.temp_path / "test_3col.h5"
        with h5py.File(h5_file_3col, "w") as f:
            f.create_dataset("train_X", data=test_data_3col)

        df = self.data_source_h5py.load_data("test_3col")

        # Should have 3 columns with generic names
        self.assertEqual(len(df.columns), 3)
        expected_cols = ["feature_0", "feature_1", "feature_2"]
        self.assertListEqual(list(df.columns), expected_cols)

        # Create file with 7 columns
        test_data_7col = np.random.randn(100, 7)
        h5_file_7col = self.temp_path / "test_7col.h5"
        with h5py.File(h5_file_7col, "w") as f:
            f.create_dataset("train_X", data=test_data_7col)

        df = self.data_source_h5py.load_data("test_7col")

        # Should have 7 columns with generic names (domain-agnostic)
        self.assertEqual(len(df.columns), 7)
        expected_cols = [
            "feature_0",
            "feature_1",
            "feature_2",
            "feature_3",
            "feature_4",
            "feature_5",
            "feature_6",
        ]
        self.assertListEqual(list(df.columns), expected_cols)


class TestDataSourceFactory(unittest.TestCase):
    """Test data source factory."""

    def setUp(self):
        """Create temporary directory for tests."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_create_postgres_source(self):
        """Test factory creates PostgreSQL source."""
        config = Config(
            data=DataConfig(product="btc_eur_5m", source_type="postgres"),
            model=ModelConfig(model_type="MLP"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        data_source = DataSourceFactory.create(config)

        self.assertIsInstance(data_source, PostgresDataSource)

    def test_create_synthetic_source(self):
        """Test factory creates synthetic source."""
        config = Config(
            data=DataConfig(
                product="easy", source_type="synthetic", num_timesteps=1000
            ),
            model=ModelConfig(model_type="MLP"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        data_source = DataSourceFactory.create(config)

        self.assertIsInstance(data_source, SyntheticDataSource)
        self.assertEqual(data_source.num_timesteps, 1000)

    def test_create_csv_source(self):
        """Test factory creates CSV source."""
        config = Config(
            data=DataConfig(
                product="test", source_type="csv", data_dir=str(self.temp_path)
            ),
            model=ModelConfig(model_type="MLP"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        data_source = DataSourceFactory.create(config)

        self.assertIsInstance(data_source, CSVDataSource)
        self.assertEqual(data_source.data_dir, self.temp_path)

    def test_create_hdf5_source(self):
        """Test factory creates HDF5 source."""
        config = Config(
            data=DataConfig(
                product="test",
                source_type="hdf5",
                data_dir=str(self.temp_path),
                use_pandas=False,
            ),
            model=ModelConfig(model_type="MLP"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        data_source = DataSourceFactory.create(config)

        self.assertIsInstance(data_source, HDF5DataSource)
        self.assertEqual(data_source.data_dir, self.temp_path)
        self.assertEqual(data_source.use_pandas, False)

    def test_create_h5_source_alias(self):
        """Test factory accepts 'h5' as alias for 'hdf5'."""
        config = Config(
            data=DataConfig(
                product="test",
                source_type="h5",  # Alias for hdf5
                data_dir=str(self.temp_path),
            ),
            model=ModelConfig(model_type="MLP"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        data_source = DataSourceFactory.create(config)

        self.assertIsInstance(data_source, HDF5DataSource)

    def test_unknown_source_type_raises_error(self):
        """Test that unknown source type raises ValueError."""
        config = Config(
            data=DataConfig(product="test", source_type="unknown_type"),
            model=ModelConfig(model_type="MLP"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        with self.assertRaises(ValueError) as context:
            DataSourceFactory.create(config)

        self.assertIn("Unknown data source type", str(context.exception))


class TestDataSourceInterface(unittest.TestCase):
    """Test that all data sources implement the interface correctly."""

    def test_synthetic_implements_interface(self):
        """Test SyntheticDataSource implements all abstract methods."""
        source = SyntheticDataSource(num_timesteps=100)

        # Check all methods exist and are callable
        self.assertTrue(callable(source.load_data))
        self.assertTrue(callable(source.get_available_products))
        self.assertTrue(callable(source.get_time_range))
        self.assertTrue(callable(source.split_data))

    def test_postgres_implements_interface(self):
        """Test PostgresDataSource implements all abstract methods."""
        source = PostgresDataSource()

        # Check all methods exist and are callable
        self.assertTrue(callable(source.load_data))
        self.assertTrue(callable(source.get_available_products))
        self.assertTrue(callable(source.get_time_range))
        self.assertTrue(callable(source.split_data))

    def test_csv_implements_interface(self):
        """Test CSVDataSource implements all abstract methods."""
        temp_dir = tempfile.mkdtemp()
        try:
            source = CSVDataSource(data_dir=temp_dir)

            # Check all methods exist and are callable
            self.assertTrue(callable(source.load_data))
            self.assertTrue(callable(source.get_available_products))
            self.assertTrue(callable(source.get_time_range))
            self.assertTrue(callable(source.split_data))
        finally:
            shutil.rmtree(temp_dir)

    def test_hdf5_implements_interface(self):
        """Test HDF5DataSource implements all abstract methods."""
        temp_dir = tempfile.mkdtemp()
        try:
            source = HDF5DataSource(data_dir=temp_dir, use_pandas=False)

            # Check all methods exist and are callable
            self.assertTrue(callable(source.load_data))
            self.assertTrue(callable(source.get_available_products))
            self.assertTrue(callable(source.get_time_range))
            self.assertTrue(callable(source.split_data))
        finally:
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    print("=" * 70)
    print("Data Source Abstraction Tests")
    print("=" * 70)
    print("\nThese tests verify that all data sources correctly implement")
    print("the DataSource interface and provide consistent data formats.")
    print("\n" + "=" * 70 + "\n")

    unittest.main(verbosity=2)
