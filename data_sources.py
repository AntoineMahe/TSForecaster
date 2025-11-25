#!/usr/bin/env python3
"""
Data source abstraction layer.

Allows pluggable data backends (PostgreSQL, CSV, synthetic, etc.)
without modifying core training code.
"""

from abc import ABC, abstractmethod
from typing import Tuple, List, Optional
from datetime import datetime
from pathlib import Path
import logging

import pandas as pd
import numpy as np
import h5py

from database.dbmanager import DBManager, get_training_data, get_available_products
from tests.synthetic_data import create_easy_pattern, create_medium_pattern, create_hard_pattern


logger = logging.getLogger(__name__)


class DataSource(ABC):
    """Abstract interface for data loading."""

    @abstractmethod
    def load_data(
        self,
        product: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Load raw data for a product/time range.

        Args:
            product: Product identifier
            start_time: Start timestamp (None = from beginning)
            end_time: End timestamp (None = to end)

        Returns:
            DataFrame with columns matching expected features and datetime index
        """
        pass

    @abstractmethod
    def get_available_products(self) -> List[str]:
        """List available data products."""
        pass

    @abstractmethod
    def get_time_range(self, product: str) -> Tuple[datetime, datetime]:
        """Get available time range for a product."""
        pass

    def split_data(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.7,
        val_ratio: float = 0.2,
        test_ratio: float = 0.1
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data chronologically into train/val/test.

        Args:
            df: Full dataset
            train_ratio, val_ratio, test_ratio: Split ratios

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"

        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]

        logger.info(f"Split data: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

        return train_df, val_df, test_df


class PostgresDataSource(DataSource):
    """PostgreSQL data source via timeseriesdb package."""

    def __init__(self):
        """Initialize PostgreSQL connection."""
        self.db_manager = None
        logger.info("PostgreSQL data source initialized")

    def load_data(
        self,
        product: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Load data from PostgreSQL."""
        with DBManager() as db:
            # Get time range if not specified
            if start_time is None or end_time is None:
                first, last = db.getTimeWindow(product)
                start_time = start_time or first
                end_time = end_time or last

            # Load data
            df = db.select(product, start_time, end_time)

        logger.info(f"Loaded {len(df)} rows from PostgreSQL table '{product}'")
        return df

    def get_available_products(self) -> List[str]:
        """List available PostgreSQL tables."""
        with DBManager() as db:
            products = get_available_products(db)
            # Flatten dict to list of table names
            product_list = []
            for product, granularities in products.items():
                for gran in granularities:
                    product_list.append(f"{product}_{gran}")
            return product_list

    def get_time_range(self, product: str) -> Tuple[datetime, datetime]:
        """Get time range from PostgreSQL."""
        with DBManager() as db:
            return db.getTimeWindow(product)


class SyntheticDataSource(DataSource):
    """Synthetic sinusoidal data source for testing."""

    PATTERNS = {
        'easy': create_easy_pattern,
        'medium': create_medium_pattern,
        'hard': create_hard_pattern,
    }

    FEATURE_NAMES = ['open', 'high', 'low', 'close', 'volume']

    def __init__(self, num_timesteps: int = 10000):
        """
        Initialize synthetic data source.

        Args:
            num_timesteps: Number of timesteps to generate per pattern
        """
        self.num_timesteps = num_timesteps
        self._cache = {}  # Cache generated data
        logger.info(f"Synthetic data source initialized ({num_timesteps} timesteps)")

    def load_data(
        self,
        product: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Load synthetic data.

        Args:
            product: Pattern name ('easy', 'medium', 'hard')
            start_time, end_time: Ignored for synthetic data

        Returns:
            DataFrame with synthetic sinusoidal data
        """
        if product not in self.PATTERNS:
            raise ValueError(
                f"Unknown synthetic pattern: {product}. "
                f"Available: {list(self.PATTERNS.keys())}"
            )

        # Check cache
        if product not in self._cache:
            # Generate data
            generator_fn = self.PATTERNS[product]
            data = generator_fn(self.num_timesteps)

            # Create DataFrame with datetime index
            timestamps = pd.date_range(
                start='2020-01-01',
                periods=self.num_timesteps,
                freq='5min'  # Same as real data
            )

            df = pd.DataFrame(data, columns=self.FEATURE_NAMES, index=timestamps)
            df.index.name = 'time'

            self._cache[product] = df
            logger.info(f"Generated synthetic '{product}' pattern: {len(df)} timesteps")

        df = self._cache[product]

        # Apply time filtering if specified
        if start_time is not None:
            df = df[df.index >= start_time]
        if end_time is not None:
            df = df[df.index <= end_time]

        return df

    def get_available_products(self) -> List[str]:
        """List available synthetic patterns."""
        return list(self.PATTERNS.keys())

    def get_time_range(self, product: str) -> Tuple[datetime, datetime]:
        """Get time range for synthetic data."""
        df = self.load_data(product)
        return df.index.min(), df.index.max()


class CSVDataSource(DataSource):
    """CSV file data source."""

    def __init__(self, data_dir: str):
        """
        Initialize CSV data source.

        Args:
            data_dir: Directory containing CSV files (one per product)
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise ValueError(f"Data directory does not exist: {data_dir}")

        logger.info(f"CSV data source initialized: {data_dir}")

    def load_data(
        self,
        product: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Load data from CSV file."""
        csv_file = self.data_dir / f"{product}.csv"

        if not csv_file.exists():
            raise ValueError(f"CSV file not found: {csv_file}")

        # Read CSV with datetime index
        df = pd.read_csv(csv_file, parse_dates=['time'], index_col='time')

        # Apply time filtering
        if start_time is not None:
            df = df[df.index >= start_time]
        if end_time is not None:
            df = df[df.index <= end_time]

        logger.info(f"Loaded {len(df)} rows from CSV '{csv_file.name}'")
        return df

    def get_available_products(self) -> List[str]:
        """List available CSV files."""
        return [f.stem for f in self.data_dir.glob("*.csv")]

    def get_time_range(self, product: str) -> Tuple[datetime, datetime]:
        """Get time range from CSV."""
        df = pd.read_csv(
            self.data_dir / f"{product}.csv",
            parse_dates=['time'],
            index_col='time'
        )
        return df.index.min(), df.index.max()


class HDF5DataSource(DataSource):
    """HDF5 file data source (compatible with Deep-Model-Identification-Toolbox format)."""

    def __init__(self, data_dir: str, use_pandas: bool = True):
        """
        Initialize HDF5 data source.

        Args:
            data_dir: Directory containing HDF5 files (one per product)
            use_pandas: If True, use pandas.read_hdf(); if False, use h5py directly
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise ValueError(f"Data directory does not exist: {data_dir}")

        self.use_pandas = use_pandas
        logger.info(f"HDF5 data source initialized: {data_dir} (pandas={use_pandas})")

    def _read_h5_file(self, file_path: Path) -> np.ndarray:
        """
        Read HDF5 file and return numpy array.

        Args:
            file_path: Path to .h5 file

        Returns:
            Numpy array of data
        """
        if self.use_pandas:
            # Use pandas (supports more formats)
            df = pd.read_hdf(file_path, key="train_X", mode='r')
            return df.to_numpy()
        else:
            # Use h5py directly (faster for simple arrays)
            with h5py.File(file_path, 'r') as f:
                # Try common keys
                for key in ['train_X', 'data', 'dataset']:
                    if key in f:
                        return np.array(f[key])
                # If no known key, use first dataset
                first_key = list(f.keys())[0]
                logger.warning(f"Using first key '{first_key}' from HDF5 file")
                return np.array(f[first_key])

    def load_data(
        self,
        product: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Load data from HDF5 file.

        Args:
            product: Product name (HDF5 filename without extension)
            start_time, end_time: Optional time filtering (row-based indexing)

        Returns:
            DataFrame with time-series data
        """
        h5_file = self.data_dir / f"{product}.h5"

        if not h5_file.exists():
            raise ValueError(f"HDF5 file not found: {h5_file}")

        # Read data
        data = self._read_h5_file(h5_file)

        # Create timestamps (assuming regular intervals starting from 2020-01-01)
        # In practice, if timestamps are in the file, we should extract them
        timestamps = pd.date_range(
            start='2020-01-01',
            periods=len(data),
            freq='5min'  # Default frequency
        )

        # Assume columns are: [open, high, low, close, volume] or similar
        # If data has more/fewer columns, adjust accordingly
        if data.shape[1] >= 5:
            columns = ['open', 'high', 'low', 'close', 'volume']
            # If more columns, use first 5 or add generic names
            if data.shape[1] > 5:
                columns += [f'feature_{i}' for i in range(5, data.shape[1])]
        else:
            # Fewer than 5 columns, use generic names
            columns = [f'feature_{i}' for i in range(data.shape[1])]

        df = pd.DataFrame(data, columns=columns[:data.shape[1]], index=timestamps)
        df.index.name = 'time'

        # Apply time filtering if specified (row-based)
        if start_time is not None:
            df = df[df.index >= start_time]
        if end_time is not None:
            df = df[df.index <= end_time]

        logger.info(f"Loaded {len(df)} rows from HDF5 '{h5_file.name}'")
        return df

    def get_available_products(self) -> List[str]:
        """List available HDF5 files."""
        return [f.stem for f in self.data_dir.glob("*.h5")]

    def get_time_range(self, product: str) -> Tuple[datetime, datetime]:
        """Get time range from HDF5."""
        df = self.load_data(product)
        return df.index.min(), df.index.max()


class DataSourceFactory:
    """Factory to create data sources from configuration."""

    @staticmethod
    def create(config) -> DataSource:
        """
        Create data source based on configuration.

        Args:
            config: Configuration object with data.source_type

        Returns:
            DataSource instance

        Raises:
            ValueError: If source_type is unknown
        """
        source_type = getattr(config.data, 'source_type', 'postgres')

        if source_type == 'postgres':
            return PostgresDataSource()

        elif source_type == 'synthetic':
            num_timesteps = getattr(config.data, 'num_timesteps', 10000)
            return SyntheticDataSource(num_timesteps=num_timesteps)

        elif source_type == 'csv':
            data_dir = getattr(config.data, 'data_dir', './data')
            return CSVDataSource(data_dir=data_dir)

        elif source_type == 'hdf5' or source_type == 'h5':
            data_dir = getattr(config.data, 'data_dir', './data')
            use_pandas = getattr(config.data, 'use_pandas', True)
            return HDF5DataSource(data_dir=data_dir, use_pandas=use_pandas)

        else:
            raise ValueError(
                f"Unknown data source type: {source_type}. "
                f"Available: postgres, synthetic, csv, hdf5"
            )
