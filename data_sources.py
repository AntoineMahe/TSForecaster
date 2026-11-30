#!/usr/bin/env python3
"""
Data source abstraction layer.

Allows pluggable data backends (PostgreSQL, CSV, synthetic, etc.)
without modifying core training code.
"""

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from database.dbmanager import DBManager, get_available_products
from tests.synthetic_data import (
    create_easy_pattern,
    create_hard_pattern,
    create_medium_pattern,
)

logger = logging.getLogger(__name__)


class DataSource(ABC):
    """Abstract interface for data loading."""

    @abstractmethod
    def load_data(
        self,
        product: str,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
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
    def get_available_products(self) -> list[str]:
        """List available data products."""
        pass

    @abstractmethod
    def get_time_range(self, product: str) -> tuple[datetime, datetime]:
        """Get available time range for a product."""
        pass

    def split_data(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.7,
        val_ratio: float = 0.2,
        test_ratio: float = 0.1,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data chronologically into train/val/test.

        Args:
            df: Full dataset
            train_ratio, val_ratio, test_ratio: Split ratios

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
            "Ratios must sum to 1.0"
        )

        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]

        logger.info(
            f"Split data: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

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
        start_time: datetime | None = None,
        end_time: datetime | None = None,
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

    def get_available_products(self) -> list[str]:
        """List available PostgreSQL tables."""
        with DBManager() as db:
            products = get_available_products(db)
            # Flatten dict to list of table names
            product_list = []
            for product, granularities in products.items():
                for gran in granularities:
                    product_list.append(f"{product}_{gran}")
            return product_list

    def get_time_range(self, product: str) -> tuple[datetime, datetime]:
        """Get time range from PostgreSQL."""
        with DBManager() as db:
            return db.getTimeWindow(product)


class SyntheticDataSource(DataSource):
    """Synthetic sinusoidal data source for testing."""

    PATTERNS = {
        "easy": create_easy_pattern,
        "medium": create_medium_pattern,
        "hard": create_hard_pattern,
    }

    FEATURE_NAMES = ["open", "high", "low", "close", "volume"]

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
        start_time: datetime | None = None,
        end_time: datetime | None = None,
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
                start="2020-01-01",
                periods=self.num_timesteps,
                freq="5min",  # Same as real data
            )

            df = pd.DataFrame(data, columns=self.FEATURE_NAMES, index=timestamps)
            df.index.name = "time"

            self._cache[product] = df
            logger.info(f"Generated synthetic '{product}' pattern: {len(df)} timesteps")

        df = self._cache[product]

        # Apply time filtering if specified
        if start_time is not None:
            df = df[df.index >= start_time]
        if end_time is not None:
            df = df[df.index <= end_time]

        return df

    def get_available_products(self) -> list[str]:
        """List available synthetic patterns."""
        return list(self.PATTERNS.keys())

    def get_time_range(self, product: str) -> tuple[datetime, datetime]:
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
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> pd.DataFrame:
        """Load data from CSV file."""
        csv_file = self.data_dir / f"{product}.csv"

        if not csv_file.exists():
            raise ValueError(f"CSV file not found: {csv_file}")

        # Read CSV with datetime index
        df = pd.read_csv(csv_file, parse_dates=["time"], index_col="time")

        # Apply time filtering
        if start_time is not None:
            df = df[df.index >= start_time]
        if end_time is not None:
            df = df[df.index <= end_time]

        logger.info(f"Loaded {len(df)} rows from CSV '{csv_file.name}'")
        return df

    def get_available_products(self) -> list[str]:
        """List available CSV files."""
        return [f.stem for f in self.data_dir.glob("*.csv")]

    def get_time_range(self, product: str) -> tuple[datetime, datetime]:
        """Get time range from CSV."""
        df = pd.read_csv(
            self.data_dir / f"{product}.csv", parse_dates=["time"], index_col="time"
        )
        return df.index.min(), df.index.max()


class HDF5DataSource(DataSource):
    """HDF5 file data source (compatible with Deep-Model-Identification-Toolbox
    format)."""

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
            # Try pandas first (supports pandas table format)
            try:
                df = pd.read_hdf(file_path, key="train_X", mode="r")
                return df.to_numpy()
            except (TypeError, KeyError):
                # Not a pandas table, fall back to h5py
                logger.debug("Pandas read failed, falling back to h5py")
                pass

        # Use h5py directly (works for raw datasets)
        with h5py.File(file_path, "r") as f:
            # Try common keys
            for key in ["train_X", "data", "dataset"]:
                if key in f:
                    return np.array(f[key])
            # If no known key, use first dataset
            first_key = list(f.keys())[0]
            logger.warning(f"Using first key '{first_key}' from HDF5 file")
            return np.array(f[first_key])

    def load_data(
        self,
        product: str,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> pd.DataFrame:
        """
        Load data from HDF5 file.

        Args:
            product: Product name (HDF5 filename without extension)
            start_time, end_time: Optional time filtering (row-based indexing)

        Returns:
            DataFrame with time-series data
        """
        # Try multiple filename patterns
        # 1. Exact product name as filename (e.g., "final_data" -> "final_data.h5")
        h5_file = self.data_dir / f"{product}.h5"

        # 2. If not found, try "final_data.h5" (RSS paper convention)
        if not h5_file.exists():
            h5_file = self.data_dir / "final_data.h5"

        # 3. If still not found, look for any .h5 file in directory.
        # WARNING-level: silent first-match was the root cause of the JINT
        # v1 reproduction bug, where a 9-trajectory test fixture was
        # picked up instead of the real session HDF5.
        if not h5_file.exists():
            h5_files = list(self.data_dir.glob("*.h5"))
            if h5_files:
                h5_file = h5_files[0]
                logger.warning(
                    "HDF5 fallback: product=%r and final_data.h5 not found in %s; "
                    "using first matching *.h5 = %s. Consider naming the file %s.h5.",
                    product,
                    self.data_dir,
                    h5_file.name,
                    product,
                )

        if not h5_file.exists():
            raise ValueError(f"HDF5 file not found: {h5_file}")

        # Read data
        data = self._read_h5_file(h5_file)

        # Create timestamps (assuming regular intervals starting from 2020-01-01)
        # In practice, if timestamps are in the file, we should extract them
        timestamps = pd.date_range(
            start="2020-01-01",
            periods=len(data),
            freq="5min",  # Default frequency
        )

        # Use generic column names - domain-agnostic
        # Users specify meaningful names in config.data.features
        columns = [f"feature_{i}" for i in range(data.shape[1])]

        df = pd.DataFrame(data, columns=columns[: data.shape[1]], index=timestamps)
        df.index.name = "time"

        # Apply time filtering if specified (row-based)
        if start_time is not None:
            df = df[df.index >= start_time]
        if end_time is not None:
            df = df[df.index <= end_time]

        logger.info(f"Loaded {len(df)} rows from HDF5 '{h5_file.name}'")
        return df

    def get_available_products(self) -> list[str]:
        """List available HDF5 files."""
        return [f.stem for f in self.data_dir.glob("*.h5")]

    def get_time_range(self, product: str) -> tuple[datetime, datetime]:
        """Get time range from HDF5."""
        df = self.load_data(product)
        return df.index.min(), df.index.max()


class RSSBoatDataSource(DataSource):
    """RSS boat data source (specialized for RSS paper format).

    Handles RSS boat telemetry data with specific preprocessing:
    - Raw data: (samples, 1125) where 1125 = 125 timesteps × 9 features
    - unitSize = 9: [time, vx, vy, v_lin, v_rot, wide_space, cmd.linear.x,
    cmd.angular.z, rc]
    - Extract indices [3,4,6,7]: [v_lin, v_rot, cmd.linear.x, cmd.angular.z]
    - Create sliding windows from 125 timesteps
    - Output: velocity predictions [v_lin, v_rot]
    """

    FEATURE_INDICES = [3, 4, 6, 7]  # v_lin, v_rot, cmd.linear.x, cmd.angular.z
    OUTPUT_INDICES = [0, 1]  # v_lin, v_rot (indices in extracted features)
    FEATURE_NAMES = ["v_lin", "v_rot", "cmd_linear_x", "cmd_angular_z"]
    OUTPUT_NAMES = ["v_lin", "v_rot"]
    UNIT_SIZE = 9  # Features per timestep in raw data

    def __init__(self, data_dir: str, history_length: int = 125):
        """
        Initialize RSS boat data source.

        Args:
            data_dir: Directory containing final_data.h5
            history_length: Number of timesteps in each sample (default: 125)
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise ValueError(f"Data directory does not exist: {data_dir}")

        self.history_length = history_length
        self._cache = {}
        logger.info(
            f"RSS boat data source initialized: {data_dir} (history={history_length})"
        )

    def _read_and_reshape(self, file_path: Path) -> np.ndarray:
        """
        Read HDF5 file and reshape to (samples, timesteps, features).

        Args:
            file_path: Path to final_data.h5

        Returns:
            Reshaped array (samples, history_length, UNIT_SIZE)
        """
        # Read raw data
        with h5py.File(file_path, "r") as f:
            # Try common keys
            for key in ["train_X", "data", "dataset"]:
                if key in f:
                    data = np.array(f[key])
                    break
            else:
                # Use first dataset
                first_key = list(f.keys())[0]
                logger.warning(f"Using first key '{first_key}' from HDF5 file")
                data = np.array(f[first_key])

        logger.info(f"Raw data shape: {data.shape}")

        # Reshape from (samples, history_length * UNIT_SIZE) to (samples,
        # history_length, UNIT_SIZE)
        if len(data.shape) == 2:
            expected_features = self.history_length * self.UNIT_SIZE
            if data.shape[1] != expected_features:
                raise ValueError(
                    f"Expected {expected_features} features "
                    f"(={self.history_length}×{self.UNIT_SIZE}), "
                    f"got {data.shape[1]}"
                )
            data = data.reshape(-1, self.history_length, self.UNIT_SIZE)
            logger.info(f"Reshaped to: {data.shape}")

        return data

    def _extract_features(self, data: np.ndarray) -> np.ndarray:
        """
        Extract relevant features from raw data.

        Args:
            data: Raw data (samples, timesteps, UNIT_SIZE)

        Returns:
            Extracted features (samples, timesteps, len(FEATURE_INDICES))
        """
        # Extract indices [3,4,6,7]: [v_lin, v_rot, cmd.linear.x, cmd.angular.z]
        extracted = data[:, :, self.FEATURE_INDICES]
        logger.info(
            f"Extracted features: {extracted.shape} (indices {self.FEATURE_INDICES})"
        )
        return extracted

    def load_data(
        self,
        product: str,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> pd.DataFrame:
        """
        Load RSS boat data and unfold into timeline format.

        The RSS data contains pre-split trajectories (125 timesteps each).
        We unfold these into a continuous timeline so our standard
        windowing pipeline can create train/val/test splits properly.

        Args:
            product: Product identifier (ignored - always loads final_data.h5)
            start_time, end_time: Optional time filtering (row-based)

        Returns:
            DataFrame with features as columns, timesteps as rows
        """
        # Find HDF5 file. Resolution order:
        # 1. data_dir/<session>/final_data.h5    (paper convention;
        # product='boat_<session>')
        #   2. data_dir/<product>/final_data.h5    (generic per-product subdir)
        #   3. data_dir/final_data.h5              (flat layout)
        #   4. first *.h5 in data_dir              (last-ditch fallback)
        session = product[len("boat_") :] if product.startswith("boat_") else product
        candidates = [
            self.data_dir / session / "final_data.h5",
            self.data_dir / product / "final_data.h5",
            self.data_dir / "final_data.h5",
        ]
        h5_file = next((c for c in candidates if c.exists()), None)
        if h5_file is None:
            h5_files = list(self.data_dir.glob("*.h5"))
            if not h5_files:
                raise ValueError(
                    f"HDF5 file not found for product={product!r}. "
                    f"Tried: {[str(c) for c in candidates]} and *.h5 glob in "
                    f"{self.data_dir}"
                )
            h5_file = h5_files[0]
            logger.warning(
                "Falling back to first *.h5 (%s) — product=%r did not match a session "
                "dir",
                h5_file.name,
                product,
            )
        logger.info("Using HDF5 file: %s", h5_file)

        # Check cache
        cache_key = f"{product}_{self.history_length}"
        if cache_key not in self._cache:
            # Read and reshape
            data = self._read_and_reshape(h5_file)

            # Extract features
            data = self._extract_features(data)
            # Shape: (samples=83416, timesteps=125, features=4)

            # Unfold trajectories into continuous timeline
            # Instead of keeping 125 timesteps per sample, concatenate all samples
            samples, timesteps, features = data.shape

            # Reshape from (samples, timesteps, features) to (samples*timesteps,
            # features)
            data_unfolded = data.reshape(-1, features)
            logger.info(
                f"Unfolded {samples} trajectories of {timesteps} timesteps into "
                f"{len(data_unfolded)} total timesteps"
            )

            # Create timestamps
            timestamps = pd.date_range(
                start="2020-01-01",
                periods=len(data_unfolded),
                freq="40ms",  # RSS paper uses 40ms sampling (25 Hz)
            )

            # Create DataFrame with simple feature names
            df = pd.DataFrame(
                data_unfolded, columns=self.FEATURE_NAMES, index=timestamps
            )
            df.index.name = "time"

            self._cache[cache_key] = df
            logger.info(
                f"Loaded RSS boat data: {len(df)} timesteps, {features} features "
                f"{self.FEATURE_NAMES}"
            )

        df = self._cache[cache_key]

        # Apply time filtering if specified
        if start_time is not None:
            df = df[df.index >= start_time]
        if end_time is not None:
            df = df[df.index <= end_time]

        return df

    def get_available_products(self) -> list[str]:
        """List available RSS boat datasets."""
        return ["boat_170303", "boat_data", "rss_boat"]

    def get_time_range(self, product: str) -> tuple[datetime, datetime]:
        """Get time range for RSS boat data."""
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
        source_type = getattr(config.data, "source_type", "postgres")

        if source_type == "postgres":
            return PostgresDataSource()

        elif source_type == "synthetic":
            num_timesteps = getattr(config.data, "num_timesteps", 10000)
            return SyntheticDataSource(num_timesteps=num_timesteps)

        elif source_type == "csv":
            data_dir = getattr(config.data, "data_dir", "./data")
            return CSVDataSource(data_dir=data_dir)

        elif source_type == "hdf5" or source_type == "h5":
            data_dir = getattr(config.data, "data_dir", "./data")
            use_pandas = getattr(config.data, "use_pandas", True)
            return HDF5DataSource(data_dir=data_dir, use_pandas=use_pandas)

        elif source_type == "rss" or source_type == "rss_boat":
            data_dir = getattr(config.data, "data_dir", None)
            if data_dir is None:
                raise ValueError("RSS boat data source requires --data-dir argument")
            # RSS boat data has 125 timesteps per sample (fixed)
            return RSSBoatDataSource(data_dir=data_dir, history_length=125)

        else:
            raise ValueError(
                f"Unknown data source type: {source_type}. "
                f"Available: postgres, synthetic, csv, hdf5, rss"
            )
