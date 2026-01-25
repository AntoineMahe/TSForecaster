#!/usr/bin/env python3
"""
Multi-Granularity Data Pipeline for Time-Series Forecasting.

Loads and synchronizes data from multiple timeframes (5m, 15m, 1h) to enable
hierarchical multi-resolution modeling where different attention heads can
process different temporal granularities.
"""

import tensorflow as tf
import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional, List, Dict
from datetime import datetime

from data_sources import DataSource, DataSourceFactory
from kfold import KFoldSplitter


logger = logging.getLogger(__name__)


def compute_granularity_from_base(
    base_df: pd.DataFrame, target_granularity: str, base_granularity: str = "1m"
) -> pd.DataFrame:
    """
    Compute coarser granularity from finer base granularity using pandas resample.

    This function aggregates high-frequency OHLCV data into coarser intervals,
    enabling runtime multi-granularity without storing redundant data in the database.

    Args:
        base_df: DataFrame with OHLCV data at base granularity (must have datetime index)
        target_granularity: Target granularity ('5m', '1h', '1d', '4h', etc.)
        base_granularity: Base granularity of input data (default '1m')

    Returns:
        Resampled DataFrame at target granularity with proper OHLCV aggregation

    Example:
        >>> # Compute 1h candles from 1m candles
        >>> df_1h = compute_granularity_from_base(df_1m, '1h', '1m')
        >>> # Compute 1d candles from 1m candles
        >>> df_1d = compute_granularity_from_base(df_1m, '1d', '1m')

    Note:
        - Open: first value in period
        - High: maximum value in period
        - Low: minimum value in period
        - Close: last value in period
        - Volume: sum across period
    """
    # Ensure datetime index
    if not isinstance(base_df.index, pd.DatetimeIndex):
        if "time" in base_df.columns:
            base_df = base_df.set_index("time")
        else:
            raise ValueError(
                "DataFrame must have datetime index or 'time' column. "
                f"Got index type: {type(base_df.index)}"
            )

    # If target equals base, return copy
    if target_granularity == base_granularity:
        logger.info(
            f"Target granularity {target_granularity} equals base {base_granularity}, returning copy"
        )
        return base_df.copy()

    # Resample with proper OHLCV aggregation
    logger.info(
        f"Resampling from {base_granularity} to {target_granularity}: {len(base_df)} -> ...",
    )
    resampled = (
        base_df.resample(target_granularity)
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna()
    )  # Remove incomplete candles at boundaries

    logger.info(
        f"  Resampled: {len(base_df)} ({base_granularity}) -> {len(resampled)} ({target_granularity})"
    )

    return resampled


class MultiGranularityDataPipeline:
    """
    Pipeline to load and synchronize multi-granularity time-series data.

    Loads data from multiple granularities (e.g., 5m, 15m, 1h) and synchronizes
    them to a common timeline. Each granularity provides historical context at
    different time scales for improved forecasting.

    Example:
        At time T:
        - 5m:  [T-45m, T-40m, ..., T-5m, T] (10 steps = 50 min)
        - 15m: [T-135m, T-120m, ..., T-15m, T] (10 steps = 2.5 hours)
        - 1h:  [T-9h, T-8h, ..., T-1h, T] (10 steps = 10 hours)

        Predict: Next 5 steps at base granularity (5m)
    """

    def __init__(self, config, data_source: Optional[DataSource] = None):
        """
        Initialize multi-granularity pipeline.

        Args:
            config: Configuration object with multi-granularity parameters
            data_source: Optional DataSource instance
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Use provided data_source or create from config
        self.data_source = data_source or DataSourceFactory.create(config)

        # Multi-granularity configuration
        self.granularities = config.data.granularities  # ['5m', '15m', '1h']
        self.base_granularity = self.granularities[0]  # Finest granularity (5m)
        self.steps_per_granularity = (
            config.data.steps_per_granularity
        )  # {5m: 10, 15m: 10, 1h: 10}

        # Base product name (without granularity suffix)
        self.product_base = config.data.product.rsplit("_", 1)[
            0
        ]  # 'btc_eur_5m' -> 'btc_eur'

        # Normalization statistics (computed on training data, per granularity)
        self.normalization_stats = {}  # {granularity: {'mean': array, 'std': array}}

        # Timestamps for visualization
        self.train_timestamps = None
        self.val_timestamps = None
        self.test_timestamps = None

        self.logger.info(
            f"Initialized multi-granularity pipeline for: {self.product_base}"
        )
        self.logger.info(f"Granularities: {self.granularities}")
        self.logger.info(f"Steps per granularity: {self.steps_per_granularity}")

    def load_data_from_db(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        test_idx: Optional[int] = None,
        val_idx: Optional[int] = None,
        compute_runtime: bool = False,
        base_granularity_for_computation: Optional[str] = None,
    ) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """
        Load and split data for each granularity.

        Supports two modes:
        1. Database mode (default): Load each granularity from separate DB tables
        2. Runtime computation mode: Load base granularity, compute others via resampling

        Args:
            start_time: Start timestamp
            end_time: End timestamp
            test_idx: Test fold index (k-fold CV)
            val_idx: Validation fold index (k-fold CV)
            compute_runtime: If True, compute granularities from base using pandas resample (default: False)
            base_granularity_for_computation: Base granularity to compute from (default: use first in self.granularities)

        Returns:
            Dict mapping granularity -> (train_df, val_df, test_df)

        Note:
            Runtime computation mode enables using 1m data to compute 1h, 1d without
            storing redundant data in database. Maintains backwards compatibility:
            compute_runtime=False preserves original behavior.
        """
        self.logger.info(f"Loading multi-granularity data for {self.product_base}")

        # Determine mode
        if compute_runtime:
            return self._load_with_runtime_computation(
                start_time,
                end_time,
                test_idx,
                val_idx,
                base_granularity_for_computation,
            )
        else:
            return self._load_from_database(start_time, end_time, test_idx, val_idx)

    def _load_from_database(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        test_idx: Optional[int] = None,
        val_idx: Optional[int] = None,
    ) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """
        ORIGINAL MODE: Load each granularity from separate database tables.

        This is the original implementation, preserved for backwards compatibility.
        """
        self.logger.info("Database mode: Loading each granularity from separate tables")

        all_granularity_data = {}

        for granularity in self.granularities:
            product_name = f"{self.product_base}_{granularity}"
            self.logger.info(f"Loading {product_name}...")

            # Get time range if not specified
            if start_time is None or end_time is None:
                first_time, last_time = self.data_source.get_time_range(product_name)
                start_time = start_time or first_time
                end_time = end_time or last_time

            # Load full data
            df = self.data_source.load_data(product_name, start_time, end_time)

            # Choose splitting strategy
            if self.config.data.use_kfold:
                kfold_splitter = KFoldSplitter(
                    n_folds=self.config.data.n_folds,
                    test_idx=test_idx
                    if test_idx is not None
                    else self.config.data.test_idx,
                    val_idx=val_idx
                    if val_idx is not None
                    else self.config.data.val_idx,
                )
                train_df, val_df, test_df = kfold_splitter.split_dataframe(df)
            else:
                train_df, val_df, test_df = self.data_source.split_data(
                    df,
                    train_ratio=self.config.data.train_ratio,
                    val_ratio=self.config.data.val_ratio,
                    test_ratio=self.config.data.test_ratio,
                )

            all_granularity_data[granularity] = (train_df, val_df, test_df)
            self.logger.info(
                f"  {granularity}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
            )

        return all_granularity_data

    def _load_with_runtime_computation(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        test_idx: Optional[int] = None,
        val_idx: Optional[int] = None,
        base_granularity_for_computation: Optional[str] = None,
    ) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """
        RUNTIME COMPUTATION MODE: Load base granularity, compute others via pandas resample.

        This mode loads only the finest granularity from the database and computes
        coarser granularities on-the-fly using pandas resample. Useful when:
        - Database only has high-frequency data (e.g., 1m)
        - Want to avoid storing redundant aggregated data
        - Need to experiment with different granularity combinations

        Args:
            start_time: Start timestamp
            end_time: End timestamp
            test_idx: Test fold index (k-fold CV)
            val_idx: Validation fold index (k-fold CV)
            base_granularity_for_computation: Base granularity to compute from
                (default: product's granularity suffix, e.g., '1m' from 'eth_usd_1m')

        Returns:
            Dict mapping granularity -> (train_df, val_df, test_df)
        """
        self.logger.info(
            "Runtime computation mode: Computing granularities from base data"
        )

        # Determine base granularity
        if base_granularity_for_computation is None:
            # Extract from product name (e.g., 'eth_usd_1m' -> '1m')
            base_granularity_for_computation = self.config.data.product.rsplit("_", 1)[
                -1
            ]

        base_gran = base_granularity_for_computation
        self.logger.info(f"Base granularity: {base_gran}")

        # Load base granularity data
        base_product_name = self.config.data.product
        self.logger.info(f"Loading base data: {base_product_name}")

        # Get time range if not specified
        if start_time is None or end_time is None:
            first_time, last_time = self.data_source.get_time_range(base_product_name)
            start_time = start_time or first_time
            end_time = end_time or last_time

        # Load full base data
        base_df = self.data_source.load_data(base_product_name, start_time, end_time)
        self.logger.info(f"Loaded base {base_gran}: {len(base_df):,} rows")

        # Determine stratified sampling mode
        # Priority: new stratified_sampling_mode > legacy use_stratified_sampling
        sampling_mode = getattr(
            self.config.data, "stratified_sampling_mode", "disabled"
        )
        use_legacy_flag = getattr(self.config.data, "use_stratified_sampling", False)
        use_kfold = getattr(self.config.data, "use_kfold", False)

        # Backward compatibility: legacy flag maps to 'full' mode
        if sampling_mode == "disabled" and use_legacy_flag:
            sampling_mode = "full"
            self.logger.warning(
                "DEPRECATED: use_stratified_sampling=True detected. "
                "Please migrate to stratified_sampling_mode='train_only' for k-fold compatibility."
            )

        # Get sampling parameters
        n_years = getattr(self.config.data, "stratified_years", 3.0)
        n_periods = getattr(self.config.data, "stratified_periods", 3)
        strategy = getattr(self.config.data, "stratified_strategy", "distributed")

        # Handle mode-based stratified sampling
        train_transform = None

        if sampling_mode == "full":
            if use_kfold:
                # Auto-switch to train_only mode with warning
                self.logger.warning(
                    "⚠️  stratified_sampling_mode='full' with k-fold enabled. "
                    "Auto-switching to 'train_only' mode to preserve val/test contiguity. "
                    "Set stratified_sampling_mode='train_only' explicitly to silence this warning."
                )
                sampling_mode = "train_only"
            else:
                # Apply to entire dataset before splitting (original behavior)
                from utils.data_sampling import stratified_time_sampling

                self.logger.info(
                    f"Applying stratified sampling (full mode): {n_years} years from {n_periods} periods "
                    f"(strategy: {strategy})"
                )
                base_df = stratified_time_sampling(
                    base_df,
                    n_years_total=n_years,
                    n_periods=n_periods,
                    strategy=strategy,
                )
                self.logger.info(f"After stratified sampling: {len(base_df):,} rows")

        if sampling_mode == "train_only":
            # Create transform to apply stratified sampling to training data only
            from utils.data_sampling import create_stratified_train_sampler

            train_transform = create_stratified_train_sampler(
                n_years_total=n_years, n_periods=n_periods, strategy=strategy
            )
            self.logger.info(
                f"Stratified sampling (train_only mode): {n_years} years from {n_periods} periods "
                f"(strategy: {strategy}) - applied to training data only, preserving val/test contiguity"
            )

        # Split base data FIRST, then compute granularities
        # This ensures we don't leak information from test set when computing coarser granularities
        if self.config.data.use_kfold:
            kfold_splitter = KFoldSplitter(
                n_folds=self.config.data.n_folds,
                test_idx=test_idx
                if test_idx is not None
                else self.config.data.test_idx,
                val_idx=val_idx if val_idx is not None else self.config.data.val_idx,
            )
            base_train, base_val, base_test = kfold_splitter.split_dataframe(
                base_df, train_transform=train_transform
            )
        else:
            base_train, base_val, base_test = self.data_source.split_data(
                base_df,
                train_ratio=self.config.data.train_ratio,
                val_ratio=self.config.data.val_ratio,
                test_ratio=self.config.data.test_ratio,
            )
            # Apply train_transform for non-kfold case too
            if train_transform is not None:
                original_train_len = len(base_train)
                base_train = train_transform(base_train)
                self.logger.info(
                    f"Applied train_transform: {original_train_len} -> {len(base_train)} samples"
                )

        self.logger.info(
            f"Split base {base_gran}: train={len(base_train):,}, "
            f"val={len(base_val):,}, test={len(base_test):,}"
        )

        # Compute each granularity from base data
        all_granularity_data = {}

        for granularity in self.granularities:
            self.logger.info(f"Computing {granularity} from {base_gran}...")

            if granularity == base_gran:
                # Use base data directly
                train_df = base_train.copy()
                val_df = base_val.copy()
                test_df = base_test.copy()
                self.logger.info(f"  {granularity}: using base data (no resampling)")
            else:
                # Compute from base using resample
                train_df = compute_granularity_from_base(
                    base_train, granularity, base_gran
                )
                val_df = compute_granularity_from_base(base_val, granularity, base_gran)
                test_df = compute_granularity_from_base(
                    base_test, granularity, base_gran
                )

            all_granularity_data[granularity] = (train_df, val_df, test_df)
            self.logger.info(
                f"  {granularity}: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}"
            )

        return all_granularity_data

    def synchronize_granularities(
        self, data_dict: Dict[str, pd.DataFrame], base_timestamps: pd.DatetimeIndex
    ) -> Dict[str, pd.DataFrame]:
        """
        Synchronize all granularities to base granularity timestamps using forward fill.

        Args:
            data_dict: Dict mapping granularity -> DataFrame
            base_timestamps: Timestamps from base (finest) granularity

        Returns:
            Dict of synchronized DataFrames aligned to base_timestamps
        """
        synchronized = {}

        for granularity, df in data_dict.items():
            if granularity == self.base_granularity:
                # Base granularity already aligned
                synchronized[granularity] = df
            else:
                # Reindex to base timestamps and forward fill
                # This uses "last observed value" for coarser granularities
                df_reindexed = df.reindex(base_timestamps, method="ffill")

                # Check for NaN at the beginning (before first observation)
                nan_count = df_reindexed.isna().sum().sum()
                if nan_count > 0:
                    self.logger.warning(
                        f"{granularity}: {nan_count} NaN values after forward fill "
                        f"(likely at start of timeseries)"
                    )
                    # Backward fill at the start
                    df_reindexed = df_reindexed.bfill()

                synchronized[granularity] = df_reindexed

        return synchronized

    def normalize_data(
        self,
        train_dfs: Dict[str, pd.DataFrame],
        val_dfs: Dict[str, pd.DataFrame],
        test_dfs: Dict[str, pd.DataFrame],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Normalize data separately for each granularity using training statistics.

        Args:
            train_dfs, val_dfs, test_dfs: Dicts mapping granularity -> DataFrame

        Returns:
            Three dicts mapping granularity -> normalized numpy array
        """
        features = self.config.data.features

        # Auto-detect features from base granularity if not specified
        if features is None:
            features = list(train_dfs[self.base_granularity].columns)
            self.config.data.features = features
            self.logger.info(f"Auto-detected {len(features)} features: {features}")

        train_norm = {}
        val_norm = {}
        test_norm = {}

        for granularity in self.granularities:
            train_data = train_dfs[granularity][features].values
            val_data = val_dfs[granularity][features].values
            test_data = test_dfs[granularity][features].values

            # Compute normalization statistics from training data
            mean = train_data.mean(axis=0)
            std = train_data.std(axis=0)
            std = np.where(std == 0, 1.0, std)  # Prevent division by zero

            # Store for denormalization later
            self.normalization_stats[granularity] = {"mean": mean, "std": std}

            # Normalize
            train_norm[granularity] = (train_data - mean) / std
            val_norm[granularity] = (val_data - mean) / std
            test_norm[granularity] = (test_data - mean) / std

            self.logger.info(f"Normalized {granularity}: mean={mean}, std={std}")

        return train_norm, val_norm, test_norm

    def create_multi_granularity_windows(
        self, data_dict: Dict[str, np.ndarray], target_indices: List[int]
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """
        Create sliding windows for each granularity + targets from base granularity.

        Args:
            data_dict: Dict mapping granularity -> normalized array
            target_indices: Indices of target columns to predict

        Returns:
            Tuple of (X_dict, y) where:
                X_dict: {granularity: (num_windows, seq_len, features)} for each granularity
                y: (num_windows, forecast_horizon, num_outputs) from base granularity
        """
        base_data = data_dict[self.base_granularity]
        forecast_horizon = self.config.data.forecast_horizon

        # Calculate maximum lookback needed (from base granularity perspective)
        max_lookback = max(self.steps_per_granularity.values())

        # Total samples needed per window
        total_needed = max_lookback + forecast_horizon
        num_samples = len(base_data) - total_needed + 1

        if num_samples <= 0:
            raise ValueError(
                f"Not enough data for windowing: need {total_needed} samples, "
                f"got {len(base_data)}"
            )

        # Initialize output arrays
        X_dict = {}
        for granularity in self.granularities:
            seq_len = self.steps_per_granularity[granularity]
            num_features = data_dict[granularity].shape[1]
            X_dict[granularity] = np.zeros((num_samples, seq_len, num_features))

        num_outputs = len(target_indices)
        y = np.zeros((num_samples, forecast_horizon, num_outputs))

        # Create windows
        for i in range(num_samples):
            # For each granularity, extract its window
            for granularity in self.granularities:
                seq_len = self.steps_per_granularity[granularity]
                data = data_dict[granularity]

                # Window ends at position (max_lookback + i - 1) in synchronized data
                # Window starts at (max_lookback + i - seq_len)
                end_idx = max_lookback + i
                start_idx = end_idx - seq_len

                X_dict[granularity][i] = data[start_idx:end_idx]

            # Target: forecast_horizon steps from base granularity, starting after lookback
            target_start = max_lookback + i
            target_end = target_start + forecast_horizon
            y[i] = base_data[target_start:target_end, target_indices]

        # Log shapes
        for granularity in self.granularities:
            self.logger.info(
                f"Created windows for {granularity}: {X_dict[granularity].shape}"
            )
        self.logger.info(f"Created targets: {y.shape}")

        return X_dict, y

    def create_dataset(
        self,
        X_dict: Dict[str, np.ndarray],
        y: np.ndarray,
        batch_size: int,
        shuffle: bool = False,
    ) -> tf.data.Dataset:
        """
        Create tf.data.Dataset from multi-granularity windows.

        Args:
            X_dict: Dict mapping granularity -> input array
            y: Target array
            batch_size: Batch size
            shuffle: Whether to shuffle data

        Returns:
            tf.data.Dataset yielding (X_dict, y) tuples
        """
        # Create dataset on CPU to avoid GPU memory issues with large datasets
        # Data will be moved to GPU batch-by-batch during training
        with tf.device("/CPU:0"):
            # Create dataset that yields (dict, y) tuples
            dataset = tf.data.Dataset.from_tensor_slices((X_dict, y))

            if shuffle:
                # Shuffle with buffer size = dataset size
                num_samples = y.shape[0]
                dataset = dataset.shuffle(
                    buffer_size=num_samples, reshuffle_each_iteration=True
                )

            dataset = dataset.batch(batch_size)
            dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def build_datasets(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        test_idx: Optional[int] = None,
        val_idx: Optional[int] = None,
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Complete pipeline: load, synchronize, normalize, window, and build datasets.

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        self.logger.info("=" * 70)
        self.logger.info("Building multi-granularity datasets")
        self.logger.info("=" * 70)

        # 1. Load data for each granularity
        all_data = self.load_data_from_db(
            start_time,
            end_time,
            test_idx,
            val_idx,
            compute_runtime=self.config.data.compute_runtime_granularities,
            base_granularity_for_computation=self.config.data.base_granularity_for_computation,
        )

        # 2. Extract splits
        train_dfs = {gran: data[0] for gran, data in all_data.items()}
        val_dfs = {gran: data[1] for gran, data in all_data.items()}
        test_dfs = {gran: data[2] for gran, data in all_data.items()}

        # 3. Store base granularity timestamps for visualization
        base_train_df = train_dfs[self.base_granularity]
        base_test_df = test_dfs[self.base_granularity]

        if base_train_df.index.name == "time" or isinstance(
            base_train_df.index[0], (pd.Timestamp, datetime)
        ):
            self.train_timestamps = base_train_df.index.values
            self.val_timestamps = val_dfs[self.base_granularity].index.values
            self.test_timestamps = base_test_df.index.values

        # 4. Synchronize all granularities to base granularity timestamps
        self.logger.info("Synchronizing granularities...")
        train_dfs_sync = self.synchronize_granularities(train_dfs, base_train_df.index)
        val_dfs_sync = self.synchronize_granularities(
            val_dfs, val_dfs[self.base_granularity].index
        )
        test_dfs_sync = self.synchronize_granularities(test_dfs, base_test_df.index)

        # 5. Normalize
        train_norm, val_norm, test_norm = self.normalize_data(
            train_dfs_sync, val_dfs_sync, test_dfs_sync
        )

        # 6. Get target column indices
        target_indices = self.config.data.get_target_indices()
        target_names = [self.config.data.features[i] for i in target_indices]
        self.logger.info(
            f"Target columns: {target_names} (indices {target_indices}) "
            f"- predicting {len(target_indices)} outputs"
        )

        # 7. Create multi-granularity windows
        X_train_dict, y_train = self.create_multi_granularity_windows(
            train_norm, target_indices
        )
        X_val_dict, y_val = self.create_multi_granularity_windows(
            val_norm, target_indices
        )
        X_test_dict, y_test = self.create_multi_granularity_windows(
            test_norm, target_indices
        )

        # 8. Create tf.data.Datasets
        train_dataset = self.create_dataset(
            X_train_dict,
            y_train,
            batch_size=self.config.training.batch_size,
            shuffle=True,
        )
        val_dataset = self.create_dataset(
            X_val_dict, y_val, batch_size=self.config.training.batch_size, shuffle=False
        )
        test_dataset = self.create_dataset(
            X_test_dict,
            y_test,
            batch_size=self.config.training.batch_size,
            shuffle=False,
        )

        self.logger.info("=" * 70)
        self.logger.info("Multi-granularity datasets ready")
        self.logger.info("=" * 70)

        return train_dataset, val_dataset, test_dataset

    def denormalize(
        self, normalized_data: np.ndarray, granularity: str, feature_idx: int
    ) -> np.ndarray:
        """
        Denormalize data back to original scale for specific granularity.

        Args:
            normalized_data: Normalized data
            granularity: Which granularity's normalization to use
            feature_idx: Index of feature to denormalize

        Returns:
            Denormalized data
        """
        if granularity not in self.normalization_stats:
            raise ValueError(f"No normalization stats for granularity: {granularity}")

        stats = self.normalization_stats[granularity]
        return normalized_data * stats["std"][feature_idx] + stats["mean"][feature_idx]
