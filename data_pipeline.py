#!/usr/bin/env python3
"""
Data pipeline for time-series forecasting.
Connects PostgreSQL database to tf.data.Dataset.
"""

import tensorflow as tf
import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional, List
from datetime import datetime

from data_sources import DataSource, DataSourceFactory
from kfold import KFoldSplitter


logger = logging.getLogger(__name__)


class TimeSeriesDataPipeline:
    """
    Pipeline to load time-series data from PostgreSQL and create tf.data.Datasets.

    Handles:
    - Data loading from database
    - Train/val/test splitting
    - Normalization
    - Window generation
    - Batching and prefetching
    """

    def __init__(self, config, data_source: Optional[DataSource] = None):
        """
        Initialize data pipeline.

        Args:
            config: Configuration object with data parameters
            data_source: Optional DataSource instance (auto-created from config if None)
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Use provided data_source or create from config
        self.data_source = data_source or DataSourceFactory.create(config)

        # Normalization statistics (computed on training data)
        self.feature_mean = None
        self.feature_std = None

        # Timestamps for each split (stored for visualization)
        self.train_timestamps = None
        self.val_timestamps = None
        self.test_timestamps = None

        self.logger.info(f"Initialized pipeline for product: {config.data.product}")
        self.logger.info(f"Data source: {self.data_source.__class__.__name__}")

    def load_data_from_db(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        test_idx: Optional[int] = None,
        val_idx: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load and split data using the configured data source.

        Args:
            start_time: Start timestamp (None = from beginning)
            end_time: End timestamp (None = to end)
            test_idx: Test fold index (for k-fold CV, None = use config default)
            val_idx: Validation fold index (for k-fold CV, None = use config default)

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        self.logger.info(f"Loading data: {self.config.data.product}")

        # Get time range if not specified
        if start_time is None or end_time is None:
            first_time, last_time = self.data_source.get_time_range(
                self.config.data.product
            )
            start_time = start_time or first_time
            end_time = end_time or last_time

        self.logger.info(f"Time range: {start_time} to {end_time}")

        # Load full data
        df = self.data_source.load_data(self.config.data.product, start_time, end_time)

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
                df = stratified_time_sampling(
                    df, n_years_total=n_years, n_periods=n_periods, strategy=strategy
                )
                self.logger.info(f"After stratified sampling: {len(df):,} rows")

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

        # Choose splitting strategy
        if self.config.data.use_kfold:
            # K-Fold Cross-Validation splitting
            self.logger.info(
                f"Using {self.config.data.n_folds}-fold cross-validation "
                f"(test_idx={test_idx or self.config.data.test_idx}, "
                f"val_idx={val_idx or self.config.data.val_idx})"
            )

            kfold_splitter = KFoldSplitter(
                n_folds=self.config.data.n_folds,
                test_idx=test_idx
                if test_idx is not None
                else self.config.data.test_idx,
                val_idx=val_idx if val_idx is not None else self.config.data.val_idx,
            )

            train_df, val_df, test_df = kfold_splitter.split_dataframe(
                df, train_transform=train_transform
            )

        else:
            # Ratio-based splitting (default)
            self.logger.info(
                f"Using ratio-based split "
                f"(train={self.config.data.train_ratio}, "
                f"val={self.config.data.val_ratio}, "
                f"test={self.config.data.test_ratio})"
            )

            train_df, val_df, test_df = self.data_source.split_data(
                df,
                train_ratio=self.config.data.train_ratio,
                val_ratio=self.config.data.val_ratio,
                test_ratio=self.config.data.test_ratio,
            )
            # Apply train_transform for non-kfold case too
            if train_transform is not None:
                original_train_len = len(train_df)
                train_df = train_transform(train_df)
                self.logger.info(
                    f"Applied train_transform: {original_train_len} -> {len(train_df)} samples"
                )

        return train_df, val_df, test_df

    def normalize_data(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Normalize data using training set statistics.

        Args:
            train_df, val_df, test_df: DataFrames with time-series data

        Returns:
            Tuple of normalized numpy arrays (train, val, test)
        """
        # Extract features
        features = self.config.data.features

        # Auto-detect features if not specified
        if features is None:
            features = list(train_df.columns)
            self.config.data.features = features  # Update config
            self.logger.info(f"Auto-detected {len(features)} features from data")

        train_data = train_df[features].values
        val_data = val_df[features].values
        test_data = test_df[features].values

        # Compute normalization statistics from training data
        self.feature_mean = train_data.mean(axis=0)
        self.feature_std = train_data.std(axis=0)

        # Prevent division by zero
        self.feature_std = np.where(self.feature_std == 0, 1.0, self.feature_std)

        # Normalize
        train_norm = (train_data - self.feature_mean) / self.feature_std
        val_norm = (val_data - self.feature_mean) / self.feature_std
        test_norm = (test_data - self.feature_mean) / self.feature_std

        self.logger.info(
            f"Normalized features: {features}\n"
            f"  Mean: {self.feature_mean}\n"
            f"  Std:  {self.feature_std}"
        )

        return train_norm, val_norm, test_norm

    def create_windows(
        self, data: np.ndarray, target_indices: List[int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding windows for time-series forecasting.

        Args:
            data: Normalized data array (timesteps, features)
            target_indices: Indices of target columns to predict

        Returns:
            Tuple of (X, y) where:
                X: (num_windows, sequence_length, num_input_features)
                y: (num_windows, forecast_horizon, num_output_features)
        """
        sequence_length = self.config.data.sequence_length
        forecast_horizon = self.config.data.forecast_horizon

        num_samples = len(data) - sequence_length - forecast_horizon + 1
        num_outputs = len(target_indices)

        if num_samples <= 0:
            raise ValueError(
                f"Not enough data for windowing: "
                f"need {sequence_length + forecast_horizon} samples, "
                f"got {len(data)}"
            )

        X = np.zeros((num_samples, sequence_length, data.shape[1]))
        y = np.zeros((num_samples, forecast_horizon, num_outputs))

        for i in range(num_samples):
            # Input window (all features)
            X[i] = data[i : i + sequence_length]

            # Target window (selected features)
            y[i] = data[
                i + sequence_length : i + sequence_length + forecast_horizon,
                target_indices,
            ]

        self.logger.info(
            f"Created windows: X={X.shape}, y={y.shape} "
            f"(inputs={data.shape[1]}, outputs={num_outputs})"
        )

        return X, y

    def create_dataset(
        self, X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = False
    ) -> tf.data.Dataset:
        """
        Create tf.data.Dataset from numpy arrays.

        Args:
            X: Input windows
            y: Target windows
            batch_size: Batch size
            shuffle: Whether to shuffle data

        Returns:
            tf.data.Dataset
        """
        dataset = tf.data.Dataset.from_tensor_slices((X, y))

        if shuffle:
            # Shuffle with buffer size = dataset size
            dataset = dataset.shuffle(buffer_size=len(X), reshuffle_each_iteration=True)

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
        Complete pipeline: load data, normalize, create windows, and build datasets.

        Args:
            start_time: Start time for data (None = from beginning)
            end_time: End time for data (None = to end)
            test_idx: Test fold index (for k-fold CV)
            val_idx: Validation fold index (for k-fold CV)

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        self.logger.info("=" * 70)
        self.logger.info("Building datasets")
        self.logger.info("=" * 70)

        # 1. Load data from database
        train_df, val_df, test_df = self.load_data_from_db(
            start_time, end_time, test_idx, val_idx
        )

        # Store timestamps for visualization (before windowing)
        if "time" in train_df.columns:
            self.train_timestamps = train_df["time"].values
            self.val_timestamps = val_df["time"].values
            self.test_timestamps = test_df["time"].values
        elif train_df.index.name == "time" or isinstance(
            train_df.index[0], (pd.Timestamp, datetime)
        ):
            self.train_timestamps = train_df.index.values
            self.val_timestamps = val_df.index.values
            self.test_timestamps = test_df.index.values
        else:
            self.logger.warning(
                "No timestamps found in data - visualizations will use step indices"
            )

        # 2. Normalize
        train_norm, val_norm, test_norm = self.normalize_data(train_df, val_df, test_df)

        # 3. Get target column indices (multivariate support)
        target_indices = self.config.data.get_target_indices()
        target_names = [self.config.data.features[i] for i in target_indices]
        self.logger.info(
            f"Target columns: {target_names} (indices {target_indices}) "
            f"- predicting {len(target_indices)} outputs"
        )

        # 4. Create windows
        X_train, y_train = self.create_windows(train_norm, target_indices)
        X_val, y_val = self.create_windows(val_norm, target_indices)
        X_test, y_test = self.create_windows(test_norm, target_indices)

        # 5. Create tf.data.Datasets
        train_dataset = self.create_dataset(
            X_train, y_train, batch_size=self.config.training.batch_size, shuffle=True
        )
        val_dataset = self.create_dataset(
            X_val, y_val, batch_size=self.config.training.batch_size, shuffle=False
        )
        test_dataset = self.create_dataset(
            X_test, y_test, batch_size=self.config.training.batch_size, shuffle=False
        )

        self.logger.info("=" * 70)
        self.logger.info("Datasets ready")
        self.logger.info("=" * 70)

        return train_dataset, val_dataset, test_dataset

    def denormalize(self, normalized_data: np.ndarray, feature_idx: int) -> np.ndarray:
        """
        Denormalize data back to original scale.

        Args:
            normalized_data: Normalized data
            feature_idx: Index of feature to denormalize

        Returns:
            Denormalized data
        """
        if self.feature_mean is None or self.feature_std is None:
            raise ValueError("Must normalize data first before denormalizing")

        return (
            normalized_data * self.feature_std[feature_idx]
            + self.feature_mean[feature_idx]
        )
