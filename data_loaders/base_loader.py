#!/usr/bin/env python3
"""
Base data loader framework for time-series datasets.

Provides abstract base class for implementing dataset-specific loaders
with common functionality for:
- Data loading (HDF5, CSV, NumPy, etc.)
- Train/val/test splitting
- Sequence generation
- Normalization
- Trajectory extraction

Design principles:
- Extensible: Easy to add new dataset formats
- Reusable: Common operations in base class
- Flexible: Support various file formats and data structures
"""

import numpy as np
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Union
from dataclasses import dataclass
from utils.profiling import profile_function


@dataclass
class DataLoaderConfig:
    """Configuration for data loading."""

    # Data structure
    sequence_length: int = 10
    forecast_horizon: int = 1
    trajectory_length: int = 20

    # Feature specification
    input_features: Optional[List[str]] = None  # Names of input features
    output_features: Optional[List[str]] = None  # Names of output features (subset of input)

    # Splitting strategy
    split_method: str = 'ratio'  # 'ratio' or 'kfold'
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # K-fold settings (if split_method='kfold')
    n_folds: int = 5
    train_fold_indices: Optional[List[int]] = None
    val_fold_index: int = 3
    test_fold_index: int = 4

    # Normalization
    normalize: bool = True
    normalization_method: str = 'zscore'  # 'zscore', 'minmax', or 'none'

    # Special columns
    timestamp_column: Optional[str] = None  # Column to remove (e.g., 'timestamp')
    continuity_column: Optional[str] = None  # Column indicating trajectory breaks

    # Data augmentation
    stride: int = 1  # Stride for sequence generation (1 = no skipping)

    def __post_init__(self):
        """Validate configuration."""
        if self.split_method == 'ratio':
            total = self.train_ratio + self.val_ratio + self.test_ratio
            if not np.isclose(total, 1.0, atol=1e-6):
                raise ValueError(
                    f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total}"
                )


class BaseDataLoader(ABC):
    """
    Abstract base class for time-series data loaders.

    Subclasses must implement:
    - _load_raw_data(): Load data from files
    - _get_feature_names(): Return list of feature names

    Provides common functionality:
    - Train/val/test splitting
    - Sequence generation
    - Normalization
    - Trajectory extraction
    """

    def __init__(self, config: DataLoaderConfig):
        """
        Initialize data loader.

        Args:
            config: DataLoaderConfig object
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Normalization parameters (computed from training data)
        self.mean = None
        self.std = None
        self.min_val = None
        self.max_val = None

        # Loaded data
        self.train_x = None
        self.train_y = None
        self.val_x = None
        self.val_y = None
        self.test_x = None
        self.test_y = None

        # Trajectory data
        self.val_traj_x = None
        self.val_traj_y = None
        self.test_traj_x = None
        self.test_traj_y = None

    @abstractmethod
    def _load_raw_data(self, data_path: Union[str, Path]) -> np.ndarray:
        """
        Load raw data from file(s).

        Must be implemented by subclass.

        Args:
            data_path: Path to data file or directory

        Returns:
            Raw data array [num_samples, num_features]
        """
        pass

    @abstractmethod
    def _get_feature_names(self) -> List[str]:
        """
        Get list of feature names in the dataset.

        Must be implemented by subclass.

        Returns:
            List of feature names
        """
        pass

    @profile_function
    def load_and_prepare(
        self,
        data_path: Union[str, Path]
    ) -> Dict[str, np.ndarray]:
        """
        Main entry point: Load data and prepare train/val/test splits.

        Args:
            data_path: Path to data file or directory

        Returns:
            dict: Contains train_x, train_y, val_x, val_y, test_x, test_y,
                  val_traj_x, val_traj_y, test_traj_x, test_traj_y
        """
        self.logger.info(f"Loading data from {data_path}")

        # Load raw data
        raw_data = self._load_raw_data(data_path)
        self.logger.info(f"Loaded raw data: shape={raw_data.shape}")

        # Remove special columns if specified
        raw_data = self._remove_special_columns(raw_data)

        # Split into input (X) and output (Y)
        x_data, y_data = self._split_input_output(raw_data)
        self.logger.info(
            f"Split into X: {x_data.shape}, Y: {y_data.shape}"
        )

        # Generate sequences and trajectories
        sequences_x, sequences_y = self._generate_sequences(x_data, y_data)
        trajectories_x, trajectories_y = self._generate_trajectories(x_data, y_data)

        self.logger.info(
            f"Generated {len(sequences_x)} sequences, "
            f"{len(trajectories_x)} trajectories"
        )

        # Split into train/val/test
        splits = self._split_data(sequences_x, sequences_y, trajectories_x, trajectories_y)

        # Normalize
        if self.config.normalize:
            splits = self._normalize_splits(splits)

        # Store in instance variables
        self.train_x, self.train_y = splits['train']
        self.val_x, self.val_y = splits['val']
        self.test_x, self.test_y = splits['test']
        self.val_traj_x, self.val_traj_y = splits['val_traj']
        self.test_traj_x, self.test_traj_y = splits['test_traj']

        self.logger.info("Data preparation complete")
        self.logger.info(f"  Train: {self.train_x.shape[0]} samples")
        self.logger.info(f"  Val: {self.val_x.shape[0]} samples")
        self.logger.info(f"  Test: {self.test_x.shape[0]} samples")

        return {
            'train_x': self.train_x,
            'train_y': self.train_y,
            'val_x': self.val_x,
            'val_y': self.val_y,
            'test_x': self.test_x,
            'test_y': self.test_y,
            'val_traj_x': self.val_traj_x,
            'val_traj_y': self.val_traj_y,
            'test_traj_x': self.test_traj_x,
            'test_traj_y': self.test_traj_y,
        }

    def _remove_special_columns(self, data: np.ndarray) -> np.ndarray:
        """Remove timestamp and other special columns."""
        if self.config.timestamp_column is not None:
            # Assumes timestamp is first column (index 0)
            data = data[:, 1:]
            self.logger.debug("Removed timestamp column")
        return data

    def _split_input_output(
        self,
        data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split data into input (X) and output (Y) features.

        If output_features specified, extract those columns for Y.
        Otherwise, all features are both input and output.

        Args:
            data: Full dataset [num_samples, num_features]

        Returns:
            x_data: Input features [num_samples, num_input_features]
            y_data: Output features [num_samples, num_output_features]
        """
        feature_names = self._get_feature_names()

        # Input: all features
        x_data = data

        # Output: specified subset or all features
        if self.config.output_features:
            # Get indices of output features
            output_indices = [
                feature_names.index(f) for f in self.config.output_features
            ]
            y_data = data[:, output_indices]
        else:
            # All features are outputs
            y_data = data

        return x_data, y_data

    def _generate_sequences(
        self,
        x_data: np.ndarray,
        y_data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate input-output sequences for training.

        Creates sequences of form:
        - X: [seq_len] → Y: [forecast_horizon]

        Args:
            x_data: Input time series [num_samples, num_input_features]
            y_data: Output time series [num_samples, num_output_features]

        Returns:
            sequences_x: [num_sequences, seq_len, num_input_features]
            sequences_y: [num_sequences, forecast_horizon, num_output_features]
        """
        sequences_x = []
        sequences_y = []

        seq_len = self.config.sequence_length
        forecast_len = self.config.forecast_horizon
        stride = self.config.stride

        # Generate sequences with stride
        for i in range(0, len(x_data) - seq_len - forecast_len + 1, stride):
            # Check continuity if specified
            if self.config.continuity_column:
                # TODO: Implement continuity check
                pass

            # Input sequence
            seq_x = x_data[i:i + seq_len]

            # Output sequence (next forecast_horizon steps)
            seq_y = y_data[i + seq_len:i + seq_len + forecast_len]

            sequences_x.append(seq_x)
            sequences_y.append(seq_y)

        return np.array(sequences_x, dtype=np.float32), np.array(sequences_y, dtype=np.float32)

    def _generate_trajectories(
        self,
        x_data: np.ndarray,
        y_data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate longer trajectories for multi-step evaluation.

        Creates trajectories of form:
        - X: [seq_len + traj_len] (full sequence)
        - Y: [traj_len] (targets for autoregressive prediction)

        Args:
            x_data: Input time series [num_samples, num_input_features]
            y_data: Output time series [num_samples, num_output_features]

        Returns:
            traj_x: [num_traj, seq_len + traj_len, num_input_features]
            traj_y: [num_traj, traj_len, num_output_features]
        """
        trajectories_x = []
        trajectories_y = []

        seq_len = self.config.sequence_length
        traj_len = self.config.trajectory_length
        total_len = seq_len + traj_len
        stride = self.config.stride * 5  # Use larger stride for trajectories

        for i in range(0, len(x_data) - total_len + 1, stride):
            # Full sequence (initial + prediction horizon)
            traj_x = x_data[i:i + total_len]

            # Target trajectory (next traj_len steps)
            traj_y = y_data[i + seq_len:i + total_len]

            trajectories_x.append(traj_x)
            trajectories_y.append(traj_y)

        return np.array(trajectories_x, dtype=np.float32), np.array(trajectories_y, dtype=np.float32)

    def _split_data(
        self,
        sequences_x: np.ndarray,
        sequences_y: np.ndarray,
        trajectories_x: np.ndarray,
        trajectories_y: np.ndarray
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split data into train/val/test sets.

        Args:
            sequences_x: Input sequences
            sequences_y: Output sequences
            trajectories_x: Input trajectories
            trajectories_y: Output trajectories

        Returns:
            dict: Contains train, val, test, val_traj, test_traj tuples
        """
        if self.config.split_method == 'ratio':
            return self._split_by_ratio(
                sequences_x, sequences_y, trajectories_x, trajectories_y
            )
        elif self.config.split_method == 'kfold':
            return self._split_by_kfold(
                sequences_x, sequences_y, trajectories_x, trajectories_y
            )
        else:
            raise ValueError(f"Unknown split_method: {self.config.split_method}")

    def _split_by_ratio(
        self,
        seq_x: np.ndarray,
        seq_y: np.ndarray,
        traj_x: np.ndarray,
        traj_y: np.ndarray
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Split data by ratio."""
        n_samples = len(seq_x)
        n_train = int(n_samples * self.config.train_ratio)
        n_val = int(n_samples * self.config.val_ratio)

        # Split sequences
        train_x = seq_x[:n_train]
        train_y = seq_y[:n_train]
        val_x = seq_x[n_train:n_train + n_val]
        val_y = seq_y[n_train:n_train + n_val]
        test_x = seq_x[n_train + n_val:]
        test_y = seq_y[n_train + n_val:]

        # Split trajectories (no training trajectories needed)
        n_traj = len(traj_x)
        n_traj_val = int(n_traj * self.config.val_ratio / (self.config.val_ratio + self.config.test_ratio))

        val_traj_x = traj_x[:n_traj_val]
        val_traj_y = traj_y[:n_traj_val]
        test_traj_x = traj_x[n_traj_val:]
        test_traj_y = traj_y[n_traj_val:]

        return {
            'train': (train_x, train_y),
            'val': (val_x, val_y),
            'test': (test_x, test_y),
            'val_traj': (val_traj_x, val_traj_y),
            'test_traj': (test_traj_x, test_traj_y),
        }

    def _split_by_kfold(
        self,
        seq_x: np.ndarray,
        seq_y: np.ndarray,
        traj_x: np.ndarray,
        traj_y: np.ndarray
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Split data using K-fold cross-validation."""
        n_samples = len(seq_x)
        fold_size = n_samples // self.config.n_folds

        # Truncate to exact multiple of fold size
        seq_x = seq_x[:fold_size * self.config.n_folds]
        seq_y = seq_y[:fold_size * self.config.n_folds]

        # Split into folds
        folds_x = np.array_split(seq_x, self.config.n_folds)
        folds_y = np.array_split(seq_y, self.config.n_folds)

        # Extract test fold
        test_x = folds_x[self.config.test_fold_index]
        test_y = folds_y[self.config.test_fold_index]

        # Extract val fold
        val_x = folds_x[self.config.val_fold_index]
        val_y = folds_y[self.config.val_fold_index]

        # Remaining folds for training
        train_indices = [
            i for i in range(self.config.n_folds)
            if i not in [self.config.val_fold_index, self.config.test_fold_index]
        ]
        train_x = np.concatenate([folds_x[i] for i in train_indices])
        train_y = np.concatenate([folds_y[i] for i in train_indices])

        # Split trajectories similarly
        n_traj = len(traj_x)
        traj_fold_size = n_traj // self.config.n_folds
        traj_x = traj_x[:traj_fold_size * self.config.n_folds]
        traj_y = traj_y[:traj_fold_size * self.config.n_folds]

        traj_folds_x = np.array_split(traj_x, self.config.n_folds)
        traj_folds_y = np.array_split(traj_y, self.config.n_folds)

        val_traj_x = traj_folds_x[self.config.val_fold_index]
        val_traj_y = traj_folds_y[self.config.val_fold_index]
        test_traj_x = traj_folds_x[self.config.test_fold_index]
        test_traj_y = traj_folds_y[self.config.test_fold_index]

        return {
            'train': (train_x, train_y),
            'val': (val_x, val_y),
            'test': (test_x, test_y),
            'val_traj': (val_traj_x, val_traj_y),
            'test_traj': (test_traj_x, test_traj_y),
        }

    def _normalize_splits(
        self,
        splits: Dict[str, Tuple[np.ndarray, np.ndarray]]
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Normalize all splits using statistics from training data.

        Args:
            splits: Dict containing train/val/test splits

        Returns:
            Normalized splits
        """
        train_x, train_y = splits['train']

        # Compute normalization parameters from training data
        if self.config.normalization_method == 'zscore':
            # Z-score: (X - mean) / std
            self.mean = np.mean(np.mean(train_x, axis=0), axis=0)
            self.std = np.mean(np.std(train_x, axis=0), axis=0)
            self.std = np.where(self.std == 0, 1.0, self.std)  # Avoid division by zero

        elif self.config.normalization_method == 'minmax':
            # Min-max: (X - min) / (max - min)
            self.min_val = np.min(np.min(train_x, axis=0), axis=0)
            self.max_val = np.max(np.max(train_x, axis=0), axis=0)
            range_val = self.max_val - self.min_val
            range_val = np.where(range_val == 0, 1.0, range_val)  # Avoid division by zero

        # Apply normalization to all splits
        normalized = {}
        for key, (x, y) in splits.items():
            x_norm = self._normalize_x(x)
            y_norm = self._normalize_y(y)
            normalized[key] = (x_norm, y_norm)

        self.logger.info(
            f"Normalized data using {self.config.normalization_method}"
        )

        return normalized

    def _normalize_x(self, x: np.ndarray) -> np.ndarray:
        """Normalize input features."""
        if self.config.normalization_method == 'zscore':
            return (x - self.mean) / self.std
        elif self.config.normalization_method == 'minmax':
            return (x - self.min_val) / (self.max_val - self.min_val)
        else:
            return x

    def _normalize_y(self, y: np.ndarray) -> np.ndarray:
        """Normalize output features."""
        # Use same normalization as X, but only for output feature dimensions
        if self.config.normalization_method == 'zscore':
            # Extract mean/std for output features only
            output_dim = y.shape[-1]
            y_mean = self.mean[:output_dim]
            y_std = self.std[:output_dim]
            return (y - y_mean) / y_std
        elif self.config.normalization_method == 'minmax':
            output_dim = y.shape[-1]
            y_min = self.min_val[:output_dim]
            y_max = self.max_val[:output_dim]
            y_range = y_max - y_min
            return (y - y_min) / y_range
        else:
            return y

    def denormalize_predictions(self, predictions: np.ndarray) -> np.ndarray:
        """
        Denormalize predictions back to original scale.

        Args:
            predictions: Normalized predictions

        Returns:
            Denormalized predictions
        """
        if not self.config.normalize:
            return predictions

        output_dim = predictions.shape[-1]

        if self.config.normalization_method == 'zscore':
            y_mean = self.mean[:output_dim]
            y_std = self.std[:output_dim]
            return predictions * y_std + y_mean
        elif self.config.normalization_method == 'minmax':
            y_min = self.min_val[:output_dim]
            y_max = self.max_val[:output_dim]
            y_range = y_max - y_min
            return predictions * y_range + y_min
        else:
            return predictions
