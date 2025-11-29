#!/usr/bin/env python3
"""
HDF5 data loader for RSS paper boat dataset.

Supports loading HDF5 files in the format used by the RSS paper:
- Timestamp column (optional, will be removed)
- Continuity bit (optional, indicates trajectory breaks)
- State variables (velocity, position, etc.)
- Command variables (optional, control inputs)

File structure:
    HDF5 file with key "train_X" containing data array:
    [timestamp, continuity, state_1, ..., state_N, cmd_1, ..., cmd_M]

Example boat data:
    - States: [vx, vy, vz, x, y, z] (6 dims)
    - Commands: [thrust, rudder] (2 dims)
    - Total: 1 (timestamp) + 1 (continuity) + 6 (states) + 2 (commands) = 10 columns
"""

import h5py
import numpy as np
import logging
from pathlib import Path
from typing import Union, List, Optional
from data_loaders.base_loader import BaseDataLoader, DataLoaderConfig


class HDF5Loader(BaseDataLoader):
    """
    HDF5 data loader for time-series datasets.

    Features:
    - Load single or multiple HDF5 files
    - Automatic timestamp and continuity column handling
    - Support for command (control) inputs
    - Trajectory break detection via continuity bit
    """

    def __init__(
        self,
        config: DataLoaderConfig,
        hdf5_key: str = 'train_X',
        feature_names: Optional[List[str]] = None,
        has_timestamp: bool = True,
        has_continuity: bool = True
    ):
        """
        Initialize HDF5 loader.

        Args:
            config: DataLoaderConfig object
            hdf5_key: Key for data in HDF5 file (default: 'train_X')
            feature_names: List of feature names (excluding timestamp/continuity)
            has_timestamp: Whether data has timestamp column (first column)
            has_continuity: Whether data has continuity bit (second column after timestamp)
        """
        super().__init__(config)

        self.hdf5_key = hdf5_key
        self.feature_names = feature_names
        self.has_timestamp = has_timestamp
        self.has_continuity = has_continuity

        # Will be set during loading
        self.num_state_features = None
        self.num_command_features = None

    def _load_raw_data(self, data_path: Union[str, Path]) -> np.ndarray:
        """
        Load data from HDF5 file(s).

        Args:
            data_path: Path to HDF5 file or directory containing HDF5 files

        Returns:
            Concatenated data array
        """
        data_path = Path(data_path)

        if data_path.is_file():
            # Single file
            data = self._load_hdf5_file(data_path)
        elif data_path.is_dir():
            # Multiple files in directory
            data = self._load_hdf5_directory(data_path)
        else:
            raise FileNotFoundError(f"Data path not found: {data_path}")

        return data

    def _load_hdf5_file(self, file_path: Path) -> np.ndarray:
        """Load single HDF5 file."""
        self.logger.debug(f"Loading HDF5 file: {file_path}")

        with h5py.File(file_path, 'r') as f:
            if self.hdf5_key not in f:
                available_keys = list(f.keys())
                raise KeyError(
                    f"Key '{self.hdf5_key}' not found in HDF5 file. "
                    f"Available keys: {available_keys}"
                )

            data = np.array(f[self.hdf5_key])

        self.logger.debug(f"Loaded {len(data)} samples from {file_path.name}")
        return data

    def _load_hdf5_directory(self, dir_path: Path) -> np.ndarray:
        """Load and concatenate all HDF5 files in directory."""
        # Find all HDF5 files
        h5_files = sorted(list(dir_path.glob('*.h5')) + list(dir_path.glob('*.hdf5')))

        if not h5_files:
            raise FileNotFoundError(f"No HDF5 files found in {dir_path}")

        self.logger.info(f"Found {len(h5_files)} HDF5 files")

        # Load and concatenate
        data_arrays = []
        for file_path in h5_files:
            data = self._load_hdf5_file(file_path)
            data_arrays.append(data)

        concatenated = np.concatenate(data_arrays, axis=0)
        self.logger.info(f"Concatenated {len(h5_files)} files: total {len(concatenated)} samples")

        return concatenated

    def _remove_special_columns(self, data: np.ndarray) -> np.ndarray:
        """
        Remove timestamp and optionally handle continuity column.

        Column structure:
        [timestamp, continuity, feature_1, ..., feature_N]
        or
        [timestamp, feature_1, ..., feature_N]
        or
        [continuity, feature_1, ..., feature_N]
        or
        [feature_1, ..., feature_N]
        """
        columns_to_remove = []

        current_col = 0

        # Remove timestamp (first column if present)
        if self.has_timestamp:
            columns_to_remove.append(current_col)
            current_col += 1
            self.logger.debug("Removing timestamp column (index 0)")

        # Store continuity column index if present (for future use)
        if self.has_continuity:
            self.continuity_col_index = current_col
            # Don't remove continuity yet - may use it for trajectory filtering
            current_col += 1
            self.logger.debug(f"Continuity column at index {self.continuity_col_index}")

        # Remove specified columns
        if columns_to_remove:
            mask = np.ones(data.shape[1], dtype=bool)
            mask[columns_to_remove] = False
            data = data[:, mask]

        return data

    def _get_feature_names(self) -> List[str]:
        """
        Get feature names.

        Returns:
            List of feature names
        """
        if self.feature_names is not None:
            return self.feature_names

        # Auto-generate feature names if not provided
        if self.train_x is not None:
            num_features = self.train_x.shape[-1]
        else:
            # Estimate from data shape
            num_features = 10  # Default fallback

        return [f'feature_{i}' for i in range(num_features)]


class BoatDataLoader(HDF5Loader):
    """
    Specialized loader for RSS paper boat dataset.

    Boat data structure:
    - States: [vx, vy, vz, x, y, z] - velocities and positions (6 dims)
    - Commands: [thrust, rudder] - control inputs (2 dims)
    - File: [timestamp, continuity, vx, vy, vz, x, y, z, thrust, rudder]

    Prediction task:
    - Input: Current and past states + commands
    - Output: Future state predictions (usually velocities: vx, vy, vz)
    """

    def __init__(
        self,
        config: DataLoaderConfig,
        num_command_features: int = 0,
        predict_all_states: bool = False
    ):
        """
        Initialize boat data loader.

        Args:
            config: DataLoaderConfig object
            num_command_features: Number of command/control features (default: 0)
            predict_all_states: If True, predict all state features.
                                If False, predict only velocities (first 3 features)
        """
        # Define boat-specific feature names
        if num_command_features == 0:
            # States only: [vx, vy, vz, x, y, z]
            feature_names = ['vx', 'vy', 'vz', 'x', 'y', 'z']
        elif num_command_features == 2:
            # States + commands: [vx, vy, vz, x, y, z, thrust, rudder]
            feature_names = ['vx', 'vy', 'vz', 'x', 'y', 'z', 'thrust', 'rudder']
        else:
            # Generic names
            num_states = 6
            feature_names = [f'state_{i}' for i in range(num_states)]
            feature_names += [f'cmd_{i}' for i in range(num_command_features)]

        # Set output features
        if predict_all_states:
            # Predict all states (no commands)
            output_features = ['vx', 'vy', 'vz', 'x', 'y', 'z']
        else:
            # Predict only velocities (common for dynamics modeling)
            output_features = ['vx', 'vy', 'vz']

        # Update config with feature names
        config.input_features = feature_names
        config.output_features = output_features

        super().__init__(
            config=config,
            hdf5_key='train_X',
            feature_names=feature_names,
            has_timestamp=True,
            has_continuity=True
        )

        self.num_command_features = num_command_features
        self.predict_all_states = predict_all_states

        self.logger.info(
            f"BoatDataLoader initialized: "
            f"input_features={len(feature_names)}, "
            f"output_features={len(output_features)}, "
            f"commands={num_command_features}"
        )


# Convenience function
def load_boat_data(
    data_path: Union[str, Path],
    sequence_length: int = 10,
    forecast_horizon: int = 1,
    trajectory_length: int = 20,
    num_command_features: int = 0,
    predict_all_states: bool = False,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    normalize: bool = True
) -> dict:
    """
    Convenience function to load boat data with sensible defaults.

    Args:
        data_path: Path to HDF5 file or directory
        sequence_length: Input sequence length
        forecast_horizon: Number of steps to forecast
        trajectory_length: Trajectory length for multi-step evaluation
        num_command_features: Number of command inputs (0, 2, etc.)
        predict_all_states: Predict all states vs only velocities
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        normalize: Apply z-score normalization

    Returns:
        dict: train_x, train_y, val_x, val_y, test_x, test_y, trajectories
    """
    config = DataLoaderConfig(
        sequence_length=sequence_length,
        forecast_horizon=forecast_horizon,
        trajectory_length=trajectory_length,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=1.0 - train_ratio - val_ratio,
        normalize=normalize,
        normalization_method='zscore'
    )

    loader = BoatDataLoader(
        config=config,
        num_command_features=num_command_features,
        predict_all_states=predict_all_states
    )

    return loader.load_and_prepare(data_path)
