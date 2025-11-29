#!/usr/bin/env python3
"""
Unit tests for data loaders.

Tests:
1. DataLoaderConfig validation
2. Sequence generation
3. Trajectory generation
4. Train/val/test splitting (ratio and k-fold)
5. Normalization (z-score and min-max)
6. HDF5 file loading
7. BoatDataLoader functionality
"""

import sys
import unittest
import tempfile
import shutil
from pathlib import Path
import numpy as np
import h5py

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loaders.base_loader import BaseDataLoader, DataLoaderConfig
from data_loaders.hdf5_loader import HDF5Loader, BoatDataLoader, load_boat_data


class MockDataLoader(BaseDataLoader):
    """Mock data loader for testing base class."""

    def __init__(self, config, data):
        super().__init__(config)
        self.mock_data = data

    def _load_raw_data(self, data_path):
        return self.mock_data

    def _get_feature_names(self):
        return [f'feature_{i}' for i in range(self.mock_data.shape[1])]


class TestDataLoaderConfig(unittest.TestCase):
    """Test configuration validation."""

    def test_valid_ratio_config(self):
        """Test valid ratio configuration."""
        config = DataLoaderConfig(
            sequence_length=10,
            forecast_horizon=1,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1
        )
        total = config.train_ratio + config.val_ratio + config.test_ratio
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_invalid_ratio_config(self):
        """Test invalid ratio configuration raises error."""
        with self.assertRaises(ValueError):
            DataLoaderConfig(
                train_ratio=0.7,
                val_ratio=0.2,
                test_ratio=0.2  # Sum > 1.0
            )


class TestSequenceGeneration(unittest.TestCase):
    """Test sequence generation functionality."""

    def setUp(self):
        """Create mock data."""
        # Create simple time series: [0, 1, 2, ..., 99]
        self.data = np.arange(100).reshape(-1, 1).astype(np.float32)

        self.config = DataLoaderConfig(
            sequence_length=5,
            forecast_horizon=2,
            normalize=False
        )

    def test_sequence_generation_shape(self):
        """Test sequence generation produces correct shapes."""
        loader = MockDataLoader(self.config, self.data)

        seq_x, seq_y = loader._generate_sequences(self.data, self.data)

        # Each sequence: X=[5 timesteps], Y=[2 timesteps]
        # From 100 samples: 100 - 5 - 2 + 1 = 94 sequences
        expected_num_sequences = 100 - 5 - 2 + 1
        self.assertEqual(len(seq_x), expected_num_sequences)
        self.assertEqual(seq_x.shape, (expected_num_sequences, 5, 1))
        self.assertEqual(seq_y.shape, (expected_num_sequences, 2, 1))

    def test_sequence_generation_values(self):
        """Test sequence generation produces correct values."""
        loader = MockDataLoader(self.config, self.data)

        seq_x, seq_y = loader._generate_sequences(self.data, self.data)

        # First sequence: X=[0,1,2,3,4], Y=[5,6]
        np.testing.assert_array_equal(seq_x[0], [[0], [1], [2], [3], [4]])
        np.testing.assert_array_equal(seq_y[0], [[5], [6]])

        # Second sequence: X=[1,2,3,4,5], Y=[6,7]
        np.testing.assert_array_equal(seq_x[1], [[1], [2], [3], [4], [5]])
        np.testing.assert_array_equal(seq_y[1], [[6], [7]])

    def test_trajectory_generation_shape(self):
        """Test trajectory generation produces correct shapes."""
        config = DataLoaderConfig(
            sequence_length=5,
            trajectory_length=10,
            normalize=False
        )
        loader = MockDataLoader(config, self.data)

        traj_x, traj_y = loader._generate_trajectories(self.data, self.data)

        # Each trajectory: X=[15 timesteps total], Y=[10 timesteps predictions]
        # Stride is 5 for trajectories, so fewer samples
        self.assertEqual(traj_x.shape[1], 15)  # seq_len + traj_len
        self.assertEqual(traj_y.shape[1], 10)   # traj_len


class TestDataSplitting(unittest.TestCase):
    """Test train/val/test splitting."""

    def setUp(self):
        """Create mock sequences."""
        # 100 sequences
        self.seq_x = np.random.randn(100, 10, 3).astype(np.float32)
        self.seq_y = np.random.randn(100, 1, 2).astype(np.float32)
        self.traj_x = np.random.randn(50, 15, 3).astype(np.float32)
        self.traj_y = np.random.randn(50, 5, 2).astype(np.float32)

    def test_ratio_split(self):
        """Test ratio-based splitting."""
        config = DataLoaderConfig(
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
            normalize=False
        )
        loader = MockDataLoader(config, None)

        splits = loader._split_data(self.seq_x, self.seq_y, self.traj_x, self.traj_y)

        # Check sizes
        train_x, train_y = splits['train']
        val_x, val_y = splits['val']
        test_x, test_y = splits['test']

        self.assertEqual(len(train_x), 70)  # 70% of 100
        self.assertEqual(len(val_x), 20)    # 20% of 100
        self.assertEqual(len(test_x), 10)   # 10% of 100

    def test_kfold_split(self):
        """Test k-fold splitting."""
        config = DataLoaderConfig(
            split_method='kfold',
            n_folds=5,
            test_fold_index=4,
            val_fold_index=3,
            normalize=False
        )
        loader = MockDataLoader(config, None)

        splits = loader._split_data(self.seq_x, self.seq_y, self.traj_x, self.traj_y)

        # Check sizes (5 folds: 20 samples each)
        train_x, _ = splits['train']
        val_x, _ = splits['val']
        test_x, _ = splits['test']

        self.assertEqual(len(train_x), 60)  # 3 folds
        self.assertEqual(len(val_x), 20)    # 1 fold
        self.assertEqual(len(test_x), 20)   # 1 fold


class TestNormalization(unittest.TestCase):
    """Test data normalization."""

    def test_zscore_normalization(self):
        """Test z-score normalization."""
        # Create data with known mean and std
        data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).reshape(-1, 1, 2).astype(np.float32)

        config = DataLoaderConfig(
            sequence_length=1,
            forecast_horizon=1,
            normalize=True,
            normalization_method='zscore',
            train_ratio=1.0,
            val_ratio=0.0,
            test_ratio=0.0
        )

        loader = MockDataLoader(config, None)
        splits = {'train': (data, data)}
        normalized = loader._normalize_splits(splits)

        # Check mean and std are computed
        self.assertIsNotNone(loader.mean)
        self.assertIsNotNone(loader.std)

        # Normalized data should have mean ~0 and std ~1
        norm_data = normalized['train'][0]
        self.assertAlmostEqual(norm_data.mean(), 0.0, places=5)

    def test_minmax_normalization(self):
        """Test min-max normalization."""
        data = np.array([[0.0], [5.0], [10.0]]).reshape(-1, 1, 1).astype(np.float32)

        config = DataLoaderConfig(
            sequence_length=1,
            forecast_horizon=1,
            normalize=True,
            normalization_method='minmax',
            train_ratio=1.0,
            val_ratio=0.0,
            test_ratio=0.0
        )

        loader = MockDataLoader(config, None)
        splits = {'train': (data, data)}
        normalized = loader._normalize_splits(splits)

        # Normalized data should be in [0, 1]
        norm_data = normalized['train'][0]
        self.assertGreaterEqual(norm_data.min(), 0.0)
        self.assertLessEqual(norm_data.max(), 1.0)


class TestHDF5Loader(unittest.TestCase):
    """Test HDF5 file loading."""

    def setUp(self):
        """Create temporary HDF5 file."""
        self.temp_dir = tempfile.mkdtemp()
        self.h5_file = Path(self.temp_dir) / 'test_data.h5'

        # Create HDF5 file with boat-like data
        # Format: [timestamp, continuity, vx, vy, vz, x, y, z]
        data = np.random.randn(200, 8).astype(np.float32)
        data[:, 0] = np.arange(200)  # Timestamp
        data[:, 1] = 1.0              # Continuity (all continuous)

        with h5py.File(self.h5_file, 'w') as f:
            f.create_dataset('train_X', data=data)

    def tearDown(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir)

    def test_load_hdf5_file(self):
        """Test loading single HDF5 file."""
        config = DataLoaderConfig(
            sequence_length=5,
            forecast_horizon=1,
            normalize=False
        )

        loader = HDF5Loader(
            config=config,
            feature_names=['vx', 'vy', 'vz', 'x', 'y', 'z'],
            has_timestamp=True,
            has_continuity=True
        )

        data = loader._load_raw_data(self.h5_file)

        # Should load 200 samples with 8 features
        self.assertEqual(data.shape, (200, 8))

    def test_load_and_prepare(self):
        """Test full load and prepare pipeline."""
        config = DataLoaderConfig(
            sequence_length=5,
            forecast_horizon=1,
            trajectory_length=10,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
            normalize=True
        )

        loader = HDF5Loader(
            config=config,
            feature_names=['vx', 'vy', 'vz', 'x', 'y', 'z'],
            has_timestamp=True,
            has_continuity=True
        )

        splits = loader.load_and_prepare(self.h5_file)

        # Check all splits exist
        self.assertIn('train_x', splits)
        self.assertIn('train_y', splits)
        self.assertIn('val_x', splits)
        self.assertIn('test_x', splits)
        self.assertIn('val_traj_x', splits)

        # Check shapes
        self.assertEqual(splits['train_x'].shape[1], 5)  # sequence_length
        self.assertEqual(splits['train_y'].shape[1], 1)  # forecast_horizon


class TestBoatDataLoader(unittest.TestCase):
    """Test boat-specific data loader."""

    def setUp(self):
        """Create temporary boat data file."""
        self.temp_dir = tempfile.mkdtemp()
        self.h5_file = Path(self.temp_dir) / 'boat_data.h5'

        # Boat data: [timestamp, continuity, vx, vy, vz, x, y, z, thrust, rudder]
        data = np.random.randn(300, 10).astype(np.float32)
        data[:, 0] = np.arange(300)  # Timestamp
        data[:, 1] = 1.0              # Continuity

        with h5py.File(self.h5_file, 'w') as f:
            f.create_dataset('train_X', data=data)

    def tearDown(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir)

    def test_boat_loader_with_commands(self):
        """Test boat loader with command inputs."""
        config = DataLoaderConfig(
            sequence_length=10,
            forecast_horizon=5,
            trajectory_length=20,
            normalize=True
        )

        loader = BoatDataLoader(
            config=config,
            num_command_features=2,  # thrust, rudder
            predict_all_states=False  # Predict only velocities
        )

        splits = loader.load_and_prepare(self.h5_file)

        # Check input has all features (continuity + 6 states + 2 commands = 9)
        # Continuity column is kept but not removed
        self.assertEqual(splits['train_x'].shape[-1], 9)

        # Check output has only velocity features (3)
        # Output doesn't include continuity
        self.assertEqual(splits['train_y'].shape[-1], 3)

    def test_boat_loader_convenience_function(self):
        """Test convenience function for loading boat data."""
        splits = load_boat_data(
            data_path=self.h5_file,
            sequence_length=10,
            forecast_horizon=1,
            num_command_features=2,
            predict_all_states=False
        )

        self.assertIn('train_x', splits)
        self.assertIn('train_y', splits)
        self.assertEqual(splits['train_x'].shape[-1], 9)   # continuity + 6 states + 2 commands
        self.assertEqual(splits['train_y'].shape[-1], 3)   # 3 velocities


if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)
