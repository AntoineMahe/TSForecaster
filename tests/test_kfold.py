#!/usr/bin/env python3
"""
Unit tests for k-fold cross-validation implementation.
"""

import unittest
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from kfold import KFoldSplitter, KFoldResults


class TestKFoldSplitter(unittest.TestCase):
    """Test KFoldSplitter class."""

    def setUp(self):
        """Set up test fixtures."""
        self.n_samples = 1000
        self.n_folds = 5

    def test_initialization(self):
        """Test KFoldSplitter initialization."""
        splitter = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)

        self.assertEqual(splitter.n_folds, 5)
        self.assertEqual(splitter.test_idx, 4)
        self.assertEqual(splitter.val_idx, 3)

    def test_initialization_validation(self):
        """Test initialization parameter validation."""
        # n_folds must be >= 3
        with self.assertRaises(ValueError):
            KFoldSplitter(n_folds=2)

        # test_idx must be valid
        with self.assertRaises(ValueError):
            KFoldSplitter(n_folds=5, test_idx=5)

        with self.assertRaises(ValueError):
            KFoldSplitter(n_folds=5, test_idx=-1)

        # val_idx must be valid
        with self.assertRaises(ValueError):
            KFoldSplitter(n_folds=5, val_idx=4)

        with self.assertRaises(ValueError):
            KFoldSplitter(n_folds=5, val_idx=-1)

    def test_split_array_shapes(self):
        """Test that split_array returns correct shapes."""
        data = np.random.randn(self.n_samples, 5)
        splitter = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)

        train, val, test = splitter.split_array(data)

        # Check shapes
        self.assertEqual(len(train.shape), 2)
        self.assertEqual(len(val.shape), 2)
        self.assertEqual(len(test.shape), 2)

        # Check feature dimension preserved
        self.assertEqual(train.shape[1], 5)
        self.assertEqual(val.shape[1], 5)
        self.assertEqual(test.shape[1], 5)

    def test_split_array_no_overlap(self):
        """Test that train/val/test sets don't overlap."""
        # Use unique sequential data to check for overlap
        data = np.arange(1000).reshape(-1, 1)
        splitter = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)

        train, val, test = splitter.split_array(data)

        # Flatten to 1D for easier comparison
        train_flat = train.flatten()
        val_flat = val.flatten()
        test_flat = test.flatten()

        # Check no overlap between sets
        self.assertEqual(len(np.intersect1d(train_flat, val_flat)), 0)
        self.assertEqual(len(np.intersect1d(train_flat, test_flat)), 0)
        self.assertEqual(len(np.intersect1d(val_flat, test_flat)), 0)

    def test_split_array_size_ratios(self):
        """Test approximate size ratios for 5-fold split."""
        data = np.random.randn(1000, 3)
        splitter = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)

        train, val, test = splitter.split_array(data)

        # For 5-fold split:
        # - Test fold: 1/5 of data
        # - Validation fold: 1/4 of remaining = 1/5 of original (approximately)
        # - Training: rest = 3/5 of data
        total_samples = len(train) + len(val) + len(test)

        test_ratio = len(test) / total_samples
        val_ratio = len(val) / total_samples
        train_ratio = len(train) / total_samples

        # Allow some tolerance due to truncation
        self.assertAlmostEqual(test_ratio, 0.2, delta=0.05)
        self.assertAlmostEqual(val_ratio, 0.2, delta=0.05)
        self.assertAlmostEqual(train_ratio, 0.6, delta=0.05)

    def test_split_dataframe(self):
        """Test split_dataframe with pandas DataFrame."""
        df = pd.DataFrame({
            'feature1': np.random.randn(1000),
            'feature2': np.random.randn(1000),
            'feature3': np.random.randn(1000)
        })

        splitter = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_df, val_df, test_df = splitter.split_dataframe(df)

        # Check types
        self.assertIsInstance(train_df, pd.DataFrame)
        self.assertIsInstance(val_df, pd.DataFrame)
        self.assertIsInstance(test_df, pd.DataFrame)

        # Check columns preserved
        self.assertListEqual(list(train_df.columns), list(df.columns))
        self.assertListEqual(list(val_df.columns), list(df.columns))
        self.assertListEqual(list(test_df.columns), list(df.columns))

        # Check no overlap in indices
        train_idx = set(train_df.index)
        val_idx = set(val_df.index)
        test_idx = set(test_df.index)

        self.assertEqual(len(train_idx & val_idx), 0)
        self.assertEqual(len(train_idx & test_idx), 0)
        self.assertEqual(len(val_idx & test_idx), 0)

    def test_different_fold_indices(self):
        """Test that different fold indices produce different splits."""
        data = np.arange(1000).reshape(-1, 1)

        splitter1 = KFoldSplitter(n_folds=5, test_idx=0, val_idx=0)
        train1, val1, test1 = splitter1.split_array(data)

        splitter2 = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train2, val2, test2 = splitter2.split_array(data)

        # Test sets should be different
        self.assertFalse(np.array_equal(test1, test2))

        # Validation sets should be different
        self.assertFalse(np.array_equal(val1, val2))

    def test_get_all_fold_combinations(self):
        """Test get_all_fold_combinations returns correct number."""
        splitter = KFoldSplitter(n_folds=5)
        combinations = splitter.get_all_fold_combinations()

        # For 5 folds: 5 test choices × 4 val choices = 20 combinations
        self.assertEqual(len(combinations), 20)

        # Check all combinations are unique
        self.assertEqual(len(set(combinations)), 20)

        # Check all test indices are valid
        for test_idx, val_idx in combinations:
            self.assertTrue(0 <= test_idx < 5)
            self.assertTrue(0 <= val_idx < 4)

    def test_multidimensional_array(self):
        """Test splitting multidimensional arrays (e.g., image data)."""
        # Simulate 3D data (e.g., time series with multiple features)
        data = np.random.randn(500, 10, 5)  # (samples, timesteps, features)

        splitter = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train, val, test = splitter.split_array(data)

        # Check dimensions preserved
        self.assertEqual(train.shape[1:], (10, 5))
        self.assertEqual(val.shape[1:], (10, 5))
        self.assertEqual(test.shape[1:], (10, 5))

    def test_chronological_ordering_preserved(self):
        """Test that chronological ordering is preserved within each fold."""
        # Create data with timestamps
        data = np.arange(1000).reshape(-1, 1)

        splitter = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train, val, test = splitter.split_array(data)

        # Within each split, values should be in ascending order
        # (chronological ordering preserved)
        self.assertTrue(np.all(train[:-1] < train[1:]))
        self.assertTrue(np.all(val[:-1] < val[1:]))
        self.assertTrue(np.all(test[:-1] < test[1:]))


class TestKFoldResults(unittest.TestCase):
    """Test KFoldResults class."""

    def setUp(self):
        """Set up test fixtures."""
        self.n_folds = 5
        self.results = KFoldResults(n_folds=self.n_folds)

    def test_initialization(self):
        """Test KFoldResults initialization."""
        self.assertEqual(self.results.n_folds, 5)
        self.assertEqual(len(self.results.fold_results), 0)

    def test_add_fold_result(self):
        """Test adding fold results."""
        self.results.add_fold_result(
            fold_number=0,
            test_loss=0.5,
            test_mae=0.3,
            val_loss=0.4,
            val_mae=0.25,
            test_idx=4,
            val_idx=3
        )

        self.assertEqual(len(self.results.fold_results), 1)

        result = self.results.fold_results[0]
        self.assertEqual(result['fold_number'], 0)
        self.assertEqual(result['test_loss'], 0.5)
        self.assertEqual(result['test_mae'], 0.3)
        self.assertEqual(result['val_loss'], 0.4)
        self.assertEqual(result['val_mae'], 0.25)
        self.assertEqual(result['test_idx'], 4)
        self.assertEqual(result['val_idx'], 3)

    def test_add_multiple_folds(self):
        """Test adding multiple fold results."""
        for i in range(5):
            self.results.add_fold_result(
                fold_number=i,
                test_loss=0.5 + i * 0.1,
                test_mae=0.3 + i * 0.05,
                val_loss=0.4 + i * 0.1,
                val_mae=0.25 + i * 0.05,
                test_idx=i,
                val_idx=i % 4
            )

        self.assertEqual(len(self.results.fold_results), 5)

    def test_get_summary_statistics(self):
        """Test computing summary statistics."""
        # Add some fold results
        test_losses = [0.5, 0.6, 0.55, 0.52, 0.58]
        test_maes = [0.3, 0.35, 0.32, 0.31, 0.34]
        val_losses = [0.4, 0.45, 0.42, 0.41, 0.44]
        val_maes = [0.25, 0.28, 0.26, 0.255, 0.27]

        for i in range(5):
            self.results.add_fold_result(
                fold_number=i,
                test_loss=test_losses[i],
                test_mae=test_maes[i],
                val_loss=val_losses[i],
                val_mae=val_maes[i],
                test_idx=i,
                val_idx=i % 4
            )

        summary = self.results.get_summary_statistics()

        # Check summary contains expected keys
        self.assertIn('n_folds', summary)
        self.assertIn('test_loss_mean', summary)
        self.assertIn('test_loss_std', summary)
        self.assertIn('test_mae_mean', summary)
        self.assertIn('test_mae_std', summary)

        # Check computed values
        self.assertEqual(summary['n_folds'], 5)
        self.assertAlmostEqual(summary['test_loss_mean'], np.mean(test_losses))
        self.assertAlmostEqual(summary['test_loss_std'], np.std(test_losses))
        self.assertAlmostEqual(summary['test_mae_mean'], np.mean(test_maes))
        self.assertAlmostEqual(summary['test_mae_std'], np.std(test_maes))

    def test_get_summary_statistics_empty(self):
        """Test that get_summary_statistics raises error when no results."""
        with self.assertRaises(ValueError):
            self.results.get_summary_statistics()

    def test_save_results(self):
        """Test saving results to file."""
        # Add fold results
        for i in range(3):
            self.results.add_fold_result(
                fold_number=i,
                test_loss=0.5 + i * 0.1,
                test_mae=0.3 + i * 0.05,
                val_loss=0.4 + i * 0.1,
                val_mae=0.25 + i * 0.05,
                test_idx=i,
                val_idx=i % 4
            )

        # Save to temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            filepath = f.name

        try:
            self.results.save_results(filepath)

            # Verify file exists and can be loaded
            self.assertTrue(Path(filepath).exists())

            with open(filepath, 'r') as f:
                loaded = json.load(f)

            # Check structure
            self.assertIn('summary', loaded)
            self.assertIn('fold_results', loaded)
            self.assertEqual(len(loaded['fold_results']), 3)

        finally:
            # Clean up
            Path(filepath).unlink(missing_ok=True)

    def test_get_best_fold(self):
        """Test getting best fold by metric."""
        test_losses = [0.6, 0.5, 0.55, 0.7, 0.52]

        for i in range(5):
            self.results.add_fold_result(
                fold_number=i,
                test_loss=test_losses[i],
                test_mae=0.3,
                val_loss=0.4,
                val_mae=0.25,
                test_idx=i,
                val_idx=i % 4
            )

        # Best fold should be fold 1 (test_loss=0.5)
        best_fold = self.results.get_best_fold('test_loss')

        self.assertEqual(best_fold['fold_number'], 1)
        self.assertEqual(best_fold['test_loss'], 0.5)

    def test_additional_metrics(self):
        """Test adding custom additional metrics."""
        self.results.add_fold_result(
            fold_number=0,
            test_loss=0.5,
            test_mae=0.3,
            val_loss=0.4,
            val_mae=0.25,
            test_idx=4,
            val_idx=3,
            additional_metrics={
                'rmse': 0.45,
                'r2': 0.85,
                'training_time': 123.4
            }
        )

        result = self.results.fold_results[0]
        self.assertEqual(result['rmse'], 0.45)
        self.assertEqual(result['r2'], 0.85)
        self.assertEqual(result['training_time'], 123.4)


if __name__ == '__main__':
    unittest.main()
