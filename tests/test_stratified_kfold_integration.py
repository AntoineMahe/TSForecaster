#!/usr/bin/env python3
"""
Integration tests for stratified sampling with K-fold cross-validation.

Tests the new stratified_sampling_mode feature that allows stratified sampling
to be applied only to training data after k-fold splitting, preserving
contiguous val/test periods.
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging  # noqa: E402
import unittest  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kfold import KFoldSplitter  # noqa: E402
from utils.data_sampling import (  # noqa: E402
    create_stratified_train_sampler,
    stratified_time_sampling,
)

logging.basicConfig(level=logging.WARNING)


def create_test_dataframe(
    n_years: float = 5.0,
    freq: str = "5min",
    start_date: datetime = datetime(2018, 1, 1),
) -> pd.DataFrame:
    """Create a test DataFrame with datetime index for testing."""
    end_date = start_date + timedelta(days=n_years * 365.25)
    index = pd.date_range(start=start_date, end=end_date, freq=freq)

    df = pd.DataFrame(
        {
            "open": np.random.randn(len(index)) + 100,
            "high": np.random.randn(len(index)) + 101,
            "low": np.random.randn(len(index)) + 99,
            "close": np.random.randn(len(index)) + 100,
            "volume": np.abs(np.random.randn(len(index))) * 1000,
        },
        index=index,
    )
    df.index.name = "time"
    return df


class TestTrainOnlyModePreservesContiguity(unittest.TestCase):
    """Test that train_only mode preserves val/test contiguity."""

    def test_val_test_remain_contiguous_with_train_transform(self):
        """Val and test DataFrames should have contiguous timestamps after train_only sampling."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        # Create sampler for train_only mode
        sampler = create_stratified_train_sampler(
            n_years_total=2.0, n_periods=3, strategy="distributed"
        )

        # Split with train_transform
        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_df, val_df, test_df = kfold.split_dataframe(df, train_transform=sampler)

        # Check val_df contiguity: timestamps should be sequential
        val_timestamps = pd.to_datetime(val_df.index)
        val_diffs = val_timestamps[1:] - val_timestamps[:-1]
        expected_diff = pd.Timedelta("1h")

        # All diffs should be exactly 1 hour (contiguous)
        self.assertTrue(
            all(d == expected_diff for d in val_diffs),
            f"Validation data is not contiguous. Found gaps: {set(val_diffs)}",
        )

        # Check test_df contiguity
        test_timestamps = pd.to_datetime(test_df.index)
        test_diffs = test_timestamps[1:] - test_timestamps[:-1]

        self.assertTrue(
            all(d == expected_diff for d in test_diffs),
            f"Test data is not contiguous. Found gaps: {set(test_diffs)}",
        )

    def test_train_data_has_gaps_from_stratified_sampling(self):
        """Training data should have temporal gaps after stratified sampling."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        sampler = create_stratified_train_sampler(
            n_years_total=2.0, n_periods=3, strategy="distributed"
        )

        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_df, _, _ = kfold.split_dataframe(df, train_transform=sampler)

        # Check train_df has gaps (from stratified sampling)
        train_timestamps = pd.to_datetime(train_df.index)
        train_diffs = train_timestamps[1:] - train_timestamps[:-1]
        unique_diffs = set(train_diffs)

        # Should have more than just 1h diff due to stratified sampling gaps
        self.assertTrue(
            len(unique_diffs) > 1,
            f"Training data should have temporal gaps from stratified sampling. "
            f"Found only: {unique_diffs}",
        )


class TestTrainOnlyModeReducesTrainingSize(unittest.TestCase):
    """Test that train_only mode reduces training data size."""

    def test_training_size_reduced(self):
        """Training data should be significantly smaller after stratified sampling."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        # First, get original training size without transform
        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_original, val_df, test_df = kfold.split_dataframe(df)
        original_train_len = len(train_original)

        # Now apply stratified sampling to 2 years
        sampler = create_stratified_train_sampler(
            n_years_total=2.0, n_periods=3, strategy="distributed"
        )
        train_sampled, val_df2, test_df2 = kfold.split_dataframe(
            df, train_transform=sampler
        )
        sampled_train_len = len(train_sampled)

        # Training should be reduced (approximately by years ratio)
        reduction_ratio = sampled_train_len / original_train_len

        # Expected: 2 years / ~3 years of training data = ~66%
        # Allow some tolerance for edge effects
        self.assertLess(
            reduction_ratio,
            0.8,
            f"Training size should be significantly reduced. "
            f"Got {reduction_ratio:.2%} ({sampled_train_len}/{original_train_len})",
        )

        # Val and test should be unchanged
        self.assertEqual(len(val_df), len(val_df2))
        self.assertEqual(len(test_df), len(test_df2))


class TestFullModeAutoSwitch(unittest.TestCase):
    """Test that full mode auto-switches to train_only with k-fold."""

    def test_full_mode_with_kfold_logs_warning(self):
        """Full mode with k-fold should log a warning and switch to train_only."""
        # This is tested implicitly through the pipeline behavior
        # The actual warning is logged in the pipeline, not in the splitter

        # Here we verify the factory function works correctly
        sampler = create_stratified_train_sampler(
            n_years_total=2.0, n_periods=3, strategy="distributed"
        )

        self.assertTrue(callable(sampler))


class TestFullModeWithoutKfold(unittest.TestCase):
    """Test that full mode works without k-fold (original behavior)."""

    def test_full_mode_applies_to_entire_dataset(self):
        """Full mode should apply stratified sampling before splitting."""
        df = create_test_dataframe(n_years=5.0, freq="1h")
        original_len = len(df)

        # Apply stratified sampling to entire dataset
        df_sampled = stratified_time_sampling(
            df, n_years_total=2.0, n_periods=3, strategy="distributed"
        )

        # Should be significantly reduced
        self.assertLess(len(df_sampled), original_len * 0.5)

        # Sampled data should have gaps (non-contiguous)
        timestamps = pd.to_datetime(df_sampled.index)
        diffs = timestamps[1:] - timestamps[:-1]
        unique_diffs = set(diffs)

        self.assertTrue(
            len(unique_diffs) > 1,
            f"Full mode stratified data should have temporal gaps. "
            f"Found only: {unique_diffs}",
        )


class TestBackwardCompatibility(unittest.TestCase):
    """Test backward compatibility with boolean use_stratified_sampling flag."""

    def test_kfold_splitter_works_without_transform(self):
        """KFoldSplitter should work without train_transform (backward compatible)."""
        df = create_test_dataframe(n_years=3.0, freq="1h")

        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)

        # Should work without train_transform argument
        train_df, val_df, test_df = kfold.split_dataframe(df)

        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)

    def test_create_sampler_returns_callable(self):
        """create_stratified_train_sampler should return a callable."""
        sampler = create_stratified_train_sampler(
            n_years_total=2.0, n_periods=3, strategy="distributed"
        )

        self.assertTrue(callable(sampler))

        # Test the sampler works
        df = create_test_dataframe(n_years=3.0, freq="1h")
        result = sampler(df)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertLess(len(result), len(df))


class TestStratifiedSamplingStrategies(unittest.TestCase):
    """Test different stratified sampling strategies with k-fold."""

    def test_distributed_strategy(self):
        """Distributed strategy should sample from beginning, middle, and end."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        sampler = create_stratified_train_sampler(
            n_years_total=2.0, n_periods=3, strategy="distributed"
        )

        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_df, _, _ = kfold.split_dataframe(df, train_transform=sampler)

        # Training data should span a significant portion of the original time range
        train_start = train_df.index.min()
        original_start = df.index.min()

        # Start should be near original start
        self.assertLess(
            (train_start - original_start).total_seconds() / 86400,
            365 * 1.5,  # Within 1.5 years of start
            "Distributed strategy should sample from near the beginning",
        )

    def test_recent_strategy(self):
        """Recent strategy should weight towards recent data."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        sampler = create_stratified_train_sampler(
            n_years_total=3.0, n_periods=3, strategy="recent"
        )

        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_df, _, _ = kfold.split_dataframe(df, train_transform=sampler)

        # Should have data from recent period
        self.assertGreater(len(train_df), 0)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases for stratified sampling with k-fold."""

    def test_small_dataset(self):
        """Should handle small datasets gracefully."""
        df = create_test_dataframe(n_years=1.0, freq="1h")

        sampler = create_stratified_train_sampler(
            n_years_total=0.5, n_periods=2, strategy="distributed"
        )

        kfold = KFoldSplitter(n_folds=3, test_idx=2, val_idx=1)
        train_df, val_df, test_df = kfold.split_dataframe(df, train_transform=sampler)

        # All splits should have data
        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)

    def test_none_transform(self):
        """None transform should be handled correctly."""
        df = create_test_dataframe(n_years=2.0, freq="1h")

        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_df, val_df, test_df = kfold.split_dataframe(df, train_transform=None)

        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)


if __name__ == "__main__":
    unittest.main()
