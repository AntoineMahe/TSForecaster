#!/usr/bin/env python3
"""
Integration tests for stratified sampling with K-fold cross-validation.

Tests the ratio-based stratified sampling feature that applies stratified sampling
only to training data after k-fold splitting, preserving contiguous val/test periods.
"""

import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging  # noqa: E402
import unittest  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kfold import KFoldSplitter  # noqa: E402
from utils.data_sampling import (  # noqa: E402
    StratifiedSamplingError,
    # Deprecated functions for backward compatibility tests
    create_stratified_train_sampler,
    create_stratified_train_sampler_ratio,
    stratified_ratio_sampling,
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


class TestRatioBasedSampling(unittest.TestCase):
    """Test the new ratio-based stratified sampling."""

    def test_ratio_50_percent_samples_half(self):
        """ratio=0.5 should sample approximately 50% of data."""
        df = create_test_dataframe(n_years=5.0, freq="1h")
        original_len = len(df)

        result = stratified_ratio_sampling(df, ratio=0.5, n_periods=3)

        # Should be approximately 50% (allow 5% tolerance for period boundaries)
        ratio_actual = len(result) / original_len
        self.assertAlmostEqual(ratio_actual, 0.5, delta=0.05)

    def test_ratio_80_percent_samples_eighty(self):
        """ratio=0.8 should sample approximately 80% of data."""
        df = create_test_dataframe(n_years=5.0, freq="1h")
        original_len = len(df)

        result = stratified_ratio_sampling(df, ratio=0.8, n_periods=3)

        ratio_actual = len(result) / original_len
        self.assertAlmostEqual(ratio_actual, 0.8, delta=0.05)

    def test_ratio_100_percent_keeps_all(self):
        """ratio=1.0 should keep approximately all data."""
        df = create_test_dataframe(n_years=3.0, freq="1h")
        original_len = len(df)

        result = stratified_ratio_sampling(df, ratio=1.0, n_periods=3)

        # Should be very close to 100%
        ratio_actual = len(result) / original_len
        self.assertGreater(ratio_actual, 0.95)

    def test_invalid_ratio_zero_raises_error(self):
        """ratio=0 should raise error."""
        df = create_test_dataframe(n_years=3.0, freq="1h")

        with self.assertRaises(StratifiedSamplingError) as context:
            stratified_ratio_sampling(df, ratio=0, n_periods=3)

        self.assertIn("(0, 1.0]", str(context.exception))

    def test_invalid_ratio_negative_raises_error(self):
        """Negative ratio should raise error."""
        df = create_test_dataframe(n_years=3.0, freq="1h")

        with self.assertRaises(StratifiedSamplingError):
            stratified_ratio_sampling(df, ratio=-0.5, n_periods=3)

    def test_invalid_ratio_over_one_raises_error(self):
        """ratio > 1.0 should raise error."""
        df = create_test_dataframe(n_years=3.0, freq="1h")

        with self.assertRaises(StratifiedSamplingError):
            stratified_ratio_sampling(df, ratio=1.5, n_periods=3)


class TestRatioSamplingPreservesContiguity(unittest.TestCase):
    """Test that ratio-based sampling preserves val/test contiguity with k-fold."""

    def test_val_test_remain_contiguous_with_train_transform(self):
        """Val and test DataFrames should have contiguous timestamps."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        # Create ratio-based sampler
        sampler = create_stratified_train_sampler_ratio(
            ratio=0.6, n_periods=3, strategy="distributed"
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

        sampler = create_stratified_train_sampler_ratio(
            ratio=0.5, n_periods=3, strategy="distributed"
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


class TestRatioSamplingReducesTrainingSize(unittest.TestCase):
    """Test that ratio-based sampling reduces training data size correctly."""

    def test_training_size_reduced_by_ratio(self):
        """Training data should be reduced according to the specified ratio."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        # First, get original training size without transform
        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_original, val_df, test_df = kfold.split_dataframe(df)
        original_train_len = len(train_original)

        # Now apply 60% ratio sampling
        sampler = create_stratified_train_sampler_ratio(
            ratio=0.6, n_periods=3, strategy="distributed"
        )
        train_sampled, val_df2, test_df2 = kfold.split_dataframe(
            df, train_transform=sampler
        )
        sampled_train_len = len(train_sampled)

        # Training should be reduced to approximately 60%
        reduction_ratio = sampled_train_len / original_train_len
        self.assertAlmostEqual(reduction_ratio, 0.6, delta=0.1)

        # Val and test should be unchanged
        self.assertEqual(len(val_df), len(val_df2))
        self.assertEqual(len(test_df), len(test_df2))


class TestRatioSamplingStrategies(unittest.TestCase):
    """Test different sampling strategies with ratio-based sampling."""

    def test_distributed_strategy(self):
        """Distributed strategy should sample from beginning, middle, and end."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        sampler = create_stratified_train_sampler_ratio(
            ratio=0.5, n_periods=3, strategy="distributed"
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
        """Recent strategy should work with 3 periods."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        sampler = create_stratified_train_sampler_ratio(
            ratio=0.6, n_periods=3, strategy="recent"
        )

        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_df, _, _ = kfold.split_dataframe(df, train_transform=sampler)

        # Should have data
        self.assertGreater(len(train_df), 0)

    def test_edges_strategy(self):
        """Edges strategy should work with 2 periods."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        sampler = create_stratified_train_sampler_ratio(
            ratio=0.5, n_periods=2, strategy="edges"
        )

        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        train_df, _, _ = kfold.split_dataframe(df, train_transform=sampler)

        # Should have data
        self.assertGreater(len(train_df), 0)


class TestBackwardCompatibility(unittest.TestCase):
    """Test backward compatibility with deprecated functions."""

    def test_deprecated_stratified_time_sampling_warns(self):
        """stratified_time_sampling should emit deprecation warning."""
        df = create_test_dataframe(n_years=5.0, freq="1h")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = stratified_time_sampling(df, n_years_total=2.0, n_periods=3)

            # Should have emitted deprecation warning
            self.assertTrue(
                any(issubclass(warning.category, DeprecationWarning) for warning in w),
                "Expected DeprecationWarning from stratified_time_sampling",
            )

            # Should still produce result
            self.assertGreater(len(result), 0)

    def test_deprecated_create_sampler_warns(self):
        """create_stratified_train_sampler should emit deprecation warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sampler = create_stratified_train_sampler(n_years_total=2.0, n_periods=3)

            # Should have emitted deprecation warning
            self.assertTrue(
                any(issubclass(warning.category, DeprecationWarning) for warning in w),
                "Expected DeprecationWarning from create_stratified_train_sampler",
            )

            # Should still be callable
            self.assertTrue(callable(sampler))

    def test_kfold_splitter_works_without_transform(self):
        """KFoldSplitter should work without train_transform (backward compatible)."""
        df = create_test_dataframe(n_years=3.0, freq="1h")

        kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)

        # Should work without train_transform argument
        train_df, val_df, test_df = kfold.split_dataframe(df)

        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases for ratio-based stratified sampling."""

    def test_small_dataset(self):
        """Should handle small datasets gracefully."""
        df = create_test_dataframe(n_years=1.0, freq="1h")

        sampler = create_stratified_train_sampler_ratio(
            ratio=0.8, n_periods=2, strategy="distributed"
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

    def test_works_with_any_kfold_config(self):
        """Ratio-based sampling should work with any k-fold configuration."""
        df = create_test_dataframe(n_years=4.0, freq="1h")

        # Test with different k-fold configurations
        configs = [
            {"n_folds": 3, "test_idx": 2, "val_idx": 1},
            {"n_folds": 5, "test_idx": 4, "val_idx": 3},
            {"n_folds": 10, "test_idx": 9, "val_idx": 8},
        ]

        sampler = create_stratified_train_sampler_ratio(ratio=0.7, n_periods=3)

        for cfg in configs:
            kfold = KFoldSplitter(**cfg)
            train_df, val_df, test_df = kfold.split_dataframe(
                df, train_transform=sampler
            )

            # All should work
            self.assertGreater(len(train_df), 0, f"Failed with config {cfg}")
            self.assertGreater(len(val_df), 0, f"Failed with config {cfg}")
            self.assertGreater(len(test_df), 0, f"Failed with config {cfg}")


class TestFactoryValidation(unittest.TestCase):
    """Test validation in the factory function."""

    def test_factory_validates_ratio_at_creation(self):
        """Factory should validate ratio when created."""
        with self.assertRaises(StratifiedSamplingError):
            create_stratified_train_sampler_ratio(ratio=0)

        with self.assertRaises(StratifiedSamplingError):
            create_stratified_train_sampler_ratio(ratio=-0.5)

        with self.assertRaises(StratifiedSamplingError):
            create_stratified_train_sampler_ratio(ratio=1.5)

    def test_factory_accepts_valid_ratios(self):
        """Factory should accept valid ratios."""
        for ratio in [0.1, 0.5, 0.8, 1.0]:
            sampler = create_stratified_train_sampler_ratio(ratio=ratio)
            self.assertTrue(callable(sampler))


if __name__ == "__main__":
    unittest.main()
