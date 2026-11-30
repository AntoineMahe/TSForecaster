#!/usr/bin/env python3
"""
Tests for BUG-005: Stratified Sampling + K-fold Incompatibility

Verifies that using both stratified sampling and K-fold CV together:
1. Logs a warning
2. Disables stratified sampling automatically
3. Proceeds with K-fold only
"""

import contextlib
import sys

sys.path.insert(0, "/app")

import logging  # noqa: E402
import unittest  # noqa: E402
from io import StringIO  # noqa: E402

from config import Config  # noqa: E402
from multi_granularity_pipeline import MultiGranularityDataPipeline  # noqa: E402


class TestStratifiedKfoldIncompatibility(unittest.TestCase):
    """Test suite for stratified sampling + K-fold incompatibility detection."""

    def setUp(self):
        """Set up logging capture for each test."""
        self.log_capture = StringIO()
        self.handler = logging.StreamHandler(self.log_capture)
        self.handler.setLevel(logging.WARNING)

        # Get root logger
        logger = logging.getLogger()
        logger.addHandler(self.handler)
        logger.setLevel(logging.WARNING)

    def tearDown(self):
        """Clean up logging handler."""
        logger = logging.getLogger()
        logger.removeHandler(self.handler)

    def test_warning_logged_when_both_enabled(self):
        """Verify warning is logged when both stratified and K-fold are enabled."""
        # Create config with both enabled
        config = Config.from_json(
            "experiments/results/phase2_3h_h5/checkpoints/exp_0000/phase2_3h_h5_exp_0000/config.json"
        )

        # Enable both (phase2 config already has both enabled)
        config.data.use_stratified_sampling = True
        config.data.use_kfold = True

        # Create pipeline (this should trigger the warning)
        pipeline = MultiGranularityDataPipeline(config)

        # Build datasets to trigger the data loading
        with contextlib.suppress(Exception):
            # If it fails for other reasons, that's ok - we just want to check the
            # warning
            train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Check that warning was logged
        log_contents = self.log_capture.getvalue()

        self.assertIn(
            "INCOMPATIBILITY DETECTED",
            log_contents,
            "Should log incompatibility warning when both are enabled",
        )
        self.assertIn(
            "DISABLING stratified sampling",
            log_contents,
            "Should indicate that stratified sampling is being disabled",
        )

        print("✓ Warning logged correctly when both stratified and K-fold enabled")

    def test_stratified_disabled_with_kfold(self):
        """Verify stratified sampling is actually disabled when K-fold is used."""
        # This test verifies the behavior indirectly by checking that
        # the dataset doesn't show signs of stratified sampling

        config = Config.from_json(
            "experiments/results/phase2_3h_h5/checkpoints/exp_0000/phase2_3h_h5_exp_0000/config.json"
        )

        # Enable both
        config.data.use_stratified_sampling = True
        config.data.use_kfold = True
        config.data.n_folds = 3
        config.data.test_idx = 2
        config.data.val_idx = 1

        pipeline = MultiGranularityDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # If stratified sampling was applied, we'd have non-contiguous timestamps
        # If it was properly disabled, timestamps should be contiguous within each split

        # Check that timestamps are reasonably contiguous
        # (Not a perfect test, but good enough to catch the issue)
        import numpy as np
        import pandas as pd

        train_times = pd.to_datetime(pipeline.train_timestamps)

        # Calculate time gaps between consecutive samples
        time_diffs = np.diff(train_times.values).astype("timedelta64[m]").astype(int)

        # With stratified sampling disabled and K-fold enabled:
        # - We should NOT see huge gaps (years) in the middle of train set
        # - There might be small gaps due to data quality, but not multi-year gaps

        max_gap = np.max(time_diffs)

        # If stratified was applied, max gap would be years (hundreds of thousands of
        # minutes)
        # If disabled, max gap should be small (< 100 minutes for continuous data)

        # Note: This threshold might need adjustment based on data characteristics
        # For now, use 1 day (1440 minutes) as threshold
        gap_threshold_minutes = 1440  # 1 day

        self.assertLess(
            max_gap,
            gap_threshold_minutes,
            f"Max time gap in train set ({max_gap} min) suggests stratified sampling "
            "was applied. "
            f"Should be < {gap_threshold_minutes} min when disabled for K-fold.",
        )

        print(f"✓ Stratified sampling properly disabled (max gap: {max_gap} min)")

    def test_stratified_works_when_kfold_disabled(self):
        """Verify stratified sampling still works when K-fold is NOT used."""
        config = Config.from_json(
            "experiments/results/phase2_3h_h5/checkpoints/exp_0000/phase2_3h_h5_exp_0000/config.json"
        )

        # Enable stratified but disable K-fold
        config.data.use_stratified_sampling = True
        config.data.use_kfold = False
        config.data.stratified_ratio = 0.8
        config.data.stratified_periods = 2

        pipeline = MultiGranularityDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # With stratified sampling enabled, we SHOULD see large gaps
        import numpy as np
        import pandas as pd

        train_times = pd.to_datetime(pipeline.train_timestamps)
        time_diffs = np.diff(train_times.values).astype("timedelta64[m]").astype(int)
        max_gap = np.max(time_diffs)

        # With 2 periods, we should see at least one large gap
        # (between the two non-contiguous periods)
        gap_threshold_minutes = 10000  # About 1 week minimum

        self.assertGreater(
            max_gap,
            gap_threshold_minutes,
            f"Max time gap ({max_gap} min) suggests stratified sampling not applied. "
            f"Should be > {gap_threshold_minutes} min with stratified sampling.",
        )

        print(
            f"✓ Stratified sampling works correctly without K-fold (max gap: {max_gap} "
            "min)"
        )

    def test_kfold_works_when_stratified_disabled(self):
        """Verify K-fold works normally when stratified is disabled."""
        config = Config.from_json(
            "experiments/results/phase2_3h_h5/checkpoints/exp_0000/phase2_3h_h5_exp_0000/config.json"
        )

        # Disable stratified, enable K-fold
        config.data.use_stratified_sampling = False
        config.data.use_kfold = True
        config.data.n_folds = 3

        pipeline = MultiGranularityDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Should work without errors
        # Check that we get data
        for x_batch, y_batch in train_ds.take(1):
            self.assertIsNotNone(x_batch)
            self.assertIsNotNone(y_batch)
            break

        print("✓ K-fold works correctly without stratified sampling")


def run_stratified_kfold_tests():
    """Run all stratified + K-fold tests and report results."""
    print("\n" + "=" * 80)
    print("STRATIFIED SAMPLING + K-FOLD COMPATIBILITY TEST SUITE")
    print("=" * 80 + "\n")

    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestStratifiedKfoldIncompatibility)

    # Run with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")

    if result.wasSuccessful():
        print("\n✓ ALL TESTS PASSED - Incompatibility properly handled!")
        return 0
    else:
        print("\n✗ TESTS FAILED - Issue with incompatibility detection!")
        return 1


if __name__ == "__main__":
    import sys

    sys.exit(run_stratified_kfold_tests())
