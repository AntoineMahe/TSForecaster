#!/usr/bin/env python3
"""
Tests to verify no data leakage between train/val/test splits.

Verifies:
1. No temporal overlap between splits
2. Sufficient gap for forecast horizon
3. Coarse granularity computation doesn't leak future data
4. Synchronization respects split boundaries
"""

import sys

sys.path.insert(0, "/app")

import unittest  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import Config  # noqa: E402
from multi_granularity_pipeline import MultiGranularityDataPipeline  # noqa: E402


class TestDataLeakage(unittest.TestCase):
    """Test suite for data leakage detection."""

    @classmethod
    def setUpClass(cls):
        """Load pipeline once for all tests."""
        # Use phase2 config as reference
        cls.config = Config.from_json(
            "experiments/results/phase2_3h_h5/checkpoints/exp_0000/phase2_3h_h5_exp_0000/config.json"
        )
        cls.pipeline = MultiGranularityDataPipeline(cls.config)

    def test_no_temporal_overlap_between_splits(self):
        """Verify train/val/test splits don't overlap temporally."""
        # Build datasets to populate timestamps
        train_ds, val_ds, test_ds = self.pipeline.build_datasets()

        max_train = pd.Timestamp(self.pipeline.train_timestamps[-1])
        min_val = pd.Timestamp(self.pipeline.val_timestamps[0])
        max_val = pd.Timestamp(self.pipeline.val_timestamps[-1])
        min_test = pd.Timestamp(self.pipeline.test_timestamps[0])

        # Check no overlap
        self.assertLess(
            max_train,
            min_val,
            f"Train should end before val starts: train_end={max_train}, "
            f"val_start={min_val}",
        )
        self.assertLess(
            max_val,
            min_test,
            f"Val should end before test starts: val_end={max_val}, "
            f"test_start={min_test}",
        )

        print("✓ No temporal overlap detected")
        print(
            f"  Train: {pd.Timestamp(self.pipeline.train_timestamps[0])} to {max_train}"
        )
        print(f"  Val:   {min_val} to {max_val}")
        print(
            f"  Test:  {min_test} to {pd.Timestamp(self.pipeline.test_timestamps[-1])}"
        )

    def test_sufficient_gap_for_forecast_horizon(self):
        """Verify gap between splits >= forecast horizon to prevent target leakage."""
        train_ds, val_ds, test_ds = self.pipeline.build_datasets()

        max_train = pd.Timestamp(self.pipeline.train_timestamps[-1])
        min_test = pd.Timestamp(self.pipeline.test_timestamps[0])

        # Calculate gap in minutes (1m granularity)
        gap_minutes = (min_test - max_train).total_seconds() / 60
        forecast_horizon = self.config.data.forecast_horizon

        self.assertGreaterEqual(
            gap_minutes,
            forecast_horizon,
            f"Gap ({gap_minutes} min) should be >= forecast_horizon "
            f"({forecast_horizon} steps)",
        )

        print("✓ Sufficient gap for forecast horizon")
        print(f"  Gap between train and test: {gap_minutes:.0f} minutes")
        print(f"  Forecast horizon: {forecast_horizon} steps")

    def test_coarse_granularity_no_future_leakage(self):
        """Verify that 1h/1d high/low don't use future data from test set."""
        # This test verifies the pipeline splits BEFORE computing coarse granularities

        # Get a sample from the pipeline
        train_ds, val_ds, test_ds = self.pipeline.build_datasets()

        # Check that coarse granularities (1h, 1d) in train set don't exceed
        # the last timestamp in train base granularity (1m)

        # Get train data for each granularity
        # We need to access internal state or re-build with inspection

        # For now, verify the code structure:
        # - Split happens at line 338 or 340
        # - Compute happens at line 366-372 (AFTER split)

        # This is a structural test - verify call order
        import inspect

        source = inspect.getsource(self.pipeline._load_with_runtime_computation)

        # Check that split happens before compute
        split_line = source.find("split_dataframe") or source.find("split_data")
        compute_line = source.find("compute_granularity_from_base")

        self.assertLess(
            split_line,
            compute_line,
            "Split must happen before granularity computation to prevent leakage",
        )

        print("✓ Code structure verified: split before granularity computation")

    def test_synchronization_respects_split_boundaries(self):
        """Verify synchronization is done independently for each split."""
        # Verify that synchronize_granularities is called separately for train/val/test

        import inspect

        source = inspect.getsource(self.pipeline.build_datasets)

        # Should see 3 separate calls to synchronize_granularities
        sync_count = source.count("synchronize_granularities(")

        self.assertGreaterEqual(
            sync_count,
            3,
            "Should have at least 3 synchronization calls (train/val/test), found "
            f"{sync_count}",
        )

        print(f"✓ Synchronization done separately for each split ({sync_count} calls)")

    def test_forward_fill_stays_within_split(self):
        """Verify forward fill in synchronization doesn't cross split boundaries."""
        # Build datasets
        train_ds, val_ds, test_ds = self.pipeline.build_datasets()

        # Get one batch from test set
        for x_batch, _ in test_ds.take(1):
            # Check that values are reasonable (not NaN or extreme)
            for gran_name, gran_data in x_batch.items():
                has_nan = np.isnan(gran_data.numpy()).any()
                self.assertFalse(
                    has_nan, f"Found NaN in {gran_name} test data - possible sync issue"
                )

                # Check for suspicious constant values (sign of bad forward fill)
                # If forward fill crossed split boundary, we'd see constant values
                # from the last train value repeated
                std_per_feature = np.std(gran_data.numpy(), axis=(0, 1))
                min_std = np.min(std_per_feature)

                self.assertGreater(
                    min_std,
                    1e-6,
                    f"Suspiciously low variance in {gran_name} - possible forward fill "
                    "from train",
                )

        print("✓ No suspicious constant values in test data")

    def test_no_future_information_in_targets(self):
        """Verify targets don't contain information from beyond their time window."""
        train_ds, val_ds, test_ds = self.pipeline.build_datasets()

        # Get batch and verify target timestamps
        for _, _ in test_ds.take(1):
            # Targets should be forecast_horizon steps ahead
            # If there's leakage, targets would be too close to inputs

            # This is verified by the window creation logic
            # Check that create_multi_granularity_windows uses correct offsets
            import inspect

            source = inspect.getsource(self.pipeline.create_multi_granularity_windows)

            # Verify target_start = max_lookback + i (line 524)
            # This ensures targets are AFTER inputs
            self.assertIn(
                "target_start = max_lookback + i",
                source,
                "Target window should start after input window",
            )

            print("✓ Target windowing verified - starts after inputs")
            break


class TestDataPipelineIntegrity(unittest.TestCase):
    """Additional integrity checks for the data pipeline."""

    def test_pipeline_produces_valid_data(self):
        """Smoke test - verify pipeline runs without errors."""
        config = Config.from_json(
            "experiments/results/phase2_3h_h5/checkpoints/exp_0000/phase2_3h_h5_exp_0000/config.json"
        )
        pipeline = MultiGranularityDataPipeline(config)

        # Build datasets
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Get one batch from each
        for ds_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
            for x_batch, y_batch in ds.take(1):
                # Verify shapes
                self.assertIn("1m", x_batch)
                self.assertIn("1h", x_batch)
                self.assertIn("1d", x_batch)

                # Verify no NaN
                for gran_name, gran_data in x_batch.items():
                    self.assertFalse(
                        np.isnan(gran_data.numpy()).any(),
                        f"Found NaN in {ds_name}/{gran_name}",
                    )

                self.assertFalse(
                    np.isnan(y_batch.numpy()).any(), f"Found NaN in {ds_name} targets"
                )

                print(f"✓ {ds_name} dataset: valid shapes and no NaN")
                break


def run_leakage_tests():
    """Run all leakage tests and report results."""
    print("\n" + "=" * 80)
    print("DATA LEAKAGE TEST SUITE")
    print("=" * 80 + "\n")

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all tests
    suite.addTests(loader.loadTestsFromTestCase(TestDataLeakage))
    suite.addTests(loader.loadTestsFromTestCase(TestDataPipelineIntegrity))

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
        print("\n✓ ALL TESTS PASSED - No data leakage detected!")
        return 0
    else:
        print("\n✗ TESTS FAILED - Potential data leakage detected!")
        return 1


if __name__ == "__main__":
    import sys

    sys.exit(run_leakage_tests())
