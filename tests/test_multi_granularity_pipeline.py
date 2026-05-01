#!/usr/bin/env python3
"""Tests for ``multi_granularity_pipeline.py`` building blocks.

Coverage of the pipeline outside the MGP-B1 leakage check
(``test_multi_granularity_causality.py``). We exercise the parts that can
be tested without spinning up a database or external data source:

- ``synchronize_granularities`` (forward-fill alignment)
- ``normalize_data`` (train-only stats applied to all splits)
- ``create_multi_granularity_windows`` (sliding-window construction)
- ``denormalize`` (inverse normalization, including the M7 bounds check)
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from multi_granularity_pipeline import MultiGranularityDataPipeline  # noqa: E402


def _make_pipeline_stub(granularities, steps, forecast_horizon=2, features=None):
    """Build a MultiGranularityDataPipeline without going through __init__'s
    DataSource construction. We only need the methods that don't touch the
    data source, so we set the attributes manually."""
    pipeline = MultiGranularityDataPipeline.__new__(MultiGranularityDataPipeline)
    pipeline.granularities = granularities
    pipeline.base_granularity = granularities[0]
    pipeline.steps_per_granularity = steps
    pipeline.config = SimpleNamespace(
        data=SimpleNamespace(
            features=features or ["open", "high", "low", "close", "volume"],
            forecast_horizon=forecast_horizon,
        ),
        training=SimpleNamespace(target_offset=0),
    )
    pipeline.normalization_stats = {}
    import logging

    pipeline.logger = logging.getLogger("MultiGranularityPipelineTest")
    return pipeline


class TestSynchronizeGranularities(unittest.TestCase):
    """``synchronize_granularities`` aligns coarser frames to base
    timestamps via forward fill."""

    def test_aligns_to_base_timestamps(self):
        pipeline = _make_pipeline_stub(["5m", "1h"], {"5m": 4, "1h": 2})

        # Base spans 00:00 to 01:55 (24 5m bars across 2 hours)
        base_idx = pd.date_range("2026-01-01 00:00", periods=24, freq="5min")
        base = pd.DataFrame(
            {"open": np.arange(24), "close": np.arange(24)}, index=base_idx
        )

        # Two 1h coarse bars at 01:00 and 02:00 (post-MGP-B1: bars are
        # timestamped at the right edge of their window).
        coarse_idx = pd.DatetimeIndex(["2026-01-01 01:00", "2026-01-01 02:00"])
        coarse = pd.DataFrame(
            {"open": [10.0, 20.0], "close": [10.0, 20.0]}, index=coarse_idx
        )

        out = pipeline.synchronize_granularities(
            {"5m": base, "1h": coarse}, base_timestamps=base_idx
        )

        # Base granularity is returned as-is.
        pd.testing.assert_frame_equal(out["5m"], base)

        # Reindex+ffill behaviour: at each base timestamp, the coarse
        # frame's most recent bar (timestamp <= base_ts) wins. With bars
        # at 01:00 and 02:00 and base from 00:00..01:55:
        #   - base in [00:00, 00:55]: ffill yields NaN, then bfill fills
        #     with the next available value (10.0 at 01:00).
        #   - base in [01:00, 01:55]: picks bar at 01:00 → 10.0 (no future leak).
        # The bar at 02:00 never appears in the aligned frame (past the
        # base range), so the column is uniformly 10.0 after bfill.
        self.assertEqual(len(out["1h"]), 24)
        self.assertTrue(np.allclose(out["1h"]["close"].values, 10.0))
        self.assertFalse(out["1h"]["close"].isna().any())


class TestNormalizeData(unittest.TestCase):
    """Normalization stats must come from training only, then be applied
    unchanged to val/test."""

    def test_stats_from_train_applied_to_all(self):
        pipeline = _make_pipeline_stub(["5m"], {"5m": 4}, features=["a", "b"])

        train = pd.DataFrame({"a": [0, 2, 4, 6], "b": [10, 20, 30, 40]})
        val = pd.DataFrame({"a": [100, 200], "b": [-5, -10]})
        test = pd.DataFrame({"a": [-50], "b": [0]})

        train_n, val_n, test_n = pipeline.normalize_data(
            {"5m": train}, {"5m": val}, {"5m": test}
        )

        # Stats stored on pipeline match training data
        stats = pipeline.normalization_stats["5m"]
        np.testing.assert_allclose(stats["mean"], train.mean().values)
        np.testing.assert_allclose(stats["std"], train.std(ddof=0).values)

        # Train normalizes to ~zero mean
        np.testing.assert_allclose(train_n["5m"].mean(axis=0), 0, atol=1e-6)
        # Val/test use train stats (so their normalized values are NOT
        # zero-mean — that's the point: stats don't peek at val/test)
        self.assertNotAlmostEqual(val_n["5m"].mean(), 0)
        self.assertNotAlmostEqual(test_n["5m"].mean(), 0)

    def test_zero_std_does_not_divide_by_zero(self):
        pipeline = _make_pipeline_stub(["5m"], {"5m": 4}, features=["constant"])

        train = pd.DataFrame({"constant": [5.0, 5.0, 5.0]})
        val = pd.DataFrame({"constant": [5.0]})
        test = pd.DataFrame({"constant": [5.0]})

        train_n, _, _ = pipeline.normalize_data(
            {"5m": train}, {"5m": val}, {"5m": test}
        )
        # std=0 is replaced with 1, so normalized constant = (5 - 5) / 1 = 0
        self.assertTrue(np.all(np.isfinite(train_n["5m"])))
        np.testing.assert_allclose(train_n["5m"], 0)


class TestCreateMultiGranularityWindows(unittest.TestCase):
    """Sliding-window construction over multi-granularity inputs."""

    def test_window_shapes(self):
        pipeline = _make_pipeline_stub(
            ["5m", "1h"], steps={"5m": 6, "1h": 3}, forecast_horizon=2
        )

        # Synchronized arrays — both have the same length (= base length)
        n = 50
        n_features = 5
        data = {
            "5m": np.random.randn(n, n_features),
            "1h": np.random.randn(n, n_features),
        }

        target_indices = [3]  # predict feature 3 only
        X_dict, y = pipeline.create_multi_granularity_windows(data, target_indices)

        # max_lookback = max(6, 3) = 6; total_needed = 6 + 0 + 2 = 8
        # num_samples = 50 - 8 + 1 = 43
        self.assertEqual(X_dict["5m"].shape, (43, 6, n_features))
        self.assertEqual(X_dict["1h"].shape, (43, 3, n_features))
        self.assertEqual(y.shape, (43, 2, 1))

    def test_not_enough_data_raises(self):
        pipeline = _make_pipeline_stub(["5m"], steps={"5m": 10}, forecast_horizon=5)
        data = {"5m": np.random.randn(8, 3)}
        with self.assertRaisesRegex(ValueError, "Not enough data"):
            pipeline.create_multi_granularity_windows(data, target_indices=[0])


class TestDenormalize(unittest.TestCase):
    """``denormalize`` is the inverse of ``normalize_data``. The M7 fix
    in pass 1 added a bounds check on ``feature_idx``."""

    def test_inverse_of_normalize(self):
        pipeline = _make_pipeline_stub(["5m"], {"5m": 4}, features=["a"])
        pipeline.normalization_stats["5m"] = {
            "mean": np.array([10.0]),
            "std": np.array([2.0]),
        }
        normalized = np.array([0.0, 1.0, -1.0])
        out = pipeline.denormalize(normalized, granularity="5m", feature_idx=0)
        np.testing.assert_allclose(out, [10.0, 12.0, 8.0])

    def test_out_of_range_feature_idx_raises(self):
        """M7 regression: feature_idx must be bounds-checked with a clear
        error rather than letting a numpy IndexError surface much later."""
        pipeline = _make_pipeline_stub(["5m"], {"5m": 4}, features=["a"])
        pipeline.normalization_stats["5m"] = {
            "mean": np.array([10.0]),
            "std": np.array([2.0]),
        }
        with self.assertRaises(IndexError):
            pipeline.denormalize(np.array([0.0]), granularity="5m", feature_idx=5)


if __name__ == "__main__":
    unittest.main()
