#!/usr/bin/env python3
"""Tests for ``models/distributional/multistep.py``.

Covers the multi-step distributional output API:
- ``MultiStepDistributionalOutput`` aggregation methods
- The DIST-3 fix in ``horizon_statistics`` (was silently returning None
  for median/q05/q95 due to a broken ``'tfp' in dir()`` guard)
- ``MultiStepPredictor._predict_independent`` is wired to the deliberate
  ``NotImplementedError`` from the DIST-1 fix
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models.distributional.multistep import (  # noqa: E402
    MultiStepDistributionalOutput,
    MultiStepPredictor,
)


class TestMultiStepDistributionalOutput(unittest.TestCase):
    """Aggregation methods over (batch, n_samples, horizon, n_features)."""

    def setUp(self):
        self.batch = 4
        self.n_samples = 30
        self.horizon = 5
        self.n_features = 2
        # Deterministic-ish samples so tests aren't flaky
        rng = np.random.default_rng(seed=0)
        samples = rng.normal(
            size=(self.batch, self.n_samples, self.horizon, self.n_features)
        )
        self.output = MultiStepDistributionalOutput(
            samples=tf.constant(samples, dtype=tf.float32),
            horizon=self.horizon,
        )

    def test_mean_shape(self):
        m = self.output.mean()
        self.assertEqual(tuple(m.shape), (self.batch, self.horizon, self.n_features))

    def test_variance_non_negative(self):
        v = self.output.variance()
        self.assertEqual(tuple(v.shape), (self.batch, self.horizon, self.n_features))
        self.assertTrue(tf.reduce_all(v >= 0).numpy())

    def test_std_is_sqrt_of_variance(self):
        v = self.output.variance().numpy()
        s = self.output.std().numpy()
        np.testing.assert_allclose(s, np.sqrt(v), rtol=1e-5)

    def test_horizon_statistics_returns_concrete_quantile_values(self):
        """DIST-3 regression: median/q05/q95 used to silently be None
        because of a broken ``'tfp' in dir()`` guard. Now uses
        ``np.percentile`` and must return numeric arrays of the right
        shape per horizon step."""
        stats = self.output.horizon_statistics()
        self.assertEqual(len(stats), self.horizon)
        for h, h_stats in enumerate(stats):
            self.assertEqual(h_stats["horizon"], h + 1)
            for key in ("mean", "std", "median", "q05", "q95"):
                value = h_stats[key]
                self.assertIsNotNone(value, f"{key} at horizon {h} is None")
                self.assertEqual(value.shape, (self.batch, self.n_features))
                self.assertTrue(np.all(np.isfinite(value)))
            # Quantile ordering: q05 <= median <= q95
            self.assertTrue(np.all(h_stats["q05"] <= h_stats["median"] + 1e-6))
            self.assertTrue(np.all(h_stats["median"] <= h_stats["q95"] + 1e-6))


class TestMultiStepPredictorIndependentRaises(unittest.TestCase):
    """DIST-1 regression: the buggy independent strategy now raises
    ``NotImplementedError`` rather than silently producing identical
    predictions for every horizon. The autoregressive path is intentionally
    not exercised here — it requires a real distributional model."""

    def test_independent_raises_with_clear_message(self):
        predictor = MultiStepPredictor(
            model=object(),  # never called: should fail before model is touched
            horizon=4,
            strategy="independent",
        )
        x = tf.zeros((1, 8, 3))
        with self.assertRaises(NotImplementedError) as ctx:
            predictor.predict(x)
        msg = str(ctx.exception)
        self.assertIn("predict_distribution", msg)


if __name__ == "__main__":
    unittest.main()
