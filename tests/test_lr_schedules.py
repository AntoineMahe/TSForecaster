#!/usr/bin/env python3
"""Unit tests for WarmupCosineDecay."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.lr_schedules import WarmupCosineDecay  # noqa: E402


def _rate(schedule: WarmupCosineDecay, step: int) -> float:
    return float(schedule(step))


class TestWarmupCosineDecay(unittest.TestCase):
    def test_warmup_only(self):
        s = WarmupCosineDecay(peak=1e-3, warmup_steps=4)
        for step, frac in [(0, 0.25), (1, 0.5), (3, 1.0), (10, 1.0)]:
            self.assertAlmostEqual(_rate(s, step), 1e-3 * frac, places=9)

    def test_decay_only(self):
        s = WarmupCosineDecay(peak=1e-3, warmup_steps=0, decay_steps=10)
        self.assertAlmostEqual(_rate(s, 0), 1e-3, places=9)
        self.assertAlmostEqual(_rate(s, 5), 0.5e-3, places=9)
        self.assertAlmostEqual(_rate(s, 10), 0.0, places=9)

    def test_warmup_then_decay(self):
        s = WarmupCosineDecay(peak=1e-3, warmup_steps=4, decay_steps=10)
        self.assertAlmostEqual(_rate(s, 0), 0.25e-3, places=9)
        self.assertAlmostEqual(_rate(s, 4), 1e-3, places=9)
        t = 3 / 10
        expected = 1e-3 * 0.5 * (1 + math.cos(math.pi * t))
        self.assertAlmostEqual(_rate(s, 7), expected, places=9)
        self.assertAlmostEqual(_rate(s, 14), 0.0, places=9)

    def test_min_fraction(self):
        s = WarmupCosineDecay(
            peak=1e-3, warmup_steps=2, decay_steps=10, min_fraction=0.1
        )
        self.assertAlmostEqual(_rate(s, 2), 1e-3, places=9)
        self.assertAlmostEqual(_rate(s, 7), 1e-3 * (0.1 + 0.9 * 0.5), places=9)
        self.assertAlmostEqual(_rate(s, 12), 1e-4, places=9)

    def test_constant_after_decay_end(self):
        s = WarmupCosineDecay(
            peak=1e-3, warmup_steps=2, decay_steps=5, min_fraction=0.2
        )
        for step in (7, 8, 100, 10_000):
            self.assertAlmostEqual(_rate(s, step), 2e-4, places=9)

    def test_get_config(self):
        s = WarmupCosineDecay(
            peak=1e-3, warmup_steps=2, decay_steps=5, min_fraction=0.2
        )
        self.assertEqual(
            s.get_config(),
            {"peak": 1e-3, "warmup_steps": 2, "decay_steps": 5, "min_fraction": 0.2},
        )

    def test_invalid_arguments(self):
        cases = [
            dict(peak=0.0, warmup_steps=1),
            dict(peak=-1e-3, warmup_steps=1),
            dict(peak=1e-3, warmup_steps=-1, decay_steps=5),
            dict(peak=1e-3, warmup_steps=1, decay_steps=-1),
            dict(peak=1e-3, warmup_steps=0, decay_steps=0),
            dict(peak=1e-3, warmup_steps=1, min_fraction=-0.1),
            dict(peak=1e-3, warmup_steps=1, min_fraction=1.1),
        ]
        for kwargs in cases:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                WarmupCosineDecay(**kwargs)


if __name__ == "__main__":
    unittest.main()
