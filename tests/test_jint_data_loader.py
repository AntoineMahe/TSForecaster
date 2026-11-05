#!/usr/bin/env python3
"""
Regression tests for the JINT Heron-USV loader's file layout handling.

The boat_simu files store ``[t | v_lin, v_lat, v_rot | cmd_lin, cmd_ang]``.
Before the fix, the timestamp was kept as an input feature and selected as
target 0 by the default ``state_indices=(0, 1, 2)``.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

# The harness modules import each other as top-level scripts.
sys.path.insert(
    0, str(Path(__file__).parent.parent / "experiments" / "paper_reproduction_jint")
)

from data_loader import (  # noqa: E402
    TIMESTAMP_COLUMN,
    _read_one_file,
    _windows_for_files,
)


def _write_file(path: Path, arr: np.ndarray) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("train_X", data=arr)


def _trajectory(n: int = 20) -> np.ndarray:
    """``[t | 3 states | 2 cmds]`` with distinguishable column values."""
    t = 0.4 + 0.2 * np.arange(n)
    cols = [t] + [np.full(n, 10.0 * (k + 1)) + np.arange(n) for k in range(5)]
    return np.stack(cols, axis=1)


class TestJINTTimestampHandling(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_timestamp_column_is_first(self):
        self.assertEqual(TIMESTAMP_COLUMN, 0)

    def test_read_drops_timestamp(self):
        raw = _trajectory()
        path = self.dir / "a.bag.h5"
        _write_file(path, raw)

        arr = _read_one_file(path)

        self.assertEqual(arr.shape, (raw.shape[0], 5))
        np.testing.assert_allclose(arr, raw[:, 1:], rtol=1e-6)

    def test_targets_are_states_not_timestamp(self):
        raw = _trajectory()
        path = self.dir / "a.bag.h5"
        _write_file(path, raw)

        X, y, _ = _windows_for_files(
            [path], sequence_length=3, horizon=2, state_indices=(0, 1, 2)
        )

        self.assertEqual(X.shape[-1], 5)
        # First window's first target step = raw row 3, state columns 1..3.
        np.testing.assert_allclose(y[0, 0], raw[3, 1:4], rtol=1e-6)

    def test_non_monotone_first_column_fails_loudly(self):
        raw = _trajectory()
        raw[5, 0] = raw[4, 0]  # timestamp no longer strictly increasing
        path = self.dir / "bad.bag.h5"
        _write_file(path, raw)

        with self.assertRaises(ValueError):
            _read_one_file(path)


if __name__ == "__main__":
    unittest.main()
