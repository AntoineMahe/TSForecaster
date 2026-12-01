#!/usr/bin/env python3
"""
Regression test: JINT reproduce.py must not share checkpoints across folds.

``main()`` runs every fold in one process with one temp workdir. Checkpoint
directories used to omit the fold, so fold k silently resumed from the model
of fold k-1 (trained on fold k's test files). With the Trainer resume guard
the old layout makes the second fold raise.
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np

_JINT_DIR = Path(__file__).parent.parent / "experiments" / "paper_reproduction_jint"
# The harness modules import each other as top-level scripts.
sys.path.insert(0, str(_JINT_DIR))


def _load_reproduce():
    """Load the harness by path (another reproduce.py exists elsewhere)."""
    spec = importlib.util.spec_from_file_location(
        "jint_reproduce", _JINT_DIR / "reproduce.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_bag(path: Path, seed: int, n_rows: int = 40) -> None:
    """``[t | v_lin, v_lat, v_rot | cmd_lin, cmd_ang]``, t in 0.2 s steps."""
    rng = np.random.default_rng(seed)
    t = 0.2 * np.arange(1, n_rows + 1)
    values = rng.standard_normal((n_rows, 5)).cumsum(axis=0)
    with h5py.File(path, "w") as f:
        f.create_dataset("train_X", data=np.column_stack([t, values]))


class TestReproduceFolds(unittest.TestCase):
    def test_two_folds_in_one_process(self):
        reproduce = _load_reproduce()
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "out"
            data_dir.mkdir()
            for i in range(10):
                _write_fake_bag(data_dir / f"simu_{i:02d}.bag.h5", seed=i)
            argv = [
                "reproduce.py",
                "--data-dir",
                str(data_dir),
                "--test-folds",
                "1",
                "2",
                "--schemes",
                "uniform",
                "--seeds",
                "1",
                "--iterations",
                "4",
                "--batch-size",
                "8",
            ]
            with (
                mock.patch.object(reproduce, "OUTPUT_DIR", out_dir),
                mock.patch.object(sys, "argv", argv),
            ):
                self.assertEqual(reproduce.main(), 0)
            results = json.loads((out_dir / "comparison.json").read_text())
            self.assertEqual(len(results), 2)


def run_tests():
    """Run all tests."""
    suite = unittest.TestLoader().loadTestsFromTestCase(TestReproduceFolds)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)
