#!/usr/bin/env python3
"""
Unit tests for ExperimentRunner.
"""

import inspect
import sys
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.experiment_runner import ExperimentRunner  # noqa: E402


class TestExperimentRunnerRestoreBestCheckpoint(unittest.TestCase):
    """Test that ExperimentRunner restores best checkpoint after training."""

    def test_run_experiment_restores_best_checkpoint(self):
        """Verify that run_experiment calls restore_best_checkpoint after training.

        This is a regression test using source code inspection to ensure
        the restore_best_checkpoint call is not accidentally removed.
        """
        source = inspect.getsource(ExperimentRunner.run_experiment)
        self.assertIn(
            "restore_best_checkpoint",
            source,
            "ExperimentRunner.run_experiment must call restore_best_checkpoint() "
            "after training and before evaluation",
        )


if __name__ == "__main__":
    print("=" * 70)
    print("Experiment Runner Unit Tests")
    print("=" * 70)
    unittest.main(verbosity=2)
