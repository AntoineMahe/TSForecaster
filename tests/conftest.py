"""Pytest configuration for the tests/ tree.

This file aligns ``pytest tests/`` discovery with the curated list maintained
in ``run_unit_tests.py``. Three categories are excluded:

1. Runnable validation scripts (their helpers happen to start with ``test_``
   but take positional args and rely on a ``main()`` orchestrator).
2. Long-running end-to-end integration tests that aren't meant to run as
   part of a standard unit-test sweep.
3. Tests that depend on specific pre-existing experiment result files that
   may not be present in every checkout.

The excluded files are still exercised by ``run_unit_tests.py``, which
invokes each file as ``python3 tests/<file>.py`` (so they execute via their
``__main__`` block, not via pytest collection).
"""

collect_ignore = [
    # Runnable validation script — has positional-arg helpers and its own main()
    "test_distributional_e2e.py",
    # Long-running end-to-end pipeline test (excluded by run_unit_tests.py)
    "test_pipeline_integration.py",
    # Require specific pre-existing experiment result files
    "test_data_leakage.py",
    "test_stratified_kfold.py",
]
