#!/usr/bin/env python3
"""
Profiling utilities using cProfile for performance monitoring.

Based on tests/test_utils.py profiling approach - uses cProfile for detailed
performance analysis, with added support for collecting phase-level statistics
and saving JSON reports.

Usage:
    from utils.profiling import profile_function, profile_block, PhaseProfiler

    # Decorator
    @profile_function
    def expensive_operation():
        ...

    # Context manager
    with profile_block("data_loading"):
        load_data()

    # Phase-level profiling with JSON reports
    profiler = PhaseProfiler(enabled=True)
    with profiler.profile("training"):
        train()
    profiler.save_report("results/profiling.json")
"""

import time
import functools
import cProfile
import pstats
import json
import numpy as np
from io import StringIO
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional
import logging


# Global configuration
ENABLE_PROFILING = True
PROFILE_THRESHOLD = 0.5  # Print profiling details for operations slower than this


def profile_function(func):
    """
    Decorator to profile a function using cProfile.

    Prints timing and profiling details if execution exceeds PROFILE_THRESHOLD.

    Usage:
        @profile_function
        def my_function(x, y):
            return x + y
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not ENABLE_PROFILING:
            return func(*args, **kwargs)

        logger = logging.getLogger(func.__module__)
        func_name = f"{func.__module__}.{func.__name__}"

        profiler = cProfile.Profile()
        profiler.enable()

        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            elapsed = time.perf_counter() - start
            profiler.disable()

            logger.debug(f"{func.__name__} took {elapsed:.4f}s")

            # Print detailed profiling if slow
            if elapsed > PROFILE_THRESHOLD:
                logger.warning(
                    f"Slow operation detected: {func_name} took {elapsed:.4f}s"
                )
                s = StringIO()
                ps = pstats.Stats(profiler, stream=s)
                ps.strip_dirs()
                ps.sort_stats("cumulative")
                ps.print_stats(10)

                logger.info("Top 10 functions by cumulative time:")
                for line in s.getvalue().split("\n")[:15]:
                    if line.strip():
                        logger.info(f"  {line}")

    return wrapper


@contextmanager
def profile_block(name: str, log_level: str = "DEBUG"):
    """
    Context manager to profile a code block using cProfile.

    Args:
        name: Name of the operation being profiled
        log_level: Logging level ("DEBUG", "INFO", "WARNING")

    Usage:
        with profile_block("expensive_operation"):
            do_work()
    """
    if not ENABLE_PROFILING:
        yield
        return

    logger = logging.getLogger(__name__)
    log_func = getattr(logger, log_level.lower(), logger.debug)

    profiler = cProfile.Profile()
    profiler.enable()

    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        profiler.disable()

        log_func(f"{name} took {elapsed:.4f}s")

        # Print detailed profiling if slow
        if elapsed > PROFILE_THRESHOLD:
            logger.warning(f"Slow operation: {name} took {elapsed:.4f}s")
            s = StringIO()
            ps = pstats.Stats(profiler, stream=s)
            ps.strip_dirs()
            ps.sort_stats("cumulative")
            ps.print_stats(10)

            logger.info("Top 10 functions by cumulative time:")
            for line in s.getvalue().split("\n")[:15]:
                if line.strip():
                    logger.info(f"  {line}")


class PhaseProfiler:
    """
    Phase-level profiler for collecting training statistics and generating JSON reports.

    Collects timing data for different training phases (epochs, validation, etc.)
    and provides summary statistics and JSON export.

    Example:
        profiler = PhaseProfiler(enabled=True)

        for epoch in range(epochs):
            with profiler.profile("epoch_total"):
                with profiler.profile("training"):
                    train()
                with profiler.profile("validation"):
                    validate()

        profiler.save_report("checkpoints/profiling/report.json")
    """

    def __init__(self, enabled: bool = True):
        """
        Initialize phase profiler.

        Args:
            enabled: Whether profiling is enabled
        """
        self.enabled = enabled
        self.stats: Dict[str, List[float]] = {}
        self.logger = logging.getLogger(__name__)

    @contextmanager
    def profile(self, phase_name: str):
        """
        Profile a phase/code block and collect timing statistics.

        Args:
            phase_name: Name of the phase being profiled

        Usage:
            with profiler.profile("training"):
                train_model()
        """
        if not self.enabled:
            yield
            return

        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start

            # Collect stats
            if phase_name not in self.stats:
                self.stats[phase_name] = []
            self.stats[phase_name].append(elapsed)

            self.logger.debug(f"{phase_name}: {elapsed:.3f}s")

    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Get summary statistics for all profiled phases.

        Returns:
            Dictionary mapping phase name to statistics (mean, std, min, max, total, count)
        """
        summary = {}

        for phase, times in self.stats.items():
            if len(times) > 0:
                times_array = np.array(times)
                summary[phase] = {
                    "total_seconds": float(np.sum(times_array)),
                    "mean_seconds": float(np.mean(times_array)),
                    "std_seconds": float(np.std(times_array)),
                    "min_seconds": float(np.min(times_array)),
                    "max_seconds": float(np.max(times_array)),
                    "count": len(times),
                }

        # Calculate percentages
        if "epoch_total" in summary and summary["epoch_total"]["total_seconds"] > 0:
            total_time = summary["epoch_total"]["total_seconds"]
            for phase in summary:
                if phase != "epoch_total":
                    summary[phase]["percent_of_total"] = (
                        100 * summary[phase]["total_seconds"] / total_time
                    )

        return summary

    def save_report(self, output_path: str, metadata: Optional[Dict] = None):
        """
        Save profiling report to JSON file.

        Args:
            output_path: Path to save JSON report
            metadata: Optional metadata to include in report (config, etc.)
        """
        if not self.enabled or not self.stats:
            self.logger.warning("Profiling not enabled or no stats collected")
            return

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "summary": self.get_summary(),
            "raw_data": {
                phase: [float(t) for t in times] for phase, times in self.stats.items()
            },
            "metadata": metadata or {},
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        self.logger.info(f"Profiling report saved to: {output_path}")

    def print_summary(self):
        """Print profiling summary to console."""
        if not self.enabled or not self.stats:
            self.logger.warning("No profiling data to display")
            return

        summary = self.get_summary()

        self.logger.info("\n" + "=" * 70)
        self.logger.info("PROFILING SUMMARY")
        self.logger.info("=" * 70)

        for phase, stats in sorted(summary.items()):
            pct = stats.get("percent_of_total", 0)
            self.logger.info(
                f"  {phase:25s}: {stats['total_seconds']:8.2f}s total  "
                f"({stats['mean_seconds']:6.3f}s avg ± {stats['std_seconds']:6.3f}s)  "
                f"[{pct:5.1f}%]"
            )

        self.logger.info("=" * 70)
