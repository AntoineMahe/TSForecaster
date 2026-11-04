#!/usr/bin/env python3
"""
Reusable test utilities for performance profiling and timing.

Usage in test files:
    from tests.test_utils import timed_test, print_test_summary

    class MyTestCase(unittest.TestCase):
        @timed_test
        def test_something(self):
            ...

    if __name__ == '__main__':
        unittest.main(exit=False)
        print_test_summary()
"""

import contextlib
import cProfile
import functools
import pstats
import time
from io import StringIO

# Global configuration
ENABLE_PROFILING = True  # Set to False to disable profiling overhead
PROFILE_THRESHOLD = 0.5  # Profile tests slower than this (seconds)
PERFORMANCE_REGRESSION_MULTIPLIER = (
    3.0  # Fail if test exceeds expected time by this factor
)

# Performance tracking
test_timings = {}
test_suite_start = None
test_expected_times = {}  # Expected times for performance regression detection


def timed_test(expected_time=None):
    """
    Decorator to time individual test execution with optional expected time benchmark.

    Args:
        expected_time: Expected execution time in seconds (None = no benchmark check)

    Usage:
        @timed_test(expected_time=0.01)  # Expect ~10ms
        def test_something(self):
            ...

        @timed_test()  # No expected time
        def test_other(self):
            ...
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(self):
            test_name = func.__name__
            profiler = None

            # Store expected time for this test
            if expected_time is not None:
                test_expected_times[test_name] = expected_time

            if ENABLE_PROFILING:
                # Profile with cProfile - create fresh profiler for each test
                try:
                    profiler = cProfile.Profile()
                    profiler.enable()
                except ValueError:
                    # Profiler already active, skip profiling for this test
                    profiler = None

            start = time.perf_counter()
            result = func(self)
            elapsed = time.perf_counter() - start

            if ENABLE_PROFILING and profiler is not None:
                # Ignore errors during disable
                with contextlib.suppress(Exception):
                    profiler.disable()

            # Store timing
            test_timings[test_name] = elapsed

            # Check for performance regression
            if expected_time is not None:
                max_allowed = expected_time * PERFORMANCE_REGRESSION_MULTIPLIER
                if elapsed > max_allowed:
                    self.fail(
                        f"Performance regression detected!\n"
                        f"  Expected: ~{expected_time:.4f}s\n"
                        f"  Actual: {elapsed:.4f}s\n"
                        f"  Threshold: {max_allowed:.4f}s "
                        f"({PERFORMANCE_REGRESSION_MULTIPLIER}x)\n"
                        f"  Exceeded by: {(elapsed / expected_time):.2f}x"
                    )

            # Print timing with visual indicator
            status = "⚡" if elapsed < 0.1 else "⏱️" if elapsed < 1.0 else "🐌"
            expected_str = (
                f" (expected ~{expected_time:.4f}s)"
                if expected_time is not None
                else ""
            )
            print(f"  {status} {test_name}: {elapsed:.4f}s{expected_str}")

            # Print profiling if test was slow
            if (
                ENABLE_PROFILING
                and profiler is not None
                and elapsed > PROFILE_THRESHOLD
            ):
                print("    ⚠️  Slow test detected! Profiling details:")
                s = StringIO()
                ps = pstats.Stats(profiler, stream=s)
                ps.strip_dirs()
                ps.sort_stats("cumulative")
                ps.print_stats(10)  # Top 10 functions

                # Print first 15 lines of profiling output
                lines = s.getvalue().split("\n")
                for line in lines[:15]:
                    if line.strip():
                        print(f"    {line}")

            return result

        return wrapper

    # Handle both @timed_test and @timed_test() syntax
    if callable(expected_time):
        # Called as @timed_test without parentheses
        func = expected_time
        expected_time = None
        return decorator(func)
    else:
        # Called as @timed_test(expected_time=...)
        return decorator


def start_test_suite():
    """Mark the start of test suite execution."""
    global test_suite_start
    test_suite_start = time.perf_counter()


def print_test_summary():
    """
    Print comprehensive test performance summary.

    Shows:
    - Total execution time
    - Per-test timings sorted by duration
    - Percentage of total time per test
    - Statistical summary
    """
    if test_suite_start is None:
        suite_elapsed = sum(test_timings.values())
    else:
        suite_elapsed = time.perf_counter() - test_suite_start

    print("\n" + "=" * 70)
    print("Performance Summary")
    print("=" * 70)
    print(f"Total time: {suite_elapsed:.4f}s")
    print(f"Tests run: {len(test_timings)}")

    if test_timings:
        print("\nTest timings (sorted by duration):")
        sorted_tests = sorted(test_timings.items(), key=lambda x: x[1], reverse=True)
        for test_name, elapsed in sorted_tests:
            status = "⚡" if elapsed < 0.1 else "⏱️" if elapsed < 1.0 else "🐌"
            pct = (elapsed / suite_elapsed) * 100 if suite_elapsed > 0 else 0
            print(f"  {status} {test_name:45s} {elapsed:7.4f}s ({pct:5.1f}%)")

        # Statistics
        times = list(test_timings.values())
        print("\nStatistics:")
        print(f"  Fastest: {min(times):.4f}s")
        print(f"  Slowest: {max(times):.4f}s")
        print(f"  Average: {sum(times) / len(times):.4f}s")
        print(f"  Median:  {sorted(times)[len(times) // 2]:.4f}s")

        # Performance warnings
        slow_tests = [name for name, t in test_timings.items() if t > 1.0]
        if slow_tests:
            print(f"\n⚠️  Slow tests (>1s): {len(slow_tests)}")
            for name in slow_tests:
                print(f"     - {name}")

        # Performance grade
        avg_time = sum(times) / len(times)
        if avg_time < 0.1:
            grade = "A+ (Excellent)"
        elif avg_time < 0.5:
            grade = "A  (Good)"
        elif avg_time < 1.0:
            grade = "B  (Acceptable)"
        else:
            grade = "C  (Needs optimization)"
        print(f"\nPerformance grade: {grade}")

    print("=" * 70)


def reset_timings():
    """Reset all timing data (useful for multiple test runs)."""
    global test_timings, test_suite_start
    test_timings = {}
    test_suite_start = None
