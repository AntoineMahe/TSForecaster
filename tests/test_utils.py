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

import time
import functools
import cProfile
import pstats
from io import StringIO


# Global configuration
ENABLE_PROFILING = True  # Set to False to disable profiling overhead
PROFILE_THRESHOLD = 0.5  # Profile tests slower than this (seconds)

# Performance tracking
test_timings = {}
test_suite_start = None


def timed_test(func):
    """
    Decorator to time individual test execution.

    Prints timing info and optionally profiles with cProfile for slow tests.

    Usage:
        @timed_test
        def test_something(self):
            ...
    """
    @functools.wraps(func)
    def wrapper(self):
        test_name = func.__name__

        if ENABLE_PROFILING:
            # Profile with cProfile
            profiler = cProfile.Profile()
            profiler.enable()

        start = time.perf_counter()
        result = func(self)
        elapsed = time.perf_counter() - start

        if ENABLE_PROFILING:
            profiler.disable()

        # Store timing
        test_timings[test_name] = elapsed

        # Print timing with visual indicator
        status = "⚡" if elapsed < 0.1 else "⏱️" if elapsed < 1.0 else "🐌"
        print(f"  {status} {test_name}: {elapsed:.4f}s")

        # Print profiling if test was slow
        if ENABLE_PROFILING and elapsed > PROFILE_THRESHOLD:
            print(f"    ⚠️  Slow test detected! Profiling details:")
            s = StringIO()
            ps = pstats.Stats(profiler, stream=s)
            ps.strip_dirs()
            ps.sort_stats('cumulative')
            ps.print_stats(10)  # Top 10 functions

            # Print first 15 lines of profiling output
            lines = s.getvalue().split('\n')
            for line in lines[:15]:
                if line.strip():
                    print(f"    {line}")

        return result
    return wrapper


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
        print(f"\nStatistics:")
        print(f"  Fastest: {min(times):.4f}s")
        print(f"  Slowest: {max(times):.4f}s")
        print(f"  Average: {sum(times)/len(times):.4f}s")
        print(f"  Median:  {sorted(times)[len(times)//2]:.4f}s")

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
