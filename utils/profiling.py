#!/usr/bin/env python3
"""
Profiling utilities using cProfile for performance monitoring.

Based on tests/test_utils.py profiling approach - uses cProfile for detailed
performance analysis.

Usage:
    from utils.profiling import profile_function, profile_block

    # Decorator
    @profile_function
    def expensive_operation():
        ...

    # Context manager
    with profile_block("data_loading"):
        load_data()
"""

import time
import functools
import cProfile
import pstats
from io import StringIO
from contextlib import contextmanager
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
                logger.warning(f"Slow operation detected: {func_name} took {elapsed:.4f}s")
                s = StringIO()
                ps = pstats.Stats(profiler, stream=s)
                ps.strip_dirs()
                ps.sort_stats('cumulative')
                ps.print_stats(10)

                logger.info("Top 10 functions by cumulative time:")
                for line in s.getvalue().split('\n')[:15]:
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
            ps.sort_stats('cumulative')
            ps.print_stats(10)

            logger.info("Top 10 functions by cumulative time:")
            for line in s.getvalue().split('\n')[:15]:
                if line.strip():
                    logger.info(f"  {line}")
