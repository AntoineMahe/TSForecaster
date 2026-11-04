#!/usr/bin/env python3
"""
Data sampling utilities for time series experiments.

Provides stratified sampling across time periods to capture diverse market regimes
while reducing dataset size for faster experimentation.

The primary interface uses ratio-based sampling (stratified_ratio_sampling) which
works with any data size and k-fold configuration by sampling a fraction of data.

Example:
    # Sample 80% of training data distributed across 3 periods
    df_sampled = stratified_ratio_sampling(df, ratio=0.8, n_periods=3)

    # For use with k-fold:
    sampler = create_stratified_train_sampler_ratio(ratio=0.8)
    kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
    train_df, val_df, test_df = kfold.split_dataframe(df, train_transform=sampler)
"""

import logging
import warnings
from collections.abc import Callable
from datetime import datetime, timedelta

import pandas as pd

logger = logging.getLogger(__name__)


class StratifiedSamplingError(ValueError):
    """Raised when stratified sampling configuration is invalid."""

    pass


def stratified_ratio_sampling(
    df: pd.DataFrame,
    ratio: float = 0.8,
    n_periods: int = 3,
    strategy: str = "distributed",
) -> pd.DataFrame:
    """
    Sample a fraction of time series data from multiple periods.

    Divides the data timeline into n_periods and samples proportionally from each
    to capture diverse market regimes while reducing dataset size.

    Args:
        df: DataFrame with datetime index
        ratio: Fraction of data to sample (0 < ratio <= 1.0)
            - 0.5 = 50% of data
            - 0.8 = 80% of data (default)
            - 1.0 = 100% of data (all periods represented, no reduction)
        n_periods: Number of periods to sample from (default: 3)
        strategy: Sampling strategy
            - 'distributed': Evenly distributed (beginning, middle, end)
            - 'recent': More weight on recent data
            - 'edges': Beginning + end only (maximum contrast)

    Returns:
        Sampled DataFrame with approximately ratio * len(df) rows

    Raises:
        StratifiedSamplingError: If ratio is invalid (<=0 or >1.0)
        ValueError: If DataFrame doesn't have DatetimeIndex

    Example:
        >>> # Sample 50% of data from beginning, middle, and end
        >>> df_sampled = stratified_ratio_sampling(df, ratio=0.5, n_periods=3)
        >>> # Result: ~50% of original, sampled from 3 time periods
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have DatetimeIndex")

    if not 0 < ratio <= 1.0:
        raise StratifiedSamplingError(
            f"stratified_ratio must be in range (0, 1.0], got {ratio}"
        )

    start_date = df.index.min()
    end_date = df.index.max()
    total_duration = (end_date - start_date).days / 365.25
    total_rows = len(df)

    # Calculate how many rows to sample per period
    rows_to_sample = int(total_rows * ratio)
    rows_per_period = rows_to_sample // n_periods

    logger.info(
        f"Stratified ratio sampling: {ratio:.0%} of {total_rows:,} rows = "
        f"{rows_to_sample:,} rows"
    )
    logger.info(
        f"  Data range: {start_date.date()} to {end_date.date()} ({total_duration:.1f} "
        "years)"
    )
    logger.info(
        f"  Strategy: '{strategy}' with {n_periods} periods (~{rows_per_period:,} rows "
        "each)"
    )

    # Calculate period boundaries based on strategy
    if strategy == "distributed":
        # Divide timeline into n_periods equal segments
        period_boundaries = _get_distributed_boundaries(df, n_periods)
    elif strategy == "recent":
        # Weight towards recent data (last period gets more)
        if n_periods != 3:
            raise ValueError("'recent' strategy requires n_periods=3")
        period_boundaries = _get_recent_weighted_boundaries(df)
    elif strategy == "edges":
        # Beginning and end only
        if n_periods != 2:
            raise ValueError("'edges' strategy requires n_periods=2")
        period_boundaries = _get_edges_boundaries(df)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Sample from each period
    sampled_dfs = []
    remaining_rows = rows_to_sample

    for i, (period_start, period_end) in enumerate(period_boundaries):
        # Get data in this period
        mask = (df.index >= period_start) & (df.index < period_end)
        period_df = df[mask]

        if len(period_df) == 0:
            logger.warning(f"  Period {i + 1}: No data found")
            continue

        # For last period, take all remaining rows needed
        if i == len(period_boundaries) - 1:
            rows_this_period = remaining_rows
        else:
            rows_this_period = min(rows_per_period, remaining_rows)

        # Sample from this period (take from middle for best representation)
        if rows_this_period >= len(period_df):
            # Take all data from this period
            sampled_period = period_df.copy()
        else:
            # Sample from the center of the period
            center_idx = len(period_df) // 2
            half_sample = rows_this_period // 2
            start_idx = max(0, center_idx - half_sample)
            end_idx = start_idx + rows_this_period
            sampled_period = period_df.iloc[start_idx:end_idx].copy()

        remaining_rows -= len(sampled_period)

        logger.info(
            f"  Period {i + 1}: {period_start.date()} to {period_end.date()} "
            f"({len(sampled_period):,}/{len(period_df):,} rows)"
        )
        sampled_dfs.append(sampled_period)

    if not sampled_dfs:
        raise StratifiedSamplingError("No data sampled from any period")

    # Concatenate and sort by time
    result = pd.concat(sampled_dfs, axis=0).sort_index()

    # Safety invariant: output must never exceed input size
    if len(result) > total_rows:
        raise StratifiedSamplingError(
            f"CRITICAL: Stratified sampling produced {len(result):,} rows from "
            f"{total_rows:,} input rows. This should be impossible and indicates "
            f"a bug in period boundary calculation."
        )

    logger.info(
        f"Sampled total: {len(result):,} rows ({100 * len(result) / total_rows:.1f}% "
        "of original)"
    )

    return result


def _get_distributed_boundaries(
    df: pd.DataFrame, n_periods: int
) -> list[tuple[datetime, datetime]]:
    """Get evenly distributed period boundaries."""
    start_date = df.index.min()
    end_date = df.index.max()
    total_duration = (end_date - start_date).days

    boundaries = []
    period_duration = total_duration / n_periods

    for i in range(n_periods):
        period_start = start_date + timedelta(days=i * period_duration)
        period_end = start_date + timedelta(days=(i + 1) * period_duration)
        # Ensure last period goes to the end
        if i == n_periods - 1:
            period_end = end_date + timedelta(days=1)  # Include last day
        boundaries.append((period_start, period_end))

    return boundaries


def _get_recent_weighted_boundaries(
    df: pd.DataFrame,
) -> list[tuple[datetime, datetime]]:
    """Get boundaries weighted towards recent data (early 20%, middle 20%, recent
    60%)."""
    start_date = df.index.min()
    end_date = df.index.max()
    total_duration = (end_date - start_date).days

    # Split: early 20%, middle 20%, recent 60%
    early_end = start_date + timedelta(days=total_duration * 0.2)
    middle_end = start_date + timedelta(days=total_duration * 0.4)

    return [
        (start_date, early_end),
        (early_end, middle_end),
        (middle_end, end_date + timedelta(days=1)),
    ]


def _get_edges_boundaries(df: pd.DataFrame) -> list[tuple[datetime, datetime]]:
    """Get boundaries for edge sampling (first 50% and last 50%)."""
    start_date = df.index.min()
    end_date = df.index.max()
    total_duration = (end_date - start_date).days
    midpoint = start_date + timedelta(days=total_duration / 2)

    return [
        (start_date, midpoint),
        (midpoint, end_date + timedelta(days=1)),
    ]


def create_stratified_train_sampler_ratio(
    ratio: float = 0.8, n_periods: int = 3, strategy: str = "distributed"
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Create a ratio-based stratified sampling function for k-fold train_transform.

    This factory returns a callable that can be passed to
    KFoldSplitter.split_dataframe()
    to apply stratified sampling only to training data, preserving contiguous val/test
    periods.

    Unlike the deprecated years-based sampler, this ratio-based approach works with
    any data size and k-fold configuration.

    Args:
        ratio: Fraction of training data to sample (0 < ratio <= 1.0)
            - 0.5 = 50% of training data
            - 0.8 = 80% of training data (default, recommended)
            - 1.0 = 100% (reorganizes into periods, no reduction)
        n_periods: Number of periods to sample from (default: 3)
        strategy: Sampling strategy: 'distributed', 'recent', 'edges'

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame] that applies stratified sampling

    Example:
        >>> sampler = create_stratified_train_sampler_ratio(ratio=0.8)
        >>> kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        >>> train_df, val_df, test_df = kfold.split_dataframe(df,
        train_transform=sampler)
        >>> # train_df: ~80% of original, sampled from 3 periods
        >>> # val_df, test_df: unchanged, temporally contiguous
    """
    if not 0 < ratio <= 1.0:
        raise StratifiedSamplingError(
            f"stratified_ratio must be in range (0, 1.0], got {ratio}"
        )

    def sampler(df: pd.DataFrame) -> pd.DataFrame:
        """Apply ratio-based stratified sampling to DataFrame."""
        return stratified_ratio_sampling(
            df, ratio=ratio, n_periods=n_periods, strategy=strategy
        )

    return sampler


# =============================================================================
# DEPRECATED FUNCTIONS - Kept for backward compatibility
# =============================================================================


def stratified_time_sampling(
    df: pd.DataFrame,
    n_years_total: float = 3.0,
    n_periods: int = 3,
    strategy: str = "distributed",
) -> pd.DataFrame:
    """
    DEPRECATED: Use stratified_ratio_sampling() instead.

    This function uses absolute years which doesn't work well with k-fold CV
    where training data size varies. Use ratio-based sampling instead.

    Migration guide:
        # Old (broken with k-fold):
        df_sampled = stratified_time_sampling(df, n_years_total=3.0)

        # New (works with any configuration):
        df_sampled = stratified_ratio_sampling(df, ratio=0.8)
    """
    warnings.warn(
        "stratified_time_sampling() is deprecated. Use stratified_ratio_sampling() "
        "instead. "
        "Ratio-based sampling works correctly with k-fold cross-validation.",
        DeprecationWarning,
        stacklevel=2,
    )

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have DatetimeIndex")

    start_date = df.index.min()
    end_date = df.index.max()
    total_duration = (end_date - start_date).days / 365.25

    # Validate that requested years doesn't exceed available data
    if n_years_total > total_duration:
        raise StratifiedSamplingError(
            f"Requested {n_years_total:.2f} years of data, but only "
            f"{total_duration:.2f} years "
            f"available ({start_date.date()} to {end_date.date()}). "
            "This would cause overlapping periods and data INCREASE instead of "
            "reduction. "
            f"When using k-fold CV, training data is only a fraction of total data. "
            f"Set stratified_years <= {total_duration:.2f} or disable stratified "
            "sampling. "
            f"\n\nMIGRATION: Use stratified_ratio_sampling(df, ratio=0.8) instead."
        )

    # Calculate equivalent ratio and delegate to new function
    ratio = min(n_years_total / total_duration, 1.0)
    logger.info(
        f"DEPRECATED: Converting n_years_total={n_years_total} to ratio={ratio:.2f}"
    )

    return stratified_ratio_sampling(
        df, ratio=ratio, n_periods=n_periods, strategy=strategy
    )


def create_stratified_train_sampler(
    n_years_total: float = 3.0, n_periods: int = 3, strategy: str = "distributed"
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    DEPRECATED: Use create_stratified_train_sampler_ratio() instead.

    This function uses absolute years which doesn't work well with k-fold CV.
    Use ratio-based sampling instead.

    Migration guide:
        # Old (broken with k-fold):
        sampler = create_stratified_train_sampler(n_years_total=3.0)

        # New (works with any configuration):
        sampler = create_stratified_train_sampler_ratio(ratio=0.8)
    """
    warnings.warn(
        "create_stratified_train_sampler() is deprecated. "
        "Use create_stratified_train_sampler_ratio() instead. "
        "Ratio-based sampling works correctly with k-fold cross-validation.",
        DeprecationWarning,
        stacklevel=2,
    )

    def sampler(df: pd.DataFrame) -> pd.DataFrame:
        """Apply stratified time sampling to DataFrame (deprecated)."""
        return stratified_time_sampling(
            df, n_years_total=n_years_total, n_periods=n_periods, strategy=strategy
        )

    return sampler


def get_time_windows(
    start_date: datetime, end_date: datetime, n_years: float = 1.0
) -> list[tuple[datetime, datetime]]:
    """
    Get list of time windows for sampling.

    Helper function to get non-overlapping time windows.

    Args:
        start_date: Overall start date
        end_date: Overall end date
        n_years: Years per window

    Returns:
        List of (window_start, window_end) tuples
    """
    windows = []
    current = start_date

    while current < end_date:
        window_end = min(current + timedelta(days=n_years * 365.25), end_date)
        windows.append((current, window_end))
        current = window_end

    return windows
