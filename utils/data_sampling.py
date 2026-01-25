#!/usr/bin/env python3
"""
Data sampling utilities for time series experiments.

Provides stratified sampling across time periods to capture diverse market regimes
while reducing dataset size for faster experimentation.
"""

from datetime import datetime, timedelta
from typing import List, Tuple, Callable
import pandas as pd
import logging

logger = logging.getLogger(__name__)


def stratified_time_sampling(
    df: pd.DataFrame,
    n_years_total: float = 3.0,
    n_periods: int = 3,
    strategy: str = "distributed",
) -> pd.DataFrame:
    """
    Sample time series data from multiple periods (beginning/middle/end).

    Instead of taking continuous 3 years, sample 1 year from beginning, 1 from middle,
    1 from end to capture different market regimes.

    Args:
        df: DataFrame with datetime index
        n_years_total: Total years of data to sample (default: 3.0)
        n_periods: Number of periods to sample from (default: 3)
        strategy: Sampling strategy
            - 'distributed': Evenly distributed (beginning, middle, end)
            - 'recent': Recent + middle + early (2y recent, 0.5y middle, 0.5y early)
            - 'edges': Beginning + end only (more contrast)

    Returns:
        Sampled DataFrame concatenated from multiple periods

    Example:
        # Original: 10 years (2015-2025)
        # Sample 3 years distributed: 1y from 2015-2016, 1y from 2019-2020, 1y from 2024-2025
        df_sampled = stratified_time_sampling(df, n_years_total=3.0, n_periods=3)
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have DatetimeIndex")

    start_date = df.index.min()
    end_date = df.index.max()
    total_duration = (end_date - start_date).days / 365.25

    logger.info(
        f"Original data: {start_date.date()} to {end_date.date()} ({total_duration:.1f} years)"
    )
    logger.info(
        f"Sampling {n_years_total:.1f} years from {n_periods} periods using '{strategy}' strategy"
    )

    years_per_period = n_years_total / n_periods

    if strategy == "distributed":
        # Evenly distributed across timeline
        # Period 0: beginning, Period 1: middle, Period 2: end
        period_starts = []
        for i in range(n_periods):
            # Position each period evenly across the timeline
            progress = i / (n_periods - 1) if n_periods > 1 else 0
            period_start_offset = progress * (total_duration - years_per_period)
            period_start = start_date + timedelta(days=period_start_offset * 365.25)
            period_starts.append(period_start)

    elif strategy == "recent":
        # More weight on recent data: 2y recent, 0.5y middle, 0.5y early
        if n_periods != 3:
            raise ValueError("'recent' strategy requires n_periods=3")
        weights = [0.5, 0.5, 2.0]  # early, middle, recent

        period_starts = []
        # Early period
        period_starts.append(start_date)
        # Middle period
        middle_offset = (total_duration - n_years_total) / 2
        period_starts.append(start_date + timedelta(days=middle_offset * 365.25))
        # Recent period (work backwards from end)
        recent_start = end_date - timedelta(days=weights[2] * 365.25)
        period_starts.append(recent_start)

    elif strategy == "edges":
        # Beginning and end only (maximum contrast)
        if n_periods != 2:
            raise ValueError("'edges' strategy requires n_periods=2")
        period_starts = [
            start_date,  # Beginning
            end_date - timedelta(days=years_per_period * 365.25),  # End
        ]

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Sample each period
    sampled_dfs = []
    for i, period_start in enumerate(period_starts):
        period_end = period_start + timedelta(days=years_per_period * 365.25)

        # Clip to available data
        period_end = min(period_end, end_date)

        # Extract period
        mask = (df.index >= period_start) & (df.index < period_end)
        period_df = df[mask].copy()

        if len(period_df) > 0:
            logger.info(
                f"  Period {i+1}: {period_start.date()} to {period_end.date()} "
                f"({len(period_df):,} rows, {(period_end-period_start).days/365.25:.2f} years)"
            )
            sampled_dfs.append(period_df)
        else:
            logger.warning(f"  Period {i+1}: No data found in range")

    # Concatenate and sort by time
    result = pd.concat(sampled_dfs, axis=0).sort_index()

    logger.info(f"Sampled total: {len(result):,} rows from {len(sampled_dfs)} periods")
    logger.info(
        f"Data reduction: {len(df):,} → {len(result):,} ({100*len(result)/len(df):.1f}%)"
    )

    return result


def get_time_windows(
    start_date: datetime, end_date: datetime, n_years: float = 1.0
) -> List[Tuple[datetime, datetime]]:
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


def create_stratified_train_sampler(
    n_years_total: float = 3.0, n_periods: int = 3, strategy: str = "distributed"
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Create a stratified sampling function for use as train_transform in k-fold splitting.

    This factory returns a callable that can be passed to KFoldSplitter.split_dataframe()
    to apply stratified sampling only to training data, preserving contiguous val/test periods.

    Args:
        n_years_total: Total years of data to sample (default: 3.0)
        n_periods: Number of periods to sample from (default: 3)
        strategy: Sampling strategy: 'distributed', 'recent', 'edges' (default: 'distributed')

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame] that applies stratified sampling

    Example:
        >>> # Create sampler for 3 years from 3 distributed periods
        >>> sampler = create_stratified_train_sampler(n_years_total=3.0, n_periods=3)
        >>> # Use with KFoldSplitter
        >>> kfold = KFoldSplitter(n_folds=5, test_idx=4, val_idx=3)
        >>> train_df, val_df, test_df = kfold.split_dataframe(df, train_transform=sampler)
    """

    def sampler(df: pd.DataFrame) -> pd.DataFrame:
        """Apply stratified time sampling to DataFrame."""
        return stratified_time_sampling(
            df, n_years_total=n_years_total, n_periods=n_periods, strategy=strategy
        )

    return sampler
