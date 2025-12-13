"""
Database Manager for Forcast Project

This module imports the timeseriesdb package to access the shared
PostgreSQL database with cryptocurrency and time series data.

Installation:
    cd /home/nol/Workspace/TSForecaster
    pip install -e ../timeseriesdb

Usage:
    from database.dbmanager import DBManager

    with DBManager() as db:
        # Load BTC data from 5-minute granularity
        df = db.select('btc_eur_5m', start_date, end_date)

        # Split into train/val/test
        train_df, val_df, test_df = get_training_data(
            db, 'btc_eur_5m', start, end
        )
"""

import logging
from typing import Tuple, Optional
from datetime import datetime
import pandas as pd

try:
    from timeseriesdb import DBManager as TimeSeriesDBManager

    # Re-export for convenience
    DBManager = TimeSeriesDBManager

    logger = logging.getLogger(__name__)
    logger.info("Successfully imported DBManager from timeseriesdb package")

except ImportError as e:
    logger = logging.getLogger(__name__)
    logger.error(f"Failed to import timeseriesdb: {e}")
    logger.error("Install with: cd /home/nol/Workspace/TSForecaster && pip install -e ../timeseriesdb")
    raise ImportError(
        "timeseriesdb package not found. Install with:\n"
        "  cd /home/nol/Workspace/TSForecaster\n"
        "  pip install -e ../timeseriesdb"
    ) from e


def get_training_data(db: DBManager, table_name: str,
                      start: datetime, end: datetime,
                      train_ratio: float = 0.7,
                      val_ratio: float = 0.2,
                      test_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load data and split into train/val/test sets for time-series forecasting.

    This is a helper function for the Forcast project that provides
    chronological data splitting suitable for time series forecasting.

    Args:
        db: DBManager instance
        table_name: Name of table (e.g., 'btc_eur_5m')
        start: Start datetime
        end: End datetime
        train_ratio: Proportion for training (default 0.7)
        val_ratio: Proportion for validation (default 0.2)
        test_ratio: Proportion for test (default 0.1)

    Returns:
        tuple: (train_df, val_df, test_df)

    Example:
        >>> with DBManager() as db:
        ...     train, val, test = get_training_data(
        ...         db, 'btc_eur_5m', start_date, end_date
        ...     )
    """
    logger = logging.getLogger(__name__)

    # Load full dataset
    df = db.select(table_name, start, end)

    if df is None or len(df) == 0:
        logger.warning(f"No data found for {table_name} between {start} and {end}")
        return None, None, None

    # Split chronologically (critical for time series!)
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    logger.info(f"Split {table_name}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    return train_df, val_df, test_df


def get_available_products(db: DBManager) -> dict:
    """
    Get available cryptocurrency products and their granularities.

    Args:
        db: DBManager instance

    Returns:
        dict: {product: [granularities]} e.g., {'btc_eur': ['5m', '1h', '1d']}

    Example:
        >>> with DBManager() as db:
        ...     products = get_available_products(db)
        ...     print(products)
        {'btc_eur': ['5m', '1h', '1d'], 'eth_eur': ['5m', '1h']}
    """
    tables = db.get_table_names()

    # Group by product
    products = {}
    for table in tables:
        parts = table.split('_')
        if len(parts) >= 3:  # e.g., btc_eur_5m
            product = '_'.join(parts[:-1])  # btc_eur
            granularity = parts[-1]  # 5m

            if product not in products:
                products[product] = []
            products[product].append(granularity)

    return products


__all__ = ['DBManager', 'get_training_data', 'get_available_products']
