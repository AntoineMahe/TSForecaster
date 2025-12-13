"""
Database module for Forcast project.

This module provides a wrapper around the timeseriesdb package
with TSForecaster-specific helper functions for training data preparation.
"""

from .dbmanager import DBManager, get_training_data, get_available_products

__all__ = ['DBManager', 'get_training_data', 'get_available_products']
