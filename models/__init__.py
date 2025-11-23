"""
Model architectures for time-series forecasting.
"""

from .base import BaseForecaster
from .mlp import MLP

__all__ = ['BaseForecaster', 'MLP']
