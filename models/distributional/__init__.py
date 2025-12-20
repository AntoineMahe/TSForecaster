"""
Distributional forecasting models.

Supports multiple distribution types:
- Quantile: Non-parametric quantile regression
- Categorical: Discrete distribution (C51-style)
- MDN: Mixture Density Networks
- Evidential: Evidential Deep Learning (Normal-Inverse-Gamma)
"""

from models.distributional.base import DistributionalOutput, DistributionalModel
from models.distributional.quantile import QuantileHead, QuantileDistOutput, quantile_loss
from models.distributional.wrappers import (
    DistributionalForecaster,
    create_distributional_model,
    make_distributional_attention,
    make_distributional_informer,
    make_distributional_decoder,
)

__all__ = [
    'DistributionalOutput',
    'DistributionalModel',
    'QuantileHead',
    'QuantileDistOutput',
    'quantile_loss',
    'DistributionalForecaster',
    'create_distributional_model',
    'make_distributional_attention',
    'make_distributional_informer',
    'make_distributional_decoder',
]
