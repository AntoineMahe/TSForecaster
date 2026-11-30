"""Distributional forecasting models.

Currently implemented: **quantile** (non-parametric quantile regression).

Earlier drafts of this package outlined additional heads (Categorical
C51-style, Mixture Density Networks, Evidential Deep Learning); none of
those are implemented yet — ``DistributionalForecaster.predict_distribution``
raises ``NotImplementedError`` for any non-quantile ``dist_type``.
"""

from models.distributional.base import DistributionalModel, DistributionalOutput
from models.distributional.quantile import (
    QuantileDistOutput,
    QuantileHead,
    quantile_loss,
)
from models.distributional.wrappers import (
    DistributionalForecaster,
    create_distributional_model,
    make_distributional_attention,
    make_distributional_decoder,
    make_distributional_informer,
)

__all__ = [
    "DistributionalOutput",
    "DistributionalModel",
    "QuantileHead",
    "QuantileDistOutput",
    "quantile_loss",
    "DistributionalForecaster",
    "create_distributional_model",
    "make_distributional_attention",
    "make_distributional_informer",
    "make_distributional_decoder",
]
