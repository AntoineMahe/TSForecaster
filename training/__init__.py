"""
Advanced training schemes for time-series forecasting.

Implements training methods from the RSS boat paper:
- PER (Prioritized Experience Replay)
- GRAD (Gradient-based importance sampling)
- Continuous RNN (hidden state persistence)
"""

from .per import PrioritizedReplayBuffer, SumTree, create_per_dataset_from_buffer

__all__ = [
    'PrioritizedReplayBuffer',
    'SumTree',
    'create_per_dataset_from_buffer',
]
