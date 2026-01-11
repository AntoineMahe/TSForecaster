#!/usr/bin/env python3
"""
Shared plotting utilities for visualization module.

Provides common functionality used across multiple plotting functions
to avoid code duplication and ensure consistency.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List, Tuple


def detect_volume_feature(feature_names: List[str]) -> Optional[int]:
    """
    Detect the index of the volume feature (case-insensitive).

    Args:
        feature_names: List of feature names

    Returns:
        Index of volume feature, or None if not found
    """
    for idx, name in enumerate(feature_names):
        if name.lower() == "volume":
            return idx
    return None


def create_2subplot_figure(
    figsize: Tuple[int, int] = (16, 10), height_ratios: List[float] = None
) -> Tuple[plt.Figure, plt.Axes, plt.Axes]:
    """
    Create a figure with 2 subplots (price on top, volume on bottom).

    Args:
        figsize: Figure size (width, height)
        height_ratios: Height ratios for subplots (default: [3, 1])

    Returns:
        Tuple of (figure, ax_price, ax_volume)
    """
    if height_ratios is None:
        height_ratios = [3, 1]

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": height_ratios}
    )

    return fig, ax_top, ax_bottom


def generate_feature_colors(n_features: int) -> np.ndarray:
    """
    Generate a color palette for features.

    Args:
        n_features: Number of features

    Returns:
        Array of colors from tab10 colormap
    """
    return plt.cm.tab10(np.linspace(0, 1, n_features))


def create_top_subplot_label(
    feature_names: List[str], volume_idx: Optional[int], max_shown: int = 3
) -> str:
    """
    Create label for top subplot showing feature names.

    Args:
        feature_names: List of all feature names
        volume_idx: Index of volume feature (excluded from top label)
        max_shown: Maximum number of features to show in label

    Returns:
        Label string for y-axis
    """
    # Get features excluding volume
    if volume_idx is not None:
        top_features = [f for i, f in enumerate(feature_names) if i != volume_idx]
    else:
        top_features = feature_names

    # Create label
    if not top_features:
        return "Features"

    label = ", ".join(top_features[:max_shown])
    if len(top_features) > max_shown:
        label += f" (+{len(top_features) - max_shown} more)"

    return label


def setup_subplot_for_feature(
    ax: plt.Axes,
    volume_idx: Optional[int],
    feature_idx: int,
    ax_price: plt.Axes,
    ax_volume: plt.Axes,
) -> plt.Axes:
    """
    Determine which subplot to use for a given feature.

    Args:
        ax: Default axis (ignored, kept for compatibility)
        volume_idx: Index of volume feature
        feature_idx: Index of current feature
        ax_price: Top subplot axis
        ax_volume: Bottom subplot axis

    Returns:
        Appropriate axis for this feature
    """
    if volume_idx is not None and feature_idx == volume_idx:
        return ax_volume
    return ax_price


def format_datetime_axis(ax: plt.Axes, date_format: str = "%Y-%m-%d %H:%M"):
    """
    Format axis to show dates properly.

    Args:
        ax: Matplotlib axis to format
        date_format: Date format string
    """
    import matplotlib.dates as mdates

    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
