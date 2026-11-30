#!/usr/bin/env python3
"""
Enhanced prediction plots for distributional time series forecasting.

Addresses critical visualization requirements:
1. Denormalized real values (actual prices)
2. Historical context (full input sequence shown)
3. Timestamps on x-axis
4. Distributional uncertainty bands
5. Clear multi-step horizon labeling
"""

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .plot_utils import (
    create_2subplot_figure,
    create_top_subplot_label,
    detect_volume_feature,
    format_datetime_axis,
    generate_feature_colors,
)


def plot_multistep_with_context(
    input_sequence: np.ndarray,
    actual_future: np.ndarray,
    predicted_future: np.ndarray,
    quantiles_future: np.ndarray | None = None,
    quantile_levels: list[float] | None = None,
    timestamps: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    sample_idx: int = 0,
    save_path: str | Path | None = None,
    figsize: tuple[int, int] = (16, 10),
):
    """
    Plot multi-step prediction with full historical context and distributional bands.

    Args:
        input_sequence: Historical input, shape (n_samples, seq_len, n_features)
        actual_future: Ground truth future, shape (n_samples, horizon, n_features)
        predicted_future: Predicted future (median), shape (n_samples, horizon,
        n_features)
        quantiles_future: All quantile predictions, shape (n_samples, horizon,
        n_features, n_quantiles)
        quantile_levels: List of quantile levels (e.g., [0.1, 0.25, 0.5, 0.75, 0.9])
        timestamps: Timestamps for full sequence, shape (seq_len + horizon,)
        feature_names: Names of features to plot
        sample_idx: Which sample to visualize
        save_path: Where to save the plot
        figsize: Figure size
    """
    # Extract data for this sample
    hist = input_sequence[sample_idx]  # (seq_len, n_features)
    actual = actual_future[sample_idx]  # (horizon, n_features)
    predicted = predicted_future[sample_idx]  # (horizon, n_features)

    seq_len = hist.shape[0]
    horizon = actual.shape[0]
    n_features = hist.shape[1]

    # Setup feature names
    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(n_features)]

    # Detect volume feature for 2-subplot layout (price on top, volume on bottom)
    volume_idx = detect_volume_feature(feature_names)

    # Create figure with 2-subplot layout if volume detected, otherwise one subplot per
    # feature
    if volume_idx is not None:
        # 2-subplot layout: prices on top, volume on bottom
        fig, ax_price, ax_volume = create_2subplot_figure(figsize=figsize)
        # Color palette for features
        colors = generate_feature_colors(n_features)
    else:
        # Traditional layout: one subplot per feature
        fig, axes = plt.subplots(n_features, 1, figsize=figsize, sharex=True)
        if n_features == 1:
            axes = [axes]

    # Setup x-axis
    if timestamps is not None:
        # Use actual timestamps
        hist_times = timestamps[:seq_len]
        future_times = timestamps[seq_len : seq_len + horizon]
        use_dates = True
    else:
        # Use step indices
        hist_times = np.arange(seq_len)
        future_times = np.arange(seq_len, seq_len + horizon)
        use_dates = False

    # Plot each feature
    if volume_idx is not None:
        # 2-subplot layout: plot all features on appropriate subplots
        for f_idx, _ in enumerate(feature_names):
            # Choose subplot: volume on bottom, everything else on top
            ax = ax_volume if f_idx == volume_idx else ax_price
            color = colors[f_idx]

            # Add labels only for first feature on each subplot (for legend)
            # Label the first feature (typically price) and the volume feature
            if f_idx in (0, volume_idx):
                hist_label = "Historical Context"
                actual_label = "Actual Future"
                pred_label = "Predicted Future (Median)"
            else:
                hist_label = None
                actual_label = None
                pred_label = None

            # Historical data
            ax.plot(
                hist_times,
                hist[:, f_idx],
                "-",
                color=color,
                alpha=0.6,
                linewidth=2,
                label=hist_label,
            )

            # Ground truth future
            ax.plot(
                future_times,
                actual[:, f_idx],
                "o-",
                color=color,
                linewidth=2.5,
                markersize=5,
                label=actual_label,
                zorder=10,
                alpha=0.8,
            )

            # Predicted future
            ax.plot(
                future_times,
                predicted[:, f_idx],
                "s--",
                color=color,
                linewidth=2.5,
                markersize=5,
                label=pred_label,
                zorder=9,
                alpha=0.9,
            )

            # Distributional bands (only for first feature to avoid clutter)
            if (
                quantiles_future is not None
                and quantile_levels is not None
                and f_idx == 0
            ):
                quantiles_sample = quantiles_future[sample_idx, :, f_idx, :]
                q_levels = np.array(quantile_levels)

                # 80% CI — labeled with the *actual* coverage of the
                # closest available quantile pair, so the legend stays
                # truthful when the model's quantile set doesn't include
                # 0.1/0.9 exactly.
                q10_idx = np.argmin(np.abs(q_levels - 0.1))
                q90_idx = np.argmin(np.abs(q_levels - 0.9))
                actual_80 = float(q_levels[q90_idx] - q_levels[q10_idx])
                ax.fill_between(
                    future_times,
                    quantiles_sample[:, q10_idx],
                    quantiles_sample[:, q90_idx],
                    alpha=0.2,
                    color=color,
                    label=f"{int(round(actual_80 * 100))}% CI",
                )

                # 50% CI
                if len(q_levels) >= 5:
                    q25_idx = np.argmin(np.abs(q_levels - 0.25))
                    q75_idx = np.argmin(np.abs(q_levels - 0.75))
                    actual_50 = float(q_levels[q75_idx] - q_levels[q25_idx])
                    ax.fill_between(
                        future_times,
                        quantiles_sample[:, q25_idx],
                        quantiles_sample[:, q75_idx],
                        alpha=0.3,
                        color=color,
                        label=f"{int(round(actual_50 * 100))}% CI",
                    )

        # Mark prediction start on both subplots
        sep_x = hist_times[-1] if use_dates else seq_len - 0.5
        ax_price.axvline(
            x=sep_x,
            color="red",
            linestyle="--",
            linewidth=2,
            alpha=0.7,
            label="Prediction Start",
            zorder=8,
        )
        ax_volume.axvline(
            x=sep_x, color="red", linestyle="--", linewidth=2, alpha=0.7, zorder=8
        )

        # Formatting for 2-subplot layout
        top_label = create_top_subplot_label(feature_names, volume_idx, max_shown=3)

        ax_price.set_ylabel(
            f"{top_label}\n(Real Values)", fontsize=11, fontweight="bold"
        )
        ax_price.grid(True, alpha=0.3)
        ax_price.legend(loc="upper left", fontsize=9, ncol=3)

        volume_label = feature_names[volume_idx]
        ax_volume.set_ylabel(
            f"{volume_label}\n(Real Values)", fontsize=11, fontweight="bold"
        )
        ax_volume.grid(True, alpha=0.3)
        ax_volume.set_xlabel(
            "Time" if use_dates else "Time Step", fontsize=11, fontweight="bold"
        )

        # Format x-axis for dates
        if use_dates:
            format_datetime_axis(ax_volume, date_format="%Y-%m-%d %H:%M")

    else:
        # Traditional layout: one subplot per feature
        for f_idx, (ax, feat_name) in enumerate(zip(axes, feature_names, strict=False)):
            # Historical data (input sequence)
            ax.plot(
                hist_times,
                hist[:, f_idx],
                "o-",
                color="gray",
                alpha=0.6,
                linewidth=2,
                markersize=3,
                label="Historical Context",
            )

            # Ground truth future
            ax.plot(
                future_times,
                actual[:, f_idx],
                "o-",
                color="#2E7D32",
                linewidth=2.5,
                markersize=5,
                label="Actual Future",
                zorder=10,
            )

            # Predicted future (median)
            ax.plot(
                future_times,
                predicted[:, f_idx],
                "s-",
                color="#1976D2",
                linewidth=2.5,
                markersize=5,
                label="Predicted Future (Median)",
                zorder=9,
            )

            # Distributional bands (if available)
            if quantiles_future is not None and quantile_levels is not None:
                quantiles_sample = quantiles_future[
                    sample_idx, :, f_idx, :
                ]  # (horizon, n_quantiles)

                # Find quantile indices for bands. We label each band with
                # its *actual* coverage (computed from the picked indices)
                # so the legend stays truthful when the model's quantile
                # set doesn't include 0.1 / 0.9 / 0.25 / 0.75 exactly.
                q_levels = np.array(quantile_levels)

                q10_idx = np.argmin(np.abs(q_levels - 0.1))
                q90_idx = np.argmin(np.abs(q_levels - 0.9))
                actual_80 = float(q_levels[q90_idx] - q_levels[q10_idx])

                ax.fill_between(
                    future_times,
                    quantiles_sample[:, q10_idx],
                    quantiles_sample[:, q90_idx],
                    alpha=0.2,
                    color="#1976D2",
                    label=f"{int(round(actual_80 * 100))}% Confidence Interval",
                )

                if len(q_levels) >= 5:
                    q25_idx = np.argmin(np.abs(q_levels - 0.25))
                    q75_idx = np.argmin(np.abs(q_levels - 0.75))
                    actual_50 = float(q_levels[q75_idx] - q_levels[q25_idx])

                    ax.fill_between(
                        future_times,
                        quantiles_sample[:, q25_idx],
                        quantiles_sample[:, q75_idx],
                        alpha=0.3,
                        color="#1976D2",
                        label=f"{int(round(actual_50 * 100))}% Confidence Interval",
                    )

            # Mark prediction start point
            ax.axvline(
                x=hist_times[-1] if use_dates else seq_len - 0.5,
                color="red",
                linestyle="--",
                linewidth=2,
                alpha=0.7,
                label="Prediction Start",
                zorder=8,
            )

            # Formatting
            ax.set_ylabel(f"{feat_name}\n(Real Values)", fontsize=11, fontweight="bold")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=9)

            # Format x-axis for dates
            if use_dates and f_idx == n_features - 1:
                format_datetime_axis(ax, date_format="%Y-%m-%d %H:%M")

    # Overall title
    horizon_steps = ", ".join([f"t+{i + 1}" for i in range(horizon)])
    fig.suptitle(
        f"Multi-Step Forecast with Historical Context\n"
        f"Sample #{sample_idx} | Horizon: {horizon} steps ({horizon_steps})",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    # X-axis label (already set for 2-subplot layout, set here for traditional layout)
    if volume_idx is None:
        axes[-1].set_xlabel(
            "Time" if use_dates else "Time Step", fontsize=11, fontweight="bold"
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        return fig


def plot_architecture_diagram(
    model_config: dict,
    training_config: dict,
    save_path: str | Path | None = None,
    figsize: tuple[int, int] = (14, 10),
) -> plt.Figure | None:
    """
    Create a visual diagram of the multi-granularity neural network architecture.

    Args:
        model_config: Model architecture configuration
        training_config: Training parameters (for granularity info)
        save_path: Optional path to save the diagram
        figsize: Figure size (width, height)

    Returns:
        matplotlib Figure if save_path is None
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    # Extract configuration
    model_type = model_config.get("model_type", "MultiGranularityAttention")
    attention_dim = model_config.get("attention_dim", 128)
    hidden_units = model_config.get("hidden_units", [128, 64])
    granularities = training_config.get("granularities", ["5m", "1h", "1d"])
    steps_per_gran = training_config.get("steps_per_granularity", {})
    forecast_horizon = model_config.get("forecast_horizon", 5)
    n_features = len(model_config.get("target_columns", ["close"]))
    quantiles = model_config.get("quantiles", [])

    # Color scheme
    color_input = "#E3F2FD"
    color_attention = "#BBDEFB"
    color_dense = "#90CAF9"
    color_output = "#64B5F6"
    edge_color = "#1976D2"
    text_color = "#424242"

    # Title
    ax.text(
        5,
        9.5,
        f"{model_type} Architecture",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="#1976D2",
    )

    # Layer 1: Multi-Granularity Inputs (bottom, 30% height)
    y_input_base = 1.0
    y_input_top = 3.5
    x_spacing = 10 / (len(granularities) + 1)

    input_boxes = []
    for i, gran in enumerate(granularities):
        x_center = (i + 1) * x_spacing
        steps = steps_per_gran.get(gran, 12)

        # Input box
        rect = plt.Rectangle(
            (x_center - 0.8, y_input_base),
            1.6,
            2.5,
            facecolor=color_input,
            edgecolor=edge_color,
            linewidth=2,
        )
        ax.add_patch(rect)

        # Labels
        ax.text(
            x_center,
            y_input_top - 0.3,
            f"{gran} Granularity",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=text_color,
        )
        ax.text(
            x_center,
            y_input_top - 0.9,
            f"Seq Length: {steps}",
            ha="center",
            va="center",
            fontsize=9,
            color=text_color,
        )
        ax.text(
            x_center,
            y_input_top - 1.4,
            f"Features: {n_features}",
            ha="center",
            va="center",
            fontsize=9,
            color=text_color,
        )
        ax.text(
            x_center,
            y_input_top - 1.9,
            f"Shape: ({steps}, {n_features})",
            ha="center",
            va="center",
            fontsize=8,
            style="italic",
            color="#666",
        )

        input_boxes.append((x_center, y_input_top))

    # Layer 2: Attention Mechanism (middle, 25% height)
    y_attention_base = 4.0
    y_attention_top = 5.5
    x_attention_center = 5.0

    # Attention box
    rect = plt.Rectangle(
        (x_attention_center - 2.5, y_attention_base),
        5.0,
        1.5,
        facecolor=color_attention,
        edgecolor=edge_color,
        linewidth=2,
    )
    ax.add_patch(rect)

    ax.text(
        x_attention_center,
        y_attention_top - 0.3,
        "Cross-Granularity Attention",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=text_color,
    )
    ax.text(
        x_attention_center,
        y_attention_top - 0.8,
        f"Attention Dim: {attention_dim}",
        ha="center",
        va="center",
        fontsize=10,
        color=text_color,
    )
    ax.text(
        x_attention_center,
        y_attention_top - 1.2,
        f"Fuses {len(granularities)} temporal scales → Unified representation",
        ha="center",
        va="center",
        fontsize=9,
        style="italic",
        color="#666",
    )

    # Arrows from inputs to attention
    for x_in, y_in_top in input_boxes:
        ax.annotate(
            "",
            xy=(x_attention_center, y_attention_base),
            xytext=(x_in, y_in_top),
            arrowprops=dict(arrowstyle="->", lw=2, color=edge_color),
        )

    # Layer 3: Dense Layers (middle-upper, 20% height)
    y_dense_base = 6.0
    y_dense_top = 7.5

    # Dense layers representation
    dense_positions = []
    for i, units in enumerate(hidden_units):
        x_offset = x_attention_center - 1.5 + (i * 1.5)
        rect = plt.Rectangle(
            (x_offset - 0.5, y_dense_base),
            1.0,
            1.5,
            facecolor=color_dense,
            edgecolor=edge_color,
            linewidth=2,
        )
        ax.add_patch(rect)

        ax.text(
            x_offset,
            y_dense_top - 0.5,
            "Dense",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=text_color,
        )
        ax.text(
            x_offset,
            y_dense_top - 1.0,
            f"{units} units",
            ha="center",
            va="center",
            fontsize=9,
            color=text_color,
        )

        dense_positions.append((x_offset, y_dense_base, y_dense_top))

    # Arrow from attention to first dense layer
    if dense_positions:
        ax.annotate(
            "",
            xy=(dense_positions[0][0], dense_positions[0][1]),
            xytext=(x_attention_center, y_attention_top),
            arrowprops=dict(arrowstyle="->", lw=2, color=edge_color),
        )

        # Arrows between dense layers
        for i in range(len(dense_positions) - 1):
            x_from, _, y_from_top = dense_positions[i]
            x_to, y_to_base, _ = dense_positions[i + 1]
            ax.annotate(
                "",
                xy=(x_to, y_to_base + 0.75),
                xytext=(x_from, y_from_top - 0.75),
                arrowprops=dict(arrowstyle="->", lw=2, color=edge_color),
            )

    # Layer 4: Output (top, 20% height)
    y_output_base = 8.0
    y_output_top = 9.0

    # Output box
    rect = plt.Rectangle(
        (x_attention_center - 2.0, y_output_base),
        4.0,
        1.0,
        facecolor=color_output,
        edgecolor=edge_color,
        linewidth=3,
    )
    ax.add_patch(rect)

    if quantiles is not None and len(quantiles) > 0:
        ax.text(
            x_attention_center,
            y_output_top - 0.3,
            "Distributional Output",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=text_color,
        )
        ax.text(
            x_attention_center,
            y_output_top - 0.7,
            f"Shape: ({forecast_horizon}, {n_features}, {len(quantiles)} quantiles)",
            ha="center",
            va="center",
            fontsize=9,
            style="italic",
            color="#666",
        )
    else:
        ax.text(
            x_attention_center,
            y_output_top - 0.3,
            "Point Estimate Output",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=text_color,
        )
        ax.text(
            x_attention_center,
            y_output_top - 0.7,
            f"Shape: ({forecast_horizon}, {n_features})",
            ha="center",
            va="center",
            fontsize=9,
            style="italic",
            color="#666",
        )

    # Arrow from last dense layer to output
    if dense_positions:
        x_last, _, y_last_top = dense_positions[-1]
        ax.annotate(
            "",
            xy=(x_attention_center, y_output_base),
            xytext=(x_last, y_last_top),
            arrowprops=dict(arrowstyle="->", lw=2, color=edge_color),
        )

    # Add legend/notes
    notes_x = 0.5
    notes_y = 7.5
    ax.text(
        notes_x,
        notes_y,
        "Architecture Notes:",
        ha="left",
        va="top",
        fontsize=10,
        fontweight="bold",
        color="#1976D2",
    )
    ax.text(
        notes_x,
        notes_y - 0.5,
        f"• Attention dim ({attention_dim}) >> input length",
        ha="left",
        va="top",
        fontsize=8,
        color=text_color,
    )
    ax.text(
        notes_x,
        notes_y - 1.0,
        "  allows rich feature interactions",
        ha="left",
        va="top",
        fontsize=8,
        color="#666",
    )
    ax.text(
        notes_x,
        notes_y - 1.5,
        "• Single attention layer fuses",
        ha="left",
        va="top",
        fontsize=8,
        color=text_color,
    )
    ax.text(
        notes_x,
        notes_y - 2.0,
        f"  {len(granularities)} granularities simultaneously",
        ha="left",
        va="top",
        fontsize=8,
        color="#666",
    )
    total_params = model_config.get("total_parameters", "N/A")
    param_str = (
        f"{total_params:,}" if isinstance(total_params, (int, float)) else total_params
    )
    ax.text(
        notes_x,
        notes_y - 2.5,
        f"• Total params: {param_str}",
        ha="left",
        va="top",
        fontsize=8,
        color=text_color,
    )

    # Configuration warnings
    ax.text(
        notes_x,
        notes_y - 3.2,
        "⚠️ Configuration Review:",
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#D32F2F",
    )

    # Check for potential issues
    warning_y = notes_y - 3.7
    if steps_per_gran:
        max_steps = max(steps_per_gran.values())
        min_steps = min(steps_per_gran.values())
        ax.text(
            notes_x,
            warning_y,
            f"• Sequence lengths vary: {min_steps}-{max_steps} steps",
            ha="left",
            va="top",
            fontsize=8,
            color="#D32F2F",
        )
        warning_y -= 0.5
        ax.text(
            notes_x,
            warning_y,
            "  (Consider impact on pattern capture)",
            ha="left",
            va="top",
            fontsize=7,
            color="#666",
        )
        warning_y -= 0.5

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close()
        return None
    else:
        return fig


def create_model_card(
    experiment_id: str,
    model_config: dict,
    training_config: dict,
    metrics: dict,
    output_path: str | Path,
    data_config: dict = None,
):
    """
    Create detailed model card with architecture and training details.

    Args:
        experiment_id: Unique experiment identifier
        model_config: Model architecture configuration
        training_config: Training parameters
        metrics: Performance metrics
        output_path: Where to save the model card
        data_config: Dataset configuration (optional)
    """
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Model Card - {experiment_id}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1200px;
            margin: 40px auto;
            padding: 20px;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        }}
        .container {{
            background: white;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            padding: 30px;
        }}
        h1 {{
            color: #1976D2;
            border-bottom: 3px solid #1976D2;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #424242;
            margin-top: 30px;
            border-left: 4px solid #1976D2;
            padding-left: 10px;
        }}
        .section {{
            margin: 20px 0;
        }}
        .metric {{
            display: inline-block;
            background: #E3F2FD;
            padding: 10px 20px;
            margin: 5px;
            border-radius: 5px;
            border-left: 4px solid #1976D2;
        }}
        .metric-label {{
            font-weight: bold;
            color: #424242;
        }}
        .metric-value {{
            color: #1976D2;
            font-size: 1.2em;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #1976D2;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .highlight {{
            background-color: #FFF9C4;
            padding: 2px 5px;
            border-radius: 3px;
        }}
        code {{
            background: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Model Card: {experiment_id}</h1>

        <div class="section">
            <h2>🎯 Model Overview</h2>
            <p><strong>Model Type:</strong> <code>{
        model_config.get("model_type", "N/A")
    }</code></p>
            <p><strong>Architecture:</strong> <span class="highlight">{
        model_config.get("architecture_size", "N/A")
    }</span></p>
            {
        f"<p><strong>Total Parameters:</strong> "
        f"{model_config.get('total_parameters', 'N/A'):,}</p>"
        if model_config.get("total_parameters")
        else ""
    }
            <p><strong>Distributional:</strong> {
        "✅ Yes" if model_config.get("use_distributional", False) else "❌ No"
    }</p>
            {
        f"<p><strong>Quantiles:</strong> "
        f"<code>{model_config.get('quantiles', [])}</code></p>"
        if model_config.get("use_distributional")
        else ""
    }
        </div>

        <div class="section">
            <h2>🏗️ Architecture Details</h2>
            <table>
                <tr><th>Parameter</th><th>Value</th></tr>
                {
        "".join(
            [
                f"<tr><td>{k}</td><td><code>{v}</code></td></tr>"
                for k, v in model_config.items()
            ]
        )
    }
            </table>
        </div>

        <div class="section">
            <h2>⚙️ Training Configuration</h2>
            <table>
                <tr><th>Parameter</th><th>Value</th></tr>
                {
        "".join(
            [
                f"<tr><td>{k}</td><td><code>{v}</code></td></tr>"
                for k, v in training_config.items()
            ]
        )
    }
            </table>
        </div>

        <div class="section">
            <h2>📈 Performance Metrics</h2>
            {
        "".join(
            [
                f'<div class="metric"><span class="metric-label">{k}:</span> <span '
                f'class="metric-value">{v:.6f}</span></div>'
                for k, v in metrics.items()
            ]
        )
    }
        </div>

        <div class="section">
            <h2>📝 Prediction Task</h2>
            <p><strong>Input Sequence Length:</strong> {
        model_config.get("sequence_length", "N/A")
    } steps</p>
            <p><strong>Forecast Horizon:</strong> {
        model_config.get("forecast_horizon", "N/A")
    } steps ahead</p>
            <p><strong>Target Features:</strong> <code>{
        model_config.get("target_columns", [])
    }</code></p>
        </div>

        {
        f'''<div class="section">
            <h2>📊 Dataset Configuration</h2>
            <p><strong>Product:</strong> <code>{
            data_config.get('product', 'N/A')
        }</code></p>
            <p><strong>Multi-Granularity:</strong> {
            '✅ Yes' if data_config.get('use_multi_granularity', False) else '❌ No'
        }</p>
            {
            f"<p><strong>Granularities:</strong> "
            f"<code>{data_config.get('granularities', [])}</code></p>"
            if data_config.get('use_multi_granularity')
            else ''
        }
            {
            f"<p><strong>Steps per Granularity:</strong> "
            f"<code>{data_config.get('steps_per_granularity', {})}</code></p>"
            if data_config.get('use_multi_granularity')
            else ''
        }
            <p><strong>Stratified Sampling:</strong> {
            '✅ Yes' if data_config.get('use_stratified_sampling', False) else '❌ No'
        }</p>
            {
            f"<p><strong>Stratified Ratio:</strong> "
            f"{data_config.get('stratified_ratio', 'N/A'):.0%} of training data from "
            f"{data_config.get('stratified_periods', 'N/A')} periods</p>"
            if data_config.get('use_stratified_sampling')
            else ''
        }
            <p><strong>Data Split:</strong> {
            f"K-Fold CV ({data_config.get('n_folds', 'N/A')}-fold, "
            f"test_idx={data_config.get('test_idx', 'N/A')}, "
            f"val_idx={data_config.get('val_idx', 'N/A')})"
            if data_config.get('use_kfold', False)
            else f"Train {int(data_config.get('train_ratio', 0.7) * 100)}% / Val "
            f"{int(data_config.get('val_ratio', 0.2) * 100)}% / Test "
            f"{int(data_config.get('test_ratio', 0.1) * 100)}%"
        }</p>
            {
            f"<p><strong>Dataset Sizes:</strong> "
            f"Train: {data_config.get('train_size', 'N/A'):,} / "
            f"Val: {data_config.get('val_size', 'N/A'):,} / "
            f"Test: {data_config.get('test_size', 'N/A'):,}</p>"
            if data_config.get('train_size')
            else ''
        }
        </div>'''
        if data_config
        else ""
    }

        <div class="section">
            <p style="color: #666; font-size: 0.9em; margin-top: 40px;">
                Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            </p>
        </div>
    </div>
</body>
</html>
    """

    with open(output_path, "w") as f:
        f.write(html_content)


def plot_multiple_samples_enhanced(
    input_sequence: np.ndarray,
    actual_future: np.ndarray,
    predicted_future: np.ndarray,
    quantiles_future: np.ndarray | None = None,
    quantile_levels: list[float] | None = None,
    timestamps_list: list[np.ndarray] | None = None,
    feature_names: list[str] | None = None,
    num_samples: int = 6,
    save_path: str | Path | None = None,
):
    """
    Plot multiple samples in a grid for comprehensive overview.

    Shows historical context + predictions for multiple examples.
    """
    n_samples = min(num_samples, input_sequence.shape[0])

    # Create grid of plots
    fig = plt.figure(figsize=(20, 4 * n_samples))

    for i in range(n_samples):
        ax = plt.subplot(n_samples, 1, i + 1)

        # Get data for this sample
        hist = input_sequence[i]
        actual = actual_future[i]
        predicted = predicted_future[i]

        seq_len = hist.shape[0]
        horizon = actual.shape[0]

        # Setup x-axis
        if timestamps_list is not None and i < len(timestamps_list):
            times = timestamps_list[i]
            hist_times = times[:seq_len]
            future_times = times[seq_len : seq_len + horizon]
        else:
            hist_times = np.arange(seq_len)
            future_times = np.arange(seq_len, seq_len + horizon)

        # Plot for first feature only (to keep it simple in grid view)
        f_idx = 0

        # Historical
        ax.plot(
            hist_times,
            hist[:, f_idx],
            "o-",
            color="gray",
            alpha=0.5,
            linewidth=1.5,
            markersize=2,
            label="History",
        )

        # Actual
        ax.plot(
            future_times,
            actual[:, f_idx],
            "o-",
            color="#2E7D32",
            linewidth=2,
            markersize=4,
            label="Actual",
        )

        # Predicted
        ax.plot(
            future_times,
            predicted[:, f_idx],
            "s-",
            color="#1976D2",
            linewidth=2,
            markersize=4,
            label="Predicted",
        )

        # Uncertainty bands
        if quantiles_future is not None and quantile_levels is not None:
            quantiles_sample = quantiles_future[i, :, f_idx, :]
            q_levels = np.array(quantile_levels)

            q10_idx = np.argmin(np.abs(q_levels - 0.1))
            q90_idx = np.argmin(np.abs(q_levels - 0.9))

            ax.fill_between(
                future_times,
                quantiles_sample[:, q10_idx],
                quantiles_sample[:, q90_idx],
                alpha=0.2,
                color="#1976D2",
            )

        # Mark prediction start
        ax.axvline(x=hist_times[-1], color="red", linestyle="--", alpha=0.7)

        # Labels
        ax.set_title(f"Sample #{i}", fontweight="bold")
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper left", fontsize=9)

        # Compute MAE for this sample
        mae = np.mean(np.abs(actual[:, f_idx] - predicted[:, f_idx]))
        ax.text(
            0.98,
            0.98,
            f"MAE: {mae:.4f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    fig.suptitle(
        "Multi-Step Predictions: Multiple Samples Overview",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        return fig
