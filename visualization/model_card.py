"""
Model card generation for HTML reports.

Provides comprehensive model architecture summaries including:
- Model type and distribution type
- Layer-by-layer breakdown
- Parameter counts
- Training configuration
- Performance metrics
"""

import json
from typing import Dict, Any, List
from datetime import datetime


def generate_model_card_html(
    architecture: Dict[str, Any],
    training_config: Dict[str, Any],
    performance_metrics: Dict[str, Any],
    dataset_info: Dict[str, Any] = None
) -> str:
    """
    Generate HTML model card.

    Args:
        architecture: Architecture summary from model.get_architecture_summary()
        training_config: Training configuration (epochs, batch_size, learning_rate, etc.)
        performance_metrics: Performance metrics (loss, MAE, etc.)
        dataset_info: Optional dataset information

    Returns:
        HTML string for model card
    """

    # Extract key information
    model_type = architecture.get('model_type', 'Unknown')
    dist_type = architecture.get('distribution_type', 'point')
    total_params = architecture.get('total_parameters', 0)
    trainable_params = architecture.get('trainable_parameters', 0)
    base_model = architecture.get('base_model', {})
    dist_head = architecture.get('distribution_head', {})

    # Format numbers
    def format_number(n):
        if n >= 1_000_000:
            return f"{n/1_000_000:.2f}M"
        elif n >= 1_000:
            return f"{n/1_000:.2f}K"
        else:
            return str(n)

    html = f"""
    <div class="model-card">
        <h2>📊 Model Card</h2>

        <!-- Overview Section -->
        <div class="card-section">
            <h3>Model Overview</h3>
            <div class="info-grid">
                <div class="info-item">
                    <span class="info-label">Model Type:</span>
                    <span class="info-value">{model_type}</span>
                </div>
                <div class="info-item">
                    <span class="info-label">Distribution:</span>
                    <span class="info-value">{dist_type.title()}</span>
                </div>
                <div class="info-item">
                    <span class="info-label">Total Parameters:</span>
                    <span class="info-value">{format_number(total_params)} ({total_params:,})</span>
                </div>
                <div class="info-item">
                    <span class="info-label">Trainable Parameters:</span>
                    <span class="info-value">{format_number(trainable_params)} ({trainable_params:,})</span>
                </div>
            </div>
        </div>

        <!-- Architecture Section -->
        <div class="card-section">
            <h3>Architecture Details</h3>

            <!-- Base Model -->
            <div class="architecture-subsection">
                <h4>Base Model ({base_model.get('type', 'Unknown')})</h4>
                <p class="param-count">Parameters: {format_number(base_model.get('parameter_count', 0))}</p>

                <table class="layer-table">
                    <thead>
                        <tr>
                            <th>Layer</th>
                            <th>Type</th>
                            <th>Configuration</th>
                            <th>Parameters</th>
                        </tr>
                    </thead>
                    <tbody>
    """

    # Base model layers
    for idx, layer in enumerate(base_model.get('layers', [])[:20]):  # Limit to first 20 layers
        layer_config = []
        if 'units' in layer:
            layer_config.append(f"units={layer['units']}")
        if 'filters' in layer:
            layer_config.append(f"filters={layer['filters']}")
        if 'kernel_size' in layer:
            layer_config.append(f"kernel={layer['kernel_size']}")
        if 'activation' in layer:
            layer_config.append(f"activation={layer['activation']}")

        config_str = ", ".join(layer_config) if layer_config else "-"

        html += f"""
                        <tr>
                            <td>{idx + 1}. {layer['name']}</td>
                            <td><code>{layer['type']}</code></td>
                            <td>{config_str}</td>
                            <td>{format_number(layer['params'])}</td>
                        </tr>
        """

    if len(base_model.get('layers', [])) > 20:
        html += f"""
                        <tr>
                            <td colspan="4" style="text-align: center; font-style: italic;">
                                ... and {len(base_model['layers']) - 20} more layers
                            </td>
                        </tr>
        """

    html += """
                    </tbody>
                </table>
            </div>

            <!-- Distribution Head -->
            <div class="architecture-subsection">
    """

    html += f"""
                <h4>Distribution Head ({dist_head.get('type', 'Unknown')})</h4>
                <p class="param-count">Parameters: {format_number(dist_head.get('parameter_count', 0))}</p>

                <table class="layer-table">
                    <thead>
                        <tr>
                            <th>Layer</th>
                            <th>Type</th>
                            <th>Configuration</th>
                            <th>Parameters</th>
                        </tr>
                    </thead>
                    <tbody>
    """

    for idx, layer in enumerate(dist_head.get('layers', [])):
        layer_config = []
        if 'units' in layer:
            layer_config.append(f"units={layer['units']}")
        if 'activation' in layer:
            layer_config.append(f"activation={layer['activation']}")

        config_str = ", ".join(layer_config) if layer_config else "-"

        html += f"""
                        <tr>
                            <td>{idx + 1}. {layer['name']}</td>
                            <td><code>{layer['type']}</code></td>
                            <td>{config_str}</td>
                            <td>{format_number(layer['params'])}</td>
                        </tr>
        """

    html += """
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Training Configuration -->
        <div class="card-section">
            <h3>Training Configuration</h3>
            <div class="info-grid">
    """

    # Add training config items
    for key, value in training_config.items():
        # Format key for display
        display_key = key.replace('_', ' ').title()

        # Format value
        if isinstance(value, float):
            display_value = f"{value:.4g}"
        elif isinstance(value, list):
            display_value = ", ".join(str(v) for v in value[:5])
            if len(value) > 5:
                display_value += ", ..."
        else:
            display_value = str(value)

        html += f"""
                <div class="info-item">
                    <span class="info-label">{display_key}:</span>
                    <span class="info-value">{display_value}</span>
                </div>
        """

    html += """
            </div>
        </div>

        <!-- Performance Metrics -->
        <div class="card-section">
            <h3>Performance Summary</h3>
            <table class="metrics-table">
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Train</th>
                        <th>Validation</th>
                        <th>Test</th>
                    </tr>
                </thead>
                <tbody>
    """

    # Add metrics
    metric_names = list(set([k.replace('train_', '').replace('val_', '').replace('test_', '')
                             for k in performance_metrics.keys()]))

    for metric in metric_names:
        train_val = performance_metrics.get(f'train_{metric}', performance_metrics.get(metric, '-'))
        val_val = performance_metrics.get(f'val_{metric}', '-')
        test_val = performance_metrics.get(f'test_{metric}', '-')

        # Format values
        def fmt(v):
            if v == '-':
                return '-'
            elif isinstance(v, (int, float)):
                return f"{v:.4g}"
            else:
                return str(v)

        html += f"""
                    <tr>
                        <td><strong>{metric.upper()}</strong></td>
                        <td>{fmt(train_val)}</td>
                        <td>{fmt(val_val)}</td>
                        <td>{fmt(test_val)}</td>
                    </tr>
        """

    html += """
                </tbody>
            </table>
        </div>
    """

    # Dataset info (if provided)
    if dataset_info:
        html += """
        <div class="card-section">
            <h3>Dataset Information</h3>
            <div class="info-grid">
        """

        for key, value in dataset_info.items():
            display_key = key.replace('_', ' ').title()
            display_value = str(value)

            html += f"""
                <div class="info-item">
                    <span class="info-label">{display_key}:</span>
                    <span class="info-value">{display_value}</span>
                </div>
            """

        html += """
            </div>
        </div>
        """

    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html += f"""
        <div class="card-footer">
            <p>Generated: {timestamp}</p>
        </div>
    </div>
    """

    return html


def get_model_card_css() -> str:
    """
    Get CSS styles for model card.

    Returns:
        CSS string
    """
    return """
    .model-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 30px;
        margin: 30px 0;
        color: white;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
    }

    .model-card h2 {
        margin-top: 0;
        font-size: 28px;
        font-weight: 600;
    }

    .card-section {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 20px;
        margin: 20px 0;
        backdrop-filter: blur(10px);
    }

    .card-section h3 {
        margin-top: 0;
        font-size: 20px;
        font-weight: 500;
        border-bottom: 2px solid rgba(255, 255, 255, 0.3);
        padding-bottom: 10px;
        margin-bottom: 15px;
    }

    .architecture-subsection {
        margin: 15px 0;
        padding: 15px;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 6px;
    }

    .architecture-subsection h4 {
        margin-top: 0;
        font-size: 16px;
        font-weight: 500;
    }

    .param-count {
        color: rgba(255, 255, 255, 0.8);
        font-size: 14px;
        margin: 5px 0 15px 0;
    }

    .info-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 15px;
    }

    .info-item {
        display: flex;
        justify-content: space-between;
        padding: 10px;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 4px;
    }

    .info-label {
        font-weight: 500;
        color: rgba(255, 255, 255, 0.8);
    }

    .info-value {
        font-weight: 600;
        color: white;
        text-align: right;
    }

    .layer-table, .metrics-table {
        width: 100%;
        border-collapse: collapse;
        margin: 10px 0;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 4px;
        overflow: hidden;
    }

    .layer-table th, .metrics-table th {
        background: rgba(0, 0, 0, 0.2);
        padding: 12px;
        text-align: left;
        font-weight: 600;
        border-bottom: 2px solid rgba(255, 255, 255, 0.2);
    }

    .layer-table td, .metrics-table td {
        padding: 10px 12px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }

    .layer-table tbody tr:hover, .metrics-table tbody tr:hover {
        background: rgba(255, 255, 255, 0.05);
    }

    .layer-table code {
        background: rgba(0, 0, 0, 0.2);
        padding: 2px 6px;
        border-radius: 3px;
        font-family: 'Courier New', monospace;
        font-size: 13px;
    }

    .card-footer {
        margin-top: 20px;
        padding-top: 15px;
        border-top: 1px solid rgba(255, 255, 255, 0.2);
        text-align: center;
        color: rgba(255, 255, 255, 0.7);
        font-size: 14px;
    }
    """


def export_model_card_json(
    architecture: Dict[str, Any],
    training_config: Dict[str, Any],
    performance_metrics: Dict[str, Any],
    output_path: str
):
    """
    Export model card as JSON for programmatic access.

    Args:
        architecture: Architecture summary
        training_config: Training configuration
        performance_metrics: Performance metrics
        output_path: Path to save JSON file
    """
    model_card = {
        'architecture': architecture,
        'training_config': training_config,
        'performance_metrics': performance_metrics,
        'timestamp': datetime.now().isoformat(),
    }

    with open(output_path, 'w') as f:
        json.dump(model_card, f, indent=2)
