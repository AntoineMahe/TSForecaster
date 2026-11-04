"""
Generate HTML report from experiment results.
Generic script that works for any experiment structure.
"""

import argparse
import base64
import contextlib
import json
from datetime import datetime
from pathlib import Path


def image_to_base64(image_path):
    """Convert image to base64 for embedding in HTML."""
    if not image_path.exists():
        return None
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def safe_get(dict_obj, key, default="N/A"):
    """Safely get value from dict, return default if missing."""
    return dict_obj.get(key, default)


def format_value(value, precision=4):
    """Format numeric values consistently."""
    if value is None or value == "N/A":
        return "N/A"
    if isinstance(value, (int, float)):
        if abs(value) < 0.01 or abs(value) > 10000:
            return f"{value:.{precision}e}"
        return f"{value:.{precision}f}"
    return str(value)


def generate_html_report(
    experiment_dir: str, experiment_id: str, output_path: str = None
):
    """
    Generate HTML report from experiment results.

    Args:
        experiment_dir: Path to experiment results directory
        experiment_id: Experiment ID (e.g., "exp_0000")
        output_path: Optional custom output path for HTML file
    """
    exp_path = Path(experiment_dir)
    viz_path = exp_path / "visualizations" / experiment_id

    if not viz_path.exists():
        print(f"❌ Visualization directory not found: {viz_path}")
        return None

    # Load experiment summary
    summary_file = exp_path / "experiment_summary.json"
    if not summary_file.exists():
        print(f"❌ Experiment summary not found: {summary_file}")
        return None

    with open(summary_file) as f:
        summary = json.load(f)

    # Find experiment result
    exp_result = None
    for result in summary.get("results", []):
        if result.get("experiment_id") == experiment_id:
            exp_result = result
            break

    if exp_result is None:
        print(f"❌ Experiment {experiment_id} not found in summary")
        return None

    # Get model name from best_models or experiment result
    model_name = experiment_id  # Fallback
    if (
        "best_models" in summary
        and "overall" in summary["best_models"]
        and len(summary["best_models"]["overall"]) > 0
    ):
        for model in summary["best_models"]["overall"]:
            if model.get("experiment_id") == experiment_id:
                model_name = model.get("model_name", model_name)
                break

    # Load metrics file if exists
    metrics_text = ""
    metrics_file = viz_path / "metrics.txt"
    if metrics_file.exists():
        with open(metrics_file) as f:
            metrics_text = f.read()
    else:
        metrics_text = "No detailed metrics file found."

    # Load images
    images = {}
    for img_name in [
        "single_step_predictions",
        "prediction_intervals",
        "error_analysis",
        "multi_step_predictions",
        "horizon_performance",
    ]:
        img_path = viz_path / f"{img_name}.png"
        img_base64 = image_to_base64(img_path)
        if img_base64:
            images[img_name] = img_base64

    # Calculate derived metrics
    val_mae = safe_get(exp_result, "val_mae", 0)
    test_mae = safe_get(exp_result, "test_mae", 0)

    if val_mae != 0 and val_mae != "N/A" and test_mae != "N/A":
        gen_gap = abs(float(test_mae) - float(val_mae)) / float(val_mae) * 100
    else:
        gen_gap = "N/A"

    # Parse MAPE from metrics if available (reserved for future use)
    _price_mape = "N/A"
    if "close_mape" in metrics_text:
        for line in metrics_text.split("\n"):
            if "close_mape" in line.lower():
                with contextlib.suppress(Exception):
                    _price_mape = float(line.split(":")[-1].strip())

    # Format dates
    start_time = safe_get(exp_result, "start_time", "")
    end_time = safe_get(exp_result, "end_time", "")

    try:
        start_str = (
            datetime.fromisoformat(start_time).strftime("%Y-%m-%d %H:%M:%S")
            if start_time != "N/A"
            else "N/A"
        )
        end_str = (
            datetime.fromisoformat(end_time).strftime("%Y-%m-%d %H:%M:%S")
            if end_time != "N/A"
            else "N/A"
        )
    except Exception:
        start_str = str(start_time)
        end_str = str(end_time)

    # Generate HTML
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Experiment Results - {experiment_id}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
        }}
        .header p {{ font-size: 1.2em; opacity: 0.9; }}
        .content {{ padding: 40px; }}
        .section {{
            margin-bottom: 40px;
            padding: 30px;
            background: #f8f9fa;
            border-radius: 10px;
            border-left: 5px solid #667eea;
        }}
        .section h2 {{
            color: #667eea;
            margin-bottom: 20px;
            font-size: 1.8em;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
            border-top: 4px solid #667eea;
        }}
        .metric-card h3 {{
            color: #667eea;
            font-size: 0.9em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }}
        .metric-card .value {{
            font-size: 2em;
            font-weight: bold;
            color: #333;
        }}
        .metric-card .label {{
            font-size: 0.9em;
            color: #666;
            margin-top: 5px;
        }}
        .metric-card.success {{ border-top-color: #28a745; }}
        .metric-card.success h3 {{ color: #28a745; }}
        .metric-card.warning {{ border-top-color: #ffc107; }}
        .metric-card.warning h3 {{ color: #ffc107; }}
        .metric-card.error {{ border-top-color: #dc3545; }}
        .metric-card.error h3 {{ color: #dc3545; }}
        .config-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: white;
            border-radius: 8px;
            overflow: hidden;
        }}
        .config-table th, .config-table td {{
            padding: 15px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        .config-table th {{
            background: #667eea;
            color: white;
            font-weight: 600;
        }}
        .config-table tr:hover {{ background: #f5f5f5; }}
        .plot-container {{
            margin: 30px 0;
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }}
        .plot-container h3 {{
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.3em;
        }}
        .plot-container img {{
            width: 100%;
            height: auto;
            border-radius: 5px;
        }}
        .metrics-text {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            font-family: 'Courier New', monospace;
            font-size: 0.9em;
            line-height: 1.8;
            overflow-x: auto;
            white-space: pre-wrap;
            border: 1px solid #ddd;
        }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            background: #f8f9fa;
            border-top: 1px solid #ddd;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚀 Experiment Results</h1>
            <p>{model_name}</p>
            <p style="font-size: 0.9em; margin-top: 10px;">
                {start_str} - {end_str}
            </p>
        </div>

        <div class="content">
            <div class="section">
                <h2>📊 Performance Summary</h2>
                <div class="metrics-grid">
                    <div class="metric-card success">
                        <h3>Test MAE</h3>
                        <div \
class="value">{format_value(safe_get(exp_result, "test_mae"))}</div>
                        <div class="label">Test set performance</div>
                    </div>
                    <div class="metric-card success">
                        <h3>Val MAE</h3>
                        <div \
class="value">{format_value(safe_get(exp_result, "val_mae"))}</div>
                        <div class="label">Validation performance</div>
                    </div>
                    <div class="metric-card success">
                        <h3>Test Loss</h3>
                        <div \
class="value">{format_value(safe_get(exp_result, "test_loss"))}</div>
                        <div class="label">Test loss</div>
                    </div>
                    <div class="metric-card">
                        <h3>Generalization Gap</h3>
                        <div \
class="value">{format_value(gen_gap) if gen_gap != "N/A" else "N/A"}</div>
                        <div class="label">Val → Test (%)</div>
                    </div>
                    <div class="metric-card">
                        <h3>Duration</h3>
                        <div \
class="value">{
        int(safe_get(exp_result, "duration_seconds", 0) / 60)
        if safe_get(exp_result, "duration_seconds") != "N/A"
        else "N/A"
    }</div>
                        <div class="label">minutes</div>
                    </div>
                    <div class="metric-card">
                        <h3>Parameters</h3>
                        <div \
class="value">{safe_get(exp_result, "num_parameters", "N/A"):,}</div>
                        <div class="label">Model size</div>
                    </div>
                </div>
            </div>

            <div class="section">
                <h2>⚙️ Experiment Details</h2>
                <table class="config-table">
                    <tr>
                        <th>Attribute</th>
                        <th>Value</th>
                    </tr>
                    <tr>
                        <td><strong>Experiment ID</strong></td>
                        <td>{experiment_id}</td>
                    </tr>
                    <tr>
                        <td><strong>Model Name</strong></td>
                        <td>{model_name}</td>
                    </tr>
                    <tr>
                        <td><strong>Status</strong></td>
                        <td>{safe_get(exp_result, "status", "Unknown").upper()}</td>
                    </tr>
                    <tr>
                        <td><strong>Train Loss</strong></td>
                        <td>{format_value(safe_get(exp_result, "train_loss"))}</td>
                    </tr>
                    <tr>
                        <td><strong>Train MAE</strong></td>
                        <td>{format_value(safe_get(exp_result, "train_mae"))}</td>
                    </tr>
                    <tr>
                        <td><strong>Val Loss</strong></td>
                        <td>{format_value(safe_get(exp_result, "val_loss"))}</td>
                    </tr>
                    <tr>
                        <td><strong>Test Loss</strong></td>
                        <td>{format_value(safe_get(exp_result, "test_loss"))}</td>
                    </tr>
                    <tr>
                        <td><strong>Checkpoint Path</strong></td>
                        <td>{safe_get(exp_result, "checkpoint_path", "N/A")}</td>
                    </tr>
                </table>
            </div>

            <div class="section">
                <h2>📈 Detailed Metrics</h2>
                <div class="metrics-text">{metrics_text}</div>
            </div>
"""

    # Add visualizations
    if images:
        html += """
            <div class="section">
                <h2>📊 Visualizations</h2>
"""

        if "single_step_predictions" in images:
            html += f"""
                <div class="plot-container">
                    <h3>Single-Step Predictions</h3>
                    <img \
src="data:image/png;base64,{images["single_step_predictions"]}" \
alt="Single-Step Predictions">
                </div>
"""

        if "multi_step_predictions" in images:
            html += f"""
                <div class="plot-container">
                    <h3>Multi-Step Predictions</h3>
                    <img \
src="data:image/png;base64,{images["multi_step_predictions"]}" \
alt="Multi-Step Predictions">
                </div>
"""

        if "error_analysis" in images:
            html += f"""
                <div class="plot-container">
                    <h3>Error Analysis</h3>
                    <img src="data:image/png;base64,{images["error_analysis"]}" \
alt="Error Analysis">
                </div>
"""

        if "prediction_intervals" in images:
            html += f"""
                <div class="plot-container">
                    <h3>Prediction Intervals</h3>
                    <img src="data:image/png;base64,{images["prediction_intervals"]}" \
alt="Prediction Intervals">
                </div>
"""

        if "horizon_performance" in images:
            html += f"""
                <div class="plot-container">
                    <h3>Horizon Performance</h3>
                    <img src="data:image/png;base64,{images["horizon_performance"]}" \
alt="Horizon Performance">
                </div>
"""

        html += """
            </div>
"""

    html += f"""
        </div>

        <div class="footer">
            <p><strong>Experiment:</strong> {experiment_id}</p>
            <p><strong>Generated:</strong> \
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
            <p style="margin-top: 10px; color: #999;">
                TSForecaster - Time Series Forecasting Framework
            </p>
        </div>
    </div>
</body>
</html>"""

    # Determine output path
    if output_path is None:
        output_path = viz_path / f"{experiment_id}_report.html"
    else:
        output_path = Path(output_path)

    # Save HTML
    with open(output_path, "w") as f:
        f.write(html)

    print(f"✅ HTML report generated: {output_path}")
    print(f"📊 Open in browser: file://{output_path.absolute()}")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate HTML report from experiment results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_html_report.py experiments/results/eth_usd_1m_single_best exp_0000
  python generate_html_report.py experiments/results/my_experiment exp_0001 --output \
custom_report.html
        """,
    )

    parser.add_argument(
        "experiment_dir", type=str, help="Path to experiment results directory"
    )

    parser.add_argument(
        "experiment_id", type=str, help="Experiment ID (e.g., exp_0000, exp_0001)"
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Optional custom output path for HTML file",
    )

    args = parser.parse_args()

    report_path = generate_html_report(
        experiment_dir=args.experiment_dir,
        experiment_id=args.experiment_id,
        output_path=args.output,
    )

    if report_path is None:
        exit(1)


if __name__ == "__main__":
    main()
