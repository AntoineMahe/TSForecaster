#!/usr/bin/env python3
"""
HTML Report Generator for Time-Series Prediction Analysis.

Generates comprehensive, self-contained HTML reports with:
- Embedded plots (base64 encoded)
- Interactive metrics tables
- Summary statistics
- Model configuration
"""

import base64
import logging
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def fig_to_base64(fig: plt.Figure) -> str:
    """Convert matplotlib figure to base64 string for HTML embedding."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode("utf-8")
    buffer.close()
    plt.close(fig)
    return img_base64


def png_file_to_base64(file_path: Path) -> str | None:
    """Convert PNG file to base64 string for HTML embedding."""
    file_path = Path(file_path)
    if not file_path.exists():
        logger.warning(f"PNG file not found: {file_path}")
        return None

    with open(file_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")
    return img_base64


class PredictionReportGenerator:
    """
    Generate comprehensive HTML reports for prediction analysis.
    """

    def __init__(
        self,
        experiment_name: str,
        output_dir: Path,
        model_config: dict = None,
        training_config: dict = None,
        data_config: dict = None,
        timestamps_data=None,
    ):
        """
        Initialize report generator.

        Args:
            experiment_name: Name of the experiment
            output_dir: Directory to save the report
            model_config: Model architecture configuration (optional)
            training_config: Training parameters (optional)
            data_config: Dataset configuration (optional)
            timestamps_data: Timestamp data for plots (optional)
        """
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.figures = {}  # Store figures as base64
        self.metrics = {}  # Store metrics
        self.metadata = {}  # Store experiment metadata
        self.model_config = model_config or {}  # Store model config
        self.training_config = training_config or {}  # Store training config
        self.data_config = data_config or {}  # Store data config
        self.timestamps_data = timestamps_data  # Store timestamps

        logger.info(f"Initialized report generator for {experiment_name}")

    def add_figure(self, name: str, fig: plt.Figure):
        """Add a matplotlib figure to the report."""
        self.figures[name] = fig_to_base64(fig)
        logger.debug(f"Added figure: {name}")

    def add_png_file(self, name: str, file_path: Path):
        """Add a PNG file to the report."""
        img_base64 = png_file_to_base64(file_path)
        if img_base64:
            self.figures[name] = img_base64
            logger.debug(f"Added PNG file: {name} from {file_path}")

    def add_metrics(self, metrics: dict[str, float]):
        """Add metrics dictionary to the report."""
        self.metrics.update(metrics)
        logger.debug(f"Added {len(metrics)} metrics")

    def add_metadata(self, metadata: dict):
        """Add experiment metadata to the report."""
        self.metadata.update(metadata)
        logger.debug(f"Added metadata: {list(metadata.keys())}")

    def generate_html(self, save_path: Path | None = None) -> str:
        """
        Generate HTML report.

        Args:
            save_path: Path to save HTML file (default: output_dir/report.html)

        Returns:
            Path to generated HTML file
        """
        if save_path is None:
            save_path = self.output_dir / f"{self.experiment_name}_report.html"

        html_content = self._build_html()

        with open(save_path, "w") as f:
            f.write(html_content)

        logger.info(f"Generated HTML report: {save_path}")
        return str(save_path)

    def _build_html(self) -> str:
        """Build complete HTML document."""
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Prediction Report - {self.experiment_name}</title>
    <style>
        {self._get_css()}
    </style>
</head>
<body>
    <div class="container">
        {self._build_header()}
        {self._build_model_card_section()}
        {self._build_quantile_calibration_section()}
        {self._build_architecture_section()}
        {self._build_data_configuration_section()}
        {self._build_data_statistics_section()}
        {self._build_metadata_section()}
        {self._build_metrics_section()}
        {self._build_figures_section()}
        {self._build_footer()}
    </div>
</body>
</html>
"""
        return html

    def _get_css(self) -> str:
        """Get CSS styling for the report."""
        return """
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow: hidden;
        }

        header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }

        h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            font-weight: 600;
        }

        h2 {
            font-size: 1.8em;
            margin-top: 40px;
            margin-bottom: 20px;
            padding: 15px;
            background: #f8f9fa;
            border-left: 5px solid #667eea;
            color: #333;
        }

        .subtitle {
            font-size: 1.2em;
            opacity: 0.9;
        }

        .content {
            padding: 40px;
        }

        .metadata-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }

        .metadata-item {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #667eea;
        }

        .metadata-item strong {
            display: block;
            color: #667eea;
            font-size: 0.9em;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .metadata-item span {
            font-size: 1.3em;
            color: #333;
            font-weight: 500;
        }

        .metrics-table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: white;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            border-radius: 8px;
            overflow: hidden;
        }

        .metrics-table th {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-size: 0.9em;
        }

        .metrics-table td {
            padding: 12px 15px;
            border-bottom: 1px solid #eee;
        }

        .metrics-table tr:hover {
            background: #f8f9fa;
        }

        .metric-value {
            font-weight: 600;
            color: #667eea;
            font-family: 'Courier New', monospace;
        }

        .figure-container {
            margin: 30px 0;
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            overflow: hidden;
        }

        .figure-title {
            background: #f8f9fa;
            padding: 15px;
            font-weight: 600;
            color: #333;
            border-bottom: 2px solid #667eea;
        }

        .figure-container img {
            width: 100%;
            display: block;
        }

        footer {
            background: #f8f9fa;
            padding: 20px;
            text-align: center;
            color: #666;
            font-size: 0.9em;
            border-top: 1px solid #eee;
        }

        .timestamp {
            color: #999;
            font-size: 0.85em;
        }

        .badge {
            display: inline-block;
            padding: 5px 12px;
            background: #667eea;
            color: white;
            border-radius: 20px;
            font-size: 0.85em;
            margin: 5px;
        }

        @media print {
            body {
                background: white;
                padding: 0;
            }
            .container {
                box-shadow: none;
            }
        }
        """

    def _build_header(self) -> str:
        """Build header section."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"""
        <header>
            <h1>Time-Series Prediction Report</h1>
            <div class="subtitle">{self.experiment_name}</div>
            <div class="timestamp">{timestamp}</div>
        </header>
        """

    def _build_model_card_section(self) -> str:
        """Build model card summary section."""
        # Extract model and training info from metadata
        model_type = self.metadata.get("model_type", "N/A")
        is_distributional = self.metadata.get("is_distributional", False)
        n_quantiles = self.metadata.get("n_quantiles", "N/A")

        # Get quantile levels from model_config if available
        quantile_levels = None
        if hasattr(self, "model_config") and self.model_config:
            quantile_levels = self.model_config.get("quantiles", None)

        distributional_badge = ""
        quantile_info = ""
        if is_distributional:
            distributional_badge = (
                '<span class="badge" style="background:#4CAF50;">✅ Distributional '
                "Forecasting</span>"
            )
            if quantile_levels:
                quantile_str = ", ".join(str(q) for q in quantile_levels)
                quantile_info = f"""
                <div class="metadata-item">
                    <strong>Quantile Levels</strong>
                    <span>{n_quantiles} quantiles: [{quantile_str}]</span>
                </div>
                """
        else:
            distributional_badge = (
                '<span class="badge" style="background:#999;">📈 Point Estimate</span>'
            )

        return f"""
        <div class="content">
            <h2>📊 Model Summary</h2>
            <div class="metadata-grid">
                <div class="metadata-item">
                    <strong>Model Type</strong>
                    <span>{model_type}</span>
                </div>
                <div class="metadata-item">
                    <strong>Prediction Type</strong>
                    <span>{distributional_badge}</span>
                </div>
                {quantile_info}
            </div>
            <p style="margin-top: 15px; color: #666; font-size: 0.95em;">
                {
            "ℹ️ Distributional forecasting provides uncertainty quantification "
            "through quantile predictions. See quantile diagnostics section "
            "for calibration analysis."
            if is_distributional
            else "ℹ️ Point estimate model provides single-valued predictions "
            "without uncertainty quantification."
        }
            </p>
        </div>
        """

    def _build_architecture_section(self) -> str:
        """Build architecture section with diagram and details."""
        # Check if architecture diagram exists
        architecture_path = self.output_dir / "architecture_diagram.png"
        if not architecture_path.exists():
            return ""

        # Embed diagram as base64
        import base64

        with open(architecture_path, "rb") as f:
            img_data = base64.b64encode(f.read()).decode()

        # Extract architecture details from metadata or figures
        model_config = getattr(self, "model_config", self.metadata)
        _training_config = getattr(self, "training_config", self.metadata)

        # Build architecture details table
        arch_details = []

        # Model architecture
        if "model_type" in model_config:
            arch_details.append(("Model Type", model_config["model_type"]))
        if "attention_dim" in model_config:
            arch_details.append(("Attention Dimension", model_config["attention_dim"]))
        if "hidden_units" in model_config:
            units_str = " → ".join(str(u) for u in model_config["hidden_units"])
            arch_details.append(("Hidden Units", units_str))
        if "dropout" in model_config:
            arch_details.append(("Dropout Rate", f"{model_config['dropout']:.2f}"))
        if "total_parameters" in model_config:
            arch_details.append(
                ("Total Parameters", f"{model_config['total_parameters']:,}")
            )

        # Distributional info
        if "use_distributional" in model_config and model_config["use_distributional"]:
            quantiles = model_config.get("quantiles", [])
            quantile_str = ", ".join(str(q) for q in quantiles)
            arch_details.append(("Quantile Levels", quantile_str))

        # Build HTML for details
        details_html = ""
        for key, value in arch_details:
            details_html += f"""
            <div class="metadata-item">
                <strong>{key}</strong>
                <span>{value}</span>
            </div>
            """

        return f"""
        <div class="content">
            <h2>🏗️ Network Architecture</h2>
            <div style="text-align: center; margin: 20px 0;">
                <img src="data:image/png;base64,{img_data}"
                     alt="Neural Network Architecture"
                     style="max-width: 100%; height: auto; border: 1px solid #ddd; \
border-radius: 5px;">
            </div>
            <h3 style="margin-top: 30px; color: #667eea;">Architecture Details</h3>
            <div class="metadata-grid">
                {details_html}
            </div>
            <p style="margin-top: 15px; color: #666; font-size: 0.95em;">
                ℹ️ The diagram shows the multi-granularity architecture where multiple \
temporal resolutions
                are fused through a cross-granularity attention mechanism. The \
attention dimension is chosen
                larger than individual sequence lengths to enable rich feature \
interactions across time scales.
            </p>
        </div>
        """

    def _build_data_configuration_section(self) -> str:
        """Build data configuration section."""
        # Use self.data_config if available, fallback to training_config/metadata
        data_cfg = getattr(self, "data_config", {})
        training_cfg = getattr(self, "training_config", {})

        data_details = []

        # Product
        if data_cfg.get("product"):
            data_details.append(("Product", data_cfg["product"]))

        # Target columns
        if data_cfg.get("target_columns"):
            targets = data_cfg["target_columns"]
            if isinstance(targets, list):
                data_details.append(("Target Features", ", ".join(targets)))
            else:
                data_details.append(("Target Features", targets))

        # Forecast horizon
        if data_cfg.get("forecast_horizon") or training_cfg.get("forecast_horizon"):
            horizon = data_cfg.get("forecast_horizon") or training_cfg.get(
                "forecast_horizon"
            )
            data_details.append(("Forecast Horizon", f"{horizon} steps"))

        # Multi-granularity
        if data_cfg.get("use_multi_granularity"):
            data_details.append(("Multi-Granularity", "✅ Yes"))
            if data_cfg.get("granularities"):
                gran_str = ", ".join(data_cfg["granularities"])
                data_details.append(("Granularities", gran_str))
            if data_cfg.get("steps_per_granularity"):
                steps = data_cfg["steps_per_granularity"]
                steps_str = ", ".join(f"{k}: {v} steps" for k, v in steps.items())
                data_details.append(("Sequence Lengths", steps_str))

        # Stratified sampling
        if data_cfg.get("use_stratified_sampling"):
            data_details.append(("Stratified Sampling", "✅ Yes"))
            if data_cfg.get("stratified_ratio") and data_cfg.get("stratified_periods"):
                data_details.append(
                    (
                        "Sampling Strategy",
                        f"{data_cfg['stratified_ratio']:.0%} of training data from "
                        f"{data_cfg['stratified_periods']} periods",
                    )
                )

        # Data split - check for K-fold first, then standard split
        if data_cfg.get("use_kfold", False):
            split_str = (
                f"K-Fold CV ({data_cfg.get('n_folds', 'N/A')}-fold, "
                f"test_idx={data_cfg.get('test_idx', 'N/A')}, "
                f"val_idx={data_cfg.get('val_idx', 'N/A')})"
            )
            data_details.append(("Data Split", split_str))
        elif (
            data_cfg.get("train_ratio")
            and data_cfg.get("val_ratio")
            and data_cfg.get("test_ratio")
        ):
            split_str = (
                f"Train {int(data_cfg['train_ratio'] * 100)}% / Val "
                f"{int(data_cfg['val_ratio'] * 100)}% / Test "
                f"{int(data_cfg['test_ratio'] * 100)}%"
            )
            data_details.append(("Data Split", split_str))

        # Dataset sizes (actual sample counts)
        if (
            data_cfg.get("train_size")
            and data_cfg.get("val_size")
            and data_cfg.get("test_size")
        ):
            total = (
                data_cfg["train_size"] + data_cfg["val_size"] + data_cfg["test_size"]
            )
            size_str = (
                f"Train: {data_cfg['train_size']:,} / Val: {data_cfg['val_size']:,} / "
                f"Test: {data_cfg['test_size']:,} (Total: {total:,})"
            )
            data_details.append(("Dataset Sizes", size_str))

        # Training scheme (IMPORTANT!)
        training_scheme = training_cfg.get("training_scheme", "uniform")
        scheme_display = {
            "uniform": "🎯 Uniform (Standard random sampling)",
            "per": "⭐ PER (Prioritized Experience Replay)",
            "grad": "📊 GRAD (Gradient-Based Sampling)",
        }.get(training_scheme.lower(), f"🔧 {training_scheme.upper()}")
        data_details.append(("Training Scheme", scheme_display))

        # Batch size
        if training_cfg.get("batch_size"):
            data_details.append(("Batch Size", training_cfg["batch_size"]))

        # Learning rate
        if training_cfg.get("learning_rate"):
            data_details.append(
                ("Learning Rate", f"{training_cfg['learning_rate']:.6f}")
            )

        # Epochs
        if training_cfg.get("epochs"):
            data_details.append(("Training Epochs", training_cfg["epochs"]))

        if not data_details:
            return ""

        # Build HTML
        details_html = ""
        for key, value in data_details:
            details_html += f"""
            <div class="metadata-item">
                <strong>{key}</strong>
                <span>{value}</span>
            </div>
            """

        return f"""
        <div class="content">
            <h2>📊 Dataset & Training Configuration</h2>
            <div class="metadata-grid">
                {details_html}
            </div>
            <p style="margin-top: 15px; color: #666; font-size: 0.95em;">
                ℹ️ Multi-granularity forecasting uses different temporal resolutions \
simultaneously.
                Each granularity has its own sequence length, capturing patterns at \
different time scales.
            </p>
        </div>
        """

    def _build_quantile_calibration_section(self) -> str:
        """Build quantile calibration section showing coverage statistics."""
        # Check if this is a distributional model with coverage stats
        coverage_stats = self.metadata.get("coverage_stats", {})
        is_distributional = self.metadata.get("is_distributional", False)

        if not is_distributional or not coverage_stats:
            return ""

        # Build calibration quality assessment
        calibration_html = """
        <div style="background: #F5F5F5; padding: 20px; border-radius: 8px; \
margin-bottom: 20px;">
            <h3 style="margin: 0 0 15px 0; color: #333;">📊 Calibration Quality \
Assessment</h3>
            <table style="width: 100%; border-collapse: collapse; background: white;">
                <thead>
                    <tr style="background: #667eea; color: white;">
                        <th style="padding: 12px; text-align: left;">Confidence \
Level</th>
                        <th style="padding: 12px; text-align: center;">Expected \
Coverage</th>
                        <th style="padding: 12px; text-align: center;">Observed \
Coverage</th>
                        <th style="padding: 12px; text-align: center;">Error</th>
                        <th style="padding: 12px; text-align: center;">Status</th>
                    </tr>
                </thead>
                <tbody>
        """

        # Add rows for each confidence level
        confidence_levels = ["50", "80", "90"]
        for level in confidence_levels:
            expected = coverage_stats.get(f"expected_{level}", 0)
            observed = coverage_stats.get(f"observed_{level}", 0)
            error = coverage_stats.get(f"coverage_error_{level}", 0)
            is_calibrated = coverage_stats.get(f"is_calibrated_{level}", False)

            # Color code based on calibration quality
            if is_calibrated:
                status_badge = (
                    '<span style="background: #4CAF50; color: white; padding: 4px '
                    '12px; border-radius: 4px; font-weight: bold;">✓ Calibrated</span>'
                )
                row_color = "#E8F5E9"
            else:
                status_badge = (
                    '<span style="background: #F44336; color: white; padding: 4px '
                    '12px; border-radius: 4px; font-weight: bold;">✗ '
                    "Miscalibrated</span>"
                )
                row_color = "#FFEBEE"

            # Format error with sign
            error_str = f"+{error * 100:.1f}%" if error > 0 else f"{error * 100:.1f}%"
            error_color = (
                "#F44336"
                if abs(error) > 0.1
                else "#FF9800"
                if abs(error) > 0.05
                else "#4CAF50"
            )

            calibration_html += f"""
                    <tr style="background: {row_color};">
                        <td style="padding: 12px; border-bottom: 1px solid \
#ddd;"><strong>{level}%</strong></td>
                        <td style="padding: 12px; text-align: center; border-bottom: \
1px solid #ddd;">{expected * 100:.1f}%</td>
                        <td style="padding: 12px; text-align: center; border-bottom: \
1px solid #ddd; font-weight: bold;">{observed * 100:.1f}%</td>
                        <td style="padding: 12px; text-align: center; border-bottom: \
1px solid #ddd; color: {error_color}; font-weight: bold;">{error_str}</td>
                        <td style="padding: 12px; text-align: center; border-bottom: \
1px solid #ddd;">{status_badge}</td>
                    </tr>
            """

        calibration_html += """
                </tbody>
            </table>
        </div>
        """

        # Add interpretation guide
        interpretation = """
        <div style="background: #FFF3E0; padding: 15px; border-left: 4px solid \
#FF9800; border-radius: 4px; margin-top: 15px;">
            <p style="margin: 0; font-weight: bold; color: #E65100;">⚠️ Interpretation \
Guide:</p>
            <ul style="margin: 10px 0 0 0; padding-left: 20px; color: #666;">
                <li><strong>Well-calibrated</strong>: Observed coverage matches \
expected (error < 5%)</li>
                <li><strong>Over-confident</strong>: Observed < Expected (negative \
error) - Intervals too narrow</li>
                <li><strong>Under-confident</strong>: Observed > Expected (positive \
error) - Intervals too wide</li>
            </ul>
        </div>
        """

        return f"""
        <div class="content">
            <h2>🎯 Quantile Prediction Calibration</h2>
            {calibration_html}
            {interpretation}
            <p style="margin-top: 15px; color: #666; font-size: 0.95em;">
                ℹ️ Calibration quality indicates how well the predicted uncertainty \
matches reality.
                A well-calibrated model's 50% confidence interval should contain 50% \
of actual values.
                See <strong>quantile_diagnostics.png</strong> for detailed PIT \
histogram and coverage plots.
            </p>
        </div>
        """

    def _build_data_statistics_section(self) -> str:
        """Build data statistics section showing dataset size and date ranges."""
        # Extract data statistics from metadata
        data_stats = self.metadata.get("data_statistics", {})

        # Also extract from data_config if available
        if not data_stats and self.data_config.get("dataset_sizes"):
            dataset_sizes = self.data_config["dataset_sizes"]
            data_stats = {
                "train_samples": dataset_sizes.get("train", 0),
                "val_samples": dataset_sizes.get("val", 0),
                "test_samples": dataset_sizes.get("test", 0),
            }

        if not data_stats:
            return ""

        # Build statistics table
        stats_html = ""

        # Sample counts
        if "train_samples" in data_stats:
            stats_html += f"""
            <div class="metadata-item">
                <strong>Training Samples</strong>
                <span>{data_stats["train_samples"]:,}</span>
            </div>
            """
        if "val_samples" in data_stats:
            stats_html += f"""
            <div class="metadata-item">
                <strong>Validation Samples</strong>
                <span>{data_stats["val_samples"]:,}</span>
            </div>
            """
        if "test_samples" in data_stats:
            stats_html += f"""
            <div class="metadata-item">
                <strong>Test Samples</strong>
                <span>{data_stats["test_samples"]:,}</span>
            </div>
            """

        # Total samples
        total = sum(
            [
                data_stats.get("train_samples", 0),
                data_stats.get("val_samples", 0),
                data_stats.get("test_samples", 0),
            ]
        )
        if total > 0:
            stats_html += f"""
            <div class="metadata-item">
                <strong>Total Samples</strong>
                <span>{total:,}</span>
            </div>
            """

        # Date ranges
        if "date_range_start" in data_stats and "date_range_end" in data_stats:
            stats_html += f"""
            <div class="metadata-item">
                <strong>Data Period Start</strong>
                <span>{data_stats["date_range_start"]}</span>
            </div>
            <div class="metadata-item">
                <strong>Data Period End</strong>
                <span>{data_stats["date_range_end"]}</span>
            </div>
            """

            # Calculate duration
            try:
                from datetime import datetime

                start = datetime.fromisoformat(data_stats["date_range_start"])
                end = datetime.fromisoformat(data_stats["date_range_end"])
                duration_days = (end - start).days
                stats_html += f"""
                <div class="metadata-item">
                    <strong>Data Coverage</strong>
                    <span>{duration_days} days ({duration_days / 365.25:.1f} \
years)</span>
                </div>
                """
            except Exception:
                pass

        # Product/ticker
        if "product" in data_stats:
            stats_html += f"""
            <div class="metadata-item">
                <strong>Product/Ticker</strong>
                <span>{data_stats["product"]}</span>
            </div>
            """

        if not stats_html:
            return ""

        # Build warnings
        warnings_html = ""
        if total > 0:
            if total < 1000:
                warnings_html += (
                    '<p style="color: #D32F2F; font-weight: bold;">⚠️ Limited data: '
                    "Less than 1,000 samples may not be sufficient for robust "
                    "training.</p>"
                )
            elif total < 5000:
                warnings_html += (
                    '<p style="color: #F57C00;">⚠️ Moderate data: Consider collecting '
                    "more samples for better generalization.</p>"
                )

        # Check for date range variety
        if "date_range_start" in data_stats and "date_range_end" in data_stats:
            try:
                start = datetime.fromisoformat(data_stats["date_range_start"])
                end = datetime.fromisoformat(data_stats["date_range_end"])
                duration_days = (end - start).days
                if duration_days < 30:
                    warnings_html += (
                        '<p style="color: #D32F2F; font-weight: bold;">⚠️ Short time '
                        "period: Less than 30 days may lack market variety (bull/bear "
                        "cycles, volatility regimes).</p>"
                    )
                elif duration_days < 90:
                    warnings_html += (
                        '<p style="color: #F57C00;">⚠️ Limited time coverage: Consider '
                        "expanding to multiple months for better variety.</p>"
                    )
            except Exception:
                pass

        # Add data volume summary at top
        volume_summary = ""
        if total > 0:
            volume_summary = f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        color: white; padding: 20px; border-radius: 8px; \
margin-bottom: 20px; text-align: center;">
                <h3 style="margin: 0; font-size: 1.8em; color: white;">📊 Total \
Training Data Volume</h3>
                <p style="margin: 10px 0 0 0; font-size: 2.5em; font-weight: bold; \
color: white;">{total:,} samples</p>
                <p style="margin: 5px 0 0 0; font-size: 1.1em; opacity: 0.9; color: \
white;">
                    Train: {data_stats.get("train_samples", 0):,} |
                    Val: {data_stats.get("val_samples", 0):,} |
                    Test: {data_stats.get("test_samples", 0):,}
                </p>
            </div>
            """

        return f"""
        <div class="content">
            <h2>📈 Dataset Statistics</h2>
            {volume_summary}
            <div class="metadata-grid">
                {stats_html}
            </div>
            {warnings_html}
            <p style="margin-top: 15px; color: #666; font-size: 0.95em;">
                ℹ️ Data quantity and variety are critical for model performance. \
Insufficient data or
                limited time coverage may result in overfitting and poor \
generalization to unseen market conditions.
            </p>
        </div>
        """

    def _build_metadata_section(self) -> str:
        """Build metadata section."""
        if not self.metadata:
            return ""

        metadata_items = ""
        for key, value in self.metadata.items():
            # Format key nicely
            display_key = key.replace("_", " ").title()
            metadata_items += f"""
            <div class="metadata-item">
                <strong>{display_key}</strong>
                <span>{value}</span>
            </div>
            """

        return f"""
        <div class="content">
            <h2>Experiment Configuration</h2>
            <div class="metadata-grid">
                {metadata_items}
            </div>
        </div>
        """

    def _build_metrics_section(self) -> str:
        """Build metrics table section."""
        if not self.metrics:
            return ""

        # Separate overall metrics and per-feature metrics
        overall_metrics = {}
        feature_metrics = {}

        for key, value in self.metrics.items():
            if key.startswith("overall_"):
                overall_metrics[key] = value
            else:
                feature_metrics[key] = value

        # Build overall metrics table
        overall_rows = ""
        for key, value in overall_metrics.items():
            metric_name = key.replace("overall_", "").upper()
            overall_rows += f"""
            <tr>
                <td>{metric_name}</td>
                <td class="metric-value">{value:.6f}</td>
            </tr>
            """

        # Build feature metrics table
        feature_rows = ""
        for key, value in feature_metrics.items():
            feature_rows += f"""
            <tr>
                <td>{key}</td>
                <td class="metric-value">{value:.6f}</td>
            </tr>
            """

        overall_table = (
            f"""
        <table class="metrics-table">
            <thead>
                <tr>
                    <th>Overall Metric</th>
                    <th>Value</th>
                </tr>
            </thead>
            <tbody>
                {overall_rows}
            </tbody>
        </table>
        """
            if overall_rows
            else ""
        )

        feature_table = (
            f"""
        <table class="metrics-table">
            <thead>
                <tr>
                    <th>Feature-Specific Metric</th>
                    <th>Value</th>
                </tr>
            </thead>
            <tbody>
                {feature_rows}
            </tbody>
        </table>
        """
            if feature_rows
            else ""
        )

        return f"""
        <div class="content">
            <h2>Performance Metrics</h2>
            {overall_table}
            {feature_table}
        </div>
        """

    def _build_figures_section(self) -> str:
        """Build figures section."""
        if not self.figures:
            return ""

        figures_html = ""
        for name, img_base64 in self.figures.items():
            # Format name nicely
            display_name = name.replace("_", " ").title()
            figures_html += f"""
            <div class="figure-container">
                <div class="figure-title">{display_name}</div>
                <img src="data:image/png;base64,{img_base64}" alt="{display_name}">
            </div>
            """

        return f"""
        <div class="content">
            <h2>Visualizations</h2>
            {figures_html}
        </div>
        """

    def _build_footer(self) -> str:
        """Build footer section."""
        return f"""
        <footer>
            <p>Generated by TSForecaster - Time-Series Forecasting Framework</p>
            <p class="timestamp">Report generated: \
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        </footer>
        """


def generate_prediction_report(
    experiment_name: str,
    actual: np.ndarray,
    predicted: np.ndarray,
    output_dir: Path,
    feature_names: list[str] | None = None,
    metadata: dict | None = None,
    model_config: dict | None = None,
    training_config: dict | None = None,
    data_config: dict | None = None,
    timestamps_data=None,
    include_plots: list[str] | None = None,
) -> str:
    """
    Quick function to generate a complete prediction report.

    Args:
        experiment_name: Name of the experiment
        actual: Ground truth values
        predicted: Predicted values
        output_dir: Directory to save report
        feature_names: Names of features
        metadata: Experiment metadata
        model_config: Model architecture configuration (optional)
        training_config: Training parameters (optional)
        include_plots: List of plot types to include
            Options: 'single_step', 'multi_step', 'error_analysis',
                    'horizon_performance', 'confidence_intervals'

    Returns:
        Path to generated HTML report
    """
    from .prediction_plots import (
        compute_prediction_metrics,
        plot_error_analysis,
        plot_horizon_performance,
        plot_prediction_intervals,
        plot_single_step_predictions,
    )

    # Default plots
    if include_plots is None:
        if len(actual.shape) == 3 and actual.shape[1] > 1:
            # Multi-step prediction
            include_plots = ["error_analysis", "horizon_performance", "autoregressive"]
        else:
            # Single-step prediction
            # NOTE: Always include autoregressive for comparison across different
            # horizons
            include_plots = ["single_step", "error_analysis", "autoregressive"]

    # Initialize report generator with model/training/data config and timestamps
    report = PredictionReportGenerator(
        experiment_name,
        output_dir,
        model_config,
        training_config,
        data_config,
        timestamps_data,
    )

    # Add metadata
    if metadata:
        report.add_metadata(metadata)

    # Compute and add metrics
    metrics = compute_prediction_metrics(actual, predicted, feature_names)
    report.add_metrics(metrics)

    logger.info(f"Generating {len(include_plots)} plots for report...")

    # Generate and add figures
    # NOTE: Autoregressive plot is now generated in analyze_predictions() and saved to
    # disk
    # Here we just need to ensure it's included in the HTML report via the static file

    if "single_step" in include_plots:
        fig = plot_single_step_predictions(
            actual,
            predicted,
            feature_names=feature_names,
            show=False,
            timestamps=timestamps_data,
        )
        if fig:
            report.add_figure("single_step_predictions", fig)

    if "error_analysis" in include_plots:
        fig = plot_error_analysis(
            actual,
            predicted,
            feature_names=feature_names,
            show=False,
            timestamps=timestamps_data,
        )
        if fig:
            report.add_figure("error_analysis", fig)

    if "horizon_performance" in include_plots and len(actual.shape) == 3:
        fig = plot_horizon_performance(
            actual, predicted, feature_names=feature_names, show=False
        )
        if fig:
            report.add_figure("horizon_performance", fig)

    if "confidence_intervals" in include_plots:
        fig = plot_prediction_intervals(
            actual, predicted, feature_names=feature_names, confidence=0.95, show=False
        )
        if fig:
            report.add_figure("prediction_intervals", fig)

    # Check for enhanced visualization PNG files and add them
    enhanced_plots = {
        "enhanced_context": "enhanced_prediction_with_context.png",
        "distributional_fan_chart": "distributional_fan_chart.png",
        "autoregressive_10step": "autoregressive_10step.png",
    }

    for plot_name, filename in enhanced_plots.items():
        plot_path = output_dir / filename
        if plot_path.exists():
            logger.info(f"Adding enhanced plot: {filename}")
            report.add_png_file(plot_name, plot_path)

    # Check for model card and add link if available
    model_card_path = output_dir / f"{experiment_name}_model_card.html"
    if model_card_path.exists():
        report.add_metadata({"model_card_path": str(model_card_path)})

    # Generate HTML report
    report_path = report.generate_html()

    logger.info(f"Report generated successfully: {report_path}")
    return report_path
