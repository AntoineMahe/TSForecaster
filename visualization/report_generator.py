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
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional
import json
import logging
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def fig_to_base64(fig: plt.Figure) -> str:
    """Convert matplotlib figure to base64 string for HTML embedding."""
    buffer = BytesIO()
    fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    buffer.close()
    plt.close(fig)
    return img_base64


class PredictionReportGenerator:
    """
    Generate comprehensive HTML reports for prediction analysis.
    """

    def __init__(self, experiment_name: str, output_dir: Path):
        """
        Initialize report generator.

        Args:
            experiment_name: Name of the experiment
            output_dir: Directory to save the report
        """
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.figures = {}  # Store figures as base64
        self.metrics = {}  # Store metrics
        self.metadata = {}  # Store experiment metadata

        logger.info(f"Initialized report generator for {experiment_name}")

    def add_figure(self, name: str, fig: plt.Figure):
        """Add a matplotlib figure to the report."""
        self.figures[name] = fig_to_base64(fig)
        logger.debug(f"Added figure: {name}")

    def add_metrics(self, metrics: Dict[str, float]):
        """Add metrics dictionary to the report."""
        self.metrics.update(metrics)
        logger.debug(f"Added {len(metrics)} metrics")

    def add_metadata(self, metadata: Dict):
        """Add experiment metadata to the report."""
        self.metadata.update(metadata)
        logger.debug(f"Added metadata: {list(metadata.keys())}")

    def generate_html(self, save_path: Optional[Path] = None) -> str:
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

        with open(save_path, 'w') as f:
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

    def _build_metadata_section(self) -> str:
        """Build metadata section."""
        if not self.metadata:
            return ""

        metadata_items = ""
        for key, value in self.metadata.items():
            # Format key nicely
            display_key = key.replace('_', ' ').title()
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
            if key.startswith('overall_'):
                overall_metrics[key] = value
            else:
                feature_metrics[key] = value

        # Build overall metrics table
        overall_rows = ""
        for key, value in overall_metrics.items():
            metric_name = key.replace('overall_', '').upper()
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

        overall_table = f"""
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
        """ if overall_rows else ""

        feature_table = f"""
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
        """ if feature_rows else ""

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
            display_name = name.replace('_', ' ').title()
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
            <p class="timestamp">Report generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        </footer>
        """


def generate_prediction_report(
    experiment_name: str,
    actual: np.ndarray,
    predicted: np.ndarray,
    output_dir: Path,
    feature_names: Optional[List[str]] = None,
    metadata: Optional[Dict] = None,
    include_plots: Optional[List[str]] = None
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
        include_plots: List of plot types to include
            Options: 'single_step', 'multi_step', 'error_analysis',
                    'horizon_performance', 'confidence_intervals'

    Returns:
        Path to generated HTML report
    """
    from .prediction_plots import (
        plot_single_step_predictions,
        plot_multi_step_trajectories,
        plot_error_analysis,
        plot_horizon_performance,
        plot_prediction_intervals,
        compute_prediction_metrics
    )

    # Default plots
    if include_plots is None:
        if len(actual.shape) == 3 and actual.shape[1] > 1:
            # Multi-step prediction
            include_plots = ['multi_step', 'error_analysis', 'horizon_performance']
        else:
            # Single-step prediction
            include_plots = ['single_step', 'error_analysis', 'confidence_intervals']

    # Initialize report generator
    report = PredictionReportGenerator(experiment_name, output_dir)

    # Add metadata
    if metadata:
        report.add_metadata(metadata)

    # Compute and add metrics
    metrics = compute_prediction_metrics(actual, predicted, feature_names)
    report.add_metrics(metrics)

    logger.info(f"Generating {len(include_plots)} plots for report...")

    # Generate and add figures
    if 'single_step' in include_plots:
        fig = plot_single_step_predictions(
            actual, predicted,
            feature_names=feature_names,
            show=False
        )
        if fig:
            report.add_figure('single_step_predictions', fig)

    if 'multi_step' in include_plots and len(actual.shape) == 3:
        fig = plot_multi_step_trajectories(
            actual, predicted,
            feature_names=feature_names,
            num_examples=6,
            show=False
        )
        if fig:
            report.add_figure('multi_step_trajectories', fig)

    if 'error_analysis' in include_plots:
        fig = plot_error_analysis(
            actual, predicted,
            feature_names=feature_names,
            show=False
        )
        if fig:
            report.add_figure('error_analysis', fig)

    if 'horizon_performance' in include_plots and len(actual.shape) == 3:
        fig = plot_horizon_performance(
            actual, predicted,
            feature_names=feature_names,
            show=False
        )
        if fig:
            report.add_figure('horizon_performance', fig)

    if 'confidence_intervals' in include_plots:
        fig = plot_prediction_intervals(
            actual, predicted,
            feature_names=feature_names,
            confidence=0.95,
            show=False
        )
        if fig:
            report.add_figure('prediction_intervals', fig)

    # Generate HTML report
    report_path = report.generate_html()

    logger.info(f"Report generated successfully: {report_path}")
    return report_path
