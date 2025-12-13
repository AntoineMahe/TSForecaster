#!/usr/bin/env python3
"""
Unit tests for visualization module.
"""

import unittest
import sys
from pathlib import Path
import numpy as np
import tempfile
import shutil

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from visualization.prediction_plots import (
    plot_single_step_predictions,
    plot_multi_step_trajectories,
    plot_error_analysis,
    plot_horizon_performance,
    plot_prediction_intervals,
    compute_prediction_metrics
)
from visualization.report_generator import (
    PredictionReportGenerator,
    generate_prediction_report
)


class TestPredictionPlots(unittest.TestCase):
    """Test prediction plotting functions."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        """Clean up temporary directory."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_plot_single_step_1d(self):
        """Test single-step plot with 1D data."""
        actual = np.random.randn(100)
        predicted = actual + np.random.randn(100) * 0.1

        save_path = self.temp_dir / "single_step_1d.png"
        fig = plot_single_step_predictions(
            actual, predicted,
            save_path=save_path,
            show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_single_step_2d(self):
        """Test single-step plot with 2D data (multivariate)."""
        actual = np.random.randn(100, 3)
        predicted = actual + np.random.randn(100, 3) * 0.1

        save_path = self.temp_dir / "single_step_2d.png"
        fig = plot_single_step_predictions(
            actual, predicted,
            feature_names=["f1", "f2", "f3"],
            save_path=save_path,
            show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_single_step_3d_squeeze(self):
        """Test single-step plot with 3D data (samples, 1, features) - should squeeze."""
        actual = np.random.randn(100, 1, 2)  # horizon=1
        predicted = actual + np.random.randn(100, 1, 2) * 0.1

        save_path = self.temp_dir / "single_step_3d.png"
        fig = plot_single_step_predictions(
            actual, predicted,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_single_step_wrong_shape(self):
        """Test single-step plot with multi-step data (should return None)."""
        actual = np.random.randn(100, 5, 2)  # horizon=5
        predicted = actual + np.random.randn(100, 5, 2) * 0.1

        fig = plot_single_step_predictions(
            actual, predicted,
            show=False
        )

        # Should return None and log warning
        self.assertIsNone(fig)

    def test_plot_multi_step_trajectories(self):
        """Test multi-step trajectory plot."""
        actual = np.random.randn(50, 10, 2)  # 50 samples, horizon=10, 2 features
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        save_path = self.temp_dir / "multi_step.png"
        fig = plot_multi_step_trajectories(
            actual, predicted,
            feature_names=["close", "volume"],
            num_examples=4,
            save_path=save_path,
            show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_error_analysis_2d(self):
        """Test error analysis with 2D data."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        save_path = self.temp_dir / "error_analysis.png"
        fig = plot_error_analysis(
            actual, predicted,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_error_analysis_3d(self):
        """Test error analysis with 3D data (should flatten)."""
        actual = np.random.randn(50, 10, 2)  # Multi-step
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        save_path = self.temp_dir / "error_analysis_3d.png"
        fig = plot_error_analysis(
            actual, predicted,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_horizon_performance(self):
        """Test horizon performance plot."""
        actual = np.random.randn(50, 10, 2)
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        save_path = self.temp_dir / "horizon.png"
        fig = plot_horizon_performance(
            actual, predicted,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_horizon_performance_wrong_shape(self):
        """Test horizon performance with 2D data (should return None)."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        fig = plot_horizon_performance(
            actual, predicted,
            show=False
        )

        self.assertIsNone(fig)

    def test_plot_prediction_intervals(self):
        """Test prediction intervals plot."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        save_path = self.temp_dir / "intervals.png"
        fig = plot_prediction_intervals(
            actual, predicted,
            confidence=0.95,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_compute_metrics_2d(self):
        """Test metrics computation with 2D data."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        metrics = compute_prediction_metrics(
            actual, predicted,
            feature_names=["f1", "f2"]
        )

        # Check overall metrics exist
        self.assertIn('overall_mae', metrics)
        self.assertIn('overall_rmse', metrics)
        self.assertIn('overall_r2', metrics)

        # Check per-feature metrics
        self.assertIn('f1_mae', metrics)
        self.assertIn('f1_rmse', metrics)
        self.assertIn('f1_r2', metrics)
        self.assertIn('f1_mape', metrics)

        self.assertIn('f2_mae', metrics)
        self.assertIn('f2_rmse', metrics)

        # All metrics should be numeric
        for key, value in metrics.items():
            self.assertIsInstance(value, (int, float))

    def test_compute_metrics_3d(self):
        """Test metrics computation with 3D data (should flatten)."""
        actual = np.random.randn(50, 10, 2)
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        metrics = compute_prediction_metrics(
            actual, predicted,
            feature_names=["f1", "f2"]
        )

        self.assertIn('overall_mae', metrics)
        self.assertIn('f1_mae', metrics)
        self.assertIn('f2_mae', metrics)


class TestReportGenerator(unittest.TestCase):
    """Test HTML report generation."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        """Clean up temporary directory."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_report_generator_init(self):
        """Test report generator initialization."""
        report = PredictionReportGenerator("test_exp", self.temp_dir)

        self.assertEqual(report.experiment_name, "test_exp")
        self.assertEqual(report.output_dir, self.temp_dir)
        self.assertEqual(len(report.figures), 0)
        self.assertEqual(len(report.metrics), 0)

    def test_add_metrics(self):
        """Test adding metrics to report."""
        report = PredictionReportGenerator("test_exp", self.temp_dir)

        metrics = {
            'mae': 0.5,
            'rmse': 0.7,
            'r2': 0.85
        }
        report.add_metrics(metrics)

        self.assertEqual(len(report.metrics), 3)
        self.assertEqual(report.metrics['mae'], 0.5)

    def test_add_metadata(self):
        """Test adding metadata to report."""
        report = PredictionReportGenerator("test_exp", self.temp_dir)

        metadata = {
            'model': 'LSTM',
            'epochs': 100,
            'batch_size': 32
        }
        report.add_metadata(metadata)

        self.assertEqual(len(report.metadata), 3)
        self.assertEqual(report.metadata['model'], 'LSTM')

    def test_generate_html(self):
        """Test HTML generation."""
        report = PredictionReportGenerator("test_exp", self.temp_dir)

        # Add some data
        report.add_metrics({'mae': 0.5, 'rmse': 0.7})
        report.add_metadata({'model': 'LSTM', 'epochs': 100})

        # Generate report
        report_path = report.generate_html()

        # Check file exists
        self.assertTrue(Path(report_path).exists())

        # Check content
        with open(report_path, 'r') as f:
            content = f.read()

        self.assertIn('test_exp', content)
        self.assertIn('mae', content.lower())  # Case-insensitive check
        self.assertIn('0.5', content)
        self.assertIn('LSTM', content)
        self.assertIn('100', content)

    def test_generate_prediction_report(self):
        """Test quick report generation function."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        report_path = generate_prediction_report(
            experiment_name="quick_test",
            actual=actual,
            predicted=predicted,
            output_dir=self.temp_dir,
            feature_names=["f1", "f2"],
            metadata={'model': 'MLP'},
            include_plots=['single_step', 'error_analysis']
        )

        # Check report exists
        self.assertTrue(Path(report_path).exists())

        # Check content
        with open(report_path, 'r') as f:
            content = f.read()

        self.assertIn('quick_test', content)
        self.assertIn('MLP', content)


class TestShapeHandling(unittest.TestCase):
    """Test various input shape combinations."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        """Clean up temporary directory."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_shapes_1d(self):
        """Test with 1D data (samples,)."""
        actual = np.random.randn(100)
        predicted = actual + np.random.randn(100) * 0.1

        # Should work with all plot functions
        fig1 = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNotNone(fig1)

        fig2 = plot_error_analysis(actual, predicted, show=False)
        self.assertIsNotNone(fig2)

        fig3 = plot_prediction_intervals(actual, predicted, show=False)
        self.assertIsNotNone(fig3)

        metrics = compute_prediction_metrics(actual, predicted)
        self.assertIn('overall_mae', metrics)

    def test_shapes_2d_single_feature(self):
        """Test with 2D data (samples, 1)."""
        actual = np.random.randn(100, 1)
        predicted = actual + np.random.randn(100, 1) * 0.1

        fig = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNotNone(fig)

        metrics = compute_prediction_metrics(actual, predicted)
        self.assertIn('overall_mae', metrics)

    def test_shapes_2d_multi_feature(self):
        """Test with 2D data (samples, features)."""
        actual = np.random.randn(100, 3)
        predicted = actual + np.random.randn(100, 3) * 0.1

        fig = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNotNone(fig)

        metrics = compute_prediction_metrics(actual, predicted)
        self.assertIn('overall_mae', metrics)
        self.assertIn('feature_0_mae', metrics)

    def test_shapes_3d_horizon_1(self):
        """Test with 3D data (samples, 1, features) - should be treated as single-step."""
        actual = np.random.randn(100, 1, 2)
        predicted = actual + np.random.randn(100, 1, 2) * 0.1

        # Single-step should work (will squeeze)
        fig = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNotNone(fig)

        # Multi-step should also work
        fig2 = plot_multi_step_trajectories(actual, predicted, num_examples=2, show=False)
        self.assertIsNotNone(fig2)

    def test_shapes_3d_multi_horizon(self):
        """Test with 3D data (samples, horizon, features) - multi-step."""
        actual = np.random.randn(50, 10, 2)
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        # Single-step should return None (wrong shape)
        fig1 = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNone(fig1)

        # Multi-step should work
        fig2 = plot_multi_step_trajectories(actual, predicted, num_examples=3, show=False)
        self.assertIsNotNone(fig2)

        # Horizon performance should work
        fig3 = plot_horizon_performance(actual, predicted, show=False)
        self.assertIsNotNone(fig3)

        # Error analysis should work (will flatten)
        fig4 = plot_error_analysis(actual, predicted, show=False)
        self.assertIsNotNone(fig4)


class TestMetricsAccuracy(unittest.TestCase):
    """Test metrics computation accuracy."""

    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        actual = np.random.randn(100, 2)
        predicted = actual.copy()

        metrics = compute_prediction_metrics(actual, predicted)

        # MAE and RMSE should be ~0
        self.assertAlmostEqual(metrics['overall_mae'], 0.0, places=10)
        self.assertAlmostEqual(metrics['overall_rmse'], 0.0, places=10)

        # R² should be 1.0 (perfect)
        self.assertAlmostEqual(metrics['overall_r2'], 1.0, places=5)

    def test_known_metrics(self):
        """Test metrics with known values."""
        actual = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        predicted = np.array([[1.1, 2.1], [2.9, 3.9], [5.1, 6.1]])

        metrics = compute_prediction_metrics(actual, predicted)

        # Check MAE (mean of absolute differences)
        expected_mae = np.mean(np.abs(actual - predicted))
        self.assertAlmostEqual(metrics['overall_mae'], expected_mae, places=10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
