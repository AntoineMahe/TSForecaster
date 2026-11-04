#!/usr/bin/env python3
"""
Unit tests for visualization module.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from visualization.plot_utils import (  # noqa: E402
    create_2subplot_figure,
    create_top_subplot_label,
    detect_volume_feature,
    format_datetime_axis,
    generate_feature_colors,
)
from visualization.prediction_plots import (  # noqa: E402
    compute_prediction_metrics,
    generate_autoregressive_predictions,
    plot_autoregressive_predictions,
    plot_error_analysis,
    plot_horizon_performance,
    plot_multi_step_trajectories,
    plot_prediction_intervals,
    plot_single_step_predictions,
)
from visualization.report_generator import (  # noqa: E402
    PredictionReportGenerator,
    generate_prediction_report,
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
            actual, predicted, save_path=save_path, show=False
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_single_step_2d(self):
        """Test single-step plot with 2D data (multivariate)."""
        actual = np.random.randn(100, 3)
        predicted = actual + np.random.randn(100, 3) * 0.1

        save_path = self.temp_dir / "single_step_2d.png"
        fig = plot_single_step_predictions(
            actual,
            predicted,
            feature_names=["f1", "f2", "f3"],
            save_path=save_path,
            show=False,
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_single_step_3d_squeeze(self):
        """Test single-step plot with 3D data (samples, 1, features) - should
        squeeze."""
        actual = np.random.randn(100, 1, 2)  # horizon=1
        predicted = actual + np.random.randn(100, 1, 2) * 0.1

        save_path = self.temp_dir / "single_step_3d.png"
        fig = plot_single_step_predictions(
            actual,
            predicted,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False,
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_single_step_wrong_shape(self):
        """Test single-step plot with multi-step data (should return None)."""
        actual = np.random.randn(100, 5, 2)  # horizon=5
        predicted = actual + np.random.randn(100, 5, 2) * 0.1

        fig = plot_single_step_predictions(actual, predicted, show=False)

        # Should return None and log warning
        self.assertIsNone(fig)

    def test_plot_multi_step_trajectories(self):
        """Test multi-step trajectory plot."""
        actual = np.random.randn(50, 10, 2)  # 50 samples, horizon=10, 2 features
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        save_path = self.temp_dir / "multi_step.png"
        fig = plot_multi_step_trajectories(
            actual,
            predicted,
            feature_names=["close", "volume"],
            num_examples=4,
            save_path=save_path,
            show=False,
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_error_analysis_2d(self):
        """Test error analysis with 2D data."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        save_path = self.temp_dir / "error_analysis.png"
        fig = plot_error_analysis(
            actual,
            predicted,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False,
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_error_analysis_3d(self):
        """Test error analysis with 3D data (should flatten)."""
        actual = np.random.randn(50, 10, 2)  # Multi-step
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        save_path = self.temp_dir / "error_analysis_3d.png"
        fig = plot_error_analysis(
            actual,
            predicted,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False,
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_horizon_performance(self):
        """Test horizon performance plot."""
        actual = np.random.randn(50, 10, 2)
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        save_path = self.temp_dir / "horizon.png"
        fig = plot_horizon_performance(
            actual,
            predicted,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False,
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_plot_horizon_performance_wrong_shape(self):
        """Test horizon performance with 2D data (should return None)."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        fig = plot_horizon_performance(actual, predicted, show=False)

        self.assertIsNone(fig)

    def test_plot_prediction_intervals(self):
        """Test prediction intervals plot."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        save_path = self.temp_dir / "intervals.png"
        fig = plot_prediction_intervals(
            actual,
            predicted,
            confidence=0.95,
            feature_names=["f1", "f2"],
            save_path=save_path,
            show=False,
        )

        self.assertIsNotNone(fig)
        self.assertTrue(save_path.exists())

    def test_compute_metrics_2d(self):
        """Test metrics computation with 2D data."""
        actual = np.random.randn(100, 2)
        predicted = actual + np.random.randn(100, 2) * 0.1

        metrics = compute_prediction_metrics(
            actual, predicted, feature_names=["f1", "f2"]
        )

        # Check overall metrics exist
        self.assertIn("overall_mae", metrics)
        self.assertIn("overall_rmse", metrics)
        self.assertIn("overall_r2", metrics)

        # Check per-feature metrics
        self.assertIn("f1_mae", metrics)
        self.assertIn("f1_rmse", metrics)
        self.assertIn("f1_r2", metrics)
        self.assertIn("f1_mape", metrics)

        self.assertIn("f2_mae", metrics)
        self.assertIn("f2_rmse", metrics)

        # All metrics should be numeric
        for _, value in metrics.items():
            self.assertIsInstance(value, (int, float))

    def test_compute_metrics_3d(self):
        """Test metrics computation with 3D data (should flatten)."""
        actual = np.random.randn(50, 10, 2)
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        metrics = compute_prediction_metrics(
            actual, predicted, feature_names=["f1", "f2"]
        )

        self.assertIn("overall_mae", metrics)
        self.assertIn("f1_mae", metrics)
        self.assertIn("f2_mae", metrics)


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

        metrics = {"mae": 0.5, "rmse": 0.7, "r2": 0.85}
        report.add_metrics(metrics)

        self.assertEqual(len(report.metrics), 3)
        self.assertEqual(report.metrics["mae"], 0.5)

    def test_add_metadata(self):
        """Test adding metadata to report."""
        report = PredictionReportGenerator("test_exp", self.temp_dir)

        metadata = {"model": "LSTM", "epochs": 100, "batch_size": 32}
        report.add_metadata(metadata)

        self.assertEqual(len(report.metadata), 3)
        self.assertEqual(report.metadata["model"], "LSTM")

    def test_generate_html(self):
        """Test HTML generation."""
        report = PredictionReportGenerator("test_exp", self.temp_dir)

        # Add some data
        report.add_metrics({"mae": 0.5, "rmse": 0.7})
        report.add_metadata({"model": "LSTM", "epochs": 100})

        # Generate report
        report_path = report.generate_html()

        # Check file exists
        self.assertTrue(Path(report_path).exists())

        # Check content
        with open(report_path) as f:
            content = f.read()

        self.assertIn("test_exp", content)
        self.assertIn("mae", content.lower())  # Case-insensitive check
        self.assertIn("0.5", content)
        self.assertIn("LSTM", content)
        self.assertIn("100", content)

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
            metadata={"model": "MLP"},
            include_plots=["single_step", "error_analysis"],
        )

        # Check report exists
        self.assertTrue(Path(report_path).exists())

        # Check content
        with open(report_path) as f:
            content = f.read()

        self.assertIn("quick_test", content)
        self.assertIn("MLP", content)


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
        self.assertIn("overall_mae", metrics)

    def test_shapes_2d_single_feature(self):
        """Test with 2D data (samples, 1)."""
        actual = np.random.randn(100, 1)
        predicted = actual + np.random.randn(100, 1) * 0.1

        fig = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNotNone(fig)

        metrics = compute_prediction_metrics(actual, predicted)
        self.assertIn("overall_mae", metrics)

    def test_shapes_2d_multi_feature(self):
        """Test with 2D data (samples, features)."""
        actual = np.random.randn(100, 3)
        predicted = actual + np.random.randn(100, 3) * 0.1

        fig = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNotNone(fig)

        metrics = compute_prediction_metrics(actual, predicted)
        self.assertIn("overall_mae", metrics)
        self.assertIn("feature_0_mae", metrics)

    def test_shapes_3d_horizon_1(self):
        """Test with 3D data (samples, 1, features) - should be treated as
        single-step."""
        actual = np.random.randn(100, 1, 2)
        predicted = actual + np.random.randn(100, 1, 2) * 0.1

        # Single-step should work (will squeeze)
        fig = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNotNone(fig)

        # Multi-step should also work
        fig2 = plot_multi_step_trajectories(
            actual, predicted, num_examples=2, show=False
        )
        self.assertIsNotNone(fig2)

    def test_shapes_3d_multi_horizon(self):
        """Test with 3D data (samples, horizon, features) - multi-step."""
        actual = np.random.randn(50, 10, 2)
        predicted = actual + np.random.randn(50, 10, 2) * 0.1

        # Single-step should return None (wrong shape)
        fig1 = plot_single_step_predictions(actual, predicted, show=False)
        self.assertIsNone(fig1)

        # Multi-step should work
        fig2 = plot_multi_step_trajectories(
            actual, predicted, num_examples=3, show=False
        )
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
        self.assertAlmostEqual(metrics["overall_mae"], 0.0, places=10)
        self.assertAlmostEqual(metrics["overall_rmse"], 0.0, places=10)

        # R² should be 1.0 (perfect)
        self.assertAlmostEqual(metrics["overall_r2"], 1.0, places=5)

    def test_known_metrics(self):
        """Test metrics with known values."""
        actual = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        predicted = np.array([[1.1, 2.1], [2.9, 3.9], [5.1, 6.1]])

        metrics = compute_prediction_metrics(actual, predicted)

        # Check MAE (mean of absolute differences)
        expected_mae = np.mean(np.abs(actual - predicted))
        self.assertAlmostEqual(metrics["overall_mae"], expected_mae, places=10)


class TestAutoregressive(unittest.TestCase):
    """Test autoregressive prediction functions."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        """Clean up temporary directory."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_generate_autoregressive_basic(self):
        """Test basic autoregressive prediction generation."""

        # Create simple test model that returns last timestep + 0.1
        class SimpleModel:
            def predict(self, x, **kwargs):
                # Extract last timestep and add 0.1, reshape to (batch, 1, features)
                last_step = x[:, -1:, :] + 0.1
                return last_step

        model = SimpleModel()

        # Create test data
        input_history = np.array([[[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]])  # (1, 3, 2)
        n_steps = 5

        # Generate predictions
        predictions = generate_autoregressive_predictions(model, input_history, n_steps)

        # Verify shape
        self.assertEqual(predictions.shape, (1, 5, 2))

        # Verify predictions are not all the same (model is actually predicting)
        self.assertGreater(np.std(predictions), 0)

    def test_generate_autoregressive_multivariate(self):
        """Test autoregressive with multiple features."""

        class LinearModel:
            def predict(self, x, **kwargs):
                # Each feature increases differently
                result = x[:, -1:, :].copy()
                result[:, :, 0] += 1.0  # First feature adds 1.0
                result[:, :, 1] += 2.0  # Second feature adds 2.0
                result[:, :, 2] += 3.0  # Third feature adds 3.0
                return result

        model = LinearModel()

        # Create test data with 3 features
        input_history = np.zeros((1, 10, 3))  # (1, 10, 3)
        n_steps = 3

        predictions = generate_autoregressive_predictions(model, input_history, n_steps)

        # Verify shape
        self.assertEqual(predictions.shape, (1, 3, 3))

        # Verify each feature increments correctly
        self.assertAlmostEqual(predictions[0, 0, 0], 1.0, places=5)
        self.assertAlmostEqual(predictions[0, 0, 1], 2.0, places=5)
        self.assertAlmostEqual(predictions[0, 0, 2], 3.0, places=5)

    def test_generate_autoregressive_batched(self):
        """Test autoregressive with multiple samples."""

        class ConstantModel:
            def predict(self, x, **kwargs):
                # Return constant prediction
                return np.ones_like(x[:, -1:, :]) * 5.0

        model = ConstantModel()

        # Create batch of test data
        input_history = np.random.randn(10, 5, 2)  # (10, 5, 2)
        n_steps = 4

        predictions = generate_autoregressive_predictions(model, input_history, n_steps)

        # Verify shape
        self.assertEqual(predictions.shape, (10, 4, 2))

        # Verify all predictions are 5.0
        self.assertTrue(np.allclose(predictions, 5.0))

    def test_plot_autoregressive_basic(self):
        """Test basic autoregressive plotting."""
        # Create test data
        n_samples = 2
        history_len = 20
        horizon = 10
        n_features = 2

        input_history = np.random.randn(n_samples, history_len, n_features)
        ground_truth = np.random.randn(n_samples, horizon, n_features)
        predictions = (
            ground_truth + np.random.randn(n_samples, horizon, n_features) * 0.1
        )

        save_path = self.temp_dir / "autoregressive_basic.png"

        plot_autoregressive_predictions(
            autoregressive_preds=predictions,
            ground_truth=ground_truth,
            input_history=input_history,
            feature_names=["Price", "Volume"],
            n_examples=1,
            save_path=save_path,
        )

        # Verify plot was created
        self.assertTrue(save_path.exists())

    def test_plot_autoregressive_with_timestamps(self):
        """Test autoregressive plotting with timestamps."""
        from datetime import datetime, timedelta

        # Create test data
        n_samples = 1
        history_len = 15
        horizon = 5
        n_features = 3

        input_history = np.random.randn(n_samples, history_len, n_features)
        ground_truth = np.random.randn(n_samples, horizon, n_features)
        predictions = (
            ground_truth + np.random.randn(n_samples, horizon, n_features) * 0.1
        )

        # Create timestamps
        base_time = datetime(2024, 1, 1)
        timestamps = np.array(
            [base_time + timedelta(hours=i) for i in range(history_len + horizon)]
        )
        timestamps = timestamps.reshape(1, -1)

        save_path = self.temp_dir / "autoregressive_timestamps.png"

        plot_autoregressive_predictions(
            autoregressive_preds=predictions,
            ground_truth=ground_truth,
            input_history=input_history,
            feature_names=["Open", "High", "Volume"],
            timestamps=timestamps,
            n_examples=1,
            save_path=save_path,
        )

        # Verify plot was created
        self.assertTrue(save_path.exists())

    def test_plot_autoregressive_2subplot_layout(self):
        """Test autoregressive plotting with 2-subplot layout (volume detected)."""
        # Create test data
        n_samples = 2
        history_len = 25
        horizon = 10
        n_features = 5

        input_history = np.random.randn(n_samples, history_len, n_features)
        ground_truth = np.random.randn(n_samples, horizon, n_features)
        predictions = (
            ground_truth + np.random.randn(n_samples, horizon, n_features) * 0.1
        )

        # Include volume feature (should trigger 2-subplot layout)
        feature_names = ["Open", "High", "Low", "Close", "Volume"]

        save_path = self.temp_dir / "autoregressive_2subplot.png"

        plot_autoregressive_predictions(
            autoregressive_preds=predictions,
            ground_truth=ground_truth,
            input_history=input_history,
            feature_names=feature_names,
            n_examples=1,
            save_path=save_path,
            title="Test 2-Subplot Layout",
        )

        # Verify plot was created
        self.assertTrue(save_path.exists())


class TestDenormalization(unittest.TestCase):
    """Test denormalization function creation - regression test for denormalization
    bugs."""

    def test_multi_granularity_pipeline_denormalization(self):
        """Test that denormalization works with MultiGranularityDataPipeline."""
        from visualization import create_denormalization_function

        # Create mock pipeline with normalization_stats like
        # MultiGranularityDataPipeline
        class MockMultiGranPipeline:
            def __init__(self):
                self.base_granularity = "1m"
                self.normalization_stats = {
                    "1m": {"mean": [100.0, 200.0, 300.0], "std": [10.0, 20.0, 30.0]},
                    "1h": {"mean": [110.0, 210.0, 310.0], "std": [11.0, 21.0, 31.0]},
                }

            def denormalize(self, data, granularity, feature_idx):
                """Mock denormalize method (not used by wrapper)."""
                pass

        pipeline = MockMultiGranPipeline()
        denormalize_fn = create_denormalization_function(pipeline)

        # Test denormalization with normalized data
        normalized_data = np.zeros((10, 3))  # 10 samples, 3 features, all zeros

        denormalized = denormalize_fn(normalized_data)

        # Check that denormalization applied: 0 * std + mean = mean
        expected = np.array([[100.0, 200.0, 300.0]] * 10)
        np.testing.assert_array_almost_equal(denormalized, expected, decimal=4)

    def test_single_granularity_pipeline_denormalization(self):
        """Test that denormalization works with single-granularity pipelines."""
        from visualization import create_denormalization_function

        # Create mock pipeline with normalizer like TimeSeriesDataPipeline
        class MockNormalizer:
            def __init__(self):
                self.mean = np.array([50.0, 100.0])
                self.std = np.array([5.0, 10.0])

        class MockSingleGranPipeline:
            def __init__(self):
                self.normalizer = MockNormalizer()

        pipeline = MockSingleGranPipeline()
        denormalize_fn = create_denormalization_function(pipeline)

        # Test denormalization
        normalized_data = np.ones((5, 2))  # 5 samples, 2 features, all ones

        denormalized = denormalize_fn(normalized_data)

        # Check: 1 * std + mean
        expected = np.array([[55.0, 110.0]] * 5)
        np.testing.assert_array_almost_equal(denormalized, expected, decimal=4)

    def test_denormalization_values_not_normalized(self):
        """REGRESSION TEST: Ensure denormalized values are NOT around zero (real prices,
        not normalized)."""
        from visualization import create_denormalization_function

        # Create mock pipeline with realistic crypto price normalization stats
        class MockPipeline:
            def __init__(self):
                self.base_granularity = "1m"
                self.normalization_stats = {
                    "1m": {
                        "mean": [2500.0, 2510.0, 2520.0],  # Realistic ETH prices
                        "std": [50.0, 55.0, 60.0],
                    }
                }

            def denormalize(self, data, granularity, feature_idx):
                pass

        pipeline = MockPipeline()
        denormalize_fn = create_denormalization_function(pipeline)

        # Simulate normalized predictions (around 0)
        normalized_predictions = np.random.randn(100, 3) * 0.5  # Mean ~0, std ~0.5

        denormalized = denormalize_fn(normalized_predictions)

        # CRITICAL REGRESSION CHECK: Denormalized values should be around the mean
        # (2500), NOT around 0
        self.assertGreater(
            np.mean(denormalized),
            2000,
            "Denormalized values should be real prices (>2000), not normalized values "
            "(~0)",
        )
        self.assertLess(
            np.mean(denormalized),
            3000,
            "Denormalized values should be realistic prices (<3000)",
        )

        # Check that values are NOT normalized (not close to 0)
        self.assertGreater(
            np.min(denormalized),
            100,
            "Minimum denormalized value should be >> 0 (real price)",
        )


class TestPlotUtils(unittest.TestCase):
    """Test plot utility functions."""

    def setUp(self):
        """Set up test fixtures."""
        import matplotlib

        matplotlib.use("Agg")  # Use non-interactive backend
        import matplotlib.pyplot as plt

        self.plt = plt

    def test_detect_volume_feature_found(self):
        """Test volume feature detection when volume exists."""
        feature_names = ["Open", "High", "Low", "Close", "Volume"]
        volume_idx = detect_volume_feature(feature_names)

        self.assertEqual(volume_idx, 4)

    def test_detect_volume_feature_case_insensitive(self):
        """Test volume detection is case-insensitive."""
        test_cases = [
            ["price", "VOLUME"],
            ["price", "volume"],
            ["price", "Volume"],
            ["price", "VoLuMe"],
        ]

        for feature_names in test_cases:
            volume_idx = detect_volume_feature(feature_names)
            self.assertEqual(volume_idx, 1, f"Failed for {feature_names}")

    def test_detect_volume_feature_not_found(self):
        """Test volume detection when volume doesn't exist."""
        feature_names = ["Open", "High", "Low", "Close"]
        volume_idx = detect_volume_feature(feature_names)

        self.assertIsNone(volume_idx)

    def test_create_2subplot_figure_default(self):
        """Test 2-subplot figure creation with defaults."""
        fig, ax_top, ax_bottom = create_2subplot_figure()

        self.assertIsNotNone(fig)
        self.assertIsNotNone(ax_top)
        self.assertIsNotNone(ax_bottom)

        # Verify figure has 2 axes
        self.assertEqual(len(fig.axes), 2)

        self.plt.close(fig)

    def test_create_2subplot_figure_custom_size(self):
        """Test 2-subplot figure with custom size."""
        figsize = (12, 8)
        fig, ax_top, ax_bottom = create_2subplot_figure(figsize=figsize)

        self.assertIsNotNone(fig)

        # Check figure size (converted to inches)
        self.assertEqual(fig.get_figwidth(), 12)
        self.assertEqual(fig.get_figheight(), 8)

        self.plt.close(fig)

    def test_create_2subplot_figure_custom_ratios(self):
        """Test 2-subplot figure with custom height ratios."""
        fig, ax_top, ax_bottom = create_2subplot_figure(height_ratios=[2, 1])

        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.axes), 2)

        self.plt.close(fig)

    def test_generate_feature_colors(self):
        """Test feature color generation."""
        n_features = 5
        colors = generate_feature_colors(n_features)

        # Verify shape
        self.assertEqual(colors.shape, (5, 4))  # 5 colors, RGBA format

        # Verify color values are in [0, 1]
        self.assertTrue(np.all(colors >= 0))
        self.assertTrue(np.all(colors <= 1))

    def test_generate_feature_colors_single(self):
        """Test color generation for single feature."""
        colors = generate_feature_colors(1)

        self.assertEqual(colors.shape, (1, 4))

    def test_create_top_subplot_label_no_volume(self):
        """Test label creation when no volume feature."""
        feature_names = ["Open", "High", "Low"]
        label = create_top_subplot_label(feature_names, volume_idx=None)

        self.assertEqual(label, "Open, High, Low")

    def test_create_top_subplot_label_with_volume(self):
        """Test label creation excludes volume."""
        feature_names = ["Open", "High", "Low", "Volume"]
        label = create_top_subplot_label(feature_names, volume_idx=3)

        # Should exclude volume
        self.assertEqual(label, "Open, High, Low")

    def test_create_top_subplot_label_max_shown(self):
        """Test label truncation with max_shown."""
        feature_names = ["F1", "F2", "F3", "F4", "F5", "F6"]
        label = create_top_subplot_label(feature_names, volume_idx=None, max_shown=3)

        # Should show first 3 and indicate more
        self.assertEqual(label, "F1, F2, F3 (+3 more)")

    def test_create_top_subplot_label_with_volume_and_max(self):
        """Test label with volume excluded and max_shown."""
        feature_names = ["F1", "F2", "F3", "Volume", "F4", "F5"]
        label = create_top_subplot_label(feature_names, volume_idx=3, max_shown=2)

        # Should exclude volume and show only first 2
        self.assertEqual(label, "F1, F2 (+3 more)")

    def test_create_top_subplot_label_empty(self):
        """Test label creation with empty features."""
        label = create_top_subplot_label([], volume_idx=None)

        self.assertEqual(label, "Features")

    def test_create_top_subplot_label_only_volume(self):
        """Test label when only volume exists."""
        feature_names = ["Volume"]
        label = create_top_subplot_label(feature_names, volume_idx=0)

        # All features excluded, should return default
        self.assertEqual(label, "Features")

    def test_format_datetime_axis(self):
        """Test datetime axis formatting."""
        fig, ax = self.plt.subplots()

        # Apply formatting (should not raise errors)
        format_datetime_axis(ax, date_format="%Y-%m-%d")

        self.assertIsNotNone(ax.xaxis.get_major_formatter())

        self.plt.close(fig)

    def test_format_datetime_axis_custom_format(self):
        """Test datetime formatting with custom format string."""
        fig, ax = self.plt.subplots()

        # Apply custom formatting
        format_datetime_axis(ax, date_format="%H:%M:%S")

        self.assertIsNotNone(ax.xaxis.get_major_formatter())

        self.plt.close(fig)


if __name__ == "__main__":
    unittest.main(verbosity=2)
