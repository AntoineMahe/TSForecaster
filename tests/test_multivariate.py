#!/usr/bin/env python3
"""
Test multivariate prediction capability.

Verifies that the system can:
1. Predict single output (backward compatible)
2. Predict multiple selected outputs
3. Predict all outputs (default behavior)
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from data_pipeline import TimeSeriesDataPipeline  # noqa: E402
from models import LSTM, MLP  # noqa: E402
from trainer import Trainer  # noqa: E402


class TestMultivariatePrediction(unittest.TestCase):
    """Test multivariate prediction functionality."""

    def setUp(self):
        """Create temporary directory with test data."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        # Create sample data with 5 features
        num_timesteps = 500
        timestamps = pd.date_range("2024-01-01", periods=num_timesteps, freq="5min")

        data = pd.DataFrame(
            {
                "time": timestamps,
                "feature_0": np.sin(np.linspace(0, 10, num_timesteps))
                + np.random.randn(num_timesteps) * 0.1,
                "feature_1": np.cos(np.linspace(0, 10, num_timesteps))
                + np.random.randn(num_timesteps) * 0.1,
                "feature_2": np.sin(np.linspace(0, 15, num_timesteps))
                + np.random.randn(num_timesteps) * 0.1,
                "feature_3": np.cos(np.linspace(0, 15, num_timesteps))
                + np.random.randn(num_timesteps) * 0.1,
                "feature_4": np.sin(np.linspace(0, 20, num_timesteps))
                + np.random.randn(num_timesteps) * 0.1,
            }
        )

        csv_file = self.temp_path / "test_data.csv"
        data.to_csv(csv_file, index=False)

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)
        tf.keras.backend.clear_session()

    def test_single_output_backward_compatible(self):
        """Test single output using target_column (backward compatibility)."""
        config = Config(
            data=DataConfig(
                source_type="csv",
                data_dir=str(self.temp_path),
                product="test_data",
                features=[
                    "feature_0",
                    "feature_1",
                    "feature_2",
                    "feature_3",
                    "feature_4",
                ],
                target_column="feature_2",  # Old-style single target
                sequence_length=10,
                forecast_horizon=1,
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[32, 16], dropout=0.0),
            training=TrainingConfig(batch_size=16, epochs=3),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        # Verify target configuration
        self.assertEqual(config.data.get_num_outputs(), 1)
        self.assertEqual(config.data.get_target_indices(), [2])

        # Build pipeline
        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Verify data shapes
        for x_batch, y_batch in train_ds.take(1):
            self.assertEqual(x_batch.shape[1], 10)  # sequence_length
            self.assertEqual(x_batch.shape[2], 5)  # all features as input
            self.assertEqual(y_batch.shape[1], 1)  # forecast_horizon
            self.assertEqual(y_batch.shape[2], 1)  # single output

        # Train model
        model = MLP(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))
        print(
            "✅ Single output (backward compatible): "
            f"val_loss={float(trainer.best_val_loss.numpy()):.6f}"
        )

    def test_multiple_selected_outputs(self):
        """Test predicting multiple selected outputs using target_columns."""
        config = Config(
            data=DataConfig(
                source_type="csv",
                data_dir=str(self.temp_path),
                product="test_data",
                features=[
                    "feature_0",
                    "feature_1",
                    "feature_2",
                    "feature_3",
                    "feature_4",
                ],
                target_columns=[
                    "feature_1",
                    "feature_3",
                ],  # Predict 2 specific features
                sequence_length=10,
                forecast_horizon=1,
            ),
            model=ModelConfig(
                model_type="LSTM", lstm_units=[32, 16], hidden_units=[16], dropout=0.0
            ),
            training=TrainingConfig(batch_size=16, epochs=3),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs_multi",
                checkpoint_dir=self.temp_path / "checkpoints_multi",
                result_dir=self.temp_path / "results_multi",
                tensorboard_dir=self.temp_path / "tensorboard_multi",
            ),
        )

        # Verify target configuration
        self.assertEqual(config.data.get_num_outputs(), 2)
        self.assertEqual(config.data.get_target_indices(), [1, 3])

        # Build pipeline
        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Verify data shapes
        for x_batch, y_batch in train_ds.take(1):
            self.assertEqual(x_batch.shape[1], 10)  # sequence_length
            self.assertEqual(x_batch.shape[2], 5)  # all features as input
            self.assertEqual(y_batch.shape[1], 1)  # forecast_horizon
            self.assertEqual(y_batch.shape[2], 2)  # two outputs

        # Train model
        model = LSTM(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))
        print(
            "✅ Multiple outputs (2/5): "
            f"val_loss={float(trainer.best_val_loss.numpy()):.6f}"
        )

    def test_all_outputs_default(self):
        """Test predicting ALL outputs (default behavior when target_columns=None)."""
        config = Config(
            data=DataConfig(
                source_type="csv",
                data_dir=str(self.temp_path),
                product="test_data",
                features=[
                    "feature_0",
                    "feature_1",
                    "feature_2",
                    "feature_3",
                    "feature_4",
                ],
                target_columns=None,  # Predict ALL features (default)
                target_column=None,  # No old-style target
                sequence_length=10,
                forecast_horizon=1,
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[64, 32], dropout=0.0),
            training=TrainingConfig(batch_size=16, epochs=3),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs_all",
                checkpoint_dir=self.temp_path / "checkpoints_all",
                result_dir=self.temp_path / "results_all",
                tensorboard_dir=self.temp_path / "tensorboard_all",
            ),
        )

        # Verify target configuration - should predict all 5 features
        self.assertEqual(config.data.get_num_outputs(), 5)
        self.assertEqual(config.data.get_target_indices(), [0, 1, 2, 3, 4])

        # Build pipeline
        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Verify data shapes
        for x_batch, y_batch in train_ds.take(1):
            self.assertEqual(x_batch.shape[1], 10)  # sequence_length
            self.assertEqual(x_batch.shape[2], 5)  # all features as input
            self.assertEqual(y_batch.shape[1], 1)  # forecast_horizon
            self.assertEqual(y_batch.shape[2], 5)  # all 5 features as output

        # Train model
        model = MLP(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))
        print(
            "✅ All outputs (default, 5/5): "
            f"val_loss={float(trainer.best_val_loss.numpy()):.6f}"
        )

    def test_drone_dynamics_example(self):
        """Test example from design doc: 7D velocity + 7D commands."""
        num_timesteps = 500
        timestamps = pd.date_range("2024-01-01", periods=num_timesteps, freq="0.1s")

        t = np.arange(num_timesteps) * 0.1
        data = pd.DataFrame(
            {
                "time": timestamps,
                # Velocities (7D)
                "vel_x": np.sin(0.5 * t) + np.random.randn(num_timesteps) * 0.1,
                "vel_y": np.cos(0.5 * t) + np.random.randn(num_timesteps) * 0.1,
                "vel_z": np.sin(0.3 * t) + np.random.randn(num_timesteps) * 0.05,
                "vel_roll": np.sin(0.4 * t) + np.random.randn(num_timesteps) * 0.02,
                "vel_pitch": np.cos(0.4 * t) + np.random.randn(num_timesteps) * 0.02,
                "vel_yaw": np.sin(0.2 * t) + np.random.randn(num_timesteps) * 0.03,
                "vel_w": np.cos(0.6 * t) + np.random.randn(num_timesteps) * 0.01,
                # Commands (7D)
                "cmd_x": np.sin(0.5 * t) * 0.5,
                "cmd_y": np.cos(0.5 * t) * 0.4,
                "cmd_z": np.sin(0.3 * t) * 0.2,
                "cmd_roll": np.sin(0.4 * t) * 0.1,
                "cmd_pitch": np.cos(0.4 * t) * 0.1,
                "cmd_yaw": np.sin(0.2 * t) * 0.15,
                "cmd_w": np.cos(0.6 * t) * 0.08,
            }
        )

        csv_file = self.temp_path / "drone_dynamics.csv"
        data.to_csv(csv_file, index=False)

        # Use case: Predict only velocities (7 outputs) from all 14 inputs
        config = Config(
            data=DataConfig(
                source_type="csv",
                data_dir=str(self.temp_path),
                product="drone_dynamics",
                features=[
                    "vel_x",
                    "vel_y",
                    "vel_z",
                    "vel_roll",
                    "vel_pitch",
                    "vel_yaw",
                    "vel_w",
                    "cmd_x",
                    "cmd_y",
                    "cmd_z",
                    "cmd_roll",
                    "cmd_pitch",
                    "cmd_yaw",
                    "cmd_w",
                ],
                target_columns=[  # Predict only velocities
                    "vel_x",
                    "vel_y",
                    "vel_z",
                    "vel_roll",
                    "vel_pitch",
                    "vel_yaw",
                    "vel_w",
                ],
                sequence_length=20,
                forecast_horizon=5,
            ),
            model=ModelConfig(
                model_type="LSTM", lstm_units=[32, 16], hidden_units=[16], dropout=0.0
            ),
            training=TrainingConfig(batch_size=16, epochs=3),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs_drone",
                checkpoint_dir=self.temp_path / "checkpoints_drone",
                result_dir=self.temp_path / "results_drone",
                tensorboard_dir=self.temp_path / "tensorboard_drone",
            ),
        )

        # Verify target configuration
        self.assertEqual(config.data.get_num_outputs(), 7)
        self.assertEqual(config.data.get_target_indices(), [0, 1, 2, 3, 4, 5, 6])

        # Build pipeline
        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Verify data shapes
        for x_batch, y_batch in train_ds.take(1):
            self.assertEqual(x_batch.shape[1], 20)  # sequence_length
            self.assertEqual(x_batch.shape[2], 14)  # all features (7 vel + 7 cmd)
            self.assertEqual(y_batch.shape[1], 5)  # forecast_horizon
            self.assertEqual(y_batch.shape[2], 7)  # 7 velocity outputs

        # Train model
        model = LSTM(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))
        print(
            "✅ Drone dynamics (7/14 outputs): "
            f"val_loss={float(trainer.best_val_loss.numpy()):.6f}"
        )


if __name__ == "__main__":
    print("=" * 70)
    print("Multivariate Prediction Tests")
    print("=" * 70)
    print("\nVerifying:")
    print("  1. Single output (backward compatible with target_column)")
    print("  2. Multiple selected outputs (target_columns=['f1', 'f3'])")
    print("  3. All outputs (target_columns=None - DEFAULT)")
    print("  4. Drone dynamics example (7 velocities from 14 inputs)")
    print("\n" + "=" * 70 + "\n")

    unittest.main(verbosity=2)
