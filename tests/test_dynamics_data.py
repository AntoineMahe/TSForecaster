#!/usr/bin/env python3
"""
Test that Forcast works with dynamic systems data (non-financial).

Verifies compatibility with the original Deep-Model-Identification-Toolbox
use case: velocity/position data + control commands.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import h5py  # noqa: E402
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


class TestDynamicSystemsData(unittest.TestCase):
    """Test that Forcast handles dynamic systems data (velocities, commands)."""

    def setUp(self):
        """Create temporary directory with test data."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)
        tf.keras.backend.clear_session()

    def test_7d_velocity_system_csv(self):
        """Test 7D velocity system (3 linear + 4 rotational) from CSV."""

        # Create 7D velocity data: [vel_x, vel_y, vel_z, vel_roll, vel_pitch, vel_yaw,
        # vel_w]
        # + 7 commands: [cmd_x, cmd_y, cmd_z, cmd_roll, cmd_pitch, cmd_yaw, cmd_w]
        num_timesteps = 1000
        timestamps = pd.date_range("2024-01-01", periods=num_timesteps, freq="0.1s")

        # Simulate drone dynamics (sinusoidal velocities + commands)
        t = np.arange(num_timesteps) * 0.1
        data = pd.DataFrame(
            {
                "time": timestamps,
                # Linear velocities (m/s)
                "vel_x": np.sin(0.5 * t) * 2.0 + np.random.randn(num_timesteps) * 0.1,
                "vel_y": np.cos(0.5 * t) * 1.5 + np.random.randn(num_timesteps) * 0.1,
                "vel_z": np.sin(0.3 * t) * 0.5 + np.random.randn(num_timesteps) * 0.05,
                # Rotational velocities (rad/s)
                "vel_roll": np.sin(0.4 * t) * 0.3
                + np.random.randn(num_timesteps) * 0.02,
                "vel_pitch": np.cos(0.4 * t) * 0.3
                + np.random.randn(num_timesteps) * 0.02,
                "vel_yaw": np.sin(0.2 * t) * 0.5
                + np.random.randn(num_timesteps) * 0.03,
                "vel_w": np.cos(0.6 * t) * 0.2 + np.random.randn(num_timesteps) * 0.01,
                # Control commands (proportional to velocities)
                "cmd_x": np.sin(0.5 * t) * 0.5,
                "cmd_y": np.cos(0.5 * t) * 0.4,
                "cmd_z": np.sin(0.3 * t) * 0.2,
                "cmd_roll": np.sin(0.4 * t) * 0.1,
                "cmd_pitch": np.cos(0.4 * t) * 0.1,
                "cmd_yaw": np.sin(0.2 * t) * 0.15,
                "cmd_w": np.cos(0.6 * t) * 0.08,
            }
        )

        # Save to CSV
        csv_file = self.temp_path / "drone_dynamics.csv"
        data.to_csv(csv_file, index=False)

        # Create config for dynamics data
        config = Config(
            data=DataConfig(
                source_type="csv",
                data_dir=str(self.temp_path),
                product="drone_dynamics",
                # Use all velocity + command features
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
                target_column="vel_x",  # Predict x-velocity
                sequence_length=20,  # 2 seconds of history
                forecast_horizon=5,  # 0.5 seconds ahead
            ),
            model=ModelConfig(
                model_type="LSTM", lstm_units=[32, 16], hidden_units=[16], dropout=0.0
            ),
            training=TrainingConfig(
                batch_size=16,
                epochs=5,  # Just a few epochs for testing
                learning_rate=0.001,
            ),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        # Build pipeline and datasets
        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Verify data shape
        for x_batch, y_batch in train_ds.take(1):
            # X: (batch, sequence_length=20, features=14)
            self.assertEqual(x_batch.shape[1], 20)
            self.assertEqual(x_batch.shape[2], 14)  # 7 velocities + 7 commands
            # Y: (batch, forecast_horizon=5, 1)
            self.assertEqual(y_batch.shape[1], 5)
            self.assertEqual(y_batch.shape[2], 1)

        # Train model briefly
        model = LSTM(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        # Verify training completed
        self.assertLess(trainer.best_val_loss, float("inf"))

        print(
            "✅ 7D velocity system test passed (val_loss: "
            f"{float(trainer.best_val_loss.numpy()):.6f})"
        )

    def test_robot_manipulator_hdf5(self):
        """Test robot manipulator data from HDF5 (6 joints with pos/vel/torque)."""

        # Create 6-DOF robot data: 18 features (6 joints × 3 measurements)
        num_timesteps = 1000
        num_features = 18  # 6 joints × (position, velocity, torque)

        t = np.arange(num_timesteps) * 0.01
        data = np.zeros((num_timesteps, num_features))

        # Generate sinusoidal trajectories for each joint
        for joint_idx in range(6):
            freq = 0.5 + joint_idx * 0.1  # Different frequency per joint
            # Position
            data[:, joint_idx * 3] = (
                np.sin(freq * t) + np.random.randn(num_timesteps) * 0.05
            )
            # Velocity (derivative of position)
            data[:, joint_idx * 3 + 1] = (
                freq * np.cos(freq * t) + np.random.randn(num_timesteps) * 0.1
            )
            # Torque (proportional to position)
            data[:, joint_idx * 3 + 2] = (
                0.5 * np.sin(freq * t) + np.random.randn(num_timesteps) * 0.02
            )

        # Save to HDF5 (Deep-Model-Identification-Toolbox format)
        h5_file = self.temp_path / "robot_arm.h5"
        with h5py.File(h5_file, "w") as f:
            f.create_dataset("train_X", data=data, dtype="float32")

        # Create config
        # Note: HDF5DataSource now uses generic feature names (domain-agnostic)
        # For 18 columns: ['feature_0', 'feature_1', ..., 'feature_17']
        expected_features = [f"feature_{i}" for i in range(18)]

        config = Config(
            data=DataConfig(
                source_type="hdf5",
                data_dir=str(self.temp_path),
                product="robot_arm",
                use_pandas=False,
                # Use auto-generated generic feature names
                features=expected_features,
                target_column="feature_0",  # Predict first column (joint 1 position)
                sequence_length=30,  # 0.3 seconds of history
                forecast_horizon=10,  # 0.1 seconds ahead
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[64, 32], dropout=0.0),
            training=TrainingConfig(batch_size=16, epochs=5),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        # Build pipeline
        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Verify data shape
        for x_batch, y_batch in train_ds.take(1):
            # X: (batch, sequence_length=30, features=18)
            self.assertEqual(x_batch.shape[1], 30)
            self.assertEqual(x_batch.shape[2], 18)
            # Y: (batch, forecast_horizon=10, 1)
            self.assertEqual(y_batch.shape[1], 10)
            self.assertEqual(y_batch.shape[2], 1)

        # Train model
        model = MLP(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))

        print(
            "✅ Robot manipulator test passed (val_loss: "
            f"{float(trainer.best_val_loss.numpy()):.6f})"
        )

    def test_custom_feature_names(self):
        """Test that custom feature names work correctly."""

        # Create data with meaningful column names
        num_timesteps = 500
        timestamps = pd.date_range("2024-01-01", periods=num_timesteps, freq="1s")

        data = pd.DataFrame(
            {
                "time": timestamps,
                "position_x": np.random.randn(num_timesteps) * 10,
                "position_y": np.random.randn(num_timesteps) * 10,
                "velocity_x": np.random.randn(num_timesteps) * 2,
                "velocity_y": np.random.randn(num_timesteps) * 2,
                "acceleration_x": np.random.randn(num_timesteps) * 0.5,
                "acceleration_y": np.random.randn(num_timesteps) * 0.5,
            }
        )

        csv_file = self.temp_path / "custom_system.csv"
        data.to_csv(csv_file, index=False)

        # Config with custom feature names
        config = Config(
            data=DataConfig(
                source_type="csv",
                data_dir=str(self.temp_path),
                product="custom_system",
                features=[
                    "position_x",
                    "position_y",
                    "velocity_x",
                    "velocity_y",
                    "acceleration_x",
                    "acceleration_y",
                ],
                target_column="position_x",
                sequence_length=10,
                forecast_horizon=1,
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[32, 16], dropout=0.0),
            training=TrainingConfig(batch_size=8, epochs=3),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        # Build and train
        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Verify feature count
        for x_batch, _ in train_ds.take(1):
            self.assertEqual(x_batch.shape[2], 6)  # 6 custom features

        model = MLP(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))

        print("✅ Custom feature names test passed")


if __name__ == "__main__":
    print("=" * 70)
    print("Dynamic Systems Data Compatibility Tests")
    print("=" * 70)
    print("\nThese tests verify that Forcast works with non-financial data:")
    print("  - 7D velocity systems (drones, vehicles)")
    print("  - Robot manipulators (joint states)")
    print("  - Custom feature names")
    print("\n" + "=" * 70 + "\n")

    unittest.main(verbosity=2)
