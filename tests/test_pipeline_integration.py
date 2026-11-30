#!/usr/bin/env python3
"""
Integration test for complete training pipeline.

Tests the full flow: Database → DataPipeline → Model → Training
"""

import logging
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from data_pipeline import TimeSeriesDataPipeline
from database.dbmanager import DBManager, get_available_products
from models import CNN, GRU, LSTM, MHCNN, MLP, RNN, Attention
from tests.test_utils import print_test_summary, start_test_suite, timed_test
from trainer import Trainer


class TestPipelineIntegration(unittest.TestCase):
    """Test complete training pipeline integration."""

    @classmethod
    def setUpClass(cls):
        """Setup - verify database access."""
        cls.logger = logging.getLogger(__name__)

        # Check database connectivity
        try:
            cls.db = DBManager()
            cls.products = get_available_products(cls.db)

            if not cls.products:
                raise RuntimeError("No products found in database")

            # Pick a product with data
            cls.test_product = list(cls.products.keys())[0]
            cls.test_granularity = cls.products[cls.test_product][0]
            cls.test_table = f"{cls.test_product}_{cls.test_granularity}"

            cls.logger.info(f"Using test product: {cls.test_table}")

        except Exception as e:
            raise RuntimeError(
                f"Cannot connect to database: {e}\n"
                f"Make sure timeseriesdb postgres is running"
            ) from e

    @classmethod
    def tearDownClass(cls):
        """Cleanup."""
        if hasattr(cls, "db"):
            cls.db.close_connection()

    def setUp(self):
        """Create temporary directory for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        # Create minimal config for testing
        self.config = Config(
            data=DataConfig(
                product=self.test_table,
                sequence_length=6,  # Small for fast testing
                forecast_horizon=1,
                train_ratio=0.7,
                val_ratio=0.2,
                test_ratio=0.1,
            ),
            model=ModelConfig(
                model_type="MLP",
                hidden_units=[16, 8],  # Small model for fast testing
                dropout=0.0,
            ),
            training=TrainingConfig(
                batch_size=8,
                epochs=2,  # Just 2 epochs for testing
                learning_rate=0.001,
                patience=10,
            ),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
                log_frequency=5,
            ),
        )

    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)

    @timed_test
    def test_data_pipeline_loading(self):
        """Test that data pipeline can load data from database."""
        pipeline = TimeSeriesDataPipeline(self.config)

        # Load data
        train_df, val_df, test_df = pipeline.load_data_from_db()

        # Verify we got data
        self.assertGreater(len(train_df), 0, "Training set is empty")
        self.assertGreater(len(val_df), 0, "Validation set is empty")
        self.assertGreater(len(test_df), 0, "Test set is empty")

        # Verify columns exist
        for col in self.config.data.features:
            self.assertIn(col, train_df.columns, f"Missing column: {col}")

    @timed_test
    def test_data_pipeline_normalization(self):
        """Test data normalization."""
        pipeline = TimeSeriesDataPipeline(self.config)

        # Load data
        train_df, val_df, test_df = pipeline.load_data_from_db()

        # Normalize
        train_norm, val_norm, test_norm = pipeline.normalize_data(
            train_df, val_df, test_df
        )

        # Check shapes
        self.assertEqual(train_norm.shape[1], len(self.config.data.features))

        # Check normalization was applied (train data should have ~0 mean)
        self.assertAlmostEqual(train_norm.mean(), 0.0, delta=0.1)

        # Check normalization stats were saved
        self.assertIsNotNone(pipeline.feature_mean)
        self.assertIsNotNone(pipeline.feature_std)

    @timed_test
    def test_data_pipeline_windowing(self):
        """Test window creation."""
        pipeline = TimeSeriesDataPipeline(self.config)

        # Create dummy data
        import numpy as np

        data = np.random.randn(100, 5)  # 100 timesteps, 5 features
        target_indices = [3]  # Close price index (as list)

        # Create windows
        X, y = pipeline.create_windows(data, target_indices)

        # Check shapes
        expected_num_windows = (
            100
            - self.config.data.sequence_length
            - self.config.data.forecast_horizon
            + 1
        )
        self.assertEqual(X.shape[0], expected_num_windows)
        self.assertEqual(X.shape[1], self.config.data.sequence_length)
        self.assertEqual(X.shape[2], 5)

        self.assertEqual(y.shape[0], expected_num_windows)
        self.assertEqual(y.shape[1], self.config.data.forecast_horizon)
        self.assertEqual(y.shape[2], 1)

    @timed_test
    def test_full_pipeline_build(self):
        """Test building complete datasets from database."""
        pipeline = TimeSeriesDataPipeline(self.config)

        # Build datasets
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Verify they are tf.data.Dataset
        self.assertIsInstance(train_ds, tf.data.Dataset)
        self.assertIsInstance(val_ds, tf.data.Dataset)
        self.assertIsInstance(test_ds, tf.data.Dataset)

        # Verify batch shapes
        for x_batch, y_batch in train_ds.take(1):
            # X: (batch, sequence_length, features)
            self.assertEqual(len(x_batch.shape), 3)
            self.assertEqual(x_batch.shape[1], self.config.data.sequence_length)
            self.assertEqual(x_batch.shape[2], len(self.config.data.features))

            # y: (batch, forecast_horizon, num_outputs)
            self.assertEqual(len(y_batch.shape), 3)
            self.assertEqual(y_batch.shape[1], self.config.data.forecast_horizon)
            self.assertEqual(y_batch.shape[2], self.config.data.get_num_outputs())

    @timed_test
    def test_end_to_end_training(self):
        """Test complete training pipeline end-to-end."""
        # Build pipeline
        pipeline = TimeSeriesDataPipeline(self.config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        # Create model
        model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

        # Create trainer
        trainer = Trainer(model, self.config)

        # Train (just 2 epochs for testing)
        trainer.train(train_ds, val_ds)

        # Verify training happened
        self.assertLess(trainer.best_val_loss, float("inf"))

        # Verify checkpoint was created
        self.assertIsNotNone(trainer.checkpoint_manager.latest_checkpoint)

        # Test inference
        test_loss, test_mae = trainer.validate(test_ds)
        self.assertGreater(test_loss, 0)
        self.assertGreater(test_mae, 0)

    @timed_test
    def test_cnn_end_to_end(self):
        """Test CNN model end-to-end training."""
        config = Config(
            data=DataConfig(
                product=self.test_table,
                sequence_length=24,  # CNN needs longer sequences
                forecast_horizon=1,
            ),
            model=ModelConfig(
                model_type="CNN",
                conv_filters=[16, 32],  # CNN-specific parameter
                hidden_units=[16],
                dropout=0.0,
            ),
            training=TrainingConfig(batch_size=8, epochs=2),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        model = CNN(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))

        test_loss, test_mae = trainer.validate(test_ds)
        self.assertGreater(test_loss, 0)

    @timed_test
    def test_lstm_end_to_end(self):
        """Test LSTM model end-to-end training."""
        config = Config(
            data=DataConfig(
                product=self.test_table,
                sequence_length=12,
                forecast_horizon=1,
            ),
            model=ModelConfig(
                model_type="LSTM",
                lstm_units=[32, 16],  # LSTM-specific parameter
                hidden_units=[16],
                dropout=0.0,
            ),
            training=TrainingConfig(batch_size=8, epochs=2),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        model = LSTM(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))

        test_loss, test_mae = trainer.validate(test_ds)
        self.assertGreater(test_loss, 0)

    @timed_test
    def test_gru_end_to_end(self):
        """Test GRU model end-to-end training."""
        config = Config(
            data=DataConfig(
                product=self.test_table,
                sequence_length=12,
                forecast_horizon=1,
            ),
            model=ModelConfig(
                model_type="GRU",
                lstm_units=[32, 16],  # GRU uses lstm_units parameter
                hidden_units=[16],
                dropout=0.0,
            ),
            training=TrainingConfig(batch_size=8, epochs=2),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        model = GRU(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))

        test_loss, test_mae = trainer.validate(test_ds)
        self.assertGreater(test_loss, 0)

    @timed_test
    def test_attention_end_to_end(self):
        """Test Attention model end-to-end training."""
        config = Config(
            data=DataConfig(
                product=self.test_table,
                sequence_length=24,  # Attention needs longer sequences
                forecast_horizon=1,
            ),
            model=ModelConfig(model_type="Attention", hidden_units=[16], dropout=0.0),
            training=TrainingConfig(batch_size=8, epochs=2),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        pipeline = TimeSeriesDataPipeline(config)
        train_ds, val_ds, test_ds = pipeline.build_datasets()

        model = Attention(config, output_dim=config.data.get_num_outputs())
        trainer = Trainer(model, config)
        trainer.train(train_ds, val_ds)

        self.assertLess(trainer.best_val_loss, float("inf"))

        test_loss, test_mae = trainer.validate(test_ds)
        self.assertGreater(test_loss, 0)

    @timed_test
    def test_all_models_same_data(self):
        """Test all models on the same dataset for comparison."""
        models_to_test = [
            ("MLP", MLP, {"hidden_units": [16]}),
            ("CNN", CNN, {"conv_filters": [16, 32], "hidden_units": [16]}),
            (
                "MHCNN",
                MHCNN,
                {
                    "conv_filters": [16],
                    "kernel_sizes": [3, 4, 5, 6],
                    "hidden_units": [16],
                },
            ),
            ("RNN", RNN, {"lstm_units": [32, 16], "hidden_units": [16]}),
            ("LSTM", LSTM, {"lstm_units": [32, 16], "hidden_units": [16]}),
            ("GRU", GRU, {"lstm_units": [32, 16], "hidden_units": [16]}),
            ("Attention", Attention, {"attention_dim": 32, "hidden_units": [16]}),
        ]

        results = {}

        for model_name, model_class, model_kwargs in models_to_test:
            config = Config(
                data=DataConfig(
                    product=self.test_table,
                    sequence_length=24,
                    forecast_horizon=1,
                ),
                model=ModelConfig(model_type=model_name, **model_kwargs, dropout=0.0),
                training=TrainingConfig(batch_size=8, epochs=2),
                logging=LoggingConfig(
                    log_dir=self.temp_path / f"logs_{model_name}",
                    checkpoint_dir=self.temp_path / f"checkpoints_{model_name}",
                    result_dir=self.temp_path / f"results_{model_name}",
                    tensorboard_dir=self.temp_path / f"tensorboard_{model_name}",
                ),
            )

            pipeline = TimeSeriesDataPipeline(config)
            train_ds, val_ds, test_ds = pipeline.build_datasets()

            model = model_class(config, output_dim=config.data.get_num_outputs())
            trainer = Trainer(model, config)
            trainer.train(train_ds, val_ds)

            test_loss, test_mae = trainer.validate(test_ds)
            results[model_name] = {
                "test_loss": test_loss,
                "test_mae": test_mae,
                "best_val_loss": trainer.best_val_loss,
            }

        # Verify all models trained successfully
        for model_name, metrics in results.items():
            self.assertGreater(metrics["test_loss"], 0, f"{model_name} failed to train")
            self.assertLess(
                metrics["best_val_loss"],
                float("inf"),
                f"{model_name} did not update val loss",
            )

        print("\n" + "=" * 70)
        print("Model Comparison Results (2 epochs)")
        print("=" * 70)
        for model_name, metrics in results.items():
            print(
                f"{model_name:12s} - Val Loss: {metrics['best_val_loss']:.4f}, "
                f"Test Loss: {metrics['test_loss']:.4f}, Test MAE: "
                f"{metrics['test_mae']:.4f}"
            )
        print("=" * 70)


if __name__ == "__main__":
    print("=" * 70)
    print("Pipeline Integration Tests")
    print("=" * 70)
    print("\nPrerequisites:")
    print("  1. timeseriesdb PostgreSQL running")
    print("  2. Database has cryptocurrency data")
    print("\n" + "=" * 70 + "\n")

    logging.basicConfig(level=logging.INFO)
    start_test_suite()
    unittest.main(verbosity=2, exit=False)
    print_test_summary()
