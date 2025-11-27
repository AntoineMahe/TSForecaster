#!/usr/bin/env python3
"""
Unit tests for configuration system.
"""

import unittest
import sys
from pathlib import Path
import tempfile
import shutil

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import DataConfig, ModelConfig, TrainingConfig, LoggingConfig, Config


class TestDataConfig(unittest.TestCase):
    """Test DataConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = DataConfig(product='btc_eur_5m')

        self.assertEqual(config.product, 'btc_eur_5m')
        self.assertEqual(config.sequence_length, 12)
        self.assertEqual(config.forecast_horizon, 1)
        self.assertEqual(config.train_ratio, 0.7)
        self.assertEqual(config.val_ratio, 0.2)
        self.assertEqual(config.test_ratio, 0.1)
        # Default is None (predicts all features in multivariate mode)
        self.assertIsNone(config.target_column)
        self.assertIsNone(config.target_columns)
        # Default behavior: predict all 5 features
        self.assertEqual(config.get_num_outputs(), 5)
        self.assertEqual(config.get_target_indices(), [0, 1, 2, 3, 4])

    def test_custom_values(self):
        """Test custom configuration values."""
        config = DataConfig(
            product='eth_eur_1h',
            sequence_length=24,
            forecast_horizon=6,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2
        )

        self.assertEqual(config.product, 'eth_eur_1h')
        self.assertEqual(config.sequence_length, 24)
        self.assertEqual(config.forecast_horizon, 6)


class TestModelConfig(unittest.TestCase):
    """Test ModelConfig dataclass."""

    def test_default_values(self):
        """Test default model configuration."""
        config = ModelConfig(model_type='MLP')

        self.assertEqual(config.model_type, 'MLP')
        self.assertEqual(config.hidden_units, [64, 32])
        self.assertEqual(config.dropout, 0.1)
        self.assertEqual(config.activation, 'relu')

    def test_custom_hidden_units(self):
        """Test custom hidden units."""
        config = ModelConfig(
            model_type='LSTM',
            hidden_units=[128, 64, 32],
            dropout=0.2
        )

        self.assertEqual(config.hidden_units, [128, 64, 32])
        self.assertEqual(config.dropout, 0.2)


class TestTrainingConfig(unittest.TestCase):
    """Test TrainingConfig dataclass."""

    def test_default_uniform_training(self):
        """Test default uniform training configuration."""
        config = TrainingConfig()

        self.assertEqual(config.batch_size, 32)
        self.assertEqual(config.epochs, 100)
        self.assertEqual(config.learning_rate, 0.001)
        self.assertEqual(config.optimizer, 'adam')
        self.assertEqual(config.loss, 'mse')
        self.assertEqual(config.training_scheme, 'uniform')

    def test_per_parameters(self):
        """Test PER-specific parameters."""
        config = TrainingConfig(
            training_scheme='per',
            per_alpha=0.6,
            per_beta=0.4,
            per_refresh_rate=100
        )

        self.assertEqual(config.training_scheme, 'per')
        self.assertEqual(config.per_alpha, 0.6)
        self.assertEqual(config.per_beta, 0.4)
        self.assertEqual(config.per_refresh_rate, 100)

    def test_grad_parameters(self):
        """Test GRAD-specific parameters."""
        config = TrainingConfig(
            training_scheme='grad',
            superbatch_size=1000
        )

        self.assertEqual(config.training_scheme, 'grad')
        self.assertEqual(config.superbatch_size, 1000)


class TestConfig(unittest.TestCase):
    """Test complete Config with validation."""

    def setUp(self):
        """Create temporary directory for tests."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)

    def test_valid_config(self):
        """Test creating a valid configuration."""
        config = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='MLP'),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

        self.assertIsNotNone(config.experiment_name)
        self.assertEqual(config.seed, 42)

    def test_directory_creation(self):
        """Test that directories are created automatically."""
        config = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='MLP'),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

        # Check that directories were created
        self.assertTrue((self.temp_path / 'logs').exists())
        self.assertTrue((self.temp_path / 'checkpoints').exists())
        self.assertTrue((self.temp_path / 'results').exists())
        self.assertTrue((self.temp_path / 'tensorboard').exists())

    def test_data_ratio_validation(self):
        """Test that invalid data split ratios are caught."""
        with self.assertRaises(ValueError) as context:
            Config(
                data=DataConfig(
                    product='btc_eur_5m',
                    train_ratio=0.6,
                    val_ratio=0.2,
                    test_ratio=0.3  # Sum > 1.0
                ),
                model=ModelConfig(model_type='MLP'),
                training=TrainingConfig(),
                logging=LoggingConfig(
                    log_dir=self.temp_path / 'logs',
                    checkpoint_dir=self.temp_path / 'checkpoints',
                    result_dir=self.temp_path / 'results',
                    tensorboard_dir=self.temp_path / 'tensorboard'
                )
            )

        self.assertIn("must sum to 1.0", str(context.exception))

    def test_per_validation_missing_params(self):
        """Test that PER training requires all parameters."""
        with self.assertRaises(ValueError) as context:
            Config(
                data=DataConfig(product='btc_eur_5m'),
                model=ModelConfig(model_type='MLP'),
                training=TrainingConfig(
                    training_scheme='per',
                    per_alpha=0.6
                    # Missing per_beta and per_refresh_rate
                ),
                logging=LoggingConfig(
                    log_dir=self.temp_path / 'logs',
                    checkpoint_dir=self.temp_path / 'checkpoints',
                    result_dir=self.temp_path / 'results',
                    tensorboard_dir=self.temp_path / 'tensorboard'
                )
            )

        self.assertIn("PER training scheme requires", str(context.exception))

    def test_grad_validation_missing_params(self):
        """Test that GRAD training requires superbatch_size."""
        with self.assertRaises(ValueError) as context:
            Config(
                data=DataConfig(product='btc_eur_5m'),
                model=ModelConfig(model_type='MLP'),
                training=TrainingConfig(training_scheme='grad'),
                logging=LoggingConfig(
                    log_dir=self.temp_path / 'logs',
                    checkpoint_dir=self.temp_path / 'checkpoints',
                    result_dir=self.temp_path / 'results',
                    tensorboard_dir=self.temp_path / 'tensorboard'
                )
            )

        self.assertIn("superbatch_size", str(context.exception))

    def test_coteaching_validation(self):
        """Test that co-teaching requires tau and k_iter."""
        with self.assertRaises(ValueError) as context:
            Config(
                data=DataConfig(product='btc_eur_5m'),
                model=ModelConfig(model_type='MLP'),
                training=TrainingConfig(training_scheme='coteaching'),
                logging=LoggingConfig(
                    log_dir=self.temp_path / 'logs',
                    checkpoint_dir=self.temp_path / 'checkpoints',
                    result_dir=self.temp_path / 'results',
                    tensorboard_dir=self.temp_path / 'tensorboard'
                )
            )

        self.assertIn("tau and k_iter", str(context.exception))

    def test_unknown_training_scheme(self):
        """Test that unknown training schemes are rejected."""
        with self.assertRaises(ValueError) as context:
            Config(
                data=DataConfig(product='btc_eur_5m'),
                model=ModelConfig(model_type='MLP'),
                training=TrainingConfig(training_scheme='invalid_scheme'),
                logging=LoggingConfig(
                    log_dir=self.temp_path / 'logs',
                    checkpoint_dir=self.temp_path / 'checkpoints',
                    result_dir=self.temp_path / 'results',
                    tensorboard_dir=self.temp_path / 'tensorboard'
                )
            )

        self.assertIn("Unknown training scheme", str(context.exception))


if __name__ == '__main__':
    print("=" * 70)
    print("Configuration Unit Tests")
    print("=" * 70)
    unittest.main(verbosity=2)
