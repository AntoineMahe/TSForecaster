#!/usr/bin/env python3
"""
Unit tests for InferenceEngine.

Tests model loading, prediction, and sequence prediction functionality.
"""

import unittest
import sys
import tempfile
import shutil
import numpy as np
import tensorflow as tf
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference_engine import InferenceEngine
from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from models import MLP, LSTM, CNN
from trainer import Trainer


class TestInferenceEngine(unittest.TestCase):
    """Test InferenceEngine class."""

    @classmethod
    def setUpClass(cls):
        """Create a temporary trained model for testing."""
        cls.temp_dir = tempfile.mkdtemp()
        cls.checkpoint_dir = Path(cls.temp_dir) / 'checkpoints'
        cls.checkpoint_dir.mkdir(parents=True)

        # Create simple config
        cls.config = Config(
            data=DataConfig(
                product='test',
                source_type='synthetic',
                sequence_length=10,
                forecast_horizon=1,
                features=['f1', 'f2', 'f3'],
            ),
            model=ModelConfig(
                model_type='MLP',
                hidden_units=[32, 16],
                dropout=0.1,
                activation='relu'
            ),
            training=TrainingConfig(epochs=1, batch_size=16),
            logging=LoggingConfig(
                checkpoint_dir=cls.checkpoint_dir / 'test_model'
            ),
            experiment_name='test_model'
        )

        # Create and train a simple model
        model = MLP(cls.config, output_dim=3)

        # Create dummy data
        X = np.random.randn(100, 10, 3).astype(np.float32)
        y = np.random.randn(100, 1, 3).astype(np.float32)

        train_dataset = tf.data.Dataset.from_tensor_slices((X[:80], y[:80])).batch(16)
        val_dataset = tf.data.Dataset.from_tensor_slices((X[80:], y[80:])).batch(16)

        # Train model
        trainer = Trainer(model, cls.config)
        trainer.train(train_dataset, val_dataset)

        cls.checkpoint_path = cls.checkpoint_dir / 'test_model' / 'test_model'
        cls.normalization_params = {
            'mean': np.array([0.0, 0.0, 0.0]),
            'std': np.array([1.0, 1.0, 1.0])
        }

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary directory."""
        shutil.rmtree(cls.temp_dir)

    def test_load_model(self):
        """Test that model loads successfully."""
        engine = InferenceEngine(
            checkpoint_path=self.checkpoint_path,
            config=self.config,
            normalization_params=self.normalization_params
        )

        self.assertIsNotNone(engine.model)
        self.assertIsNotNone(engine.checkpoint)
        self.assertEqual(engine.config.model.model_type, 'MLP')

    def test_single_prediction(self):
        """Test single-step prediction."""
        engine = InferenceEngine(
            checkpoint_path=self.checkpoint_path,
            config=self.config,
            normalization_params=self.normalization_params
        )

        # Create test input (sequence_length, num_features)
        test_input = np.random.randn(10, 3).astype(np.float32)

        # Make prediction
        prediction = engine.predict(test_input, denormalize=False)

        # Check output shape
        self.assertEqual(prediction.shape, (1, 3))
        self.assertTrue(np.isfinite(prediction).all())

    def test_batch_prediction(self):
        """Test batch prediction."""
        engine = InferenceEngine(
            checkpoint_path=self.checkpoint_path,
            config=self.config,
            normalization_params=self.normalization_params
        )

        # Create batch input (batch_size, sequence_length, num_features)
        batch_input = np.random.randn(5, 10, 3).astype(np.float32)

        # Make prediction
        predictions = engine.predict(batch_input, denormalize=False)

        # Check output shape
        self.assertEqual(predictions.shape, (5, 1, 3))
        self.assertTrue(np.isfinite(predictions).all())

    def test_sequence_prediction(self):
        """Test multi-step autoregressive prediction."""
        engine = InferenceEngine(
            checkpoint_path=self.checkpoint_path,
            config=self.config,
            normalization_params=self.normalization_params
        )

        # Create initial sequence
        initial_input = np.random.randn(10, 3).astype(np.float32)

        # Predict 5 steps ahead
        predictions = engine.predict_sequence(
            initial_input=initial_input,
            num_steps=5,
            denormalize=False
        )

        # Check output shape (should be num_steps x output_dim)
        self.assertEqual(predictions.shape, (5, 3))
        self.assertTrue(np.isfinite(predictions).all())

    def test_denormalization(self):
        """Test that denormalization works correctly."""
        # Create engine with specific normalization params
        mean = np.array([1.0, 2.0, 3.0])
        std = np.array([0.5, 1.0, 1.5])

        normalization_params = {
            'mean': mean,
            'std': std
        }

        engine = InferenceEngine(
            checkpoint_path=self.checkpoint_path,
            config=self.config,
            normalization_params=normalization_params
        )

        test_input = np.random.randn(10, 3).astype(np.float32)

        # Get predictions with and without denormalization
        pred_normalized = engine.predict(test_input, denormalize=False)
        pred_denormalized = engine.predict(test_input, denormalize=True)

        # Denormalized should be different from normalized
        self.assertFalse(np.allclose(pred_normalized, pred_denormalized))

        # Manual denormalization should match
        manual_denorm = pred_normalized * std + mean
        self.assertTrue(np.allclose(pred_denormalized, manual_denorm, atol=1e-5))

    def test_invalid_input_shape(self):
        """Test that invalid input shapes raise errors."""
        engine = InferenceEngine(
            checkpoint_path=self.checkpoint_path,
            config=self.config,
            normalization_params=self.normalization_params
        )

        # Wrong sequence length
        wrong_length = np.random.randn(5, 3).astype(np.float32)
        with self.assertRaises(ValueError):
            engine.predict(wrong_length)

        # Wrong number of features
        wrong_features = np.random.randn(10, 5).astype(np.float32)
        with self.assertRaises(ValueError):
            engine.predict(wrong_features)

    def test_invalid_checkpoint_path(self):
        """Test that invalid checkpoint path raises error."""
        with self.assertRaises(ValueError):
            InferenceEngine(
                checkpoint_path=Path('/nonexistent/path'),
                config=self.config,
                normalization_params=self.normalization_params
            )

    def test_sequence_prediction_length(self):
        """Test different sequence prediction lengths."""
        engine = InferenceEngine(
            checkpoint_path=self.checkpoint_path,
            config=self.config,
            normalization_params=self.normalization_params
        )

        initial_input = np.random.randn(10, 3).astype(np.float32)

        for num_steps in [1, 3, 10]:
            predictions = engine.predict_sequence(
                initial_input=initial_input,
                num_steps=num_steps,
                denormalize=False
            )
            self.assertEqual(predictions.shape[0], num_steps)
            self.assertEqual(predictions.shape[1], 3)  # output_dim


class TestInferenceEngineDifferentModels(unittest.TestCase):
    """Test InferenceEngine with different model types."""

    def setUp(self):
        """Create temporary directory for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.checkpoint_dir = Path(self.temp_dir) / 'checkpoints'
        self.checkpoint_dir.mkdir(parents=True)

    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)
        tf.keras.backend.clear_session()

    def _train_simple_model(self, model_type, model_class, **model_kwargs):
        """Helper to train a simple model."""
        config = Config(
            data=DataConfig(
                product='test',
                source_type='synthetic',
                sequence_length=8,
                forecast_horizon=1,
                features=['f1', 'f2'],
            ),
            model=ModelConfig(
                model_type=model_type,
                hidden_units=[16],
                lstm_units=[16],
                dropout=0.0,
                activation='relu'
            ),
            training=TrainingConfig(epochs=1, batch_size=8),
            logging=LoggingConfig(
                checkpoint_dir=self.checkpoint_dir / f'test_{model_type}'
            ),
            experiment_name=f'test_{model_type}'
        )

        model = model_class(config, output_dim=2, **model_kwargs)

        # Create dummy data
        X = np.random.randn(32, 8, 2).astype(np.float32)
        y = np.random.randn(32, 1, 2).astype(np.float32)

        train_dataset = tf.data.Dataset.from_tensor_slices((X, y)).batch(8)
        val_dataset = tf.data.Dataset.from_tensor_slices((X[:8], y[:8])).batch(8)

        trainer = Trainer(model, config)
        trainer.train(train_dataset, val_dataset)

        return config, self.checkpoint_dir / f'test_{model_type}' / f'test_{model_type}'

    def test_lstm_inference(self):
        """Test inference with LSTM model."""
        config, checkpoint_path = self._train_simple_model('LSTM', LSTM)

        engine = InferenceEngine(
            checkpoint_path=checkpoint_path,
            config=config,
            normalization_params={'mean': np.zeros(2), 'std': np.ones(2)}
        )

        test_input = np.random.randn(8, 2).astype(np.float32)
        prediction = engine.predict(test_input, denormalize=False)

        self.assertEqual(prediction.shape, (1, 2))
        self.assertTrue(np.isfinite(prediction).all())

    def test_cnn_inference(self):
        """Test inference with CNN model."""
        config, checkpoint_path = self._train_simple_model('CNN', CNN)

        engine = InferenceEngine(
            checkpoint_path=checkpoint_path,
            config=config,
            normalization_params={'mean': np.zeros(2), 'std': np.ones(2)}
        )

        test_input = np.random.randn(8, 2).astype(np.float32)
        prediction = engine.predict(test_input, denormalize=False)

        self.assertEqual(prediction.shape, (1, 2))
        self.assertTrue(np.isfinite(prediction).all())


if __name__ == '__main__':
    unittest.main()
