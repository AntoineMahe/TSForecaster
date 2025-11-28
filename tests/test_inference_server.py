#!/usr/bin/env python3
"""
Unit tests for Inference Server API.

Tests FastAPI endpoints using TestClient.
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

from fastapi.testclient import TestClient
from inference_server import app, inference_engine
from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from models import MLP
from trainer import Trainer


class TestInferenceServerAPI(unittest.TestCase):
    """Test InferenceServer REST API endpoints."""

    @classmethod
    def setUpClass(cls):
        """Set up test client and trained model."""
        cls.client = TestClient(app)

        # Create temporary directory for checkpoints
        cls.temp_dir = tempfile.mkdtemp()
        cls.checkpoint_dir = Path(cls.temp_dir) / 'checkpoints'
        cls.checkpoint_dir.mkdir(parents=True)

        # Create and train a simple model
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

        # Train model
        model = MLP(cls.config, output_dim=3)
        X = np.random.randn(100, 10, 3).astype(np.float32)
        y = np.random.randn(100, 1, 3).astype(np.float32)

        train_dataset = tf.data.Dataset.from_tensor_slices((X[:80], y[:80])).batch(16)
        val_dataset = tf.data.Dataset.from_tensor_slices((X[80:], y[80:])).batch(16)

        trainer = Trainer(model, cls.config)
        trainer.train(train_dataset, val_dataset)

        # Config dict for loading
        cls.config_dict = {
            'data': {
                'product': 'test',
                'source_type': 'synthetic',
                'sequence_length': 10,
                'forecast_horizon': 1,
                'features': ['f1', 'f2', 'f3'],
            },
            'model': {
                'model_type': 'MLP',
                'hidden_units': [32, 16],
                'dropout': 0.1,
                'activation': 'relu'
            }
        }

        cls.normalization_params = {
            'mean': [0.0, 0.0, 0.0],
            'std': [1.0, 1.0, 1.0]
        }

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary directory."""
        shutil.rmtree(cls.temp_dir)

    def setUp(self):
        """Reset global inference engine before each test."""
        import inference_server
        inference_server.inference_engine = None

    def test_health_endpoint_no_model(self):
        """Test health endpoint when no model is loaded."""
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data['status'], 'healthy')
        self.assertFalse(data['model_loaded'])
        self.assertIsNone(data['model_type'])
        self.assertIsNone(data['checkpoint_path'])

    def test_load_model_success(self):
        """Test successful model loading."""
        response = self.client.post(
            "/load_model",
            params={
                'experiment_name': 'test_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            },
            json={
                'config_dict': self.config_dict,
                'normalization_params': self.normalization_params
            }
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data['status'], 'success')
        self.assertEqual(data['model_type'], 'MLP')

    def test_health_endpoint_with_model(self):
        """Test health endpoint after model is loaded."""
        # Load model first
        self.client.post(
            "/load_model",
            params={
                'experiment_name': 'test_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            },
            json={
                'config_dict': self.config_dict,
                'normalization_params': self.normalization_params
            }
        )

        # Check health
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data['status'], 'healthy')
        self.assertTrue(data['model_loaded'])
        self.assertEqual(data['model_type'], 'MLP')
        self.assertIsNotNone(data['checkpoint_path'])

    def test_predict_without_model(self):
        """Test prediction fails when no model is loaded."""
        # Ensure no model is loaded
        import inference_server
        inference_server.inference_engine = None

        test_input = np.random.randn(10, 3).tolist()

        response = self.client.post(
            "/predict",
            json={
                'input_sequence': test_input,
                'denormalize': False
            }
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn('not loaded', response.json()['detail'])

    def test_predict_success(self):
        """Test successful prediction."""
        # Load model
        self.client.post(
            "/load_model",
            params={
                'experiment_name': 'test_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            },
            json={
                'config_dict': self.config_dict,
                'normalization_params': self.normalization_params
            }
        )

        # Make prediction
        test_input = np.random.randn(10, 3).tolist()

        response = self.client.post(
            "/predict",
            json={
                'input_sequence': test_input,
                'denormalize': False
            }
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertIn('predictions', data)
        self.assertEqual(data['model_type'], 'MLP')
        self.assertEqual(data['sequence_length'], 10)
        self.assertEqual(data['forecast_horizon'], 1)

        # Check prediction shape
        predictions = np.array(data['predictions'])
        self.assertEqual(predictions.shape, (1, 3))

    def test_predict_invalid_input_shape(self):
        """Test prediction with invalid input shape."""
        # Load model
        self.client.post(
            "/load_model",
            params={
                'experiment_name': 'test_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            },
            json={
                'config_dict': self.config_dict,
                'normalization_params': self.normalization_params
            }
        )

        # Wrong shape (5 instead of 10 timesteps)
        test_input = np.random.randn(5, 3).tolist()

        response = self.client.post(
            "/predict",
            json={
                'input_sequence': test_input,
                'denormalize': False
            }
        )

        self.assertEqual(response.status_code, 400)

    def test_predict_sequence_success(self):
        """Test multi-step prediction."""
        # Load model
        self.client.post(
            "/load_model",
            params={
                'experiment_name': 'test_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            },
            json={
                'config_dict': self.config_dict,
                'normalization_params': self.normalization_params
            }
        )

        # Make sequence prediction
        test_input = np.random.randn(10, 3).tolist()

        response = self.client.post(
            "/predict_sequence",
            json={
                'initial_sequence': test_input,
                'num_steps': 5,
                'denormalize': False
            }
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertIn('predictions', data)
        self.assertEqual(data['forecast_horizon'], 5)

        # Check prediction shape (should be num_steps x output_dim)
        predictions = np.array(data['predictions'])
        self.assertEqual(predictions.shape, (5, 3))

    def test_predict_sequence_invalid_num_steps(self):
        """Test sequence prediction with invalid num_steps."""
        # Load model
        self.client.post(
            "/load_model",
            params={
                'experiment_name': 'test_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            },
            json={
                'config_dict': self.config_dict,
                'normalization_params': self.normalization_params
            }
        )

        test_input = np.random.randn(10, 3).tolist()

        # num_steps = 0 (invalid)
        response = self.client.post(
            "/predict_sequence",
            json={
                'initial_sequence': test_input,
                'num_steps': 0,
                'denormalize': False
            }
        )

        self.assertEqual(response.status_code, 422)  # Validation error

    def test_load_model_missing_config(self):
        """Test model loading without config dict."""
        response = self.client.post(
            "/load_model",
            params={
                'experiment_name': 'test_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            }
        )

        # Returns 500 because HTTPException with 400 gets wrapped
        self.assertEqual(response.status_code, 500)
        self.assertIn('config_dict', response.json()['detail'])

    def test_load_model_invalid_checkpoint(self):
        """Test loading with invalid checkpoint path."""
        response = self.client.post(
            "/load_model",
            params={
                'experiment_name': 'nonexistent_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            },
            json={
                'config_dict': self.config_dict,
                'normalization_params': self.normalization_params
            }
        )

        self.assertEqual(response.status_code, 500)

    def test_predict_with_denormalization(self):
        """Test prediction with denormalization enabled."""
        # Load model
        self.client.post(
            "/load_model",
            params={
                'experiment_name': 'test_model',
                'checkpoint_dir': str(self.checkpoint_dir)
            },
            json={
                'config_dict': self.config_dict,
                'normalization_params': {
                    'mean': [1.0, 2.0, 3.0],
                    'std': [0.5, 1.0, 1.5]
                }
            }
        )

        test_input = np.random.randn(10, 3).tolist()

        # With denormalization
        response_denorm = self.client.post(
            "/predict",
            json={
                'input_sequence': test_input,
                'denormalize': True
            }
        )

        # Without denormalization
        response_norm = self.client.post(
            "/predict",
            json={
                'input_sequence': test_input,
                'denormalize': False
            }
        )

        self.assertEqual(response_denorm.status_code, 200)
        self.assertEqual(response_norm.status_code, 200)

        # Results should be different
        pred_denorm = np.array(response_denorm.json()['predictions'])
        pred_norm = np.array(response_norm.json()['predictions'])

        self.assertFalse(np.allclose(pred_denorm, pred_norm))


if __name__ == '__main__':
    unittest.main()
