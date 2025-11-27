#!/usr/bin/env python3
"""
Unit tests for GRAD (Gradient-Based Sampling) trainer.
"""

import unittest
import sys
import os
from pathlib import Path
import tempfile
import shutil
import numpy as np

# Force CPU for tests
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf
from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from models import MLP
from grad_trainer import GRADTrainer


class TestGRADTrainer(unittest.TestCase):
    """Test GRAD trainer functionality."""

    def setUp(self):
        """Create temporary directory and config."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.config = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='MLP', hidden_units=[16]),
            training=TrainingConfig(
                batch_size=16,
                epochs=2,
                superbatch_size=64  # GRAD parameter
            ),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

        self.model = MLP(self.config, output_dim=self.config.data.get_num_outputs())

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)

    def test_grad_trainer_initialization(self):
        """Test that GRAD trainer can be initialized."""
        trainer = GRADTrainer(self.model, self.config, use_grad=True)

        self.assertIsNotNone(trainer)
        self.assertTrue(trainer.use_grad)
        self.assertEqual(trainer.superbatch_size, 64)

    def test_grad_requires_superbatch_size(self):
        """Test that GRAD requires superbatch_size parameter."""
        config_no_superbatch = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='MLP'),
            training=TrainingConfig(batch_size=16),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

        model = MLP(config_no_superbatch, output_dim=config_no_superbatch.data.get_num_outputs())

        with self.assertRaises(ValueError):
            GRADTrainer(model, config_no_superbatch, use_grad=True)

    def test_superbatch_larger_than_batch(self):
        """Test that superbatch must be larger than batch."""
        bad_config = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='MLP'),
            training=TrainingConfig(
                batch_size=32,
                superbatch_size=16  # Smaller than batch_size!
            ),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

        model = MLP(bad_config, output_dim=bad_config.data.get_num_outputs())

        with self.assertRaises(ValueError):
            GRADTrainer(model, bad_config, use_grad=True)

    def test_compute_sample_gradients(self):
        """Test computing per-sample gradient norms."""
        trainer = GRADTrainer(self.model, self.config, use_grad=True)

        # Create dummy superbatch
        superbatch_size = 64
        x = tf.random.normal((superbatch_size, 12, 5))
        y = tf.random.normal((superbatch_size, 1, self.config.data.get_num_outputs()))

        grad_norms = trainer.compute_sample_gradients(x, y)

        # Check output shape
        self.assertEqual(grad_norms.shape, (superbatch_size,))

        # Check that gradients are positive
        self.assertTrue(tf.reduce_all(grad_norms >= 0))

    def test_sample_batch_from_superbatch(self):
        """Test sampling a batch from superbatch using gradients."""
        trainer = GRADTrainer(self.model, self.config, use_grad=True)

        # Create dummy superbatch
        superbatch_size = 64
        batch_size = 16
        superbatch_x = tf.random.normal((superbatch_size, 12, 5))
        superbatch_y = tf.random.normal((superbatch_size, 1, self.config.data.get_num_outputs()))

        # Random gradient norms (some high, some low)
        grad_norms = tf.abs(tf.random.normal((superbatch_size,)))

        batch_x, batch_y, weights = trainer.sample_batch_from_superbatch(
            superbatch_x, superbatch_y, grad_norms, batch_size
        )

        # Check shapes
        self.assertEqual(batch_x.shape, (batch_size, 12, 5))
        self.assertEqual(batch_y.shape, (batch_size, 1, self.config.data.get_num_outputs()))
        self.assertEqual(weights.shape, (batch_size,))

        # Check that weights are positive
        self.assertTrue(tf.reduce_all(weights > 0))

    def test_train_step_grad(self):
        """Test GRAD training step with importance weights."""
        # Create config with higher learning rate for this test
        test_config = Config(
            data=DataConfig(product='btc_eur_5m'),
            model=ModelConfig(model_type='MLP', hidden_units=[16]),
            training=TrainingConfig(
                batch_size=16,
                learning_rate=0.1,  # Higher LR for noticeable weight changes
                superbatch_size=64
            ),
            logging=LoggingConfig(
                log_dir=self.temp_path / 'logs',
                checkpoint_dir=self.temp_path / 'checkpoints',
                result_dir=self.temp_path / 'results',
                tensorboard_dir=self.temp_path / 'tensorboard'
            )
        )

        test_model = MLP(test_config, output_dim=test_config.data.get_num_outputs())

        # Create dummy batch with more signal
        x = tf.random.normal((16, 12, 5))
        y = tf.random.normal((16, 1, test_config.data.get_num_outputs()))
        weights = tf.ones((16,))  # Uniform weights for this test

        # Build the model by calling it once
        _ = test_model(x)

        trainer = GRADTrainer(test_model, test_config, use_grad=True)

        # Get initial weights
        initial_weights = [w.numpy().copy() for w in test_model.trainable_variables]

        # Run multiple training steps to ensure weights change
        for _ in range(20):
            loss = trainer.train_step_grad(x, y, weights)

        # Check that loss is scalar
        self.assertEqual(loss.shape, ())

        # Check that weights were updated (relaxed tolerance)
        final_weights = [w.numpy() for w in test_model.trainable_variables]
        weights_changed = any(
            not np.allclose(w1, w2, atol=1e-6, rtol=1e-4)
            for w1, w2 in zip(initial_weights, final_weights)
        )

        # Debug: Print max weight change if test fails
        if not weights_changed:
            max_change = max(
                np.max(np.abs(w1 - w2))
                for w1, w2 in zip(initial_weights, final_weights)
            )
            print(f"\nMax weight change: {max_change}")

        self.assertTrue(weights_changed)

    def test_grad_backward_compatible(self):
        """Test that GRAD trainer can run as standard trainer."""
        # Create GRAD trainer with use_grad=False
        trainer = GRADTrainer(self.model, self.config, use_grad=False)

        # Create small dataset
        x = tf.random.normal((32, 12, 5))
        y = tf.random.normal((32, 1, self.config.data.get_num_outputs()))
        train_ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(16)
        val_ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(16)

        # Should work like standard trainer
        trainer.train(train_ds, val_ds)

        # Should have trained
        self.assertLess(trainer.best_val_loss, float('inf'))

    def test_end_to_end_grad_training(self):
        """Test complete GRAD training loop."""
        trainer = GRADTrainer(self.model, self.config, use_grad=True)

        # Create larger dataset for superbatch sampling
        num_samples = 200
        x = tf.random.normal((num_samples, 12, 5))
        y = tf.random.normal((num_samples, 1, self.config.data.get_num_outputs()))

        # Batch dataset with size that allows superbatch formation
        train_ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(32)
        val_ds = tf.data.Dataset.from_tensor_slices((x[:64], y[:64])).batch(16)

        # Train
        trainer.train(train_ds, val_ds)

        # Check that training happened
        self.assertLess(trainer.best_val_loss, float('inf'))

        # Check that checkpoint was created
        self.assertIsNotNone(trainer.checkpoint_manager.latest_checkpoint)


if __name__ == '__main__':
    print("=" * 70)
    print("GRAD Trainer Unit Tests")
    print("=" * 70)
    unittest.main(verbosity=2)
