#!/usr/bin/env python3
"""Trainer train/val loop smoke tests (P1 from the Step-3 audit).

The audit flagged trainer.py:470-527 (train_step) and 541-580 (val_step)
as the single biggest coverage gap. The existing trainer-touching tests
(``test_enhanced_checkpointing.py``, ``test_convergence.py``) only exercise
the *point-estimate* branch — the distributional path that loops over the
forecast horizon and computes per-step quantile loss is entirely
uncovered.

This module runs **one epoch** of train + val on a tiny synthetic
dataset for both branches and asserts the loop produces finite metrics.
That's enough to catch shape mismatches, dtype regressions, and the
``reset_state()`` migration done in Pass 2.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from models import MLP  # noqa: E402
from models.distributional.wrappers import make_distributional_attention  # noqa: E402
from trainer import Trainer  # noqa: E402


def _tiny_dataset(num_samples=24, seq_len=8, n_features=3, horizon=1, output_dim=1):
    """Small (x, y) tf.data.Dataset that fits a 1-epoch smoke run."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(num_samples, seq_len, n_features)).astype(np.float32)
    y = rng.normal(size=(num_samples, horizon, output_dim)).astype(np.float32)
    return tf.data.Dataset.from_tensor_slices((x, y)).batch(8)


class TestTrainerPointEstimateLoop(unittest.TestCase):
    """Cover the standard (non-distributional) train_step/val_step branch."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _config(self):
        return Config(
            data=DataConfig(
                product="synthetic",
                sequence_length=8,
                forecast_horizon=1,
                features=["a", "b", "c"],
                target_columns=["a"],
            ),
            model=ModelConfig(
                model_type="MLP",
                hidden_units=[8],
                dropout=0.0,
                activation="relu",
            ),
            training=TrainingConfig(
                batch_size=8,
                epochs=1,
                learning_rate=1e-3,
                patience=10,
                enable_experiment_tracking=False,
            ),
            logging=LoggingConfig(
                checkpoint_dir=self.temp_dir / "ckpt",
                tensorboard_dir=self.temp_dir / "tb",
                log_dir=self.temp_dir / "log",
                result_dir=self.temp_dir / "res",
                log_frequency=1000,
            ),
            experiment_name="trainer_loop_smoke_pe",
        )

    def test_one_epoch_finite_loss_and_mae(self):
        config = self._config()
        model = MLP(config, output_dim=1)
        trainer = Trainer(model, config)

        train_ds = _tiny_dataset(horizon=1, output_dim=1, n_features=3)
        val_ds = _tiny_dataset(num_samples=8, horizon=1, output_dim=1, n_features=3)

        train_loss, train_mae = trainer.train_epoch(train_ds, epoch=0)
        val_loss, val_mae = trainer.validate(val_ds)

        for value, name in [
            (train_loss, "train_loss"),
            (train_mae, "train_mae"),
            (val_loss, "val_loss"),
            (val_mae, "val_mae"),
        ]:
            v = float(value.numpy() if hasattr(value, "numpy") else value)
            self.assertTrue(np.isfinite(v), f"{name} not finite: {v}")

        # global_step must have advanced by the number of train batches (3)
        self.assertEqual(int(trainer.global_step.numpy()), 3)


class TestTrainerDistributionalLoop(unittest.TestCase):
    """Cover the distributional branch of train_step/val_step.

    This is the path that loops over horizon and computes per-step
    quantile loss with optional horizon weights — the part the audit
    called out as the biggest gap in trainer.py."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _config(self, horizon=2):
        return Config(
            data=DataConfig(
                product="synthetic",
                sequence_length=8,
                forecast_horizon=horizon,
                features=["a", "b", "c"],
                target_columns=["a"],
            ),
            model=ModelConfig(
                model_type="Attention",
                attention_dim=8,
                hidden_units=[8],
                use_distributional=True,
            ),
            training=TrainingConfig(
                batch_size=8,
                epochs=1,
                learning_rate=1e-3,
                patience=10,
                enable_experiment_tracking=False,
            ),
            logging=LoggingConfig(
                checkpoint_dir=self.temp_dir / "ckpt",
                tensorboard_dir=self.temp_dir / "tb",
                log_dir=self.temp_dir / "log",
                result_dir=self.temp_dir / "res",
                log_frequency=1000,
            ),
            experiment_name="trainer_loop_smoke_dist",
        )

    def _make_distributional(self, config):
        return make_distributional_attention(
            config,
            output_dim=1,
            quantiles=[0.1, 0.5, 0.9],
            attention_type="single",
        )

    def test_one_epoch_distributional_finite_loss(self):
        config = self._config(horizon=2)
        model = self._make_distributional(config)
        trainer = Trainer(model, config)
        self.assertTrue(trainer.is_distributional)

        train_ds = _tiny_dataset(horizon=2, output_dim=1, n_features=3)
        val_ds = _tiny_dataset(num_samples=8, horizon=2, output_dim=1, n_features=3)

        train_loss, train_mae = trainer.train_epoch(train_ds, epoch=0)
        val_loss, val_mae = trainer.validate(val_ds)

        for value, name in [
            (train_loss, "train_loss"),
            (train_mae, "train_mae"),
            (val_loss, "val_loss"),
            (val_mae, "val_mae"),
        ]:
            v = float(value.numpy() if hasattr(value, "numpy") else value)
            self.assertTrue(np.isfinite(v), f"{name} not finite: {v}")
            self.assertGreaterEqual(v, 0.0, f"{name} negative: {v}")

    def test_horizon_weights_are_applied(self):
        """When ``horizon_weights`` is set, ``Trainer`` normalizes it
        to sum to 1 and uses ``reduce_sum(loss * weights)``. Smoke-check
        that the trainer accepts non-uniform weights without blowing up
        and still produces a finite loss."""
        config = self._config(horizon=3)
        # Heavily weight the last step; the first two get 5% each
        config.training.horizon_weights = [0.05, 0.05, 0.9]

        model = make_distributional_attention(
            config,
            output_dim=1,
            quantiles=[0.1, 0.5, 0.9],
            attention_type="single",
        )
        trainer = Trainer(model, config)
        # _horizon_weights must have been normalized to sum to 1
        self.assertAlmostEqual(
            float(tf.reduce_sum(trainer._horizon_weights).numpy()), 1.0, places=5
        )

        train_ds = _tiny_dataset(horizon=3, output_dim=1, n_features=3)
        train_loss, _ = trainer.train_epoch(train_ds, epoch=0)
        self.assertTrue(np.isfinite(float(train_loss.numpy())))


if __name__ == "__main__":
    unittest.main()
