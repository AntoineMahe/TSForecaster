#!/usr/bin/env python3
"""Tests for Trainer optimizer construction: clipping and LR schedules."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf  # noqa: E402

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from models import MLP  # noqa: E402
from trainer import Trainer  # noqa: E402
from training.lr_schedules import WarmupCosineDecay  # noqa: E402


class TestTrainerOptimizer(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _trainer(self, **training_kwargs) -> Trainer:
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=12, forecast_horizon=1
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[8]),
            training=TrainingConfig(
                batch_size=8,
                epochs=5,
                patience=10,
                learning_rate=1e-3,
                enable_experiment_tracking=False,
                **training_kwargs,
            ),
            logging=LoggingConfig(
                log_dir=self.tmp / "logs",
                checkpoint_dir=self.tmp / "checkpoints",
                result_dir=self.tmp / "results",
                tensorboard_dir=self.tmp / "tensorboard",
            ),
        )
        model = MLP(config, output_dim=config.data.get_num_outputs())
        return Trainer(model, config)

    def test_default_is_plain_constant_optimizer(self):
        opt = self._trainer().optimizer
        self.assertIsNone(opt.global_clipnorm)
        self.assertAlmostEqual(float(opt.learning_rate.numpy()), 1e-3, places=9)

    def test_clipnorm_is_set(self):
        self.assertEqual(self._trainer(clipnorm=1.0).optimizer.global_clipnorm, 1.0)

    def test_invalid_clipnorm_raises(self):
        for value in (0, -1.0):
            with self.subTest(clipnorm=value), self.assertRaises(ValueError):
                self._trainer(clipnorm=value)

    def test_schedule_with_default_reduce_lr_raises(self):
        with self.assertRaises(ValueError):
            self._trainer(lr_warmup_steps=10)

    def test_schedule_builds_and_applies_step_zero_rate(self):
        trainer = self._trainer(
            lr_warmup_steps=4,
            lr_decay_steps=20,
            reduce_lr_patience=100,
        )
        opt = trainer.optimizer
        var = tf.Variable([1.0, 2.0])
        opt.apply_gradients([(tf.constant([0.1, 0.1]), var)])
        # tf_keras stores the schedule value for the step it just applied.
        expected = float(WarmupCosineDecay(1e-3, 4, 20)(0))
        self.assertAlmostEqual(expected, 0.25e-3, places=9)
        self.assertAlmostEqual(float(opt.learning_rate.numpy()), expected, places=9)
        self.assertEqual(int(opt.iterations.numpy()), 1)
        self.assertTrue(np.all(np.isfinite(var.numpy())))

    def test_finetuning_keeps_clipnorm(self):
        trainer = self._trainer(clipnorm=1.0)
        trainer.prepare_for_finetuning(1e-4)
        self.assertEqual(trainer.optimizer.global_clipnorm, 1.0)
        self.assertAlmostEqual(
            float(trainer.optimizer.learning_rate.numpy()), 1e-4, places=9
        )


if __name__ == "__main__":
    unittest.main()
