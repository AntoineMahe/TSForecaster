#!/usr/bin/env python3
"""
Regression tests for the Trainer resume guard.

A Trainer used to restore silently any checkpoint found in
``checkpoint_dir / experiment_name``. Two runs sharing a directory therefore
leaked state into each other. Resuming is now opt-in (``logging.resume``).
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf

from config import (
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from models.mlp import MLP
from trainer import Trainer


class TestTrainerResumeGuard(unittest.TestCase):
    """Test that an existing checkpoint is only restored on request."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _config(self, resume: bool) -> Config:
        return Config(
            data=DataConfig(
                product="test",
                sequence_length=4,
                forecast_horizon=1,
                features=["close", "volume"],
                target_columns=["close"],
            ),
            model=ModelConfig(
                model_type="MLP", hidden_units=[4], dropout=0.0, activation="relu"
            ),
            training=TrainingConfig(epochs=1, batch_size=4, learning_rate=0.001),
            logging=LoggingConfig(
                log_dir=self.temp_dir / "logs",
                checkpoint_dir=self.temp_dir / "checkpoints",
                result_dir=self.temp_dir / "results",
                tensorboard_dir=self.temp_dir / "tensorboard",
                resume=resume,
            ),
            experiment_name="guard",
        )

    def _trainer(self, config: Config) -> Trainer:
        model = MLP(config, output_dim=config.data.get_num_outputs())
        model(tf.random.normal((1, config.data.sequence_length, 2)))
        return Trainer(model, config)

    def _trainer_with_checkpoint(self) -> Trainer:
        trainer = self._trainer(self._config(resume=False))
        trainer.current_epoch.assign(3)
        trainer.global_step.assign(42)
        trainer.checkpoint_manager.save()
        return trainer

    def test_existing_checkpoint_without_resume_raises(self):
        first = self._trainer_with_checkpoint()
        checkpoint_dir = first.config.logging.checkpoint_dir / "guard"
        with self.assertRaises(RuntimeError) as ctx:
            self._trainer(self._config(resume=False))
        self.assertIn(str(checkpoint_dir), str(ctx.exception))
        self.assertIn("resume", str(ctx.exception))

    def test_existing_checkpoint_with_resume_restores(self):
        first = self._trainer_with_checkpoint()
        second = self._trainer(self._config(resume=True))
        self.assertEqual(
            int(second.current_epoch.numpy()), int(first.current_epoch.numpy())
        )
        self.assertEqual(
            int(second.global_step.numpy()), int(first.global_step.numpy())
        )

    def test_empty_directory_without_resume_works(self):
        trainer = self._trainer(self._config(resume=False))
        self.assertEqual(int(trainer.current_epoch.numpy()), 0)
        self.assertEqual(int(trainer.global_step.numpy()), 0)

    def test_resume_flag_round_trips_through_config_dict(self):
        config = Config.from_dict(self._config(resume=True).to_dict())
        self.assertTrue(config.logging.resume)


def run_tests():
    """Run all tests."""
    suite = unittest.TestLoader().loadTestsFromTestCase(TestTrainerResumeGuard)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)
