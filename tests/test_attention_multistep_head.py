#!/usr/bin/env python3
"""Regression tests for the multi-step head of the causal attention models.

Before the fix, Attention, MultiHeadAttention and TransformerDecoder read a
horizon-H forecast from the outputs at the last H positions. Under the
causal mask the step-1 forecast then came from position L - H, which cannot
see the latest inputs; with patching, fewer patches than H gave fewer than
H output steps.
"""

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
from models import Attention, MultiHeadAttention, TransformerDecoder  # noqa: E402

OUTPUT_DIM = 2

FACTORIES = {
    "Attention": lambda c: Attention(c, output_dim=OUTPUT_DIM),
    "MultiHeadAttention": lambda c: MultiHeadAttention(c, output_dim=OUTPUT_DIM),
    "TransformerDecoder": lambda c: TransformerDecoder(
        c, output_dim=OUTPUT_DIM, d_model=32, n_heads=4, n_layers=2, d_ff=64
    ),
    "TransformerDecoder+patching": lambda c: TransformerDecoder(
        c,
        output_dim=OUTPUT_DIM,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        use_patching=True,
        patch_len=4,
    ),
}


class TestMultiStepHead(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        tf.random.set_seed(0)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _config(self, sequence_length: int, horizon: int) -> Config:
        return Config(
            data=DataConfig(
                product="btc_eur_5m",
                sequence_length=sequence_length,
                forecast_horizon=horizon,
            ),
            model=ModelConfig(model_type="MHA", activation="tanh"),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.tmp / "logs",
                checkpoint_dir=self.tmp / "checkpoints",
                result_dir=self.tmp / "results",
                tensorboard_dir=self.tmp / "tensorboard",
            ),
        )

    def _inputs(self, config: Config) -> np.ndarray:
        rng = np.random.default_rng(1)
        shape = (3, config.data.sequence_length, len(config.data.features))
        return rng.normal(size=shape).astype(np.float32)

    def test_step1_forecast_sees_the_last_input(self):
        # 16 steps = 4 patches of 4, fewer than the horizon of 5.
        config = self._config(sequence_length=16, horizon=5)
        for name, make in FACTORIES.items():
            with self.subTest(model=name):
                model = make(config)
                x = self._inputs(config)
                x_changed = x.copy()
                x_changed[:, -1, :] += 1.0

                out = model(x, training=False).numpy()
                out_changed = model(x_changed, training=False).numpy()

                self.assertEqual(out.shape, (3, 5, OUTPUT_DIM))
                self.assertFalse(np.allclose(out[:, 0], out_changed[:, 0]))

    def test_single_step_shape(self):
        config = self._config(sequence_length=16, horizon=1)
        for name, make in FACTORIES.items():
            with self.subTest(model=name):
                out = make(config)(self._inputs(config), training=False)
                self.assertEqual(tuple(out.shape), (3, 1, OUTPUT_DIM))


if __name__ == "__main__":
    unittest.main()
