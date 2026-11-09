#!/usr/bin/env python3
"""Tests for the pre-LN (norm_first) option of TransformerDecoder."""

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
from models import TransformerDecoder  # noqa: E402

OUTPUT_DIM = 2
SMALL = dict(d_model=16, n_heads=2, n_layers=2, d_ff=32)


class TestDecoderNormFirst(unittest.TestCase):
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
            model=ModelConfig(model_type="TransformerDecoder", activation="gelu"),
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

    def _variants(self):
        yield "plain", self._config(12, 3), {}
        yield "patching", self._config(16, 5), dict(use_patching=True, patch_len=4)

    def test_shape_and_last_step_sensitivity(self):
        for label, config, extra in self._variants():
            for norm_first in (False, True):
                with self.subTest(variant=label, norm_first=norm_first):
                    model = TransformerDecoder(
                        config,
                        output_dim=OUTPUT_DIM,
                        norm_first=norm_first,
                        **SMALL,
                        **extra,
                    )
                    x = self._inputs(config)
                    x_changed = x.copy()
                    x_changed[:, -1, :] += 1.0
                    out = model(x, training=False).numpy()
                    out_changed = model(x_changed, training=False).numpy()
                    horizon = config.data.forecast_horizon
                    self.assertEqual(out.shape, (3, horizon, OUTPUT_DIM))
                    if norm_first:
                        self.assertFalse(np.allclose(out[:, 0], out_changed[:, 0]))

    def test_same_parameter_count(self):
        config = self._config(12, 3)
        counts = []
        for norm_first in (False, True):
            model = TransformerDecoder(
                config, output_dim=OUTPUT_DIM, norm_first=norm_first, **SMALL
            )
            model(self._inputs(config), training=False)
            counts.append(model.count_params())
        self.assertEqual(counts[0], counts[1])

    def test_default_is_post_ln(self):
        config = self._config(12, 3)
        model = TransformerDecoder(config, output_dim=OUTPUT_DIM, **SMALL)
        self.assertFalse(model.norm_first)
        for layer in model.decoder_layers:
            self.assertFalse(layer.norm_first)

    def test_norm_first_reaches_every_layer(self):
        config = self._config(12, 3)
        model = TransformerDecoder(
            config, output_dim=OUTPUT_DIM, norm_first=True, **SMALL
        )
        self.assertTrue(model.get_config()["norm_first"])
        for layer in model.decoder_layers:
            self.assertTrue(layer.norm_first)


if __name__ == "__main__":
    unittest.main()
