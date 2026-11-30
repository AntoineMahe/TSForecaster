#!/usr/bin/env python3
"""Smoke tests for ``models/distributional/wrappers.py``.

The factory + ``DistributionalForecaster`` are 16% covered as of the
audit baseline; this exercises the happy-path forward + predict_distribution
call to lock in shape/contract invariants before paper reproduction.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from models.distributional.quantile import QuantileDistOutput  # noqa: E402
from models.distributional.wrappers import (  # noqa: E402
    create_distributional_model,
    make_distributional_attention,
    make_distributional_decoder,
)


def _tiny_config(forecast_horizon: int = 1) -> Config:
    """Smallest valid Config for instantiating an Attention-backed model."""
    return Config(
        data=DataConfig(
            product="synthetic_easy",
            sequence_length=8,
            forecast_horizon=forecast_horizon,
        ),
        model=ModelConfig(
            model_type="Attention",
            attention_dim=16,
            hidden_units=[16],
            use_distributional=True,
        ),
        training=TrainingConfig(),
        logging=LoggingConfig(),
    )


class TestDistributionalForecasterAttention(unittest.TestCase):
    """Forward pass + predict_distribution against an Attention base."""

    def test_forward_pass_shape(self):
        cfg = _tiny_config(forecast_horizon=1)
        model = make_distributional_attention(
            cfg,
            output_dim=1,
            quantiles=[0.1, 0.5, 0.9],
            attention_type="single",
        )
        x = tf.random.normal((2, 8, 5))
        out = model(x, training=False)
        # Quantile dist params: (batch, horizon, n_features, n_quantiles)
        self.assertEqual(tuple(out.shape), (2, 1, 1, 3))

    def test_predict_distribution_single_step(self):
        cfg = _tiny_config(forecast_horizon=1)
        model = make_distributional_attention(
            cfg,
            output_dim=1,
            quantiles=[0.1, 0.5, 0.9],
            attention_type="single",
        )
        x = tf.random.normal((2, 8, 5))
        dist = model.predict_distribution(x)
        # Single-step: returns one QuantileDistOutput, not a list
        self.assertIsInstance(dist, QuantileDistOutput)
        self.assertEqual(tuple(dist.quantile_values.shape), (2, 1, 3))

    def test_predict_distribution_multi_step_returns_list(self):
        cfg = _tiny_config(forecast_horizon=4)
        model = make_distributional_attention(
            cfg,
            output_dim=1,
            quantiles=[0.1, 0.5, 0.9],
            attention_type="single",
        )
        x = tf.random.normal((2, 8, 5))
        dists = model.predict_distribution(x)
        self.assertIsInstance(dists, list)
        self.assertEqual(len(dists), 4)
        for d in dists:
            self.assertIsInstance(d, QuantileDistOutput)
            self.assertEqual(tuple(d.quantile_values.shape), (2, 1, 3))


class TestCreateDistributionalModelDispatch(unittest.TestCase):
    """The factory dispatches on lowercase model_type strings."""

    def test_attention_alias(self):
        cfg = _tiny_config()
        model = create_distributional_model(
            "attention", cfg, output_dim=1, quantiles=[0.1, 0.5, 0.9]
        )
        # Smoke: forward pass returns a tensor
        out = model(tf.random.normal((1, 8, 5)), training=False)
        self.assertEqual(out.shape[0], 1)

    def test_unknown_model_type_raises(self):
        cfg = _tiny_config()
        with self.assertRaisesRegex(ValueError, "Unknown model type"):
            create_distributional_model("nonsense", cfg, output_dim=1)


class TestCausalBasesMultiStep(unittest.TestCase):
    """Each causal base keeps its multi-step head under the quantile head.

    Regression: the wrappers used to swap the base head for an identity,
    which broke once the head projected the last position to H steps.
    """

    HORIZON = 3

    def _factories(self):
        quantiles = [0.1, 0.5, 0.9]
        small = {"d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32}
        return {
            "attention": lambda c: make_distributional_attention(
                c, output_dim=2, quantiles=quantiles, attention_type="single"
            ),
            "multihead": lambda c: make_distributional_attention(
                c, output_dim=2, quantiles=quantiles, attention_type="multi"
            ),
            "decoder": lambda c: make_distributional_decoder(
                c, output_dim=2, quantiles=quantiles, **small
            ),
            # 8 steps = 2 patches of 4, fewer than the horizon.
            "decoder+patching": lambda c: make_distributional_decoder(
                c,
                output_dim=2,
                quantiles=quantiles,
                use_patching=True,
                patch_len=4,
                **small,
            ),
        }

    def test_shape_and_step1_sees_last_input(self):
        cfg = _tiny_config(forecast_horizon=self.HORIZON)
        x = np.random.default_rng(0).normal(size=(2, 8, 5)).astype(np.float32)
        x_changed = x.copy()
        x_changed[:, -1, :] += 1.0
        for name, make in self._factories().items():
            with self.subTest(base=name):
                tf.random.set_seed(0)
                model = make(cfg)
                out = model(x, training=False).numpy()
                out_changed = model(x_changed, training=False).numpy()
                self.assertEqual(out.shape, (2, self.HORIZON, 2, 3))
                self.assertFalse(np.allclose(out[:, 0], out_changed[:, 0]))


if __name__ == "__main__":
    unittest.main()
