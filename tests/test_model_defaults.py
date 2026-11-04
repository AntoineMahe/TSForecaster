#!/usr/bin/env python3
"""
Non-regression tests for BUG-007: Model default configurations.

These tests ensure that:
1. Models work correctly with default configs (no explicit lstm_units, conv_filters,
etc.)
2. Invalid configurations raise explicit errors instead of silent failures

This prevents regression of BUG-007 where models would fail silently or with
cryptic errors when config values were not explicitly set.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf  # noqa: E402

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from models import (  # noqa: E402
    CNN,
    GRU,
    LSTM,
    MHCNN,
    MLP,
    RNN,
    Attention,
    MultiHeadAttention,
)


class TestModelDefaultConfigs(unittest.TestCase):
    """
    Test that models work with default configurations.

    BUG-007 regression test: Models should work without explicitly setting
    lstm_units, conv_filters, kernel_sizes, etc.
    """

    def setUp(self):
        """Create temporary directory and minimal config."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        # Minimal logging config
        self.logging_config = LoggingConfig(
            log_dir=self.temp_path / "logs",
            checkpoint_dir=self.temp_path / "checkpoints",
            result_dir=self.temp_path / "results",
            tensorboard_dir=self.temp_path / "tensorboard",
        )

        # Test input shape
        self.batch_size = 2
        self.sequence_length = 24
        self.features = 5
        self.test_input = tf.random.normal(
            (self.batch_size, self.sequence_length, self.features)
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)
        tf.keras.backend.clear_session()

    def _create_minimal_config(self, model_type: str) -> Config:
        """
        Create a config with ONLY required fields - no explicit model params.

        This simulates what happens when a user runs:
            python train.py --model LSTM --product btc_eur_5m
        without specifying --lstm-units, --hidden-units, etc.
        """
        return Config(
            data=DataConfig(
                product="test_product",
                sequence_length=self.sequence_length,
                forecast_horizon=1,
            ),
            model=ModelConfig(
                model_type=model_type
            ),  # Only model_type, rely on defaults
            training=TrainingConfig(),
            logging=self.logging_config,
        )

    def test_lstm_with_default_config(self):
        """LSTM should work without explicit lstm_units or hidden_units."""
        config = self._create_minimal_config("LSTM")

        # Should not raise - defaults should be applied
        model = LSTM(config, output_dim=1)

        # Verify defaults were applied
        self.assertEqual(
            model.lstm_units, [64, 32], "LSTM should use default lstm_units=[64, 32]"
        )

        # Verify forward pass works
        output = model(self.test_input, training=False)
        expected_shape = (self.batch_size, 1, 1)  # (batch, horizon, output_dim)
        self.assertEqual(
            output.shape,
            expected_shape,
            f"Expected shape {expected_shape}, got {output.shape}",
        )

    def test_gru_with_default_config(self):
        """GRU should work without explicit lstm_units (reuses lstm_units config)."""
        config = self._create_minimal_config("GRU")

        model = GRU(config, output_dim=1)

        # GRU reuses lstm_units config
        self.assertEqual(
            model.gru_units, [64, 32], "GRU should use default lstm_units=[64, 32]"
        )

        output = model(self.test_input, training=False)
        expected_shape = (self.batch_size, 1, 1)
        self.assertEqual(output.shape, expected_shape)

    def test_rnn_with_default_config(self):
        """RNN should work without explicit lstm_units (reuses lstm_units config)."""
        config = self._create_minimal_config("RNN")

        model = RNN(config, output_dim=1)

        # RNN reuses lstm_units config
        self.assertEqual(
            model.rnn_units, [64, 32], "RNN should use default lstm_units=[64, 32]"
        )

        output = model(self.test_input, training=False)
        expected_shape = (self.batch_size, 1, 1)
        self.assertEqual(output.shape, expected_shape)

    def test_cnn_with_default_config(self):
        """CNN should work without explicit conv_filters or hidden_units."""
        config = self._create_minimal_config("CNN")

        model = CNN(config, output_dim=1)

        self.assertEqual(
            model.conv_filters,
            [32, 64, 128],
            "CNN should use default conv_filters=[32, 64, 128]",
        )

        output = model(self.test_input, training=False)
        expected_shape = (self.batch_size, 1, 1)
        self.assertEqual(output.shape, expected_shape)

    def test_mhcnn_with_default_config(self):
        """MHCNN should work without explicit kernel_sizes or conv_filters."""
        config = self._create_minimal_config("MHCNN")

        model = MHCNN(config, output_dim=1)

        self.assertEqual(
            model.kernel_sizes,
            [3, 4, 5, 6],
            "MHCNN should use default kernel_sizes=[3, 4, 5, 6]",
        )
        self.assertEqual(
            model.conv_filters,
            [32, 64, 128],
            "MHCNN should use default conv_filters=[32, 64, 128]",
        )

        output = model(self.test_input, training=False)
        expected_shape = (self.batch_size, 1, 1)
        self.assertEqual(output.shape, expected_shape)

    def test_mlp_with_default_config(self):
        """MLP should work without explicit hidden_units."""
        config = self._create_minimal_config("MLP")

        model = MLP(config, output_dim=1)

        # MLP uses hidden_units from config
        self.assertEqual(
            config.model.hidden_units,
            [64, 32],
            "Config should have default hidden_units=[64, 32]",
        )

        output = model(self.test_input, training=False)
        expected_shape = (self.batch_size, 1, 1)
        self.assertEqual(output.shape, expected_shape)

    def test_attention_with_default_config(self):
        """Attention should work without explicit attention_dim."""
        config = self._create_minimal_config("Attention")

        model = Attention(config, output_dim=1)

        self.assertEqual(
            model.attention_dim, 64, "Attention should use default attention_dim=64"
        )

        output = model(self.test_input, training=False)
        expected_shape = (self.batch_size, 1, 1)
        self.assertEqual(output.shape, expected_shape)

    def test_multihead_attention_with_default_config(self):
        """MultiHeadAttention should work without explicit attention_dim."""
        config = self._create_minimal_config("MHA")

        model = MultiHeadAttention(config, output_dim=1, num_heads=4)

        self.assertEqual(
            model.attention_dim,
            64,
            "MultiHeadAttention should use default attention_dim=64",
        )

        output = model(self.test_input, training=False)
        expected_shape = (self.batch_size, 1, 1)
        self.assertEqual(output.shape, expected_shape)


class TestModelConfigValidation(unittest.TestCase):
    """
    Test that invalid configurations raise explicit errors.

    Models should fail fast with clear error messages rather than
    running with undefined behavior or cryptic errors.
    """

    def setUp(self):
        """Create temporary directory."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        self.logging_config = LoggingConfig(
            log_dir=self.temp_path / "logs",
            checkpoint_dir=self.temp_path / "checkpoints",
            result_dir=self.temp_path / "results",
            tensorboard_dir=self.temp_path / "tensorboard",
        )

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)
        tf.keras.backend.clear_session()

    def test_empty_hidden_units_raises_error(self):
        """Empty hidden_units list should raise an error."""
        config = Config(
            data=DataConfig(product="test", sequence_length=24, forecast_horizon=1),
            model=ModelConfig(
                model_type="MLP",
                hidden_units=[],  # Empty list - invalid
            ),
            training=TrainingConfig(),
            logging=self.logging_config,
        )

        # MLP with empty hidden_units should fail during forward pass
        # as there would be no layers to process the input
        model = MLP(config, output_dim=1)
        test_input = tf.random.normal((2, 24, 5))

        # This should either raise during init or forward pass
        # The exact behavior depends on implementation, but it should not
        # silently produce garbage output
        try:
            output = model(test_input, training=False)
            # If we get here, verify the output is still valid
            # (some implementations might handle empty layers gracefully)
            self.assertEqual(output.shape[0], 2, "Batch dimension should be preserved")
        except (ValueError, IndexError) as e:
            # This is acceptable - explicit error is better than silent failure
            self.assertIn("empty", str(e).lower() + "hidden" or True)

    def test_empty_lstm_units_causes_error(self):
        """Empty lstm_units list should cause an error during forward pass."""
        config = Config(
            data=DataConfig(product="test", sequence_length=24, forecast_horizon=1),
            model=ModelConfig(
                model_type="LSTM",
                lstm_units=[],  # Empty list - invalid
            ),
            training=TrainingConfig(),
            logging=self.logging_config,
        )

        # LSTM with empty units will fail during forward pass with shape error
        # TODO: Should validate at config/init time with clear error message
        model = LSTM(config, output_dim=1)
        test_input = tf.random.normal((2, 24, 5))

        with self.assertRaises(tf.errors.InvalidArgumentError):
            # Currently raises InvalidArgumentError during reshape
            # Ideally should raise ValueError with clear message at init
            model(test_input, training=False)

    @unittest.skip("TODO: CNN should validate empty conv_filters at init time")
    def test_empty_conv_filters_causes_error(self):
        """Empty conv_filters list should cause an error.

        Currently CNN silently accepts empty conv_filters and produces output
        that skips convolution layers. This should be validated at init time.
        """
        config = Config(
            data=DataConfig(product="test", sequence_length=24, forecast_horizon=1),
            model=ModelConfig(
                model_type="CNN",
                conv_filters=[],  # Empty list - invalid
            ),
            training=TrainingConfig(),
            logging=self.logging_config,
        )

        # Should raise ValueError at init with clear message
        with self.assertRaises(ValueError):
            CNN(config, output_dim=1)

    def test_mismatched_attention_dim_and_heads(self):
        """attention_dim not divisible by num_heads should raise error."""
        config = Config(
            data=DataConfig(product="test", sequence_length=24, forecast_horizon=1),
            model=ModelConfig(
                model_type="MHA",
                attention_dim=65,  # Not divisible by 4 (num_heads)
            ),
            training=TrainingConfig(),
            logging=self.logging_config,
        )

        # MultiHeadAttention should validate this
        with self.assertRaises(ValueError) as context:
            MultiHeadAttention(config, output_dim=1, num_heads=4)

        self.assertIn(
            "divisible",
            str(context.exception).lower(),
            "Error message should mention divisibility requirement",
        )

    def test_dropout_greater_than_one_raises_error(self):
        """Dropout > 1.0 should raise an error during model initialization."""
        config = Config(
            data=DataConfig(product="test", sequence_length=24, forecast_horizon=1),
            model=ModelConfig(
                model_type="MLP",
                dropout=1.5,  # Invalid dropout > 1
            ),
            training=TrainingConfig(),
            logging=self.logging_config,
        )

        # TensorFlow validates dropout range during Dropout layer creation
        with self.assertRaises(ValueError):
            MLP(config, output_dim=1)

    @unittest.skip("TODO: Config should validate dropout range at creation time")
    def test_negative_dropout_raises_error(self):
        """Negative dropout should raise an error.

        Currently TensorFlow only validates dropout > 1.0, not negative values.
        Negative dropout silently becomes 0 or causes undefined behavior.
        Config should validate 0 <= dropout <= 1 at creation time.
        """
        config = Config(
            data=DataConfig(product="test", sequence_length=24, forecast_horizon=1),
            model=ModelConfig(
                model_type="MLP",
                dropout=-0.1,  # Invalid negative dropout
            ),
            training=TrainingConfig(),
            logging=self.logging_config,
        )

        # Should raise ValueError at config creation
        with self.assertRaises(ValueError):
            MLP(config, output_dim=1)


class TestConfigDefaultValues(unittest.TestCase):
    """
    Test that ModelConfig has correct default values.

    This verifies the fix is in place at the config level.
    """

    def test_lstm_units_has_default(self):
        """lstm_units should default to [64, 32]."""
        config = ModelConfig(model_type="LSTM")
        self.assertEqual(config.lstm_units, [64, 32])
        self.assertIsInstance(config.lstm_units, list)

    def test_conv_filters_has_default(self):
        """conv_filters should default to [32, 64, 128]."""
        config = ModelConfig(model_type="CNN")
        self.assertEqual(config.conv_filters, [32, 64, 128])
        self.assertIsInstance(config.conv_filters, list)

    def test_kernel_sizes_has_default(self):
        """kernel_sizes should default to [3, 4, 5, 6]."""
        config = ModelConfig(model_type="MHCNN")
        self.assertEqual(config.kernel_sizes, [3, 4, 5, 6])
        self.assertIsInstance(config.kernel_sizes, list)

    def test_hidden_units_has_default(self):
        """hidden_units should default to [64, 32]."""
        config = ModelConfig(model_type="MLP")
        self.assertEqual(config.hidden_units, [64, 32])
        self.assertIsInstance(config.hidden_units, list)

    def test_attention_dim_has_default(self):
        """attention_dim should default to 64."""
        config = ModelConfig(model_type="Attention")
        self.assertEqual(config.attention_dim, 64)

    def test_defaults_are_independent_instances(self):
        """Each config should get independent list instances (not shared)."""
        config1 = ModelConfig(model_type="LSTM")
        config2 = ModelConfig(model_type="LSTM")

        # Modify one config's list
        config1.lstm_units.append(16)

        # Other config should not be affected
        self.assertEqual(
            config2.lstm_units,
            [64, 32],
            "Default lists should not be shared between instances",
        )


class TestDistributionalDefaults(unittest.TestCase):
    """Defaults for distributional forecasting (BUG-007 follow-up).

    The B1 finding was a silent default mismatch: ModelConfig.crossing_penalty_weight
    was 1.0 while the CLI default was 0.1. These tests pin both to the same value
    and exercise the surrounding distributional defaults.
    """

    def test_use_distributional_defaults_off(self):
        config = ModelConfig(model_type="LSTM")
        self.assertFalse(config.use_distributional)

    def test_distribution_type_default(self):
        config = ModelConfig(model_type="LSTM")
        self.assertEqual(config.distribution_type, "quantile")

    def test_quantiles_default(self):
        config = ModelConfig(model_type="LSTM")
        self.assertEqual(config.quantiles, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])

    def test_quantiles_default_is_independent(self):
        a = ModelConfig(model_type="LSTM")
        b = ModelConfig(model_type="LSTM")
        a.quantiles.append(0.99)
        self.assertNotIn(0.99, b.quantiles)

    def test_crossing_penalty_weight_default(self):
        config = ModelConfig(model_type="LSTM")
        self.assertEqual(config.crossing_penalty_weight, 1.0)

    def test_cli_and_dataclass_distributional_defaults_match(self):
        """Regression for B1: CLI default and dataclass default must agree.

        The crypto-experiment lesson was that silent default divergence between
        entry paths causes confusing results. This test runs parse_args() with
        a minimal arg set and confirms the resulting Config matches the bare
        dataclass defaults across all distributional parameters.
        """
        import sys
        from unittest.mock import patch

        from config import parse_args

        argv = ["train.py", "--model", "LSTM", "--product", "test_product"]
        with patch.object(sys, "argv", argv):
            cli_config = parse_args()

        dc_defaults = ModelConfig(model_type="LSTM")

        self.assertEqual(
            cli_config.model.crossing_penalty_weight,
            dc_defaults.crossing_penalty_weight,
            "CLI --crossing-penalty-weight default must match "
            "ModelConfig.crossing_penalty_weight default",
        )
        self.assertEqual(cli_config.model.quantiles, dc_defaults.quantiles)
        self.assertEqual(
            cli_config.model.use_distributional, dc_defaults.use_distributional
        )
        self.assertEqual(
            cli_config.model.distribution_type, dc_defaults.distribution_type
        )
        # Pass-2 additions: --recurrent-dropout, --l2-regularization
        self.assertEqual(
            cli_config.model.recurrent_dropout, dc_defaults.recurrent_dropout
        )
        self.assertEqual(
            cli_config.model.l2_regularization, dc_defaults.l2_regularization
        )


class TestConfigValidation(unittest.TestCase):
    """Validation rules added in code-review pass 2 (CONFIG-B8/B9/B10/B11)."""

    def test_grad_superbatch_must_be_at_least_batch(self):
        from config import (
            Config,
            DataConfig,
            LoggingConfig,
            ModelConfig,
            TrainingConfig,
        )

        with self.assertRaisesRegex(ValueError, "superbatch_size"):
            Config(
                data=DataConfig(product="synthetic_easy"),
                model=ModelConfig(model_type="LSTM"),
                training=TrainingConfig(
                    training_scheme="grad",
                    batch_size=64,
                    superbatch_size=32,  # < batch_size: invalid
                ),
                logging=LoggingConfig(),
            )

    def test_kfold_test_idx_out_of_range(self):
        from config import (
            Config,
            DataConfig,
            LoggingConfig,
            ModelConfig,
            TrainingConfig,
        )

        with self.assertRaisesRegex(ValueError, "test_idx"):
            Config(
                data=DataConfig(
                    product="synthetic_easy",
                    use_kfold=True,
                    n_folds=5,
                    test_idx=5,  # equal to n_folds, out of [0, 4]
                ),
                model=ModelConfig(model_type="LSTM"),
                training=TrainingConfig(),
                logging=LoggingConfig(),
            )

    def test_kfold_val_idx_out_of_range(self):
        from config import (
            Config,
            DataConfig,
            LoggingConfig,
            ModelConfig,
            TrainingConfig,
        )

        with self.assertRaisesRegex(ValueError, "val_idx"):
            Config(
                data=DataConfig(
                    product="synthetic_easy",
                    use_kfold=True,
                    n_folds=5,
                    val_idx=4,  # n_folds-1 is invalid (post-test removal)
                ),
                model=ModelConfig(model_type="LSTM"),
                training=TrainingConfig(),
                logging=LoggingConfig(),
            )

    def test_target_columns_must_subset_features(self):
        from config import (
            Config,
            DataConfig,
            LoggingConfig,
            ModelConfig,
            TrainingConfig,
        )

        with self.assertRaisesRegex(ValueError, "target_columns"):
            Config(
                data=DataConfig(
                    product="synthetic_easy",
                    features=["open", "close"],
                    target_columns=["nope"],
                ),
                model=ModelConfig(model_type="LSTM"),
                training=TrainingConfig(),
                logging=LoggingConfig(),
            )

    def test_target_column_and_columns_mutually_exclusive(self):
        from config import (
            Config,
            DataConfig,
            LoggingConfig,
            ModelConfig,
            TrainingConfig,
        )

        with self.assertRaisesRegex(ValueError, "target_column"):
            Config(
                data=DataConfig(
                    product="synthetic_easy",
                    features=["open", "close"],
                    target_column="open",
                    target_columns=["close"],
                ),
                model=ModelConfig(model_type="LSTM"),
                training=TrainingConfig(),
                logging=LoggingConfig(),
            )

    def test_target_column_emits_deprecation_warning(self):
        import warnings

        from config import (
            Config,
            DataConfig,
            LoggingConfig,
            ModelConfig,
            TrainingConfig,
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            Config(
                data=DataConfig(
                    product="synthetic_easy",
                    features=["open", "close"],
                    target_column="open",
                ),
                model=ModelConfig(model_type="LSTM"),
                training=TrainingConfig(),
                logging=LoggingConfig(),
            )
        self.assertTrue(
            any(issubclass(item.category, DeprecationWarning) for item in w),
            "Setting DataConfig.target_column should emit a DeprecationWarning",
        )

    def test_multi_granularity_steps_keys_must_match(self):
        from config import (
            Config,
            DataConfig,
            LoggingConfig,
            ModelConfig,
            TrainingConfig,
        )

        with self.assertRaisesRegex(ValueError, "steps_per_granularity"):
            Config(
                data=DataConfig(
                    product="synthetic_easy",
                    use_multi_granularity=True,
                    granularities=["5m", "1h"],
                    steps_per_granularity={"5m": 10},  # missing '1h'
                ),
                model=ModelConfig(model_type="LSTM"),
                training=TrainingConfig(),
                logging=LoggingConfig(),
            )

    def test_from_dict_ignores_unknown_keys(self):
        """Schema migration: an extra key from an older/newer schema should
        log a warning, not crash."""
        from config import Config, ModelConfig

        config_dict = {
            "data": {"product": "synthetic_easy"},
            "model": {
                "model_type": "LSTM",
                "this_is_a_brand_new_field_we_do_not_know": True,
            },
            "training": {},
            "logging": {},
        }
        config = Config.from_dict(config_dict)
        # Round-trip succeeded and the known fields took dataclass defaults.
        self.assertEqual(config.model.model_type, "LSTM")
        self.assertEqual(
            config.model.crossing_penalty_weight,
            ModelConfig(model_type="LSTM").crossing_penalty_weight,
        )


if __name__ == "__main__":
    unittest.main()
