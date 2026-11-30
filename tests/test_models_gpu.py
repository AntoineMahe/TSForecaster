#!/usr/bin/env python3
"""
GPU-specific tests for model architectures.

These tests verify that models work correctly on GPU with CUDA/cuDNN.
Run separately from unit tests to avoid GPU memory issues.

Usage:
    docker compose exec tsforecastertraining python3 tests/test_models_gpu.py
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
from models import CNN, GRU, LSTM, MLP, Attention  # noqa: E402

# Skip the entire GPU suite when no GPU is visible to TensorFlow rather than
# letting individual tests fail with cryptic device-placement errors.
_HAS_GPU = bool(tf.config.list_physical_devices("GPU"))
_REQUIRES_GPU = unittest.skipUnless(_HAS_GPU, "No GPU available — skipping GPU tests")


@_REQUIRES_GPU
class TestGPUAvailability(unittest.TestCase):
    """Test GPU availability and configuration."""

    def test_gpu_available(self):
        """Test that GPU is available."""
        gpus = tf.config.list_physical_devices("GPU")
        self.assertGreater(len(gpus), 0, "No GPU found - these tests require GPU")
        print(f"\n✅ Found {len(gpus)} GPU(s): {gpus}")

    def test_gpu_memory_growth(self):
        """Test GPU memory growth is enabled (or already initialized)."""
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            return
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                # Once any earlier test has used the GPU,
                # set_memory_growth raises "Physical devices cannot be
                # modified after being initialized". Either growth was set
                # earlier or the device is already in use — both are
                # acceptable for this smoke test.
                if "after being initialized" not in str(exc):
                    raise
        print("✅ GPU memory growth enabled (or device already initialized)")


@_REQUIRES_GPU
class TestModelsOnGPU(unittest.TestCase):
    """Test that all models work correctly on GPU."""

    @classmethod
    def setUpClass(cls):
        """Setup GPU memory growth."""
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(f"GPU setup error: {e}")

    def setUp(self):
        """Create temporary directory for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self):
        """Clean up."""
        shutil.rmtree(self.temp_dir)
        # Clear GPU memory
        tf.keras.backend.clear_session()

    def test_mlp_on_gpu(self):
        """Test MLP forward pass on GPU."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=12, forecast_horizon=1
            ),
            model=ModelConfig(model_type="MLP", hidden_units=[64, 32]),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        with tf.device("/GPU:0"):
            model = MLP(config, output_dim=config.data.get_num_outputs())
            x = tf.random.normal((4, 12, 5))
            output = model(x, training=False)

            # Verify output is on GPU
            self.assertTrue(output.device.endswith("GPU:0"))
            self.assertEqual(output.shape, (4, 1, config.data.get_num_outputs()))
            print("✅ MLP works on GPU")

    def test_cnn_on_gpu(self):
        """Test CNN forward pass on GPU."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="CNN", conv_filters=[32, 64], hidden_units=[32]
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        with tf.device("/GPU:0"):
            model = CNN(config, output_dim=config.data.get_num_outputs())
            x = tf.random.normal((4, 24, 5))
            output = model(x, training=False)

            self.assertTrue(output.device.endswith("GPU:0"))
            self.assertEqual(output.shape, (4, 1, config.data.get_num_outputs()))
            print("✅ CNN works on GPU")

    def test_lstm_on_gpu(self):
        """Test LSTM forward pass on GPU with cuDNN.

        Note: LSTM uses external dropout layers instead of internal dropout
        to maintain cuDNN compatibility for GPU acceleration.
        """
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="LSTM",
                lstm_units=[64, 32],
                hidden_units=[32],
                dropout=0.0,  # No dropout for cuDNN compatibility
                recurrent_dropout=0.0,
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        with tf.device("/GPU:0"):
            model = LSTM(config, output_dim=config.data.get_num_outputs())
            x = tf.random.normal((4, 24, 5))

            # Test inference
            output = model(x, training=False)
            self.assertTrue(output.device.endswith("GPU:0"))
            self.assertEqual(output.shape, (4, 1, config.data.get_num_outputs()))

            # Test training mode (uses cuDNN)
            output_train = model(x, training=True)
            self.assertEqual(output_train.shape, (4, 1, config.data.get_num_outputs()))

            print("✅ LSTM works on GPU with cuDNN")

    def test_gru_on_gpu(self):
        """Test GRU forward pass on GPU with cuDNN.

        Note: GRU uses external dropout layers instead of internal dropout
        to maintain cuDNN compatibility for GPU acceleration.
        """
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="GRU",
                lstm_units=[64, 32],
                hidden_units=[32],
                dropout=0.0,
                recurrent_dropout=0.0,
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        with tf.device("/GPU:0"):
            model = GRU(config, output_dim=config.data.get_num_outputs())
            x = tf.random.normal((4, 24, 5))

            # Test inference
            output = model(x, training=False)
            self.assertTrue(output.device.endswith("GPU:0"))
            self.assertEqual(output.shape, (4, 1, config.data.get_num_outputs()))

            # Test training mode (uses cuDNN)
            output_train = model(x, training=True)
            self.assertEqual(output_train.shape, (4, 1, config.data.get_num_outputs()))

            print("✅ GRU works on GPU with cuDNN")

    def test_attention_on_gpu(self):
        """Test Attention forward pass on GPU."""
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="Attention", attention_dim=64, hidden_units=[32]
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        with tf.device("/GPU:0"):
            model = Attention(config, output_dim=config.data.get_num_outputs())
            x = tf.random.normal((4, 24, 5))
            output = model(x, training=False)

            self.assertTrue(output.device.endswith("GPU:0"))
            self.assertEqual(output.shape, (4, 1, config.data.get_num_outputs()))
            print("✅ Attention works on GPU")

    def test_gradient_computation_on_gpu(self):
        """Test that gradients can be computed on GPU."""
        # Use CNN instead of LSTM to avoid cuDNN issues
        config = Config(
            data=DataConfig(
                product="btc_eur_5m", sequence_length=24, forecast_horizon=1
            ),
            model=ModelConfig(
                model_type="CNN", conv_filters=[32, 64], hidden_units=[32], dropout=0.0
            ),
            training=TrainingConfig(),
            logging=LoggingConfig(
                log_dir=self.temp_path / "logs",
                checkpoint_dir=self.temp_path / "checkpoints",
                result_dir=self.temp_path / "results",
                tensorboard_dir=self.temp_path / "tensorboard",
            ),
        )

        with tf.device("/GPU:0"):
            num_outputs = config.data.get_num_outputs()
            model = CNN(config, output_dim=num_outputs)
            x = tf.random.normal((4, 24, 5))
            y_true = tf.random.normal((4, 1, num_outputs))

            with tf.GradientTape() as tape:
                y_pred = model(x, training=True)
                loss = tf.reduce_mean(tf.square(y_true - y_pred))

            gradients = tape.gradient(loss, model.trainable_variables)

            # Verify gradients exist and are on GPU
            for grad in gradients:
                self.assertIsNotNone(grad)
                self.assertTrue(grad.device.endswith("GPU:0"))

            print("✅ Gradient computation works on GPU")

    def test_mixed_precision(self):
        """Test mixed precision training on GPU."""
        # Enable mixed precision
        policy = tf.keras.mixed_precision.Policy("mixed_float16")
        tf.keras.mixed_precision.set_global_policy(policy)

        try:
            config = Config(
                data=DataConfig(
                    product="btc_eur_5m", sequence_length=24, forecast_horizon=1
                ),
                model=ModelConfig(
                    model_type="CNN", conv_filters=[32, 64], hidden_units=[32]
                ),
                training=TrainingConfig(),
                logging=LoggingConfig(
                    log_dir=self.temp_path / "logs",
                    checkpoint_dir=self.temp_path / "checkpoints",
                    result_dir=self.temp_path / "results",
                    tensorboard_dir=self.temp_path / "tensorboard",
                ),
            )

            with tf.device("/GPU:0"):
                num_outputs = config.data.get_num_outputs()
                model = CNN(config, output_dim=num_outputs)
                x = tf.random.normal((4, 24, 5))
                output = model(x, training=True)

                # With mixed_float16, output is float16 (computations in float16)
                # Loss computation should still work correctly
                self.assertIn(output.dtype, [tf.float16, tf.float32])
                self.assertEqual(output.shape, (4, 1, num_outputs))

                # Verify we can compute loss (which requires float32)
                y_true = tf.cast(tf.random.normal((4, 1, num_outputs)), tf.float32)
                output_f32 = tf.cast(output, tf.float32)
                loss = tf.reduce_mean(tf.square(y_true - output_f32))
                self.assertEqual(loss.dtype, tf.float32)

                print("✅ Mixed precision works on GPU")

        finally:
            # Reset to default policy
            tf.keras.mixed_precision.set_global_policy("float32")


if __name__ == "__main__":
    print("=" * 70)
    print("GPU-Specific Model Tests")
    print("=" * 70)
    print("\nThese tests verify models work correctly on GPU with CUDA/cuDNN")
    print("Make sure you're running inside Docker with GPU support enabled")
    print("\n" + "=" * 70 + "\n")

    # Check GPU availability first
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("⚠️  WARNING: No GPU detected!")
        print("These tests require GPU. Skipping...")
        sys.exit(0)

    unittest.main(verbosity=2)
