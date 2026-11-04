#!/usr/bin/env python3
"""
Test batch prediction endpoint.

Demonstrates efficiency gains from batch inference.
"""

import logging
import shutil
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi.testclient import TestClient

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from inference_server import app
from models import MLP
from trainer import Trainer

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def create_test_model():
    """Create and train a test model."""
    print("Creating test model...")

    config = Config(
        data=DataConfig(
            product="batch_test",
            source_type="synthetic",
            sequence_length=10,
            forecast_horizon=1,
            features=["f1", "f2", "f3"],
        ),
        model=ModelConfig(
            model_type="MLP", hidden_units=[32, 16], dropout=0.1, activation="relu"
        ),
        training=TrainingConfig(epochs=1, batch_size=16),
        logging=LoggingConfig(checkpoint_dir=Path("./test_batch_checkpoints")),
    )

    model = MLP(config, output_dim=3)

    X = np.random.randn(50, 10, 3).astype(np.float32)
    y = np.random.randn(50, 1, 3).astype(np.float32)

    train_dataset = tf.data.Dataset.from_tensor_slices((X, y)).batch(16)
    val_dataset = tf.data.Dataset.from_tensor_slices((X[:10], y[:10])).batch(16)

    trainer = Trainer(model, config)
    trainer.train(train_dataset, val_dataset)

    print(f"✓ Model created: {config.experiment_name}")
    return config


def test_batch_vs_individual():
    """Compare batch prediction vs individual predictions."""
    # TF32 matmul (default on Ampere+ GPUs) makes batched and single-sample
    # kernels differ at ~1e-3; disable it so the check tests batching logic.
    tf.config.experimental.enable_tensor_float_32_execution(False)
    print("\n" + "=" * 80)
    print("Testing Batch Prediction Efficiency")
    print("=" * 80)

    config = create_test_model()
    client = TestClient(app)

    # Load model
    print("\n1. Loading model...")
    load_response = client.post(
        "/load_model",
        params={
            "experiment_name": config.experiment_name,
            "checkpoint_dir": str(config.logging.checkpoint_dir),
        },
    )
    assert load_response.status_code == 200
    print(f"✓ Model loaded: {load_response.json()['model_type']}")

    # Generate test data
    batch_size = 10
    test_sequences = np.random.randn(batch_size, 10, 3).tolist()

    print(f"\n2. Comparing individual vs batch predictions ({batch_size} samples)...")

    # Method 1: Individual predictions
    print("\n  Method 1: Individual predictions (calling /predict 10 times)")
    individual_start = time.time()
    individual_results = []

    for _, sequence in enumerate(test_sequences):
        response = client.post(
            "/predict", json={"input_sequence": sequence, "denormalize": False}
        )
        assert response.status_code == 200
        individual_results.append(response.json()["predictions"])

    individual_time = time.time() - individual_start
    print(f"  ✓ Individual predictions completed: {individual_time * 1000:.2f}ms total")

    # Method 2: Batch prediction
    print("\n  Method 2: Batch prediction (single /predict_batch call)")
    batch_start = time.time()

    batch_response = client.post(
        "/predict_batch", json={"input_sequences": test_sequences, "denormalize": False}
    )

    batch_time = time.time() - batch_start
    assert batch_response.status_code == 200

    batch_data = batch_response.json()
    print(f"  ✓ Batch prediction completed: {batch_time * 1000:.2f}ms total")
    print(f"    - Batch size: {batch_data['batch_size']}")
    print(f"    - Inference time: {batch_data['inference_time_ms']:.2f}ms")
    print(f"    - Avg per sample: {batch_data['avg_inference_time_ms']:.2f}ms")

    # Compare results
    print("\n3. Performance comparison:")
    speedup = individual_time / batch_time
    print(
        f"  Individual: {individual_time * 1000:.2f}ms "
        f"({individual_time * 1000 / batch_size:.2f}ms per sample)"
    )
    print(
        f"  Batch:      {batch_time * 1000:.2f}ms "
        f"({batch_data['avg_inference_time_ms']:.2f}ms per sample)"
    )
    print(f"  Speedup:    {speedup:.2f}x faster! 🚀")

    # Verify results match
    batch_results = batch_data["predictions"]
    for i in range(batch_size):
        np.testing.assert_allclose(
            individual_results[i],
            batch_results[i],
            rtol=1e-5,
            atol=1e-6,  # float32 rounding on near-zero outputs (~6e-8 seen)
            err_msg=f"Results don't match for sample {i}",
        )
    print("  ✓ Results verified: batch and individual predictions match")

    # Clean up
    print("\n4. Cleaning up...")
    shutil.rmtree(config.logging.checkpoint_dir)
    print("✓ Test checkpoint directory removed")

    print("\n" + "=" * 80)
    print("✓ Batch prediction test passed!")
    print("=" * 80)
    print("\nKey benefits:")
    print(f"  - {speedup:.1f}x faster than individual predictions")
    print("  - Single API call for multiple predictions")
    print("  - Better GPU utilization")
    print("  - Lower network overhead")


if __name__ == "__main__":
    # Reset global inference engine
    import inference_server

    inference_server.inference_engine = None

    test_batch_vs_individual()
