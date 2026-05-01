#!/usr/bin/env python3
"""
Test script for inference engine and server.

Tests both local InferenceEngine and REST API server.
"""

import numpy as np
import sys
from pathlib import Path

from inference_engine import InferenceEngine
from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig


def test_local_inference():
    """Test InferenceEngine locally."""
    print("=" * 80)
    print("Testing Local InferenceEngine")
    print("=" * 80)

    # Find a recent checkpoint
    checkpoint_dir = Path("./checkpoints")
    if not checkpoint_dir.exists():
        print("❌ No checkpoints directory found")
        return False

    # Get most recent checkpoint
    checkpoints = sorted(checkpoint_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not checkpoints:
        print("❌ No checkpoints found")
        return False

    experiment_name = checkpoints[0].name
    print(f"Using checkpoint: {experiment_name}")

    # Parse experiment name to get model type and product
    # Format: {MODEL}_{PRODUCT}_{TIMESTAMP}
    parts = experiment_name.split('_')
    model_type = parts[0]
    product = '_'.join(parts[1:-2]) if len(parts) > 3 else parts[1]

    print(f"  Model type: {model_type}")
    print(f"  Product: {product}")

    # Create config (simplified for testing)
    config = Config(
        data=DataConfig(
            product=product,
            source_type='synthetic',
            sequence_length=12,
            forecast_horizon=1,
        ),
        model=ModelConfig(
            model_type=model_type,
            hidden_units=[64, 32],
            dropout=0.1,
            activation='relu'
        ),
        training=TrainingConfig(epochs=1, batch_size=32),
        logging=LoggingConfig()
    )

    # Create inference engine
    try:
        checkpoint_path = checkpoint_dir / experiment_name / experiment_name
        engine = InferenceEngine(
            checkpoint_path=checkpoint_path,
            config=config,
            normalization_params={
                'mean': np.zeros(5),
                'std': np.ones(5)
            }
        )

        print("✓ Model loaded successfully")

        # Test prediction
        print("\nTesting prediction...")
        test_input = np.random.randn(12, 5).astype(np.float32)
        prediction = engine.predict(test_input, denormalize=False)

        print(f"  Input shape: {test_input.shape}")
        print(f"  Output shape: {prediction.shape}")
        print(f"  Prediction: {prediction}")
        print("✓ Prediction successful")

        # Test sequence prediction
        print("\nTesting sequence prediction...")
        seq_prediction = engine.predict_sequence(
            initial_input=test_input,
            num_steps=5,
            denormalize=False
        )

        print(f"  Sequence output shape: {seq_prediction.shape}")
        print("✓ Sequence prediction successful")

        print("\n✓ Local inference engine working!")
        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_api_server():
    """Test REST API server."""
    print("\n" + "=" * 80)
    print("Testing REST API Server")
    print("=" * 80)

    try:
        import requests
    except ImportError:
        print("❌ requests library not installed")
        print("   Install with: pip install requests")
        return False

    base_url = "http://localhost:8000"

    # Test health endpoint
    print(f"\nTesting health endpoint: {base_url}/health")
    try:
        response = requests.get(f"{base_url}/health", timeout=5.0)
        if response.status_code == 200:
            health = response.json()
            print(f"✓ Server is healthy: {health}")

            if not health['model_loaded']:
                print("⚠️  No model loaded on server")
                print("   You'll need to load a model first with POST /load_model")
                return True  # Server is running, just no model loaded
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False

    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to server at {base_url}")
        print("   Start server with: docker compose up inference")
        print("   Or run locally: python inference_server.py")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

    print("\n✓ API server is running!")
    return True


if __name__ == "__main__":
    print("Testing Forcast Inference System\n")

    # Test local inference engine
    local_ok = test_local_inference()

    # Test API server
    api_ok = test_api_server()

    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    print(f"Local InferenceEngine: {'✓ PASS' if local_ok else '❌ FAIL'}")
    print(f"REST API Server: {'✓ PASS' if api_ok else '❌ FAIL'}")

    if local_ok and api_ok:
        print("\n✓ All tests passed!")
        sys.exit(0)
    else:
        print("\n❌ Some tests failed")
        sys.exit(1)
