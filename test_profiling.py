#!/usr/bin/env python3
"""
Quick test to demonstrate inference profiling.

Shows timing information for model loading, single prediction, and sequence prediction.
"""

import logging
import numpy as np
from pathlib import Path

from inference_engine import InferenceEngine
from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig

# Setup logging to show INFO and DEBUG messages
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Test inference profiling."""
    print("=" * 80)
    print("Testing Inference Profiling")
    print("=" * 80)

    # Find a checkpoint
    checkpoint_dir = Path("./checkpoints")
    checkpoints = sorted(checkpoint_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)

    if not checkpoints:
        print("❌ No checkpoints found")
        return

    experiment_name = checkpoints[0].name
    print(f"\nUsing checkpoint: {experiment_name}")

    # Parse model type from experiment name
    model_type = experiment_name.split('_')[0]

    # Create config
    config = Config(
        data=DataConfig(
            product='test',
            source_type='synthetic',
            sequence_length=12,
            forecast_horizon=1,
            features=['f1', 'f2', 'f3', 'f4', 'f5'],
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

    print("\n" + "=" * 80)
    print("1. Loading Model (with timing)")
    print("=" * 80)

    checkpoint_path = checkpoint_dir / experiment_name / experiment_name
    engine = InferenceEngine(
        checkpoint_path=checkpoint_path,
        config=config,
        normalization_params={
            'mean': np.zeros(5),
            'std': np.ones(5)
        }
    )

    print("\n" + "=" * 80)
    print("2. Single Prediction (with timing)")
    print("=" * 80)

    test_input = np.random.randn(12, 5).astype(np.float32)
    print(f"\nInput shape: {test_input.shape}")

    prediction = engine.predict(test_input, denormalize=False)
    print(f"Output shape: {prediction.shape}")
    print(f"Prediction: {prediction}")

    print("\n" + "=" * 80)
    print("3. Sequence Prediction (with timing)")
    print("=" * 80)

    print(f"\nPredicting 10 steps ahead...")
    seq_prediction = engine.predict_sequence(
        initial_input=test_input,
        num_steps=10,
        denormalize=False
    )
    print(f"Output shape: {seq_prediction.shape}")

    print("\n" + "=" * 80)
    print("4. Batch Prediction (with timing)")
    print("=" * 80)

    batch_input = np.random.randn(5, 12, 5).astype(np.float32)
    print(f"\nBatch input shape: {batch_input.shape}")

    batch_prediction = engine.predict(batch_input, denormalize=False)
    print(f"Batch output shape: {batch_prediction.shape}")

    print("\n" + "=" * 80)
    print("✓ Profiling test complete!")
    print("=" * 80)
    print("\nCheck the logs above for timing information:")
    print("  - Model loading time (seconds)")
    print("  - Prediction inference time (milliseconds)")
    print("  - Prediction total time (milliseconds)")
    print("  - Sequence prediction average step time (milliseconds)")


if __name__ == "__main__":
    main()
