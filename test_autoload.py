#!/usr/bin/env python3
"""
Test automatic config loading from checkpoints.
"""

import logging
import numpy as np
import tensorflow as tf
from pathlib import Path
import shutil

from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from models import MLP
from trainer import Trainer
from inference_engine import InferenceEngine

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Test automatic config loading."""
    print("=" * 80)
    print("Testing Automatic Config Loading")
    print("=" * 80)

    # Create a temporary checkpoint with config.json
    print("\n1. Creating a temporary model with config.json...")

    config = Config(
        data=DataConfig(
            product='autoload_test',
            source_type='synthetic',
            sequence_length=10,
            forecast_horizon=1,
            features=['f1', 'f2', 'f3'],
        ),
        model=ModelConfig(
            model_type='MLP',
            hidden_units=[32, 16],
            dropout=0.1,
            activation='relu'
        ),
        training=TrainingConfig(epochs=1, batch_size=16),
        logging=LoggingConfig(
            checkpoint_dir=Path('./test_autoload_checkpoints')
        )
    )

    print(f"  Experiment name: {config.experiment_name}")

    # Create and train model
    model = MLP(config, output_dim=3)

    X = np.random.randn(50, 10, 3).astype(np.float32)
    y = np.random.randn(50, 1, 3).astype(np.float32)

    train_dataset = tf.data.Dataset.from_tensor_slices((X, y)).batch(16)
    val_dataset = tf.data.Dataset.from_tensor_slices((X[:10], y[:10])).batch(16)

    # Create trainer (this saves config.json)
    trainer = Trainer(model, config)

    # Train for 1 epoch to create checkpoint
    trainer.train(train_dataset, val_dataset)

    print(f"✓ Model trained and config.json created")

    # Verify config.json exists
    config_path = config.logging.checkpoint_dir / config.experiment_name / 'config.json'
    assert config_path.exists(), f"Config not saved at {config_path}"
    print(f"✓ config.json exists at: {config_path}")

    print("\n2. Testing InferenceEngine.from_experiment() auto-loading...")

    # Load using auto-loading (no manual config needed!)
    engine = InferenceEngine.from_experiment(
        experiment_name=config.experiment_name,
        checkpoint_dir=str(config.logging.checkpoint_dir),
        normalization_params={
            'mean': np.zeros(3),
            'std': np.ones(3)
        }
    )

    print(f"✓ Model auto-loaded successfully!")
    print(f"  Model type: {engine.config.model.model_type}")
    print(f"  Product: {engine.config.data.product}")
    print(f"  Features: {engine.config.data.features}")
    print(f"  Hidden units: {engine.config.model.hidden_units}")

    # Test prediction
    print("\n3. Testing prediction with auto-loaded model...")
    test_input = np.random.randn(10, 3).astype(np.float32)
    prediction = engine.predict(test_input, denormalize=False)

    print(f"✓ Prediction successful!")
    print(f"  Input shape: {test_input.shape}")
    print(f"  Output shape: {prediction.shape}")

    # Clean up
    print("\n4. Cleaning up...")
    shutil.rmtree(config.logging.checkpoint_dir)
    print(f"✓ Test checkpoint directory removed")

    print("\n" + "=" * 80)
    print("✓ Automatic config loading test passed!")
    print("=" * 80)
    print("\nKey improvements:")
    print("  - No need to manually pass config_dict")
    print("  - Just provide experiment_name and checkpoint_dir")
    print("  - Config is automatically loaded from config.json")


if __name__ == "__main__":
    main()
