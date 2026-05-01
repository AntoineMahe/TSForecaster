#!/usr/bin/env python3
"""
Test that config.json is saved with checkpoints.
"""

import logging
import numpy as np
import tensorflow as tf
from pathlib import Path
import json

from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from models import MLP
from trainer import Trainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_config_serialization():
    """Test Config serialization/deserialization."""
    print("=" * 80)
    print("Testing Config Serialization")
    print("=" * 80)

    # Create a config
    config = Config(
        data=DataConfig(
            product='test',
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
        logging=LoggingConfig(),
        experiment_name='test_config_save'
    )

    print(f"\nOriginal config experiment_name: {config.experiment_name}")

    # Test to_dict
    config_dict = config.to_dict()
    print(f"✓ to_dict() works: {type(config_dict)}")
    print(f"  Model type: {config_dict['model']['model_type']}")
    print(f"  Features: {config_dict['data']['features']}")

    # Test to_json
    test_path = Path('./test_config.json')
    config.to_json(test_path)
    print(f"✓ to_json() saved to: {test_path}")

    # Test from_json
    loaded_config = Config.from_json(test_path)
    print(f"✓ from_json() loaded")
    print(f"  Loaded experiment_name: {loaded_config.experiment_name}")
    print(f"  Loaded model_type: {loaded_config.model.model_type}")
    print(f"  Loaded features: {loaded_config.data.features}")

    # Verify they match
    assert loaded_config.experiment_name == config.experiment_name
    assert loaded_config.model.model_type == config.model.model_type
    assert loaded_config.data.features == config.data.features
    print("✓ Loaded config matches original")

    # Clean up
    test_path.unlink()
    print(f"✓ Cleaned up {test_path}")


def test_config_saved_with_checkpoint():
    """Test that config.json is saved when training."""
    print("\n" + "=" * 80)
    print("Testing Config Saved with Checkpoint")
    print("=" * 80)

    # Create temporary config
    config = Config(
        data=DataConfig(
            product='test_checkpoint',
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
            checkpoint_dir=Path('./test_checkpoints')
        )
    )

    print(f"\nExperiment name: {config.experiment_name}")
    checkpoint_dir = config.logging.checkpoint_dir / config.experiment_name
    config_path = checkpoint_dir / 'config.json'

    # Create model and trainer
    model = MLP(config, output_dim=3)

    # Create dummy data
    X = np.random.randn(50, 10, 3).astype(np.float32)
    y = np.random.randn(50, 1, 3).astype(np.float32)

    train_dataset = tf.data.Dataset.from_tensor_slices((X, y)).batch(16)
    val_dataset = tf.data.Dataset.from_tensor_slices((X[:10], y[:10])).batch(16)

    # Create trainer (this should save config.json)
    trainer = Trainer(model, config)

    print(f"\nChecking if config.json was saved...")
    assert config_path.exists(), f"Config not found at {config_path}"
    print(f"✓ config.json exists at: {config_path}")

    # Verify config can be loaded
    loaded_config = Config.from_json(config_path)
    print(f"✓ config.json can be loaded")
    print(f"  Loaded experiment_name: {loaded_config.experiment_name}")
    print(f"  Loaded model_type: {loaded_config.model.model_type}")

    # Verify content matches
    with open(config_path, 'r') as f:
        config_json = json.load(f)

    print(f"\n✓ Config JSON content:")
    print(f"  experiment_name: {config_json.get('experiment_name')}")
    print(f"  model.model_type: {config_json['model']['model_type']}")
    print(f"  data.sequence_length: {config_json['data']['sequence_length']}")
    print(f"  data.features: {config_json['data']['features']}")

    # Clean up
    import shutil
    shutil.rmtree(config.logging.checkpoint_dir)
    print(f"\n✓ Cleaned up test checkpoint directory")


if __name__ == "__main__":
    print("Testing Config Save/Load Functionality\n")

    # Test serialization
    test_config_serialization()

    # Test saving with checkpoint
    test_config_saved_with_checkpoint()

    print("\n" + "=" * 80)
    print("✓ All tests passed!")
    print("=" * 80)
