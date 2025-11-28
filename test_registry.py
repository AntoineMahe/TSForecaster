#!/usr/bin/env python3
"""
Test the model registry system.

Demonstrates:
- Registering model versions
- Promoting models through stages
- A/B testing with traffic weights
- Comparing versions
"""

import logging
import numpy as np
import tensorflow as tf
from pathlib import Path
import shutil

from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from models import MLP
from trainer import Trainer
from model_registry import ModelRegistry, ModelMetrics, DeploymentStage

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def train_model(config):
    """Quick model training for testing."""
    model = MLP(config, output_dim=3)

    X = np.random.randn(50, 10, 3).astype(np.float32)
    y = np.random.randn(50, 1, 3).astype(np.float32)

    train_dataset = tf.data.Dataset.from_tensor_slices((X, y)).batch(16)
    val_dataset = tf.data.Dataset.from_tensor_slices((X[:10], y[:10])).batch(16)

    trainer = Trainer(model, config)
    trainer.train(train_dataset, val_dataset)

    return config.experiment_name


def main():
    """Test model registry."""
    print("=" * 80)
    print("Testing Model Registry")
    print("=" * 80)

    # Initialize registry
    registry_dir = Path('./test_model_registry')
    if registry_dir.exists():
        shutil.rmtree(registry_dir)

    registry = ModelRegistry(registry_dir)
    print(f"\n✓ Registry initialized at: {registry_dir}")

    # Create test checkpoints directory
    checkpoint_dir = Path('./test_registry_checkpoints')
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)

    print("\n" + "=" * 80)
    print("1. Training Multiple Model Versions")
    print("=" * 80)

    # Train version 1 (baseline)
    print("\n  Training v1 (baseline)...")
    config_v1 = Config(
        data=DataConfig(
            product='registry_test',
            source_type='synthetic',
            sequence_length=10,
            forecast_horizon=1,
            features=['f1', 'f2', 'f3'],
        ),
        model=ModelConfig(
            model_type='MLP',
            hidden_units=[32, 16],
            dropout=0.1,
        ),
        training=TrainingConfig(epochs=1, batch_size=16),
        logging=LoggingConfig(checkpoint_dir=checkpoint_dir)
    )
    exp_name_v1 = train_model(config_v1)
    print(f"  ✓ Trained: {exp_name_v1}")

    # Train version 2 (larger network)
    print("\n  Training v2 (larger network)...")
    config_v2 = Config(
        data=DataConfig(
            product='registry_test',
            source_type='synthetic',
            sequence_length=10,
            forecast_horizon=1,
            features=['f1', 'f2', 'f3'],
        ),
        model=ModelConfig(
            model_type='MLP',
            hidden_units=[64, 32, 16],  # Larger
            dropout=0.1,
        ),
        training=TrainingConfig(epochs=1, batch_size=16),
        logging=LoggingConfig(checkpoint_dir=checkpoint_dir)
    )
    exp_name_v2 = train_model(config_v2)
    print(f"  ✓ Trained: {exp_name_v2}")

    # Train version 3 (different dropout)
    print("\n  Training v3 (less dropout)...")
    config_v3 = Config(
        data=DataConfig(
            product='registry_test',
            source_type='synthetic',
            sequence_length=10,
            forecast_horizon=1,
            features=['f1', 'f2', 'f3'],
        ),
        model=ModelConfig(
            model_type='MLP',
            hidden_units=[32, 16],
            dropout=0.05,  # Less dropout
        ),
        training=TrainingConfig(epochs=1, batch_size=16),
        logging=LoggingConfig(checkpoint_dir=checkpoint_dir)
    )
    exp_name_v3 = train_model(config_v3)
    print(f"  ✓ Trained: {exp_name_v3}")

    print("\n" + "=" * 80)
    print("2. Registering Models")
    print("=" * 80)

    # Register v1
    metadata_v1 = registry.register_model(
        model_name="btc_forecaster",
        experiment_name=exp_name_v1,
        checkpoint_path=checkpoint_dir / exp_name_v1,
        config_path=checkpoint_dir / exp_name_v1 / 'config.json',
        metrics=ModelMetrics(train_loss=0.123, val_loss=0.145, val_mae=0.089),
        tags=["baseline", "32-16"],
        notes="Initial baseline model",
        stage=DeploymentStage.DEVELOPMENT
    )
    print(f"\n✓ Registered v1: val_loss={metadata_v1.metrics.val_loss:.4f}")

    # Register v2
    metadata_v2 = registry.register_model(
        model_name="btc_forecaster",
        experiment_name=exp_name_v2,
        checkpoint_path=checkpoint_dir / exp_name_v2,
        config_path=checkpoint_dir / exp_name_v2 / 'config.json',
        metrics=ModelMetrics(train_loss=0.098, val_loss=0.112, val_mae=0.075),
        tags=["larger", "64-32-16"],
        notes="Larger network - better performance",
        stage=DeploymentStage.DEVELOPMENT
    )
    print(f"✓ Registered v2: val_loss={metadata_v2.metrics.val_loss:.4f} (BETTER!)")

    # Register v3
    metadata_v3 = registry.register_model(
        model_name="btc_forecaster",
        experiment_name=exp_name_v3,
        checkpoint_path=checkpoint_dir / exp_name_v3,
        config_path=checkpoint_dir / exp_name_v3 / 'config.json',
        metrics=ModelMetrics(train_loss=0.115, val_loss=0.138, val_mae=0.082),
        tags=["low-dropout", "32-16"],
        notes="Less dropout experiment",
        stage=DeploymentStage.DEVELOPMENT
    )
    print(f"✓ Registered v3: val_loss={metadata_v3.metrics.val_loss:.4f}")

    print("\n" + "=" * 80)
    print("3. Listing Models and Versions")
    print("=" * 80)

    models = registry.list_models()
    print(f"\nRegistered models: {models}")

    versions = registry.list_versions("btc_forecaster")
    print(f"Versions of btc_forecaster: {versions}")

    print("\n" + "=" * 80)
    print("4. Promoting Models Through Stages")
    print("=" * 80)

    # Promote v2 to staging (best performance)
    print("\n  Promoting v2 to staging...")
    registry.promote_version("btc_forecaster", 2, DeploymentStage.STAGING)
    print("  ✓ v2 is now in staging")

    # After testing in staging, promote to production
    print("\n  Promoting v2 to production...")
    registry.promote_version("btc_forecaster", 2, DeploymentStage.PRODUCTION)
    print("  ✓ v2 is now in production")

    print("\n" + "=" * 80)
    print("5. A/B Testing Setup")
    print("=" * 80)

    # Deploy v1 and v2 in production with A/B test
    print("\n  Deploying v1 to production for A/B test...")
    registry.promote_version("btc_forecaster", 1, DeploymentStage.PRODUCTION)

    # Set traffic weights: 80% v2, 20% v1
    print("\n  Setting traffic weights:")
    registry.set_traffic_weight("btc_forecaster", 1, 20.0)
    print("    v1: 20% traffic")
    registry.set_traffic_weight("btc_forecaster", 2, 80.0)
    print("    v2: 80% traffic")

    print("\n" + "=" * 80)
    print("6. Comparing Versions")
    print("=" * 80)

    comparison = registry.compare_versions("btc_forecaster", [1, 2, 3])
    print(f"\nComparison Results:")
    for version, data in comparison['versions'].items():
        print(f"\n  {version}:")
        print(f"    Stage: {data['stage']}")
        print(f"    Val Loss: {data['metrics']['val_loss']:.4f}")
        print(f"    Traffic: {data['traffic_weight']}%")
        print(f"    Tags: {', '.join(data['tags'])}")

    print("\n" + "=" * 80)
    print("7. Getting Production Versions")
    print("=" * 80)

    prod_versions = registry.get_production_versions("btc_forecaster")
    print(f"\nProduction versions ({len(prod_versions)}):")
    total_traffic = sum(v.traffic_weight for v in prod_versions)

    for v in prod_versions:
        print(f"  v{v.version}: {v.traffic_weight}% traffic, val_loss={v.metrics.val_loss:.4f}")

    print(f"\nTotal traffic allocated: {total_traffic}%")

    print("\n" + "=" * 80)
    print("8. Cleanup")
    print("=" * 80)

    shutil.rmtree(registry_dir)
    shutil.rmtree(checkpoint_dir)
    print("✓ Test directories removed")

    print("\n" + "=" * 80)
    print("✓ Model Registry Test Complete!")
    print("=" * 80)
    print("\nKey Features Demonstrated:")
    print("  - Version tracking and metadata")
    print("  - Deployment stages (dev → staging → production)")
    print("  - A/B testing with traffic weights")
    print("  - Version comparison")
    print("  - Tag-based organization")


if __name__ == "__main__":
    main()
