#!/usr/bin/env python3
"""
Unit tests for model registry system.

Tests:
- Model registration and versioning
- Metadata storage and retrieval
- Deployment stage management
- Traffic weight management
- Version comparison
- Production version queries
"""

import sys
import unittest
import tempfile
import shutil
import json
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model_registry import (
    ModelRegistry,
    ModelMetadata,
    ModelMetrics,
    DeploymentStage
)
from tests.test_utils import timed_test, print_test_summary, start_test_suite


class TestModelRegistry(unittest.TestCase):
    """Test model registry core functionality."""

    def setUp(self):
        """Set up test fixtures."""
        # Create temporary directory for registry
        self.test_dir = tempfile.mkdtemp()
        self.registry_dir = Path(self.test_dir) / "registry"
        self.checkpoint_dir = Path(self.test_dir) / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True)

        # Create registry
        self.registry = ModelRegistry(self.registry_dir)

        # Create test checkpoints with configs
        self._create_test_checkpoint("exp_v1", "MLP", [32, 16])
        self._create_test_checkpoint("exp_v2", "MLP", [64, 32, 16])
        self._create_test_checkpoint("exp_v3", "CNN", [32])

    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.test_dir)

    def _create_test_checkpoint(self, exp_name: str, model_type: str, hidden_units: list):
        """Create a test checkpoint directory with config.json."""
        exp_dir = self.checkpoint_dir / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        config = {
            "model": {
                "model_type": model_type,
                "hidden_units": hidden_units,
                "dropout": 0.1
            },
            "training": {
                "epochs": 10,
                "batch_size": 32
            },
            "data": {
                "product": "test",
                "sequence_length": 10,
                "forecast_horizon": 1
            }
        }

        config_path = exp_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f)

    @timed_test(expected_time=0.001)
    def test_registry_initialization(self):
        """Test registry initialization creates required files."""
        self.assertTrue(self.registry_dir.exists())
        self.assertTrue((self.registry_dir / "models.json").exists())

        # Check index structure
        self.assertIn("models", self.registry.index)
        self.assertIn("created_at", self.registry.index)

    @timed_test(expected_time=0.005)
    def test_model_registration(self):
        """Test registering a new model."""
        metrics = ModelMetrics(
            train_loss=0.123,
            val_loss=0.145,
            val_mae=0.089
        )

        metadata = self.registry.register_model(
            model_name="test_model",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=metrics,
            tags=["baseline", "test"],
            notes="Test model registration",
            stage=DeploymentStage.DEVELOPMENT
        )

        # Check metadata
        self.assertEqual(metadata.model_name, "test_model")
        self.assertEqual(metadata.version, 1)
        self.assertEqual(metadata.experiment_name, "exp_v1")
        self.assertEqual(metadata.model_type, "MLP")
        self.assertEqual(metadata.stage, DeploymentStage.DEVELOPMENT)
        self.assertEqual(metadata.metrics.val_loss, 0.145)
        self.assertIn("baseline", metadata.tags)

        # Check it's in the index
        self.assertIn("test_model", self.registry.index['models'])
        self.assertEqual(
            self.registry.index['models']['test_model']['latest_version'],
            1
        )

    @timed_test(expected_time=0.01)
    def test_auto_versioning(self):
        """Test automatic version numbering."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Register v1
        metadata_v1 = self.registry.register_model(
            model_name="versioned_model",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=metrics
        )
        self.assertEqual(metadata_v1.version, 1)

        # Register v2
        metadata_v2 = self.registry.register_model(
            model_name="versioned_model",
            experiment_name="exp_v2",
            checkpoint_path=self.checkpoint_dir / "exp_v2",
            config_path=self.checkpoint_dir / "exp_v2" / "config.json",
            metrics=metrics
        )
        self.assertEqual(metadata_v2.version, 2)

        # Register v3
        metadata_v3 = self.registry.register_model(
            model_name="versioned_model",
            experiment_name="exp_v3",
            checkpoint_path=self.checkpoint_dir / "exp_v3",
            config_path=self.checkpoint_dir / "exp_v3" / "config.json",
            metrics=metrics
        )
        self.assertEqual(metadata_v3.version, 3)

        # Check latest version
        self.assertEqual(
            self.registry.index['models']['versioned_model']['latest_version'],
            3
        )

    @timed_test(expected_time=0.005)
    def test_get_version(self):
        """Test retrieving specific versions."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Register two versions
        self.registry.register_model(
            model_name="retrieval_test",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=ModelMetrics(train_loss=0.15, val_loss=0.18)
        )

        self.registry.register_model(
            model_name="retrieval_test",
            experiment_name="exp_v2",
            checkpoint_path=self.checkpoint_dir / "exp_v2",
            config_path=self.checkpoint_dir / "exp_v2" / "config.json",
            metrics=ModelMetrics(train_loss=0.12, val_loss=0.14)
        )

        # Get v1
        v1 = self.registry.get_version("retrieval_test", version=1)
        self.assertEqual(v1.version, 1)
        self.assertEqual(v1.metrics.val_loss, 0.18)

        # Get v2
        v2 = self.registry.get_version("retrieval_test", version=2)
        self.assertEqual(v2.version, 2)
        self.assertEqual(v2.metrics.val_loss, 0.14)

        # Get latest (should be v2)
        latest = self.registry.get_version("retrieval_test")
        self.assertEqual(latest.version, 2)
        self.assertEqual(latest.metrics.val_loss, 0.14)

    @timed_test(expected_time=0.005)
    def test_list_models(self):
        """Test listing all models."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Initially empty
        self.assertEqual(self.registry.list_models(), [])

        # Register models
        self.registry.register_model(
            model_name="model_a",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=metrics
        )

        self.registry.register_model(
            model_name="model_b",
            experiment_name="exp_v2",
            checkpoint_path=self.checkpoint_dir / "exp_v2",
            config_path=self.checkpoint_dir / "exp_v2" / "config.json",
            metrics=metrics
        )

        models = self.registry.list_models()
        self.assertEqual(len(models), 2)
        self.assertIn("model_a", models)
        self.assertIn("model_b", models)

    @timed_test(expected_time=0.01)
    def test_list_versions(self):
        """Test listing versions of a model."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Register 3 versions
        for i, exp in enumerate(["exp_v1", "exp_v2", "exp_v3"], 1):
            self.registry.register_model(
                model_name="version_test",
                experiment_name=exp,
                checkpoint_path=self.checkpoint_dir / exp,
                config_path=self.checkpoint_dir / exp / "config.json",
                metrics=metrics
            )

        versions = self.registry.list_versions("version_test")
        self.assertEqual(versions, [1, 2, 3])

    @timed_test(expected_time=0.005)
    def test_promote_version(self):
        """Test promoting versions through deployment stages."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Register a model
        metadata = self.registry.register_model(
            model_name="promotion_test",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=metrics,
            stage=DeploymentStage.DEVELOPMENT
        )

        self.assertEqual(metadata.stage, DeploymentStage.DEVELOPMENT)

        # Promote to staging
        metadata = self.registry.promote_version(
            "promotion_test", 1, DeploymentStage.STAGING
        )
        self.assertEqual(metadata.stage, DeploymentStage.STAGING)

        # Check index updated
        stages = self.registry.index['models']['promotion_test']['stages']
        self.assertIn(1, stages[DeploymentStage.STAGING.value])
        self.assertNotIn(1, stages[DeploymentStage.DEVELOPMENT.value])

        # Promote to production
        metadata = self.registry.promote_version(
            "promotion_test", 1, DeploymentStage.PRODUCTION
        )
        self.assertEqual(metadata.stage, DeploymentStage.PRODUCTION)

        # Archive
        metadata = self.registry.promote_version(
            "promotion_test", 1, DeploymentStage.ARCHIVED
        )
        self.assertEqual(metadata.stage, DeploymentStage.ARCHIVED)

    @timed_test(expected_time=0.01)
    def test_get_production_versions(self):
        """Test getting all production versions."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Register 3 versions
        for i, exp in enumerate(["exp_v1", "exp_v2", "exp_v3"], 1):
            self.registry.register_model(
                model_name="prod_test",
                experiment_name=exp,
                checkpoint_path=self.checkpoint_dir / exp,
                config_path=self.checkpoint_dir / exp / "config.json",
                metrics=metrics,
                stage=DeploymentStage.DEVELOPMENT
            )

        # Initially no production versions
        prod_versions = self.registry.get_production_versions("prod_test")
        self.assertEqual(len(prod_versions), 0)

        # Promote v1 and v2 to production
        self.registry.promote_version("prod_test", 1, DeploymentStage.PRODUCTION)
        self.registry.promote_version("prod_test", 2, DeploymentStage.PRODUCTION)

        # Should return 2 versions
        prod_versions = self.registry.get_production_versions("prod_test")
        self.assertEqual(len(prod_versions), 2)
        versions = [m.version for m in prod_versions]
        self.assertIn(1, versions)
        self.assertIn(2, versions)

    @timed_test(expected_time=0.005)
    def test_traffic_weights(self):
        """Test setting and validating traffic weights."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Register a model
        metadata = self.registry.register_model(
            model_name="traffic_test",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=metrics
        )

        # Initial weight should be 0
        self.assertEqual(metadata.traffic_weight, 0.0)

        # Set traffic weight
        metadata = self.registry.set_traffic_weight("traffic_test", 1, 75.0)
        self.assertEqual(metadata.traffic_weight, 75.0)

        # Verify it persists
        reloaded = self.registry.get_version("traffic_test", 1)
        self.assertEqual(reloaded.traffic_weight, 75.0)

        # Test validation
        with self.assertRaises(ValueError):
            self.registry.set_traffic_weight("traffic_test", 1, -10.0)

        with self.assertRaises(ValueError):
            self.registry.set_traffic_weight("traffic_test", 1, 150.0)

    @timed_test(expected_time=0.01)
    def test_compare_versions(self):
        """Test comparing multiple versions."""
        # Register 3 versions with different metrics
        for i, (exp, val_loss) in enumerate([
            ("exp_v1", 0.150),
            ("exp_v2", 0.120),
            ("exp_v3", 0.135)
        ], 1):
            self.registry.register_model(
                model_name="compare_test",
                experiment_name=exp,
                checkpoint_path=self.checkpoint_dir / exp,
                config_path=self.checkpoint_dir / exp / "config.json",
                metrics=ModelMetrics(train_loss=0.1, val_loss=val_loss),
                tags=[f"version_{i}"]
            )

        # Compare all versions
        comparison = self.registry.compare_versions("compare_test", [1, 2, 3])

        self.assertEqual(comparison['model_name'], "compare_test")
        self.assertEqual(len(comparison['versions']), 3)

        # Check metrics are present
        for version_key in ["v1", "v2", "v3"]:
            self.assertIn(version_key, comparison['versions'])
            version_data = comparison['versions'][version_key]
            self.assertIn('metrics', version_data)
            self.assertIn('val_loss', version_data['metrics'])
            self.assertIn('tags', version_data)

        # Verify specific values
        self.assertEqual(
            comparison['versions']['v1']['metrics']['val_loss'],
            0.150
        )
        self.assertEqual(
            comparison['versions']['v2']['metrics']['val_loss'],
            0.120
        )

    @timed_test(expected_time=0.01)
    def test_metadata_persistence(self):
        """Test that metadata persists correctly."""
        metrics = ModelMetrics(
            train_loss=0.123,
            val_loss=0.145,
            test_loss=0.156,
            val_mae=0.089
        )

        # Register model
        original = self.registry.register_model(
            model_name="persist_test",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=metrics,
            tags=["test", "persistence"],
            notes="Testing metadata persistence"
        )

        # Create new registry instance (simulates restart)
        new_registry = ModelRegistry(self.registry_dir)

        # Retrieve the same model
        loaded = new_registry.get_version("persist_test", 1)

        # Verify all fields match
        self.assertEqual(loaded.model_name, original.model_name)
        self.assertEqual(loaded.version, original.version)
        self.assertEqual(loaded.experiment_name, original.experiment_name)
        self.assertEqual(loaded.model_type, original.model_type)
        self.assertEqual(loaded.metrics.train_loss, original.metrics.train_loss)
        self.assertEqual(loaded.metrics.val_loss, original.metrics.val_loss)
        self.assertEqual(loaded.metrics.test_loss, original.metrics.test_loss)
        self.assertEqual(loaded.tags, original.tags)
        self.assertEqual(loaded.notes, original.notes)

    @timed_test(expected_time=0.01)
    def test_updated_at_timestamp(self):
        """Test that updated_at changes on modifications."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Register model
        metadata = self.registry.register_model(
            model_name="timestamp_test",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=metrics
        )

        original_updated_at = metadata.updated_at

        # Promote (should update timestamp)
        metadata = self.registry.promote_version(
            "timestamp_test", 1, DeploymentStage.PRODUCTION
        )
        promote_updated_at = metadata.updated_at

        self.assertNotEqual(original_updated_at, promote_updated_at)

        # Set traffic weight (should update timestamp)
        metadata = self.registry.set_traffic_weight("timestamp_test", 1, 100.0)
        traffic_updated_at = metadata.updated_at

        self.assertNotEqual(promote_updated_at, traffic_updated_at)

    @timed_test(expected_time=0.005)
    def test_custom_metrics(self):
        """Test storing custom metrics."""
        metrics = ModelMetrics(
            train_loss=0.1,
            val_loss=0.1,
            custom_metrics={
                "rmse": 0.234,
                "mape": 5.67,
                "r2_score": 0.85
            }
        )

        metadata = self.registry.register_model(
            model_name="custom_metrics_test",
            experiment_name="exp_v1",
            checkpoint_path=self.checkpoint_dir / "exp_v1",
            config_path=self.checkpoint_dir / "exp_v1" / "config.json",
            metrics=metrics
        )

        # Verify custom metrics stored
        self.assertIn("rmse", metadata.metrics.custom_metrics)
        self.assertEqual(metadata.metrics.custom_metrics["rmse"], 0.234)
        self.assertEqual(metadata.metrics.custom_metrics["r2_score"], 0.85)

        # Verify they persist
        loaded = self.registry.get_version("custom_metrics_test", 1)
        self.assertEqual(loaded.metrics.custom_metrics["mape"], 5.67)

    @timed_test(expected_time=0.02)
    def test_multiple_models_isolation(self):
        """Test that multiple models don't interfere with each other."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        # Register versions for model A
        for i in range(3):
            self.registry.register_model(
                model_name="model_a",
                experiment_name=f"exp_v{i+1}",
                checkpoint_path=self.checkpoint_dir / f"exp_v{i+1}",
                config_path=self.checkpoint_dir / f"exp_v{i+1}" / "config.json",
                metrics=metrics
            )

        # Register versions for model B
        for i in range(2):
            self.registry.register_model(
                model_name="model_b",
                experiment_name=f"exp_v{i+1}",
                checkpoint_path=self.checkpoint_dir / f"exp_v{i+1}",
                config_path=self.checkpoint_dir / f"exp_v{i+1}" / "config.json",
                metrics=metrics
            )

        # Verify isolation
        self.assertEqual(len(self.registry.list_versions("model_a")), 3)
        self.assertEqual(len(self.registry.list_versions("model_b")), 2)

        # Verify version numbers are independent
        self.assertEqual(
            self.registry.index['models']['model_a']['latest_version'],
            3
        )
        self.assertEqual(
            self.registry.index['models']['model_b']['latest_version'],
            2
        )


class TestModelMetadata(unittest.TestCase):
    """Test ModelMetadata dataclass."""

    @timed_test(expected_time=0.0001)
    def test_metadata_creation(self):
        """Test creating metadata instances."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        metadata = ModelMetadata(
            model_name="test",
            version=1,
            experiment_name="exp_1",
            checkpoint_path="/path/to/checkpoint",
            config_path="/path/to/config.json",
            model_type="MLP",
            architecture={"hidden_units": [32, 16]},
            training_config={"epochs": 10},
            data_config={"sequence_length": 10},
            metrics=metrics
        )

        self.assertEqual(metadata.model_name, "test")
        self.assertEqual(metadata.version, 1)
        self.assertEqual(metadata.stage, DeploymentStage.DEVELOPMENT)
        self.assertEqual(metadata.traffic_weight, 0.0)

    @timed_test(expected_time=0.0001)
    def test_metadata_timestamps(self):
        """Test that timestamps are automatically generated."""
        metrics = ModelMetrics(train_loss=0.1, val_loss=0.1)

        metadata = ModelMetadata(
            model_name="test",
            version=1,
            experiment_name="exp_1",
            checkpoint_path="/path",
            config_path="/path/config.json",
            model_type="MLP",
            architecture={},
            training_config={},
            data_config={},
            metrics=metrics
        )

        self.assertIsNotNone(metadata.created_at)
        self.assertIsNotNone(metadata.updated_at)

        # Verify format (ISO 8601)
        datetime.fromisoformat(metadata.created_at)
        datetime.fromisoformat(metadata.updated_at)


class TestModelMetrics(unittest.TestCase):
    """Test ModelMetrics dataclass."""

    @timed_test(expected_time=0.0001)
    def test_metrics_creation(self):
        """Test creating metrics instances."""
        metrics = ModelMetrics(
            train_loss=0.123,
            val_loss=0.145,
            test_loss=0.156,
            train_mae=0.087,
            val_mae=0.089,
            test_mae=0.092
        )

        self.assertEqual(metrics.train_loss, 0.123)
        self.assertEqual(metrics.val_loss, 0.145)
        self.assertEqual(metrics.test_loss, 0.156)
        self.assertEqual(metrics.val_mae, 0.089)

    @timed_test(expected_time=0.0001)
    def test_optional_metrics(self):
        """Test that test metrics are optional."""
        metrics = ModelMetrics(
            train_loss=0.123,
            val_loss=0.145
        )

        self.assertIsNone(metrics.test_loss)
        self.assertIsNone(metrics.train_mae)
        self.assertIsNone(metrics.val_mae)
        self.assertIsNone(metrics.test_mae)


if __name__ == "__main__":
    start_test_suite()
    unittest.main(exit=False)
    print_test_summary()
