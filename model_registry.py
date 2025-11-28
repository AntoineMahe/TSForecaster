#!/usr/bin/env python3
"""
Model Registry for tracking, versioning, and managing trained models.

Provides model versioning, metadata tracking, deployment stages, and A/B testing.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
from enum import Enum

logger = logging.getLogger(__name__)


class DeploymentStage(str, Enum):
    """Model deployment stages."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelMetrics:
    """Model performance metrics."""
    train_loss: float
    val_loss: float
    test_loss: Optional[float] = None
    train_mae: Optional[float] = None
    val_mae: Optional[float] = None
    test_mae: Optional[float] = None

    # Additional metrics
    custom_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class ModelMetadata:
    """Metadata for a registered model version."""

    # Identity
    model_name: str
    version: int
    experiment_name: str

    # Paths
    checkpoint_path: str
    config_path: str

    # Model info
    model_type: str
    architecture: Dict[str, Any]

    # Training info
    training_config: Dict[str, Any]
    data_config: Dict[str, Any]

    # Performance
    metrics: ModelMetrics

    # Deployment
    stage: DeploymentStage = DeploymentStage.DEVELOPMENT

    # Timestamps
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # Tags and notes
    tags: List[str] = field(default_factory=list)
    notes: str = ""

    # A/B testing
    traffic_weight: float = 0.0  # Percentage of traffic (0-100)


class ModelRegistry:
    """
    Model registry for versioning and tracking models.

    Directory structure:
        registry/
            models.json              # Registry index
            {model_name}/
                metadata/
                    v1.json
                    v2.json
                    ...
    """

    def __init__(self, registry_dir: Path = Path("./model_registry")):
        """
        Initialize model registry.

        Args:
            registry_dir: Base directory for registry
        """
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

        self.index_file = self.registry_dir / "models.json"
        self._load_index()

    def _load_index(self):
        """Load or create registry index."""
        if self.index_file.exists():
            with open(self.index_file, 'r') as f:
                self.index = json.load(f)
        else:
            self.index = {
                "models": {},  # {model_name: {latest_version, stages, ...}}
                "created_at": datetime.now().isoformat()
            }
            self._save_index()

    def _save_index(self):
        """Save registry index."""
        with open(self.index_file, 'w') as f:
            json.dump(self.index, f, indent=2)

    def register_model(
        self,
        model_name: str,
        experiment_name: str,
        checkpoint_path: Path,
        config_path: Path,
        metrics: ModelMetrics,
        tags: Optional[List[str]] = None,
        notes: str = "",
        stage: DeploymentStage = DeploymentStage.DEVELOPMENT
    ) -> ModelMetadata:
        """
        Register a new model version.

        Args:
            model_name: Logical name for the model (e.g., "btc_forecaster")
            experiment_name: Experiment name from training
            checkpoint_path: Path to checkpoint
            config_path: Path to config.json
            metrics: Model performance metrics
            tags: Optional tags for categorization
            notes: Optional notes about this version
            stage: Initial deployment stage

        Returns:
            ModelMetadata for the registered version
        """
        # Load config to get model details
        with open(config_path, 'r') as f:
            config = json.load(f)

        # Get next version number
        version = self._get_next_version(model_name)

        # Create metadata
        metadata = ModelMetadata(
            model_name=model_name,
            version=version,
            experiment_name=experiment_name,
            checkpoint_path=str(checkpoint_path),
            config_path=str(config_path),
            model_type=config['model']['model_type'],
            architecture=config['model'],
            training_config=config['training'],
            data_config=config['data'],
            metrics=metrics,
            stage=stage,
            tags=tags or [],
            notes=notes,
            traffic_weight=0.0
        )

        # Save metadata
        self._save_metadata(metadata)

        # Update index
        if model_name not in self.index['models']:
            self.index['models'][model_name] = {
                "latest_version": version,
                "versions": [version],
                "stages": {
                    DeploymentStage.DEVELOPMENT.value: [],
                    DeploymentStage.STAGING.value: [],
                    DeploymentStage.PRODUCTION.value: [],
                    DeploymentStage.ARCHIVED.value: []
                }
            }
        else:
            self.index['models'][model_name]['latest_version'] = version
            self.index['models'][model_name]['versions'].append(version)

        # Add to stage
        self.index['models'][model_name]['stages'][stage.value].append(version)
        self._save_index()

        logger.info(f"Registered {model_name} v{version} ({stage.value})")
        return metadata

    def _get_next_version(self, model_name: str) -> int:
        """Get next version number for a model."""
        if model_name in self.index['models']:
            return self.index['models'][model_name]['latest_version'] + 1
        return 1

    def _save_metadata(self, metadata: ModelMetadata):
        """Save model metadata to disk."""
        model_dir = self.registry_dir / metadata.model_name / "metadata"
        model_dir.mkdir(parents=True, exist_ok=True)

        metadata_file = model_dir / f"v{metadata.version}.json"

        # Convert to dict
        metadata_dict = asdict(metadata)
        metadata_dict['metrics'] = asdict(metadata.metrics)

        with open(metadata_file, 'w') as f:
            json.dump(metadata_dict, f, indent=2)

    def _load_metadata(self, model_name: str, version: int) -> ModelMetadata:
        """Load model metadata from disk."""
        metadata_file = self.registry_dir / model_name / "metadata" / f"v{version}.json"

        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata not found for {model_name} v{version}")

        with open(metadata_file, 'r') as f:
            data = json.load(f)

        # Reconstruct objects
        metrics = ModelMetrics(**data['metrics'])
        data['metrics'] = metrics
        data['stage'] = DeploymentStage(data['stage'])

        return ModelMetadata(**data)

    def get_version(self, model_name: str, version: Optional[int] = None) -> ModelMetadata:
        """
        Get specific model version (or latest).

        Args:
            model_name: Name of the model
            version: Version number (None = latest)

        Returns:
            ModelMetadata
        """
        if model_name not in self.index['models']:
            raise ValueError(f"Model '{model_name}' not found in registry")

        if version is None:
            version = self.index['models'][model_name]['latest_version']

        return self._load_metadata(model_name, version)

    def list_versions(self, model_name: str) -> List[int]:
        """List all versions of a model."""
        if model_name not in self.index['models']:
            return []
        return self.index['models'][model_name]['versions']

    def list_models(self) -> List[str]:
        """List all registered models."""
        return list(self.index['models'].keys())

    def promote_version(
        self,
        model_name: str,
        version: int,
        stage: DeploymentStage
    ) -> ModelMetadata:
        """
        Promote a model version to a deployment stage.

        Args:
            model_name: Name of the model
            version: Version to promote
            stage: Target deployment stage

        Returns:
            Updated ModelMetadata
        """
        metadata = self._load_metadata(model_name, version)
        old_stage = metadata.stage

        # Remove from old stage
        if version in self.index['models'][model_name]['stages'][old_stage.value]:
            self.index['models'][model_name]['stages'][old_stage.value].remove(version)

        # Add to new stage
        if version not in self.index['models'][model_name]['stages'][stage.value]:
            self.index['models'][model_name]['stages'][stage.value].append(version)

        # Update metadata
        metadata.stage = stage
        metadata.updated_at = datetime.now().isoformat()

        self._save_metadata(metadata)
        self._save_index()

        logger.info(f"Promoted {model_name} v{version} from {old_stage.value} to {stage.value}")
        return metadata

    def get_production_versions(self, model_name: str) -> List[ModelMetadata]:
        """Get all production versions of a model."""
        if model_name not in self.index['models']:
            return []

        prod_versions = self.index['models'][model_name]['stages'][DeploymentStage.PRODUCTION.value]
        return [self._load_metadata(model_name, v) for v in prod_versions]

    def set_traffic_weight(
        self,
        model_name: str,
        version: int,
        weight: float
    ) -> ModelMetadata:
        """
        Set traffic weight for A/B testing.

        Args:
            model_name: Name of the model
            version: Version number
            weight: Traffic weight (0-100)

        Returns:
            Updated ModelMetadata
        """
        if not 0 <= weight <= 100:
            raise ValueError("Traffic weight must be between 0 and 100")

        metadata = self._load_metadata(model_name, version)
        metadata.traffic_weight = weight
        metadata.updated_at = datetime.now().isoformat()

        self._save_metadata(metadata)

        logger.info(f"Set traffic weight for {model_name} v{version} to {weight}%")
        return metadata

    def compare_versions(
        self,
        model_name: str,
        versions: List[int]
    ) -> Dict[str, Any]:
        """
        Compare metrics across multiple versions.

        Args:
            model_name: Name of the model
            versions: List of versions to compare

        Returns:
            Comparison dictionary
        """
        comparison = {
            "model_name": model_name,
            "versions": {}
        }

        for version in versions:
            metadata = self._load_metadata(model_name, version)
            comparison["versions"][f"v{version}"] = {
                "stage": metadata.stage.value,
                "metrics": asdict(metadata.metrics),
                "created_at": metadata.created_at,
                "traffic_weight": metadata.traffic_weight,
                "tags": metadata.tags
            }

        return comparison
