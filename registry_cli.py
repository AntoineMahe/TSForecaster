#!/usr/bin/env python3
"""
CLI for model registry management.

Commands:
  register - Register a new model version
  list - List registered models
  versions - List versions of a model
  info - Show detailed info for a version
  promote - Promote a version to a stage
  compare - Compare metrics across versions
  set-traffic - Set A/B testing traffic weight
"""

import argparse
import sys
from pathlib import Path

from tabulate import tabulate

from model_registry import DeploymentStage, ModelMetrics, ModelRegistry


def cmd_register(args):
    """Register a new model version."""
    registry = ModelRegistry(args.registry_dir)

    # Load config to get experiment name
    config_path = Path(args.checkpoint_dir) / args.experiment_name / "config.json"
    if not config_path.exists():
        print(f"Error: config.json not found at {config_path}")
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint_dir) / args.experiment_name

    # Create metrics
    metrics = ModelMetrics(
        train_loss=args.train_loss,
        val_loss=args.val_loss,
        test_loss=args.test_loss,
        train_mae=args.train_mae,
        val_mae=args.val_mae,
        test_mae=args.test_mae,
    )

    # Register
    metadata = registry.register_model(
        model_name=args.model_name,
        experiment_name=args.experiment_name,
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        metrics=metrics,
        tags=args.tags or [],
        notes=args.notes or "",
        stage=DeploymentStage(args.stage),
    )

    print(f"✓ Registered {metadata.model_name} v{metadata.version}")
    print(f"  Experiment: {metadata.experiment_name}")
    print(f"  Stage: {metadata.stage.value}")
    print(f"  Val Loss: {metadata.metrics.val_loss:.4f}")


def cmd_list(args):
    """List all registered models."""
    registry = ModelRegistry(args.registry_dir)
    models = registry.list_models()

    if not models:
        print("No models registered yet.")
        return

    table_data = []
    for model_name in models:
        model_info = registry.index["models"][model_name]
        latest = model_info["latest_version"]
        num_versions = len(model_info["versions"])

        # Get production versions
        prod_versions = model_info["stages"]["production"]
        prod_str = ", ".join([f"v{v}" for v in prod_versions]) if prod_versions else "-"

        table_data.append([model_name, f"v{latest}", num_versions, prod_str])

    headers = ["Model Name", "Latest", "# Versions", "Production"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def cmd_versions(args):
    """List versions of a model."""
    registry = ModelRegistry(args.registry_dir)
    versions = registry.list_versions(args.model_name)

    if not versions:
        print(f"No versions found for '{args.model_name}'")
        return

    table_data = []
    for version in versions:
        metadata = registry.get_version(args.model_name, version)

        table_data.append(
            [
                f"v{version}",
                metadata.stage.value,
                f"{metadata.metrics.val_loss:.4f}",
                f"{metadata.traffic_weight}%",
                metadata.created_at[:10],  # Date only
                ", ".join(metadata.tags) if metadata.tags else "-",
            ]
        )

    headers = ["Version", "Stage", "Val Loss", "Traffic", "Created", "Tags"]
    print(f"\nVersions of {args.model_name}:")
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def cmd_info(args):
    """Show detailed info for a version."""
    registry = ModelRegistry(args.registry_dir)
    metadata = registry.get_version(args.model_name, args.version)

    print(f"\n{metadata.model_name} v{metadata.version}")
    print("=" * 60)
    print(f"Experiment:      {metadata.experiment_name}")
    print(f"Model Type:      {metadata.model_type}")
    print(f"Stage:           {metadata.stage.value}")
    print(f"Traffic Weight:  {metadata.traffic_weight}%")
    print()
    print("Metrics:")
    print(f"  Train Loss:  {metadata.metrics.train_loss:.4f}")
    print(f"  Val Loss:    {metadata.metrics.val_loss:.4f}")
    if metadata.metrics.test_loss:
        print(f"  Test Loss:   {metadata.metrics.test_loss:.4f}")
    if metadata.metrics.val_mae:
        print(f"  Val MAE:     {metadata.metrics.val_mae:.4f}")
    print()
    print(f"Created:         {metadata.created_at}")
    print(f"Updated:         {metadata.updated_at}")
    if metadata.tags:
        print(f"Tags:            {', '.join(metadata.tags)}")
    if metadata.notes:
        print(f"Notes:           {metadata.notes}")
    print()
    print(f"Checkpoint:      {metadata.checkpoint_path}")
    print(f"Config:          {metadata.config_path}")


def cmd_promote(args):
    """Promote a version to a stage."""
    registry = ModelRegistry(args.registry_dir)

    metadata = registry.promote_version(
        model_name=args.model_name,
        version=args.version,
        stage=DeploymentStage(args.stage),
    )

    print(
        f"✓ Promoted {metadata.model_name} v{metadata.version} to "
        f"{metadata.stage.value}"
    )


def cmd_compare(args):
    """Compare versions."""
    registry = ModelRegistry(args.registry_dir)

    comparison = registry.compare_versions(
        model_name=args.model_name, versions=args.versions
    )

    print(f"\nComparing versions of {args.model_name}:")
    print("=" * 60)

    table_data = []
    for version_key, data in comparison["versions"].items():
        metrics = data["metrics"]
        table_data.append(
            [
                version_key,
                data["stage"],
                f"{metrics['val_loss']:.4f}",
                f"{metrics.get('test_loss', 0):.4f}"
                if metrics.get("test_loss")
                else "-",
                f"{data['traffic_weight']}%",
                ", ".join(data["tags"]) if data["tags"] else "-",
            ]
        )

    headers = ["Version", "Stage", "Val Loss", "Test Loss", "Traffic", "Tags"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def cmd_set_traffic(args):
    """Set A/B testing traffic weight."""
    registry = ModelRegistry(args.registry_dir)

    metadata = registry.set_traffic_weight(
        model_name=args.model_name, version=args.version, weight=args.weight
    )

    print(
        f"✓ Set traffic weight for {metadata.model_name} v{metadata.version} to "
        f"{args.weight}%"
    )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Model Registry CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=Path("./model_registry"),
        help="Registry directory",
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Register command
    register_parser = subparsers.add_parser(
        "register", help="Register a new model version"
    )
    register_parser.add_argument("model_name", help="Logical model name")
    register_parser.add_argument("experiment_name", help="Training experiment name")
    register_parser.add_argument(
        "--checkpoint-dir", type=Path, default=Path("./checkpoints")
    )
    register_parser.add_argument("--train-loss", type=float, required=True)
    register_parser.add_argument("--val-loss", type=float, required=True)
    register_parser.add_argument("--test-loss", type=float)
    register_parser.add_argument("--train-mae", type=float)
    register_parser.add_argument("--val-mae", type=float)
    register_parser.add_argument("--test-mae", type=float)
    register_parser.add_argument(
        "--stage",
        default="development",
        choices=["development", "staging", "production", "archived"],
    )
    register_parser.add_argument("--tags", nargs="*", help="Tags for categorization")
    register_parser.add_argument("--notes", help="Notes about this version")
    register_parser.set_defaults(func=cmd_register)

    # List command
    list_parser = subparsers.add_parser("list", help="List all models")
    list_parser.set_defaults(func=cmd_list)

    # Versions command
    versions_parser = subparsers.add_parser("versions", help="List versions of a model")
    versions_parser.add_argument("model_name")
    versions_parser.set_defaults(func=cmd_versions)

    # Info command
    info_parser = subparsers.add_parser("info", help="Show version details")
    info_parser.add_argument("model_name")
    info_parser.add_argument(
        "version", type=int, nargs="?", help="Version (default: latest)"
    )
    info_parser.set_defaults(func=cmd_info)

    # Promote command
    promote_parser = subparsers.add_parser("promote", help="Promote version to stage")
    promote_parser.add_argument("model_name")
    promote_parser.add_argument("version", type=int)
    promote_parser.add_argument(
        "stage", choices=["development", "staging", "production", "archived"]
    )
    promote_parser.set_defaults(func=cmd_promote)

    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare versions")
    compare_parser.add_argument("model_name")
    compare_parser.add_argument(
        "versions", type=int, nargs="+", help="Versions to compare"
    )
    compare_parser.set_defaults(func=cmd_compare)

    # Set traffic command
    traffic_parser = subparsers.add_parser(
        "set-traffic", help="Set A/B testing traffic weight"
    )
    traffic_parser.add_argument("model_name")
    traffic_parser.add_argument("version", type=int)
    traffic_parser.add_argument("weight", type=float, help="Traffic weight (0-100)")
    traffic_parser.set_defaults(func=cmd_set_traffic)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
