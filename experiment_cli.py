#!/usr/bin/env python3
"""
CLI for managing experiments.

Commands:
- list: List all experiments
- show: Show experiment details
- summary: Show summary statistics
- delete: Delete an experiment
"""

import argparse
import sys

from experiment_manager import ExperimentManager


def simple_table(data, headers):
    """Simple table formatting without external dependencies."""
    # Calculate column widths
    col_widths = [len(h) for h in headers]
    for row in data:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    # Print header
    header_line = " | ".join(
        h.ljust(w) for h, w in zip(headers, col_widths, strict=True)
    )
    print(header_line)
    print("-" * len(header_line))

    # Print rows
    for row in data:
        print(
            " | ".join(
                str(cell).ljust(w) for cell, w in zip(row, col_widths, strict=False)
            )
        )


def cmd_list(manager: ExperimentManager, args):
    """List experiments."""
    experiments = manager.list_experiments(
        status=args.status, model_type=args.model, limit=args.limit
    )

    if not experiments:
        print("No experiments found")
        return

    # Format for table
    table_data = []
    for exp in experiments:
        table_data.append(
            [
                exp.id,
                exp.name[:40],  # Truncate long names
                exp.model_type,
                exp.training_scheme,
                exp.status,
                f"{exp.current_epoch}/{exp.total_epochs}",
                f"{exp.best_val_loss:.6f}" if exp.best_val_loss else "N/A",
            ]
        )

    headers = ["ID", "Name", "Model", "Scheme", "Status", "Epoch", "Best Loss"]
    simple_table(table_data, headers)
    print(f"\nTotal: {len(experiments)} experiments")


def cmd_show(manager: ExperimentManager, args):
    """Show experiment details."""
    exp = manager.get_experiment(name=args.name, exp_id=args.id)

    if not exp:
        print("Experiment not found")
        return

    print("=" * 70)
    print(f"Experiment: {exp.name} (ID: {exp.id})")
    print("=" * 70)
    print(f"Model Type:       {exp.model_type}")
    print(f"Training Scheme:  {exp.training_scheme}")
    print(f"Status:           {exp.status}")
    print(f"Epochs:           {exp.current_epoch}/{exp.total_epochs}")
    print(
        f"Best Val Loss:    {exp.best_val_loss:.6f}"
        if exp.best_val_loss
        else "Best Val Loss:    N/A"
    )
    print(
        f"Best Val MAE:     {exp.best_val_mae:.6f}"
        if exp.best_val_mae
        else "Best Val MAE:     N/A"
    )
    print(f"Start Time:       {exp.start_time}")
    print(f"End Time:         {exp.end_time}")
    print(f"Git Commit:       {exp.git_commit}")
    print(f"Checkpoint:       {exp.checkpoint_path}")

    if exp.notes:
        print(f"Notes:            {exp.notes}")

    # Show metrics
    metrics = manager.get_experiment_metrics(exp.id)
    if metrics and args.metrics:
        print("\nMetrics:")
        table_data = []
        for m in metrics[-10:]:  # Last 10 epochs
            table_data.append(
                [
                    m.epoch,
                    f"{m.train_loss:.6f}" if m.train_loss else "N/A",
                    f"{m.val_loss:.6f}" if m.val_loss else "N/A",
                    f"{m.train_mae:.6f}" if m.train_mae else "N/A",
                    f"{m.val_mae:.6f}" if m.val_mae else "N/A",
                    f"{m.duration_seconds:.2f}s" if m.duration_seconds else "N/A",
                ]
            )

        headers = [
            "Epoch",
            "Train Loss",
            "Val Loss",
            "Train MAE",
            "Val MAE",
            "Duration",
        ]
        simple_table(table_data, headers)

        if len(metrics) > 10:
            print(f"\n(Showing last 10 of {len(metrics)} epochs)")


def cmd_summary(manager: ExperimentManager, args):
    """Show summary statistics."""
    summary = manager.get_summary()

    print("=" * 70)
    print("Experiment Summary")
    print("=" * 70)
    print(f"Total Experiments: {summary['total_experiments']}")
    print()

    print("By Status:")
    for status, count in summary["by_status"].items():
        print(f"  {status:15s}: {count}")
    print()

    print("By Model Type:")
    for model, count in summary["by_model_type"].items():
        print(f"  {model:15s}: {count}")
    print()

    if summary["best_experiments"]:
        print("Best Experiments (by validation loss):")
        table_data = [
            [exp["name"][:50], exp["model"], f"{exp['loss']:.6f}"]
            for exp in summary["best_experiments"]
        ]
        headers = ["Name", "Model", "Best Loss"]
        simple_table(table_data, headers)


def cmd_delete(manager: ExperimentManager, args):
    """Delete experiment."""
    if args.id:
        exp = manager.get_experiment(exp_id=args.id)
    else:
        exp = manager.get_experiment(name=args.name)

    if not exp:
        print("Experiment not found")
        return

    if not args.force:
        response = input(f"Delete experiment '{exp.name}' (ID: {exp.id})? [y/N]: ")
        if response.lower() != "y":
            print("Cancelled")
            return

    manager.delete_experiment(exp.id)
    print(f"Deleted experiment: {exp.name} (ID: {exp.id})")


def main():
    parser = argparse.ArgumentParser(description="Experiment management CLI")
    parser.add_argument("--db", default="experiments.db", help="Database path")

    subparsers = parser.add_subparsers(dest="command", help="Command")

    # List command
    list_parser = subparsers.add_parser("list", help="List experiments")
    list_parser.add_argument("--status", help="Filter by status")
    list_parser.add_argument("--model", help="Filter by model type")
    list_parser.add_argument("--limit", type=int, help="Limit results")

    # Show command
    show_parser = subparsers.add_parser("show", help="Show experiment details")
    show_parser.add_argument("--name", help="Experiment name")
    show_parser.add_argument("--id", type=int, help="Experiment ID")
    show_parser.add_argument(
        "--metrics", action="store_true", help="Show epoch metrics"
    )

    # Summary command
    subparsers.add_parser("summary", help="Show summary statistics")

    # Delete command
    delete_parser = subparsers.add_parser("delete", help="Delete experiment")
    delete_parser.add_argument("--name", help="Experiment name")
    delete_parser.add_argument("--id", type=int, help="Experiment ID")
    delete_parser.add_argument("--force", action="store_true", help="Skip confirmation")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    manager = ExperimentManager(db_path=args.db)

    commands = {
        "list": cmd_list,
        "show": cmd_show,
        "summary": cmd_summary,
        "delete": cmd_delete,
    }

    try:
        commands[args.command](manager, args)
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
