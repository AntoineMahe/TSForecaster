#!/usr/bin/env python3
"""
Generate a comprehensive benchmark report from benchmark results.

Analyzes benchmark JSON and creates a detailed markdown report with:
- Performance rankings
- Convergence analysis
- Speed comparisons
- Recommendations
"""

import json
import sys
from datetime import datetime
from pathlib import Path


def load_results(results_file):
    """Load benchmark results from JSON file."""
    with open(results_file) as f:
        return json.load(f)


def generate_report(results_data, output_file="BENCHMARK_REPORT.md"):
    """Generate markdown report from benchmark results."""

    results = results_data["results"]
    successful_results = [r for r in results if "error" not in r]
    failed_results = [r for r in results if "error" in r]

    # Calculate statistics
    datasets = sorted(set(r["dataset"] for r in successful_results))
    models = sorted(set(r["model"] for r in successful_results))

    report_lines = []

    # Header
    report_lines.append("# TSForecaster Model Benchmark Report")
    report_lines.append("")
    report_lines.append(
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    report_lines.append(f"**Benchmark Date**: {results_data['timestamp']}")
    report_lines.append(
        f"**Total Benchmarking Time**: {results_data['total_time'] / 60:.2f} minutes"
    )
    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")

    # Configuration
    report_lines.append("## Benchmark Configuration")
    report_lines.append("")
    report_lines.append("```")
    report_lines.append(f"Epochs: {results_data['config']['epochs']}")
    report_lines.append(f"Batch Size: {results_data['config']['batch_size']}")
    report_lines.append(f"Learning Rate: {results_data['config']['learning_rate']}")
    report_lines.append(f"Sequence Length: {results_data['config']['sequence_length']}")
    report_lines.append(
        f"Forecast Horizon: {results_data['config']['forecast_horizon']}"
    )
    report_lines.append("```")
    report_lines.append("")
    report_lines.append(f"**Models Tested**: {', '.join(models)}")
    report_lines.append(f"**Datasets**: {', '.join(datasets)}")
    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")

    # Results by dataset
    for dataset in datasets:
        report_lines.append(f"## Results: {dataset.upper()} Dataset")
        report_lines.append("")

        dataset_results = [r for r in successful_results if r["dataset"] == dataset]
        dataset_results.sort(key=lambda x: x["test_loss"])

        report_lines.append(
            "| Rank | Model | Test Loss | Test MAE | Val Loss | Train Time | "
            "Time/Epoch |"
        )
        report_lines.append(
            "|------|-------|-----------|----------|----------|------------|------------|"
        )

        for rank, result in enumerate(dataset_results, 1):
            report_lines.append(
                f"| {rank} | {result['model']} | "
                f"{result['test_loss']:.6f} | "
                f"{result['test_mae']:.6f} | "
                f"{result['best_val_loss']:.6f} | "
                f"{result['training_time']:.2f}s | "
                f"{result['time_per_epoch']:.3f}s |"
            )

        report_lines.append("")

        # Best model for this dataset
        best = dataset_results[0]
        report_lines.append(
            f"**Winner**: {best['model']} (Test Loss: {best['test_loss']:.6f}, MAE: "
            f"{best['test_mae']:.6f})"
        )
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

    # Overall rankings
    report_lines.append("## Overall Rankings")
    report_lines.append("")

    # Average performance across datasets
    model_avg_performance = {}
    for model in models:
        model_results = [r for r in successful_results if r["model"] == model]
        if model_results:
            avg_loss = sum(r["test_loss"] for r in model_results) / len(model_results)
            avg_mae = sum(r["test_mae"] for r in model_results) / len(model_results)
            avg_time = sum(r["training_time"] for r in model_results) / len(
                model_results
            )
            model_avg_performance[model] = {
                "avg_loss": avg_loss,
                "avg_mae": avg_mae,
                "avg_time": avg_time,
            }

    # Sort by average loss
    sorted_models = sorted(
        model_avg_performance.items(), key=lambda x: x[1]["avg_loss"]
    )

    report_lines.append("### By Accuracy (Average Test Loss)")
    report_lines.append("")
    report_lines.append(
        "| Rank | Model | Avg Test Loss | Avg Test MAE | Avg Train Time |"
    )
    report_lines.append(
        "|------|-------|---------------|--------------|----------------|"
    )

    for rank, (model, perf) in enumerate(sorted_models, 1):
        report_lines.append(
            f"| {rank} | {model} | "
            f"{perf['avg_loss']:.6f} | "
            f"{perf['avg_mae']:.6f} | "
            f"{perf['avg_time']:.2f}s |"
        )

    report_lines.append("")

    # Sort by speed
    sorted_by_speed = sorted(
        model_avg_performance.items(), key=lambda x: x[1]["avg_time"]
    )

    report_lines.append("### By Training Speed")
    report_lines.append("")
    report_lines.append("| Rank | Model | Avg Train Time | Relative Speed |")
    report_lines.append("|------|-------|----------------|----------------|")

    fastest_time = sorted_by_speed[0][1]["avg_time"]
    for rank, (model, perf) in enumerate(sorted_by_speed, 1):
        relative = perf["avg_time"] / fastest_time
        report_lines.append(
            f"| {rank} | {model} | {perf['avg_time']:.2f}s | {relative:.2f}x |"
        )

    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")

    # Detailed analysis
    report_lines.append("## Detailed Analysis")
    report_lines.append("")

    # Model categories
    report_lines.append("### By Model Category")
    report_lines.append("")

    categories = {
        "Feed-Forward": ["MLP", "CNN", "MHCNN"],
        "Recurrent": ["RNN", "LSTM", "GRU"],
        "Attention": ["Attention", "MultiHeadAttention"],
    }

    for category, category_models in categories.items():
        category_results = [
            r for r in successful_results if r["model"] in category_models
        ]
        if category_results:
            avg_loss = sum(r["test_loss"] for r in category_results) / len(
                category_results
            )
            avg_time = sum(r["training_time"] for r in category_results) / len(
                category_results
            )
            report_lines.append(f"**{category}**:")
            report_lines.append(f"- Average Test Loss: {avg_loss:.6f}")
            report_lines.append(f"- Average Training Time: {avg_time:.2f}s")
            report_lines.append("")

    report_lines.append("---")
    report_lines.append("")

    # Convergence analysis
    report_lines.append("## Convergence Analysis")
    report_lines.append("")
    report_lines.append(
        "| Model | Dataset | Converged at Epoch | Final Loss Improvement |"
    )
    report_lines.append(
        "|-------|---------|-------------------|------------------------|"
    )

    for result in successful_results:
        converged = result.get("converged_epoch", result["epochs"])
        report_lines.append(
            f"| {result['model']} | {result['dataset']} | "
            f"{converged}/{result['epochs']} | "
            f"{result['best_val_loss']:.6f} |"
        )

    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")

    # Recommendations
    report_lines.append("## Recommendations")
    report_lines.append("")

    best_accuracy = sorted_models[0]
    best_speed = sorted_by_speed[0]

    report_lines.append("### Best Overall Accuracy")
    report_lines.append(
        f"**{best_accuracy[0]}** - Average Test Loss: "
        f"{best_accuracy[1]['avg_loss']:.6f}"
    )
    report_lines.append("")

    report_lines.append("### Fastest Training")
    report_lines.append(
        f"**{best_speed[0]}** - Average Time: {best_speed[1]['avg_time']:.2f}s"
    )
    report_lines.append("")

    # Best balance
    efficiency_scores = {
        model: perf["avg_loss"] * (perf["avg_time"] / fastest_time)
        for model, perf in model_avg_performance.items()
    }
    best_balance = min(efficiency_scores.items(), key=lambda x: x[1])

    report_lines.append("### Best Speed/Accuracy Balance")
    report_lines.append(
        f"**{best_balance[0]}** - Efficiency Score: {best_balance[1]:.6f}"
    )
    report_lines.append("")

    report_lines.append("### Use Case Recommendations")
    report_lines.append("")
    report_lines.append("- **Production (Speed Critical)**: " + best_speed[0])
    report_lines.append("- **Research (Accuracy Critical)**: " + best_accuracy[0])
    report_lines.append("- **Balanced Workloads**: " + best_balance[0])
    report_lines.append("")

    # Failures
    if failed_results:
        report_lines.append("---")
        report_lines.append("")
        report_lines.append("## Failed Benchmarks")
        report_lines.append("")
        for failed in failed_results:
            report_lines.append(
                f"- **{failed['model']}** on **{failed['dataset']}**: {failed['error']}"
            )
        report_lines.append("")

    # Footer
    report_lines.append("---")
    report_lines.append("")
    report_lines.append("*Report generated by TSForecaster benchmarking system*")
    report_lines.append("")

    # Write report
    with open(output_file, "w") as f:
        f.write("\n".join(report_lines))

    print(f"Report generated: {output_file}")
    return output_file


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 generate_benchmark_report.py <benchmark_results.json>")
        print("\nOr to use the latest benchmark results:")
        results_dir = Path("./benchmark_results")
        if results_dir.exists():
            json_files = list(results_dir.glob("benchmark_results_*.json"))
            if json_files:
                latest = max(json_files, key=lambda p: p.stat().st_mtime)
                print(f"  python3 generate_benchmark_report.py {latest}")
        sys.exit(1)

    results_file = sys.argv[1]
    print(f"Loading benchmark results from: {results_file}")

    results_data = load_results(results_file)
    output_file = generate_report(results_data)

    print(f"\n✅ Benchmark report created: {output_file}")
    print("\nView the report:")
    print(f"  cat {output_file}")


if __name__ == "__main__":
    main()
