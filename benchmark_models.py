#!/usr/bin/env python3
"""
Benchmark all model architectures on synthetic datasets.

Tests all 8 models (MLP, CNN, MHCNN, RNN, LSTM, GRU, Attention, MultiHeadAttention)
on easy/medium/hard synthetic patterns to evaluate:
- Convergence speed
- Final loss/MAE
- Training time
- Prediction quality

Generates a comprehensive benchmark report.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from data_pipeline import TimeSeriesDataPipeline
from models import CNN, GRU, LSTM, MHCNN, MLP, RNN, Attention, MultiHeadAttention
from trainer import Trainer

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Benchmark configuration
MODELS = {
    "MLP": {"class": MLP, "hidden_units": [64, 32]},
    "CNN": {"class": CNN, "hidden_units": [64, 32]},
    "MHCNN": {"class": MHCNN, "hidden_units": [64, 32]},
    "RNN": {"class": RNN, "lstm_units": [64, 32]},
    "LSTM": {"class": LSTM, "lstm_units": [64, 32]},
    "GRU": {"class": GRU, "lstm_units": [64, 32]},
    "Attention": {"class": Attention, "hidden_units": [64, 32], "attention_dim": 64},
    "MultiHeadAttention": {
        "class": MultiHeadAttention,
        "hidden_units": [64, 32],
        "attention_dim": 64,
    },
}

DATASETS = ["easy", "medium", "hard"]

BENCHMARK_CONFIG = {
    "epochs": 50,
    "batch_size": 32,
    "learning_rate": 0.001,
    "sequence_length": 12,
    "forecast_horizon": 1,
}


def create_model(model_name, config):
    """Create model instance based on name and config."""
    model_config = MODELS[model_name]
    model_class = model_config["class"]
    output_dim = config.data.get_num_outputs()

    # Special handling for different model types
    if model_name == "MultiHeadAttention":
        return model_class(config, output_dim=output_dim, num_heads=4)
    else:
        return model_class(config, output_dim=output_dim)


def run_benchmark(model_name, dataset_name, epochs=50):
    """
    Run a single benchmark: train one model on one dataset.

    Returns:
        dict with benchmark results
    """
    logger.info("=" * 80)
    logger.info(f"Benchmarking: {model_name} on {dataset_name}")
    logger.info("=" * 80)

    # Create run ID for this benchmark
    run_id = f"{model_name}_{dataset_name}_{datetime.now():%Y%m%d_%H%M%S}"

    # Create config with centralized directory structure
    model_config_dict = MODELS[model_name]

    config = Config(
        data=DataConfig(
            product=dataset_name,
            source_type="synthetic",
            sequence_length=BENCHMARK_CONFIG["sequence_length"],
            forecast_horizon=BENCHMARK_CONFIG["forecast_horizon"],
        ),
        model=ModelConfig(
            model_type=model_name,
            hidden_units=model_config_dict.get("hidden_units", [64, 32]),
            lstm_units=model_config_dict.get("lstm_units"),
            attention_dim=model_config_dict.get("attention_dim", 64),
            dropout=0.1,
            activation="relu",
        ),
        training=TrainingConfig(
            epochs=epochs,
            batch_size=BENCHMARK_CONFIG["batch_size"],
            learning_rate=BENCHMARK_CONFIG["learning_rate"],
            patience=100,  # Disable early stopping for fair comparison
        ),
        logging=LoggingConfig(
            log_dir=Path(f"./logs/{run_id}"),
            checkpoint_dir=Path(f"./checkpoints/{run_id}"),
            result_dir=Path(f"./results/{run_id}"),
            tensorboard_dir=Path(f"./logs/{run_id}/tensorboard"),
            log_frequency=1000,  # Reduce logging verbosity
        ),
        experiment_name=run_id,
    )

    try:
        # Build data pipeline
        logger.info(f"Loading {dataset_name} synthetic data...")
        pipeline = TimeSeriesDataPipeline(config)
        train_dataset, val_dataset, test_dataset = pipeline.build_datasets()

        # Create model
        logger.info(f"Creating {model_name} model...")
        model = create_model(model_name, config)

        # Create trainer
        trainer = Trainer(model, config)

        # Train and measure time
        logger.info(f"Training for {epochs} epochs...")
        start_time = time.time()

        trainer.train(train_dataset, val_dataset)

        training_time = time.time() - start_time

        # Evaluate on test set
        logger.info("Evaluating on test set...")
        trainer.restore_best_checkpoint()
        test_loss, test_mae = trainer.validate(test_dataset)

        # Collect results
        results = {
            "model": model_name,
            "dataset": dataset_name,
            "epochs": epochs,
            "training_time": training_time,
            "time_per_epoch": training_time / epochs,
            "best_val_loss": float(trainer.best_val_loss),
            "test_loss": float(test_loss),
            "test_mae": float(test_mae),
            "converged_epoch": epochs - trainer.epochs_without_improvement,
            "config": {
                "batch_size": BENCHMARK_CONFIG["batch_size"],
                "learning_rate": BENCHMARK_CONFIG["learning_rate"],
                "sequence_length": BENCHMARK_CONFIG["sequence_length"],
                "hidden_units": model_config_dict.get(
                    "hidden_units", model_config_dict.get("lstm_units")
                ),
            },
        }

        logger.info("=" * 80)
        logger.info(f"Results for {model_name} on {dataset_name}:")
        logger.info(
            f"  Training time: {training_time:.2f}s "
            f"({training_time / epochs:.2f}s/epoch)"
        )
        logger.info(f"  Best val loss: {trainer.best_val_loss:.6f}")
        logger.info(f"  Test loss: {test_loss:.6f}")
        logger.info(f"  Test MAE: {test_mae:.6f}")
        logger.info("=" * 80)

        return results

    except Exception as e:
        logger.error(
            f"Benchmark failed for {model_name} on {dataset_name}: {e}", exc_info=True
        )
        return {
            "model": model_name,
            "dataset": dataset_name,
            "error": str(e),
            "status": "failed",
        }


def main():
    """Run all benchmarks and generate report."""
    logger.info("=" * 80)
    logger.info("FORCAST MODEL BENCHMARKING")
    logger.info("=" * 80)
    logger.info(f"Models to benchmark: {list(MODELS.keys())}")
    logger.info(f"Datasets: {DATASETS}")
    logger.info(f"Epochs per run: {BENCHMARK_CONFIG['epochs']}")
    logger.info("=" * 80)

    # Create results directory
    results_dir = Path("./benchmark_results")
    results_dir.mkdir(exist_ok=True)

    # Run all benchmarks
    all_results = []
    total_start = time.time()

    for dataset in DATASETS:
        for model_name in MODELS:
            result = run_benchmark(
                model_name, dataset, epochs=BENCHMARK_CONFIG["epochs"]
            )
            all_results.append(result)

            # Save intermediate results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            intermediate_file = results_dir / f"benchmark_intermediate_{timestamp}.json"
            with open(intermediate_file, "w") as f:
                json.dump(all_results, f, indent=2)

    total_time = time.time() - total_start

    # Save final results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"benchmark_results_{timestamp}.json"

    benchmark_summary = {
        "timestamp": timestamp,
        "total_time": total_time,
        "config": BENCHMARK_CONFIG,
        "models": list(MODELS.keys()),
        "datasets": DATASETS,
        "results": all_results,
    }

    with open(results_file, "w") as f:
        json.dump(benchmark_summary, f, indent=2)

    logger.info("=" * 80)
    logger.info("BENCHMARKING COMPLETE!")
    logger.info("=" * 80)
    logger.info(
        f"Total benchmarking time: {total_time:.2f}s ({total_time / 60:.2f} minutes)"
    )
    logger.info(f"Results saved to: {results_file}")
    logger.info("=" * 80)

    # Print summary table
    print_summary_table(all_results)

    return results_file


def print_summary_table(results):
    """Print a summary table of benchmark results."""
    print("\n" + "=" * 100)
    print("BENCHMARK SUMMARY")
    print("=" * 100)

    # Group by dataset
    for dataset in DATASETS:
        print(f"\n{dataset.upper()} Dataset:")
        print("-" * 100)
        print(
            f"{'Model':<20} {'Train Time':<12} {'Val Loss':<12} {'Test Loss':<12} "
            f"{'Test MAE':<12}"
        )
        print("-" * 100)

        dataset_results = [
            r for r in results if r.get("dataset") == dataset and "error" not in r
        ]
        dataset_results.sort(key=lambda x: x.get("test_loss", float("inf")))

        for result in dataset_results:
            print(
                f"{result['model']:<20} "
                f"{result['training_time']:>10.2f}s "
                f"{result['best_val_loss']:>11.6f} "
                f"{result['test_loss']:>11.6f} "
                f"{result['test_mae']:>11.6f}"
            )

    print("=" * 100)


if __name__ == "__main__":
    results_file = main()
    print(f"\nBenchmark results saved to: {results_file}")
    print("\nTo generate a detailed report, run:")
    print(f"  python3 generate_benchmark_report.py {results_file}")
