#!/usr/bin/env python3
"""
Generate visualizations for completed experiments.

This script loads completed experiment checkpoints and generates:
- Multi-step prediction plots vs ground truth
- Error analysis
- Model cards with experiment characteristics
- HTML reports

Usage:
    # Generate for best N models
    python experiments/generate_visualizations.py --experiment my_experiment --top-n 3

    # Generate for specific experiment IDs
    python experiments/generate_visualizations.py --experiment my_experiment --exp-ids
    exp_0004 exp_0014

    # Generate for all completed experiments
    python experiments/generate_visualizations.py --experiment my_experiment --all
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from data_pipeline import TimeSeriesDataPipeline
from models.distributional import create_distributional_model
from visualization import analyze_predictions


def load_experiment_data(experiment_name: str):
    """Load experiment summary and state."""
    results_dir = Path("experiments/results") / experiment_name

    with open(results_dir / "experiment_summary.json") as f:
        summary = json.load(f)

    with open(results_dir / "experiment_state.json") as f:
        state = json.load(f)

    with open(results_dir.parent.parent / f"{experiment_name}.yaml") as f:
        exp_yaml = yaml.safe_load(f)["experiment"]

    return summary, state, exp_yaml, results_dir


def create_config_from_exp(exp, exp_yaml):
    """Create Config object from experiment config."""
    data_config = DataConfig(
        product=exp_yaml["data"]["product"],
        sequence_length=exp_yaml["data"]["sequence_length"],
        forecast_horizon=exp_yaml["data"]["forecast_horizon"],
        target_columns=exp_yaml["data"]["target_columns"],
    )

    # Build model config with model-specific params
    model_config_kwargs = {
        "model_type": exp["model_type"],
        "use_distributional": (exp["distribution_type"] == "distributional"),
        "quantiles": exp["distribution_params"].get("quantiles", [0.5]),
    }

    # Add general model params that ModelConfig accepts
    params = exp["model_params"]
    if "hidden_units" in params:
        model_config_kwargs["hidden_units"] = params["hidden_units"]
    if "dropout" in params:
        model_config_kwargs["dropout"] = params["dropout"]
    if "activation" in params:
        model_config_kwargs["activation"] = params["activation"]
    if "attention_dim" in params:
        model_config_kwargs["attention_dim"] = params["attention_dim"]

    model_config = ModelConfig(**model_config_kwargs)

    training_config = TrainingConfig(batch_size=exp_yaml["data"]["batch_size"])

    logging_config = LoggingConfig(
        log_dir=Path("logs"), checkpoint_dir=Path("checkpoints")
    )

    return Config(
        data=data_config,
        model=model_config,
        training=training_config,
        logging=logging_config,
        experiment_name=exp["experiment_id"],
    )


def create_model_from_exp(exp, config, output_dim):
    """Create model from experiment config."""
    model_type = exp["model_type"].lower()
    params = exp["model_params"]

    # Create model using the same approach as experiment_runner
    if model_type == "informer":
        # Extract Informer-specific params
        informer_params = {
            k: v
            for k, v in params.items()
            if k in ["d_model", "n_heads", "e_layers", "d_layers", "d_ff", "factor"]
        }
        model = create_distributional_model(
            model_type="informer",
            config=config,
            output_dim=output_dim,
            quantiles=config.model.quantiles,
            **informer_params,
        )
    elif model_type == "attention":
        # Attention uses config-based parameters, not kwargs
        model = create_distributional_model(
            model_type="attention",
            config=config,
            output_dim=output_dim,
            quantiles=config.model.quantiles,
        )
    elif model_type == "transformerdecoder":
        # Extract Decoder-specific params
        decoder_params = {
            k: v
            for k, v in params.items()
            if k in ["d_model", "n_heads", "n_layers", "d_ff", "dropout"]
        }
        model = create_distributional_model(
            model_type="decoder",
            config=config,
            output_dim=output_dim,
            quantiles=config.model.quantiles,
            **decoder_params,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def generate_visualization_for_exp(exp_id: str, exp, exp_yaml, results_dir: Path):
    """Generate visualizations for a single experiment."""
    print(f"\nProcessing {exp_id}: {exp['model_name']}")
    print("-" * 80)

    # Create config
    config = create_config_from_exp(exp, exp_yaml)

    # Load data
    print("  Loading data...")
    pipeline = TimeSeriesDataPipeline(config)
    train_dataset, val_dataset, test_dataset = pipeline.build_datasets()

    # Get denormalization function and timestamps from pipeline
    # The pipeline stores normalization stats (feature_mean, feature_std) and timestamps
    denormalize_fn = None
    if hasattr(pipeline, "feature_mean") and pipeline.feature_mean is not None:
        # Get target column indices to denormalize only predicted features
        target_indices = config.data.get_target_indices()
        target_mean = pipeline.feature_mean[target_indices]
        target_std = pipeline.feature_std[target_indices]

        def denormalize_fn(data):
            """Denormalize using pipeline's normalization statistics."""
            # data shape: (samples, horizon, n_targets) or (samples, horizon, n_targets,
            # n_quantiles)
            return data * target_std + target_mean

    # Get timestamps if available
    timestamps_data = None
    if hasattr(pipeline, "test_timestamps") and pipeline.test_timestamps is not None:
        timestamps_data = pipeline.test_timestamps
        print(f"  Found {len(timestamps_data)} timestamps for test set")

    # Create model
    print(f"  Creating model: {exp['model_type']}...")
    output_dim = len(config.data.target_columns)
    model = create_model_from_exp(exp, config, output_dim)

    # Build model
    for x_sample, _ in test_dataset.take(1):
        _ = model(x_sample, training=False)
        break

    # Load weights
    checkpoint_path = results_dir / "checkpoints" / exp_id / "best_model"
    print(f"  Loading checkpoint: {checkpoint_path}")

    # Check for checkpoint index file (TF checkpoint format)
    if not (checkpoint_path.parent / (checkpoint_path.name + ".index")).exists():
        print(f"  ✗ Checkpoint not found: {checkpoint_path}")
        return False

    model.load_weights(str(checkpoint_path))

    # Generate visualizations
    print("  Generating visualizations...")
    viz_output_dir = results_dir / "visualizations"

    # Prepare model and training config for model card
    model_card_config = {
        "model_type": exp["model_type"],
        "architecture_size": exp["architecture_size"],
        "use_distributional": (exp["distribution_type"] == "distributional"),
        "quantiles": exp["distribution_params"].get("quantiles", []),
        "sequence_length": config.data.sequence_length,
        "forecast_horizon": config.data.forecast_horizon,
        "target_columns": config.data.target_columns,
        **exp["model_params"],
    }

    training_card_config = {
        "training_scheme": exp["training_scheme"],
        "batch_size": config.training.batch_size,
        **exp["training_params"],
    }

    try:
        viz_result = analyze_predictions(
            model=model,
            test_dataset=test_dataset,
            experiment_name=exp_id,
            output_dir=str(viz_output_dir),
            feature_names=config.data.target_columns,
            denormalize_fn=denormalize_fn,
            save_html_report=True,
            model_config=model_card_config,
            training_config=training_card_config,
            timestamps_data=timestamps_data,
            input_sequence_length=config.data.sequence_length,
        )

        print(f"  ✓ Visualizations: {viz_result['output_dir']}")
        if "html_report" in viz_result:
            print(f"  ✓ Model card: {viz_result['html_report']}")

        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Generate visualizations for completed experiments"
    )
    parser.add_argument("--experiment", required=True, help="Experiment name")
    parser.add_argument(
        "--top-n", type=int, help="Generate for top N models by test MAE"
    )
    parser.add_argument(
        "--exp-ids", nargs="+", help="Specific experiment IDs to visualize"
    )
    parser.add_argument(
        "--all", action="store_true", help="Generate for all completed experiments"
    )

    args = parser.parse_args()

    # Load experiment data
    print(f"Loading experiment: {args.experiment}")
    summary, state, exp_yaml, results_dir = load_experiment_data(args.experiment)

    # Create exp_id to config mapping
    exp_configs = {exp["experiment_id"]: exp for exp in state["experiments"]}

    # Determine which experiments to visualize
    exp_ids_to_process = []

    if args.all:
        # All completed experiments
        exp_ids_to_process = [
            exp_id
            for exp_id, result in state["results"].items()
            if result["status"] == "completed"
        ]
        print(
            f"Generating visualizations for all {len(exp_ids_to_process)} completed "
            "experiments"
        )
    elif args.exp_ids:
        # Specific experiment IDs
        exp_ids_to_process = args.exp_ids
        print(
            f"Generating visualizations for {len(exp_ids_to_process)} specified "
            "experiments"
        )
    elif args.top_n:
        # Top N models
        best_models = summary["best_models"]["overall"][: args.top_n]
        exp_ids_to_process = [m["experiment_id"] for m in best_models]
        print(f"Generating visualizations for top {args.top_n} models:")
        for i, model_info in enumerate(best_models, 1):
            print(
                f"  {i}. {model_info['experiment_id']}: {model_info['model_name']} "
                f"(MAE: {model_info['test_mae']:.6f})"
            )
    else:
        # Default: top 3
        best_models = summary["best_models"]["overall"][:3]
        exp_ids_to_process = [m["experiment_id"] for m in best_models]
        print("Generating visualizations for top 3 models (use --top-n to change):")
        for i, model_info in enumerate(best_models, 1):
            print(
                f"  {i}. {model_info['experiment_id']}: {model_info['model_name']} "
                f"(MAE: {model_info['test_mae']:.6f})"
            )

    print("=" * 80)

    # Generate visualizations
    success_count = 0
    for exp_id in exp_ids_to_process:
        if exp_id not in exp_configs:
            print(f"\n✗ Experiment {exp_id} not found in state file")
            continue

        exp = exp_configs[exp_id]
        success = generate_visualization_for_exp(exp_id, exp, exp_yaml, results_dir)
        if success:
            success_count += 1

    print("\n" + "=" * 80)
    print(
        f"Completed: {success_count}/{len(exp_ids_to_process)} visualizations generated"
    )
    print(f"View results in: {results_dir / 'visualizations'}/")


if __name__ == "__main__":
    main()
