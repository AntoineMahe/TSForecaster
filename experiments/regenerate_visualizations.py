#!/usr/bin/env python3
"""
Regenerate visualizations for a specific experiment with fixed denormalization and
metadata.
"""

import json
import logging
import sys
from pathlib import Path

import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from data_pipeline import TimeSeriesDataPipeline  # noqa: E402
from models.multi_granularity_attention import MultiGranularityAttention  # noqa: E402
from multi_granularity_pipeline import MultiGranularityDataPipeline  # noqa: E402
from visualization import analyze_predictions  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def regenerate_visualizations(experiment_dir: str, experiment_id: str):
    """
    Regenerate visualizations for a specific experiment.

    Args:
        experiment_dir: Path to experiment results directory
        experiment_id: ID of experiment to regenerate (e.g., 'exp_0022')
    """
    experiment_path = Path(experiment_dir)

    # Load experiment state
    state_file = experiment_path / "experiment_state.json"
    if not state_file.exists():
        raise FileNotFoundError(f"Experiment state not found: {state_file}")

    with open(state_file) as f:
        state = json.load(f)

    # Find experiment config in state
    exp_config = None
    for exp in state["experiments"]:
        if exp["experiment_id"] == experiment_id:
            exp_config = exp
            break

    if exp_config is None:
        raise ValueError(f"Experiment {experiment_id} not found in state")

    logger.info(f"Regenerating visualizations for {experiment_id}")
    logger.info(
        f"Model: {exp_config['model_type']} ({exp_config['architecture_size']})"
    )
    logger.info(f"Training: {exp_config['training_scheme']}")

    # Load original YAML config
    config_path = Path(state["config_path"])
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        yaml_config = yaml.safe_load(f)

    exp_cfg = yaml_config["experiment"]

    # Build Config object
    data_cfg = exp_cfg["data"]

    # Get forecast_horizon from data config or exp_config (can be in either location)
    forecast_horizon = data_cfg.get(
        "forecast_horizon", exp_config.get("forecast_horizon", 1)
    )

    # Get sequence_length from data config or exp_config
    sequence_length = data_cfg.get(
        "sequence_length", exp_config.get("sequence_length", 60)
    )

    data_config = DataConfig(
        product=data_cfg["product"],
        forecast_horizon=forecast_horizon,
        sequence_length=sequence_length,
        target_columns=data_cfg["target_columns"],
        use_multi_granularity=data_cfg.get("use_multi_granularity", False),
        granularities=data_cfg.get("granularities", []),
        steps_per_granularity=data_cfg.get("steps_per_granularity", {}),
        # CRITICAL: Apply stratified sampling settings from training config
        use_stratified_sampling=data_cfg.get("use_stratified_sampling", False),
        stratified_years=data_cfg.get("stratified_years", 3.0),
        stratified_periods=data_cfg.get("stratified_periods", 3),
        stratified_strategy=data_cfg.get("stratified_strategy", "distributed"),
        # Apply runtime granularity computation settings
        compute_runtime_granularities=data_cfg.get(
            "compute_runtime_granularities", False
        ),
        base_granularity_for_computation=data_cfg.get(
            "base_granularity_for_computation"
        ),
        # CRITICAL: Apply train/val/test split ratios (defaults: 0.7/0.2/0.1)
        train_ratio=data_cfg.get("train_ratio", 0.7),
        val_ratio=data_cfg.get("val_ratio", 0.2),
        test_ratio=data_cfg.get("test_ratio", 0.1),
    )

    model_config = ModelConfig(
        model_type=exp_config["model_type"],
        hidden_units=exp_config["model_params"].get("hidden_units", [128, 64]),
        use_distributional=(exp_config["distribution_type"] == "distributional"),
        quantiles=exp_config["distribution_params"].get("quantiles", [0.5]),
        dropout=exp_config["model_params"].get("dropout", 0.1),
        attention_dim=exp_config["model_params"].get("attention_dim", 128),
    )

    training_config = TrainingConfig(
        epochs=exp_cfg["training"]["epochs"],
        learning_rate=exp_cfg["training"]["learning_rate"],
        batch_size=data_cfg.get("batch_size", 32),
        patience=exp_cfg["training"].get("early_stopping_patience", 10),
        training_scheme=exp_config["training_scheme"],
    )

    # K-Fold configuration: Check if K-fold was actually used during training
    # NOTE: experiment_runner.py had a bug where it didn't pass K-fold settings to
    # DataConfig
    # This was fixed, but old experiments may have been trained with ratio split despite
    # config saying K-fold
    # We detect this by checking if 'kfold_actually_used' is in experiment state (new
    # experiments)
    # or by defaulting to ratio split for old experiments (safer default)
    kfold_actually_used = exp_config.get("kfold_actually_used", False)

    if (
        "kfold" in exp_cfg
        and exp_cfg["kfold"].get("enabled", False)
        and kfold_actually_used
    ):
        # K-fold was both configured AND actually used
        data_config.use_kfold = True
        data_config.n_folds = exp_cfg["kfold"].get("n_folds", 3)
        data_config.test_idx = exp_config.get("test_idx", 2)
        data_config.val_idx = exp_config.get("val_idx", 1)
        logger.info(
            f"Using K-fold split: {data_config.n_folds} folds, "
            f"test_idx={data_config.test_idx}, val_idx={data_config.val_idx}"
        )
    else:
        # Use ratio-based split (either K-fold not configured, or old experiment without
        # kfold_actually_used flag)
        data_config.use_kfold = False
        logger.info(
            f"Using ratio-based split: {data_config.train_ratio}/"
            f"{data_config.val_ratio}/{data_config.test_ratio}"
        )

    # Add GRAD params if applicable
    if (
        exp_config["training_scheme"] == "grad"
        and "superbatch_size" in exp_config["training_params"]
    ):
        training_config.superbatch_size = exp_config["training_params"][
            "superbatch_size"
        ]

    logging_config = LoggingConfig(
        log_dir=Path("logs"),
        checkpoint_dir=Path("checkpoints"),
        result_dir=Path("results"),
    )

    config = Config(
        data=data_config,
        model=model_config,
        training=training_config,
        logging=logging_config,
        experiment_name=f"regen_{experiment_id}",
    )

    # Load data pipeline
    logger.info("Loading data pipeline...")
    if data_config.use_multi_granularity:
        pipeline = MultiGranularityDataPipeline(config)
    else:
        pipeline = TimeSeriesDataPipeline(config)

    train_dataset, val_dataset, test_dataset = pipeline.build_datasets()

    # Count batches for reporting (actual sample counts will be collected during
    # prediction)

    train_batches = sum(1 for _ in train_dataset)
    val_batches = sum(1 for _ in val_dataset)
    test_batches = sum(1 for _ in test_dataset)
    logger.info(
        f"Dataset batches: train={train_batches}, val={val_batches}, "
        f"test={test_batches}"
    )

    # Load model
    logger.info("Loading model...")
    checkpoint_dir = experiment_path / "checkpoints" / experiment_id
    checkpoint_path = checkpoint_dir / "best_model"
    # Check if checkpoint files exist (TensorFlow saves .index and .data files)
    if not (checkpoint_dir / "best_model.index").exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}.index")

    # Recreate model
    output_dim = len(data_config.target_columns)

    # Determine if model is distributional based on distribution_type
    use_distributional = (
        exp_config.get("distribution_type", "point") == "distributional"
    )

    model = MultiGranularityAttention(
        granularities=data_config.granularities,
        attention_dim=exp_config["model_params"].get("attention_dim", 128),
        hidden_units=exp_config["model_params"].get("hidden_units", [128, 64]),
        forecast_horizon=data_config.forecast_horizon,
        output_dim=output_dim,
        dropout=exp_config["model_params"].get("dropout", 0.1),
        use_distributional=use_distributional,
        quantiles=model_config.quantiles if use_distributional else None,
    )

    # Build model with sample data
    for x_sample, _ in test_dataset.take(1):
        _ = model(x_sample, training=False)
        break

    # Load weights
    model.load_weights(str(checkpoint_path))
    logger.info(f"✓ Loaded model from {checkpoint_path}")

    # Create denormalization function using extracted utility
    from visualization import create_denormalization_function

    denormalize_fn = create_denormalization_function(pipeline)

    # Prepare configurations for visualization using extracted utilities
    from visualization import (
        prepare_data_config,
        prepare_model_config,
        prepare_training_config,
    )

    # Create mock exp object with necessary attributes for config preparation
    class MockExp:
        def __init__(self, exp_config):
            self.model_type = exp_config["model_type"]
            self.architecture_size = exp_config["architecture_size"]
            self.model_params = exp_config["model_params"]
            self.training_scheme = exp_config["training_scheme"]
            self.training_params = exp_config["training_params"]
            self.forecast_horizon = None  # Will use config value
            # Add K-fold indices if present in exp_config
            if "test_idx" in exp_config:
                self.test_idx = exp_config["test_idx"]
            if "val_idx" in exp_config:
                self.val_idx = exp_config["val_idx"]

    # Create mock config object
    class MockConfig:
        def __init__(self, model_cfg, training_cfg, data_cfg):
            self.model = type(
                "obj",
                (object,),
                {
                    "use_distributional": model_cfg.use_distributional,
                    "quantiles": model_cfg.quantiles,
                },
            )()
            self.training = type(
                "obj",
                (object,),
                {
                    "epochs": training_cfg.epochs,
                    "batch_size": training_cfg.batch_size,
                    "learning_rate": training_cfg.learning_rate,
                },
            )()
            self.data = type(
                "obj",
                (object,),
                {
                    "product": data_cfg.product,
                    "forecast_horizon": data_cfg.forecast_horizon,
                    "sequence_length": sequence_length,
                    "target_columns": data_cfg.target_columns,
                    "use_multi_granularity": data_cfg.use_multi_granularity,
                    "granularities": data_cfg.granularities,
                    "steps_per_granularity": data_cfg.steps_per_granularity,
                    "use_stratified_sampling": data_cfg.use_stratified_sampling,
                    "stratified_years": data_cfg.stratified_years,
                    "stratified_periods": data_cfg.stratified_periods,
                    "use_kfold": data_cfg.use_kfold,
                    "n_folds": getattr(data_cfg, "n_folds", None),
                    "train_ratio": data_cfg.train_ratio,
                    "val_ratio": data_cfg.val_ratio,
                    "test_ratio": data_cfg.test_ratio,
                },
            )()

    mock_exp = MockExp(exp_config)
    mock_config = MockConfig(model_config, training_config, data_config)

    # Prepare configurations using standardized utilities
    model_config_for_viz = prepare_model_config(
        mock_exp, mock_config, include_extended_fields=True
    )
    training_config_for_viz = prepare_training_config(mock_exp, mock_config)

    # Calculate dataset sizes for visualization
    approx_batch_size = training_config.batch_size
    dataset_sizes = {
        "train": train_batches * approx_batch_size,
        "val": val_batches * approx_batch_size,
        "test": test_batches * approx_batch_size,
    }

    data_config_for_viz = prepare_data_config(
        mock_exp, mock_config, include_dataset_sizes=True, dataset_sizes=dataset_sizes
    )

    # Generate visualizations
    logger.info("Generating visualizations...")
    viz_output_dir = experiment_path / "visualizations_regenerated"

    # Pass timestamps directly - analyze_predictions will handle slicing to match actual
    # predictions
    timestamps_for_viz = (
        pipeline.test_timestamps if hasattr(pipeline, "test_timestamps") else None
    )

    viz_result = analyze_predictions(
        model=model,
        test_dataset=test_dataset,
        experiment_name=experiment_id,
        output_dir=str(viz_output_dir),
        feature_names=data_config.target_columns,
        denormalize_fn=denormalize_fn,
        save_html_report=True,
        model_config=model_config_for_viz,
        training_config=training_config_for_viz,
        data_config=data_config_for_viz,
        timestamps_data=timestamps_for_viz,
    )

    logger.info(f"✓ Visualizations saved to {viz_result['output_dir']}")
    if "html_report" in viz_result:
        logger.info(f"✓ HTML Report: {viz_result['html_report']}")

    logger.info("\n" + "=" * 80)
    logger.info("REGENERATION COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Check visualizations at: {viz_result['output_dir']}")
    logger.info("\nKey files:")
    logger.info(
        "  - enhanced_prediction_with_context.png (with time axis & real prices)"
    )
    logger.info("  - multi_sample_overview.png (confidence intervals)")
    logger.info(f"  - {experiment_id}_report.html (shows training scheme)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Regenerate visualizations for an experiment"
    )
    parser.add_argument(
        "--experiment-dir",
        type=str,
        required=True,
        help="Path to experiment results directory",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        required=True,
        help="Experiment ID to regenerate (e.g., exp_0022)",
    )

    args = parser.parse_args()

    regenerate_visualizations(args.experiment_dir, args.experiment_id)
