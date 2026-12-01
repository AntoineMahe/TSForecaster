#!/usr/bin/env python3
"""
Experiment Runner with Checkpoint/Resume Capability

Runs comprehensive model comparison experiments with:
- Progress tracking and time estimation
- Checkpoint/resume for interruption tolerance
- K-fold cross-validation support
- Distributional and point estimate models
- Multiple training schemes (Uniform, GRAD)

Usage:
    # Start new experiment
    python experiment_runner.py --config experiments/btc_multistep_comparison.yaml

    # Resume interrupted experiment
    python experiment_runner.py --config experiments/btc_multistep_comparison.yaml
    --resume

    # Dry run (time estimation only)
    python experiment_runner.py --config experiments/btc_multistep_comparison.yaml
    --dry-run
"""

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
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
from experiments.distributional_metrics import (
    evaluate_distributional_model,  # noqa: E402
)
from grad_trainer import GRADTrainer  # noqa: E402
from models import (  # noqa: E402
    CNN,
    GRU,
    LSTM,
    MLP,
    RNN,
    Attention,
    Informer,
    MultiHeadAttention,
    TransformerDecoder,
)
from models.distributional import create_distributional_model  # noqa: E402
from per_trainer import PERTrainer  # noqa: E402
from trainer import Trainer  # noqa: E402
from visualization import analyze_predictions  # noqa: E402


@dataclass
class ExperimentConfig:
    """Single experiment configuration."""

    experiment_id: str
    model_name: str
    model_type: str
    architecture_size: str
    model_params: dict[str, Any]
    training_scheme: str
    training_params: dict[str, Any]
    distribution_type: str
    distribution_params: dict[str, Any]
    fold_idx: int | None = None
    test_idx: int | None = None
    val_idx: int | None = None
    forecast_horizon: int | None = None  # Per-model forecast horizon
    sequence_length: int | None = None  # Per-model sequence length
    kfold_actually_used: bool = (
        False  # Track if K-fold was actually used during training
    )


@dataclass
class ExperimentResult:
    """Results from a single experiment run."""

    experiment_id: str
    status: str  # 'pending', 'running', 'completed', 'failed'
    start_time: str | None = None
    end_time: str | None = None
    duration_seconds: float | None = None

    # Metrics
    train_loss: float | None = None
    val_loss: float | None = None
    test_loss: float | None = None
    train_mae: float | None = None
    val_mae: float | None = None
    test_mae: float | None = None

    # Distributional metrics (if applicable)
    crps: float | None = None
    calibration_error: float | None = None
    sharpness: float | None = None

    # Model info
    num_parameters: int | None = None
    checkpoint_path: str | None = None

    # Error info
    error_message: str | None = None


class ExperimentRunner:
    """Manages experiment execution with checkpointing and progress tracking."""

    def __init__(self, config_path: str, resume: bool = False):
        """
        Initialize experiment runner.

        Args:
            config_path: Path to experiment YAML configuration
            resume: Whether to resume from previous run
        """
        self.config_path = Path(config_path)
        self.resume = resume

        # Load experiment configuration
        with open(config_path) as f:
            self.exp_config = yaml.safe_load(f)

        self.experiment_name = self.exp_config["experiment"]["name"]
        self.output_dir = Path("experiments/results") / self.experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self.setup_logging()

        # Experiment state file
        self.state_file = self.output_dir / "experiment_state.json"

        # Load or initialize experiment state
        self.experiments: list[ExperimentConfig] = []
        self.results: dict[str, ExperimentResult] = {}

        if resume and self.state_file.exists():
            self.load_state()
            self.logger.info(f"Resuming experiment from {self.state_file}")
        else:
            self.generate_experiments()
            self.logger.info(
                f"Starting new experiment with {len(self.experiments)} configurations"
            )

    def setup_logging(self):
        """Setup logging to file and console."""
        log_file = (
            self.output_dir
            / f"{self.experiment_name}_{datetime.now():%Y%m%d_%H%M%S}.log"
        )

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
        )
        self.logger = logging.getLogger(__name__)

    def generate_experiments(self):
        """Generate all experiment configurations from YAML."""
        exp_cfg = self.exp_config["experiment"]

        # Extract configuration dimensions
        models = exp_cfg["models"]
        training_schemes = exp_cfg["training_schemes"]
        distribution_types = exp_cfg["distribution_types"]
        kfold_config = exp_cfg["kfold"]

        # Generate k-fold indices
        n_folds = kfold_config["n_folds"]
        if kfold_config["run_all_folds"]:
            # All k*(k-1) combinations
            fold_combinations = []
            for test_idx in range(n_folds):
                for val_idx in range(n_folds - 1):
                    fold_combinations.append((test_idx, val_idx))
        else:
            # Single fold combination
            fold_combinations = [(n_folds - 1, n_folds - 2)]

        # Generate all experiment combinations
        experiment_id = 0
        for model in models:
            for training_scheme in training_schemes:
                for dist_type in distribution_types:
                    for test_idx, val_idx in fold_combinations:
                        exp = ExperimentConfig(
                            experiment_id=f"exp_{experiment_id:04d}",
                            model_name=model["name"],
                            model_type=model["type"],
                            architecture_size=model["architecture_size"],
                            model_params=model.get("params", {}),
                            training_scheme=training_scheme.get(
                                "type", training_scheme["name"]
                            ),  # Use type if present, fallback to name
                            training_params=training_scheme.get("params", {}),
                            distribution_type=dist_type["name"],
                            forecast_horizon=model.get(
                                "forecast_horizon"
                            ),  # Per-model horizon
                            sequence_length=model.get(
                                "sequence_length"
                            ),  # Per-model seq length
                            distribution_params=dist_type.get("params", {}),
                            fold_idx=experiment_id % len(fold_combinations),
                            test_idx=test_idx,
                            val_idx=val_idx,
                            kfold_actually_used=kfold_config.get(
                                "enabled", False
                            ),  # Track if K-fold is actually enabled
                        )

                        self.experiments.append(exp)
                        self.results[exp.experiment_id] = ExperimentResult(
                            experiment_id=exp.experiment_id, status="pending"
                        )

                        experiment_id += 1

        self.save_state()

    def save_state(self):
        """Save experiment state to file for resumption."""
        state = {
            "experiment_name": self.experiment_name,
            "config_path": str(self.config_path),
            "experiments": [asdict(exp) for exp in self.experiments],
            "results": {k: asdict(v) for k, v in self.results.items()},
            "last_updated": datetime.now().isoformat(),
        }

        with open(self.state_file, "w") as f:
            json.dump(state, f, indent=2)

    def load_state(self):
        """Load experiment state from file."""
        with open(self.state_file) as f:
            state = json.load(f)

        self.experiments = [ExperimentConfig(**exp) for exp in state["experiments"]]
        self.results = {k: ExperimentResult(**v) for k, v in state["results"].items()}

    def run_experiment(self, exp: ExperimentConfig) -> ExperimentResult:
        """
        Run a single experiment configuration.

        Args:
            exp: Experiment configuration

        Returns:
            ExperimentResult with metrics
        """
        result = self.results[exp.experiment_id]
        result.status = "running"
        result.start_time = datetime.now().isoformat()

        self.logger.info(f"\n{'=' * 80}")
        self.logger.info(
            f"Starting {exp.experiment_id}: {exp.model_name} + {exp.training_scheme} + "
            f"{exp.distribution_type}"
        )
        self.logger.info(f"Fold: test_idx={exp.test_idx}, val_idx={exp.val_idx}")
        self.logger.info(f"{'=' * 80}\n")

        try:
            start_time = time.time()

            # Check if this is a transfer learning experiment
            training_section = self.exp_config["experiment"].get("training", {})
            if training_section.get("pretrain_product") and training_section.get(
                "finetune_product"
            ):
                return self._run_transfer_learning_experiment(exp, result, start_time)

            # Create configuration object
            config = self.create_config(exp)

            # Load data and create datasets using TimeSeriesDataPipeline
            train_dataset, val_dataset, test_dataset, pipeline = self.load_data(
                config, exp
            )

            # Create model
            model = self.create_model(config, exp)

            # Build model with sample input to count parameters
            try:
                for x_sample, _ in train_dataset.take(1):
                    _ = model(x_sample, training=False)
                    break
                result.num_parameters = (
                    model.count_params() if hasattr(model, "count_params") else None
                )
            except Exception as e:
                self.logger.warning(f"Could not count parameters: {str(e)}")
                result.num_parameters = None

            # Create trainer
            trainer = self.create_trainer(model, config, exp)

            # Train model
            trainer.train(train_dataset=train_dataset, val_dataset=val_dataset)

            # Restore best model weights before evaluation
            trainer.restore_best_checkpoint()

            # Evaluate on datasets
            def evaluate_dataset(dataset):
                """Compute metrics on a dataset."""
                total_loss = 0.0
                total_mae = 0.0
                num_batches = 0

                for x_batch, y_batch in dataset:
                    loss = trainer.val_step(x_batch, y_batch)
                    total_loss += float(loss)
                    total_mae += float(trainer.val_mae_metric.result())
                    num_batches += 1

                return {
                    "loss": total_loss / num_batches if num_batches > 0 else 0.0,
                    "mae": total_mae / num_batches if num_batches > 0 else 0.0,
                }

            # Evaluate final model on all datasets
            train_metrics = evaluate_dataset(train_dataset.take(50))  # Sample for speed
            val_metrics = evaluate_dataset(val_dataset)
            test_metrics = evaluate_dataset(test_dataset)

            # Save results
            result.train_loss = float(train_metrics["loss"])
            result.val_loss = float(val_metrics["loss"])
            result.test_loss = float(test_metrics["loss"])
            result.train_mae = float(train_metrics["mae"])
            result.val_mae = float(val_metrics["mae"])
            result.test_mae = float(test_metrics["mae"])

            # Distributional metrics (if applicable)
            if exp.distribution_type == "distributional":
                dist_metrics = evaluate_distributional_model(
                    model, test_dataset, config.model.quantiles
                )
                result.crps = dist_metrics["crps"]
                result.calibration_error = dist_metrics["avg_calibration_error"]
                result.sharpness = dist_metrics.get("sharpness_90", 0.0)

            # Free train/val datasets — no longer needed after evaluation.
            # This reclaims ~8 GB of CPU RAM before visualization.
            import gc

            del train_dataset, val_dataset
            gc.collect()

            # Save checkpoint
            checkpoint_dir = self.output_dir / "checkpoints" / exp.experiment_id
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model.save_weights(str(checkpoint_dir / "best_model"))
            result.checkpoint_path = str(checkpoint_dir / "best_model")

            # Generate prediction visualizations
            try:
                self.logger.info(
                    f"Generating visualizations for {exp.experiment_id}..."
                )
                viz_output_dir = self.output_dir / "visualizations"

                # Create denormalization function using extracted utility
                from visualization import create_denormalization_function

                denormalize_fn = create_denormalization_function(pipeline)

                # Prepare configurations for visualization using extracted utilities
                from visualization import (
                    prepare_data_config,
                    prepare_model_config,
                    prepare_training_config,
                )

                model_config = prepare_model_config(
                    exp, config, include_extended_fields=True
                )
                training_config = prepare_training_config(exp, config)
                data_config_for_viz = prepare_data_config(exp, config)

                viz_result = analyze_predictions(
                    model=model,
                    test_dataset=test_dataset,
                    experiment_name=exp.experiment_id,
                    output_dir=str(viz_output_dir),
                    feature_names=config.data.target_columns,
                    denormalize_fn=denormalize_fn,
                    save_html_report=True,
                    model_config=model_config,
                    training_config=training_config,
                    data_config=data_config_for_viz,
                    timestamps_data=pipeline.test_timestamps
                    if hasattr(pipeline, "test_timestamps")
                    else None,
                )
                self.logger.info(
                    f"✓ Visualizations saved to {viz_result['output_dir']}"
                )
                if "html_report" in viz_result:
                    self.logger.info(f"✓ Model card: {viz_result['html_report']}")
            except Exception as viz_error:
                self.logger.warning(f"Failed to generate visualizations: {viz_error}")
                import traceback

                self.logger.warning(traceback.format_exc())

            result.status = "completed"
            result.duration_seconds = time.time() - start_time
            result.end_time = datetime.now().isoformat()

            self.logger.info(
                f"✓ Completed {exp.experiment_id} in {result.duration_seconds:.1f}s"
            )
            self.logger.info(
                f"  Test Loss: {result.test_loss:.6f}, Test MAE: {result.test_mae:.6f}"
            )

        except Exception as e:
            result.status = "failed"
            result.error_message = str(e)
            result.end_time = datetime.now().isoformat()

            self.logger.error(f"✗ Failed {exp.experiment_id}: {str(e)}")
            import traceback

            self.logger.error(traceback.format_exc())

        # Save state after each experiment
        self.save_state()

        return result

    def _run_transfer_learning_experiment(
        self, exp: ExperimentConfig, result: ExperimentResult, start_time: float
    ) -> ExperimentResult:
        """
        Run a two-stage transfer learning experiment: pretrain then finetune.

        Stage 1: Train on pretrain_product to convergence, save best weights.
        Stage 2: Load weights, switch to finetune_product, train with
        finetune_learning_rate.
        """
        exp_cfg = self.exp_config["experiment"]
        training_section = exp_cfg["training"]

        pretrain_product = training_section["pretrain_product"]
        finetune_product = training_section["finetune_product"]
        finetune_epochs = training_section.get(
            "finetune_epochs", training_section["epochs"]
        )
        finetune_lr = training_section.get(
            "finetune_learning_rate", training_section["learning_rate"] * 0.1
        )

        try:
            # === STAGE 1: Pretraining ===
            self.logger.info(f"\n{'=' * 80}")
            self.logger.info(f"STAGE 1: Pretraining on {pretrain_product}")
            self.logger.info(f"{'=' * 80}\n")

            # Create config with pretrain product
            config_pretrain = self.create_config(exp, product_override=pretrain_product)

            # Load pretrain data
            train_dataset, val_dataset, _, pipeline = self.load_data(
                config_pretrain, exp
            )

            # Create model
            model = self.create_model(config_pretrain, exp)

            # Build model with sample input
            for x_sample, _ in train_dataset.take(1):
                _ = model(x_sample, training=False)
                break
            result.num_parameters = (
                model.count_params() if hasattr(model, "count_params") else None
            )

            # Create trainer and train
            trainer = self.create_trainer(model, config_pretrain, exp)
            trainer.train(train_dataset=train_dataset, val_dataset=val_dataset)
            trainer.restore_best_checkpoint()

            # Save pretrained weights
            pretrain_weights_dir = (
                self.output_dir / "checkpoints" / exp.experiment_id / "pretrained"
            )
            pretrain_weights_dir.mkdir(parents=True, exist_ok=True)
            pretrain_weights_path = str(pretrain_weights_dir / "pretrained_model")
            model.save_weights(pretrain_weights_path)
            self.logger.info(f"Pretrained weights saved: {pretrain_weights_path}")

            # Free pretrain data
            import gc

            del train_dataset, val_dataset
            gc.collect()

            # === STAGE 2: Finetuning ===
            self.logger.info(f"\n{'=' * 80}")
            self.logger.info(f"STAGE 2: Finetuning on {finetune_product}")
            self.logger.info(f"{'=' * 80}\n")

            # Create config with finetune product and adjusted epochs/lr
            config_finetune = self.create_config(
                exp,
                product_override=finetune_product,
                epochs_override=finetune_epochs,
                lr_override=finetune_lr,
            )

            # Load finetune data
            train_dataset, val_dataset, test_dataset, pipeline = self.load_data(
                config_finetune, exp
            )

            # Create fresh trainer with finetuning settings
            trainer_ft = self.create_trainer(model, config_finetune, exp)
            trainer_ft.load_pretrained_weights(pretrain_weights_path)
            trainer_ft.prepare_for_finetuning(finetune_lr)

            # Train on finetune data
            trainer_ft.train(train_dataset=train_dataset, val_dataset=val_dataset)
            trainer_ft.restore_best_checkpoint()

            # Evaluate
            def evaluate_dataset(dataset):
                total_loss = 0.0
                total_mae = 0.0
                num_batches = 0
                for x_batch, y_batch in dataset:
                    loss = trainer_ft.val_step(x_batch, y_batch)
                    total_loss += float(loss)
                    total_mae += float(trainer_ft.val_mae_metric.result())
                    num_batches += 1
                return {
                    "loss": total_loss / num_batches if num_batches > 0 else 0.0,
                    "mae": total_mae / num_batches if num_batches > 0 else 0.0,
                }

            val_metrics = evaluate_dataset(val_dataset)
            test_metrics = evaluate_dataset(test_dataset)

            result.val_loss = float(val_metrics["loss"])
            result.test_loss = float(test_metrics["loss"])
            result.val_mae = float(val_metrics["mae"])
            result.test_mae = float(test_metrics["mae"])

            # Distributional metrics
            if exp.distribution_type == "distributional":
                dist_metrics = evaluate_distributional_model(
                    model, test_dataset, config_finetune.model.quantiles
                )
                result.crps = dist_metrics["crps"]
                result.calibration_error = dist_metrics["avg_calibration_error"]
                result.sharpness = dist_metrics.get("sharpness_90", 0.0)

            # Save final checkpoint
            checkpoint_dir = self.output_dir / "checkpoints" / exp.experiment_id
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model.save_weights(str(checkpoint_dir / "best_model"))
            result.checkpoint_path = str(checkpoint_dir / "best_model")

            result.status = "completed"
            result.duration_seconds = time.time() - start_time
            result.end_time = datetime.now().isoformat()

            self.logger.info(
                f"Transfer learning completed in {result.duration_seconds:.1f}s"
            )
            self.logger.info(
                f"  Test Loss: {result.test_loss:.6f}, Test MAE: {result.test_mae:.6f}"
            )

        except Exception as e:
            result.status = "failed"
            result.error_message = str(e)
            result.end_time = datetime.now().isoformat()
            self.logger.error(f"Transfer learning failed: {str(e)}")
            import traceback

            self.logger.error(traceback.format_exc())

        self.save_state()
        return result

    def create_config(
        self,
        exp: ExperimentConfig,
        product_override: str = None,
        epochs_override: int = None,
        lr_override: float = None,
    ) -> Config:
        """Create Config object from experiment configuration."""
        exp_cfg = self.exp_config["experiment"]

        # Create config components
        data_cfg = exp_cfg["data"]
        product = (
            product_override if product_override is not None else data_cfg["product"]
        )
        data_config_kwargs = {
            "product": product,
            # Use per-model forecast_horizon if set, otherwise fallback to data config
            "forecast_horizon": exp.forecast_horizon
            if exp.forecast_horizon is not None
            else data_cfg.get("forecast_horizon", 1),
            "target_columns": data_cfg["target_columns"],
        }

        # Handle multi-granularity vs single granularity
        if data_cfg.get("use_multi_granularity", False):
            data_config_kwargs["use_multi_granularity"] = True
            data_config_kwargs["granularities"] = data_cfg["granularities"]
            data_config_kwargs["steps_per_granularity"] = data_cfg[
                "steps_per_granularity"
            ]
            # Runtime granularity computation settings
            if "compute_runtime_granularities" in data_cfg:
                data_config_kwargs["compute_runtime_granularities"] = data_cfg[
                    "compute_runtime_granularities"
                ]
            if "base_granularity_for_computation" in data_cfg:
                data_config_kwargs["base_granularity_for_computation"] = data_cfg[
                    "base_granularity_for_computation"
                ]
            # Stratified sampling settings (ratio-based)
            if "use_stratified_sampling" in data_cfg:
                data_config_kwargs["use_stratified_sampling"] = data_cfg[
                    "use_stratified_sampling"
                ]
            if "stratified_ratio" in data_cfg:
                data_config_kwargs["stratified_ratio"] = data_cfg["stratified_ratio"]
            if "stratified_periods" in data_cfg:
                data_config_kwargs["stratified_periods"] = data_cfg[
                    "stratified_periods"
                ]
            if "stratified_strategy" in data_cfg:
                data_config_kwargs["stratified_strategy"] = data_cfg[
                    "stratified_strategy"
                ]
            # Use per-model sequence_length if set, otherwise use default for
            # multi-granularity
            # (multi-granularity uses steps_per_granularity instead)
        else:
            # Use per-model sequence_length if set, otherwise fallback to data config
            data_config_kwargs["sequence_length"] = (
                exp.sequence_length
                if exp.sequence_length is not None
                else data_cfg.get("sequence_length", 12)
            )

        # K-Fold Cross-Validation settings (applies to both multi-gran and single-gran)
        if "kfold" in exp_cfg and exp_cfg["kfold"].get("enabled", False):
            data_config_kwargs["use_kfold"] = True
            data_config_kwargs["n_folds"] = exp_cfg["kfold"].get("n_folds", 3)
            # Use fold indices from experiment state if available, otherwise use
            # defaults
            data_config_kwargs["test_idx"] = (
                exp.test_idx
                if hasattr(exp, "test_idx") and exp.test_idx is not None
                else 2
            )
            data_config_kwargs["val_idx"] = (
                exp.val_idx
                if hasattr(exp, "val_idx") and exp.val_idx is not None
                else 1
            )

        data_config = DataConfig(**data_config_kwargs)

        #  Model config should only have general params, not model-specific ones
        model_config_kwargs = {
            "model_type": exp.model_type,
            "use_distributional": (exp.distribution_type == "distributional"),
            "quantiles": exp.distribution_params.get("quantiles", [0.5]),
            "crossing_penalty_weight": exp.distribution_params.get(
                "crossing_penalty_weight", 0.1
            ),
        }

        # Add only general model params that ModelConfig accepts
        if "hidden_units" in exp.model_params:
            model_config_kwargs["hidden_units"] = exp.model_params["hidden_units"]
        if "dropout" in exp.model_params:
            model_config_kwargs["dropout"] = exp.model_params["dropout"]
        if "activation" in exp.model_params:
            model_config_kwargs["activation"] = exp.model_params["activation"]
        if "attention_dim" in exp.model_params:
            model_config_kwargs["attention_dim"] = exp.model_params["attention_dim"]

        model_config = ModelConfig(**model_config_kwargs)

        training_kwargs = {
            "epochs": epochs_override
            if epochs_override is not None
            else exp_cfg["training"]["epochs"],
            "learning_rate": lr_override
            if lr_override is not None
            else exp_cfg["training"]["learning_rate"],
            "batch_size": exp_cfg["data"]["batch_size"],
            "patience": exp_cfg["training"].get("early_stopping_patience", 10),
            "reduce_lr_patience": exp_cfg["training"].get("reduce_lr_patience", 5),
            "reduce_lr_factor": exp_cfg["training"].get("reduce_lr_factor", 0.5),
            "min_learning_rate": exp_cfg["training"].get("min_learning_rate", 1e-6),
            "training_scheme": exp.training_scheme,
        }

        # Add profiling configuration if present
        if "progress" in exp_cfg and "enable_profiling" in exp_cfg["progress"]:
            training_kwargs["enable_profiling"] = exp_cfg["progress"][
                "enable_profiling"
            ]

        # Add horizon strategy parameters if present
        training_section = exp_cfg.get("training", {})
        if "horizon_weights" in training_section:
            training_kwargs["horizon_weights"] = training_section["horizon_weights"]
        if "target_offset" in training_section:
            training_kwargs["target_offset"] = training_section["target_offset"]

        # Add LR schedule and gradient clipping options if present
        for key in ("lr_warmup_steps", "lr_decay_steps", "lr_min_fraction", "clipnorm"):
            if key in training_section:
                training_kwargs[key] = training_section[key]

        # Add GRAD-specific parameters if applicable
        if exp.training_scheme == "grad" and "superbatch_size" in exp.training_params:
            training_kwargs["superbatch_size"] = exp.training_params["superbatch_size"]
            # Add grad_use_loss_based if specified
            if "grad_use_loss_based" in exp.training_params:
                training_kwargs["grad_use_loss_based"] = exp.training_params[
                    "grad_use_loss_based"
                ]

        # Add PER-specific parameters if applicable
        if exp.training_scheme == "per":
            training_kwargs["per_alpha"] = exp.training_params.get("alpha", 0.6)
            training_kwargs["per_beta"] = exp.training_params.get("beta", 0.4)
            training_kwargs["per_epsilon"] = exp.training_params.get("epsilon", 1e-6)

        training_config = TrainingConfig(**training_kwargs)

        log_dir = self.output_dir / "logs" / exp.experiment_id
        checkpoint_dir = self.output_dir / "checkpoints" / exp.experiment_id
        result_dir = self.output_dir / "results" / exp.experiment_id

        # Create directories
        log_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)

        # --resume continues interrupted experiments from their checkpoints.
        logging_config = LoggingConfig(
            log_dir=log_dir,
            checkpoint_dir=checkpoint_dir,
            result_dir=result_dir,
            resume=self.resume,
        )

        return Config(
            data=data_config,
            model=model_config,
            training=training_config,
            logging=logging_config,
            experiment_name=f"{self.experiment_name}_{exp.experiment_id}",
        )

    def load_data(self, config: Config, exp: ExperimentConfig):
        """Load data and create datasets using appropriate pipeline."""
        # Select pipeline based on configuration
        if config.data.use_multi_granularity:
            from multi_granularity_pipeline import MultiGranularityDataPipeline

            pipeline = MultiGranularityDataPipeline(config)
        else:
            pipeline = TimeSeriesDataPipeline(config)

        train_dataset, val_dataset, test_dataset = pipeline.build_datasets()
        return train_dataset, val_dataset, test_dataset, pipeline

    def create_model(self, config: Config, exp: ExperimentConfig):
        """Create model based on experiment configuration."""
        model_type = exp.model_type.upper()
        output_dim = len(config.data.target_columns)

        if config.model.use_distributional:
            # Distributional models
            if model_type in ["ATTENTION", "ATTN", "ATTNSP"]:
                model = create_distributional_model(
                    model_type="attention",
                    config=config,
                    output_dim=output_dim,
                    quantiles=config.model.quantiles,
                )
            elif model_type in ["MULTIHEADATTENTION", "MHA", "MHATTN"]:
                model = create_distributional_model(
                    model_type="multihead",
                    config=config,
                    output_dim=output_dim,
                    quantiles=config.model.quantiles,
                    num_heads=exp.model_params.get("num_heads", 4),
                )
            elif model_type == "INFORMER":
                # Pass Informer-specific params
                informer_params = {
                    k: v
                    for k, v in exp.model_params.items()
                    if k
                    in [
                        "d_model",
                        "n_heads",
                        "e_layers",
                        "d_layers",
                        "d_ff",
                        "factor",
                        "distil",
                    ]
                }
                model = create_distributional_model(
                    model_type="informer",
                    config=config,
                    output_dim=output_dim,
                    quantiles=config.model.quantiles,
                    **informer_params,
                )
            elif model_type in ["TRANSFORMERDECODER", "DECODER", "TFMDECODER"]:
                model = create_distributional_model(
                    model_type="decoder",
                    config=config,
                    output_dim=output_dim,
                    quantiles=config.model.quantiles,
                )
            elif model_type in [
                "MULTIGRANULARITYATTENTION",
                "MULTIGRAN",
                "MGATTENTION",
            ]:
                # Multi-granularity attention with built-in distributional support
                from models.multi_granularity_attention import MultiGranularityAttention

                model = MultiGranularityAttention(
                    granularities=config.data.granularities,
                    attention_dim=exp.model_params.get("attention_dim", 128),
                    hidden_units=exp.model_params.get("hidden_units", [128, 64]),
                    forecast_horizon=config.data.forecast_horizon,
                    output_dim=output_dim,
                    dropout=exp.model_params.get("dropout", 0.1),
                    use_distributional=True,
                    quantiles=config.model.quantiles,
                    combiner_type=exp.model_params.get("combiner_type", "dense"),
                )
            else:
                raise NotImplementedError(
                    f"Distributional forecasting not yet implemented for {model_type}"
                )
        else:
            # Standard point-estimate models
            if model_type == "MLP":
                model = MLP(config, output_dim=output_dim)
            elif model_type == "CNN":
                model = CNN(config, output_dim=output_dim)
            elif model_type == "RNN":
                model = RNN(config, output_dim=output_dim)
            elif model_type == "LSTM":
                model = LSTM(config, output_dim=output_dim)
            elif model_type == "GRU":
                model = GRU(config, output_dim=output_dim)
            elif model_type in ["ATTENTION", "ATTN", "ATTNSP"]:
                model = Attention(config, output_dim=output_dim)
            elif model_type in ["MULTIHEADATTENTION", "MHA", "MHATTN"]:
                model = MultiHeadAttention(config, output_dim=output_dim)
            elif model_type == "INFORMER":
                informer_params = {
                    k: v
                    for k, v in exp.model_params.items()
                    if k
                    in [
                        "d_model",
                        "n_heads",
                        "e_layers",
                        "d_layers",
                        "d_ff",
                        "factor",
                        "distil",
                    ]
                }
                model = Informer(config, output_dim=output_dim, **informer_params)
            elif model_type in ["TRANSFORMERDECODER", "DECODER", "TFMDECODER"]:
                model = TransformerDecoder(config, output_dim=output_dim)
            elif model_type in [
                "MULTIGRANULARITYATTENTION",
                "MULTIGRAN",
                "MGATTENTION",
            ]:
                # Multi-granularity attention for point estimates
                from models.multi_granularity_attention import MultiGranularityAttention

                model = MultiGranularityAttention(
                    granularities=config.data.granularities,
                    attention_dim=exp.model_params.get("attention_dim", 128),
                    hidden_units=exp.model_params.get("hidden_units", [128, 64]),
                    forecast_horizon=config.data.forecast_horizon,
                    output_dim=output_dim,
                    dropout=exp.model_params.get("dropout", 0.1),
                    use_distributional=False,  # Point estimate mode
                    combiner_type=exp.model_params.get("combiner_type", "dense"),
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")

        return model

    def create_trainer(self, model, config: Config, exp: ExperimentConfig):
        """Create trainer based on training scheme."""
        if exp.training_scheme == "uniform":
            trainer = Trainer(model, config)
        elif exp.training_scheme == "grad":
            # superbatch_size is already in config.training
            trainer = GRADTrainer(model, config, use_grad=True)
        elif exp.training_scheme == "per":
            # PER parameters are already in config.training
            trainer = PERTrainer(model, config)
        else:
            raise ValueError(f"Unknown training scheme: {exp.training_scheme}")

        return trainer

    def estimate_time(self, benchmark_epochs: int = 1) -> dict[str, Any]:
        """
        Estimate total experiment time by running quick benchmarks.

        Args:
            benchmark_epochs: Number of epochs for benchmark (default: 1)

        Returns:
            Dictionary with time estimates
        """
        self.logger.info("Running time estimation benchmarks...")

        # Select representative experiments (one per model type)
        benchmark_experiments = []
        seen_models = set()

        for exp in self.experiments:
            model_key = (exp.model_type, exp.architecture_size, exp.distribution_type)
            if model_key not in seen_models:
                benchmark_experiments.append(exp)
                seen_models.add(model_key)

                if len(benchmark_experiments) >= 6:  # Limit to 6 benchmarks
                    break

        self.logger.info(
            f"Benchmarking {len(benchmark_experiments)} representative "
            "configurations..."
        )

        # Run benchmarks
        benchmark_times = {}
        for exp in benchmark_experiments:
            self.logger.info(
                f"Benchmarking {exp.model_name} + {exp.distribution_type}..."
            )

            # Temporarily reduce epochs
            original_epochs = self.exp_config["experiment"]["training"]["epochs"]
            self.exp_config["experiment"]["training"]["epochs"] = benchmark_epochs

            start_time = time.time()
            try:
                self.run_experiment(exp)
                duration = time.time() - start_time
                benchmark_times[exp.experiment_id] = duration

                self.logger.info(
                    f"  Benchmark time: {duration:.1f}s for {benchmark_epochs} epoch(s)"
                )
            except Exception as e:
                self.logger.warning(f"  Benchmark failed: {str(e)}")
                benchmark_times[exp.experiment_id] = None

            # Restore epochs
            self.exp_config["experiment"]["training"]["epochs"] = original_epochs

        # Compute estimates
        valid_times = [t for t in benchmark_times.values() if t is not None]
        if not valid_times:
            return {"status": "failed", "message": "All benchmarks failed"}

        avg_time_per_epoch = np.mean(valid_times) / benchmark_epochs
        total_epochs = original_epochs * len(self.experiments)
        estimated_total_seconds = avg_time_per_epoch * total_epochs

        # Format estimates
        total_hours = estimated_total_seconds / 3600
        total_days = total_hours / 24

        estimates = {
            "status": "success",
            "benchmark_epochs": benchmark_epochs,
            "num_benchmarks": len(benchmark_experiments),
            "avg_time_per_epoch_seconds": avg_time_per_epoch,
            "total_experiments": len(self.experiments),
            "epochs_per_experiment": original_epochs,
            "total_epochs": total_epochs,
            "estimated_total_seconds": estimated_total_seconds,
            "estimated_total_hours": total_hours,
            "estimated_total_days": total_days,
            "estimated_completion": (
                datetime.now() + timedelta(seconds=estimated_total_seconds)
            ).isoformat(),
            "benchmark_details": benchmark_times,
        }

        # Log summary
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TIME ESTIMATION SUMMARY")
        self.logger.info("=" * 80)
        self.logger.info(
            f"Benchmarked {len(benchmark_experiments)} configurations with "
            f"{benchmark_epochs} epoch(s)"
        )
        self.logger.info(f"Average time per epoch: {avg_time_per_epoch:.1f}s")
        self.logger.info(f"\nTotal experiments: {len(self.experiments)}")
        self.logger.info(f"Epochs per experiment: {original_epochs}")
        self.logger.info(f"Total epochs: {total_epochs}")
        self.logger.info("\nEstimated total time:")
        self.logger.info(f"  {estimated_total_seconds:.0f} seconds")
        self.logger.info(f"  {total_hours:.1f} hours")
        self.logger.info(f"  {total_days:.1f} days")
        self.logger.info(f"\nEstimated completion: {estimates['estimated_completion']}")
        self.logger.info("=" * 80 + "\n")

        # Save estimates
        with open(self.output_dir / "time_estimates.json", "w") as f:
            json.dump(estimates, f, indent=2)

        return estimates

    def run_all(self, dry_run: bool = False):
        """
        Run all experiments with progress tracking.

        Args:
            dry_run: If True, only estimate time without running
        """
        if dry_run:
            self.estimate_time(benchmark_epochs=1)
            return

        # Get pending experiments
        pending = [
            exp
            for exp in self.experiments
            if self.results[exp.experiment_id].status == "pending"
        ]

        if not pending:
            self.logger.info("No pending experiments. All completed!")
            self.generate_summary()
            return

        self.logger.info(f"Running {len(pending)} pending experiments...")
        self.logger.info(
            f"Completed: {len(self.experiments) - len(pending)}/{len(self.experiments)}"
        )

        # Run experiments
        for i, exp in enumerate(pending, 1):
            self.logger.info(
                f"\nProgress: {i}/{len(pending)} (Total: "
                f"{len(self.experiments) - len(pending) + i}/{len(self.experiments)})"
            )

            # Estimate time remaining
            completed_results = [
                r
                for r in self.results.values()
                if r.status == "completed" and r.duration_seconds is not None
            ]
            if completed_results:
                avg_duration = np.mean([r.duration_seconds for r in completed_results])
                remaining_time = avg_duration * (len(pending) - i + 1)
                eta = datetime.now() + timedelta(seconds=remaining_time)
                self.logger.info(
                    f"Estimated time remaining: {remaining_time / 3600:.1f} hours "
                    f"(ETA: {eta:%Y-%m-%d %H:%M})"
                )

            self.run_experiment(exp)

        self.logger.info("\n" + "=" * 80)
        self.logger.info("ALL EXPERIMENTS COMPLETED!")
        self.logger.info("=" * 80 + "\n")

        # Generate summary
        self.generate_summary()

    def generate_summary(self):
        """Generate summary of all experiment results."""
        self.logger.info("Generating experiment summary...")

        completed = [r for r in self.results.values() if r.status == "completed"]
        failed = [r for r in self.results.values() if r.status == "failed"]

        summary = {
            "experiment_name": self.experiment_name,
            "total_experiments": len(self.experiments),
            "completed": len(completed),
            "failed": len(failed),
            "pending": len(self.experiments) - len(completed) - len(failed),
            "results": [asdict(r) for r in self.results.values()],
            "best_models": self.find_best_models(completed),
            "generated_at": datetime.now().isoformat(),
        }

        # Save summary
        summary_file = self.output_dir / "experiment_summary.json"
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2)

        self.logger.info(f"\n✓ Summary saved to: {summary_file}")

        # Print best models
        self.logger.info("\n" + "=" * 80)
        self.logger.info("BEST MODELS")
        self.logger.info("=" * 80)

        for category, models in summary["best_models"].items():
            self.logger.info(f"\n{category}:")
            for model in models[:3]:  # Top 3
                self.logger.info(
                    f"  {model['experiment_id']}: Test MAE = {model['test_mae']:.6f}"
                )

    def find_best_models(
        self, completed_results: list[ExperimentResult]
    ) -> dict[str, list[dict]]:
        """Find best models in different categories."""
        best = {
            "overall": [],
            "distributional": [],
            "point_estimate": [],
            "small_architecture": [],
            "large_architecture": [],
        }

        for result in completed_results:
            exp = next(
                e for e in self.experiments if e.experiment_id == result.experiment_id
            )

            model_info = {
                "experiment_id": exp.experiment_id,
                "model_name": exp.model_name,
                "training_scheme": exp.training_scheme,
                "distribution_type": exp.distribution_type,
                "architecture_size": exp.architecture_size,
                "test_mae": result.test_mae,
                "test_loss": result.test_loss,
                "num_parameters": result.num_parameters,
            }

            best["overall"].append(model_info)

            if exp.distribution_type == "distributional":
                best["distributional"].append(model_info)
            else:
                best["point_estimate"].append(model_info)

            if exp.architecture_size == "small":
                best["small_architecture"].append(model_info)
            else:
                best["large_architecture"].append(model_info)

        # Sort by test MAE
        for category in best:
            best[category] = sorted(best[category], key=lambda x: x["test_mae"])

        return best


def main():
    parser = argparse.ArgumentParser(
        description="Run comprehensive model comparison experiments"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML configuration",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume from previous run"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only estimate time, do not run experiments",
    )

    args = parser.parse_args()

    # Create runner
    runner = ExperimentRunner(config_path=args.config, resume=args.resume)

    # Run experiments
    runner.run_all(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
