#!/usr/bin/env python3
"""
K-Fold Cross-Validation training script for time-series forecasting.

Orchestrates multiple training runs across different folds and aggregates results.

Example usage:
    # Single fold configuration
    python train_kfold.py --product btc_eur_5m --model MLP --use-kfold --n-folds 5
    --test-idx 4 --val-idx 3

    # Run all fold combinations (exhaustive k-fold CV)
    python train_kfold.py --product btc_eur_5m --model MLP --use-kfold --n-folds 5
    --run-all-folds
"""

import copy
import logging
import sys

import tensorflow as tf

from config import Config, parse_args
from data_pipeline import TimeSeriesDataPipeline
from grad_trainer import GRADTrainer
from kfold import KFoldResults, KFoldSplitter
from models import (
    CNN,
    GRU,
    LSTM,
    MHCNN,
    MLP,
    RNN,
    Attention,
    Informer,
    MultiHeadAttention,
    TransformerDecoder,
)
from per_trainer import PERTrainer
from trainer import Trainer
from training.per import PrioritizedReplayBuffer


def setup_logging(config, fold_number: int | None = None):
    """Setup logging configuration."""
    if fold_number is not None:
        log_file = (
            config.logging.log_dir / f"{config.experiment_name}_fold{fold_number}.log"
        )
        logger_name = f"{__name__}_fold{fold_number}"
    else:
        log_file = config.logging.log_dir / f"{config.experiment_name}_kfold.log"
        logger_name = __name__

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
        force=True,  # Override previous config
    )

    logger = logging.getLogger(logger_name)
    logger.info("=" * 70)
    logger.info(f"K-Fold CV Experiment: {config.experiment_name}")
    if fold_number is not None:
        logger.info(f"Fold: {fold_number}")
    logger.info("=" * 70)

    return logger


def create_model(config):
    """Create model based on config."""
    model_type = config.model.model_type.upper()
    output_dim = config.data.get_num_outputs()

    if model_type == "MLP":
        model = MLP(config, output_dim=output_dim)
    elif model_type == "CNN":
        model = CNN(config, output_dim=output_dim)
    elif model_type in ["MHCNN", "MH-CNN", "MULTIHEADCNN"]:
        model = MHCNN(config, output_dim=output_dim)
    elif model_type == "RNN":
        model = RNN(config, output_dim=output_dim)
    elif model_type == "LSTM":
        model = LSTM(config, output_dim=output_dim)
    elif model_type == "GRU":
        model = GRU(config, output_dim=output_dim)
    elif model_type in ["ATTENTION", "ATTN", "ATTNSP"]:
        model = Attention(config, output_dim=output_dim)
    elif model_type in ["MULTIHEADATTENTION", "MHATTN", "MHA"]:
        model = MultiHeadAttention(config, output_dim=output_dim, num_heads=4)
    elif model_type == "INFORMER":
        model = Informer(config, output_dim=output_dim)
    elif model_type in ["TRANSFORMERDECODER", "DECODER", "TFMDECODER"]:
        model = TransformerDecoder(config, output_dim=output_dim)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def create_trainer(model, config, logger):
    """Create trainer based on training scheme."""
    training_scheme = config.training.training_scheme.lower()

    if training_scheme == "per":
        logger.info("Using Prioritized Experience Replay (PER) training")
        logger.info(f"  PER alpha: {config.training.per_alpha}")
        logger.info(f"  PER beta: {config.training.per_beta}")
        return PERTrainer(model, config, use_per=True)
    elif training_scheme == "grad":
        logger.info("Using Gradient-Based Sampling (GRAD) training")
        logger.info(f"  Superbatch size: {config.training.superbatch_size}")
        return GRADTrainer(model, config, use_grad=True)
    else:
        logger.info(f"Using {training_scheme} training")
        return Trainer(model, config)


def train_single_fold(
    config: Config,
    test_idx: int,
    val_idx: int,
    fold_number: int,
    save_fold_visualizations: bool = False,
) -> dict:
    """
    Train model on a single fold configuration.

    Args:
        config: Configuration object
        test_idx: Test fold index
        val_idx: Validation fold index
        fold_number: Fold number for logging

    Returns:
        Dictionary with fold results
    """
    # Setup fold-specific logging
    logger = setup_logging(config, fold_number)

    logger.info(f"Fold {fold_number}: test_idx={test_idx}, val_idx={val_idx}")

    # Each fold needs its own checkpoint directory: a shared one would start
    # fold k from the weights of fold k-1 (trained on fold k's test data).
    config = copy.deepcopy(config)
    config.experiment_name = f"{config.experiment_name}_fold{fold_number}"

    # Set random seeds for reproducibility
    tf.random.set_seed(config.seed + fold_number)  # Different seed per fold

    try:
        # Build data pipeline for this fold
        logger.info("Building data pipeline for fold...")
        pipeline = TimeSeriesDataPipeline(config)
        train_dataset, val_dataset, test_dataset = pipeline.build_datasets(
            test_idx=test_idx, val_idx=val_idx
        )

        # Create model
        logger.info(f"Creating model: {config.model.model_type}")
        model = create_model(config)

        # Create trainer
        trainer = create_trainer(model, config, logger)

        # Train
        logger.info("Training...")
        training_scheme = config.training.training_scheme.lower()

        if training_scheme == "per":
            # PER requires buffer setup
            buffer_capacity = 10000
            per_buffer = PrioritizedReplayBuffer(
                capacity=buffer_capacity,
                alpha=config.training.per_alpha,
                beta=config.training.per_beta,
                epsilon=config.training.per_epsilon,
                beta_increment=0.001,
            )

            num_samples = trainer.populate_per_buffer_from_dataset(
                train_dataset, per_buffer, max_samples=5000
            )
            logger.info(f"PER buffer populated with {num_samples} samples")

            trainer.train_with_per(
                train_dataset,
                val_dataset,
                per_buffer,
                batch_size=config.training.batch_size,
            )
        elif training_scheme == "grad":
            trainer.train(train_dataset, val_dataset)
        else:
            trainer.train(train_dataset, val_dataset)

        # Restore best checkpoint
        trainer.restore_best_checkpoint()

        # Evaluate on test set
        logger.info("Evaluating on test set...")
        test_loss, test_mae = trainer.validate(test_dataset)

        # Also get validation set metrics
        val_loss, val_mae = trainer.validate(val_dataset)

        logger.info(f"Fold {fold_number} Results:")
        logger.info(f"  Test Loss: {test_loss:.6f}, Test MAE: {test_mae:.6f}")
        logger.info(f"  Val Loss: {val_loss:.6f}, Val MAE: {val_mae:.6f}")

        # Return results
        return {
            "fold_number": fold_number,
            "test_idx": test_idx,
            "val_idx": val_idx,
            "test_loss": float(test_loss),
            "test_mae": float(test_mae),
            "val_loss": float(val_loss),
            "val_mae": float(val_mae),
            "best_val_loss": float(trainer.best_val_loss.numpy()),
            "success": True,
        }

    except Exception as e:
        logger.error(f"Fold {fold_number} failed with error: {e}", exc_info=True)
        return {
            "fold_number": fold_number,
            "test_idx": test_idx,
            "val_idx": val_idx,
            "success": False,
            "error": str(e),
        }


def main():
    """Main k-fold cross-validation function."""
    # Parse arguments
    config = parse_args()

    # Verify k-fold is enabled
    if not config.data.use_kfold:
        print("Error: --use-kfold flag is required for k-fold cross-validation")
        print(
            "Example: python train_kfold.py --product btc_eur_5m --model MLP "
            "--use-kfold --n-folds 5"
        )
        return 1

    # Setup main logger
    logger = setup_logging(config)

    logger.info("K-Fold Cross-Validation Configuration:")
    logger.info(f"  Product: {config.data.product}")
    logger.info(f"  Model: {config.model.model_type}")
    logger.info(f"  Number of folds: {config.data.n_folds}")
    logger.info(f"  Training scheme: {config.training.training_scheme}")
    logger.info(f"  Run all folds: {config.data.run_all_folds}")

    # Initialize results aggregator
    kfold_results = KFoldResults(n_folds=config.data.n_folds)

    # Determine which folds to run
    kfold_splitter = KFoldSplitter(n_folds=config.data.n_folds)

    if config.data.run_all_folds:
        # Run all possible fold combinations
        fold_combinations = kfold_splitter.get_all_fold_combinations()
        logger.info(
            f"Running exhaustive k-fold CV with {len(fold_combinations)} combinations"
        )
    else:
        # Run single fold configuration
        fold_combinations = [(config.data.test_idx, config.data.val_idx)]
        logger.info(
            f"Running single fold: test_idx={config.data.test_idx}, "
            f"val_idx={config.data.val_idx}"
        )

    # Train each fold
    for fold_number, (test_idx, val_idx) in enumerate(fold_combinations):
        logger.info("\n" + "=" * 70)
        logger.info(f"Starting Fold {fold_number + 1}/{len(fold_combinations)}")
        logger.info("=" * 70)

        result = train_single_fold(
            config=config, test_idx=test_idx, val_idx=val_idx, fold_number=fold_number
        )

        # Add result to aggregator if successful
        if result["success"]:
            kfold_results.add_fold_result(
                fold_number=result["fold_number"],
                test_loss=result["test_loss"],
                test_mae=result["test_mae"],
                val_loss=result["val_loss"],
                val_mae=result["val_mae"],
                test_idx=result["test_idx"],
                val_idx=result["val_idx"],
                additional_metrics={"best_val_loss": result["best_val_loss"]},
            )
        else:
            logger.warning(
                f"Fold {fold_number} failed: {result.get('error', 'Unknown error')}"
            )

        # Clear TensorFlow session to free memory
        tf.keras.backend.clear_session()

    # Compute and display summary statistics
    logger.info("\n" + "=" * 70)
    logger.info("K-FOLD CROSS-VALIDATION COMPLETE")
    logger.info("=" * 70)

    try:
        kfold_results.get_summary_statistics()

        # Save detailed results
        results_file = (
            config.logging.result_dir / f"{config.experiment_name}_kfold_results.json"
        )
        kfold_results.save_results(str(results_file))

        logger.info(f"\nResults saved to: {results_file}")
        logger.info(f"Experiment: {config.experiment_name}")
        logger.info(f"Logs directory: {config.logging.log_dir}")

        # Display best fold
        best_fold = kfold_results.get_best_fold("test_loss")
        logger.info(
            f"\nBest fold: {best_fold['fold_number']} "
            f"(test_idx={best_fold['test_idx']}, val_idx={best_fold['val_idx']})"
        )
        logger.info(f"  Test Loss: {best_fold['test_loss']:.6f}")
        logger.info(f"  Test MAE: {best_fold['test_mae']:.6f}")

        logger.info("=" * 70)

        return 0

    except Exception as e:
        logger.error(f"Failed to compute summary statistics: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
