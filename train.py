#!/usr/bin/env python3
"""
Main training script for time-series forecasting.

Example usage:
    python train.py --product btc_eur_5m --model MLP --epochs 50
"""

import logging
import sys

import tensorflow as tf

from config import parse_args
from data_pipeline import TimeSeriesDataPipeline
from grad_trainer import GRADTrainer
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
from models.distributional import create_distributional_model
from models.multi_granularity_attention import MultiGranularityAttention
from per_trainer import PERTrainer
from trainer import Trainer
from training.per import PrioritizedReplayBuffer
from visualization import analyze_predictions


def setup_logging(config):
    """Setup logging configuration."""
    log_file = config.logging.log_dir / f"{config.experiment_name}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )

    logger = logging.getLogger(__name__)
    logger.info("=" * 70)
    logger.info(f"Experiment: {config.experiment_name}")
    logger.info("=" * 70)

    return logger


def create_model(config):
    """Create model based on config."""
    model_type = config.model.model_type.upper()
    output_dim = config.data.get_num_outputs()

    # Check if distributional forecasting is enabled
    if config.model.use_distributional:
        # For modern architectures, use specialized distributional wrappers
        if model_type in ["ATTENTION", "ATTN", "ATTNSP"]:
            model = create_distributional_model(
                model_type="attention",
                config=config,
                output_dim=output_dim,
                quantiles=config.model.quantiles,
            )
        elif model_type in ["MULTIHEADATTENTION", "MHATTN", "MHA"]:
            model = create_distributional_model(
                model_type="multihead",
                config=config,
                output_dim=output_dim,
                quantiles=config.model.quantiles,
                num_heads=4,
            )
        elif model_type == "INFORMER":
            model = create_distributional_model(
                model_type="informer",
                config=config,
                output_dim=output_dim,
                quantiles=config.model.quantiles,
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
            "MGA",
        ]:
            # Multi-granularity attention with built-in distributional support
            # granularities should be set in config.data by main() before this is called
            model = MultiGranularityAttention(
                granularities=config.data.granularities,
                attention_dim=getattr(config.model, "attention_dim", 128),
                hidden_units=config.model.hidden_units,
                forecast_horizon=config.data.forecast_horizon,
                output_dim=output_dim,
                dropout=config.model.dropout,
                use_distributional=True,
                quantiles=config.model.quantiles,
            )
        else:
            # TODO: For other models (MLP, CNN, LSTM, etc.), we'd need generic wrappers
            raise NotImplementedError(
                f"Distributional forecasting not yet implemented for {model_type}. "
                "Currently supported: Attention, MultiHeadAttention, Informer, "
                "Decoder, MultiGranularityAttention"
            )
    else:
        # Standard point-estimate models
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
        elif model_type in [
            "MULTIGRANULARITYATTENTION",
            "MULTIGRAN",
            "MGATTENTION",
            "MGA",
        ]:
            # Multi-granularity attention for point estimates
            # granularities should be set in config.data by main() before this is called
            model = MultiGranularityAttention(
                granularities=config.data.granularities,
                attention_dim=getattr(config.model, "attention_dim", 128),
                hidden_units=config.model.hidden_units,
                forecast_horizon=config.data.forecast_horizon,
                output_dim=output_dim,
                dropout=config.model.dropout,
                use_distributional=False,  # Point estimate mode
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    return model


def main():
    """Main training function."""
    # Parse arguments
    config = parse_args()

    # Setup logging
    logger = setup_logging(config)

    # Set random seeds for reproducibility
    tf.random.set_seed(config.seed)

    logger.info("Configuration:")
    logger.info(f"  Product: {config.data.product}")
    logger.info(f"  Model: {config.model.model_type}")
    logger.info(f"  Distributional: {config.model.use_distributional}")
    if config.model.use_distributional:
        logger.info(f"  Distribution type: {config.model.distribution_type}")
        logger.info(f"  Quantiles: {config.model.quantiles}")
    logger.info(f"  Sequence length: {config.data.sequence_length}")
    logger.info(f"  Forecast horizon: {config.data.forecast_horizon}")
    logger.info(f"  Batch size: {config.training.batch_size}")
    logger.info(f"  Epochs: {config.training.epochs}")
    logger.info(f"  Learning rate: {config.training.learning_rate}")
    logger.info(f"  Training scheme: {config.training.training_scheme}")

    try:
        # Build data pipeline
        logger.info("\n" + "=" * 70)
        logger.info("Step 1: Building data pipeline")
        logger.info("=" * 70)

        # Use multi-granularity pipeline if needed
        # This is required for MultiGranularityAttention models
        model_type = config.model.model_type.upper()
        needs_multi_granularity = config.data.use_multi_granularity or model_type in [
            "MULTIGRANULARITYATTENTION",
            "MULTIGRAN",
            "MGATTENTION",
            "MGA",
        ]

        if needs_multi_granularity:
            from multi_granularity_pipeline import MultiGranularityDataPipeline

            logger.info("Using MultiGranularityDataPipeline")

            # Ensure granularities is set - auto-detect from product if not specified
            if config.data.granularities is None:
                # Extract granularity from product name (e.g., 'eth_usd_1m' -> '1m')
                product_parts = config.data.product.split("_")
                granularity = product_parts[-1] if len(product_parts) > 0 else "1m"
                config.data.granularities = [granularity]
                logger.info(
                    "  Auto-detected granularity from product: "
                    f"{config.data.granularities}"
                )
            else:
                logger.info(f"  Granularities: {config.data.granularities}")

            # Ensure steps_per_granularity is set - use sequence_length as default
            if config.data.steps_per_granularity is None:
                # Set steps for each granularity to sequence_length
                config.data.steps_per_granularity = {
                    gran: config.data.sequence_length
                    for gran in config.data.granularities
                }
                logger.info(
                    "  Auto-set steps_per_granularity: "
                    f"{config.data.steps_per_granularity}"
                )

            pipeline = MultiGranularityDataPipeline(config)
        else:
            logger.info("Using TimeSeriesDataPipeline")
            pipeline = TimeSeriesDataPipeline(config)

        train_dataset, val_dataset, test_dataset = pipeline.build_datasets()

        # Create model
        logger.info("\n" + "=" * 70)
        logger.info("Step 2: Creating model")
        logger.info("=" * 70)

        model = create_model(config)
        logger.info(f"Model: {config.model.model_type}")
        logger.info(f"Hidden units: {config.model.hidden_units}")
        logger.info(f"Dropout: {config.model.dropout}")

        # Create trainer
        logger.info("\n" + "=" * 70)
        logger.info("Step 3: Initializing trainer")
        logger.info("=" * 70)

        # Select trainer based on training scheme
        training_scheme = config.training.training_scheme.lower()

        if training_scheme == "per":
            logger.info("Using Prioritized Experience Replay (PER) training")
            logger.info(f"  PER alpha: {config.training.per_alpha}")
            logger.info(f"  PER beta: {config.training.per_beta}")
            logger.info(f"  PER epsilon: {config.training.per_epsilon}")
            trainer = PERTrainer(model, config, use_per=True)
        elif training_scheme == "grad":
            logger.info("Using Gradient-Based Sampling (GRAD) training")
            logger.info(f"  Superbatch size: {config.training.superbatch_size}")
            logger.info(f"  Batch size: {config.training.batch_size}")
            trainer = GRADTrainer(model, config, use_grad=True)
        else:
            logger.info(f"Using {training_scheme} training")
            trainer = Trainer(model, config)

        # Train
        logger.info("\n" + "=" * 70)
        logger.info("Step 4: Training")
        logger.info("=" * 70)

        if training_scheme == "per":
            # PER requires buffer setup
            logger.info("Setting up PER buffer...")
            buffer_capacity = 10000  # Can be made configurable
            per_buffer = PrioritizedReplayBuffer(
                capacity=buffer_capacity,
                alpha=config.training.per_alpha,
                beta=config.training.per_beta,
                epsilon=config.training.per_epsilon,
                beta_increment=0.001,  # Anneal beta towards 1.0
            )

            # Populate buffer from training dataset
            logger.info(f"Populating PER buffer (capacity: {buffer_capacity})...")
            num_samples = trainer.populate_per_buffer_from_dataset(
                train_dataset,
                per_buffer,
                max_samples=5000,  # Initial buffer size
            )
            logger.info(f"Added {num_samples} samples to PER buffer")

            # Train with PER
            trainer.train_with_per(
                train_dataset,
                val_dataset,
                per_buffer,
                batch_size=config.training.batch_size,
            )
        elif training_scheme == "grad":
            # GRAD training (uses superbatch sampling)
            trainer.train(train_dataset, val_dataset)
        else:
            # Standard training
            trainer.train(train_dataset, val_dataset)

        # Restore best checkpoint for evaluation
        trainer.restore_best_checkpoint()

        # Evaluate on test set
        logger.info("\n" + "=" * 70)
        logger.info("Step 5: Evaluating on test set")
        logger.info("=" * 70)

        test_loss, test_mae = trainer.validate(test_dataset)

        logger.info("Test Results:")
        logger.info(f"  Loss: {test_loss:.6f}")
        logger.info(f"  MAE:  {test_mae:.6f}")

        # Generate visualizations
        logger.info("\n" + "=" * 70)
        logger.info("Step 6: Generating visualizations and reports")
        logger.info("=" * 70)

        # Define denormalization function if needed
        def denormalize_fn(data):
            # Get target feature indices
            target_indices = config.data.get_target_indices()
            # Denormalize using pipeline statistics
            # data shape: (..., num_outputs)
            if data.shape[-1] == 1:
                # Single output - backward compatible
                target_idx = target_indices[0]
                return (
                    data * pipeline.feature_std[target_idx]
                    + pipeline.feature_mean[target_idx]
                )
            else:
                # Multi-output
                result = data.copy()
                for i, target_idx in enumerate(target_indices):
                    result[..., i] = (
                        data[..., i] * pipeline.feature_std[target_idx]
                        + pipeline.feature_mean[target_idx]
                    )
                return result

        # Get feature names for visualization
        target_indices = config.data.get_target_indices()
        feature_names = [config.data.features[i] for i in target_indices]

        try:
            vis_results = analyze_predictions(
                model=model,
                test_dataset=test_dataset,
                experiment_name=config.experiment_name,
                output_dir=config.logging.result_dir,
                feature_names=feature_names,
                denormalize_fn=denormalize_fn,
                save_html_report=True,
            )
            logger.info(f"Visualizations saved to: {vis_results['output_dir']}")
            logger.info("Generated plots:")
            for plot_name, plot_path in vis_results["plots"].items():
                logger.info(f"  - {plot_name}: {plot_path}")

            if "html_report" in vis_results:
                logger.info(f"HTML Report: {vis_results['html_report']}")

        except Exception as e:
            logger.warning(f"Could not generate visualizations: {e}", exc_info=True)

        # Save final summary
        logger.info("\n" + "=" * 70)
        logger.info("Training Complete!")
        logger.info("=" * 70)
        logger.info(f"Experiment: {config.experiment_name}")
        logger.info(f"Best validation loss: {float(trainer.best_val_loss.numpy()):.6f}")
        logger.info(f"Test loss: {test_loss:.6f}")
        logger.info(f"Test MAE: {test_mae:.6f}")
        logger.info(
            f"Checkpoints: {config.logging.checkpoint_dir / config.experiment_name}"
        )
        logger.info(f"Logs: {config.logging.log_dir}")
        logger.info(
            f"TensorBoard: tensorboard --logdir {config.logging.tensorboard_dir}"
        )
        logger.info("=" * 70)

        return 0

    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
