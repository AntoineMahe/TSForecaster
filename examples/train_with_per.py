#!/usr/bin/env python3
"""
Example: Training with Prioritized Experience Replay (PER).

This script demonstrates how to use PER training instead of standard uniform sampling.
PER prioritizes experiences based on their TD-error (prediction error), leading to
more efficient learning on difficult samples.

NOTE on the warm-start protocol (v0.2+):
    The JINT paper trains PER on top of a STD-trained checkpoint
    (see ``per_grid_search_loaded_NN.sh``); cold-starting PER with high
    α/β tends to over-prioritize noise-dominated outliers before the
    model has any structure to learn from. This example is a
    *minimum-mechanics* PER demo that cold-starts; if you want the
    paper protocol with warm-up, see
    ``experiments/paper_reproduction_jint/reproduce.py`` (the ``--per``
    branch trains uniform first, then hands the warmed model to
    ``PERTrainer``).

Usage:
    python3 examples/train_with_per.py --product btc_eur_5m --model MLP
"""

import copy
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from data_pipeline import TimeSeriesDataPipeline  # noqa: E402
from models import MLP  # noqa: E402
from per_trainer import PERTrainer  # noqa: E402
from training.per import PrioritizedReplayBuffer  # noqa: E402


def main():
    """Main training function with PER."""
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Configuration
    config = Config(
        experiment_name="per_example_btc_mlp",
        data=DataConfig(
            product="btc_eur_5m",
            sequence_length=24,
            forecast_horizon=1,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
        ),
        model=ModelConfig(
            model_type="MLP", hidden_units=[128, 64, 32], dropout=0.2, activation="relu"
        ),
        training=TrainingConfig(
            batch_size=32,
            epochs=50,
            learning_rate=0.001,
            optimizer="adam",
            loss="mse",
            patience=10,
            # PER-specific parameters
            per_alpha=0.6,  # Priority exponent (0=uniform, 1=full priority)
            per_beta=0.4,  # Importance sampling exponent (increases to 1)
            per_epsilon=1e-6,  # Small constant to avoid zero priority
        ),
        logging=LoggingConfig(log_frequency=50),
    )

    logger.info("=" * 70)
    logger.info("PER Training Example")
    logger.info("=" * 70)
    logger.info(f"Product: {config.data.product}")
    logger.info(f"Model: {config.model.model_type}")
    logger.info(f"PER alpha: {config.training.per_alpha}")
    logger.info(f"PER beta: {config.training.per_beta}")
    logger.info("=" * 70)

    # Step 1: Load data
    logger.info("\n[1/5] Loading data from database...")
    pipeline = TimeSeriesDataPipeline(config)
    train_ds, val_ds, test_ds = pipeline.build_datasets()

    # Step 2: Create model
    logger.info("\n[2/5] Creating model...")
    model = MLP(config, output_dim=config.data.get_num_outputs())
    logger.info(f"Model parameters: {model.count_params():,}")

    # Step 3: Create PER trainer
    logger.info("\n[3/5] Creating PER trainer...")
    trainer = PERTrainer(model, config, use_per=True)

    # Step 4: Create and populate PER buffer
    logger.info("\n[4/5] Populating PER buffer...")
    per_buffer = PrioritizedReplayBuffer(
        capacity=10000,  # Adjust based on available memory
        alpha=config.training.per_alpha,
        beta=config.training.per_beta,
        epsilon=config.training.per_epsilon,
        beta_increment=0.001,  # Anneal beta from 0.4 → 1.0 over training
    )

    # Populate buffer from training dataset
    num_samples = trainer.populate_per_buffer_from_dataset(
        train_ds,
        per_buffer,
        max_samples=5000,  # Limit for faster startup
    )
    logger.info(f"Added {num_samples} samples to PER buffer")

    # Step 5: Train with PER
    logger.info("\n[5/5] Training with PER...")
    trainer.train_with_per(
        train_ds, val_ds, per_buffer, batch_size=config.training.batch_size
    )

    # Evaluation
    logger.info("\n" + "=" * 70)
    logger.info("Evaluating on test set...")
    test_loss, test_mae = trainer.validate(test_ds)
    logger.info(f"Test loss: {test_loss:.4f}")
    logger.info(f"Test MAE: {test_mae:.4f}")
    logger.info("=" * 70)

    # Compare with standard training (optional)
    logger.info("\n[Optional] Running standard training for comparison...")
    model_std = MLP(config, output_dim=config.data.get_num_outputs())
    # Own experiment name: the PER run already wrote checkpoints to config's.
    config_std = copy.deepcopy(config)
    config_std.experiment_name = f"{config.experiment_name}_std"
    trainer_std = PERTrainer(model_std, config_std, use_per=False)
    trainer_std.train(train_ds, val_ds)
    test_loss_std, test_mae_std = trainer_std.validate(test_ds)

    logger.info("\n" + "=" * 70)
    logger.info("Training Comparison")
    logger.info("=" * 70)
    logger.info(
        f"Standard training - Test Loss: {test_loss_std:.4f}, MAE: {test_mae_std:.4f}"
    )
    logger.info(f"PER training      - Test Loss: {test_loss:.4f}, MAE: {test_mae:.4f}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
