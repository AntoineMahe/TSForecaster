"""Build a Config that mirrors the RSS boat paper's uniform-MLP setup.

The paper's reference experiment is in
``rss-kingfisher-drone/ws/tensorflow/boat/uniform_nn_5s.py``:

- Input: 12 timesteps × 4 features (v_lin, v_rot, cmd_lin, cmd_ang)
- Output: 5 timesteps × 2 outputs (v_lin, v_rot)
- Architecture: Dense(32, relu) → Dense(32, relu) → Dense(2, linear)
- Optimizer: Adam, lr=1e-3
- Loss: sum of MSE across the 5 horizon steps (equal weights)
- Batch: 32, ~10 000 iterations

This builder produces the equivalent ``Config`` for the modern framework.
The only mismatch with the paper that we intentionally accept is the
absence of explicit autoregressive command injection — see INVENTORY.md.
"""

from __future__ import annotations

from pathlib import Path

from config import (
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)

# Paper-exact hyperparameters
SEQUENCE_LENGTH = 12  # N
FORECAST_HORIZON = 5  # 5-step prediction
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
HIDDEN_UNITS = [32, 32]
DROPOUT = 0.25  # paper uses keep_prob=0.75
ITERATIONS = 10_000  # paper iteration count

# Inside-container path the boat HDF5 files end up at when
# EXTERNAL_DATA_PATH points at .../datasets/boat (see docker-compose.yaml).
DEFAULT_DATA_DIR = "/app/data/external"


def epochs_for_iterations(
    num_train_samples: int, batch_size: int = BATCH_SIZE, iterations: int = ITERATIONS
) -> int:
    """Convert a paper-style iteration budget to an epoch count.

    The paper trains for a fixed number of optimizer steps; we have to
    map that to an epoch count for the modern trainer. Uses ceiling
    division so we never under-train compared to the paper.
    """
    iters_per_epoch = max(1, num_train_samples // batch_size)
    return max(1, -(-iterations // iters_per_epoch))  # ceil


def build_paper_config(
    *,
    scheme: str,
    workdir: Path,
    data_dir: str = DEFAULT_DATA_DIR,
    epochs: int = 30,
    superbatch_size: int = 256,
    per_alpha: float = 0.2,
    per_beta: float = 0.2,
    experiment_name: str | None = None,
) -> Config:
    """Build a Config for the boat paper reproduction.

    Args:
        scheme: One of ``"uniform"``, ``"per"``, ``"grad"``.
        workdir: Scratch directory for checkpoints / tensorboard / logs.
        data_dir: Directory inside the container containing
            ``170217/final_data.h5`` and ``170223/final_data.h5``.
        epochs: Training epochs. Use ``epochs_for_iterations()`` if you
            want to match the paper's 10 000-step budget.
        superbatch_size: GRAD superbatch size.
        per_alpha, per_beta: PER hyperparameters (paper: 0.2, 0.2).
        experiment_name: Override the default experiment name.

    Returns:
        Configured ``Config`` ready to pass into a trainer.
    """
    if scheme not in {"uniform", "per", "grad"}:
        raise ValueError(f"Unknown scheme: {scheme!r}")

    name = experiment_name or f"paper_repro_mlp_{scheme}"

    return Config(
        data=DataConfig(
            product="boat_170217",  # used by RSSBoatDataSource as the cache key
            source_type="rss",
            data_dir=data_dir,
            features=["v_lin", "v_rot", "cmd_linear_x", "cmd_angular_z"],
            target_columns=["v_lin", "v_rot"],
            sequence_length=SEQUENCE_LENGTH,
            forecast_horizon=FORECAST_HORIZON,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
        ),
        model=ModelConfig(
            model_type="MLP",
            hidden_units=HIDDEN_UNITS,
            dropout=DROPOUT,
            activation="relu",
        ),
        training=TrainingConfig(
            batch_size=BATCH_SIZE,
            epochs=epochs,
            learning_rate=LEARNING_RATE,
            patience=20,
            optimizer="adam",
            loss="mse",
            training_scheme=scheme,
            superbatch_size=superbatch_size if scheme == "grad" else None,
            per_alpha=per_alpha if scheme == "per" else None,
            per_beta=per_beta if scheme == "per" else None,
            enable_experiment_tracking=False,
        ),
        logging=LoggingConfig(
            checkpoint_dir=workdir / "ckpt" / scheme,
            tensorboard_dir=workdir / "tb" / scheme,
            log_dir=workdir / "log" / scheme,
            result_dir=workdir / "res" / scheme,
            log_frequency=200,
        ),
        experiment_name=name,
        seed=42,
    )
