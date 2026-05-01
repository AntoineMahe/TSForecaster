"""JINT-aligned config builder for the Heron USV reproduction.

Mirrors `tab:networks_performances` in the JINT paper:
MLP[32, 32] + leaky-ReLU, 6-step input, 5-step horizon, batch 16, Adam 1e-3.
Schemes: uniform (STD), per (PER), grad (GRAD).

The config's data block is a placeholder — `data_loader.build_jint_datasets`
constructs `tf.data.Dataset` objects directly and bypasses
`TimeSeriesDataPipeline`.
"""

from __future__ import annotations

from pathlib import Path

from config import (  # noqa: E402  — see reproduce.py for sys.path setup
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)


PAPER_SEQUENCE_LENGTH = 6
PAPER_HORIZON = 5
PAPER_BATCH_SIZE = 16
PAPER_LR = 1e-3
PAPER_HIDDEN_UNITS = [32, 32]
PAPER_DROPOUT = 0.0
PAPER_ITERATIONS = 5000
PAPER_SUPER_BATCH = (
    512  # training_main.py default; L704 notes multi-step saturation only ≥ 2048
)
PAPER_PER_ALPHA = 0.7
PAPER_PER_BETA = 0.7
PAPER_PER_REPLAY = 4
PAPER_TARGET_NAMES = ["v_lin", "v_lat", "v_rot"]


def build_jint_config(
    *,
    scheme: str,
    workdir: Path,
    iterations: int = PAPER_ITERATIONS,
    super_batch_size: int = PAPER_SUPER_BATCH,
    per_alpha: float = PAPER_PER_ALPHA,
    per_beta: float = PAPER_PER_BETA,
    sequence_length: int = PAPER_SEQUENCE_LENGTH,
    horizon: int = PAPER_HORIZON,
    batch_size: int = PAPER_BATCH_SIZE,
    epochs: int = 1,
    experiment_name: str | None = None,
) -> Config:
    if scheme not in {"uniform", "per", "grad"}:
        raise ValueError(f"Unknown scheme: {scheme!r}")
    name = experiment_name or f"jint_mlp_{scheme}"

    return Config(
        data=DataConfig(
            product="easy",
            source_type="synthetic",
            num_timesteps=100,
            # The actual features come from the .bag.h5 file; these are
            # placeholders that satisfy the Config validator
            # (target_columns must be a subset). The real shape is wired
            # through the data_loader, not the data section.
            features=list(PAPER_TARGET_NAMES) + ["cmd_lin", "cmd_ang"],
            target_columns=list(PAPER_TARGET_NAMES),
            sequence_length=sequence_length,
            forecast_horizon=horizon,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
        ),
        model=ModelConfig(
            model_type="MLP",
            hidden_units=PAPER_HIDDEN_UNITS,
            dropout=PAPER_DROPOUT,
            activation="leaky_relu",
        ),
        training=TrainingConfig(
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=PAPER_LR,
            patience=10_000_000,
            optimizer="adam",
            loss="mse",
            training_scheme=scheme,
            superbatch_size=super_batch_size if scheme == "grad" else None,
            per_alpha=per_alpha if scheme == "per" else None,
            per_beta=per_beta if scheme == "per" else None,
            # The paper's GRAD prioritizes by ∂L/∂ŷ (Katharopoulos &
            # Fleuret 2018 upper-bound), not by per-sample loss. The
            # framework defaults to the loss-based proxy for speed; we
            # override here so the JINT comparison actually exercises the
            # paper's signal.
            grad_use_loss_based=False,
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
