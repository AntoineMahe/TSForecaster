#!/usr/bin/env python3
"""End-to-end TSForecaster tutorial.

This script walks a newcomer through the full TSForecaster workflow on a
self-contained synthetic dataset:

    1. Load + inspect data
    2. Build a tf.data pipeline (split → normalize → window)
    3. Run a naive last-value baseline
    4. Train an MLP point-estimate model
    5. Train an LSTM point-estimate model
    6. Train an Attention quantile model (distributional)
    7. Compare metrics
    8. Plot a fan chart for the distributional model

It uses the framework's real ``Config`` + ``TimeSeriesDataPipeline`` +
``Trainer`` rather than ad-hoc helpers so the tutorial doubles as a
working reference.

Run from the repo root inside the training container::

    docker compose exec tsforecastertraining python3 examples/tutorial.py

Outputs go to ``results/tutorial/``: training logs, metrics summary, and
a fan chart PNG for the distributional model.
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

# Make the repo importable when running from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    TrainingConfig,
)
from data_pipeline import TimeSeriesDataPipeline  # noqa: E402
from models import LSTM, MLP  # noqa: E402
from models.distributional.wrappers import make_distributional_attention  # noqa: E402
from trainer import Trainer  # noqa: E402
from visualization import (  # noqa: E402
    compute_coverage_statistics,
    compute_prediction_metrics,
    plot_fan_chart,
    print_coverage_statistics,
)


OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "tutorial"


# ---------------------------------------------------------------------------
# Step 0 — setup
# ---------------------------------------------------------------------------
def setup() -> Path:
    """Create the output directory and configure logging."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    np.random.seed(42)
    tf.random.set_seed(42)
    return OUTPUT_DIR


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
SEQUENCE_LENGTH = 60
FORECAST_HORIZON = 4
TARGET = "close"
FEATURES = ["open", "high", "low", "close", "volume"]


def _make_config(
    *,
    workdir: Path,
    model_type: str,
    hidden_units: list[int],
    use_distributional: bool = False,
    epochs: int = 5,
    experiment_name: str = "tutorial",
) -> Config:
    """Build a Config tailored to the synthetic 'easy' pattern."""
    return Config(
        data=DataConfig(
            product="easy",
            source_type="synthetic",
            num_timesteps=4000,
            features=FEATURES,
            target_columns=[TARGET],
            sequence_length=SEQUENCE_LENGTH,
            forecast_horizon=FORECAST_HORIZON,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
        ),
        model=ModelConfig(
            model_type=model_type,
            hidden_units=hidden_units,
            dropout=0.0,
            activation="relu",
            attention_dim=32,
            use_distributional=use_distributional,
        ),
        training=TrainingConfig(
            batch_size=64,
            epochs=epochs,
            learning_rate=1e-3,
            patience=10,
            enable_experiment_tracking=False,
        ),
        logging=LoggingConfig(
            checkpoint_dir=workdir / "ckpt",
            tensorboard_dir=workdir / "tb",
            log_dir=workdir / "log",
            result_dir=workdir / "res",
            log_frequency=1000,
        ),
        experiment_name=experiment_name,
        seed=42,
    )


# ---------------------------------------------------------------------------
# Step 1 — data
# ---------------------------------------------------------------------------
def build_datasets(workdir: Path):
    """Run the framework's real data pipeline on the 'easy' synthetic set.

    Returns the tf.data datasets plus the pipeline (so we can denormalize
    predictions back into the original feature units).
    """
    print("\n" + "=" * 70)
    print("  STEP 1 — DATA: synthetic 'easy' pattern".center(70))
    print("=" * 70)

    config = _make_config(workdir=workdir, model_type="MLP", hidden_units=[32])
    pipeline = TimeSeriesDataPipeline(config)
    train_ds, val_ds, test_ds = pipeline.build_datasets()

    # Probe one batch so the user sees the shapes being passed to the model
    for x, y in train_ds.take(1):
        print(f"  Train window x: {tuple(x.shape)}  (batch, seq_len, features)")
        print(f"  Train target y: {tuple(y.shape)}  (batch, horizon, n_targets)")
    print(f"  Target column: {TARGET!r}")
    print(f"  Forecast horizon: {FORECAST_HORIZON} steps")

    return train_ds, val_ds, test_ds, pipeline, config


# ---------------------------------------------------------------------------
# Step 2 — baseline
# ---------------------------------------------------------------------------
def evaluate_persistence_baseline(test_ds, target_idx: int) -> dict:
    """Last-value persistence: predict y_{t+1..t+H} = x_t (target feature).

    The naive baseline anyone has to beat. Computed in the normalized space
    (same space the models are trained on) so MAE numbers are comparable.
    """
    print("\n" + "=" * 70)
    print("  STEP 2 — BASELINE: last-value persistence".center(70))
    print("=" * 70)

    actuals, preds = [], []
    for x, y in test_ds:
        # Last observed value of the target feature, broadcast to all horizon steps.
        last = x[:, -1:, target_idx : target_idx + 1].numpy()
        pred = np.repeat(last, repeats=y.shape[1], axis=1)  # (batch, H, 1)
        preds.append(pred)
        actuals.append(y.numpy())

    actual = np.concatenate(actuals, axis=0)
    predicted = np.concatenate(preds, axis=0)
    metrics = compute_prediction_metrics(actual, predicted, feature_names=[TARGET])

    print(
        f"  MAE: {metrics['overall_mae']:.4f}   "
        f"RMSE: {metrics['overall_rmse']:.4f}   "
        f"R²: {metrics['overall_r2']:.4f}"
    )
    return metrics


# ---------------------------------------------------------------------------
# Step 3 — train + evaluate point-estimate models
# ---------------------------------------------------------------------------
def _train_and_evaluate_point(
    *,
    name: str,
    config: Config,
    model: tf.keras.Model,
    train_ds,
    val_ds,
    test_ds,
) -> dict:
    print("\n" + "-" * 70)
    print(f"  Training {name}")
    print("-" * 70)

    trainer = Trainer(model, config)
    trainer.train(train_ds, val_ds)

    actuals, preds = [], []
    for x, y in test_ds:
        actuals.append(y.numpy())
        preds.append(model(x, training=False).numpy())
    actual = np.concatenate(actuals, axis=0)
    predicted = np.concatenate(preds, axis=0)

    metrics = compute_prediction_metrics(actual, predicted, feature_names=[TARGET])
    print(
        f"  {name}  MAE: {metrics['overall_mae']:.4f}   "
        f"RMSE: {metrics['overall_rmse']:.4f}   "
        f"R²: {metrics['overall_r2']:.4f}"
    )
    return metrics


def train_mlp(workdir: Path, train_ds, val_ds, test_ds) -> dict:
    print("\n" + "=" * 70)
    print("  STEP 3a — MLP (point estimate)".center(70))
    print("=" * 70)

    config = _make_config(
        workdir=workdir,
        model_type="MLP",
        hidden_units=[64, 32],
        epochs=8,
        experiment_name="tutorial_mlp",
    )
    model = MLP(config, output_dim=1)
    return _train_and_evaluate_point(
        name="MLP",
        config=config,
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
    )


def train_lstm(workdir: Path, train_ds, val_ds, test_ds) -> dict:
    print("\n" + "=" * 70)
    print("  STEP 3b — LSTM (point estimate)".center(70))
    print("=" * 70)

    config = _make_config(
        workdir=workdir,
        model_type="LSTM",
        hidden_units=[32],
        epochs=8,
        experiment_name="tutorial_lstm",
    )
    model = LSTM(config, output_dim=1)
    return _train_and_evaluate_point(
        name="LSTM",
        config=config,
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
    )


# ---------------------------------------------------------------------------
# Step 4 — distributional (quantile) attention model
# ---------------------------------------------------------------------------
QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def train_distributional_attention(
    workdir: Path, train_ds, val_ds, test_ds, output_dir: Path
) -> dict:
    """Train an Attention model with a quantile head and compute metrics +
    fan chart against the test set."""
    print("\n" + "=" * 70)
    print("  STEP 4 — Attention + quantile regression (distributional)".center(70))
    print("=" * 70)

    config = _make_config(
        workdir=workdir,
        model_type="Attention",
        hidden_units=[32],
        use_distributional=True,
        epochs=8,
        experiment_name="tutorial_attention_dist",
    )
    model = make_distributional_attention(
        config,
        output_dim=1,
        quantiles=QUANTILES,
        attention_type="single",
    )

    trainer = Trainer(model, config)
    trainer.train(train_ds, val_ds)

    # Collect predictions across the test set.
    actuals, q_preds = [], []
    for x, y in test_ds:
        actuals.append(y.numpy())
        q_preds.append(model(x, training=False).numpy())
    actual = np.concatenate(actuals, axis=0)  # (N, H, 1)
    quantile_preds = np.concatenate(q_preds, axis=0)  # (N, H, 1, n_quantiles)

    median_idx = QUANTILES.index(0.5)
    median_pred = quantile_preds[..., median_idx]  # (N, H, 1)

    metrics = compute_prediction_metrics(actual, median_pred, feature_names=[TARGET])
    print(
        f"  Attention/quantile MAE (median): {metrics['overall_mae']:.4f}   "
        f"RMSE: {metrics['overall_rmse']:.4f}   "
        f"R²: {metrics['overall_r2']:.4f}"
    )

    # Fan chart on the first horizon step (most reliable; later steps fan out).
    h0_actual = actual[:, 0, :]  # (N, 1)
    h0_quantiles = quantile_preds[:, 0, :, :]  # (N, 1, n_quantiles)

    fan_path = output_dir / "attention_fan_chart_h1.png"
    plot_fan_chart(
        actual=h0_actual,
        quantile_predictions=h0_quantiles,
        quantile_levels=QUANTILES,
        feature_names=[TARGET],
        confidence_levels=[0.5, 0.9],
        title="Tutorial — Attention quantile forecast (horizon=1)",
        save_path=fan_path,
    )
    print(f"  Fan chart saved → {fan_path}")

    # Calibration: fraction of test points landing inside each interval.
    coverage = compute_coverage_statistics(
        actual=h0_actual,
        quantile_predictions=h0_quantiles,
        quantile_levels=QUANTILES,
        confidence_levels=[0.5, 0.9],
    )
    print_coverage_statistics(coverage)

    return metrics


# ---------------------------------------------------------------------------
# Step 5 — comparison table
# ---------------------------------------------------------------------------
def print_summary(output_dir: Path, results: dict[str, dict]) -> None:
    print("\n" + "=" * 70)
    print("  STEP 5 — RESULTS".center(70))
    print("=" * 70)

    rows = [
        (name, m["overall_mae"], m["overall_rmse"], m["overall_r2"])
        for name, m in results.items()
    ]

    print(f"  {'Model':<20} {'MAE':>10} {'RMSE':>10} {'R²':>10}")
    print(f"  {'-' * 20} {'-' * 10:>10} {'-' * 10:>10} {'-' * 10:>10}")
    for name, mae, rmse, r2 in rows:
        print(f"  {name:<20} {mae:>10.4f} {rmse:>10.4f} {r2:>10.4f}")

    summary_path = output_dir / "metrics.txt"
    with summary_path.open("w") as f:
        f.write("model,mae,rmse,r2\n")
        for name, mae, rmse, r2 in rows:
            f.write(f"{name},{mae:.6f},{rmse:.6f},{r2:.6f}\n")
    print(f"\n  Summary written → {summary_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    output_dir = setup()

    # Per-experiment scratch dir so checkpoints/tensorboard files don't pile
    # up in the repo. Cleaned up after the tutorial finishes.
    workdir = Path(tempfile.mkdtemp(prefix="tsforecaster_tutorial_"))
    print(f"  Working directory: {workdir}")
    print(f"  Output directory:  {output_dir}")

    try:
        train_ds, val_ds, test_ds, pipeline, _ = build_datasets(workdir)

        # 'close' is feature index 3 in FEATURES; persistence reads it from x.
        target_idx = FEATURES.index(TARGET)

        results: dict[str, dict] = {}
        results["Persistence"] = evaluate_persistence_baseline(test_ds, target_idx)
        results["MLP"] = train_mlp(workdir, train_ds, val_ds, test_ds)
        results["LSTM"] = train_lstm(workdir, train_ds, val_ds, test_ds)
        results["Attention/quantile"] = train_distributional_attention(
            workdir, train_ds, val_ds, test_ds, output_dir
        )

        print_summary(output_dir, results)
        print("\nDone. Open results/tutorial/ for the fan chart and metrics.\n")
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
