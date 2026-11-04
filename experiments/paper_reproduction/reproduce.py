#!/usr/bin/env python3
"""RSS boat paper reproduction harness.

Runs the three training schemes (uniform / PER / GRAD) on the recovered
boat dataset and writes a comparison table:

    - test loss
    - test MAE per output (v_lin, v_rot)
    - step-1 MSE (the paper's headline metric)

See ``INVENTORY.md`` for setup details, framework gaps, and success
criteria. The intended invocation is::

    docker compose exec tsforecastertraining python3 \\
        experiments/paper_reproduction/reproduce.py \\
        --schemes uniform grad per --epochs 30

Setting ``--schemes uniform`` runs only the baseline.

Outputs land under ``results/paper_reproduction/``:
    - per-scheme training logs
    - ``comparison.json``      machine-readable test metrics
    - ``REPORT.md``            human-readable summary table
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

# Add repo root + this experiment's dir to sys.path so the imports work
# whether you run this from the repo root or from anywhere else.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_uniform_mlp import build_paper_config  # noqa: E402
from data_loader import build_paper_datasets  # noqa: E402

from grad_trainer import GRADTrainer  # noqa: E402
from models import MLP  # noqa: E402
from per_trainer import PERTrainer  # noqa: E402
from trainer import Trainer  # noqa: E402
from training.per import PrioritizedReplayBuffer  # noqa: E402

logger = logging.getLogger("paper_reproduction")


OUTPUT_DIR = _REPO_ROOT / "results" / "paper_reproduction"
SCHEMES = ("uniform", "per", "grad")


def _setup_logging() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )


def _seed(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _step1_mse(model: tf.keras.Model, dataset: tf.data.Dataset) -> dict[str, float]:
    """Compute the paper's headline metric: MSE at the first horizon step,
    per output column."""
    targets, preds = [], []
    for x, y in dataset:
        targets.append(y.numpy())
        preds.append(model(x, training=False).numpy())
    actual = np.concatenate(targets, axis=0)  # (N, H, n_targets)
    predicted = np.concatenate(preds, axis=0)  # (N, H, n_targets)

    step1_actual = actual[:, 0, :]
    step1_pred = predicted[:, 0, :]
    per_target = ((step1_pred - step1_actual) ** 2).mean(axis=0)

    metrics: dict[str, float] = {
        "step1_mse_v_lin": float(per_target[0]),
        "step1_mse_v_rot": float(per_target[1]),
        "step1_mse_mean": float(per_target.mean()),
    }

    # All-horizon MSE (for completeness)
    overall = ((predicted - actual) ** 2).mean()
    metrics["all_horizon_mse"] = float(overall)
    return metrics


def _train_one_scheme(
    *,
    scheme: str,
    workdir: Path,
    data_dir: str,
    epochs: int,
    superbatch_size: int,
    max_trajectories: int | None,
    h5_path: Path,
) -> dict:
    """Run end-to-end training for a single scheme.

    Returns a metrics dict combining trainer summary + paper-style
    step-1 MSE on the test set.
    """
    logger.info("=" * 70)
    logger.info("  Scheme: %s", scheme.upper())
    logger.info("=" * 70)

    _seed(42)
    config = build_paper_config(
        scheme=scheme,
        workdir=workdir,
        data_dir=data_dir,
        epochs=epochs,
        superbatch_size=superbatch_size,
    )

    train_ds, val_ds, test_ds, _norm = build_paper_datasets(
        h5_path,
        sequence_length=config.data.sequence_length,
        horizon=config.data.forecast_horizon,
        batch_size=config.training.batch_size,
        max_trajectories=max_trajectories,
    )

    model = MLP(config, output_dim=len(config.data.target_columns))

    if scheme == "uniform":
        trainer = Trainer(model, config)
    elif scheme == "grad":
        trainer = GRADTrainer(model, config, use_grad=True)
    elif scheme == "per":
        trainer = PERTrainer(model, config, use_per=True)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    start = time.time()
    if scheme == "per":
        # Capacity matches the full training set so PER does the same
        # number of gradient steps per epoch as uniform / GRAD. With a
        # 5000-sample buffer PER otherwise does ~30x less compute and
        # the comparison is meaningless.
        per_buffer = PrioritizedReplayBuffer(
            capacity=200_000,
            alpha=config.training.per_alpha,
            beta=config.training.per_beta,
            epsilon=config.training.per_epsilon,
            beta_increment=0.001,
        )
        trainer.populate_per_buffer_from_dataset(train_ds, per_buffer, max_samples=None)
        trainer.train_with_per(
            train_ds,
            val_ds,
            per_buffer,
            batch_size=config.training.batch_size,
        )
    else:
        trainer.train(train_ds, val_ds)
    train_seconds = time.time() - start

    trainer.restore_best_checkpoint()

    test_loss, test_mae = trainer.validate(test_ds)
    paper_metrics = _step1_mse(model, test_ds)

    summary = {
        "scheme": scheme,
        "train_seconds": train_seconds,
        "best_val_loss": float(trainer.best_val_loss.numpy()),
        "test_loss": float(
            test_loss.numpy() if hasattr(test_loss, "numpy") else test_loss
        ),
        "test_mae": float(test_mae.numpy() if hasattr(test_mae, "numpy") else test_mae),
        **paper_metrics,
    }
    logger.info(
        "  scheme=%s test_loss=%.6f test_mae=%.6f "
        "step1_v_lin=%.6f step1_v_rot=%.6f (train %.1fs)",
        scheme,
        summary["test_loss"],
        summary["test_mae"],
        summary["step1_mse_v_lin"],
        summary["step1_mse_v_rot"],
        summary["train_seconds"],
    )
    return summary


def _write_report(results: dict[str, dict], output: Path) -> None:
    rows = []
    rows.append("# RSS Boat Paper Reproduction — Report")
    rows.append("")
    rows.append("Per-scheme test metrics. Headline metric (per the paper) is")
    rows.append("**step-1 MSE per output**.")
    rows.append("")
    rows.append(
        "| Scheme | test loss | test MAE | step-1 MSE v_lin | step-1 MSE v_rot | train "
        "time (s) |"
    )
    rows.append("|---|---:|---:|---:|---:|---:|")
    for scheme in SCHEMES:
        if scheme not in results:
            continue
        r = results[scheme]
        rows.append(
            f"| {scheme} | {r['test_loss']:.6f} | {r['test_mae']:.6f} | "
            f"{r['step1_mse_v_lin']:.6f} | {r['step1_mse_v_rot']:.6f} | "
            f"{r['train_seconds']:.1f} |"
        )

    rows.append("")
    if "uniform" in results and "grad" in results:
        u = results["uniform"]
        g = results["grad"]
        delta_lin = (g["step1_mse_v_lin"] - u["step1_mse_v_lin"]) / u["step1_mse_v_lin"]
        delta_rot = (g["step1_mse_v_rot"] - u["step1_mse_v_rot"]) / u["step1_mse_v_rot"]
        rows.append(
            f"GRAD vs uniform — Δ v_lin step-1 MSE: {delta_lin:+.1%}, "
            f"Δ v_rot step-1 MSE: {delta_rot:+.1%}"
        )
    if "uniform" in results and "per" in results:
        u = results["uniform"]
        p = results["per"]
        delta_lin = (p["step1_mse_v_lin"] - u["step1_mse_v_lin"]) / u["step1_mse_v_lin"]
        delta_rot = (p["step1_mse_v_rot"] - u["step1_mse_v_rot"]) / u["step1_mse_v_rot"]
        rows.append(
            f"PER vs uniform — Δ v_lin step-1 MSE: {delta_lin:+.1%}, "
            f"Δ v_rot step-1 MSE: {delta_rot:+.1%}"
        )

    rows.append("")
    rows.append(
        "Negative deltas mean the alternative scheme beat uniform on that output."
    )
    rows.append("Per `INVENTORY.md` success criteria, we want PER and GRAD to ")
    rows.append("each beat uniform on at least one of the two outputs.")
    output.write_text("\n".join(rows) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--schemes",
        nargs="+",
        default=list(SCHEMES),
        choices=SCHEMES,
        help="Which schemes to run (default: all three).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Training epochs per scheme (default: 30).",
    )
    parser.add_argument(
        "--data-dir",
        default="/app/data/external",
        help="Container path to the boat HDF5 directory.",
    )
    parser.add_argument(
        "--superbatch-size",
        type=int,
        default=256,
        help="GRAD superbatch size (default: 256).",
    )
    parser.add_argument(
        "--session",
        default="170217",
        help="Boat session subdir under --data-dir (default: 170217).",
    )
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=2000,
        help=(
            "Cap the number of trajectories used (default: 2000). "
            "The full 170217 set has ~110k trajectories, vastly more "
            "than the paper's compute budget. Set to 0 for no cap."
        ),
    )
    args = parser.parse_args()

    _setup_logging()
    workdir = Path(tempfile.mkdtemp(prefix="paper_repro_"))
    h5_path = Path(args.data_dir) / args.session / "final_data.h5"
    if not h5_path.exists():
        logger.error("HDF5 file not found: %s", h5_path)
        return 1
    max_traj = None if args.max_trajectories <= 0 else args.max_trajectories
    logger.info("Workdir:        %s", workdir)
    logger.info("Output dir:     %s", OUTPUT_DIR)
    logger.info("HDF5 file:      %s", h5_path)
    logger.info("Max trajectories: %s", max_traj or "ALL")

    results: dict[str, dict] = {}
    try:
        for scheme in args.schemes:
            results[scheme] = _train_one_scheme(
                scheme=scheme,
                workdir=workdir,
                data_dir=args.data_dir,
                epochs=args.epochs,
                superbatch_size=args.superbatch_size,
                max_trajectories=max_traj,
                h5_path=h5_path,
            )
    finally:
        # Persist whatever we have, even if a later scheme failed.
        if results:
            (OUTPUT_DIR / "comparison.json").write_text(json.dumps(results, indent=2))
            _write_report(results, OUTPUT_DIR / "REPORT.md")
            logger.info("Wrote %s and %s", "comparison.json", "REPORT.md")
        shutil.rmtree(workdir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
