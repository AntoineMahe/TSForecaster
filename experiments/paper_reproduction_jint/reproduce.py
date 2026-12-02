#!/usr/bin/env python3
"""JINT paper (Heron USV) reproduction harness.

Async-friendly, resumable. Each (scheme, seed, [grid-param]) combo is run
once, results appended to ``comparison.json``, and the human report
``REPORT.md`` regenerated after every combo. If you re-run the script,
combos already in ``comparison.json`` are skipped.

The reported headline metric matches the paper's Table tab:networks_performances:
**aggregate single-step RMSE** = sqrt(mean over (batch, n_targets) of squared
error at horizon=1). We also report multi-step RMSE and per-output MSE for
completeness.

Usage::

    docker compose exec tsforecastertraining python3 \\
        experiments/paper_reproduction_jint/reproduce.py \\
        --schemes uniform per grad --seeds 5 --iterations 5000

Best-known params (paper text) are used by default. Grid search variants
are exposed via flags::

    --grid-search per       # PER α × β grid
    --grid-search grad      # GRAD super_batch grid
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import build_jint_datasets  # noqa: E402
from jint_config import build_jint_config  # noqa: E402

from grad_trainer import GRADTrainer  # noqa: E402
from models import MLP  # noqa: E402
from per_trainer import PERTrainer  # noqa: E402
from trainer import Trainer  # noqa: E402
from training.per import PrioritizedReplayBuffer  # noqa: E402

logger = logging.getLogger("jint_repro")

OUTPUT_DIR = _REPO_ROOT / "results" / "paper_reproduction_jint"
SCHEMES = ("uniform", "per", "grad")

# Paper grids (JINT.tex, L631)
PAPER_PER_ALPHAS = tuple(round(0.1 * k, 1) for k in range(1, 10))  # 0.1..0.9
PAPER_PER_BETAS = tuple(round(0.1 * k, 1) for k in range(1, 10))
PAPER_GRAD_SBS = tuple(2**k for k in range(5, 14))  # 32, 64, ..., 8192


def _setup_logging() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _epochs_for_iterations(
    n_train_windows: int,
    batch_size: int,
    iterations: int,
    *,
    scheme: str,
    super_batch_size: int,
) -> int:
    """How many epochs each scheme needs to reach a target iteration count.

    Iteration accounting differs by scheme:
      - uniform / per: 1 train_step per mini-batch → steps_per_epoch =
        n_train_windows / batch_size.
      - grad: GRADTrainer accumulates a superbatch (size ``super_batch_size``)
        before each train_step, so it does
        ``n_train_windows / super_batch_size`` train_steps per epoch — 32×
        fewer than uniform at default sizes. Without this scheme-aware
        accounting, GRAD does ~1.4k iterations per ``epochs=1`` while
        uniform does ~43k, which would compare apples to oranges.

    Paper's setup runs all schemes at the same iteration count
    (training_main.py + nn_train_scripts/drone_simu_scripts/*.sh).
    """
    if scheme == "grad":
        steps_per_epoch = max(1, n_train_windows // max(1, super_batch_size))
    else:
        steps_per_epoch = max(1, n_train_windows // max(1, batch_size))
    return max(
        1, iterations // steps_per_epoch + (1 if iterations % steps_per_epoch else 0)
    )


def _eval_metrics(model, dataset) -> dict:
    """Compute aggregate single-step / multi-step RMSE and per-output MSE."""
    targets, preds = [], []
    for x, y in dataset:
        targets.append(y.numpy())
        preds.append(model(x, training=False).numpy())
    actual = np.concatenate(targets, axis=0)
    predicted = np.concatenate(preds, axis=0)

    sq = (predicted - actual) ** 2
    step1_per_target = sq[:, 0, :].mean(axis=0)  # (n_targets,)
    multi_per_target = sq.mean(axis=(0, 1))  # average over batch + horizon

    return {
        "single_step_rmse_aggregate": float(np.sqrt(sq[:, 0, :].mean())),
        "multi_step_rmse_aggregate": float(np.sqrt(sq.mean())),
        "step1_mse_per_target": [float(v) for v in step1_per_target],
        "multi_mse_per_target": [float(v) for v in multi_per_target],
        "n_test_windows": int(actual.shape[0]),
    }


def _train_one(
    *,
    scheme: str,
    seed: int,
    workdir: Path,
    data_dir: Path,
    iterations: int,
    sequence_length: int,
    horizon: int,
    batch_size: int,
    n_folds: int,
    test_idx: int,
    val_idx: int,
    super_batch_size: int,
    per_alpha: float,
    per_beta: float,
    state_indices: tuple[int, ...],
    file_glob: str,
    max_train_windows: int | None,
    per_warmup_iterations: int,
    learning_rate: float,
    dropout: float,
    per_refresh_rate: int | None,
) -> dict:
    """Run one (scheme, seed) combo end-to-end. Returns metrics dict."""
    _seed_all(seed)
    train_ds, val_ds, test_ds, norm, info = build_jint_datasets(
        data_dir,
        sequence_length=sequence_length,
        horizon=horizon,
        batch_size=batch_size,
        n_folds=n_folds,
        test_idx=test_idx,
        val_idx=val_idx,
        state_indices=state_indices,
        file_glob=file_glob,
        max_train_windows=max_train_windows,
        seed=seed,
    )
    n_train_windows = info["n_windows"]["train"]
    n_targets = info["n_targets"]
    n_features = info["n_features"]
    epochs = _epochs_for_iterations(
        n_train_windows,
        batch_size,
        iterations,
        scheme=scheme,
        super_batch_size=super_batch_size,
    )

    config = build_jint_config(
        scheme=scheme,
        workdir=workdir / f"{scheme}_s{seed}",
        iterations=iterations,
        super_batch_size=super_batch_size,
        per_alpha=per_alpha,
        per_beta=per_beta,
        per_refresh_rate=per_refresh_rate,
        sequence_length=sequence_length,
        horizon=horizon,
        batch_size=batch_size,
        learning_rate=learning_rate,
        dropout=dropout,
        epochs=epochs,
        experiment_name=f"jint_{scheme}_s{seed}",
    )
    target_columns = list(config.data.target_columns)[:n_targets]
    while len(target_columns) < n_targets:
        target_columns.append(f"y{len(target_columns)}")
    config.data.target_columns = target_columns

    model = MLP(config, output_dim=n_targets)
    warmup_iterations_run = 0

    if scheme == "uniform":
        trainer = Trainer(model, config)
    elif scheme == "grad":
        trainer = GRADTrainer(model, config, use_grad=True)
    elif scheme == "per":
        # Paper protocol (per_grid_search_loaded_NN.sh, JINT.tex L487):
        # PER trains on top of a STD-trained checkpoint. Cold-starting PER
        # with high (alpha, beta) over-prioritizes outliers before the
        # model has structure to learn from — observed as a +9% loss
        # against uniform in the JINT v2 run. Here we warm up the same
        # MLP with the standard Trainer for `per_warmup_iterations`,
        # *then* hand the warmed model to PERTrainer for the remaining
        # PER iterations. Both phases share the model object so weights
        # carry forward; each phase gets a fresh optimizer (matches
        # paper, which loads BaseNN weights but starts a new TF1 train op).
        if per_warmup_iterations > 0:
            warmup_epochs = _epochs_for_iterations(
                n_train_windows,
                batch_size,
                per_warmup_iterations,
                scheme="uniform",
                super_batch_size=super_batch_size,
            )
            warmup_cfg = build_jint_config(
                scheme="uniform",
                workdir=workdir / f"per_warmup_s{seed}",
                iterations=per_warmup_iterations,
                super_batch_size=super_batch_size,
                per_alpha=per_alpha,
                per_beta=per_beta,
                sequence_length=sequence_length,
                horizon=horizon,
                batch_size=batch_size,
                learning_rate=learning_rate,
                dropout=dropout,
                epochs=warmup_epochs,
                experiment_name=f"jint_per_warmup_s{seed}",
            )
            warmup_cfg.data.target_columns = target_columns
            warmup_trainer = Trainer(model, warmup_cfg)
            logger.info(
                "PER warmup: uniform-training the model for %d iterations "
                "(%d epochs) before switching to PER",
                per_warmup_iterations,
                warmup_epochs,
            )
            warmup_trainer.train(train_ds, val_ds)
            warmup_iterations_run = per_warmup_iterations
        trainer = PERTrainer(model, config, use_per=True)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    t0 = time.time()
    if scheme == "per":
        per_buffer = PrioritizedReplayBuffer(
            capacity=max(200_000, n_train_windows + 1000),
            alpha=per_alpha,
            beta=per_beta,
            epsilon=config.training.per_epsilon,
            beta_increment=0.001,
        )
        # Cap populate at 100k. With ~700k training windows, the per-sample
        # add() loop is the dominant time cost (~hours at full size). 100k is
        # ample for PER's importance distribution to find informative samples
        # — paper's training set was ~1M but with experience_replay=4 the
        # effective unique-sample budget is similar.
        trainer.populate_per_buffer_from_dataset(
            train_ds, per_buffer, max_samples=100_000
        )
        trainer.train_with_per(train_ds, val_ds, per_buffer, batch_size=batch_size)
    else:
        trainer.train(train_ds, val_ds)
    train_seconds = time.time() - t0

    trainer.restore_best_checkpoint()
    test_loss, test_mae = trainer.validate(test_ds)
    metrics = _eval_metrics(model, test_ds)

    # Autoregressive trajectory RMSE (paper's "multi-step RMSE" metric).
    # Only meaningful for h=1 single-step models — for direct-multi-step
    # models we already have a per-horizon RMSE in _eval_metrics. Adds
    # ``ar_rmse_aggregate`` and per-step / per-target arrays to the
    # entry so downstream comparisons can use the paper's actual metric.
    ar_metrics: dict = {}
    if horizon == 1:
        from ar_eval import autoregressive_rmse
        from data_loader import discover_files, kfold_split_files

        ar_steps = max(20, sequence_length * 2)
        files = discover_files(data_dir, pattern=file_glob)
        _, _, test_files = kfold_split_files(
            files, n_folds=n_folds, test_idx=test_idx, val_idx=val_idx
        )
        try:
            ar_metrics = autoregressive_rmse(
                model,
                test_files,
                sequence_length=sequence_length,
                ar_steps=ar_steps,
                state_indices=state_indices,
                norm_mean=norm.mean,
                norm_std=norm.std,
                max_starts_per_file=200,
            )
        except Exception as exc:  # pragma: no cover — never block the run on AR eval
            logger.warning("AR eval failed: %s", exc)
            ar_metrics = {"ar_eval_error": str(exc)}

    return {
        "scheme": scheme,
        "seed": seed,
        "epochs_run": epochs,
        "iterations_target": iterations,
        "warmup_iterations_run": warmup_iterations_run,
        "n_train_windows": n_train_windows,
        "n_features": n_features,
        "n_targets": n_targets,
        "fold": {"test_idx": test_idx, "val_idx": val_idx, "n_folds": n_folds},
        "params": {
            "super_batch_size": super_batch_size if scheme == "grad" else None,
            "per_alpha": per_alpha if scheme == "per" else None,
            "per_beta": per_beta if scheme == "per" else None,
            "per_warmup_iterations": per_warmup_iterations if scheme == "per" else None,
        },
        "train_seconds": train_seconds,
        "best_val_loss": float(trainer.best_val_loss.numpy()),
        "test_loss": float(
            test_loss.numpy() if hasattr(test_loss, "numpy") else test_loss
        ),
        "test_mae": float(test_mae.numpy() if hasattr(test_mae, "numpy") else test_mae),
        **metrics,
        **ar_metrics,
    }


def _combo_id(entry: dict) -> str:
    p = entry.get("params") or {}
    sbs = p.get("super_batch_size")
    a = p.get("per_alpha")
    b = p.get("per_beta")
    warmup = p.get("per_warmup_iterations")
    fold = entry.get("fold") or {}
    return (
        f"{entry['scheme']}|seed={entry['seed']}"
        f"|sbs={sbs}|a={a}|b={b}|warmup={warmup}"
        f"|fold={fold.get('test_idx')}-{fold.get('val_idx')}"
    )


def _load_existing(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning("comparison.json was malformed — starting over")
        return []


def _aggregate(results: list[dict]) -> dict:
    """Group by (scheme, super_batch, alpha, beta, warmup), average over seeds."""
    by_key: dict[tuple, list[dict]] = {}
    for r in results:
        p = r.get("params") or {}
        key = (
            r["scheme"],
            p.get("super_batch_size"),
            p.get("per_alpha"),
            p.get("per_beta"),
            p.get("per_warmup_iterations"),
        )
        by_key.setdefault(key, []).append(r)

    summary = []
    for (scheme, sbs, a, b, warmup), rs in sorted(
        by_key.items(), key=lambda x: (x[0][0], x[0][1] or 0, x[0][4] or 0)
    ):
        ss_rmse = np.array([r["single_step_rmse_aggregate"] for r in rs])
        ms_rmse = np.array([r["multi_step_rmse_aggregate"] for r in rs])
        summary.append(
            {
                "scheme": scheme,
                "super_batch_size": sbs,
                "per_alpha": a,
                "per_beta": b,
                "per_warmup_iterations": warmup,
                "n_seeds": len(rs),
                "single_step_rmse_mean": float(ss_rmse.mean()),
                "single_step_rmse_std": float(
                    ss_rmse.std(ddof=0) if len(rs) > 1 else 0.0
                ),
                "multi_step_rmse_mean": float(ms_rmse.mean()),
                "multi_step_rmse_std": float(
                    ms_rmse.std(ddof=0) if len(rs) > 1 else 0.0
                ),
                "train_seconds_mean": float(np.mean([r["train_seconds"] for r in rs])),
            }
        )
    return {"summary": summary, "n_runs": len(results)}


def _write_report(results: list[dict], output: Path) -> None:
    agg = _aggregate(results)
    rows = ["# JINT paper reproduction — incremental report", ""]
    rows.append(
        f"Runs completed: **{agg['n_runs']}** (see comparison.json for per-run records)"
    )
    rows.append("")
    rows.append("## Aggregate (mean ± std over seeds)")
    rows.append("")
    rows.append(
        "| Scheme | super_batch | α | β | warmup | n_seeds | single-step RMSE | "
        "multi-step RMSE |"
    )
    rows.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in agg["summary"]:
        rows.append(
            f"| {s['scheme']} | {s['super_batch_size'] or '—'} | "
            f"{s['per_alpha'] or '—'} | {s['per_beta'] or '—'} | "
            f"{s['per_warmup_iterations'] or '—'} | "
            f"{s['n_seeds']} | "
            f"{s['single_step_rmse_mean']:.4f} ± {s['single_step_rmse_std']:.4f} | "
            f"{s['multi_step_rmse_mean']:.4f} ± {s['multi_step_rmse_std']:.4f} |"
        )
    rows.append("")
    rows.append("## Paper target (JINT, tab:networks_performances)")
    rows.append("")
    rows.append(
        "| Scheme | single-step RMSE (full random) | single-step RMSE (unbalanced) |"
    )
    rows.append("|---|---:|---:|")
    rows.append("| STD  | 0.066 ± 0.014 | 0.082 ± 0.003 |")
    rows.append("| PER  | 0.060 ± 0.006 | **0.068** ± 0.005 |")
    rows.append("| GRAD | **0.052** ± 0.007 | 0.070 ± 0.003 |")
    output.write_text("\n".join(rows) + "\n")


def _build_combos(args) -> list[dict]:
    """Return list of dicts, each describing one combo to run."""
    # Resolve fold list. --test-folds wins; otherwise single fold from
    # --test-idx/--val-idx.
    if args.test_folds:
        fold_pairs = [(t, (t % args.n_folds) + 1) for t in args.test_folds]
    else:
        fold_pairs = [(args.test_idx, args.val_idx)]

    combos: list[dict] = []
    for test_idx, val_idx in fold_pairs:
        for seed in args.seeds:
            for scheme in args.schemes:
                if scheme == "per" and args.grid_search == "per":
                    for a, b in itertools.product(PAPER_PER_ALPHAS, PAPER_PER_BETAS):
                        combos.append(
                            {
                                "scheme": "per",
                                "seed": seed,
                                "super_batch_size": args.super_batch_size,
                                "per_alpha": a,
                                "per_beta": b,
                                "test_idx": test_idx,
                                "val_idx": val_idx,
                            }
                        )
                elif scheme == "grad" and args.grid_search == "grad":
                    for sbs in PAPER_GRAD_SBS:
                        combos.append(
                            {
                                "scheme": "grad",
                                "seed": seed,
                                "super_batch_size": sbs,
                                "per_alpha": args.per_alpha,
                                "per_beta": args.per_beta,
                                "test_idx": test_idx,
                                "val_idx": val_idx,
                            }
                        )
                else:
                    combos.append(
                        {
                            "scheme": scheme,
                            "seed": seed,
                            "super_batch_size": args.super_batch_size,
                            "per_alpha": args.per_alpha,
                            "per_beta": args.per_beta,
                            "test_idx": test_idx,
                            "val_idx": val_idx,
                        }
                    )
    return combos


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--data-dir",
        default="/app/data/external/boat_simu",
        help="Container path to the directory holding *.bag.h5 files",
    )
    parser.add_argument("--file-glob", default="*.bag.h5")
    parser.add_argument("--state-indices", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sequence-length", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument(
        "--test-folds",
        type=int,
        nargs="+",
        default=None,
        help=(
            "List of test_idx values to iterate over (1-indexed). For each "
            "test_idx, val_idx is set to (test_idx %% n_folds) + 1 so "
            "val and test are different. Defaults to a single fold defined "
            "by --test-idx / --val-idx (paper does 5-fold CV; pass "
            "--test-folds 1 2 3 4 5 to match)."
        ),
    )
    parser.add_argument("--test-idx", type=int, default=1)
    parser.add_argument("--val-idx", type=int, default=2)
    parser.add_argument(
        "--super-batch-size",
        type=int,
        default=512,
        help=(
            "GRAD super-batch size. Paper's training_main.py default is 512. "
            "L704 notes multi-step accuracy saturates at sbs≥2048; single-step "
            "initially worsens and then stabilises. With batch=16, sbs=512 "
            "gives a 3.1%% selectivity which matches the paper's setup."
        ),
    )
    parser.add_argument("--per-alpha", type=float, default=0.7)
    parser.add_argument("--per-beta", type=float, default=0.7)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--per-refresh-rate",
        type=int,
        default=None,
        help=(
            "If set, refresh PER buffer priorities every N iterations (RSS-2020: 3000)."
        ),
    )
    parser.add_argument(
        "--paper-hparams",
        action="store_true",
        help=(
            "Override sequence_length / horizon / batch_size / learning_rate / "
            "dropout / iterations / per_refresh_rate to match the paper-frozen "
            "RSS-2020 setup (Deep-Model-Identification-Toolbox, "
            "no_priorization_unbalanced.sh and grid_search_per_full_unbalanced.sh): "
            "sequence_length=4, horizon=1, batch=64, lr=0.005, dropout=0.1, "
            "iter=30000, per_refresh=3000."
        ),
    )
    parser.add_argument(
        "--grid-search",
        choices=["none", "per", "grad"],
        default="none",
        help="If set, expand the matching scheme into its full paper grid.",
    )
    parser.add_argument(
        "--max-train-windows",
        type=int,
        default=80_000,
        help=(
            "Cap the number of training windows (random subsample). Paper "
            "trains 5000 iter × batch=16 = 80k samples. Default 80000 "
            "matches that. Set to 0 to disable the cap."
        ),
    )
    parser.add_argument(
        "--per-warmup-iterations",
        type=int,
        default=5000,
        help=(
            "Number of uniform-training iterations to run before switching "
            "to PER. Paper protocol: PER trains on top of a STD-trained "
            "checkpoint (per_grid_search_loaded_NN.sh, JINT.tex L487). "
            "Default 5000 matches uniform's iteration count, so PER's "
            "total compute is 2x uniform/GRAD — same disparity as the "
            "paper. Set to 0 to disable warmup (cold-start PER)."
        ),
    )
    args = parser.parse_args()
    if args.paper_hparams:
        from jint_config import (
            RSS2020_BATCH_SIZE,
            RSS2020_DROPOUT,
            RSS2020_HORIZON,
            RSS2020_ITERATIONS,
            RSS2020_LR,
            RSS2020_PER_REFRESH,
            RSS2020_SEQUENCE_LENGTH,
        )

        args.sequence_length = RSS2020_SEQUENCE_LENGTH
        args.horizon = RSS2020_HORIZON
        args.batch_size = RSS2020_BATCH_SIZE
        args.learning_rate = RSS2020_LR
        args.dropout = RSS2020_DROPOUT
        if args.iterations == parser.get_default("iterations"):
            args.iterations = RSS2020_ITERATIONS
        if args.per_refresh_rate is None:
            args.per_refresh_rate = RSS2020_PER_REFRESH
        if args.per_warmup_iterations == parser.get_default("per_warmup_iterations"):
            args.per_warmup_iterations = RSS2020_ITERATIONS
        logger.info(
            "paper_hparams: sequence_length=%d horizon=%d batch=%d lr=%g "
            "dropout=%g iterations=%d per_refresh=%s warmup=%d",
            args.sequence_length,
            args.horizon,
            args.batch_size,
            args.learning_rate,
            args.dropout,
            args.iterations,
            args.per_refresh_rate,
            args.per_warmup_iterations,
        )
    args.max_train_windows = args.max_train_windows or None

    _setup_logging()
    workdir = Path(tempfile.mkdtemp(prefix="jint_repro_"))
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error("Data dir not found: %s", data_dir)
        return 1
    cmp_path = OUTPUT_DIR / "comparison.json"
    rep_path = OUTPUT_DIR / "REPORT.md"

    existing = _load_existing(cmp_path)
    done_ids = {_combo_id(e) for e in existing}
    logger.info("Loaded %d existing runs (%d unique IDs)", len(existing), len(done_ids))
    logger.info("Workdir: %s", workdir)

    combos = _build_combos(args)
    pending = [
        c
        for c in combos
        if _combo_id(
            {
                "scheme": c["scheme"],
                "seed": c["seed"],
                "params": {
                    "super_batch_size": c["super_batch_size"]
                    if c["scheme"] == "grad"
                    else None,
                    "per_alpha": c["per_alpha"] if c["scheme"] == "per" else None,
                    "per_beta": c["per_beta"] if c["scheme"] == "per" else None,
                    "per_warmup_iterations": args.per_warmup_iterations
                    if c["scheme"] == "per"
                    else None,
                },
                "fold": {
                    "test_idx": c["test_idx"],
                    "val_idx": c["val_idx"],
                    "n_folds": args.n_folds,
                },
            }
        )
        not in done_ids
    ]
    logger.info(
        "Combos: total=%d  pending=%d  done=%d",
        len(combos),
        len(pending),
        len(combos) - len(pending),
    )

    results = list(existing)
    try:
        for i, c in enumerate(pending, 1):
            logger.info("=" * 70)
            logger.info(
                "[%d/%d] scheme=%s seed=%d sbs=%s α=%s β=%s fold=%d/%d (val=%d)",
                i,
                len(pending),
                c["scheme"],
                c["seed"],
                c["super_batch_size"] if c["scheme"] == "grad" else "—",
                c["per_alpha"] if c["scheme"] == "per" else "—",
                c["per_beta"] if c["scheme"] == "per" else "—",
                c["test_idx"],
                args.n_folds,
                c["val_idx"],
            )
            logger.info("=" * 70)
            entry = _train_one(
                scheme=c["scheme"],
                seed=c["seed"],
                # One checkpoint tree per run: runs that differ only by fold
                # or by grid-search hyperparameters must never share one.
                workdir=workdir / f"run{i:04d}",
                data_dir=data_dir,
                iterations=args.iterations,
                sequence_length=args.sequence_length,
                horizon=args.horizon,
                batch_size=args.batch_size,
                n_folds=args.n_folds,
                test_idx=c["test_idx"],
                val_idx=c["val_idx"],
                super_batch_size=c["super_batch_size"],
                per_alpha=c["per_alpha"],
                per_beta=c["per_beta"],
                state_indices=tuple(args.state_indices),
                file_glob=args.file_glob,
                max_train_windows=args.max_train_windows,
                per_warmup_iterations=args.per_warmup_iterations,
                learning_rate=args.learning_rate,
                dropout=args.dropout,
                per_refresh_rate=args.per_refresh_rate,
            )
            results.append(entry)
            cmp_path.write_text(json.dumps(results, indent=2))
            _write_report(results, rep_path)
            logger.info(
                "→ ss_RMSE=%.4f  ms_RMSE=%.4f  (train %.1fs)",
                entry["single_step_rmse_aggregate"],
                entry["multi_step_rmse_aggregate"],
                entry["train_seconds"],
            )
    finally:
        if results:
            cmp_path.write_text(json.dumps(results, indent=2))
            _write_report(results, rep_path)
            logger.info("Wrote %s and %s", cmp_path, rep_path)
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
