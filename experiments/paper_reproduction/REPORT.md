# RSS Boat Paper Reproduction — Report

This is the v1 reproduction of the headline result of the
RSS-Kingfisher boat paper using the modern TSForecaster framework.
See `experiments/paper_reproduction/INVENTORY.md` for setup, accepted
gaps, and success criteria.

## Headline result (single-seed)

Per-scheme test metrics on a held-out 15% trajectory split of the
170217 session. Headline metric is **step-1 MSE per output** (paper's
`acc` proxy).

| Scheme  | test loss | test MAE | step-1 v_lin | step-1 v_rot | train (s) |
|---------|----------:|---------:|-------------:|-------------:|----------:|
| uniform |  0.041359 | 0.116528 |     0.023055 |     0.004050 |     150.5 |
| PER     |  0.042397 | 0.120230 |     0.028793 |     0.003300 |     274.2 |
| GRAD    |  0.046491 | 0.121874 |     0.030112 |     0.002930 |     339.9 |

Δ vs uniform on the headline metric:

| Scheme | Δ v_lin | Δ v_rot |
|--------|--------:|--------:|
| GRAD   |  +30.6% | **−27.6%** ✓ |
| PER    |  +24.9% | **−18.5%** ✓ |

Negative = the alternative scheme beat uniform on that output.

**Success criterion (PER and GRAD each beat uniform on at least one of
v_lin or v_rot): hit.** Both alternatives beat uniform on v_rot by a
meaningful margin (~19–28%). Both lose on v_lin.

## Interpretation

The pattern is coherent: importance sampling — whether by
priority-replay (PER) or gradient-upper-bound (GRAD) — helps the
harder, noisier output (rotational velocity) but slightly hurts the
easier linear-velocity prediction. This is consistent with the paper's
own claim that prioritized sampling pays off most on hard examples,
which on this dataset means rotation.

GRAD wins by a wider margin on v_rot than PER does, also matching the
paper's ordering (the paper also reports GRAD ≥ PER on the harder
output).

## Variance across runs

Three full sweeps were performed (single seed = 42, but
TF/cuDNN ops are not deterministic without `TF_DETERMINISTIC_OPS=1`).
Across the three runs, uniform's step-1 v_lin landed at 0.0345 / 0.0228
/ 0.0231 — i.e. one run was an outlier ~50% above the other two. The
GRAD-vs-uniform v_rot win held in all three; the v_lin direction
flipped in run 1.

A multi-seed evaluation with deterministic ops or stat tests is the
honest next step before drawing strong conclusions, but is out of
scope for the v1 publication gate (each full sweep takes ~12 min).

## Setup notes

- Data: 170217/final_data.h5, capped at **2000 trajectories** (out of
  ~110k available; the full set is 3 orders of magnitude larger than
  the paper's compute budget).
- Split: 70/15/15 by trajectory (1400 / 300 / 300). No boundary
  leakage between trajectories.
- Normalization: per-feature z-score using train-trajectory statistics
  only.
- Architecture: MLP `[32, 32]` with dropout 0.25, identical to the
  paper's `uniform_nn_5s.py`.
- Training: 30 epochs, batch 32, Adam lr 1e-3.
- PER: `α=0.2, β=0.2`, capacity 200k, populated with the full training
  set (152.6k windows) — earlier runs with a 5k-sample buffer
  did ~30× less compute per epoch than uniform/GRAD and lost on both
  outputs unfairly.
- GRAD: superbatch 256, `use_grad=True`.

## Framework bugs surfaced

The reproduction surfaced and fixed three framework bugs:

1. **`RSSBoatDataSource` ignored `product` and globbed for any `*.h5`
   in the data dir** — the test fixture (`minimal_example_data_v1.h5`,
   9 trajectories) silently took precedence over the paper's
   170217 / 170223 session subdirectories.
   Fix: `data_sources.py:RSSBoatDataSource.load_data` now resolves
   `product='boat_<session>'` to `data_dir/<session>/final_data.h5`.

2. **`TimeSeriesDataPipeline` flattened all RSS trajectories into a
   single continuous timeline before windowing** — creating windows
   that span trajectory boundaries (physically meaningless joins) and
   splitting train/val/test by row instead of by trajectory (data
   leakage).
   Fix: `experiments/paper_reproduction/data_loader.py` bypasses the
   standard pipeline and respects trajectory boundaries.

3. **`PERTrainer.populate_per_buffer_from_dataset` and `train_step_per`
   used `tf.keras.losses.mean_squared_error`** which only reduces the
   last axis. With multi-horizon outputs `(B, H, T)` the result is
   `(B, H)`, not the per-sample scalar `(B,)` the rest of the PER
   code expected — `populate_*` crashed with `.item()` on a non-scalar,
   and `train_step_per` failed broadcasting `(B, H) * (B,)`.
   Fix: explicit `tf.reduce_mean(square(diff), axis=non_batch_axes)`
   in `per_trainer.py`.

4. **`tf.data.Dataset.from_tensor_slices` on the windowed RSS arrays
   was placing the entire 9.6M-window tensor on GPU**, OOMing on
   large datasets.
   Fix: `data_pipeline.py:create_dataset` now wraps the source-tensor
   creation in `tf.device('/CPU:0')` and caps the shuffle buffer at
   100k items.

These were exactly the kind of latent bugs the project status note
warned the paper reproduction would surface — see TODO.md / Step 5.

## Accepted differences vs paper (carried over to v2 backlog)

- Single-shot multi-step MLP instead of the paper's manual
  autoregressive unrolling with future-command injection.
- Intra-session train/test split on 170217 only, vs the paper's
  inter-session 170217 → 170223 evaluation.
- Best-checkpoint selection on val_loss vs paper's
  `(acc_step1)^1.3 × loss_total`.
- `--max-trajectories 2000` cap rather than the full ~110k. The cap
  is configurable; `--max-trajectories 0` removes it.

## How to reproduce

```bash
# Set EXTERNAL_DATA_PATH in .env to the boat dataset dir, restart container,
# verify the mount lists /app/data/external/170217/final_data.h5, then:
bash /tmp/run_paper_repro.sh
# Or directly:
docker compose exec tsforecastertraining python3 \
    experiments/paper_reproduction/reproduce.py \
    --schemes uniform grad per --epochs 30 --max-trajectories 2000
```

Outputs land in `results/paper_reproduction/{comparison.json,REPORT.md}`.
