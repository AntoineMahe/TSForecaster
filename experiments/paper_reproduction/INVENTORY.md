# RSS Boat Paper Reproduction — Inventory

This is the kickoff for **Step 5** of the publication roadmap: reproducing
the headline result of the RSS-Kingfisher boat paper using the modern
TSForecaster framework. Done well, this is the strongest scientific
validity argument we can put behind the framework before publishing.

## What we found

### Recovered data

Located on disk under
`/home/nol/Data/Workspace/archive/thesis/rss_boat_paper/rss-kingfisher-drone/data/datasets/boat/`.
The empty placeholder at
`/home/nol/Data/bibliothèque/These_Home/Workspace/rss_boat_paper/` is
**not** the live data — it is a stub left from an earlier directory
move. All real artefacts live in the `Workspace/archive/thesis/` tree.

Key files:

| File | Size | Use in paper |
|---|---|---|
| `boat/170217/final_data.h5` | 948 MB | **Train** set |
| `boat/170223/final_data.h5` | 707 MB | **Test** set |
| Other dates (170303, 170313, 170320, 170327, …) | 0.5–1 GB each | Unused in the headline experiment, available for k-fold extensions |
| `datasets_401/…` | similar | Earlier (smaller) iteration, ignore |

Each file stores trajectories as a 2D array of shape
`(num_trajectories, 1125)` where `1125 = 125 timesteps × 9 features`.
Estimated counts: ~220 k training trajectories (~307 h at 25 Hz),
~165 k test trajectories (~229 h).

The 9 raw features per timestep are:

```
[time, vx, vy, v_lin, v_rot, wide_space, cmd.linear.x, cmd.angular.z, rc]
```

The paper extracts indices `[3, 4, 6, 7]` →
`[v_lin, v_rot, cmd.linear.x, cmd.angular.z]` and predicts `v_lin, v_rot`.

`data_sources.py:RSSBoatDataSource` is already wired for this exact
layout — `FEATURE_INDICES = [3, 4, 6, 7]`, `OUTPUT_INDICES = [0, 1]`,
`UNIT_SIZE = 9`, `history_length = 125`.

### Recovered training scripts

The paper's exact training scripts live under
`rss-kingfisher-drone/ws/tensorflow/boat/`. The relevant ones for the
headline result:

- `uniform_nn_5s.py` — the **uniform-sampling MLP** (our reference reproduction target)
- `prioritized_replay_tensorflow_boat_nn_5s.py` — the **PER** variant
- `grad_prioritized_nn_5s.py` — the **GRAD** variant (gradient-upper-bound importance sampling)
- `boat_training.sh` — orchestration: train uniform → train GRAD → train PER initialized from uniform

These are TF1.x (`tf.placeholder`, `tf.layers.dense`, `sess.run`),
so they cannot run on the current TF 2.x stack — but they are the
canonical specification of the experiment.

## Original experimental setup

Distilled from `uniform_nn_5s.py`:

| Setting | Value |
|---|---|
| Sampling rate | 25 Hz (40 ms) |
| Input window | **N = 12 timesteps** of `[v_lin, v_rot, cmd_lin, cmd_ang]` (48-dim flat) |
| Forecast horizon | **5 timesteps** (200 ms ahead) |
| Predicted features | `[v_lin, v_rot]` (2-dim) |
| Architecture | MLP `[32, 32]` with ReLU, output Dense(2) |
| Multi-step strategy | **Manual autoregressive unrolling** with shared weights — predicted velocity is concatenated with the *known future* `[cmd_lin, cmd_ang]` and the input window is shifted by one step (paper assumes the controller commands are observable at prediction time) |
| Loss | Sum of MSE across all 5 horizon steps (equal weights) |
| Optimizer | Adam, lr = 1e-3 |
| Batch size | 32 |
| Iterations | 10 000 |
| Dropout | `keep_prob = 0.75` during train (0.25 dropout) |
| Selection criterion | `(acc_step1 ** 1.3) × loss_total` minimized on a held-out test mini-batch every 100 iters |

Three training schemes evaluated in the paper:

1. **Uniform** — random batches, baseline
2. **PER** — prioritized experience replay, `α = 0.2, β = 0.2`, init from uniform NN, 5000 extra iters
3. **GRAD** — gradient-upper-bound importance sampling, 10 000 iters from scratch

## Data pipeline (v1, post-fix)

The framework's standard `TimeSeriesDataPipeline` flattens all
trajectories into a single continuous timeline before windowing. For
the RSS boat data that is wrong on two counts: (a) it stitches
independent 125-step trajectories end-to-end, creating
physically-meaningless windows that span trajectory boundaries; (b) it
splits by row instead of by trajectory, so the same trajectory leaks
into multiple splits. An initial run on this layout was killed mid-
training once the issue was caught.

`experiments/paper_reproduction/data_loader.py` bypasses the standard
pipeline for this experiment. It splits trajectories 70 / 15 / 15 with
no boundary leakage, normalizes using train-trajectory statistics
only, and builds windows that stay inside each trajectory.

By default we cap at **2000 trajectories** (`--max-trajectories 2000`).
The full 110 k trajectories yield ~12 M training windows, three orders
of magnitude more than the paper's compute budget (~320 k samples
seen). Use `--max-trajectories 0` to disable the cap and do a full
sweep.

We currently split *within* the 170217 session (intra-session). The
paper used 170217 for train and 170223 for test (inter-session). For
v1 we accept the intra-session split as a documented difference; a
cleaner inter-session reproduction is on the v2 backlog.

## Framework gap analysis

| Paper component | TSForecaster equivalent | Status |
|---|---|---|
| Data: HDF5 (samples, 125, 9), extract [3,4,6,7] | `RSSBoatDataSource` | ✅ Wired up, untested at scale |
| Sliding-window loader | `data_pipeline.py:create_windows` | ✅ Drop-in |
| 12 × 4 → 5 × 2 prediction | `sequence_length=12, forecast_horizon=5, target_columns=['v_lin','v_rot']` | ✅ |
| MLP [32, 32] + dropout 0.25 | `models/mlp.py` with `hidden_units=[32,32], dropout=0.25` | ✅ |
| Manual autoregressive multi-step with cmd injection | **Gap** — current MLP predicts H steps single-shot, no cmd-future injection | 🟡 Acceptable approximation for first cut; full reproduction needs a custom AR head (out of scope for v1) |
| Sum-MSE loss across horizon steps | Default trainer loss is mean MSE; can be matched via uniform `horizon_weights` (same numeric result up to constant scale) | ✅ |
| Uniform sampling | Default | ✅ |
| PER training scheme | `training/per.py` (PERTrainer) | ✅ Already implemented; α/β configurable |
| GRAD training scheme | `grad_trainer.py` (GRADTrainer) | ✅ Already implemented |
| Selection on `(acc_step1)^1.3 × loss_total` | **Gap** — current trainer uses min val_loss for best-checkpoint | 🟡 We'll select on val_loss and report acc_step1 separately |

The single non-trivial gap is the **manual AR unrolling with future-command
injection**. We document this clearly in the report and mark it as a
known difference. A v2 reproduction with a custom AR-head MLP is on the
post-publication backlog.

## Success criteria (v1 reproduction)

The paper's headline metric is **MSE of v_lin, v_rot at horizon = 1
step** (the "step-1 accuracy" referenced as `acc` in the script). We
target:

1. **Reproduce within 25 %**: a TSForecaster MLP+uniform run on the same
   data gets a step-1 MSE within 25 % of the paper's reported value
   (paper: `~0.014` on linear vel, `~0.025` on angular vel — figures from
   the saved model output if recoverable; otherwise reproduce-from-scratch
   as the new baseline).
2. **Recover the GRAD vs uniform ordering**: GRAD-trained MLP should
   beat uniform on at least one of the two predicted velocities by a
   statistically meaningful margin (paper claim).
3. **Recover the PER vs uniform ordering**: same, for PER.

Success = points 2 + 3 hold. Point 1 is informational — exact numerical
match is not realistic given the AR-head difference.

## Reproduction harness layout

```
experiments/paper_reproduction/
├── INVENTORY.md           # this file
├── config_uniform_mlp.py  # build a Config matching the paper's uniform setup
├── reproduce.py           # run uniform / per / grad / compare
└── REPORT.md              # filled in after the runs (separate commit)
```

## Open prerequisites for the run

1. Set `EXTERNAL_DATA_PATH` in `.env` to
   `/home/nol/Data/Workspace/archive/thesis/rss_boat_paper/rss-kingfisher-drone/data/datasets/boat`
   so the boat datasets land at `/app/data/external/` inside the
   container.
2. Restart the container so the new mount takes effect:
   `docker compose down && docker compose up -d`.
3. Run the harness: `bash /tmp/run_paper_repro.sh`.

Step 5 in TODO.md is updated to reference this inventory.
