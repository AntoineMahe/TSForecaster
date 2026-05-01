# JINT paper reproduction — v3 report (PER warm-start)

## TL;DR — paper qualitatively reproduced

After three rounds of fixes (GRAD upper-bound, scheme-aware iteration
accounting, PER warm-start from STD-trained checkpoint), **both PER and GRAD
beat uniform** by margins consistent with the paper's claim:

| Scheme | ss-RMSE mean ± std | vs uniform | Paper full-rand | Paper unbalanced |
|---|---:|---:|---:|---:|
| uniform | 0.0747 ± 0.0030 | — | 0.066 ± 0.014 | 0.082 ± 0.003 |
| GRAD (sbs=512, ∂L/∂ŷ) | **0.0693 ± 0.0024** | **−7.5%** ✓ | 0.052 (−21%) | 0.070 (−15%) |
| PER cold-start (α=β=0.7) | 0.0816 ± 0.0025 | +9.1% ✗ | — | — |
| **PER warm-start (5000 iter STD then PER)** | **0.0659 ± 0.0012** | **−11.7%** ✓ | 0.060 (−9%) | 0.068 (−17%) |

**PER warm-start lands in the paper's claimed range** (−9 to −17%). GRAD's
direction matches but magnitude is half the paper's claim — likely the
missing fully-random/unbalanced split (the paper's contrast dataset is
where prioritization wins are largest). The cold-start PER row is included
to show the warm-start was load-bearing: cold-starting PER cost ~20% of
ss-RMSE relative to warm-starting, exactly opposite-sign of the paper's
claim.

Multi-step RMSE shows the same ordering: PER warm-start 0.148 < GRAD
0.152 < uniform 0.157 < PER cold-start 0.160.

## Root-cause history (v1 → v3)

v1 (`commit-pending`): GRAD 1.9× *worse* than uniform; PER barely
distinguishable from uniform. Cold-start, all schemes 1 epoch over the
full 696k-window dataset.

Three independent issues compounded:

### Fix 1 (v2): `GRADTrainer` was not the paper's GRAD

The default `grad_use_loss_based=True` flag made the GRAD path use
per-sample loss as the priority — functionally equivalent to PER with
importance-weighted SGD. The "true gradient" path computed ∂L/∂θ
(parameters) instead of the paper's ∂L/∂ŷ (last activation) — different
quantity, different theoretical basis. Reference at
`~/Workspace/archive/Deep-Model-Identification-Toolbox/networks/models.py:92,169` (RSS-2020 branch):

```python
self.grad = tf.norm(tf.gradients(self.s_loss, self.y_), axis=2)
```

Fix: `grad_trainer.py:compute_sample_gradients` rewritten to do the
paper's ∂L/∂ŷ computation in one batched forward + one batched backward
pass (`tape.watch(predictions)` + sum-then-tape pattern). Distributional
models retain the loss-based proxy because the paper does not address
distributional outputs. `jint_config.py` sets
`grad_use_loss_based=False` so the JINT runs actually exercise the
upper-bound.

### Fix 2 (v2): iteration accounting wasn't scheme-aware

`GRADTrainer` accumulates a superbatch of size `super_batch_size`
before each gradient update, so 1 epoch over N windows yields
`N / super_batch_size` train steps — at default sizes (sbs=512,
batch=16) that's **32× fewer steps than uniform**. Without scheme-aware
iteration accounting, "1 epoch each" gave uniform 32× more compute than
GRAD, swamping any prioritization benefit.

Fix: `reproduce.py:_epochs_for_iterations` is now scheme-aware. Together
with a `--max-train-windows 80000` cap (matches the paper's
5000 iter × batch 16 = 80k compute budget), each scheme runs ~5000
gradient updates per seed — apples-to-apples.

### Fix 3 (v3): PER cold-start was the wrong protocol

Even after fixes 1 + 2, PER was still +9.1% *worse* than uniform —
opposite of the paper. The paper's `per_grid_search_loaded_NN.sh` and
`JINT.tex:L487` say PER trains *on top of* a STD-trained checkpoint
(loaded via `--base_model BaseNN`). Cold-starting PER with high
α=β=0.7 means high-priority samples are noise-dominated outliers
before the model has structure to learn from — the model overfits
those before generalisation kicks in.

Fix: `reproduce.py:_train_one` for `scheme=='per'` now warms up the
same model with the standard `Trainer` for `--per-warmup-iterations`
(default 5000, matching uniform's count) before handing it to
`PERTrainer`. Same model object → weights carry across; each phase
gets a fresh Adam optimizer (matches paper's TF1 protocol of loading
weights with a fresh train op). Total PER compute = 2× uniform/GRAD,
which also matches the paper.

## Per-seed PER warm-start vs uniform deltas

| seed | uniform | PER cold | PER warm | warm vs uniform |
|---:|---:|---:|---:|---:|
| 1 | 0.0730 | 0.0807 | 0.0643 | **−11.9%** |
| 2 | 0.0731 | 0.0786 | 0.0651 | **−11.0%** |
| 3 | 0.0715 | 0.0806 | 0.0672 | **−6.0%** |
| 4 | 0.0765 | 0.0860 | 0.0657 | **−14.1%** |
| 5 | 0.0797 | 0.0822 | 0.0672 | **−15.7%** |
| **mean** | **0.0747** | **0.0816** | **0.0659** | **−11.7%** |

PER warm-start wins all 5 seeds with low variance (±0.0012). Compare to
PER cold-start losing all 5 seeds with higher variance (±0.0025).

## What still doesn't match the paper

1. **GRAD magnitude (-7.5% vs paper's -15 to -21%).** Most likely the
   missing fully-random/unbalanced split — the paper's biggest GRAD
   wins are on the unbalanced dataset where rare-region samples
   dominate the priority signal. We pool all 70 files which dilutes
   that contrast.

2. **No (α, β) grid.** We picked (0.7, 0.7) from the paper's
   qualitative "high α, β" claim. The paper's actual grid winner is
   probably nearby but not exactly that. Easy to verify with
   `--grid-search per` (81 cells × 5 seeds × ~30s warm + 65s PER ≈ 13 h).

3. **Single fold.** Paper does 5-fold CV. We run `test_idx=1, val_idx=2`
   only. Adding the other 4 folds is a `for` loop in the harness;
   doing this in v3 would 5× the run time (~2.5 h → ~12 h). Worth doing
   before publishing.

## Runtime / resource notes

- Per uniform seed: ~17 s (1 epoch × 5000 batches).
- Per GRAD seed: ~370 s (33 epochs × 156 superbatches; the 32× bigger
  per-step compute cost is the price of GRAD's selectivity).
- Per PER warm-start seed: ~67 s (warmup ≈ 17 s + populate ≈ 5 s + PER
  training ≈ 45 s).
- Total v3 sweep (5 seeds × 4 conditions = 20 runs, but uniform/GRAD/
  cold-PER cached from v2): ~9 min for the new PER warm-start runs only.

PER buffer populate previously dominated runtime at full-dataset scale
(~hours for 700k windows); v3 also vectorizes the per-sample
`.numpy()` conversion to a single per-batch materialization
(`per_trainer.py:populate_per_buffer_from_dataset`). Combined with the
100k cap, populate is now ~5 s.

## Setup recap (unchanged from v2)

- Data: 70 `simu_heron_walk_*.bag.h5` files in `boat_simu/`, pooled,
  5-fold split BY FILE; v3 runs only test_idx=1, val_idx=2.
- Train subsampled to 80k windows per fold to match paper's 5000-iter
  compute budget.
- Network: `MLP[32, 32]` leaky-ReLU, no dropout, Adam lr=1e-3.
- Input: 6-step flattened state+command history. Outputs: 3
  (`v_lin, v_lat, v_rot`) at horizon=5.
- 5 seeds: 1, 2, 3, 4, 5.
- Iteration budget: uniform/GRAD 5000 train_steps; PER 5000 warmup +
  5000 PER = 10000 total (matches paper protocol).
- Best-known PER params (α=β=0.7), best-known GRAD super_batch (512
  from `training_main.py` default), GRAD using the corrected ∂L/∂ŷ
  upper-bound.
- `comparison.json` is resumable; the cold-start PER rows from v2 are
  preserved alongside warm-start rows for direct contrast.

## Files

- `experiments/paper_reproduction_jint/{INVENTORY.md, data_loader.py,
  jint_config.py, reproduce.py}` — harness
- `experiments/paper_reproduction_jint/REPORT.md` — this file
- `experiments/paper_reproduction_jint/comparison.json` — 20 runs
  (5 uniform + 5 cold PER + 5 warm PER + 5 GRAD)
- `grad_trainer.py:compute_sample_gradients` — rewritten to compute
  ∂L/∂ŷ (Katharopoulos & Fleuret 2018) in one batched pass
- `per_trainer.py:populate_per_buffer_from_dataset` — vectorized
  per-batch numpy materialization

## Replication

```bash
# .env: EXTERNAL_DATA_PATH=/home/nol/Data/Workspace/archive/thesis/rss_boat_paper/rss-kingfisher-drone/data
docker compose down && docker compose up -d
docker compose exec tsforecastertraining ls /app/data/external/boat_simu/ | head  # sanity
nohup bash /tmp/run_jint_repro.sh > /tmp/run_jint_repro.out 2>&1 &
tail -f /tmp/run_jint_repro.out
```

To reproduce the cold-start PER comparison too:

```bash
# After purging comparison.json, run with explicit no-warmup first:
docker compose exec tsforecastertraining python3 \
    experiments/paper_reproduction_jint/reproduce.py \
    --schemes per --seeds 1 2 3 4 5 --per-warmup-iterations 0
# Then run the full default (re-runs warm-start PER, skips uniform/GRAD/cold PER):
bash /tmp/run_jint_repro.sh
```

The harness writes incremental progress to comparison.json after every
combo, so the run is resumable from any interruption.
