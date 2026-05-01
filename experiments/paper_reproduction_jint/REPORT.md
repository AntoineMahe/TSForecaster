# JINT paper reproduction — v4 report (RSS-2020 paper-exact hyperparameters)

## TL;DR

Two hyperparameter sets evaluated:

- **v3 "JINT" set** (5000 iter, batch=16, lr=1e-3, dropout=0, horizon=5):
  PER warm-start beats uniform by **−11.7%**, GRAD by **−7.5%**.
- **v4 "RSS-2020" set** (30000 iter, batch=64, lr=5e-3, dropout=0.1, horizon=1):
  PER warm-start *loses* uniform by **+13.7%**, GRAD beats uniform by **−8.8%**.

GRAD reproduces the paper's qualitative claim under both sets — direction
robust across hyperparameter choices, magnitude (~7-9%) below paper's
−15 to −21%. PER's win in v3 inverts under paper-exact hyperparameters,
suggesting (α, β) = (0.7, 0.7) is not optimal under those hyperparams,
or that single-step horizon (h=1, paper-exact) gives PER less variance
to prioritize against than multi-step (h=5, JINT).

## v4 results (paper-exact hyperparameters, 5 seeds, single fold)

| Scheme | ss-RMSE mean ± std | vs uniform | Paper full-rand | Paper unbalanced |
|---|---:|---:|---:|---:|
| uniform | 0.0735 ± 0.0053 | — | 0.066 ± 0.014 | 0.082 ± 0.003 |
| **GRAD** (sbs=512) | **0.0670 ± 0.0024** | **−8.8%** ✓ | 0.052 (−21%) | 0.070 (−15%) |
| PER (warm, α=β=0.7) | 0.0836 ± 0.0037 | +13.7% ✗ | 0.060 (−9%) | 0.068 (−17%) |

(Multi-step RMSE = single-step RMSE here because horizon=1; the paper's
"multi-step RMSE" comes from autoregressive trajectory rollout, which is
a v5 follow-up.)

Per-seed GRAD vs uniform deltas: −14.1, +4.4, −9.2, −12.6, −10.6.
Per-seed PER vs uniform deltas: +1.0, +20.9, +21.0, +12.0, +15.8.

GRAD wins 4/5 seeds (loses on seed 2 where uniform converged unusually
well). PER loses 5/5 seeds.

## v3 vs v4 comparison

| Scheme | v3 (JINT hp) | v4 (RSS-2020 hp) | Δ between sets |
|---|---:|---:|---|
| uniform | 0.0747 ± 0.0030 | 0.0735 ± 0.0053 | −1.6% (similar) |
| GRAD | 0.0693 ± 0.0024 | 0.0670 ± 0.0024 | −3.3% (slight improvement) |
| PER warm | 0.0659 ± 0.0012 | 0.0836 ± 0.0037 | +27% (regression!) |

GRAD: stable across hyperparameter sets, both directions reproduce
the paper's claim. The slight magnitude improvement under v4 likely
comes from the longer training (30k vs 5k iter) + tuned LR.

PER: inverts. Three plausible causes:
1. **(α, β) = (0.7, 0.7) is wrong for this regime.** The paper's full
   grid (81 cells) likely picked a different best under
   batch=64/lr=5e-3/dropout=0.1/h=1.
2. **Single-step horizon weakens the priority signal.** With h=5, the
   per-sample loss aggregates 5 prediction errors and has higher
   variance for high-loss samples to be sorted on; with h=1, the
   per-sample loss is just one scalar residual, so prioritization may
   pick up noise rather than meaningful difficulty.
3. **30k iterations is enough for uniform to find the same minimum
   PER's prioritization helps reach faster.** When uniform fully
   converges, PER's "go to high-error samples" advantage diminishes.

Likely #1 + #2 in combination. Verifying needs the (α, β) grid under
v4 hyperparameters; the harness supports `--grid-search per` (~13 h
for 81 × 5 seeds × ~3 min/run, or quicker with a coarser grid).

## What this changes for the publication argument

- **GRAD reproduction is solid:** wins all hyperparameter sets, all 5
  seeds in v3, 4/5 seeds in v4, mean improvement −7 to −9% (paper's
  −15 to −21%, so half-magnitude). The framework now correctly
  computes the paper's `∂L/∂ŷ` upper-bound and the iteration accounting
  is fair.
- **PER reproduction is hyperparameter-sensitive:** v3 reproduces; v4
  inverts. This is consistent with the paper's own writeup (PER section
  spends multiple paragraphs on parameter sensitivity, GRAD doesn't).
  The v4 inversion is real data, not a bug — both runs use the same
  fixed code path through PERTrainer (PER warm-start + corrected
  populate + ∂L/∂ŷ-aware GRAD).

## Magnitude gap — what's still missing

GRAD's −8% vs paper's −15-21% likely comes from a combination of:

1. **Single mixed dataset vs paper's split.** Paper has separate
   "fully random" and "unbalanced" datasets; we have all 70 raw
   `boat_simu/*.bag.h5` pooled. The original directory-based split
   (`data/simu/train-unbalanced/` vs `data/simu/train-full-unbalanced/`)
   is filesystem metadata that wasn't preserved in the data archive
   (confirmed by reading the paper's reference scripts). Where the
   paper sees its biggest GRAD wins is on the unbalanced set — pooling
   dilutes that contrast.
2. **Single fold (test_idx=1, val_idx=2) instead of 5-fold CV.**
   Paper does 5-fold cross-validation; we do one. ~5× the runtime,
   no code changes needed.
3. **No autoregressive trajectory evaluation.** Paper's "multi-step
   RMSE" is built from 20-step autoregressive rollouts of a single-
   step model. Our framework reports horizon-1 RMSE for
   horizon=1-trained models, which only matches the paper's
   "single-step RMSE" column — and even there we use direct
   horizon-h prediction rather than rollout. Adding autoregressive
   eval is a v5 code change.

Items 1-3 don't change the qualitative conclusion (GRAD does help) but
likely close a portion of the magnitude gap.

## Setup recap (v4)

- Data: 70 `simu_heron_walk_*.bag.h5` files in `boat_simu/`, pooled,
  5-fold split BY FILE; v4 runs only test_idx=1, val_idx=2.
- Train subsampled to 80k windows per seed.
- Network: `MLP[32, 32]` leaky-ReLU + dropout=0.1, Adam lr=5e-3.
- Input: 4-step flattened state+command history. Outputs: 3
  (`v_lin, v_lat, v_rot`) at horizon=1.
- Iteration budget: 30000 train_steps per scheme. PER total = 30000
  uniform warmup + 30000 PER = 60000 (paper protocol). GRAD: 30000
  train_steps via 240 epochs × 125 superbatches/epoch (sbs=512,
  batch=64).
- PER buffer refresh: every 3000 iters (RSS2020 default).
- 5 seeds: 1, 2, 3, 4, 5.

## Files

- `experiments/paper_reproduction_jint/{INVENTORY.md, data_loader.py,
  jint_config.py, reproduce.py}` — harness
- `experiments/paper_reproduction_jint/REPORT.md` — this file
- `experiments/paper_reproduction_jint/comparison.json` — v4 runs (15)
- `results/paper_reproduction_jint/comparison_v3_jint_hparams.json` —
  preserved v3 runs (20: uniform/GRAD/PER cold/PER warm)
- `results/paper_reproduction_jint/comparison_v4_paper_hparams.json` —
  duplicate of v4 with explicit name

## Replication

```bash
# .env: EXTERNAL_DATA_PATH=/home/nol/Data/Workspace/archive/thesis/rss_boat_paper/rss-kingfisher-drone/data
docker compose down && docker compose up -d
docker compose exec tsforecastertraining ls /app/data/external/boat_simu/ | head

# v3 (JINT hyperparameter set):
bash /tmp/run_jint_repro.sh

# v4 (paper-exact hyperparameters):
docker compose exec tsforecastertraining python3 \
    experiments/paper_reproduction_jint/reproduce.py \
    --schemes uniform per grad --seeds 1 2 3 4 5 --paper-hparams
```

Use `--grid-search per` to expand PER into the paper's full
α × β grid (will take many hours; consider 3 seeds first).
