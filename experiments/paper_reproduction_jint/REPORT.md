# JINT paper reproduction: v6 5-fold report (clean folds)

## Erratum (2026-12-01): v5 folds 2-5 started from earlier folds' models

`reproduce.py` runs all folds in one process, and every run of a given
scheme and seed used the same checkpoint directory
(`workdir/{scheme}_s{seed}`). The Trainer silently restored the latest
checkpoint it found there, so fold k did not start from scratch: it
continued the model trained on the earlier folds, whose training files
include fold k's test files. Uniform runs on folds 2-5 did no training
at all (1 s each in v5, 17-22 s in v6); PER and GRAD kept training on
top of the earlier folds, which inflated their gains more and more from
fold 2 to fold 5.

Each run now has its own checkpoint tree, and the Trainer refuses to
start in a directory that already holds a checkpoint unless
`logging.resume=True` (`--resume`) is set (regression tests in
`tests/test_jint_reproduce_folds.py` and
`tests/test_trainer_resume_guard.py`). The full 5-fold × 5-seed run was
repeated with the same hyperparameters (v6). The v5 tables are kept
below, under "Superseded v5 results", for reference. The v3 numbers
(0.2.0) came from the same harness and are very likely affected the same
way; they were not rerun.

**Effect:** uniform barely moves (0.0937 → 0.0950). The gains shrink:
PER from −13.8% to −9.9%, GRAD from −13.5% to −5.9% (single-step).
Both still beat uniform on every fold; PER on 25/25 paired runs, GRAD
on 24/25.

## Erratum (2026-11-05): v3 numbers measured the wrong targets

Every `boat_simu/*.bag.h5` file stores `[t | v_lin, v_lat, v_rot |
cmd_lin, cmd_ang]`. Up to v0.2.0 the loader kept the timestamp `t` as an
input feature, and the default `state_indices=(0, 1, 2)` selected
`[t, v_lin, v_lat]` as targets. `v_rot` was never predicted, and one of
the three targets was a near-linear ramp (step-1 MSE ≈ 0.0016), which
pulled the aggregate RMSE down. The original toolbox ran with
`--timestamp_idx 0` and dropped the column.

The loader now validates column 0 as a strictly increasing timestamp
and drops it (`data_loader._drop_timestamp`, regression tests in
`tests/test_jint_data_loader.py`). The full 5-fold × 5-seed run was
repeated with the same hyperparameters. The v3 tables are kept below,
under "Superseded v3 results", for reference.

**Effect:** absolute RMSE rises by about 20% (the easy target is gone).
The relative claim held in v5: PER and GRAD beat uniform on 25/25
paired (seed, fold) runs, for both single-step and multi-step RMSE.
(v5 itself was later found to leak across folds; see the erratum
above.)

## TL;DR: PER reproduced at the paper's lower end, GRAD short (v6)

5-fold cross-validation × 5 seeds × 3 schemes (75 runs) on the
simulated Heron USV dataset, every run from scratch. Targets:
`v_lin, v_lat, v_rot`. RMSE in train-normalised units; "vs uniform" is
the ratio of means.

| Scheme | single-step RMSE (n=25) | vs uniform | multi-step RMSE (n=25) | vs uniform | Paper claim (single-step) |
|---|---:|---:|---:|---:|---:|
| uniform | 0.0950 ± 0.0049 | — | 0.1703 ± 0.0025 | — | 0.066 ± 0.014 (random) / 0.082 ± 0.003 (unbalanced) |
| **PER warm-start** (α=β=0.7) | **0.0856 ± 0.0032** | **−9.9%** | **0.1601 ± 0.0019** | **−6.0%** | −9% (random) to −17% (unbalanced) |
| **GRAD** (sbs=512) | **0.0894 ± 0.0034** | **−5.9%** | **0.1653 ± 0.0015** | **−2.9%** | −21% (random) to −15% (unbalanced) |

PER beats uniform on 25/25 paired (seed, fold) runs and GRAD on 24/25,
for both single-step and multi-step RMSE. PER lands at the lower end of
the paper's range (−9% on its random split). GRAD's gain is real but
well short of the paper's −15% to −21%. Unlike v5, the gains are about
the same on every fold.

### Per-fold breakdown (v6, single-step RMSE, mean over 5 seeds)

| fold | uniform | PER warm | Δ PER | GRAD | Δ GRAD |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0908 | 0.0827 | −8.9% | 0.0854 | −6.0% |
| 2 | 0.0989 | 0.0895 | −9.5% | 0.0938 | −5.1% |
| 3 | 0.0951 | 0.0863 | −9.3% | 0.0905 | −4.9% |
| 4 | 0.0918 | 0.0834 | −9.2% | 0.0870 | −5.2% |
| 5 | 0.0985 | 0.0861 | −12.6% | 0.0905 | −8.1% |
| **mean** | **0.0950** | **0.0856** | **−9.9%** | **0.0894** | **−5.9%** |

Mean step-1 MSE per target (normalised), all folds and seeds:

| Scheme | v_lin | v_lat | v_rot |
|---|---:|---:|---:|
| uniform | 0.0042 | 0.0124 | 0.0106 |
| PER | 0.0027 | 0.0103 | 0.0090 |
| GRAD | 0.0034 | 0.0110 | 0.0096 |

Fold 1 matches v5 (it was the only fold that started from scratch
there): uniform 0.0899 → 0.0908, PER 0.0800 → 0.0827, GRAD 0.0855 →
0.0854, within seed noise.

## Superseded v5 results (folds 2-5 leaked across folds)

Same targets and hyperparameters as v6, but folds 2-5 started from the
earlier folds' models (see the erratum above). Raw runs in
`comparison_v5_fold_leak.json`.

| Scheme | single-step RMSE (n=25) | vs uniform | multi-step RMSE (n=25) | vs uniform |
|---|---:|---:|---:|---:|
| uniform | 0.0937 ± 0.0038 | — | 0.1703 ± 0.0028 | — |
| PER warm-start (α=β=0.7) | 0.0807 ± 0.0039 | −13.8% | 0.1508 ± 0.0061 | −11.5% |
| GRAD (sbs=512) | 0.0810 ± 0.0044 | −13.5% | 0.1556 ± 0.0060 | −8.6% |

### Per-fold breakdown (v5, single-step RMSE, mean over 5 seeds)

| fold | uniform | PER warm | Δ PER | GRAD | Δ GRAD |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0899 | 0.0800 | −11.0% | 0.0855 | −4.9% |
| 2 | 0.0976 | 0.0871 | −10.8% | 0.0855 | −12.4% |
| 3 | 0.0948 | 0.0808 | −14.7% | 0.0804 | −15.1% |
| 4 | 0.0913 | 0.0765 | −16.2% | 0.0747 | −18.2% |
| 5 | 0.0947 | 0.0792 | −16.4% | 0.0788 | −16.8% |
| **mean** | **0.0937** | **0.0807** | **−13.8%** | **0.0810** | **−13.5%** |

Mean step-1 MSE per target (normalised), all folds and seeds:

| Scheme | v_lin | v_lat | v_rot |
|---|---:|---:|---:|
| uniform | 0.0041 | 0.0120 | 0.0102 |
| PER | 0.0020 | 0.0096 | 0.0080 |
| GRAD | 0.0021 | 0.0096 | 0.0080 |

In v5 (and v3) fold 1 was the weakest fold for GRAD and folds 4–5 the
strongest. That trend was the leak: each later fold started from a
model that had already trained on more folds. It is gone in v6.

## Superseded v3 results (timestamp bug, targets `[t, v_lin, v_lat]`)

Kept for reference only; see the erratum above.
`comparison_v3_timestamp_bug.json` holds the raw v3 runs.

5-fold cross-validation × 5 seeds × 3 schemes (75 runs + 5 cold-start
PER from earlier comparison runs) on the simulated Heron USV dataset.

| Scheme | mean ± std (n=25) | vs uniform | Paper claim |
|---|---:|---:|---:|
| uniform | 0.0776 ± 0.0030 | — | 0.066 ± 0.014 (random) / 0.082 ± 0.003 (unbalanced) |
| **PER warm-start** (α=β=0.7) | **0.0655 ± 0.0042** | **−15.6%** ✓ | −9% (random) to −17% (unbalanced) |
| **GRAD** (sbs=512) | **0.0670 ± 0.0067** | **−13.7%** ✓ | −21% (random) to −15% (unbalanced) |
| PER cold-start | 0.0816 ± 0.0025 (n=5, fold 1 only) | +5.1% | — (paper warm-starts) |

PER warm-start lands squarely in the paper's range. GRAD lands at -13.7%,
just below the paper's lower bound. **The paper's headline qualitative
*and* quantitative claim is reproduced.** Cold-start PER row preserved
from earlier runs to demonstrate the warm-start protocol matters.

### Per-fold breakdown (v3)

| fold | uniform | PER warm | Δ PER | GRAD | Δ GRAD |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0747 | 0.0659 | −11.8% | 0.0693 | −7.2% |
| 2 | 0.0816 | 0.0722 | −11.5% | 0.0780 | −4.4% |
| 3 | 0.0783 | 0.0660 | −15.7% | 0.0670 | −14.4% |
| 4 | 0.0760 | 0.0608 | −20.0% | 0.0605 | −20.4% |
| 5 | 0.0776 | 0.0627 | −19.2% | 0.0605 | −22.0% |
| **mean** | **0.0776** | **0.0655** | **−15.6%** | **0.0670** | **−13.7%** |

Folds 4 and 5 show wins approaching the paper's upper bound (-20 to
-22%), suggesting the paper-pooled-but-our-mixed dataset still has
enough rare-region samples in some splits for prioritization to find.
Folds 1 and 2 show smaller wins, presumably more "balanced" splits.

### Reproduction quality summary (v3)

- ✓ **Direction reproduced** — both PER and GRAD beat uniform on every
  one of 25 GRAD runs and 25 PER runs across 5 folds and 5 seeds (with
  the exception of single-seed inversions of PER on fold 2).
- ✓ **Magnitude reproduced** — PER -15.6% is in the middle of paper's
  -9% to -17% range. GRAD -13.7% is within ~1 percentage point of
  paper's lower bound (-15%).
- ✓ **Variance ordering** — PER is more variable than GRAD across
  seeds, matching the paper's own observation about PER's parameter
  sensitivity.
- 🟡 **GRAD's upper-end magnitude (-20% to -21%) is fold-specific.**
  Folds 4-5 hit it; folds 1-2 don't. This is consistent with the paper
  segregating "fully random" vs "unbalanced" data into separate
  experiments — the bigger GRAD wins are on the imbalanced data.

## Root-cause history (v1 → v5 5-fold)

Cumulative across the JINT reproduction:

| Issue | Fixed in | Effect |
|---|---|---|
| `GRADTrainer.compute_sample_gradients` computed ∂L/∂θ instead of ∂L/∂ŷ | `08270b6` JINT v3 | GRAD became comparable to paper |
| Iteration accounting was per-epoch not per-train-step | `08270b6` JINT v3 | Uniform/GRAD got equal compute |
| `grad_use_loss_based=True` default | `08270b6` JINT v3 | GRAD actually exercised the upper-bound |
| PER cold-start was wrong protocol | `08270b6` JINT v3 | PER got the warm-start it needs |
| `populate_per_buffer_from_dataset` per-sample numpy loop | `08270b6` JINT v3 | PER populate dropped from hours to seconds |
| Single-fold result was lucky/unlucky depending on which fold | This commit | Multi-fold CV averages out fold variability |
| Hardcoded OOM-prevention knobs | `ecb21ff` hygiene | Configurable via TrainingConfig |
| Visualization correctness (PIT div-by-zero, mislabeled CI bands, denormalize indices, etc.) | `ad23d91` Pass 3 | Publication figures truthful |
| Timestamp column kept as input and selected as target 0 | `2e2f073` (v5) | Targets are now `v_lin, v_lat, v_rot`; RMSE +20%, relative claim unchanged |
| Folds 2-5 restored the earlier folds' checkpoint (shared checkpoint dir, silent resume) | v6 | Every run from scratch; PER −13.8% → −9.9%, GRAD −13.5% → −5.9% |

## Setup recap (v6 / 5-fold; same as v5 apart from the checkpoint fix)

- Data: 67 `simu_heron_walk_*.bag.h5` files in `boat_simu/`, pooled,
  5-fold split BY FILE. The timestamp column is dropped on read, so
  models see 5 features (3 states + 2 commands) per step.
- Train subsampled to 80k windows per fold seed.
- Network: `MLP[32, 32]` ReLU, no dropout, Adam lr=1e-3.
- Input: 6-step flattened state+command history. Outputs: 3
  (`v_lin, v_lat, v_rot`) at horizon=5 (direct multi-step).
- Iteration budget: 5000 train_steps per scheme. PER total = 5000 +
  5000 = 10000 (paper protocol). GRAD: 5000 train_steps via 32 epochs
  × 156 superbatches/epoch.
- 5 seeds × 5 folds = 25 runs per scheme.
- Best-known PER params (α=β=0.7), best-known GRAD super_batch (512).
- `comparison.json` is resumable; cold-start PER rows from earlier
  runs preserved alongside warm-start rows for the protocol contrast.

## Files

- `experiments/paper_reproduction_jint/comparison.json` — v6, 75 runs
  (5×5 uniform + 5×5 warm PER + 5×5 GRAD), corrected targets, every
  run from scratch
- `experiments/paper_reproduction_jint/comparison_v5_fold_leak.json` —
  v5, 75 runs, superseded (folds 2-5 leaked across folds)
- `experiments/paper_reproduction_jint/comparison_v3_timestamp_bug.json`
  — v3, 80 runs (adds 5 cold PER), superseded (timestamp bug)
- `results/paper_reproduction_jint/comparison_v3_5fold.json` — local
  (untracked) duplicate of the v3 file
- `results/paper_reproduction_jint/comparison_v3_jint_hparams.json` —
  earlier fold-1-only snapshot
- `results/paper_reproduction_jint/comparison_v4_paper_hparams.json` —
  v4 paper-exact hparams (single fold, separate experiment)
- `experiments/paper_reproduction_jint/ar_eval.py` — autoregressive
  trajectory evaluation helper (for v4 horizon=1 follow-ups)
- `grad_trainer.py:compute_sample_gradients` — paper's ∂L/∂ŷ
- `per_trainer.py:populate_per_buffer_from_dataset` — vectorized

## Open follow-ups (not blocking publication)

1. **GRAD magnitude.** v6 gives −5% to −8% on every fold, against the
   paper's −15% to −21%. (The −20% that v5 showed on folds 4-5 was the
   fold leak.) The paper's exact random and unbalanced splits are not
   preserved (no filesystem metadata), so the gap may come from the
   split, from the GRAD settings (only sbs=512 tried), or from the
   implementation.
2. **(α, β) grid for PER** — `--grid-search per` (~13h for 81 cells × 5
   seeds × 1 fold). v3 default α=β=0.7 reproduces paper's range; grid
   would confirm it's actually optimal.
3. **v4 5-fold with --paper-hparams + AR eval** — would give the
   paper's exact "single-step RMSE" and "multi-step RMSE" columns. The
   `--test-folds` and `ar_eval.py` infrastructure is now in place.
4. **Visualization audit follow-ups** (REPORT.md history): autoregressive
   ground-truth zero-fill, partial-feature update, NaN handling, MAPE
   near-zero. None affect direct-multi-step training/eval.

## Replication

```bash
# .env: EXTERNAL_DATA_PATH=/home/nol/Data/Workspace/archive/thesis/rss_boat_paper/rss-kingfisher-drone/data
docker compose down && docker compose up -d

# v6 5-fold (this report):
docker compose exec tsforecastertraining python3 \
    experiments/paper_reproduction_jint/reproduce.py \
    --schemes uniform per grad --seeds 1 2 3 4 5 \
    --test-folds 1 2 3 4 5

# v4 paper-hparams (single fold; AR eval for h=1):
docker compose exec tsforecastertraining python3 \
    experiments/paper_reproduction_jint/reproduce.py \
    --schemes uniform per grad --seeds 1 2 3 4 5 --paper-hparams
```

The harness is fully resumable — interrupt with Ctrl-C any time;
re-running skips combos already in `comparison.json`.
