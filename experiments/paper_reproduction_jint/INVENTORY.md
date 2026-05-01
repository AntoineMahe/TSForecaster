# JINT Paper Reproduction — Inventory

## What we're reproducing

**Source:** `~/Workspace/projects/redaction/JINT/JINT.tex`, Section "Neural Networks training results"
(Table `tab:networks_performances`, lines 706–718).

The paper's headline numerical claim — single-seed reproduction of the
RSS-Kingfisher boat scripts (`experiments/paper_reproduction/`) **did not
reproduce** the paper's aggregate-RMSE result, only one isolated per-output
direction (v_rot). This harness rebuilds the experiment from the JINT paper's
actual reference setup.

## Paper setup (distilled from JINT.tex)

| Setting | Paper value | Source |
|---|---|---|
| System | Simulated USV (Clearpath Heron) in Gazebo | L585–586 |
| Dataset(s) | 1) Fully random commands; 2) Unbalanced (straight + turns + 20% random) | L621, L661 |
| Network | MLP `[32, 32]` + leaky-ReLU | L625, L299 |
| Input | 6-step flattened state+command history | L625 ("six previous states and commands") |
| Outputs | 3: `v_lin`, `v_lat`, `v_rot` | L625 |
| Loss | L2 / MSE | L626 ("L2 loss") |
| Optimizer | Adam, lr 1e-3 | L626 |
| Iterations | 5000 (5s scripts), 20000 (1s scripts) | `nn_train_scripts/drone_simu_scripts/{1s,5s}-*.sh` |
| Batch size | 16 | `training_main.py` default |
| Super-batch (GRAD) | 512 default; grid {32, 64, …, 8192} | `training_main.py`; L631 |
| PER replay | 4 | `training_main.py`; L630 |
| PER grid | α ∈ {0.1, …, 0.9}, β ∈ {0.1, …, 0.9} (81 combos) | L631 |
| Seeds | 5 per parameter combo | L661 |
| Cross-validation | 5-fold (test_max=val_max=5) | `1s-*.sh`, `5s-*.sh` |
| Total samples | ~1M training+val | L631 |
| Metric | aggregate single-step RMSE, multi-step RMSE | tab:networks_performances |

## Paper's reported numbers (target to reproduce)

| Scheme | Single-step RMSE (full random) | Single-step RMSE (unbalanced) | Multi-step RMSE (random / unbalanced) |
|---|---:|---:|---:|
| STD (uniform) | 0.066 ± 0.014 | 0.082 ± 0.003 | 0.27 / 0.40 |
| PER | 0.060 ± 0.006 | **0.068** ± 0.005 (−17%) | 0.18 / 0.26 |
| GRAD | **0.052** ± 0.007 (−21%) | 0.070 ± 0.003 (−15%) | **0.17** / **0.25** |

**Headline claim:** PER and GRAD consistently improve aggregate RMSE on both
datasets; GRAD wins all multi-step columns; PER wins single-step on the
unbalanced dataset.

## Dataset on disk

User confirmed (2026-04-30): the Heron simulation is under `boat_simu/`.

| Paper dataset | On-disk location | Status |
|---|---|---|
| Heron USV simulation (raw bag → HDF5) | `rss-kingfisher-drone/data/boat_simu/simu_heron_walk_*.bag.h5` (70 files, 58 MB total) | ✓ confirmed |
| Pre-built aggregates | `boat_simu/{train.h5, test.h5, simu_heron_single_03_03.h5}` (3 × 865 KB — same size, possibly stubs/duplicates) | ⚠ unverified |

**Open gap:** the paper distinguishes a "fully random" dataset and an
"unbalanced" dataset (straight + turns + 20% random). The 70 raw bag files in
`boat_simu/` do not have metadata indicating which trajectory is which. v1 of
this reproduction treats all 70 files as a single dataset and does not split
them by command structure. A follow-up could re-derive the split from the
original `building_drone_simu_data.py` aggregation script if available.

## Best-known hyperparameters from paper text

These come from the paper's own grid-search analysis text (figures
fig:most_unbalanced_per, fig:most_unbalanced_grad), used as defaults to
avoid running the full grid up-front.

| Scheme | Param | Best-known value | Source |
|---|---|---|---|
| PER | α | 0.7 | L702 ("best results … high α") |
| PER | β | 0.7 | L702 ("best results … high β") |
| GRAD | super_batch | 2048 | L704 ("multi-step accuracy saturating once superbatch ≥ 2048") |
| All | iterations | 5000 | matches paper's 5s scripts |
| All | batch | 16 | matches `training_main.py` default |

## Run scope and time budget

5 schemes-or-combos × 5 seeds × 1 dataset (intra-fold averaging) at ~5
min/run on the boat data = **~2 h** for best-known-params single-dataset
single-fold. Add 5-fold CV → ~10 h. Full grid search would be days; we're
explicitly *not* doing that for v1.

## Accepted gaps vs paper (v1)

1. Single dataset (70 files mixed) instead of fully-random / unbalanced split.
2. Best-known hyperparameters from paper text (not full grid search).
3. No PER warm-start from STD-trained checkpoint (paper's `per_grid_search_loaded_NN.sh`
   does this; v1 cold-starts each PER run).
4. We use the framework's `MLP` model in PointEstimateMode + `Trainer` /
   `PERTrainer` / `GRADTrainer`. The original used custom TF1 graphs in
   `tf_graph.py`. Numerical match is not guaranteed.
5. v1 reports per-output MSE alongside the paper's aggregate RMSE — for
   internal sanity, not as a paper comparison.

## Layout

```
experiments/paper_reproduction_jint/
├── INVENTORY.md       # this file
├── data_loader.py     # read .bag.h5 list, k-fold by file, sliding windows
├── jint_config.py     # JINT-aligned config builder (renamed to avoid root-config.py collision)
├── reproduce.py       # main async-friendly runner; resumable
└── REPORT.md          # written incrementally during the run (under results/)
```

## How to run

```bash
# 1) Update .env so the container can see boat_simu/:
#      EXTERNAL_DATA_PATH=/home/nol/Data/Workspace/archive/thesis/rss_boat_paper/rss-kingfisher-drone/data
#    Restart container.
# 2) Verify: docker compose exec tsforecastertraining ls /app/data/external/boat_simu/ | head
# 3) Launch:
bash /tmp/run_jint_repro.sh
# Background-friendly; writes incremental progress to:
#   /tmp/run_jint_repro.out
#   results/paper_reproduction_jint/REPORT.md
#   results/paper_reproduction_jint/comparison.json
# Resumable: re-running skips combos already in comparison.json.
```
