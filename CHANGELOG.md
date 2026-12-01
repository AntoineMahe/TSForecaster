# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-01

### Fixed
- **`reproduce.py` (JINT) reused checkpoints across folds.** All folds of
  one process shared the checkpoint directory of a given scheme and seed,
  so fold k started from the model of the earlier folds, trained or
  selected on files that are fold k's test files (uniform runs on folds
  2-5 did no training at all).
  Each run (fold, grid-search combination) now has its own checkpoint
  tree. `train_kfold.py` had the same flaw and now uses one experiment
  name per fold.

### Changed
- **Erratum for the 0.3.0 JINT reproduction numbers.** The timestamp
  fix in 0.3.0 stands, but its corrected numbers came from the leaky
  harness above. Rerun with every run from scratch (5 folds × 5 seeds),
  single-step RMSE: uniform 0.0950, PER warm-start 0.0856 (−9.9%),
  GRAD 0.0894 (−5.9%), previously reported as −13.8% and −13.5%. PER
  beats uniform on 25/25 paired runs, GRAD on 24/25. The 0.2.0 numbers
  came from the same harness and are very likely affected too; they
  were not rerun. Raw v5 runs kept as `comparison_v5_fold_leak.json`;
  details in `experiments/paper_reproduction_jint/REPORT.md`.
- **The Trainer no longer resumes silently.** It raises `RuntimeError` when
  `checkpoint_dir/experiment_name` already holds a checkpoint, unless
  `logging.resume=True` (CLI: `--resume`) is set. `experiment_runner.py
  --resume` sets it for the experiments it continues.

## [0.3.0] - 2026-11-30

### Added
- **Opt-in training-stability options, all off by default.**
  `TrainingConfig.lr_warmup_steps` / `lr_decay_steps` / `lr_min_fraction`
  enable a linear warm-up plus cosine decay schedule
  (`training/lr_schedules.py`; the Trainer refuses it together with
  reduce-on-plateau), `TrainingConfig.clipnorm` sets global gradient-norm
  clipping, and `TransformerDecoder(norm_first=True)` switches the decoder
  layers to pre-LN.

### Fixed
- **JINT loader used the timestamp as a feature and as target 0.**
  The `boat_simu` files store `[t | v_lin, v_lat, v_rot | cmd_lin,
  cmd_ang]`; the loader now validates and drops `t`, so the targets are
  the three velocities. Regression tests in
  `tests/test_jint_data_loader.py`.
- **Multi-step head of Attention, MultiHeadAttention and
  TransformerDecoder (point and distributional).** A horizon-H forecast
  was read from the last H positions, so under the causal mask the
  step-1 forecast never saw the H − 1 most recent inputs; with patching,
  fewer patches than H returned fewer than H steps (L = 64, patch 16,
  H = 5 gave 4). Every step is now forecast from the last position
  (`Dense(H * V)`, reshaped to `(batch, H, V)`), and the distributional
  wrappers keep that head. Checkpoints of these models with H > 1 do not
  load into the new layer shapes; H = 1 is unchanged. Tests in
  `tests/test_attention_multistep_head.py` and
  `tests/test_distributional/test_wrappers.py`.

### Changed
- **Erratum for the 0.2.0 JINT reproduction numbers.** They were
  measured on targets `[t, v_lin, v_lat]`. Corrected 5-fold × 5-seed
  single-step RMSE: uniform 0.0937, PER warm-start 0.0807 (−13.8%),
  GRAD 0.0810 (−13.5%), previously reported as −15.6% and −13.7%. PER
  and GRAD beat uniform on 25/25 paired runs. Raw v3 runs kept as
  `comparison_v3_timestamp_bug.json`; details in
  `experiments/paper_reproduction_jint/REPORT.md`.
- **Lint and format pass** under the shared ruff config (reformat commit
  listed in `.git-blame-ignore-revs`).

### Removed
- Dead legacy code with no imports or references: `tf_tutorials/`,
  `model/`, `test/` (2023 tutorial seed code), `visualization/model_card.py`,
  and superseded root scripts (`test_inference.py`, `test_registry.py`,
  `test_ab_testing.py`, `test_autoload.py`, `test_profiling.py`).
  `test_batch_inference.py` and `test_config_save.py` moved into `tests/`.

## [0.2.0] - 2026-05-01

Publication-readiness release. Major feature: end-to-end reproduction of
the JINT paper's prioritized-sampling claim on the simulated Heron USV
dataset. Five framework bugs uncovered along the way; the framework now
correctly implements the paper's GRAD method and PER protocol.

### Added
- **JINT paper reproduction harness**
  (`experiments/paper_reproduction_jint/`) — 5-fold × 5-seed
  cross-validation reproducing the paper's quantitative claim:
  PER warm-start −15.6% vs uniform (paper: −9 to −17%), GRAD −13.7%
  (paper: −15 to −21%). Async-friendly, resumable, and supports both
  the JINT hyperparameter set and paper-exact RSS-2020 hyperparameters
  via `--paper-hparams`.
- **Autoregressive trajectory evaluation** (`ar_eval.py`): rolls out
  a horizon=1 model with command injection from ground-truth — bridges
  to the paper's "multi-step RMSE" metric.
- **End-to-end tutorial** (`examples/tutorial.py`) — newcomer-facing
  walkthrough on synthetic data covering baseline → MLP → LSTM →
  Attention/quantile + fan chart.
- **Test coverage audit** at `experiments/test_coverage_audit.md`:
  baseline 70 % → 76 % overall after P0+P1 regression tests added.
- **OOM-prevention knobs** in `TrainingConfig`:
  `pin_dataset_to_cpu`, `shuffle_buffer_size`. Defaults are paper-safe;
  configurable for power users.
- **Multi-fold CV support** in the JINT harness via `--test-folds`.
- **Paper-exact GRAD** mode via `grad_use_loss_based=False` (now the
  default). Computes the Katharopoulos & Fleuret (2018) gradient
  upper-bound `∂L/∂ŷ` in one batched forward + one batched backward.
- **PER warm-start protocol** matching the paper's
  `per_grid_search_loaded_NN.sh`: train uniform for N iterations,
  then PER on top of the same model.
- **`HDF5DataSource` glob-fallback warning** — silent first-match was
  the root cause of the JINT v1 reproduction picking up a test fixture
  instead of the real dataset.

### Changed
- `GRADTrainer.compute_sample_gradients` rewritten to compute
  `∂L/∂ŷ` instead of `∂L/∂θ`. This is the actual paper algorithm; the
  pre-fix per-parameter gradient norm was a different quantity that
  silently made GRAD ≈ PER under the loss-based-default.
- `grad_use_loss_based` default flipped `True → False`.
- `PERTrainer.populate_per_buffer_from_dataset` vectorized to a
  per-batch `.numpy()` materialization. Drops populate time from
  hours to seconds at full-dataset scale.
- `TimeSeriesDataPipeline.create_dataset` and
  `MultiGranularityDataPipeline.create_dataset` now pin source tensors
  to `/CPU:0` (configurable). Prevents GPU OOM on large windowed
  datasets.
- `evaluation/multistep.py:create_trajectory_dataset` — same CPU pin.
- `RSSBoatDataSource.load_data` resolves `boat_<session>` to
  `data_dir/<session>/final_data.h5` instead of globbing.

### Fixed
- `PERTrainer.populate_per_buffer_from_dataset` and
  `PERTrainer.train_step_per` previously called
  `tf.keras.losses.mean_squared_error` which only reduces the last
  axis — broke per-sample shape contract on multi-horizon outputs.
- Visualization `quantile_diagnostics.plot_calibration` PIT
  computation: undefined-variable + division-by-zero on non-monotone
  quantile predictions; now sorts levels, enforces per-sample
  monotonicity, and guards the divisor.
- Visualization quantile-diagnostics functions
  (`plot_calibration` / `plot_coverage_analysis` / `plot_interval_width`)
  silently mis-indexed when callers passed unsorted `quantile_levels`.
  All three now sort by level at function entry.
- Single-feature distributional fan charts crashed because
  `actual.squeeze()` (no axis) collapsed the feature dim. Now squeezes
  axis=1 explicitly.
- Distributional / enhanced fan-chart confidence-interval band labels
  now report the *actual* coverage of the picked quantile pair, not
  the requested coverage. Prevents mislabeled "80% CI" when only 90%
  is available.
- Visualization `create_denormalization_function` now accepts
  `target_indices` to slice normalization stats by predicted-feature
  index rather than `mean[:n_features_data]`. Fixes silent
  miscalibration when target features aren't the leading columns.
- Multi-step pooled-RMSE annotation in `plot_error_analysis` now
  labels the metric "(pooled over horizon)" so paper figures can't
  be misread as per-step error.

### Removed
- Dead pre-Config legacy: `training/settings.py` and
  `training/reader.py` (both unimported, broken syntax / superseded).

### Performance
- PER buffer populate: ~700k samples / hour-scale Python loop →
  seconds (vectorized batch materialization).
- GRAD priorities: per-sample `∂L/∂θ` Python loop → one batched
  `∂L/∂ŷ` pass.
- Iteration accounting: scheme-aware in JINT harness; uniform/PER and
  GRAD now do the same number of train_steps per "iteration" budget.

## [0.1.0] - 2025-12-23

### Added
- **Distributional Forecasting**: Quantile regression with configurable quantiles (default: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
- **Quantile Crossing Penalty**: Prevents invalid predictions where lower quantiles exceed higher quantiles
- **GRAD Training Optimization**: Loss-based sampling provides 58.6x speedup on CPU (150-250x expected on GPU)
- **Multi-Granularity Support**: New MultiGranularityAttention model for multi-scale time series
- **Enhanced Visualizations**: Quantile diagnostics, calibration plots, and comprehensive HTML reports
- **Experiment Framework**: YAML-based experiment configuration with checkpoint/resume capability
- **New Models**: Informer (long-sequence), TransformerDecoder (GPT-style), Multi-head CNN
- **K-Fold Cross-Validation**: Two-stage splitting with exhaustive evaluation support
- **Pre-commit Hooks**: Automated code formatting (ruff) and secrets detection
- **Comprehensive Testing**: 242 unit tests with 99.6% pass rate

### Changed
- Migrated from TensorFlow 1.x to TensorFlow 2.x
- Improved Docker setup with NVIDIA GPU support
- Enhanced data pipeline with PostgreSQL integration via timeseriesdb package
- Updated visualization system with two-tier approach (real-time + post-training)

### Fixed
- Quantile loss edge case for single-quantile predictions
- TensorFlow 2.x tensor indexing compatibility
- Quantile regression test expectations (pinball loss asymmetry)

### Performance
- GRAD training: 58.6x speedup on CPU (gradient-based → loss-based)
- Efficient batched operations for distributional models
- Optimized multi-granularity data loading

### Dependencies
- TensorFlow >= 2.15.0
- Keras >= 3.0.0
- Python 3.12+
- PostgreSQL (via timeseriesdb package)
- NVIDIA GPU support (optional but recommended)

### Documentation
- Comprehensive CLAUDE.md project guide
- Visualization README with examples
- Pre-commit hooks guide
- Experiment framework documentation

---

## [0.0.1] - Initial Release (pre-migration)

### Added
- Basic TensorFlow 1.x implementation
- MLP, CNN, RNN, LSTM, GRU models
- Uniform training scheme
- Basic visualization

---

[Unreleased]: https://github.com/AntoineMahe/TSForecaster/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/AntoineMahe/TSForecaster/releases/tag/v0.3.1
[0.3.0]: https://github.com/AntoineMahe/TSForecaster/releases/tag/v0.3.0
[0.2.0]: https://github.com/AntoineMahe/TSForecaster/releases/tag/v0.2.0
[0.1.0]: https://github.com/AntoineMahe/TSForecaster/releases/tag/v0.1.0
