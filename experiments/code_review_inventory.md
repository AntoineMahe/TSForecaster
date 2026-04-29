# Code Review Inventory — `develop` → `main`

**Date:** 2026-04-29
**Scope:** 92 commits, 180 files, +57,086 / -148 lines
**Character:** 176 files NEW, 4 files MODIFIED — essentially a wholesale framework drop. Review focus is on quality of new code, not on diffs of existing code.

The 4 modifications: `CLAUDE.md`, `docker-compose.yaml`, `docker/Dockerfile`, `requirements.txt`.

---

## Files by Area

### Models (16 files, ~5.5k lines)
- `models/base.py` (69) — base class
- `models/__init__.py` (29) — registry
- `models/mlp.py` (104)
- `models/cnn.py` (147)
- `models/mhcnn.py` (174)
- `models/rnn.py` (226)
- `models/lstm.py` (400)
- `models/attention.py` (464)
- `models/decoder.py` (418)
- `models/informer.py` (588)
- `models/multi_granularity_attention.py` (443)
- `models/distributional/__init__.py` (32)
- `models/distributional/base.py` (375)
- `models/distributional/multistep.py` (383)
- `models/distributional/quantile.py` (572)
- `models/distributional/wrappers.py` (418)

### Training (7 files, ~2.9k lines)
- `trainer.py` (866) — main trainer
- `per_trainer.py` (310) — PER trainer
- `grad_trainer.py` (595) — GRAD trainer
- `kfold.py` (400) — K-fold validation
- `training/__init__.py` (16)
- `training/per.py` (358) — PER core: SumTree, replay buffer
- `training/continuous_rnn.py` (346) — stateful RNN

### Data & Pipeline (10 files, ~3.7k lines)
- `data_pipeline.py` (384)
- `data_sources.py` (609)
- `multi_granularity_pipeline.py` (715)
- `data_loaders/__init__.py` (12)
- `data_loaders/base_loader.py` (562)
- `data_loaders/hdf5_loader.py` (307)
- `database/__init__.py` (10)
- `database/dbmanager.py` (142)
- `evaluation/__init__.py` (5)
- `evaluation/multistep.py` (376)

### Visualization & Reporting (12 files, ~7.5k lines — large surface)
- `visualization/__init__.py` (1062)
- `visualization/distributional_plots.py` (491)
- `visualization/enhanced_plots.py` (1054)
- `visualization/model_card.py` (450)
- `visualization/plot_utils.py` (134)
- `visualization/prediction_plots.py` (1137)
- `visualization/quantile_diagnostics.py` (247)
- `visualization/report_generator.py` (1107)
- `visualization/README.md` (407)
- `visualize.py` (447)
- `generate_html_report.py` (502)
- `generate_benchmark_report.py` (277)

### Inference / Serving / Registry (6 files, ~2.5k lines)
- `inference_engine.py` (303)
- `inference_server.py` (822)
- `model_registry.py` (373)
- `registry_cli.py` (284)
- `experiment_manager.py` (533)
- `experiment_cli.py` (215)

### Monitoring (11 files, ~5.1k lines — Prometheus/Grafana)
- `monitoring/README.md` (306)
- `monitoring/power_metrics.py` (486)
- `monitoring/training_metrics.py` (524)
- `monitoring/prometheus/prometheus.yml` (38)
- `monitoring/grafana/Dockerfile.production` (41)
- `monitoring/grafana/dashboards/README.md` (504)
- `monitoring/grafana/dashboards/tsforecaster_inference.json` (520)
- `monitoring/grafana/dashboards/tsforecaster_power.json` (1172)
- `monitoring/grafana/dashboards/tsforecaster_training.json` (1319)
- `monitoring/grafana/provisioning/dashboards/dashboards.yml` (14)
- `monitoring/grafana/provisioning/datasources/prometheus.yml` (16)

### CLI & Entry Points (5 files, ~1.7k lines)
- `train.py` (402)
- `train_kfold.py` (321)
- `benchmark_models.py` (278)
- `config.py` (742) — central configuration
- `run_unit_tests.py` (275)

### Utils & Tools (5 files, ~1.4k lines)
- `utils/__init__.py` (1)
- `utils/data_sampling.py` (391)
- `utils/profiling.py` (285)
- `tools/validate_data.py` (417)
- `scripts/verify_setup.sh` (93)

### Tests (39 files, ~14.7k lines)
Major suites:
- `tests/test_models_unit.py` (1273)
- `tests/test_visualization.py` (912)
- `tests/test_data_sources.py` (728)
- `tests/test_model_registry.py` (627)
- `tests/test_trainer_unit.py` (487)
- `tests/test_enhanced_checkpointing.py` (467)
- `tests/test_distributional_e2e.py` (447)
- `tests/test_pipeline_integration.py` (437)
- `tests/test_model_defaults.py` (430) — BUG-007 regression coverage
- `tests/test_convergence.py` (396)
- `tests/test_stratified_kfold_integration.py` (388)
- `tests/test_kfold.py` (375)
- `tests/test_data_loaders.py` (373)
- `tests/test_per.py` (362)
- `tests/test_inference_server.py` (358)
- `tests/test_multistep_evaluation.py` (348)
- `tests/test_grad_trainer.py` (346)
- `tests/test_multivariate.py` (345)
- `tests/test_distributional/test_quantile.py` (342)
- `tests/test_per_trainer.py` (334)
- `tests/test_models_gpu.py` (332)
- `tests/test_inference_engine.py` (315)
- `tests/test_dynamics_data.py` (309)
- `tests/test_continuous_rnn_trainer.py` (297)
- `tests/test_grad_weighted_metrics.py` (274) — BUG-003 regression
- `tests/test_data_leakage.py` (269)
- `tests/test_calibration_improvements.py` (262)
- `tests/test_config_unit.py` (255)
- `tests/test_database_integration.py` (253)
- `tests/test_power_monitoring.py` (232)
- `tests/test_stratified_kfold.py` (228)
- `tests/test_multistep_prediction.py` (213) — BUG-001 regression
- `tests/test_attention_pooling.py` (198) — BUG-002 regression
- `tests/test_utils.py` (199)
- `tests/synthetic_data.py` (198)
- `tests/test_stateful_rnn.py` (181)
- `tests/README.md` (119)
- `tests/test_experiment_runner.py` (39)
- `tests/__init__.py` (1)

Plus 9 root-level `test_*.py` files (~1.7k lines): `test_ab_testing.py`, `test_autoload.py`, `test_batch_inference.py`, `test_config_save.py`, `test_docker_db.py`, `test_inference.py`, `test_profiling.py`, `test_registry.py`, `test_models_gpu.py` (root duplicate?). **Smell:** root-level `test_*.py` should probably live in `tests/` — review for duplication / dead code.

### Examples & Configs (10 files, ~1.3k lines)
- `examples/distributional_visualization_example.py` (276)
- `examples/robot_control_demo.py` (304)
- `examples/train_with_per.py` (144)
- `example_configs/` (7 YAMLs + README)
- `configs/test_experiment.yaml` (57)

### Experiments (7 files, ~3.2k lines)
- `experiments/experiment_runner.py` (1211)
- `experiments/README.md` (615)
- `experiments/distributional_metrics.py` (340)
- `experiments/regenerate_visualizations.py` (381)
- `experiments/generate_visualizations.py` (311)
- `experiments/bugfix_progress.md` (298)
- `experiments/validation_test_plan.md` (110)
- `experiments/bugfix_validation.yaml` (67)

### Docs (17 files, ~6.3k lines)
- `docs/README.md`, `docs/bugfixes/{BUG-001,BUG-002}.md`
- `docs/getting-started/{installation,quickstart,docker-setup}.md`
- `docs/user-guide/{configuration,training-models,visualization,data-formats}.md`
- `docs/technical/{architecture,models,training-schemes,database}.md`
- `docs/reference/{algorithms,cli}.md`
- `docs/development/ai-assistant.md`

Plus root: `README.md` (356), `CHANGELOG.md` (66), `SECURITY.md` (133), `USER_DATA_GUIDE.md` (652), `BUG-007-LSTM-hidden-units.md` (70), `PRPs/ai_docs/README.md` (43).

### Infra (modified)
- `CLAUDE.md`, `docker-compose.yaml`, `docker/Dockerfile`, `requirements.txt`
- New: `.env.example`, `.gitignore`, `.pre-commit-config.yaml`, `.secrets.baseline`, `docker/Dockerfile.standalone`, `docker-compose.user-data.yaml`, `train.sh`, `test.sh`, `tensorboard.sh`, `run_unit_tests.sh`

---

## Bug-Fix Touchpoints (high-priority review areas)

These commits represent regressions found during the crypto stress-test. Each is a high-risk surface that warrants targeted review and confirmed regression-test coverage.

| Bug | Commit | Area | Test |
|-----|--------|------|------|
| BUG-001 | `ca217fe` | Multi-step predictions differ across horizon | `tests/test_multistep_prediction.py` |
| BUG-002 | `9009505` | Hybrid pooling preserves temporal info | `tests/test_attention_pooling.py` |
| BUG-003 | `07fc7e0` | GRAD metrics use importance sampling weights | `tests/test_grad_weighted_metrics.py` |
| BUG-005 | `72e7933` | Regularization to prevent overfitting | (combined w/ BUG-006) |
| BUG-006 | `72e7933` | Stratified sampling + K-fold | `tests/test_stratified_kfold*.py` |
| BUG-007 | `5373fc8` | Model architecture defaults centralized | `tests/test_model_defaults.py` |
| (no number) | `78216bf` | Dropout default 0.0, conditional layer creation | ? |
| (no number) | `05f16a1` | restore_best_checkpoint, GRAD early stopping, overfitting | ? |
| (no number) | `3e792fb` | Pipeline memory + viz OOM | ? |
| (no number) | `a11d1fd` | Autoregressive ground truth + denormalization | ? |

**Gaps to confirm during review:**
1. Only BUG-001 and BUG-002 have docs in `docs/bugfixes/`. BUG-003 through BUG-007 exist only as commit messages. **Action:** create matching docs.
2. Bugs with no number need explicit regression tests verified (or filed).
3. BUG-004 number is missing from the sequence — was it skipped, renamed, or rolled into another?

---

## Review Plan

### Pass 1 — Bug-fix touchpoints (highest leverage)
For each bug above:
1. Read the fix commit
2. Read the file(s) it touched, in current state
3. Verify the regression test exists, runs, and actually exercises the bug
4. Note any concerns

### Pass 2 — Core framework
- `trainer.py` (866 lines — biggest single file in core)
- `config.py` (742 lines — central config; BUG-007 lives here)
- `models/distributional/` (1.8k lines — newest subsystem)
- `multi_granularity_pipeline.py` (715 lines — newest pipeline)

### Pass 3 — Visualization & reporting
- 7.5k new lines, low test risk but high doc/UX surface
- Spot-check for dead code, duplicate paths, OOM-relevant patterns

### Pass 4 — Hygiene sweep
- Root-level `test_*.py` files (9 files) — duplication vs `tests/`?
- Experiments folder cleanup before merge
- Consistency of CLI argument names across `train.py`, `train_kfold.py`, `config.py`

### Out of scope for this review
- Monitoring stack (Prometheus/Grafana) — large but mostly config JSON, low-bug-risk
- Docs prose (the writing pass belongs to Step 4 / tutorial / publication polish)

---

## Output

Findings will be appended to `experiments/code_review_findings.md` (created next).
Don't fix during review — log issues, decide post-review which to address before merge.
