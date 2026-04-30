# TSForecaster — Publication Readiness Roadmap

**Last Updated**: 2026-04-29
**Project Status**: Stabilization — preparing `develop` → `main` merge for publication
**Last Run**: 2026-04-30 — Step 5 v1 reproduction gate **hit** (GRAD/PER both beat uniform on v_rot)

---

## Quick Status

`develop` is **93 commits / 180 files / +57k lines** ahead of `main` — a large publication-readiness bundle. The framework is feature-complete for the publication scope; remaining work is quality assurance, validation, and packaging.

**What's done:**
- 13+ model architectures (MLP, CNN, MHCNN, RNN, LSTM, GRU, Attention, MHA, Informer, TransformerDecoder, …)
- 3 training schemes: Uniform, PER, GRAD
- Distributional forecasting, K-fold cross-validation, multi-granularity support
- 42 test files / 470 test methods / 242+ passing
- Crypto experiment arc (`private/crypto`) — surfaced and fixed BUG-001..007
- Visualization & report generation pipeline

**What blocks publication:** the seven-step roadmap below.

---

## Roadmap (agreed 2026-04-29)

The seven steps are ordered. Each gates the next.

### 1. Refresh TODO.md ✅
- [x] Drop the old "missing architectures" plan (already shipped)
- [x] Restructure around the publication roadmap
- [x] Done in this commit

---

### 2. Code review pass — ✅ Pass 1 complete (bug-fix touchpoints)

Bug-fix areas reviewed via parallel agent deep-dives + direct verification.

- [x] Inventory the diff by area → `experiments/code_review_inventory.md`
- [x] Review BUG-001..007 fix areas (parallel agents, then verified by direct file reads)
- [x] Capture findings → `experiments/code_review_findings.md`
- [x] Fix block executed: B1, B2, B3 (mechanical config/getattr cleanup), M4 (PER bounds), M5 (lambda dropout serialization), M6 (KeyError UX), M7 (denormalize bounds), M9 (distributional config tests + B1 regression). 9 source files, +115 / -14 lines.
- [ ] Pass 2 — core framework (`trainer.py`, `config.py`, distributional/, multi_granularity_pipeline.py)
- [ ] Pass 3 — visualization & reporting (7.5k new lines)
- [ ] Pass 4 — hygiene sweep (root-level test_*.py files, experiments/ cleanup, CLI consistency)
- [ ] Decide doc convention (D1/D2/D3) — write missing bugfix docs, drop convention, or consolidate to `BUGFIX_LOG.md`

**Deliverables produced:**
- `experiments/code_review_inventory.md` — full diff map
- `experiments/code_review_findings.md` — verified findings + dispositions

**Validation status:** Static syntax check clean across all 8 modified source files. B1 regression test passes on host. Full test-suite run via Docker still pending.

---

### 3. Test coverage audit — ✅ DONE

- [x] Run the full suite under Docker — 443 passed / 3 skipped
- [x] Generate coverage report — baseline 70 %, post-P1 **76 %**
- [x] Identify gaps → `experiments/test_coverage_audit.md`
- [x] Flag skip/xfail — 3 unrelated skips, kept
- [x] P0 + P1 regression tests added (multi-granularity pipeline, distributional multistep / wrappers / base, trainer train_step/val_step smoke). +25 tests total.

**Deliverables produced:**
- `experiments/test_coverage_audit.md` — coverage by area + priority list
- `tests/test_distributional/test_multistep.py` (DIST-1, DIST-3 regressions)
- `tests/test_distributional/test_wrappers.py` (factory + DistributionalForecaster smoke)
- `tests/test_multi_granularity_pipeline.py` (pipeline smoke + M7 regression)
- `tests/test_trainer_loop_smoke.py` (point + distributional train/val loops)
- 5 new tests in `tests/test_distributional/test_quantile.py` (`get_statistics`, `prediction_interval`, `expected_shortfall_contribution`, `to_dict`, `sortino_ratio`)

`trainer.py` still reports lines 470-527, 541-580 as missing — known coverage.py limitation with `@tf.function` decorated methods. Tests do exercise them.

---

### 4. Tutorial example (Google TS-prediction style) — ✅ DONE

End-to-end script that a newcomer can run inside the container:

- [x] Self-contained on synthetic data (`product='easy'` via `SyntheticDataSource`)
- [x] Real framework path: `Config` + `TimeSeriesDataPipeline` + `Trainer`
- [x] Walks through baseline → MLP → LSTM → Attention/quantile
- [x] Comparison table + fan chart for the distributional model
- [x] Linked from README "End-to-End Tutorial" section

**Deliverable:** `examples/tutorial.py` + run script `/tmp/run_tutorial.sh`

---

### 5. Reproduce the earlier benchmark paper — ✅ v1 GATE HIT

Single-seed run on 2000 trajectories from session 170217:

| Scheme | step-1 v_lin | step-1 v_rot | Δ v_rot |
|---|---:|---:|---:|
| uniform | 0.02306 | 0.00405 | — |
| GRAD | 0.03011 | 0.00293 | **−28%** ✓ |
| PER | 0.02879 | 0.00330 | **−19%** ✓ |

**Both PER and GRAD beat uniform on v_rot — success criterion hit.**
Both lose on v_lin (importance sampling helps the harder output but
not the easier one — coherent pattern).

- [x] Located and inventoried recovered paper data
- [x] Documented original experimental setup
- [x] Defined success criteria
- [x] Built reproduction harness
- [x] Set `EXTERNAL_DATA_PATH` and restarted container
- [x] Trajectory-aware data loader (`experiments/paper_reproduction/data_loader.py`) — bypasses the standard pipeline because flattening trajectories into a continuous timeline causes (a) windows that span trajectory boundaries and (b) train/val/test leakage by-row
- [x] Ran reproduction; all 30 epochs × 3 schemes complete
- [x] `experiments/paper_reproduction/REPORT.md` written with headline numbers, run-to-run variance notes, and accepted-difference list

**Framework bugs surfaced and fixed during the reproduction (see REPORT.md):**

- `RSSBoatDataSource` ignored `product` and globbed for any `*.h5` — picked up the test fixture instead of session HDF5
- `TimeSeriesDataPipeline` flattened trajectories into a continuous timeline → boundary-spanning windows + split leakage
- `PERTrainer` used `mean_squared_error` (last-axis only) where it needed per-sample reduction — broke `populate_per_buffer_from_dataset` and `train_step_per` on multi-horizon outputs
- `tf.data.Dataset.from_tensor_slices` placed full windowed tensors on GPU → OOM on 9.6M-window inputs

**Open follow-ups (not gating publication):**

- Multi-seed evaluation with `TF_DETERMINISTIC_OPS=1` for variance bars (one exploratory single-seed run landed an outlier)
- Inter-session evaluation (170217 train, 170223 test) — currently intra-session
- Custom AR-head MLP with cmd-future injection — paper's exact architecture

**Deliverable:** reproduction harness + filled REPORT.md ✅

---

### 6. Merge `develop` → `main`

- [ ] Final review of the merged delta
- [ ] Verify CI green on `develop`
- [ ] Update `main` README + version
- [ ] Tag a release version
- [ ] Merge (no squash — preserve history)

---

### 7. Publish

- [ ] Decide channel (GitHub release, paper preprint, blog post, all of the above)
- [ ] Final docs sweep
- [ ] Announce

---

## Out of scope for publication

These are explicitly **not** on the path to publishing. Park them in a `future-work.md` later if useful.

- Further crypto market experiments
- Additional architectures (Co-teaching, Seq2Seq variants, Continuous RNN, EVDMLP, physics-informed variants)
- Grid search infrastructure
- Additional learning rate schedules / loss functions
- Multi-granularity expansion beyond what already ships
- Performance optimization passes

The framework is feature-complete for the publication scope. Resist scope creep.

---

## Risks

- **Paper reproduction surfaces framework bugs.** Likely. Budget time to loop back to review/coverage if it does.
- **Coverage audit reveals deeper gaps than expected.** Possible — 242+ passing is good but coverage % is unknown.
- **Tutorial reveals UX rough edges.** Probable; treat small fixes as in-scope, large refactors as out-of-scope.

---

## Reference

- Bug fix history: `docs/bugfixes/BUG-001-*.md`, `docs/bugfixes/BUG-002-*.md`, …
- AI assistant guide: `docs/development/ai-assistant.md`
- Architecture: `docs/technical/`
