# Code Review Findings — `develop` → `main`

**Date:** 2026-04-29
**Reviewer:** Claude (Opus 4.7) via 4 parallel deep-review subagents + spot verification
**Scope:** Pass 1 (bug-fix touchpoints) — see `code_review_inventory.md` for the full review plan

---

## Methodology Note

Findings come from four parallel review agents (one per high-risk subsystem). Each agent's claims have been **partially verified by direct file reads**. Where a finding is verified, it's tagged ✅. Where it's still trust-the-agent, it's tagged ❓ and should be confirmed before acting.

One agent claim was **rejected** during verification (a false positive). This is expected with agent-based review — flagging it transparently rather than acting on bad info.

---

## REJECTED CLAIMS (verified false)

### ❌ "reset_state() vs reset_states() typo is a blocker" — REJECTED
- Agent claimed `trainer.py:184` and `continuous_rnn.py:184/238/238` use `reset_state()` (singular) instead of `reset_states()` and that this is a TF API typo causing silent metric corruption.
- **Verified:** `trainer.py:184` is power-monitoring code, has no metric reset. `continuous_rnn.py:184,185,238,239` does use `reset_state()` (singular) — but **`reset_state()` is the modern TF 2.5+ API**, replacing the deprecated `reset_states()`. This is correct code.
- Disposition: **No action.**

### ❌ "B4: Forward-fill leaks across split boundaries" — REJECTED
- Agent claimed `synchronize_granularities` could backfill across train/val/test split boundaries.
- **Verified:** `synchronize_granularities` is called *separately* for each split at `multi_granularity_pipeline.py:631-635`, each with its own `base_*_df.index`. The "split-before-compute" pattern (lines 332-353) means each split's coarser granularities are computed only from that split's base data. Forward fill operates within a single split's timestamps — no cross-leakage path exists. `tests/test_data_leakage.py:131` literally counts that 3 separate calls happen. The agent flagged the pattern they themselves listed as a Strength.
- Disposition: **No action.**

### ❌ "B5: Stratified + K-fold accepted incoherently" — REJECTED
- Agent claimed enabling both flags breaks temporal separation.
- **Verified:** `KFoldSplitter.split_dataframe` (`kfold.py:222-228`) applies `train_transform` only to `train_df` after the test/val/train split is computed. The stratified sampler is the `train_transform`. Val/test are untouched. The combination is coherent by design — that's exactly what `5e853b9` was about.
- Disposition: **No action.**

### ❌ "M2: GRAD early stopping uses unweighted val_loss while training uses weighted" — REJECTED
- Agent claimed inconsistency between weighted training metric and unweighted validation.
- **Verified:** GRAD uses importance sampling to correct bias from non-uniform training-batch sampling. Validation iterates the val set uniformly, so there's no bias to correct — unweighted val_loss is the *correct* metric. The agent misunderstood the math.
- Disposition: **No action.**

### ❌ "M3: Autoregressive normalization mismatch invalidates benchmarks" — REJECTED
- Agent claimed mismatched normalization state between predictions and ground truth in `evaluation/multistep.py` would silently corrupt all benchmark outputs.
- **Verified:** `MultiStepEvaluator` and `predict_trajectory` are referenced **only in tests** (`tests/test_multistep_evaluation.py`) — no production callers. The function takes whatever predictions and ground truth the caller passes; that's a normal API contract, not a bug. There's no production code path that could produce inconsistent normalization states through this evaluator.
- Disposition: **No action**, but worth a docstring note that caller is responsible for matching normalization state. Tracked as minor m9 below.

---

## BLOCKERS (verified, must fix before merge)

### B1. ✅ `crossing_penalty_weight` default mismatch — silent data divergence
- **Where:** `config.py:139-140` (dataclass default `1.0`, with comment "increased from 0.1") vs `config.py:564-567` (CLI default `0.1`).
- **Impact:** Same logical default has two different values depending on entry path. A user running `train.py --use-distributional` gets `0.1`. A user constructing `Config()` programmatically gets `1.0`. Quantile-crossing penalty is silently 10× different across paths. This is **exactly the class of bug** BUG-007 was supposed to eliminate.
- **Action:** Pick one value, set both to it. Add a regression test that asserts the CLI default and dataclass default match.

### B2. ✅ `models/base.py:55-57` — `get_config()` uses silent `getattr` fallbacks
- **Where:** `BaseForecaster.get_config()` returns `getattr(self.config.model, 'hidden_units', None)` for three fields.
- **Impact:** Direct contradiction of the BUG-007 commit message ("Remove silent getattr/inline fallbacks from model classes"). Serialization/logging will silently emit `None` for missing fields instead of failing loudly. Note: severity is BLOCKER for the *publication-readiness goal* (this is the exact pattern the refactor was meant to eliminate); it's not a runtime correctness bug today.
- **Action:** Replace with direct attribute access. If a model needs different config keys, override `get_config()` in that subclass.

### B3. ✅ `models/lstm.py:259-262` — GRU class uses `getattr` with hardcoded defaults
- **Where:** `self.gru_units = getattr(config.model, "lstm_units", [64, 32])` and `self.recurrent_dropout = getattr(config.model, "recurrent_dropout", 0.0)`.
- **Impact:** Same pattern BUG-007 removed elsewhere. The hardcoded `[64, 32]` and `0.0` defaults shadow `ModelConfig`'s defaults — if `ModelConfig.lstm_units` ever changes, GRU silently keeps the old default.
- **Action:** Use `config.model.lstm_units` and `config.model.recurrent_dropout` directly.

(B4 and B5 verified false — see REJECTED CLAIMS section above.)

---

## MAJOR (verified — fix before merge unless we explicitly defer)

### M1. ✅ `restore_best_checkpoint` falls back to LATEST checkpoint, not BEST
- **Where:** `trainer.py:855-866`.
- **Verified:** When `best_model_weights_path` is None, the code calls `self.checkpoint.restore(self.checkpoint_manager.latest_checkpoint)` and logs `"No best weights found, restored latest checkpoint"`. This isn't silent — it's logged — but the semantic is debatable.
- **Nuance:** The fallback is only hit when no validation improvement has occurred in a run (e.g. after `load_pretrained_weights` which resets `best_model_weights_path` to None at line 829, before any new training). In that case, "latest" and "best" are the same thing, so the fallback is actually correct.
- **Severity downgrade to MINOR.** Action: add a comment explaining the fallback condition; consider a one-line test that exercises the fallback path.

### M4. ✅ PER buffer one-sided bounds check on `data_idx`
- **Where:** `training/per.py:268-269`.
- **Verified:** `if data_idx >= len(self.data_X): data_idx = len(self.data_X) - 1` only handles the upper bound. Negative indices would silently wrap (Python list semantics). Whether `SumTree.get()` can actually return negative depends on the SumTree internals — the agent did not verify, but defensive bounds are cheap.
- **Action:** Change to `if data_idx < 0 or data_idx >= len(self.data_X): raise IndexError(...)`. Add a test that exercises the buffer at low fill levels (1 sample) to confirm sampling never returns garbage.

### M5. ✅ `multi_granularity_attention.py:374-379` — Raw lambda for `dropout=0` breaks Keras serialization
- **Where:** `models/multi_granularity_attention.py:374-379` — `self.dropout = ... if self.dropout_rate > 0 else lambda x, training=False: x`.
- **Verified:** Lambda objects are not safely serializable to Keras SavedModel format. A model trained with `dropout_rate=0` will fail to save/load through the SavedModel path. Note: BUG-fix `78216bf` set the default to 0.0, so this is the **default code path** for new models.
- **Impact:** Affects model_registry save/load and inference_server hot-reload paths.
- **Action:** Replace with `tf.keras.layers.Lambda(lambda x: x)` (registered Lambda layer) or `tf.keras.layers.Identity()` (TF 2.10+). Add a save→load round-trip regression test for `dropout_rate=0`.

### M6. ❓ `multi_granularity_attention.py` — unguarded `inputs[gran]` dict access
- **Where:** Line ~246 of `multi_granularity_attention.py` (per agent — not re-verified).
- **Impact:** Missing granularity raises bare KeyError instead of an actionable error. Annoying for users, not silently wrong.
- **Action:** Validate inputs at top of `call()`; raise descriptive ValueError. **Severity: MINOR** (UX, not correctness).

### M7. ✅ `denormalize()` lacks bounds validation on `feature_idx`
- **Where:** `multi_granularity_pipeline.py:697-715`, `data_pipeline.py:367-384`.
- **Verified:** Out-of-range positive index → numpy raises IndexError (loud, OK). Negative index → silent wrap (e.g. `feature_idx=-1` returns last feature without warning). Not the silent disaster the agent suggested — only the negative-index path is dangerous.
- **Severity downgrade to MINOR.** Action: explicit `if not 0 <= feature_idx < len(stats["mean"]): raise IndexError(...)`.

### M8. ❓ ~85% code duplication: `data_pipeline.py` ↔ `multi_granularity_pipeline.py`
- **Where:** Whole files.
- **Impact:** Future bug fixes will be applied to one and forgotten in the other. The crypto-experiment bug history (BUG-001..007) is exactly this pattern playing out — easier to argue for dedup *now*, before another bug surfaces.
- **Action:** **Defer** to post-merge cleanup, OR commit to dedup now. Not a publication blocker if we're confident both are correct today, but it raises the cost of every future fix.

### M9. ✅ Missing distributional config coverage in `tests/test_model_defaults.py`
- **Where:** `tests/test_model_defaults.py` (430 lines, BUG-007 regression suite).
- **Impact:** Tests cover lstm/conv/kernel/hidden/attention defaults but **zero** assertions for `use_distributional`, `distribution_type`, `quantiles`, `crossing_penalty_weight`. The B1 mismatch above wasn't caught precisely because of this gap.
- **Action:** Add distributional default tests, including the dataclass-vs-CLI consistency check from B1.

---

## MINOR (track, fix opportunistically)

- **m1.** ❓ `multi_granularity_attention.py` line ~301: misleading comment ("outputs (batch, horizon * output_dim)" but actual is per-step). Cleanup.
- **m2.** ✅ **FIXED** — `l2_reg` added to `AttentionHead.get_config()` while in for M5.
- **m3.** ❓ `continuous_rnn.py:204`: `len(train_dataset)` will raise on `tf.data.Dataset` (no `__len__`). May not have been hit in tests.
- **m4.** ❓ `config.py`: no validation that `quantiles` are sorted / in `[0,1]`.
- **m5.** ❓ `data_loaders/hdf5_loader.py`: `glob('*.h5')` misses uppercase `.H5`; no symlink-loop guard.
- **m6.** ❓ `utils/data_sampling.py:279-331`: `stratified_years` migration warning incomplete — old config produces cryptic TypeError.
- **m7.** ❓ `multi_granularity_attention.py`: hardcoded quantile defaults `[0.1, 0.25, 0.5, 0.75, 0.9]` (BUG-007 spirit; centralize in config).
- **m8.** ✅ **FIXED** — covered by B3.
- **m9.** ❓ `evaluation/multistep.py`: docstring should explicitly state caller is responsible for matching normalization state between predictions and ground truth (per the rejected M3 concern — agent's worry was unfounded but documenting it costs nothing).
- **m10.** ❓ Asymmetric CLI surface for model architecture: `--lstm-units` and `--hidden-units` exist but `--conv-filters`, `--kernel-sizes`, `--kernel-size`, `--attention-dim`, `--l2-regularization`, `--recurrent-dropout`, `--pool-size` have no CLI flag. Discovered during B1 audit. Not a correctness bug — these can be passed via YAML config — but worth deciding before publication whether the CLI should expose them.

---

## Documentation Gaps

- **D1.** `docs/bugfixes/` only contains BUG-001 and BUG-002 docs. **BUG-003, BUG-005, BUG-006, BUG-007 exist only as commit messages.** Three other unnumbered bug fixes (dropout degradation, restore_best_checkpoint, pipeline memory) also lack docs.
- **D2.** `BUG-004` is missing from the sequence — was it skipped, renamed, or rolled into something else? Should be documented or the numbering should be cleaned up.
- **D3.** `BUG-007-LSTM-hidden-units.md` is at repo root instead of in `docs/bugfixes/`.

**Action:** Either (a) write the missing bug docs (8 of them), (b) drop the doc convention and rely on commit messages, or (c) consolidate into a single `BUGFIX_LOG.md`. Pick one before publication.

---

## Coverage Gaps Summary (consolidated from agent reports)

These are missing tests, not failing tests:

1. Save/load round-trip for models with `dropout_rate=0` (M5).
2. `restore_best_checkpoint` actually restoring best (not latest) when val degrades after best epoch (M1).
3. Distributional config defaults (M9 / B1).
4. Cross-granularity leakage at split boundary with synchronized forward fill (B4).
5. Stratified+kfold combination behavior — fail loudly or work correctly, but tested (B5).
6. Autoregressive prediction with denormalization, end-to-end (M3).
7. PER circular-buffer overwrite past capacity (M4).
8. GRAD early stopping consistency between weighted training metric and selection metric (M2).
9. Config save/load round-trip — `base.py:get_config()` getattr would fail silently here (B2).
10. HDF5 loader with malformed/truncated files.
11. Denormalize with out-of-range `feature_idx` (M7).

---

## Strengths Worth Calling Out

Per the agents:
- BUG-001 and BUG-002 fixes are solid and well-tested.
- PER `SumTree` implementation is correct (per-priority sampling, parent index math, leaf mapping).
- GRAD importance sampling is correctly applied to metrics (BUG-003 fix).
- Dataclass-based centralized defaults in `config.py` are a clean structure.
- Memory-management pattern in `multi_granularity_pipeline.py` (explicit `del`, `gc.collect()`, wrap-then-delete) is defensive.
- Split-before-compute pattern in both pipelines correctly prevents test-set leakage into training granularity computation.

---

## Status (post-fix session, 2026-04-29)

### ✅ Done — fixed and committed (pending test-suite confirmation in Docker)

- **B1** — `crossing_penalty_weight` aligned: `config.py:566` CLI default raised from `0.1` → `1.0` to match `ModelConfig.crossing_penalty_weight=1.0`. Regression test added (`test_cli_and_dataclass_distributional_defaults_match`); passes on host without TF.
- **B2** — `models/base.py:53-57` `get_config()` rewritten to use direct attribute access. No more silent `getattr(..., None)` fallbacks.
- **B3** — `models/lstm.py:259-260` GRU class now reads `config.model.lstm_units` and `config.model.recurrent_dropout` directly. Hardcoded `[64, 32]` and `0.0` shadow defaults removed.
- **M4** — `training/per.py:267-273` PER buffer now raises `IndexError` on out-of-range `data_idx` (both negative and overflow). No more silent index wrap.
- **M5** — `models/multi_granularity_attention.py:374-379` raw lambda replaced with `None` + call-site guard at line 416-418. Matches the conditional-creation pattern from commit `78216bf`. **Bonus fix:** `l2_reg` added to `AttentionHead.get_config()` (m2).
- **M6** — `models/multi_granularity_attention.py:244-250` now validates that `inputs` dict covers all expected granularities, raising descriptive `ValueError` listing missing keys.
- **M7** — `denormalize()` in both `multi_granularity_pipeline.py:707-714` and `data_pipeline.py:381-385` now bounds-check `feature_idx` and raise `IndexError` on out-of-range (including negative indices that would otherwise wrap silently).
- **M9** — `tests/test_model_defaults.py` extended with `TestDistributionalDefaults` class: 6 new test methods covering `use_distributional`, `distribution_type`, `quantiles` (default + independence), `crossing_penalty_weight`, and the **CLI-vs-dataclass consistency regression for B1**.
- **M1** — `trainer.py:855-867` `restore_best_checkpoint` now has a docstring explaining the fallback condition is benign. Severity downgraded; no test added (the fallback is benign by analysis).

### Bonus minor caught during fix session

- **m10** — Asymmetric CLI surface: BUG-007 added `--lstm-units` and `--hidden-units` but no CLI flags exist for `--conv-filters`, `--kernel-sizes`, `--attention-dim`, `--l2-regularization`, `--recurrent-dropout`, `--pool-size`. Tracked as minor; decision needed before publication.

### ❌ Verified false (no action taken)

- "reset_state typo", **B4** (cross-split forward fill), **B5** (stratified+kfold), **M2** (GRAD early stopping), **M3** (multistep normalization).

### Deferred

- **M8** — pipeline duplication between `data_pipeline.py` and `multi_granularity_pipeline.py` (~85% overlap). Large refactor; should land post-merge with its own dedicated PR.
- **m1, m3, m4, m5, m6, m7, m9, m10** — track for the test-coverage-audit pass (Step 3) or a final cleanup commit.

### Decisions still open

- **D1–D3** — bug-fix doc convention. Pick one: (a) write missing docs (BUG-003, 005, 006, 007 + 4 unnumbered), (b) drop convention and rely on commits, (c) consolidate to a single `BUGFIX_LOG.md`. Recommendation: (c) — lowest friction, easiest to keep current.

---

## Files Modified (this session)

```
config.py                                +1  -1   (B1)
data_pipeline.py                         +5  -0   (M7)
models/base.py                           +3  -3   (B2)
models/lstm.py                           +2  -4   (B3)
models/multi_granularity_attention.py    +20 -3   (M5, M6, m2)
multi_granularity_pipeline.py            +6  -0   (M7)
tests/test_model_defaults.py             +65 -0   (M9 + B1 regression)
trainer.py                               +6  -0   (M1 doc)
training/per.py                          +7  -3   (M4)
```

Total: 9 files, +115 / -14 lines.

---

## Validation

- ✅ All 8 modified source files parse cleanly (Python `ast.parse`).
- ✅ B1 regression test passes on host without TF.
- ⏳ Full test suite must run inside Docker (per project workflow, `docker compose exec tsforecastertraining python3 run_unit_tests.py`). User to run when next at the workstation.

---

## What's Next

Code review pass 1 (bug-fix touchpoints) is **complete**. Proceed to:
- Step 3: Test coverage audit (scheduled next per the publication roadmap)
- Optional: address D1/D2/D3 doc convention as a small cleanup before Step 3
- Optional: address the trust-the-agent items (m1, m3, m4, m5, m6, m7, m9, m10) as a final mop-up before merge
