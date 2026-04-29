# Code Review Pass 2 — Findings Inventory

Source: parallel agent reviews of trainer.py, config.py, models/distributional/, multi_granularity_pipeline.py.

Status legend: 🟥 unverified-high · 🟧 unverified-medium · 🟨 unverified-low · ✅ verified · ❌ rejected · 🔧 fixed

---

## High-priority (publication-grade)

| ID | File | Status | Summary |
|---|---|---|---|
| MGP-B1 | multi_granularity_pipeline.py:412-426, 631-635 | 🟥 | **Look-ahead leak**: coarse bars built with `label='left'` then forward-filled assign future content to past base timestamps |
| MGP-B3 | multi_granularity_pipeline.py:457-473 | 🟧 | Per-split coarse-bar resampling boundary mismatch (norm stats themselves OK) |
| DIST-1 | models/distributional/multistep.py:90-104 | 🟥 | Independent multi-step predictor returns identical predictions for every horizon — input never shifted |
| DIST-2 | models/distributional/quantile.py:548-571 | 🟥 | CRPS approximation integrates wrong quantity (Brier-like over τ instead of `2·E[pinball]`) — units wrong |
| DIST-3 | models/distributional/multistep.py:326-328 | 🟥 | `tfp.stats.percentile(...)` referenced but `tfp` never imported; `'tfp' in dir()` always False — silent None |
| TRAINER-1 | trainer.py:840 | 🟥 | `prepare_for_finetuning` hardcodes Adam regardless of `config.training.optimizer` |
| TRAINER-2 | trainer.py:846-853 | 🟥 | `prepare_for_finetuning` rebuilds `self.checkpoint` but not `self.checkpoint_manager` — state divergence |
| TRAINER-5 | trainer.py:362-380 | 🟧 | Random state save/restore drops position+gauss state; reproducibility claim partial |

## Medium-priority

| ID | File | Status | Summary |
|---|---|---|---|
| CONFIG-B1 | config.py:708-718 | 🟧 | CLI omits `--recurrent-dropout`, `--l2-regularization` |
| CONFIG-B2 | config.py:533-545 | 🟧 | CLI omits `--conv-filters`, `--kernel-size`, `--pool-size`, `--kernel-sizes`, `--attention-dim` |
| CONFIG-B3 | config.py:719-740 | 🟧 | CLI omits 12 TrainingConfig fields (incl. transfer-learning) |
| CONFIG-B4 | config.py:660-668, 741 | 🟧 | CLI omits `--tensorboard-dir`, `--save-best-only` |
| CONFIG-B5 | config.py:686-707 | 🟧 | CLI omits multi-granularity DataConfig fields |
| CONFIG-B7 | config.py:380-387 | 🟧 | `from_dict` raises on unknown keys (no schema migration) |
| CONFIG-B8 | config.py:256-301 | 🟧 | `_validate()` skips: kfold idx range, target_columns ⊆ features, granularity↔steps cross-check, ratio bounds |
| CONFIG-B10 | config.py:172 vs 268-269 | 🟧 | `per_epsilon`: dataclass `1e-7`, `_validate` fallback `1e-6` (10× disagreement, dead branch) |
| CONFIG-B11 | config.py:275-279 | 🟧 | `_validate` doesn't enforce `superbatch_size >= batch_size` |
| CONFIG-B9 | config.py:39-40, 449-454 | 🟨 | `target_column` deprecated but no `DeprecationWarning` |
| TRAINER-3 | trainer.py:528-529, 585-586 | 🟧 | `metric.reset_states()` deprecated; broken in TF 2.16+ |
| TRAINER-4 | trainer.py:719 | 🟨 | `best_val_mae` passed `None` on non-best epochs — possible DB overwrite |
| DIST-5 | models/distributional/quantile.py:92-102 | 🟧 | `enforce_monotonicity`: softplus(0)≈0.693 forces unconditional positive gap |
| DIST-6 | models/distributional/quantile.py:493-507 | 🟧 | `crossing_penalty` is a no-op when `enforce_monotonicity=True` (the default) — Pass-1 bumped its weight to 1.0 for nothing |
| DIST-7 | models/distributional/quantile.py:417-439 | 🟨 | CDF interpolation outside [q_min, q_max] silently clipped |
| DIST-8 | models/distributional/wrappers.py:362-418 | 🟧 | Factory only supports quantile; docs advertise Categorical/MDN/Evidential |
| DIST-4 | models/distributional/base.py:151-167 | 🟨 | CVaR has dead `masked_samples` line; sign convention undocumented |
| MGP-B4 | multi_granularity_pipeline.py:697-721 | 🟨 | `denormalize` only handles single-feature output |
| DIST-test | tests/test_distributional_e2e.py:167-169 | 🟨 | Hardcoded q-indices `[0,2,4]` couple to a specific quantile list |

## Low-priority / Style / Suspect patterns

(See agent reports for full lists. Defer to Pass 4 hygiene sweep.)

- TRAINER getattr fallbacks (BUG-007 family) for ~10 `enable_*` / scheduling fields
- TRAINER bare `except Exception` swallowing init errors (Prometheus, exp tracking)
- TRAINER `hash(str(config))` non-stable across processes
- TRAINER signal handlers installed in `__init__`
- TRAINER `optimizer.learning_rate.numpy()` breaks with LR schedules
- CONFIG `convert_to_paths` inner function defined but unused (dead code)
- CONFIG argparse `--features auto` branch unreachable
- DIST `hidden_units=64/128` hardcoded in 3 wrapper factories
- DIST `Lambda(lambda x: x)` overrides relying on private attribute names of model classes
- DIST autoregressive multi-step loops `n_samples` in Python
- MGP `base_granularity = granularities[0]` assumes finest-first ordering, no validation
- MGP empty `granularities` list crashes with ungraceful `ValueError`
- MGP asymmetric API: `_load_from_database` doesn't support stratified sampling

---

## Verification plan

1. MGP-B1 (data leakage) — verify by tracing pandas resample defaults + reindex
2. DIST-1, DIST-3 (broken multistep code paths) — verify by file reads
3. TRAINER-1, TRAINER-2 (finetune optimizer/checkpoint divergence) — verify
4. CONFIG desync inventory — verify each claimed missing CLI flag against actual argparse + dataclass defaults

Anything that survives verification gets a fix. Lower-priority items defer to Pass 3/4.

---

## Resolution status (post-batch-1 + batch-2)

### Verified + fixed (batch 1)
- MGP-B1, DIST-1, DIST-3, TRAINER-1, TRAINER-2, DIST-6 (doc clarification)

### Verified + fixed (batch 2 — this commit)
- TRAINER-3: `metric.reset_states()` → `reset_state()` (TF 2.16+ API)
- TRAINER-5: random-state save/restore now persists full numpy state tuple,
  Python `random.getstate()`, and TF global generator state (best-effort).
  Previous version reconstructed numpy state from hardcoded constants.
- CONFIG-B7: `from_dict` filters unknown keys with warning instead of crashing
- CONFIG-B8 (partial): `_validate` now checks k-fold idx ranges, target_columns ⊆ features, multi-granularity keys cross-check
- CONFIG-B9: `target_column` deprecation warning; mutual exclusion with `target_columns`
- CONFIG-B10: removed dead `per_epsilon is None` branch (10× value disagreement)
- CONFIG-B11: enforce `superbatch_size >= batch_size` for GRAD
- CONFIG-B1 (partial): added `--recurrent-dropout`, `--l2-regularization` CLI flags + ModelConfig wiring
- DIST-2: replaced incorrect CRPS approximation (was Brier-over-τ in
  probability units²) with the Gneiting–Raftery pinball integral
  estimator, `CRPS = 2·∫₀¹ pinball(y, Q(τ), τ) dτ`. Correct units (y).
- DIST-7: docstring note on CDF clipping outside the predicted quantile envelope
- DIST-8: package docstring trimmed to reflect that only `quantile` is implemented
- 7 new regression tests in `tests/test_model_defaults.py::TestConfigValidation`

### Deferred (low-priority / scope)
- DIST-5: softplus(0)≈0.693 monotone bias (design choice; would change model behavior)
- CONFIG-B2/B3/B4/B5: full CLI surface expansion — many small flags, deferred for a focused future pass
- All TRAINER `getattr` (BUG-007 family) and bare-except patterns
- All MGP "Suspect patterns" (S1–S5)
- Style/nitpicks across all four targets — Pass 4 (hygiene)
