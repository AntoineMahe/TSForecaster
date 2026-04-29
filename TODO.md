# TSForecaster — Publication Readiness Roadmap

**Last Updated**: 2026-04-29
**Project Status**: Stabilization — preparing `develop` → `main` merge for publication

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

### 3. Test coverage audit — 🔜 NEXT

- [ ] Run the full suite under Docker; record pass/fail/skip counts
- [ ] Generate coverage report (line + branch) for `models/`, `training/`, `data/`, `visualization/`
- [ ] Identify gaps in BUG-fix areas — these MUST have regression tests
- [ ] Flag any test marked skip/xfail and decide: fix or remove
- [ ] Add missing tests where coverage is thin
- [ ] Re-run, confirm green

**Deliverable:** coverage report + new regression tests

---

### 4. Tutorial example (Google TS-prediction style)

A single end-to-end runnable notebook/script that a newcomer can follow:
- [ ] Pick the dataset (synthetic or one of the real ones — keep it self-contained)
- [ ] Walk through: load → prepare → train → evaluate → visualize
- [ ] Show at least one model and one training scheme
- [ ] Brief narrative explaining each step
- [ ] Make it the landing example in the README

**Deliverable:** `examples/tutorial.ipynb` (or `.py`) + README link

---

### 5. Reproduce the earlier benchmark paper — 🎯 BIGGEST STEP

Hard publication gate. Data was recovered from Bahamut storage.

- [ ] Locate and inventory the recovered paper data (HDF5 files, splits, preprocessing scripts)
- [ ] Document the original paper's experimental setup (models, schemes, hyperparams, metrics)
- [ ] Identify any framework gaps (architectures/schemes used in paper but not in current repo)
- [ ] Define success criteria (e.g. match published results within X%)
- [ ] Build a reproduction harness: configs + run script + metric comparison
- [ ] Run reproduction; iterate on discrepancies
- [ ] Write `PAPER_REPRODUCTION_REPORT.md` documenting matches and any unexplained gaps

**Deliverable:** reproduction harness + report demonstrating scientific validity

**Note:** Plan this carefully when reached. May expose framework bugs (history suggests it will), which loops back to steps 2–3.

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
