# Next Steps for RSS Experiment Reproduction

**Date**: 2025-12-03
**Current Status**: Phase 4 Complete, Experiment 1 (validation) Complete
**Blocker**: GPU memory issue on large datasets

---

## Critical Path: Run Full Experiments

### Step 1: Run First Full Experiment

**Note**: ✅ GPU memory issue already resolved with RSS boat dataloader implementation.

**Experiment**: MLP + Uniform (100 epochs)

**Command**:
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model MLP \
  --hidden-units 64 32 \
  --activation lrelu \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --patience 20 \
  --training-scheme uniform \
  --experiment-name rss_mlp_uniform_run0
```

**Expected Duration**: ~5.5 hours (200s/epoch × 100 epochs / 3600)

**Monitoring**:
- Grafana: http://localhost:3001/d/forcast (power, loss, MAE)
- TensorBoard: `tensorboard --logdir logs/tensorboard`
- Logs: `tail -f logs/rss_mlp_uniform_run0.log`

**Success Criteria**:
- Training completes without OOM errors
- Validation loss decreases over time
- Early stopping triggers (or reaches 100 epochs)
- Best checkpoint saved
- Test metrics calculated
- Visualizations generated

---

## Step 3: Run Second Experiment (GRAD Comparison)

**Experiment**: MLP + GRAD (100 epochs)

**Command**:
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model MLP \
  --hidden-units 64 32 \
  --activation lrelu \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --patience 20 \
  --training-scheme grad \
  --superbatch-size 256 \
  --experiment-name rss_mlp_grad_run0
```

**Expected Duration**: ~6-7 hours (GRAD is slower due to gradient computation)

**Comparison Questions**:
- Does GRAD achieve lower test loss than Uniform?
- Does GRAD converge faster (fewer epochs to best model)?
- Is the training time overhead worth the performance gain?

---

## Step 4: Complete Initial Experiment Matrix

### Experiment 3: Attention + Uniform
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model Attention \
  --attention-dim 64 \
  --hidden-units 32 \
  --activation lrelu \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --patience 20 \
  --training-scheme uniform \
  --experiment-name rss_attn_uniform_run0
```

### Experiment 4: Attention + GRAD
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model Attention \
  --attention-dim 64 \
  --hidden-units 32 \
  --activation lrelu \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --patience 20 \
  --training-scheme grad \
  --superbatch-size 256 \
  --experiment-name rss_attn_grad_run0
```

**Total Time for 4 Experiments**: ~22-24 hours (can run overnight/weekend)

---

## Step 5: Analyze and Compare Results

### Generate Comparison Report

Create script: `compare_experiments.py`

```python
#!/usr/bin/env python3
"""
Compare multiple experiments and generate report.
"""

from experiment_manager import ExperimentManager

manager = ExperimentManager()

experiments = [
    'rss_mlp_uniform_run0',
    'rss_mlp_grad_run0',
    'rss_attn_uniform_run0',
    'rss_attn_grad_run0'
]

# Get all experiments
results = []
for exp_name in experiments:
    exp = manager.get_experiment(exp_name)
    if exp and exp.status == 'completed':
        results.append({
            'name': exp_name,
            'model': exp.model_type,
            'scheme': exp.training_scheme,
            'test_loss': exp.best_val_loss,
            'test_mae': exp.best_val_mae,
            'epochs': exp.current_epoch,
            'duration': (exp.end_time - exp.start_time).total_seconds() / 3600
        })

# Print comparison table
print("\n" + "="*80)
print("RSS EXPERIMENT COMPARISON")
print("="*80)
print(f"{'Experiment':<30} {'Model':<10} {'Scheme':<8} {'Test Loss':<12} {'Test MAE':<12} {'Epochs':<8} {'Time (h)':<10}")
print("-"*80)

for r in sorted(results, key=lambda x: x['test_loss']):
    print(f"{r['name']:<30} {r['model']:<10} {r['scheme']:<8} "
          f"{r['test_loss']:<12.6f} {r['test_mae']:<12.6f} "
          f"{r['epochs']:<8} {r['duration']:<10.2f}")

print("="*80)

# Calculate improvements
mlp_uniform = next(r for r in results if 'mlp_uniform' in r['name'])
mlp_grad = next(r for r in results if 'mlp_grad' in r['name'])

improvement = ((mlp_uniform['test_loss'] - mlp_grad['test_loss']) / mlp_uniform['test_loss']) * 100

print(f"\nGRAD Improvement over Uniform (MLP): {improvement:.2f}%")
```

### Metrics to Compare

| Metric | MLP Uniform | MLP GRAD | Attention Uniform | Attention GRAD |
|--------|-------------|----------|-------------------|----------------|
| Test Loss (MSE) | ? | ? | ? | ? |
| Test MAE | ? | ? | ? | ? |
| Training Time (h) | ? | ? | ? | ? |
| Epochs to Best | ? | ? | ? | ? |
| Energy Used (kWh) | ? | ? | ? | ? |
| GRAD Improvement | - | ? % | - | ? % |

---

## Step 6: Expand to LSTM/GRU (High Priority)

Based on RSS paper, LSTM and GRU should outperform MLP and Attention on sequential boat dynamics.

### Experiment 5: LSTM + Uniform
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model LSTM \
  --lstm-units 64 32 \
  --activation tanh \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --patience 20 \
  --training-scheme uniform \
  --experiment-name rss_lstm_uniform_run0
```

### Experiment 6: LSTM + GRAD
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model LSTM \
  --lstm-units 64 32 \
  --activation tanh \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --patience 20 \
  --training-scheme grad \
  --superbatch-size 256 \
  --experiment-name rss_lstm_grad_run0
```

### Experiment 7: GRU + Uniform
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model GRU \
  --lstm-units 64 32 \
  --activation tanh \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --patience 20 \
  --training-scheme uniform \
  --experiment-name rss_gru_uniform_run0
```

### Experiment 8: GRU + GRAD
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model GRU \
  --lstm-units 64 32 \
  --activation tanh \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --patience 20 \
  --training-scheme grad \
  --superbatch-size 256 \
  --experiment-name rss_gru_grad_run0
```

**Total: 8 experiments × ~5.5 hours = ~44 hours runtime**

---

## Step 7: Multi-Run Validation (Statistical Significance)

For scientific rigor, run each configuration 3 times with different random seeds:

```bash
for seed in 42 123 456; do
  docker compose exec forcasttraining python3 train.py \
    --source-type h5 \
    --product boat_170303 \
    --model MLP \
    --hidden-units 64 32 \
    --epochs 100 \
    --training-scheme uniform \
    --seed $seed \
    --experiment-name rss_mlp_uniform_run${seed}
done
```

**Total: 8 configs × 3 runs = 24 experiments × ~5.5 hours = ~132 hours (5.5 days)**

**Recommendation**: Start with single runs, only do multi-run if results are promising.

---

## Alternative: Subset Testing First

If time is limited, test on smaller dataset first:

### Create 10% Subset
```python
# In data_sources.py RSSBoatDataSource
def load_subset(self, fraction=0.1):
    """Load only a fraction of data for quick testing."""
    data = self.load_data()
    n_samples = int(len(data) * fraction)
    return data[:n_samples]
```

**Benefits**:
- Faster iteration (experiments finish in ~30 min instead of 5.5h)
- Validate pipeline thoroughly
- Test multiple hyperparameters quickly
- Scale to full dataset once confident

**Drawback**: Results not directly comparable to RSS paper

---

## Decision Point

You need to decide:

1. **Run full experiments now?** (RECOMMENDED)
   - Time: 22-44 hours runtime (memory issue already fixed)
   - Result: Directly comparable to RSS paper
   - Risk: Long runtime if something goes wrong

2. **Implement subset testing first?**
   - Time: 1-2 hours to implement + 2-4 hours runtime
   - Result: Fast validation, not comparable to paper
   - Benefit: Can test many configs quickly

3. **Implement scheduling system (Phases 5-6) first?**
   - Time: 14 hours development + testing
   - Result: Automated overnight/weekend runs
   - Benefit: Unattended execution, better resource utilization

---

## Recommended Path

**Immediate (Today)**:
1. ✅ GPU memory issue already fixed with boat dataloader
2. Start first full experiment: MLP + Uniform (5.5 hours overnight)

**Tomorrow**:
1. Analyze overnight results
2. If successful, queue 3 more experiments:
   - MLP + GRAD (overnight 1)
   - Attention + Uniform (overnight 2)
   - Attention + GRAD (overnight 3)

**Week 1 Goal**: Complete 4 initial experiments + analysis

**Week 2 Goal**: Add LSTM/GRU (4 more experiments)

**Week 3 Goal**: Multi-run validation OR implement scheduling system

---

## Questions to Answer Next

1. **Do our results match RSS paper trends?**
   - Need to find exact numbers from RSS-2020 paper
   - Compare MLP vs LSTM vs Attention performance
   - Verify GRAD improves over Uniform

2. **Is the feature set difference significant?**
   - We have 4 features, paper has 5
   - We predict 2 outputs, paper predicts 3
   - Does this affect comparability?

3. **Should we implement multi-step prediction?**
   - RSS paper tests 20-step trajectories
   - Currently we only do 1-step
   - More complex but more complete comparison

4. **Is scheduling system worth implementing?**
   - 14 hours development time
   - Saves manual intervention on 100+ hour runs
   - Enables overnight/weekend automation

---

## Success Metrics

**Minimum Viable**:
- [ ] Fix GPU memory issue
- [ ] Complete 4 experiments (MLP/Attention × Uniform/GRAD)
- [ ] GRAD shows improvement over Uniform
- [ ] Results documented and compared

**Target**:
- [ ] All above + LSTM/GRU experiments (8 total)
- [ ] Results match RSS paper trends
- [ ] Statistical analysis completed
- [ ] Comparison report generated

**Stretch**:
- [ ] Multi-run validation (3 runs each)
- [ ] Multi-step prediction (20-step trajectories)
- [ ] Scheduling system implemented
- [ ] Full RSS model search (15+ model variants)

---

## Files to Create/Modify

### Immediate
- [ ] `compare_experiments.py` - Comparison script
- [ ] `docs/RSS_RESULTS.md` - Results documentation

### Future
- [ ] `experiment_scheduler.py` - Scheduling system
- [ ] `experiment_cli.py` - Enhanced CLI
- [ ] `multi_step_evaluation.py` - Trajectory evaluation
