# RSS Initial Training Experiment

**Date**: 2025-11-30
**Goal**: Test MLP and Attention models with Uniform and GRAD training schemes on RSS boat data
**Duration**: Estimated 4-8 hours total

---

## Experiment Configuration

### Models to Test
1. **MLP** (Multi-Layer Perceptron)
   - Hidden units: [64, 32]
   - Activation: Leaky ReLU (best from paper)
   - Dropout: 0.1

2. **Attention** (Single-head attention)
   - Attention dim: 64
   - Hidden units: [32]
   - Activation: Leaky ReLU
   - Dropout: 0.1

### Training Schemes
1. **Uniform**: Standard uniform sampling (baseline)
2. **GRAD**: Gradient-based sampling
   - Superbatch size: 256
   - Batch size: 64

### Data Configuration (from RSS paper)

**Source**: `/home/nol/Data/bibliothèque/These_Home/Workspace/rss_boat_paper/rss-kingfisher-drone/data/datasets_401/170303/final_data.h5`

**Parameters**:
- Sequence length: 16 timesteps (from paper)
- Forecast horizon: 1 step (single-step prediction)
- Input features: 5 (vx, vy, ωz, u1, u2) - boat velocities + turbine commands
- Output features: 3 (vx, vy, ωz) - predict velocities only
- Train/val/test split: 70/20/10

**Training Parameters**:
- Batch size: 64 (matches paper)
- Epochs: 100 (with early stopping patience=20)
- Learning rate: 0.001
- Optimizer: Adam
- Loss: MSE

---

## Experiment Matrix

| Experiment | Model | Scheme | Run | Total |
|------------|-------|--------|-----|-------|
| rss_mlp_uniform | MLP | Uniform | 1 | 1 |
| rss_mlp_grad | MLP | GRAD | 1 | 1 |
| rss_attn_uniform | Attention | Uniform | 1 | 1 |
| rss_attn_grad | Attention | GRAD | 1 | 1 |
| **Total** | **2 models** | **2 schemes** | **1 run each** | **4 experiments** |

**Note**: Starting with 1 run per configuration. If results are good, can expand to 3 runs for statistical significance (as in paper).

---

## Execution Plan

### Phase 1: Data Preparation (30 min)
1. ✅ Locate boat data: `/home/nol/Data/bibliothèque/These_Home/Workspace/rss_boat_paper/`
2. ❌ Copy/link data to Forcast data directory
3. ❌ Create HDF5 data loader for boat data
4. ❌ Verify data shape and features match expectations
5. ❌ Test data loading in quick Python script

### Phase 2: Quick Validation (15 min)
Run 1 experiment for 2-3 epochs to validate:
- Data loading works
- Model builds correctly
- Training loop runs
- Metrics pushed to Pushgateway
- Grafana displays data

**Command**:
```bash
docker compose exec forcasttraining python3 train.py \
  --source-type h5 \
  --product boat_170303 \
  --model MLP \
  --hidden-units 64 32 \
  --activation lrelu \
  --epochs 3 \
  --batch-size 64 \
  --experiment-name rss_validation_test
```

### Phase 3: Full Experiment Runs (4-8 hours)

#### Experiment 1: MLP + Uniform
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

#### Experiment 2: MLP + GRAD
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

#### Experiment 3: Attention + Uniform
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

#### Experiment 4: Attention + GRAD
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

---

## Metrics to Collect

### Per Experiment
1. **Training metrics** (via Prometheus/Grafana):
   - Training loss over epochs
   - Validation loss over epochs
   - Best validation loss
   - Training time per epoch
   - Total training time

2. **Power consumption** (via Prometheus/Grafana):
   - Total energy (kWh)
   - Average GPU power
   - Average CPU power

3. **Final evaluation** (via trainer):
   - Test loss (MSE)
   - Test MAE
   - Single-step prediction accuracy

### Comparison Table
| Model | Scheme | Val Loss | Test Loss | Test MAE | Time (min) | Energy (kWh) |
|-------|--------|----------|-----------|----------|------------|--------------|
| MLP | Uniform | ? | ? | ? | ? | ? |
| MLP | GRAD | ? | ? | ? | ? | ? |
| Attention | Uniform | ? | ? | ? | ? | ? |
| Attention | GRAD | ? | ? | ? | ? | ? |

---

## Success Criteria

1. ✅ All 4 experiments complete without errors
2. ✅ Validation loss decreases over training (learning happens)
3. ✅ GRAD performs better than Uniform (expected from paper)
4. ✅ Metrics visible in Grafana during training
5. ✅ Power consumption tracked throughout
6. ✅ Results reproducible (can resume from checkpoint)

---

## Next Steps After Completion

1. **Analyze results**: Compare Uniform vs GRAD performance
2. **Validate against paper**: Check if trends match RSS paper findings
3. **Expand experiments**: Add more model variants (LSTM, GRU, CNN)
4. **Statistical significance**: Run 3 times per configuration
5. **Multi-step prediction**: Test 5-step forecast horizon

---

## Implementation Checklist

### Before Starting
- [ ] Boat data accessible to Docker container
- [ ] HDF5 data loader implemented
- [ ] Data pipeline tested with boat data
- [ ] Leaky ReLU activation available in models
- [ ] GRAD training scheme working

### During Experiments
- [ ] Monitor Grafana dashboard
- [ ] Check Prometheus for metrics
- [ ] Verify checkpoints saving
- [ ] Track experiment status in database

### After Completion
- [ ] Export metrics from Prometheus
- [ ] Generate comparison plots
- [ ] Document findings
- [ ] Plan next experiment batch
