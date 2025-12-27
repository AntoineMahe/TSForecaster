# Forcast Model Benchmark Report

**Generated**: 2025-11-27 23:37:45
**Benchmark Date**: 20251127_223624
**Total Benchmarking Time**: 22.63 minutes

---

## Benchmark Configuration

```
Epochs: 50
Batch Size: 32
Learning Rate: 0.001
Sequence Length: 12
Forecast Horizon: 1
```

**Models Tested**: Attention, GRU, LSTM, MLP, MultiHeadAttention, RNN
**Datasets**: easy, hard, medium

---

## Results: EASY Dataset

| Rank | Model | Test Loss | Test MAE | Val Loss | Train Time | Time/Epoch |
|------|-------|-----------|----------|----------|------------|------------|
| 1 | LSTM | 0.000567 | 0.019123 | 0.000552 | 105.55s | 2.111s |
| 2 | GRU | 0.000663 | 0.020202 | 0.000647 | 100.08s | 2.002s |
| 3 | MultiHeadAttention | 0.000759 | 0.021716 | 0.000746 | 76.05s | 1.521s |
| 4 | Attention | 0.000779 | 0.021941 | 0.000779 | 40.98s | 0.820s |
| 5 | RNN | 0.000845 | 0.023349 | 0.000854 | 167.24s | 3.345s |
| 6 | MLP | 0.001072 | 0.026014 | 0.001084 | 27.44s | 0.549s |

**Winner**: LSTM (Test Loss: 0.000567, MAE: 0.019123)

---

## Results: HARD Dataset

| Rank | Model | Test Loss | Test MAE | Val Loss | Train Time | Time/Epoch |
|------|-------|-----------|----------|----------|------------|------------|
| 1 | MLP | 0.008087 | 0.073065 | 0.006218 | 15.02s | 0.300s |
| 2 | Attention | 0.010891 | 0.083751 | 0.010221 | 40.08s | 0.802s |
| 3 | GRU | 0.011700 | 0.087872 | 0.005856 | 92.93s | 1.859s |
| 4 | LSTM | 0.019161 | 0.113124 | 0.007214 | 52.48s | 1.050s |
| 5 | MultiHeadAttention | 0.059772 | 0.200135 | 0.011898 | 45.18s | 0.904s |
| 6 | RNN | 0.113764 | 0.289730 | 0.014380 | 106.13s | 2.123s |

**Winner**: MLP (Test Loss: 0.008087, MAE: 0.073065)

---

## Results: MEDIUM Dataset

| Rank | Model | Test Loss | Test MAE | Val Loss | Train Time | Time/Epoch |
|------|-------|-----------|----------|----------|------------|------------|
| 1 | MLP | 0.003325 | 0.046360 | 0.002562 | 25.34s | 0.507s |
| 2 | GRU | 0.007630 | 0.068479 | 0.004224 | 68.36s | 1.367s |
| 3 | MultiHeadAttention | 0.017004 | 0.094153 | 0.005506 | 46.66s | 0.933s |
| 4 | Attention | 0.017733 | 0.111798 | 0.004733 | 26.28s | 0.526s |
| 5 | LSTM | 0.020040 | 0.121998 | 0.007313 | 106.36s | 2.127s |
| 6 | RNN | 0.103327 | 0.277254 | 0.013342 | 195.19s | 3.904s |

**Winner**: MLP (Test Loss: 0.003325, MAE: 0.046360)

---

## Overall Rankings

### By Accuracy (Average Test Loss)

| Rank | Model | Avg Test Loss | Avg Test MAE | Avg Train Time |
|------|-------|---------------|--------------|----------------|
| 1 | MLP | 0.004161 | 0.048480 | 22.60s |
| 2 | GRU | 0.006664 | 0.058851 | 87.12s |
| 3 | Attention | 0.009801 | 0.072497 | 35.78s |
| 4 | LSTM | 0.013256 | 0.084748 | 88.13s |
| 5 | MultiHeadAttention | 0.025845 | 0.105335 | 55.97s |
| 6 | RNN | 0.072645 | 0.196778 | 156.19s |

### By Training Speed

| Rank | Model | Avg Train Time | Relative Speed |
|------|-------|----------------|----------------|
| 1 | MLP | 22.60s | 1.00x |
| 2 | Attention | 35.78s | 1.58x |
| 3 | MultiHeadAttention | 55.97s | 2.48x |
| 4 | GRU | 87.12s | 3.86x |
| 5 | LSTM | 88.13s | 3.90x |
| 6 | RNN | 156.19s | 6.91x |

---

## Detailed Analysis

### By Model Category

**Feed-Forward**:
- Average Test Loss: 0.004161
- Average Training Time: 22.60s

**Recurrent**:
- Average Test Loss: 0.030855
- Average Training Time: 110.48s

**Attention**:
- Average Test Loss: 0.017823
- Average Training Time: 45.87s

---

## Convergence Analysis

| Model | Dataset | Converged at Epoch | Final Loss Improvement |
|-------|---------|-------------------|------------------------|
| MLP | easy | 3/50 | 0.001084 |
| RNN | easy | 8/50 | 0.000854 |
| LSTM | easy | 45/50 | 0.000552 |
| GRU | easy | 10/50 | 0.000647 |
| Attention | easy | 32/50 | 0.000779 |
| MultiHeadAttention | easy | 38/50 | 0.000746 |
| MLP | medium | 41/50 | 0.002562 |
| RNN | medium | 45/50 | 0.013342 |
| LSTM | medium | 14/50 | 0.007313 |
| GRU | medium | 11/50 | 0.004224 |
| Attention | medium | 22/50 | 0.004733 |
| MultiHeadAttention | medium | 46/50 | 0.005506 |
| MLP | hard | 50/50 | 0.006218 |
| RNN | hard | 28/50 | 0.014380 |
| LSTM | hard | 15/50 | 0.007214 |
| GRU | hard | 13/50 | 0.005856 |
| Attention | hard | 37/50 | 0.010221 |
| MultiHeadAttention | hard | 22/50 | 0.011898 |

---

## Recommendations

### Best Overall Accuracy
**MLP** - Average Test Loss: 0.004161

### Fastest Training
**MLP** - Average Time: 22.60s

### Best Speed/Accuracy Balance
**MLP** - Efficiency Score: 0.004161

### Use Case Recommendations

- **Production (Speed Critical)**: MLP
- **Research (Accuracy Critical)**: MLP
- **Balanced Workloads**: MLP

---

## Failed Benchmarks

- **CNN** on **easy**: 'NoneType' object is not iterable
- **MHCNN** on **easy**: 'NoneType' object is not iterable
- **CNN** on **medium**: 'NoneType' object is not iterable
- **MHCNN** on **medium**: 'NoneType' object is not iterable
- **CNN** on **hard**: 'NoneType' object is not iterable
- **MHCNN** on **hard**: 'NoneType' object is not iterable

---

*Report generated by Forcast benchmarking system*
