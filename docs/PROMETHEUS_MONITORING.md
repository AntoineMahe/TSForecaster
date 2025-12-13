# Prometheus Monitoring for Forcast Training

This document describes how to use Prometheus and Grafana to monitor long-running training experiments in Forcast.

## Overview

Forcast exports comprehensive training metrics to Prometheus, which can be visualized in Grafana dashboards. This is essential for monitoring long-running experiments like RSS paper reproduction.

### Metrics Exported

**Training Progress:**
- `tsforecaster_training_epochs_total` - Total epochs completed
- `tsforecaster_training_steps_total` - Total training steps (batches) completed
- `tsforecaster_training_loss` - Current training loss
- `forcast_validation_loss` - Current validation loss
- `tsforecaster_training_mae` - Current training MAE
- `forcast_validation_mae` - Current validation MAE

**Performance Tracking:**
- `forcast_best_validation_loss` - Best validation loss achieved
- `forcast_epochs_since_improvement` - Epochs without improvement (early stopping indicator)
- `forcast_early_stopping_triggered` - Whether early stopping occurred (0/1)

**Training Speed:**
- `forcast_epoch_duration_seconds` - Time per epoch (histogram)
- `forcast_step_duration_seconds` - Time per training step (summary)
- `tsforecaster_training_samples_per_second` - Training throughput

**System Resources:**
- `forcast_cpu_usage_percent` - CPU utilization
- `forcast_memory_usage_bytes` - Memory usage
- `forcast_gpu_memory_used_bytes` - GPU memory used
- `forcast_gpu_memory_total_bytes` - Total GPU memory

**Experiment Info:**
- `forcast_model_config` - Model configuration (Info metric)
- `forcast_data_config` - Data configuration (Info metric)
- `tsforecaster_training_config` - Training configuration (Info metric)
- `tsforecaster_training_active` - Whether training is running (1) or stopped (0)
- `forcast_checkpoints_saved_total` - Number of checkpoints saved

**RNN-Specific:**
- `forcast_rnn_state_resets_total` - RNN state resets (continuous RNN)

**Training Scheme-Specific:**
- `forcast_per_priority_updates_total` - PER priority buffer updates
- `forcast_grad_superbatch_samples_total` - GRAD superbatch samples

**Multi-Step Prediction:**
- `forcast_multistep_loss{horizon="N"}` - Multi-step prediction loss by horizon

## Quick Start

### 1. Start Monitoring Stack

```bash
# Start PostgreSQL (if not running)
cd ../timeseriesdb && docker compose up -d postgres

# Start Forcast with monitoring
cd /home/nol/Workspace/TSForecaster
docker compose up -d forcasttraining prometheus grafana
```

### 2. Run Training with Prometheus Enabled

```bash
docker compose exec forcasttraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 100 \
  --enable-prometheus \
  --experiment-name lstm_btc_baseline
```

### 3. Access Dashboards

- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin/admin)
  - Navigate to "Forcast Training Monitoring" dashboard

## Training with Prometheus

### Enable Prometheus Metrics

Add the `--enable-prometheus` flag to any training command:

```bash
# Basic training with monitoring
docker compose exec forcasttraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --epochs 50 \
  --enable-prometheus

# With custom port
docker compose exec forcasttraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 100 \
  --enable-prometheus \
  --prometheus-port 8002
```

### Long-Running RSS Experiments

For paper reproduction experiments:

```bash
# Example: LSTM on boat data with PER training scheme
docker compose exec forcasttraining python3 train.py \
  --source-type hdf5 \
  --data-dir /data/rss_boat \
  --product boat_170223 \
  --model LSTM \
  --hidden-units 64 32 \
  --epochs 2500 \
  --training-scheme per \
  --per-alpha 0.6 \
  --per-beta 0.4 \
  --enable-prometheus \
  --experiment-name rss_lstm_per_boat_170223
```

Monitor progress in Grafana at: http://localhost:3000

## Grafana Dashboard

The pre-configured dashboard (`monitoring/grafana/dashboards/training_dashboard.json`) includes:

### Panels

1. **Training & Validation Loss** - Loss curves over time
2. **Training & Validation MAE** - MAE metrics
3. **Training Progress** - Epochs/min and Steps/min rates
4. **Training Throughput** - Samples per second
5. **Epochs Since Improvement** - Early stopping indicator (alert if >10 epochs)
6. **Epoch Duration** - Time per epoch (p50, p95, p99 percentiles)
7. **Step Duration** - Average step time
8. **CPU Usage** - System CPU utilization
9. **Memory Usage** - System memory consumption
10. **Training Status** - Active (green) or Stopped (red)
11. **Checkpoints Saved** - Checkpoint counter
12. **RNN State Resets** - For continuous RNN monitoring
13. **Early Stopping Status** - Active or Triggered
14. **Experiment Info** - Model/data/training configuration table

### Alerts

The dashboard includes built-in alerts:

- **High epochs without improvement**: Triggers when `forcast_epochs_since_improvement > 10`
  - Indicates potential convergence issues or need to adjust patience

## Prometheus Configuration

### Scrape Configuration

Prometheus is configured to scrape TSForecaster training metrics every 15 seconds:

```yaml
# monitoring/prometheus/prometheus.yml
scrape_configs:
  - job_name: 'tsforecaster_training'
    static_configs:
      - targets: ['forcasttraining:8001']
        labels:
          service: 'training'
          component: 'model_training'
    metrics_path: '/metrics'
    scrape_interval: 15s
```

### Querying Metrics

Example Prometheus queries:

```promql
# Current training loss
tsforecaster_training_loss{experiment="lstm_btc_baseline"}

# Training rate (epochs per 5 minutes)
rate(tsforecaster_training_epochs_total{experiment="lstm_btc_baseline"}[5m]) * 300

# Average epoch duration (last hour)
histogram_quantile(0.50, rate(forcast_epoch_duration_seconds_bucket[1h]))

# Check if training is stuck (no updates in 5 minutes)
time() - forcast_last_update_timestamp > 300
```

## Docker Compose Services

### Training Container

Port 8001 is exposed for Prometheus metrics:

```yaml
forcasttraining:
  ports:
    - "${TRAINING_METRICS_PORT:-8001}:8001"
```

### Prometheus

Runs on port 9090:

```yaml
prometheus:
  image: prom/prometheus:latest
  ports:
    - "${PROMETHEUS_PORT:-9090}:9090"
  volumes:
    - ./monitoring/prometheus:/etc/prometheus
```

### Grafana

Runs on port 3000:

```yaml
grafana:
  image: grafana/grafana:latest
  ports:
    - "${GRAFANA_PORT:-3000}:3000"
  volumes:
    - ./monitoring/grafana/provisioning:/etc/grafana/provisioning
```

## Environment Variables

Configure ports in `.env`:

```bash
# Prometheus metrics port (training container)
TRAINING_METRICS_PORT=8001

# Prometheus UI port
PROMETHEUS_PORT=9090

# Grafana UI port
GRAFANA_PORT=3000

# Grafana credentials
GRAFANA_USER=admin
GRAFANA_PASSWORD=admin
```

## Troubleshooting

### Metrics not appearing in Prometheus

1. **Check training is running with Prometheus enabled:**
   ```bash
   # Should show "--enable-prometheus" in command
   docker compose exec forcasttraining ps aux | grep train.py
   ```

2. **Check metrics endpoint:**
   ```bash
   curl http://localhost:8001/metrics
   ```
   Should return Prometheus-formatted metrics.

3. **Check Prometheus targets:**
   - Go to http://localhost:9090/targets
   - `tsforecaster_training` target should be "UP"

4. **Check container networking:**
   ```bash
   docker compose exec prometheus ping forcasttraining
   ```

### Dashboard not showing data

1. **Verify Prometheus data source in Grafana:**
   - Settings → Data Sources → Prometheus
   - URL should be: `http://prometheus:9090`

2. **Check time range:**
   - Ensure Grafana time range covers when training was running

3. **Verify metrics exist:**
   - Go to Prometheus → Graph → Enter metric name
   - Execute query to see if data exists

### Multiple experiments

To run multiple experiments simultaneously with different ports:

```bash
# Experiment 1
docker compose exec forcasttraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --enable-prometheus \
  --prometheus-port 8001 \
  --experiment-name mlp_exp1 &

# Experiment 2
docker compose exec forcasttraining python3 train.py \
  --product eth_eur_1h \
  --model LSTM \
  --enable-prometheus \
  --prometheus-port 8002 \
  --experiment-name lstm_exp2 &
```

Update `prometheus.yml` to scrape both ports:

```yaml
scrape_configs:
  - job_name: 'tsforecaster_training'
    static_configs:
      - targets: ['forcasttraining:8001', 'forcasttraining:8002']
```

## Best Practices

### For Long-Running Experiments

1. **Always enable Prometheus** for experiments >1 hour:
   ```bash
   --enable-prometheus
   ```

2. **Use descriptive experiment names:**
   ```bash
   --experiment-name rss_lstm_64_32_boat_170223_per
   ```

3. **Monitor via Grafana dashboard** periodically to catch:
   - Convergence issues (loss plateauing)
   - System resource problems (OOM, CPU bottleneck)
   - Training stalls (no progress)

4. **Set up alerts** for critical metrics:
   - Epochs without improvement > 10
   - Training inactive for > 5 minutes
   - GPU memory usage > 90%

### For RSS Paper Reproduction

1. **Track all hyperparameter combinations:**
   - Each configuration gets unique experiment name
   - Example: `rss_lstm_hs64_d0_per_alpha0.6_boat_170223`

2. **Monitor validation loss convergence:**
   - Compare against paper baseline
   - Alert if significantly diverging

3. **Resource utilization:**
   - Ensure GPU is saturated (not CPU-bound)
   - Monitor memory for data loading bottlenecks

## Advanced Usage

### Custom Metrics

Add custom metrics to `monitoring/training_metrics.py`:

```python
# In TrainingMetrics.__init__:
self.custom_metric = Gauge(
    'forcast_custom_metric',
    'Description of custom metric',
    labelnames=list(self.labels.keys())
)

# In training code:
if self.metrics:
    self.metrics.custom_metric.labels(**self.labels).set(value)
```

### Metric Retention

Prometheus retains metrics for 15 days by default. To change:

```yaml
# docker-compose.yaml
prometheus:
  command:
    - '--storage.tsdb.retention.time=30d'  # 30 days
```

### Export Metrics

Export metrics to long-term storage:

```bash
# Export range to JSON
curl 'http://localhost:9090/api/v1/query_range?query=tsforecaster_training_loss&start=2025-11-01T00:00:00Z&end=2025-11-29T23:59:59Z&step=15s' > metrics.json
```

## References

- Prometheus docs: https://prometheus.io/docs/
- Grafana docs: https://grafana.com/docs/
- Prometheus Python client: https://github.com/prometheus/client_python
- Forcast monitoring code: `monitoring/training_metrics.py`
- Dashboard JSON: `monitoring/grafana/dashboards/training_dashboard.json`
