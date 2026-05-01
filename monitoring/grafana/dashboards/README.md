# Grafana Dashboards for Forcast

This directory contains pre-configured Grafana dashboards for monitoring TSForecaster training and inference operations.

## Available Dashboards

### 1. Training Monitoring (`tsforecaster_training.json`)

**Purpose**: Monitor long-running training experiments, track convergence, and detect issues.

**Key Panels:**

- **Training & Validation Loss**: Primary metrics showing model convergence
  - Train loss (real-time)
  - Validation loss (per-epoch)
  - Best validation loss (dashed line)
  - Shows mean, min, and latest values

- **Mean Absolute Error (MAE)**: Alternative metric for tracking performance
  - Training MAE
  - Validation MAE

- **Training Status**: Color-coded status indicator
  - GREEN (Running) / RED (Stopped)

- **Epochs Since Improvement**: Early stopping indicator
  - GREEN: 0-5 epochs
  - YELLOW: 5-10 epochs
  - ORANGE: 10-15 epochs
  - RED: 15+ epochs (training likely converged or stuck)

- **Training Throughput**: Real-time performance
  - Samples per second
  - Shows average and max throughput

- **Training Progress Rate**: Activity indicators
  - Epochs completed per 5 minutes
  - Training steps (batches) per minute

- **Checkpoints Saved**: Count of model checkpoints
  - Increments when validation improves

- **Epoch Duration Percentiles**: Training speed distribution
  - p50 (median), p95, p99
  - Detects performance degradation

- **Average Step Duration**: Per-batch training time
  - Useful for identifying data loading bottlenecks

- **CPU Usage**: System CPU utilization
  - Threshold colors: GREEN < 60%, YELLOW < 80%, RED ≥ 80%

- **Memory Usage**: RAM consumption
  - Monitor for memory leaks

- **Early Stopping**: Status indicator
  - ACTIVE (green) or STOPPED (orange)

**Best For:**
- Long-running RSS paper reproduction experiments
- Monitoring overnight training runs
- Detecting training stalls or convergence issues
- Comparing multiple experiments side-by-side

**Auto-refresh**: 10 seconds
**Default time range**: Last 1 hour

---

### 2. Inference Monitoring (`tsforecaster_inference.json`)

**Purpose**: Monitor production inference server performance, latency, and errors.

**Key Panels:**

- **Request Rate**: Real-time requests per second
  - Overall traffic volume

- **Median Latency (p50)**: Typical response time
  - GREEN: < 100ms
  - YELLOW: 100ms - 1s
  - RED: > 1s

- **P99 Latency**: Worst-case performance
  - 99th percentile response time
  - GREEN: < 500ms
  - YELLOW: 500ms - 1s
  - RED: > 1s

- **Error Rate**: Percentage of failed requests
  - GREEN: < 1%
  - YELLOW: 1-5%
  - RED: > 5%

- **Request Rate by Endpoint**: Traffic breakdown
  - `/predict` - Single predictions
  - `/predict/batch` - Batch predictions
  - `/health` - Health checks

- **Latency Percentiles by Endpoint**: Performance per endpoint
  - p50, p95, p99 for each endpoint
  - Identifies slow endpoints

- **Error Rate by Type**: Error breakdown
  - Validation errors
  - Model errors
  - System errors

- **Model Version Selection (A/B Testing)**: Version traffic
  - Shows model selection distribution
  - Useful for A/B testing validation

- **Loaded Models**: Number of models in memory
  - Monitor memory usage

- **Traffic Weight Distribution**: Pie chart of version traffic
  - Visual representation of A/B split

- **Model Configuration Table**: Version details
  - Model name, version, traffic weight

- **Latency by Model Version**: Version performance comparison
  - Compare p50, p95, p99 across versions
  - Validate that new versions aren't slower

- **Request Volume per Minute**: Traffic patterns
  - Stacked bar chart showing volume trends

**Best For:**
- Production monitoring
- A/B testing validation
- SLA compliance (latency, availability)
- Capacity planning
- Incident detection and debugging

**Auto-refresh**: 5 seconds
**Default time range**: Last 15 minutes

---

## Setup Instructions

### 1. Auto-Load Dashboards (Recommended)

Dashboards are automatically provisioned when you start Grafana:

```bash
# Start the monitoring stack
docker compose up -d prometheus grafana

# Access Grafana
open http://localhost:3000
# Login: admin / admin (change on first login)
```

Dashboards will appear in:
- **Home** → **Dashboards** → **Forcast - Training Monitoring**
- **Home** → **Dashboards** → **Forcast - Inference Monitoring**

### 2. Manual Import (If Needed)

If dashboards don't auto-load:

1. Open Grafana: http://localhost:3000
2. Login (admin/admin)
3. Click **+ → Import** (left sidebar)
4. Click **Upload JSON file**
5. Select `tsforecaster_training.json` or `tsforecaster_inference.json`
6. Click **Import**

### 3. Verify Data Source

Ensure Prometheus is configured:

1. **Settings** (gear icon) → **Data Sources**
2. Click **Prometheus**
3. URL should be: `http://prometheus:9090`
4. Click **Save & Test** (should show "Data source is working")

---

## Usage Examples

### Monitoring Training Experiments

**Scenario**: Running overnight LSTM training for RSS paper

```bash
# Start training with Prometheus
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 2500 \
  --enable-prometheus \
  --experiment-name rss_lstm_boat_baseline
```

**In Grafana:**

1. Open "Forcast - Training Monitoring"
2. Select time range: "Last 12 hours"
3. Monitor:
   - **Loss curves** for convergence
   - **Epochs Since Improvement** for early stopping
   - **CPU/Memory** for resource issues
   - **Throughput** to ensure GPU is utilized

**Alerts to Watch:**

- Epochs since improvement > 10 → Training may have converged
- CPU usage > 80% → Potential data loading bottleneck
- Training status = STOPPED (unexpected) → Training crashed

### Monitoring Inference Server

**Scenario**: Production API serving predictions

```bash
# Start inference server
docker compose up -d inference
```

**In Grafana:**

1. Open "Forcast - Inference Monitoring"
2. Select time range: "Last 1 hour"
3. Monitor:
   - **Request rate** for traffic patterns
   - **P99 latency** for SLA compliance
   - **Error rate** for availability
   - **Model version selection** for A/B test distribution

**Alerts to Configure:**

- P99 latency > 1s → Performance degradation
- Error rate > 5% → Service issues
- Request rate sudden drop → Potential outage

### Comparing Multiple Experiments

**Scenario**: Compare MLP vs LSTM vs Attention

```bash
# Terminal 1: MLP experiment
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m --model MLP --epochs 100 \
  --enable-prometheus --experiment-name compare_mlp

# Terminal 2: LSTM experiment
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m --model LSTM --epochs 100 \
  --enable-prometheus --experiment-name compare_lstm \
  --prometheus-port 8002

# Terminal 3: Attention experiment
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m --model Attention --epochs 100 \
  --enable-prometheus --experiment-name compare_attn \
  --prometheus-port 8003
```

**Update prometheus.yml:**

```yaml
scrape_configs:
  - job_name: 'tsforecaster_training'
    static_configs:
      - targets: ['tsforecastertraining:8001', 'tsforecastertraining:8002', 'tsforecastertraining:8003']
```

**In Grafana:**

All three experiments will appear on the same dashboard with different labels:
- `compare_mlp` (green)
- `compare_lstm` (blue)
- `compare_attn` (orange)

Compare:
- Convergence speed (epochs to best loss)
- Final performance (best validation loss)
- Training efficiency (throughput, epoch duration)

---

## Customization

### Adding Panels

1. Click **Add panel** (top right)
2. Write PromQL query:
   ```promql
   tsforecaster_training_loss{experiment="my_experiment"}
   ```
3. Configure visualization
4. Click **Apply**

### Creating Alerts

Example: Alert when epochs without improvement > 10

1. Edit panel → **Alert** tab
2. **Create alert rule**:
   ```promql
   forcast_epochs_since_improvement > 10
   ```
3. Configure notification channel (email, Slack, etc.)
4. Save

### Useful PromQL Queries

```promql
# Training rate (epochs per hour)
rate(tsforecaster_training_epochs_total[1h]) * 3600

# Average epoch time over last 10 epochs
avg_over_time(forcast_epoch_duration_seconds[10m])

# Loss improvement in last hour
(
  forcast_validation_loss offset 1h
  - forcast_validation_loss
) / forcast_validation_loss offset 1h * 100

# Inference error percentage
sum(rate(forcast_prediction_errors_total[5m]))
/ sum(rate(forcast_prediction_requests_total[5m])) * 100

# Model selection distribution
sum by(model_name, version) (
  increase(forcast_model_version_selections_total[5m])
)
```

---

## Troubleshooting

### Dashboard shows "No data"

**Problem**: Panels display "No data" or "N/A"

**Solutions:**

1. **Check training is running with Prometheus:**
   ```bash
   # Should show --enable-prometheus
   docker compose exec tsforecastertraining ps aux | grep train.py
   ```

2. **Verify metrics endpoint:**
   ```bash
   curl http://localhost:8001/metrics | grep forcast_
   ```

3. **Check Prometheus targets:**
   - Go to http://localhost:9090/targets
   - `tsforecaster_training` should be **UP** (green)

4. **Check time range:**
   - Ensure Grafana time range covers when training was active
   - Try "Last 24 hours" to see historical data

### Dashboards not auto-loading

**Problem**: Dashboards don't appear after starting Grafana

**Solutions:**

1. **Check provisioning directory:**
   ```bash
   ls -la monitoring/grafana/provisioning/dashboards/
   ```
   Should contain `dashboards.yml`

2. **Check dashboard files:**
   ```bash
   ls -la monitoring/grafana/dashboards/
   ```
   Should contain `tsforecaster_training.json` and `tsforecaster_inference.json`

3. **Check Grafana logs:**
   ```bash
   docker compose logs grafana | grep -i dashboard
   ```

4. **Manually import** (see "Manual Import" above)

### Metrics show unexpected values

**Problem**: Metrics show 0, infinity, or strange values

**Solutions:**

1. **Check metric types:**
   - Counters always increase (use `rate()` or `increase()`)
   - Gauges show current value
   - Histograms need `histogram_quantile()`

2. **Verify time range:**
   - Short time ranges may show incomplete data
   - Use at least 5-minute ranges for rate calculations

3. **Check PromQL syntax:**
   ```promql
   # ✓ Correct: rate for counter
   rate(tsforecaster_training_steps_total[1m])

   # ✗ Wrong: direct counter value
   tsforecaster_training_steps_total
   ```

---

## Dashboard Maintenance

### Backup Dashboards

```bash
# Export dashboard JSON
curl -H "Authorization: Bearer <api-key>" \
  http://localhost:3000/api/dashboards/uid/forcast-training \
  > backup_training_dashboard.json
```

### Update Dashboards

1. Make changes in Grafana UI
2. Click **Dashboard settings** (gear icon)
3. **JSON Model** → Copy JSON
4. Save to `monitoring/grafana/dashboards/tsforecaster_training.json`
5. Commit to git

### Version Control

Dashboards are stored in git:
- `tsforecaster_training.json` - Training monitoring
- `tsforecaster_inference.json` - Inference monitoring

Changes are tracked and can be reverted if needed.

---

## Best Practices

### For Training Experiments

1. **Always use descriptive experiment names:**
   ```bash
   --experiment-name rss_lstm_hs64_per_boat_170223_run1
   ```

2. **Monitor throughout training:**
   - First 30 minutes: Check for data loading issues (low throughput)
   - First few epochs: Verify loss is decreasing
   - Mid-training: Check for convergence plateau
   - Near end: Monitor early stopping countdown

3. **Set realistic time ranges:**
   - Short experiments (< 1h): "Last 1 hour"
   - Overnight runs: "Last 12 hours"
   - Multi-day runs: "Last 7 days"

4. **Take screenshots of final results:**
   - Document best validation loss achieved
   - Save loss curves for papers/reports

### For Inference Monitoring

1. **Configure alerts for critical metrics:**
   - P99 latency > SLA threshold
   - Error rate > 1%
   - Request rate drops to 0 (service down)

2. **Monitor during deployments:**
   - Watch latency before/after model updates
   - Verify error rate doesn't spike
   - Check memory doesn't increase (leak)

3. **Use dashboards for capacity planning:**
   - Track request rate trends
   - Monitor resource utilization
   - Plan scaling based on growth

4. **A/B test validation:**
   - Compare latency between versions
   - Verify traffic weight distribution
   - Monitor error rates per version

---

## Additional Resources

- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000
- **Metrics Documentation**: `../../../docs/PROMETHEUS_MONITORING.md`
- **Grafana Docs**: https://grafana.com/docs/
- **PromQL Guide**: https://prometheus.io/docs/prometheus/latest/querying/basics/

## Support

For issues or feature requests:
- Check logs: `docker compose logs grafana prometheus`
- Review metric definitions: `monitoring/training_metrics.py`
- Consult docs: `docs/PROMETHEUS_MONITORING.md`
