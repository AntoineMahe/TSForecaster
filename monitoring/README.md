# Forcast Monitoring Stack

Prometheus + Grafana monitoring for Forcast inference server.

## Quick Start

### 1. Start the Monitoring Stack

```bash
# Start Prometheus and Grafana
docker compose up -d prometheus grafana

# Check status
docker compose ps
```

### 2. Start the Inference Server

```bash
# Start inference server (exposes /metrics endpoint)
docker compose up -d inference
```

### 3. Access the Dashboards

**Prometheus**: http://localhost:9090
- Raw metrics and queries
- PromQL expression browser
- Target status

**Grafana**: http://localhost:3000
- Username: `admin` (configurable via `GRAFANA_USER`)
- Password: `admin` (configurable via `GRAFANA_PASSWORD`)
- Pre-configured dashboard: "Forcast Inference Monitoring"

## Dashboard Panels

The Grafana dashboard includes:

1. **Request Rate by Model Version**
   - Line graph showing requests/second per model version
   - Useful for monitoring A/B test traffic distribution

2. **Loaded Models**
   - Gauge showing number of currently loaded model versions
   - Quick health check

3. **Error Rate**
   - Gauge showing errors/second across all versions
   - Red threshold indicates problems

4. **Prediction Latency (p50, p95, p99)**
   - Line graph with latency percentiles by model version
   - Compare performance across versions

5. **Traffic Distribution (Actual)**
   - Donut chart showing actual request distribution
   - Compare with configured weights

6. **Traffic Weights (Configured)**
   - Table showing configured traffic weights per version
   - Reference for expected distribution

7. **Errors by Type and Version**
   - Stacked bar chart of errors by type (validation, internal)
   - Identify which versions have issues

## Configuration

### Environment Variables

Add to `.env` file:

```bash
# Prometheus
PROMETHEUS_PORT=9090

# Grafana
GRAFANA_PORT=3000
GRAFANA_USER=admin
GRAFANA_PASSWORD=your_secure_password_here
```

### Prometheus Scrape Config

Edit `monitoring/prometheus/prometheus.yml` to adjust:
- Scrape interval (default: 15s)
- Scrape targets
- Alert rules

### Grafana Datasource

Auto-configured via `monitoring/grafana/provisioning/datasources/prometheus.yml`

### Custom Dashboards

Add JSON files to `monitoring/grafana/dashboards/` - they will be auto-loaded.

## Example Queries

### PromQL Queries for Prometheus

**Total requests per minute:**
```promql
sum(rate(forcast_prediction_requests_total[1m])) * 60
```

**Error rate percentage:**
```promql
sum(rate(forcast_prediction_errors_total[5m])) / sum(rate(forcast_prediction_requests_total[5m])) * 100
```

**Average latency by version:**
```promql
sum(rate(forcast_prediction_duration_seconds_sum[5m])) by (model_version)
/
sum(rate(forcast_prediction_duration_seconds_count[5m])) by (model_version)
```

**Traffic distribution percentage:**
```promql
sum(rate(forcast_model_version_selections_total[5m])) by (model_name, version)
/
sum(rate(forcast_model_version_selections_total[5m]))
* 100
```

## Monitoring Workflow

### 1. Load Models for A/B Testing

```bash
# Initialize registry
curl -X POST "http://localhost:8000/registry/init?registry_dir=./model_registry"

# Load production versions
curl -X POST "http://localhost:8000/registry/load_production" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "btc_forecaster",
    "checkpoint_dir": "./checkpoints"
  }'
```

### 2. Make Predictions

```bash
# A/B test prediction (automatic version selection)
curl -X POST "http://localhost:8000/predict_ab" \
  -H "Content-Type: application/json" \
  -d '{
    "input_sequence": [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]],
    "denormalize": true
  }'

# Returns version_id in response for tracking
```

### 3. Monitor in Grafana

1. Open http://localhost:3000
2. Navigate to "Forcast Inference Monitoring" dashboard
3. Observe:
   - Request rate per version
   - Actual vs configured traffic split
   - Latency comparison between versions
   - Error rates

### 4. Analyze Performance

Compare versions:
- Check if latency increased for new version
- Monitor error rates during rollout
- Verify traffic distribution matches configuration

### 5. Adjust Traffic Weights

Based on metrics, adjust A/B test:

```bash
# Increase traffic to better-performing version
python registry_cli.py set-traffic btc_forecaster 2 80.0
python registry_cli.py set-traffic btc_forecaster 1 20.0

# Reload models to apply new weights
curl -X POST "http://localhost:8000/registry/load_production" \
  -d '{"model_name": "btc_forecaster"}'
```

## Alerting (Optional)

### Prometheus Alert Rules

Create `monitoring/prometheus/alerts.yml`:

```yaml
groups:
  - name: tsforecaster_inference
    interval: 30s
    rules:
      - alert: HighErrorRate
        expr: sum(rate(forcast_prediction_errors_total[5m])) > 0.1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High error rate detected"
          description: "Error rate is {{ $value }} errors/sec"

      - alert: HighLatency
        expr: histogram_quantile(0.95, rate(forcast_prediction_duration_seconds_bucket[5m])) > 1.0
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High prediction latency"
          description: "p95 latency is {{ $value }}s"
```

## Data Retention

**Prometheus:**
- Default retention: 15 days
- Stored in Docker volume: `prometheus_data`
- Configure via `--storage.tsdb.retention.time=30d`

**Grafana:**
- Dashboards and settings stored in: `grafana_data`
- Persists across container restarts

## Troubleshooting

### No metrics in Grafana

1. Check Prometheus targets: http://localhost:9090/targets
2. Verify inference server is running: `docker compose ps inference`
3. Test metrics endpoint: `curl http://localhost:8000/metrics`

### Prometheus can't reach inference server

Check network:
```bash
docker network inspect timeseriesdb_timeseriesdb_network
```

Ensure both `prometheus` and `inference` are on the network.

### Dashboard not loading

1. Check Grafana logs: `docker compose logs grafana`
2. Verify datasource: Grafana → Configuration → Data Sources
3. Re-provision: Restart Grafana container

## Cleanup

```bash
# Stop monitoring services
docker compose stop prometheus grafana

# Remove (keeps data volumes)
docker compose down

# Remove including data
docker compose down -v
```

## Advanced Features

### Custom Metrics

Add to `inference_server.py`:

```python
from prometheus_client import Counter, Histogram

custom_metric = Counter('forcast_custom_total', 'Description', ['label'])
custom_metric.labels(label='value').inc()
```

### Grafana Plugins

Install additional plugins via `GF_INSTALL_PLUGINS`:

```yaml
environment:
  - GF_INSTALL_PLUGINS=grafana-piechart-panel,grafana-clock-panel
```

### Multi-Environment Monitoring

Use Prometheus federation to aggregate metrics from multiple environments:

```yaml
scrape_configs:
  - job_name: 'federate'
    scrape_interval: 15s
    honor_labels: true
    metrics_path: '/federate'
    params:
      'match[]':
        - '{job="tsforecaster_inference"}'
    static_configs:
      - targets:
          - 'prometheus-prod:9090'
          - 'prometheus-staging:9090'
```
