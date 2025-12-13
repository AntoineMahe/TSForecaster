# Forcast Monitoring Quick Start

## ✅ Services Running

Prometheus and Grafana are now running and ready to monitor your inference server!

## 📊 Access the Dashboards

### Prometheus
**URL**: http://localhost:9090

Test it:
```bash
curl http://localhost:9090
```

**What you can do:**
- View raw metrics
- Run PromQL queries
- Check scrape targets: http://localhost:9090/targets

### Grafana
**URL**: http://localhost:3000

**Credentials:**
- Username: `admin`
- Password: `admin` (change on first login)

Test it:
```bash
curl http://localhost:3000
```

**Pre-loaded Dashboard:**
- Navigate to: Dashboards → Forcast → Forcast Inference Monitoring

## 🚀 Quick Demo

### Step 1: Start Inference Server

```bash
# Make sure the inference server is running
docker compose up -d inference

# Verify it's exposing metrics
curl http://localhost:8000/metrics
```

### Step 2: Load a Model (for testing)

```bash
# If you have trained models, load them
# Otherwise, skip to Step 3 for synthetic testing
curl -X POST "http://localhost:8000/load_model" \
  -H "Content-Type: application/json" \
  -d '{
    "experiment_name": "YOUR_EXPERIMENT_NAME",
    "checkpoint_dir": "./checkpoints"
  }'
```

### Step 3: Make Some Predictions

```bash
# Generate some traffic to see metrics
for i in {1..100}; do
  curl -X POST "http://localhost:8000/predict_ab" \
    -H "Content-Type: application/json" \
    -d '{
      "input_sequence": [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1], [1.2, 2.2, 3.2]],
      "denormalize": true
    }' 2>/dev/null
  sleep 0.1
done
```

### Step 4: View Metrics in Grafana

1. Open http://localhost:3000
2. Login with `admin/admin`
3. Go to Dashboards → Forcast Inference Monitoring
4. You should see:
   - Request rate graphs
   - Latency percentiles
   - Loaded models count
   - Traffic distribution

## 📈 Exploring Prometheus

Visit http://localhost:9090/graph and try these queries:

**Total requests:**
```promql
forcast_prediction_requests_total
```

**Request rate (last 5 minutes):**
```promql
rate(forcast_prediction_requests_total[5m])
```

**95th percentile latency:**
```promql
histogram_quantile(0.95, rate(forcast_prediction_duration_seconds_bucket[5m]))
```

**Loaded models:**
```promql
forcast_loaded_models_count
```

## 🎯 A/B Testing Workflow

### 1. Set Up A/B Test

Register and promote multiple versions:
```bash
# Via registry CLI
python registry_cli.py promote btc_forecaster 1 production
python registry_cli.py promote btc_forecaster 2 production
python registry_cli.py set-traffic btc_forecaster 1 70.0
python registry_cli.py set-traffic btc_forecaster 2 30.0
```

### 2. Load Production Models

```bash
# Initialize registry on server
curl -X POST "http://localhost:8000/registry/init?registry_dir=./model_registry"

# Load all production versions
curl -X POST "http://localhost:8000/registry/load_production" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "btc_forecaster",
    "checkpoint_dir": "./checkpoints"
  }'
```

### 3. Generate A/B Test Traffic

```bash
# Make 1000 requests - traffic will be split according to weights
for i in {1..1000}; do
  curl -X POST "http://localhost:8000/predict_ab" \
    -H "Content-Type: application/json" \
    -d '{
      "input_sequence": [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]],
      "denormalize": true
    }' 2>/dev/null | jq -r '.model_version'
  sleep 0.05
done
```

### 4. Monitor in Grafana

Watch the dashboard to see:
- **Traffic Distribution (Actual)**: Donut chart showing real traffic split
- **Traffic Weights (Configured)**: Table showing configured 70/30 split
- **Request Rate by Version**: Line graph comparing versions
- **Latency by Version**: Compare performance between v1 and v2

### 5. Analyze and Decide

Based on metrics:
- Is v2 faster or slower than v1?
- Are there more errors on v2?
- Is the actual traffic split matching configuration?

### 6. Adjust Based on Results

If v2 is better:
```bash
# Gradually increase v2 traffic
python registry_cli.py set-traffic btc_forecaster 1 50.0
python registry_cli.py set-traffic btc_forecaster 2 50.0

# Reload to apply changes
curl -X POST "http://localhost:8000/registry/load_production" \
  -d '{"model_name": "btc_forecaster"}'
```

## 🔧 Troubleshooting

### No Metrics Showing in Grafana

1. **Check Prometheus targets:**
   - Visit http://localhost:9090/targets
   - Should see `tsforecaster_inference` target as UP

2. **Check inference server:**
   ```bash
   docker compose ps inference
   curl http://localhost:8000/metrics
   ```

3. **Check Grafana datasource:**
   - Grafana → Configuration → Data Sources
   - Test connection to Prometheus

### Prometheus Can't Scrape Metrics

Check if inference server is on the network:
```bash
docker network inspect timeseriesdb_timeseriesdb_network
```

Both `tsforecaster_inference` and `tsforecaster_prometheus` should be listed.

### Dashboard Shows No Data

- Make sure you've made at least one prediction request
- Check time range (default: last 1 hour)
- Verify Prometheus has scraped metrics (check http://localhost:9090/targets)

## 📚 Next Steps

1. **Customize Dashboard**: Edit panels in Grafana to suit your needs
2. **Set Up Alerts**: Add Prometheus alert rules (see monitoring/README.md)
3. **Long-term Storage**: Configure remote storage for metrics retention
4. **Production Deployment**: Use proper passwords and enable HTTPS

## 🛑 Stopping the Stack

```bash
# Stop monitoring (keeps data)
docker compose stop prometheus grafana

# Remove completely (loses data)
docker compose down prometheus grafana

# Remove including data volumes
docker compose down -v prometheus grafana
```

## 📖 Full Documentation

See `monitoring/README.md` for comprehensive documentation on:
- Prometheus configuration
- Alert rules
- Custom metrics
- Multi-environment monitoring
- Grafana plugins

Happy monitoring! 🎉
