# ✅ Monitoring Setup Complete!

Your Prometheus + Grafana monitoring stack is fully operational!

## 🎯 Status

```
✅ Prometheus:     RUNNING (http://localhost:9090)
✅ Grafana:        RUNNING (http://localhost:3000)
✅ Inference:      RUNNING (http://localhost:8000)
✅ Metrics:        SCRAPED (/metrics endpoint working)
✅ Targets:        UP (both prometheus and tsforecaster_inference)
```

## 📊 Access Points

### Prometheus
- **URL**: http://localhost:9090
- **Targets**: http://localhost:9090/targets
- **Metrics Browser**: http://localhost:9090/graph

### Grafana
- **URL**: http://localhost:3000
- **Username**: `admin`
- **Password**: `admin` (change on first login)
- **Dashboard**: Dashboards → Forcast → Forcast Inference Monitoring

### Inference Server
- **URL**: http://localhost:8000
- **Metrics**: http://localhost:8000/metrics
- **Health**: http://localhost:8000/health

## 🚀 Quick Test

### 1. View Current Metrics

```bash
# Check loaded models (currently 0)
curl -s 'http://localhost:9090/api/v1/query?query=forcast_loaded_models_count' | jq '.data.result[0].value[1]'

# Check all Forcast metrics
curl -s http://localhost:8000/metrics | grep ^forcast
```

### 2. Generate Test Traffic

Make some predictions to see metrics populate:

```bash
# Make 10 test requests
for i in {1..10}; do
  curl -X POST "http://localhost:8000/predict" \
    -H "Content-Type: application/json" \
    -d '{
      "input_sequence": [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1], [1.2, 2.2, 3.2]],
      "denormalize": true
    }' 2>/dev/null
  sleep 0.5
done
```

Then check metrics in Prometheus:
```bash
curl -s 'http://localhost:9090/api/v1/query?query=forcast_prediction_requests_total' | jq
```

### 3. View in Grafana

1. Open http://localhost:3000
2. Login with `admin/admin`
3. Navigate to: **Dashboards → Forcast → Forcast Inference Monitoring**
4. You'll see the request rate, latency, and other metrics!

## 📈 Available Metrics

### Request Metrics
- `forcast_prediction_requests_total` - Total requests by version and endpoint
- `forcast_prediction_errors_total` - Errors by version, endpoint, and type
- `forcast_prediction_duration_seconds` - Latency histogram with buckets

### A/B Testing Metrics
- `forcast_model_version_selections_total` - Version selections for A/B analytics
- `forcast_model_traffic_weight` - Configured traffic weights
- `forcast_loaded_models_count` - Number of loaded model versions

## 🎓 Next Steps

### For A/B Testing

1. **Train multiple models**:
   ```bash
   python train.py --model MLP --epochs 50
   python train.py --model LSTM --epochs 50
   ```

2. **Register them**:
   ```bash
   python registry_cli.py register btc_forecaster MLP_... --train-loss 0.1 --val-loss 0.15
   python registry_cli.py register btc_forecaster LSTM_... --train-loss 0.08 --val-loss 0.12
   ```

3. **Promote to production**:
   ```bash
   python registry_cli.py promote btc_forecaster 1 production
   python registry_cli.py promote btc_forecaster 2 production
   ```

4. **Set traffic weights**:
   ```bash
   python registry_cli.py set-traffic btc_forecaster 1 70.0
   python registry_cli.py set-traffic btc_forecaster 2 30.0
   ```

5. **Load on server**:
   ```bash
   curl -X POST "http://localhost:8000/registry/init?registry_dir=./model_registry"
   curl -X POST "http://localhost:8000/registry/load_production" \
     -d '{"model_name": "btc_forecaster"}'
   ```

6. **Watch metrics in Grafana**:
   - Traffic distribution (actual vs configured)
   - Latency comparison between versions
   - Error rates per version
   - Request rates

### Customize Dashboard

1. Edit existing panels in Grafana
2. Add new panels with custom PromQL queries
3. Save your changes
4. Export dashboard JSON for version control

### Set Up Alerts

Create `monitoring/prometheus/alerts.yml` and add rules like:

```yaml
groups:
  - name: forcast_alerts
    rules:
      - alert: HighErrorRate
        expr: sum(rate(forcast_prediction_errors_total[5m])) > 0.1
        for: 5m
        annotations:
          summary: "High error rate"
```

## 🔧 Management Commands

```bash
# View logs
docker compose logs -f prometheus
docker compose logs -f grafana
docker compose logs -f inference

# Restart services
docker compose restart prometheus grafana inference

# Stop (keeps data)
docker compose stop prometheus grafana

# Remove (loses data)
docker compose down prometheus grafana -v
```

## 📚 Documentation

- **Quick Start**: `MONITORING_QUICKSTART.md`
- **Full Guide**: `monitoring/README.md`
- **Model Registry**: `docs/MODEL_REGISTRY.md`

## 🎉 You're All Set!

Your complete monitoring stack is ready for production use. The dashboard will automatically update as you make predictions and run A/B tests.

Open Grafana now: http://localhost:3000 🚀
