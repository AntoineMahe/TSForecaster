# Model Registry & A/B Testing

Comprehensive model versioning, deployment tracking, and A/B testing system for Forcast.

## Overview

The model registry provides:
- **Version tracking**: Automatic versioning of trained models
- **Metadata management**: Store metrics, configs, and notes
- **Deployment stages**: Development → Staging → Production → Archived
- **A/B testing**: Traffic-weighted routing between model versions
- **CLI tools**: Command-line interface for registry management

## Architecture

```
model_registry/
├── models.json                    # Registry index
└── {model_name}/
    └── metadata/
        ├── v1.json               # Version 1 metadata
        ├── v2.json               # Version 2 metadata
        └── ...
```

## Quick Start

### 1. Train and Register a Model

```bash
# Train a model
python train.py --model MLP --product btc_eur_5m --epochs 50

# Register it
python registry_cli.py register btc_forecaster MLP_btc_eur_5m_20251129_120000 \
  --train-loss 0.123 \
  --val-loss 0.145 \
  --tags baseline mlp \
  --notes "Initial baseline model"
```

### 2. Promote Through Stages

```bash
# Development → Staging
python registry_cli.py promote btc_forecaster 1 staging

# Staging → Production
python registry_cli.py promote btc_forecaster 1 production
```

### 3. Set Up A/B Testing

```bash
# Promote multiple versions to production
python registry_cli.py promote btc_forecaster 1 production
python registry_cli.py promote btc_forecaster 2 production

# Set traffic weights (must sum to 100%)
python registry_cli.py set-traffic btc_forecaster 1 70  # 70% traffic
python registry_cli.py set-traffic btc_forecaster 2 30  # 30% traffic
```

## Python API

### Registering Models

```python
from model_registry import ModelRegistry, ModelMetrics, DeploymentStage

registry = ModelRegistry("./model_registry")

metadata = registry.register_model(
    model_name="btc_forecaster",
    experiment_name="MLP_btc_eur_5m_20251129_120000",
    checkpoint_path=checkpoint_path,
    config_path=config_path,
    metrics=ModelMetrics(
        train_loss=0.123,
        val_loss=0.145,
        val_mae=0.089
    ),
    tags=["baseline", "mlp"],
    notes="Initial baseline model",
    stage=DeploymentStage.DEVELOPMENT
)

print(f"Registered {metadata.model_name} v{metadata.version}")
```

### Querying Models

```python
# List all models
models = registry.list_models()

# List versions of a model
versions = registry.list_versions("btc_forecaster")

# Get specific version
metadata = registry.get_version("btc_forecaster", version=2)

# Get latest version
metadata = registry.get_version("btc_forecaster")  # version=None → latest

# Get all production versions
prod_versions = registry.get_production_versions("btc_forecaster")
```

### Promoting Models

```python
# Promote to staging
registry.promote_version("btc_forecaster", 2, DeploymentStage.STAGING)

# Promote to production
registry.promote_version("btc_forecaster", 2, DeploymentStage.PRODUCTION)

# Archive old version
registry.promote_version("btc_forecaster", 1, DeploymentStage.ARCHIVED)
```

### A/B Testing Setup

```python
# Set traffic weights for A/B test
registry.set_traffic_weight("btc_forecaster", 1, 60.0)  # 60% traffic
registry.set_traffic_weight("btc_forecaster", 2, 30.0)  # 30% traffic
registry.set_traffic_weight("btc_forecaster", 3, 10.0)  # 10% traffic

# Compare versions
comparison = registry.compare_versions("btc_forecaster", [1, 2, 3])
for version, data in comparison['versions'].items():
    print(f"{version}: val_loss={data['metrics']['val_loss']:.4f}")
```

## Inference Server with A/B Testing

### Starting the Server

```bash
# Start with Docker
docker compose up -d forcastinference

# Or directly
python inference_server.py
```

Server runs at `http://localhost:8000`

### API Endpoints

#### Legacy Single-Model Endpoints

```bash
# Load a single model
curl -X POST "http://localhost:8000/load_model" \
  -H "Content-Type: application/json" \
  -d '{
    "experiment_name": "MLP_btc_eur_5m_20251129_120000",
    "checkpoint_dir": "./checkpoints"
  }'

# Make prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "input_sequence": [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]],
    "denormalize": true
  }'
```

#### A/B Testing Endpoints

```bash
# 1. Initialize registry
curl -X POST "http://localhost:8000/registry/init?registry_dir=./model_registry"

# 2. Load all production versions
curl -X POST "http://localhost:8000/registry/load_production" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "btc_forecaster",
    "checkpoint_dir": "./checkpoints"
  }'

# 3. Check status
curl "http://localhost:8000/registry/status"

# 4. Make prediction (automatic version selection by weight)
curl -X POST "http://localhost:8000/predict_ab" \
  -H "Content-Type: application/json" \
  -d '{
    "input_sequence": [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]],
    "denormalize": true
  }'

# 5. Make prediction (specific version)
curl -X POST "http://localhost:8000/predict_ab" \
  -H "Content-Type: application/json" \
  -H "X-Model-Version: btc_forecaster_v2" \
  -d '{
    "input_sequence": [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]],
    "denormalize": true
  }'
```

### Traffic Routing

The `/predict_ab` endpoint automatically selects a model version based on traffic weights:

1. **Weighted Random Selection**: Versions with higher `traffic_weight` receive more requests
2. **Manual Override**: Use `X-Model-Version` header to force a specific version
3. **Fallback**: If no weights configured, uses uniform distribution

Example:
- v1: 60% traffic → ~60 out of 100 requests
- v2: 30% traffic → ~30 out of 100 requests
- v3: 10% traffic → ~10 out of 100 requests

## CLI Reference

### `registry_cli.py register`

Register a new model version.

```bash
python registry_cli.py register MODEL_NAME EXPERIMENT_NAME \
  --train-loss FLOAT \
  --val-loss FLOAT \
  [--test-loss FLOAT] \
  [--train-mae FLOAT] \
  [--val-mae FLOAT] \
  [--test-mae FLOAT] \
  [--stage {development,staging,production,archived}] \
  [--tags TAG1 TAG2 ...] \
  [--notes "Description"] \
  [--checkpoint-dir PATH] \
  [--registry-dir PATH]
```

**Example:**
```bash
python registry_cli.py register btc_forecaster MLP_btc_eur_5m_20251129_120000 \
  --train-loss 0.123 \
  --val-loss 0.145 \
  --val-mae 0.089 \
  --stage development \
  --tags baseline mlp \
  --notes "Initial baseline model"
```

### `registry_cli.py list`

List all registered models.

```bash
python registry_cli.py list [--registry-dir PATH]
```

### `registry_cli.py versions`

List all versions of a model.

```bash
python registry_cli.py versions MODEL_NAME [--registry-dir PATH]
```

**Example:**
```bash
python registry_cli.py versions btc_forecaster
```

### `registry_cli.py info`

Show detailed information for a version.

```bash
python registry_cli.py info MODEL_NAME [VERSION] [--registry-dir PATH]
```

**Example:**
```bash
python registry_cli.py info btc_forecaster 2
python registry_cli.py info btc_forecaster  # Latest version
```

### `registry_cli.py promote`

Promote a version to a deployment stage.

```bash
python registry_cli.py promote MODEL_NAME VERSION STAGE [--registry-dir PATH]
```

**Example:**
```bash
python registry_cli.py promote btc_forecaster 2 production
```

### `registry_cli.py compare`

Compare metrics across multiple versions.

```bash
python registry_cli.py compare MODEL_NAME VERSION1 VERSION2 [VERSION3 ...] [--registry-dir PATH]
```

**Example:**
```bash
python registry_cli.py compare btc_forecaster 1 2 3
```

### `registry_cli.py set-traffic`

Set A/B testing traffic weight.

```bash
python registry_cli.py set-traffic MODEL_NAME VERSION WEIGHT [--registry-dir PATH]
```

**Example:**
```bash
python registry_cli.py set-traffic btc_forecaster 1 70.0
python registry_cli.py set-traffic btc_forecaster 2 30.0
```

## Model Metadata Schema

Each registered version stores:

```python
@dataclass
class ModelMetadata:
    # Identity
    model_name: str              # Logical name (e.g., "btc_forecaster")
    version: int                 # Auto-incremented version number
    experiment_name: str         # Training experiment name

    # Paths
    checkpoint_path: str         # Path to model checkpoint
    config_path: str             # Path to config.json

    # Model info
    model_type: str              # MLP, CNN, LSTM, etc.
    architecture: Dict           # Full model config
    training_config: Dict        # Training hyperparameters
    data_config: Dict            # Data configuration

    # Performance
    metrics: ModelMetrics        # Train/val/test metrics

    # Deployment
    stage: DeploymentStage       # development/staging/production/archived
    traffic_weight: float        # A/B testing weight (0-100)

    # Metadata
    created_at: str              # ISO timestamp
    updated_at: str              # ISO timestamp
    tags: List[str]              # Tags for categorization
    notes: str                   # Human-readable notes
```

## Deployment Workflow

### Standard Pipeline

```
1. Development
   ├─ Train model
   ├─ Register with DEVELOPMENT stage
   └─ Test locally

2. Staging
   ├─ Promote to STAGING
   ├─ Deploy to staging environment
   └─ Run integration tests

3. Production
   ├─ Promote to PRODUCTION
   ├─ Set traffic weight (100% for single model)
   └─ Monitor performance

4. Archived
   └─ Archive when superseded
```

### A/B Testing Pipeline

```
1. Development
   ├─ Train model v2 (challenger)
   └─ Register with DEVELOPMENT stage

2. Staging
   ├─ Promote v2 to STAGING
   └─ Compare metrics with v1

3. Gradual Rollout
   ├─ Promote v2 to PRODUCTION
   ├─ Set traffic: v1=90%, v2=10%
   ├─ Monitor for 24-48 hours
   ├─ Adjust traffic: v1=70%, v2=30%
   ├─ Monitor for 24-48 hours
   └─ Full rollout: v1=0%, v2=100%

4. Cleanup
   ├─ Archive v1
   └─ v2 becomes baseline
```

## Prometheus Metrics

The inference server exposes Prometheus metrics at `/metrics` for monitoring A/B testing and model performance.

### Available Metrics

**Request Counters:**
```
# Total prediction requests by model version and endpoint
forcast_prediction_requests_total{model_version="btc_forecaster_v2", endpoint="predict_ab"}

# Total errors by model version, endpoint, and error type
forcast_prediction_errors_total{model_version="btc_forecaster_v2", endpoint="predict_ab", error_type="internal"}
```

**Latency Histograms:**
```
# Prediction duration in seconds (with percentiles)
forcast_prediction_duration_seconds{model_version="btc_forecaster_v2", endpoint="predict_ab"}
```

**A/B Testing Metrics:**
```
# Number of times each version was selected for inference
forcast_model_version_selections_total{model_name="btc_forecaster", version="2"}

# Currently loaded model versions
forcast_loaded_models_count

# Configured traffic weights
forcast_model_traffic_weight{model_name="btc_forecaster", version="2"}
```

### Prometheus Configuration

Add to your `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: 'tsforecaster_inference'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
    scrape_interval: 15s
```

### Example Queries

**Request rate by version:**
```promql
rate(forcast_prediction_requests_total[5m])
```

**Error rate:**
```promql
rate(forcast_prediction_errors_total[5m])
```

**95th percentile latency by version:**
```promql
histogram_quantile(0.95,
  rate(forcast_prediction_duration_seconds_bucket[5m])
)
```

**Traffic distribution:**
```promql
forcast_model_traffic_weight
```

**Actual request distribution (A/B testing):**
```promql
rate(forcast_model_version_selections_total[5m])
```

### Grafana Dashboard

Example dashboard panels:

1. **Request Rate**: Line graph of requests/sec by version
2. **Error Rate**: Line graph of errors/sec by version and type
3. **Latency**: Heatmap of p50, p95, p99 latency by version
4. **Traffic Split**: Pie chart showing configured vs actual traffic distribution
5. **Version Performance**: Table comparing metrics across versions

## Best Practices

### Versioning Strategy

1. **Semantic meaning**: Use tags to track model lineage
   - `baseline`: Initial production model
   - `experimental`: New architecture
   - `optimized`: Performance improvements

2. **Metrics**: Always include validation metrics
   - Required: `train_loss`, `val_loss`
   - Recommended: `val_mae`, `test_loss`

3. **Notes**: Document changes
   ```bash
   --notes "Increased hidden units from 32 to 64, improved val_loss by 12%"
   ```

### A/B Testing Guidelines

1. **Traffic allocation**:
   - Start conservative (90/10 split)
   - Gradually shift traffic (70/30, then 50/50)
   - Monitor metrics at each step

2. **Multiple versions**:
   - Limit to 2-3 concurrent versions
   - Weights must sum to 100%
   - Keep baseline version for fallback

3. **Monitoring**:
   - Track per-version metrics
   - Compare prediction latencies
   - Monitor error rates

### Stage Management

1. **DEVELOPMENT**: Active training and experimentation
2. **STAGING**: Pre-production validation
3. **PRODUCTION**: Serving live traffic
4. **ARCHIVED**: Superseded versions (keep for reference)

## Testing

Run the comprehensive A/B testing test:

```bash
# Start inference server first
python inference_server.py

# In another terminal
python test_ab_testing.py
```

Run the model registry test:

```bash
python test_registry.py
```

## Troubleshooting

### Issue: "Model not found in registry"

**Solution**: Verify model name and version
```bash
python registry_cli.py list
python registry_cli.py versions MODEL_NAME
```

### Issue: "Traffic weights sum to X%, not 100%"

**Solution**: Adjust weights to sum to 100%
```bash
python registry_cli.py compare MODEL_NAME 1 2 3  # Check current weights
python registry_cli.py set-traffic MODEL_NAME 1 60.0
python registry_cli.py set-traffic MODEL_NAME 2 40.0
```

### Issue: "Config not found for version"

**Solution**: Ensure checkpoint includes config.json
```bash
ls checkpoints/EXPERIMENT_NAME/config.json
```

Config is automatically saved during training with the Trainer class.

### Issue: Server returns 503 "No models loaded"

**Solution**: Initialize registry and load models
```bash
# Via curl
curl -X POST "http://localhost:8000/registry/init?registry_dir=./model_registry"
curl -X POST "http://localhost:8000/registry/load_production" \
  -d '{"model_name": "MODEL_NAME", "checkpoint_dir": "./checkpoints"}'

# Or use legacy single-model endpoint
curl -X POST "http://localhost:8000/load_model" \
  -d '{"experiment_name": "EXPERIMENT_NAME"}'
```

## Performance Considerations

### Registry Size

- Metadata files are small (~2-5 KB per version)
- Large registries (100+ versions per model) remain fast
- Index lookups are O(1) for version access

### Inference Overhead

- Version selection: ~0.1ms per request
- No performance impact vs single-model serving
- Models loaded once, cached in memory

### Recommended Limits

- **Concurrent production versions**: 2-3
- **Total versions per model**: Unlimited (archive old ones)
- **Registry models**: Unlimited

## Future Enhancements

Potential additions:
- [ ] Model performance tracking over time
- [ ] Automatic traffic shifting based on metrics
- [ ] Rollback functionality
- [ ] Model comparison visualizations
- [ ] Integration with MLflow/Weights & Biases
- [ ] Docker image versioning
- [ ] Kubernetes deployment integration
