# Architecture

TSForecaster system architecture and design overview.

## System Overview

TSForecaster is a modular time-series forecasting framework built on TensorFlow 2.x with Docker containerization and PostgreSQL integration.

```
┌─────────────────────────────────────────────────────────────────┐
│                        TSForecaster                             │
├─────────────────────────────────────────────────────────────────┤
│  Training Container (GPU-enabled)                               │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐ │
│  │   Data Pipeline │  │   Model Engine  │  │  Visualization  │ │
│  │                 │  │                 │  │                 │ │
│  │ • PostgreSQL    │  │ • 13+ Models    │  │ • Real-time     │ │
│  │ • CSV/HDF5      │  │ • 3 Training    │  │ • Post-training │ │
│  │ • Synthetic     │  │   Schemes       │  │ • HTML Reports  │ │
│  │ • Normalization │  │ • Distributional│  │ • TensorBoard   │ │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
           │                        │                        │
           ▼                        ▼                        ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   timeseriesdb  │    │   Checkpoints   │    │   Monitoring    │
│   PostgreSQL    │    │   Results       │    │   Grafana       │
│   Database      │    │   Logs          │    │   Prometheus    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Core Components

### 1. Data Pipeline (`data_pipeline.py`)
Unified data loading and preprocessing system.

**Features:**
- Multi-source support (PostgreSQL, CSV, HDF5, Synthetic)
- Automatic normalization and windowing
- Chronological train/validation/test splitting
- Configurable sequence generation

**Key Classes:**
```python
class DataPipeline:
    def load_data(source_type, config) -> tf.data.Dataset
    def create_sequences(data, seq_len, horizon) -> tf.data.Dataset
    def normalize_features(data) -> Tuple[data, normalizer]
```

### 2. Model Engine (`models/`)
Modular neural network architectures.

**Architecture Hierarchy:**
```
models/
├── base.py              # BaseModel interface
├── mlp.py              # Multi-Layer Perceptron
├── cnn.py              # Convolutional Neural Network
├── mhcnn.py            # Multi-Head CNN
├── rnn.py              # Recurrent Neural Network
├── lstm.py             # Long Short-Term Memory
├── attention.py        # Attention mechanisms
├── informer.py         # Informer transformer
├── decoder.py          # Transformer decoder
└── distributional/     # Quantile regression models
    ├── base.py
    ├── quantile.py
    └── wrappers.py
```

### 3. Training Engine (`trainer.py`, `training/`)
Advanced training schemes and optimization.

**Training Schemes:**
- **Uniform**: Standard random sampling
- **PER**: Prioritized Experience Replay with importance sampling
- **GRAD**: Gradient-based sampling for efficient training

**Key Features:**
- Early stopping and learning rate scheduling
- Checkpointing and model persistence
- TensorBoard integration
- GPU/CPU automatic detection

### 4. Experiment Framework (`experiments/`)
Systematic experiment management and execution.

**Components:**
- YAML-based configuration
- Batch experiment execution
- Result aggregation and comparison
- Automated visualization generation

### 5. Visualization System (`visualization/`)
Two-tier visualization and monitoring.

**Tier 1: Real-time Monitoring**
- Grafana dashboards
- Prometheus metrics collection
- Training progress tracking

**Tier 2: Post-training Analysis**
- Prediction quality assessment
- Error analysis and diagnostics
- Interactive HTML reports

## Data Flow Architecture

### Training Pipeline
```
Raw Data → Data Pipeline → Sequence Generation → Model Training → Evaluation → Visualization
    │            │              │                    │             │            │
    ▼            ▼              ▼                    ▼             ▼            ▼
PostgreSQL   Normalization   Windowing         TensorFlow    Metrics      HTML Report
CSV/HDF5     Feature Eng.    Batching          Training      Validation   Plots
Synthetic    Train/Val/Test  tf.data.Dataset   Checkpoints   K-fold CV    TensorBoard
```

### Inference Pipeline
```
New Data → Data Pipeline → Sequence Prep → Model Inference → Denormalization → Results
    │           │             │               │                │              │
    ▼           ▼             ▼               ▼                ▼              ▼
Same Format  Same Norm.    Same Windows    Loaded Model    Original Scale   Predictions
```

## Design Principles

### 1. Modularity
Each component has a clear interface and can be used independently:
```python
# Independent usage
from data_pipeline import TimeSeriesDataPipeline
from models import LSTM
from trainer import Trainer

# Compose as needed
pipeline = TimeSeriesDataPipeline(config)
model = LSTM(config)
trainer = Trainer(model, config)
```

### 2. Configuration-Driven
All behavior controlled through configuration:
```python
@dataclass
class Config:
    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
    experiment: ExperimentConfig
```

### 3. Type Safety
Comprehensive type hints throughout:
```python
def train_model(
    config: Config,
    model: BaseModel,
    dataset: tf.data.Dataset
) -> TrainingResults:
    ...
```

### 4. Testability
Extensive test coverage (443+ tests):
```
tests/
├── test_models_unit.py      # Model architecture tests
├── test_models_gpu.py       # GPU-specific tests
├── test_data_sources.py     # Data pipeline tests
├── test_trainer_unit.py     # Training logic tests
└── test_pipeline_integration.py  # End-to-end tests
```

## Scalability Architecture

### Horizontal Scaling
```yaml
# Multi-container deployment
services:
  training-worker-1:
    image: tsforecaster:latest
    deploy:
      resources:
        reservations:
          devices: [{"driver": "nvidia", "device_ids": ["0"]}]

  training-worker-2:
    image: tsforecaster:latest
    deploy:
      resources:
        reservations:
          devices: [{"driver": "nvidia", "device_ids": ["1"]}]
```

### Vertical Scaling
```python
# Multi-GPU training
strategy = tf.distribute.MirroredStrategy()
with strategy.scope():
    model = create_model(config)
    model.compile(optimizer='adam', loss='mse')
```

### Data Scaling
```python
# Efficient data loading
dataset = tf.data.Dataset.from_generator(...)
dataset = dataset.batch(batch_size)
dataset = dataset.prefetch(tf.data.AUTOTUNE)
dataset = dataset.cache()  # Cache in memory/disk
```

## Security Architecture

### Container Security
- Non-root user execution
- Read-only filesystems where possible
- Minimal base images (TensorFlow official)
- Secret management via environment variables

### Database Security
- Connection pooling with timeouts
- SQL injection prevention (SQLAlchemy ORM)
- Encrypted connections (SSL/TLS)
- Credential management via .env files

### Data Privacy
- Local data processing (no external APIs)
- Configurable data retention policies
- Audit logging for data access

## Performance Architecture

### Memory Management
```python
# Efficient memory usage
@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        predictions = model(x, training=True)
        loss = loss_fn(y, predictions)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss
```

### GPU Optimization
- Mixed precision training (FP16/FP32)
- Dynamic GPU memory allocation
- Batch size optimization
- Gradient accumulation for large models

### I/O Optimization
- Asynchronous data loading
- Data prefetching and caching
- Parallel data preprocessing
- Efficient serialization (HDF5, TFRecord)

## Monitoring Architecture

### Metrics Collection
```python
# Custom metrics
class TrainingMetrics:
    def __init__(self):
        self.loss_metric = tf.keras.metrics.Mean()
        self.mae_metric = tf.keras.metrics.MeanAbsoluteError()

    def update_state(self, y_true, y_pred, loss):
        self.loss_metric.update_state(loss)
        self.mae_metric.update_state(y_true, y_pred)
```

### Observability Stack
- **Prometheus**: Metrics collection and storage
- **Grafana**: Real-time dashboards and alerting
- **TensorBoard**: Training visualization
- **Structured logging**: JSON-formatted logs

### Health Checks
```python
def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "gpu_available": len(tf.config.list_physical_devices('GPU')) > 0,
        "memory_usage": get_memory_usage(),
        "disk_space": get_disk_space(),
        "database_connection": test_db_connection()
    }
```

## Extension Architecture

### Plugin System
```python
# Custom model registration
@register_model("CustomLSTM")
class CustomLSTM(BaseModel):
    def build_model(self, config):
        # Custom implementation
        pass
```

### Hook System
```python
# Training hooks
class CustomCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        # Custom logic
        pass

trainer.add_callback(CustomCallback())
```

### Configuration Extensions
```yaml
# Custom configuration sections
custom:
  feature_engineering:
    enable_pca: true
    n_components: 10

  model_ensemble:
    enable: true
    models: [LSTM, CNN, Attention]
    weights: [0.5, 0.3, 0.2]
```

## Deployment Architecture

### Development Environment
```bash
# Local development with live code mounting
docker compose up -d
docker compose exec tsforecastertraining bash
```

### Production Environment
```yaml
# Production deployment
version: '3.8'
services:
  tsforecaster:
    image: tsforecaster:v1.0.0
    deploy:
      replicas: 3
      resources:
        limits:
          memory: 16G
          cpus: '8'
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### CI/CD Pipeline
```yaml
# .github/workflows/ci.yml
- name: Build and Test
  run: |
    docker build -t tsforecaster:test .
    docker run tsforecaster:test python3 run_unit_tests.py

- name: Deploy
  if: github.ref == 'refs/heads/main'
  run: |
    docker tag tsforecaster:test tsforecaster:latest
    docker push tsforecaster:latest
```

This architecture provides a robust, scalable foundation for time-series forecasting research and production deployment while maintaining flexibility for experimentation and extension.
