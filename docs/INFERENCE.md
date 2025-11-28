# Forcast Inference Service

Production-ready inference service for deploying trained time-series forecasting models.

## Features

- **REST API**: FastAPI-based HTTP server for easy integration
- **GPU Acceleration**: CUDA support for low-latency predictions
- **Model Loading**: Load any trained checkpoint on-demand
- **Real-time Capable**: Optimized for robot control, trading, and other real-time applications
- **Multi-step Prediction**: Autoregressive forecasting for long horizons

## Quick Start

### 1. Start the Inference Server

```bash
# Start all services (including inference server on port 8000)
docker compose up -d

# Check health
curl http://localhost:8000/health
```

### 2. Load a Trained Model

**✨ NEW: Automatic Config Loading**

Models trained with the latest version automatically save `config.json` with checkpoints.
No need to manually pass configuration!

```bash
# Find available models
ls checkpoints/

# Load model via API (auto-loads config.json)
curl -X POST "http://localhost:8000/load_model?experiment_name=MLP_easy_20251128_181602"

# Optional: provide normalization params for denormalization
curl -X POST "http://localhost:8000/load_model?experiment_name=MLP_easy_20251128_181602" \
  -H "Content-Type: application/json" \
  -d '{
    "normalization_params": {
      "mean": [0.0, 0.0, 0.0, 0.0, 0.0],
      "std": [1.0, 1.0, 1.0, 1.0, 1.0]
    }
  }'
```

**Legacy Support (for old checkpoints without config.json):**

```bash
curl -X POST http://localhost:8000/load_model \
  -H "Content-Type: application/json" \
  -d '{
    "experiment_name": "MLP_easy_20251128_181602",
    "config_dict": {
      "data": {
        "product": "easy",
        "source_type": "synthetic",
        "sequence_length": 12,
        "forecast_horizon": 1,
        "features": ["open", "high", "low", "close", "volume"]
      },
      "model": {
        "model_type": "MLP",
        "hidden_units": [64, 32],
        "dropout": 0.1,
        "activation": "relu"
      }
    },
    "normalization_params": {
      "mean": [0.0, 0.0, 0.0, 0.0, 0.0],
      "std": [1.0, 1.0, 1.0, 1.0, 1.0]
    }
  }'
```

### 3. Make Predictions

```bash
# Single-step prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "input_sequence": [
      [1.0, 2.0, 3.0, 4.0, 5.0],
      [1.1, 2.1, 3.1, 4.1, 5.1],
      [1.2, 2.2, 3.2, 4.2, 5.2],
      [1.3, 2.3, 3.3, 4.3, 5.3],
      [1.4, 2.4, 3.4, 4.4, 5.4],
      [1.5, 2.5, 3.5, 4.5, 5.5],
      [1.6, 2.6, 3.6, 4.6, 5.6],
      [1.7, 2.7, 3.7, 4.7, 5.7],
      [1.8, 2.8, 3.8, 4.8, 5.8],
      [1.9, 2.9, 3.9, 4.9, 5.9],
      [2.0, 3.0, 4.0, 5.0, 6.0],
      [2.1, 3.1, 4.1, 5.1, 6.1]
    ],
    "denormalize": false
  }'

# Multi-step prediction
curl -X POST http://localhost:8000/predict_sequence \
  -H "Content-Type: application/json" \
  -d '{
    "initial_sequence": [...],
    "num_steps": 10,
    "denormalize": false
  }'
```

## Python Client Example

**✨ NEW: Simplified with auto-loading**

```python
import requests
import numpy as np

# Initialize client
base_url = "http://localhost:8000"

# Load model (auto-loads config.json - no manual config needed!)
load_response = requests.post(
    f"{base_url}/load_model",
    params={"experiment_name": "MLP_easy_20251128_181602"}
)

print(load_response.json())
# {'status': 'success', 'message': '...', 'model_type': 'MLP', 'load_method': 'auto-loaded from config.json'}

# Make prediction
input_data = np.random.randn(12, 5)  # (sequence_length, features)

response = requests.post(
    f"{base_url}/predict",
    json={
        "input_sequence": input_data.tolist(),
        "denormalize": False
    }
)

predictions = np.array(response.json()['predictions'])
print(f"Predictions: {predictions}")
```

**Legacy (for old checkpoints):**

```python
# Load model with manual config
load_response = requests.post(
    f"{base_url}/load_model",
    json={
        "experiment_name": "MLP_easy_20251128_181602",
        "config_dict": {...},  # Full config
        "normalization_params": {...}
    }
)
```

**Batch prediction example (10x faster!):**

```python
import requests
import numpy as np

base_url = "http://localhost:8000"

# Generate batch of sequences
batch_size = 100
input_sequences = np.random.randn(batch_size, 12, 5)  # (batch_size, seq_len, features)

# Single API call for entire batch
response = requests.post(
    f"{base_url}/predict_batch",
    json={
        "input_sequences": input_sequences.tolist(),
        "denormalize": False
    }
)

result = response.json()
print(f"Processed {result['batch_size']} sequences in {result['inference_time_ms']:.2f}ms")
print(f"Average: {result['avg_inference_time_ms']:.2f}ms per sequence")

predictions = np.array(result['predictions'])  # Shape: (batch_size, forecast_horizon, output_dim)
```

## Robot Control Demo

See `examples/robot_control_demo.py` for a complete example of using the inference server for real-time robot control (simulating the RSS boat paper scenario).

```bash
# Run the demo (requires inference server running)
docker compose exec forcasttraining python3 examples/robot_control_demo.py
```

The demo shows:
- Real-time state estimation
- Model-based predictive control
- Target tracking
- Graceful fallback when model is unavailable

## API Endpoints

### `GET /health`
Check server health and model status.

**Response**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_type": "MLP",
  "checkpoint_path": "checkpoints/MLP_easy_20251128_181602"
}
```

### `POST /load_model`
Load a trained model checkpoint.

**Parameters**:
- `experiment_name`: Name of experiment (e.g., "MLP_easy_20251128_181602")
- `checkpoint_dir`: Base checkpoint directory (default: "./checkpoints")
- `config_dict`: Model configuration dictionary (required)
- `normalization_params`: Normalization parameters (optional)

### `POST /predict`
Make single-step prediction.

**Request**:
```json
{
  "input_sequence": [[...]],  // Shape: (sequence_length, num_features)
  "denormalize": true
}
```

**Response**:
```json
{
  "predictions": [[...]],  // Shape: (forecast_horizon, output_dim)
  "model_type": "MLP",
  "sequence_length": 12,
  "forecast_horizon": 1,
  "inference_time_ms": 3.45  // Time taken for inference in milliseconds
}
```

### `POST /predict_sequence`
Make multi-step autoregressive prediction.

**Request**:
```json
{
  "initial_sequence": [[...]],  // Shape: (sequence_length, num_features)
  "num_steps": 10,
  "denormalize": true
}
```

### `POST /predict_batch` ⚡ NEW

**Batch prediction endpoint for high-throughput inference.**

Process multiple sequences in a single API call - **up to 10x faster** than individual predictions!

**Request**:
```json
{
  "input_sequences": [
    [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]],  // sequence 1
    [[2.0, 3.0], [2.1, 3.1], [2.2, 3.2]],  // sequence 2
    [[3.0, 4.0], [3.1, 4.1], [3.2, 4.2]]   // sequence 3
  ],  // Shape: (batch_size, sequence_length, num_features)
  "denormalize": true
}
```

**Response**:
```json
{
  "predictions": [
    [[...]], // prediction for sequence 1
    [[...]], // prediction for sequence 2
    [[...]]  // prediction for sequence 3
  ],
  "model_type": "MLP",
  "batch_size": 3,
  "inference_time_ms": 5.2,
  "avg_inference_time_ms": 1.7
}
```

**Benefits**:
- 🚀 **10x faster** than calling `/predict` multiple times
- 💰 Lower network overhead
- 🎯 Better GPU utilization
- 📊 Ideal for high-throughput applications

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run server locally (no Docker)
python inference_server.py

# Server runs on http://localhost:8000
# API docs at http://localhost:8000/docs
```

## Performance Profiling

The inference engine and server include built-in timing profiling:

### InferenceEngine Profiling

- **Model Loading**: Logs total time to load checkpoint and initialize model
- **Prediction**: Tracks inference time (model forward pass) and total time
- **Sequence Prediction**: Tracks per-step time and total sequence time

Example logs:
```
2025-11-28 19:18:43,203 - inference_engine - INFO - Model loaded: MLP (took 0.43s)
2025-11-28 19:18:43,206 - inference_engine - DEBUG - Prediction completed: batch_size=1, inference=2.98ms, total=3.36ms
2025-11-28 19:18:43,229 - inference_engine - DEBUG - Sequence prediction completed: num_steps=10, avg_step=2.20ms, total=21.98ms
```

### API Server Profiling

All prediction endpoints return `inference_time_ms` in the response and log timing information:

```
2025-11-28 19:18:03,715 - inference_server - INFO - Prediction request: prediction=3.09ms, total=3.11ms
2025-11-28 19:18:03,735 - inference_server - INFO - Sequence prediction request: num_steps=5, prediction=12.31ms, total=12.33ms
```

### Testing Profiling

Run the profiling test to see detailed timing information:

```bash
docker compose exec forcasttraining python3 test_profiling.py
```

## Production Deployment

### Performance Considerations

1. **GPU**: Inference service has GPU access for low-latency predictions
2. **Batch Size**: For high-throughput, batch multiple requests
3. **Model Loading**: Load model once on startup, not per request
4. **Caching**: Consider caching recent predictions for duplicate requests
5. **Profiling**: Monitor `inference_time_ms` in responses to track performance

### Monitoring

- **Health Checks**: Use `/health` endpoint for readiness probes
- **Metrics**: Add Prometheus metrics for production monitoring
- **Logging**: All requests logged with timestamps and latencies
- **Profiling**: Built-in timing metrics for model loading and predictions

### Security

- **Read-only Checkpoints**: Checkpoint volumes mounted read-only
- **Non-root User**: Container runs as `ubuntu` user (UID 1000)
- **Network**: Only expose port 8000, restrict access in production

## Troubleshooting

### Model Not Loading

```bash
# Check checkpoint exists
ls checkpoints/MLP_easy_20251128_181602/

# Check logs
docker compose logs inference
```

### Prediction Errors

- Verify input shape matches `sequence_length` and `num_features`
- Check normalization (input should be normalized if model was trained on normalized data)
- Ensure model supports the requested `forecast_horizon`

### Performance Issues

- Check GPU availability: `docker compose exec inference nvidia-smi`
- Monitor latency in logs
- Consider batch processing for high throughput

## Completed Features

1. ✅ **Save Config**: Models now automatically save `config.json` with checkpoints
2. ✅ **Auto-loading**: Automatic config loading from checkpoints (no manual config needed!)
3. ✅ **Profiling**: Built-in timing metrics for all operations
4. ✅ **Batch Inference**: High-throughput batch prediction endpoint (10x faster!)

## Next Steps

1. **Model Registry**: Implement model versioning and A/B testing
2. **Metrics**: Add Prometheus metrics for monitoring
