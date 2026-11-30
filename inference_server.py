#!/usr/bin/env python3
"""
REST API Server for Forcast model inference.

Provides HTTP endpoints for real-time predictions using trained models.
Designed for robot control, trading systems, and other real-time applications.
"""

import logging
import random
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from config import Config, DataConfig, LoggingConfig, ModelConfig, TrainingConfig
from inference_engine import InferenceEngine
from model_registry import ModelRegistry

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# Prometheus Metrics
# ============================================================================

# Request counters
prediction_requests_total = Counter(
    "tsforecaster_prediction_requests_total",
    "Total number of prediction requests",
    ["model_version", "endpoint"],
)

prediction_errors_total = Counter(
    "tsforecaster_prediction_errors_total",
    "Total number of prediction errors",
    ["model_version", "endpoint", "error_type"],
)

# Latency histograms
prediction_duration_seconds = Histogram(
    "tsforecaster_prediction_duration_seconds",
    "Time spent processing prediction requests",
    ["model_version", "endpoint"],
    buckets=(
        0.001,
        0.005,
        0.01,
        0.025,
        0.05,
        0.075,
        0.1,
        0.25,
        0.5,
        0.75,
        1.0,
        2.5,
        5.0,
        7.5,
        10.0,
    ),
)

# Model version selection (for A/B testing analytics)
model_version_selections = Counter(
    "tsforecaster_model_version_selections_total",
    "Number of times each model version was selected for inference",
    ["model_name", "version"],
)

# Loaded models gauge
loaded_models_count = Gauge(
    "tsforecaster_loaded_models_count", "Number of currently loaded model versions"
)

# Traffic weight gauge
model_traffic_weight = Gauge(
    "tsforecaster_model_traffic_weight",
    "Configured traffic weight for each model version",
    ["model_name", "version"],
)


# Pydantic models for API
class PredictionRequest(BaseModel):
    """Request model for single prediction."""

    input_sequence: list[list[float]] = Field(
        ..., description="Input sequence of shape (sequence_length, num_features)"
    )
    denormalize: bool = Field(
        default=True, description="Whether to denormalize the output"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "input_sequence": [
                    [1.0, 2.0, 3.0, 4.0, 5.0],  # timestep 1
                    [1.1, 2.1, 3.1, 4.1, 5.1],  # timestep 2
                    # ... more timesteps
                ],
                "denormalize": True,
            }
        }


class SequencePredictionRequest(BaseModel):
    """Request model for multi-step prediction."""

    initial_sequence: list[list[float]] = Field(
        ...,
        description="Initial input sequence of shape (sequence_length, num_features)",
    )
    num_steps: int = Field(
        ..., ge=1, le=1000, description="Number of steps to predict ahead"
    )
    denormalize: bool = Field(default=True)


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction."""

    input_sequences: list[list[list[float]]] = Field(
        ...,
        description=(
            "Batch of input sequences of shape (batch_size, sequence_length, "
            "num_features)"
        ),
    )
    denormalize: bool = Field(
        default=True, description="Whether to denormalize the output"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "input_sequences": [
                    [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]],  # sequence 1
                    [[2.0, 3.0, 4.0], [2.1, 3.1, 4.1]],  # sequence 2
                ],
                "denormalize": True,
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions."""

    predictions: list[list[float]] = Field(
        ...,
        description=(
            "Predictions of shape (forecast_horizon, output_dim) or (num_steps, "
            "output_dim)"
        ),
    )
    model_type: str
    sequence_length: int
    forecast_horizon: int
    inference_time_ms: float | None = Field(
        default=None, description="Time taken for inference in milliseconds"
    )
    model_version: str | None = Field(
        default=None,
        description="Model version ID that served this request (for A/B testing)",
    )


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""

    predictions: list[list[list[float]]] = Field(
        ...,
        description=(
            "Batch predictions of shape (batch_size, forecast_horizon, output_dim)"
        ),
    )
    model_type: str
    sequence_length: int
    forecast_horizon: int
    batch_size: int
    inference_time_ms: float = Field(
        description="Total time taken for batch inference in milliseconds"
    )
    avg_inference_time_ms: float = Field(
        description="Average time per sample in milliseconds"
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_type: str | None = None
    checkpoint_path: str | None = None


# Global inference engines for A/B testing
inference_engines: dict[str, InferenceEngine] = {}  # {model_version_id: engine}
model_registry: ModelRegistry | None = None
default_model_name: str | None = None

# Legacy single-model support
inference_engine: InferenceEngine | None = None


# Create FastAPI app
app = FastAPI(
    title="Forcast Inference Server",
    description="REST API for time-series forecasting using trained Forcast models",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event():
    """Initialize server on startup."""
    logger.info("Inference server starting...")
    logger.info("Model will be loaded on first request or via /load_model endpoint")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": inference_engine is not None,
        "model_type": inference_engine.config.model.model_type
        if inference_engine
        else None,
        "checkpoint_path": str(inference_engine.checkpoint_path)
        if inference_engine
        else None,
    }


@app.post("/load_model")
async def load_model_endpoint(
    experiment_name: str,
    checkpoint_dir: str = "./checkpoints",
    config_dict: dict | None = None,
    normalization_params: dict | None = None,
):
    """
    Load a model from checkpoint.

    Automatically loads config from config.json if available, otherwise requires
    config_dict.

    Args:
        experiment_name: Name of the experiment (e.g., 'MLP_easy_20251128_180313')
        checkpoint_dir: Base checkpoint directory
        config_dict: Configuration dict (optional if config.json exists in checkpoint
        dir)
        normalization_params: Dict with 'mean' and 'std' arrays (optional)
    """
    global inference_engine

    try:
        load_start_time = time.time()

        # Try auto-loading from config.json first
        config_path = Path(checkpoint_dir) / experiment_name / "config.json"

        if config_path.exists():
            # Auto-load from config.json
            logger.info(f"Auto-loading config from: {config_path}")
            inference_engine = InferenceEngine.from_experiment(
                experiment_name=experiment_name,
                checkpoint_dir=checkpoint_dir,
                normalization_params=normalization_params,
            )
            load_method = "auto-loaded from config.json"

        elif config_dict is not None:
            # Manual loading from provided config_dict
            logger.info("Loading model with provided config_dict")
            checkpoint_path = Path(checkpoint_dir) / experiment_name / experiment_name

            # Reconstruct Config from dict
            config = Config(
                data=DataConfig(**config_dict["data"]),
                model=ModelConfig(**config_dict["model"]),
                training=TrainingConfig(**config_dict.get("training", {})),
                logging=LoggingConfig(**config_dict.get("logging", {})),
            )

            inference_engine = InferenceEngine(
                checkpoint_path=checkpoint_path,
                config=config,
                normalization_params=normalization_params,
            )
            load_method = "loaded from provided config_dict"

        else:
            # Neither config.json nor config_dict available
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No config.json found at {config_path} and no config_dict "
                    "provided. "
                    "Either provide config_dict or use a checkpoint with saved "
                    "config.json."
                ),
            )

        load_time = time.time() - load_start_time

        logger.info(f"Model {load_method} via API in {load_time:.2f}s")

        return {
            "status": "success",
            "message": f"Model loaded from {experiment_name}",
            "model_type": inference_engine.config.model.model_type,
            "load_method": load_method,
            "load_time_s": load_time,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading model: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make a single-step prediction.

    The input sequence should be normalized if the model was trained on normalized data.
    Set denormalize=True to get predictions in original scale.
    """
    if inference_engine is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Call /load_model first."
        )

    try:
        request_start_time = time.time()

        # Convert to numpy array
        input_array = np.array(request.input_sequence, dtype=np.float32)

        # Make prediction
        prediction_start = time.time()
        predictions = inference_engine.predict(
            input_array, denormalize=request.denormalize
        )
        prediction_time = time.time() - prediction_start

        total_time = time.time() - request_start_time

        logger.info(
            f"Prediction request: prediction={prediction_time * 1000:.2f}ms, "
            f"total={total_time * 1000:.2f}ms"
        )

        return {
            "predictions": predictions.tolist(),
            "model_type": inference_engine.config.model.model_type,
            "sequence_length": inference_engine.config.data.sequence_length,
            "forecast_horizon": inference_engine.config.data.forecast_horizon,
            "inference_time_ms": prediction_time * 1000,
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/predict_sequence", response_model=PredictionResponse)
async def predict_sequence(request: SequencePredictionRequest):
    """
    Make multi-step prediction using autoregressive approach.

    Each prediction is fed back as input for the next step.
    Useful for long-horizon forecasting.
    """
    if inference_engine is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Call /load_model first."
        )

    try:
        request_start_time = time.time()

        # Convert to numpy array
        input_array = np.array(request.initial_sequence, dtype=np.float32)

        # Make sequence prediction
        prediction_start = time.time()
        predictions = inference_engine.predict_sequence(
            initial_input=input_array,
            num_steps=request.num_steps,
            denormalize=request.denormalize,
        )
        prediction_time = time.time() - prediction_start

        total_time = time.time() - request_start_time

        logger.info(
            f"Sequence prediction request: num_steps={request.num_steps}, "
            f"prediction={prediction_time * 1000:.2f}ms, "
            f"total={total_time * 1000:.2f}ms"
        )

        return {
            "predictions": predictions.tolist(),
            "model_type": inference_engine.config.model.model_type,
            "sequence_length": inference_engine.config.data.sequence_length,
            "forecast_horizon": request.num_steps,
            "inference_time_ms": prediction_time * 1000,
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Sequence prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Make batch predictions for multiple sequences.

    Optimized for high-throughput inference by processing all sequences in a single
    batch.
    More efficient than calling /predict multiple times.

    The input sequences should be normalized if the model was trained on normalized
    data.
    Set denormalize=True to get predictions in original scale.
    """
    if inference_engine is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Call /load_model first."
        )

    try:
        request_start_time = time.time()

        # Convert to numpy array (batch_size, sequence_length, num_features)
        input_array = np.array(request.input_sequences, dtype=np.float32)
        batch_size = input_array.shape[0]

        # Make batch prediction
        prediction_start = time.time()
        predictions = inference_engine.predict(
            input_array, denormalize=request.denormalize
        )
        prediction_time = time.time() - prediction_start

        total_time = time.time() - request_start_time
        avg_time = prediction_time / batch_size if batch_size > 0 else 0

        logger.info(
            f"Batch prediction request: batch_size={batch_size}, "
            f"total_inference={prediction_time * 1000:.2f}ms, "
            f"avg_per_sample={avg_time * 1000:.2f}ms, "
            f"total={total_time * 1000:.2f}ms"
        )

        return {
            "predictions": predictions.tolist(),
            "model_type": inference_engine.config.model.model_type,
            "sequence_length": inference_engine.config.data.sequence_length,
            "forecast_horizon": inference_engine.config.data.forecast_horizon,
            "batch_size": batch_size,
            "inference_time_ms": prediction_time * 1000,
            "avg_inference_time_ms": avg_time * 1000,
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


# ============================================================================
# A/B Testing Endpoints
# ============================================================================


@app.post("/registry/init")
async def init_registry(registry_dir: str = "./model_registry"):
    """
    Initialize model registry connection.

    Args:
        registry_dir: Path to registry directory
    """
    global model_registry

    try:
        model_registry = ModelRegistry(Path(registry_dir))
        models = model_registry.list_models()

        return {
            "status": "success",
            "message": f"Registry initialized at {registry_dir}",
            "num_models": len(models),
            "models": models,
        }
    except Exception as e:
        logger.error(f"Error initializing registry: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/registry/load_production")
async def load_production_models(
    model_name: str,
    checkpoint_dir: str = "./checkpoints",
    normalization_params: dict | None = None,
):
    """
    Load all production versions of a model for A/B testing.

    Loads all versions marked as PRODUCTION and sets up traffic routing
    based on their configured weights.

    Args:
        model_name: Name of the model (e.g., "btc_forecaster")
        checkpoint_dir: Base checkpoint directory
        normalization_params: Optional normalization parameters
    """
    global inference_engines, default_model_name

    if model_registry is None:
        raise HTTPException(
            status_code=503,
            detail="Registry not initialized. Call /registry/init first.",
        )

    try:
        load_start_time = time.time()

        # Get all production versions
        prod_versions = model_registry.get_production_versions(model_name)

        if not prod_versions:
            raise HTTPException(
                status_code=404, detail=f"No production versions found for {model_name}"
            )

        # Load each version
        loaded_versions = []
        for metadata in prod_versions:
            version_id = f"{model_name}_v{metadata.version}"

            # Load inference engine
            experiment_path = Path(checkpoint_dir) / metadata.experiment_name
            config_path = experiment_path / "config.json"

            if not config_path.exists():
                logger.warning(f"Config not found for {version_id}, skipping")
                continue

            engine = InferenceEngine.from_experiment(
                experiment_name=metadata.experiment_name,
                checkpoint_dir=checkpoint_dir,
                normalization_params=normalization_params,
            )

            inference_engines[version_id] = engine
            loaded_versions.append(
                {
                    "version": metadata.version,
                    "traffic_weight": metadata.traffic_weight,
                    "val_loss": metadata.metrics.val_loss,
                    "stage": metadata.stage.value,
                }
            )

            logger.info(
                f"Loaded {version_id}: traffic={metadata.traffic_weight}%, "
                f"val_loss={metadata.metrics.val_loss:.4f}"
            )

            # Update traffic weight gauge
            parts = version_id.rsplit("_v", 1)
            if len(parts) == 2:
                mdl_name, ver = parts
                model_traffic_weight.labels(model_name=mdl_name, version=ver).set(
                    metadata.traffic_weight
                )

        default_model_name = model_name
        load_time = time.time() - load_start_time

        # Update loaded models gauge
        loaded_models_count.set(len(inference_engines))

        # Validate traffic weights
        total_weight = sum(v["traffic_weight"] for v in loaded_versions)
        if abs(total_weight - 100.0) > 0.1 and total_weight > 0:
            logger.warning(
                f"Traffic weights sum to {total_weight}%, not 100%. "
                f"Weights will be normalized during routing."
            )

        return {
            "status": "success",
            "model_name": model_name,
            "versions_loaded": len(loaded_versions),
            "versions": loaded_versions,
            "total_traffic_weight": total_weight,
            "load_time_s": load_time,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading production models: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


def _select_model_version() -> str:
    """
    Select a model version based on traffic weights.

    Returns:
        Version ID to use for inference
    """
    if not inference_engines:
        raise ValueError("No models loaded")

    # If only one model, use it
    if len(inference_engines) == 1:
        return list(inference_engines.keys())[0]

    # Get weights from registry
    version_weights = {}
    total_weight = 0.0

    for version_id in inference_engines:
        # Parse version_id: "model_name_v{version}"
        parts = version_id.rsplit("_v", 1)
        if len(parts) != 2:
            continue

        model_name, version_str = parts
        version = int(version_str)

        try:
            metadata = model_registry.get_version(model_name, version)
            weight = metadata.traffic_weight
            version_weights[version_id] = weight
            total_weight += weight
        except Exception as e:
            logger.warning(f"Could not get weight for {version_id}: {e}")
            version_weights[version_id] = 0.0

    # If no weights configured, use uniform distribution
    if total_weight == 0:
        return random.choice(list(inference_engines.keys()))

    # Weighted random selection
    rand = random.uniform(0, total_weight)
    cumulative = 0.0

    for version_id, weight in version_weights.items():
        cumulative += weight
        if rand <= cumulative:
            return version_id

    # Fallback (shouldn't reach here)
    return list(inference_engines.keys())[0]


@app.post("/predict_ab", response_model=PredictionResponse)
async def predict_ab(
    request: PredictionRequest, x_model_version: str | None = Header(None)
):
    """
    Make prediction with A/B testing support.

    Automatically routes to a model version based on traffic weights,
    or uses the specified version if provided via X-Model-Version header.

    Headers:
        X-Model-Version: Optional version ID (e.g., "btc_forecaster_v2")
    """
    if not inference_engines:
        raise HTTPException(
            status_code=503,
            detail="No models loaded. Call /registry/load_production first.",
        )

    version_id = None
    try:
        request_start_time = time.time()

        # Select model version
        if x_model_version and x_model_version in inference_engines:
            version_id = x_model_version
            logger.info(f"Using requested version: {version_id}")
        else:
            version_id = _select_model_version()
            logger.info(f"Selected version by weight: {version_id}")

        engine = inference_engines[version_id]

        # Record version selection
        parts = version_id.rsplit("_v", 1)
        if len(parts) == 2:
            model_name, version = parts
            model_version_selections.labels(
                model_name=model_name, version=version
            ).inc()

        # Convert to numpy array
        input_array = np.array(request.input_sequence, dtype=np.float32)

        # Make prediction with timing
        prediction_start = time.time()
        predictions = engine.predict(input_array, denormalize=request.denormalize)
        prediction_time = time.time() - prediction_start

        total_time = time.time() - request_start_time

        # Record metrics
        prediction_requests_total.labels(
            model_version=version_id, endpoint="predict_ab"
        ).inc()

        prediction_duration_seconds.labels(
            model_version=version_id, endpoint="predict_ab"
        ).observe(prediction_time)

        logger.info(
            f"A/B prediction: version={version_id}, "
            f"prediction={prediction_time * 1000:.2f}ms, "
            f"total={total_time * 1000:.2f}ms"
        )

        return {
            "predictions": predictions.tolist(),
            "model_type": engine.config.model.model_type,
            "sequence_length": engine.config.data.sequence_length,
            "forecast_horizon": engine.config.data.forecast_horizon,
            "inference_time_ms": prediction_time * 1000,
            "model_version": version_id,
        }

    except ValueError as e:
        # Record error metrics
        if version_id:
            prediction_errors_total.labels(
                model_version=version_id, endpoint="predict_ab", error_type="validation"
            ).inc()
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        # Record error metrics
        if version_id:
            prediction_errors_total.labels(
                model_version=version_id, endpoint="predict_ab", error_type="internal"
            ).inc()
        logger.error(f"A/B prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/metrics")
async def metrics():
    """
    Prometheus metrics endpoint.

    Exposes metrics for monitoring:
    - tsforecaster_prediction_requests_total: Request counter by version and endpoint
    - tsforecaster_prediction_errors_total: Error counter by version, endpoint, and
    error type
    - tsforecaster_prediction_duration_seconds: Latency histogram by version and
    endpoint
    - tsforecaster_model_version_selections_total: Version selection counter for A/B
    testing
    - tsforecaster_loaded_models_count: Number of loaded model versions
    - tsforecaster_model_traffic_weight: Configured traffic weights
    """
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/registry/status")
async def registry_status():
    """Get current registry and loaded models status."""
    if model_registry is None:
        return {"registry_initialized": False, "loaded_models": 0, "versions": []}

    # Get info about loaded models
    loaded_versions = []
    for version_id, engine in inference_engines.items():
        # Parse version_id
        parts = version_id.rsplit("_v", 1)
        if len(parts) == 2:
            model_name, version_str = parts
            version = int(version_str)

            try:
                metadata = model_registry.get_version(model_name, version)
                loaded_versions.append(
                    {
                        "version_id": version_id,
                        "model_name": model_name,
                        "version": version,
                        "traffic_weight": metadata.traffic_weight,
                        "stage": metadata.stage.value,
                        "model_type": engine.config.model.model_type,
                        "val_loss": metadata.metrics.val_loss,
                    }
                )
            except Exception as e:
                logger.warning(f"Could not get metadata for {version_id}: {e}")

    return {
        "registry_initialized": True,
        "default_model_name": default_model_name,
        "loaded_models": len(inference_engines),
        "versions": loaded_versions,
        "total_traffic_weight": sum(v["traffic_weight"] for v in loaded_versions),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
