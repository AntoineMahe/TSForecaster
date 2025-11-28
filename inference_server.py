#!/usr/bin/env python3
"""
REST API Server for Forcast model inference.

Provides HTTP endpoints for real-time predictions using trained models.
Designed for robot control, trading systems, and other real-time applications.
"""

import logging
import time
import random
import numpy as np
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from pathlib import Path

from inference_engine import InferenceEngine
from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from model_registry import ModelRegistry, DeploymentStage


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Pydantic models for API
class PredictionRequest(BaseModel):
    """Request model for single prediction."""
    input_sequence: List[List[float]] = Field(
        ...,
        description="Input sequence of shape (sequence_length, num_features)"
    )
    denormalize: bool = Field(
        default=True,
        description="Whether to denormalize the output"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "input_sequence": [
                    [1.0, 2.0, 3.0, 4.0, 5.0],  # timestep 1
                    [1.1, 2.1, 3.1, 4.1, 5.1],  # timestep 2
                    # ... more timesteps
                ],
                "denormalize": True
            }
        }


class SequencePredictionRequest(BaseModel):
    """Request model for multi-step prediction."""
    initial_sequence: List[List[float]] = Field(
        ...,
        description="Initial input sequence of shape (sequence_length, num_features)"
    )
    num_steps: int = Field(
        ...,
        ge=1,
        le=1000,
        description="Number of steps to predict ahead"
    )
    denormalize: bool = Field(default=True)


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction."""
    input_sequences: List[List[List[float]]] = Field(
        ...,
        description="Batch of input sequences of shape (batch_size, sequence_length, num_features)"
    )
    denormalize: bool = Field(
        default=True,
        description="Whether to denormalize the output"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "input_sequences": [
                    [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]],  # sequence 1
                    [[2.0, 3.0, 4.0], [2.1, 3.1, 4.1]],  # sequence 2
                ],
                "denormalize": True
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predictions: List[List[float]] = Field(
        ...,
        description="Predictions of shape (forecast_horizon, output_dim) or (num_steps, output_dim)"
    )
    model_type: str
    sequence_length: int
    forecast_horizon: int
    inference_time_ms: Optional[float] = Field(
        default=None,
        description="Time taken for inference in milliseconds"
    )


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[List[List[float]]] = Field(
        ...,
        description="Batch predictions of shape (batch_size, forecast_horizon, output_dim)"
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
    model_type: Optional[str] = None
    checkpoint_path: Optional[str] = None


# Global inference engines for A/B testing
inference_engines: Dict[str, InferenceEngine] = {}  # {model_version_id: engine}
model_registry: Optional[ModelRegistry] = None
default_model_name: Optional[str] = None


# Create FastAPI app
app = FastAPI(
    title="Forcast Inference Server",
    description="REST API for time-series forecasting using trained Forcast models",
    version="1.0.0"
)


@app.on_event("startup")
async def load_model():
    """Load model on startup."""
    global inference_engine

    # TODO: Load from environment variables or config file
    # For now, we'll load on-demand when first request comes in
    logger.info("Inference server starting...")
    logger.info("Model will be loaded on first request")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": inference_engine is not None,
        "model_type": inference_engine.config.model.model_type if inference_engine else None,
        "checkpoint_path": str(inference_engine.checkpoint_path) if inference_engine else None
    }


@app.post("/load_model")
async def load_model_endpoint(
    experiment_name: str,
    checkpoint_dir: str = "./checkpoints",
    config_dict: Optional[Dict] = None,
    normalization_params: Optional[Dict] = None
):
    """
    Load a model from checkpoint.

    Automatically loads config from config.json if available, otherwise requires config_dict.

    Args:
        experiment_name: Name of the experiment (e.g., 'MLP_easy_20251128_180313')
        checkpoint_dir: Base checkpoint directory
        config_dict: Configuration dict (optional if config.json exists in checkpoint dir)
        normalization_params: Dict with 'mean' and 'std' arrays (optional)
    """
    global inference_engine

    try:
        load_start_time = time.time()

        # Try auto-loading from config.json first
        config_path = Path(checkpoint_dir) / experiment_name / 'config.json'

        if config_path.exists():
            # Auto-load from config.json
            logger.info(f"Auto-loading config from: {config_path}")
            inference_engine = InferenceEngine.from_experiment(
                experiment_name=experiment_name,
                checkpoint_dir=checkpoint_dir,
                normalization_params=normalization_params
            )
            load_method = "auto-loaded from config.json"

        elif config_dict is not None:
            # Manual loading from provided config_dict
            logger.info("Loading model with provided config_dict")
            checkpoint_path = Path(checkpoint_dir) / experiment_name / experiment_name

            # Reconstruct Config from dict
            config = Config(
                data=DataConfig(**config_dict['data']),
                model=ModelConfig(**config_dict['model']),
                training=TrainingConfig(**config_dict.get('training', {})),
                logging=LoggingConfig(**config_dict.get('logging', {}))
            )

            inference_engine = InferenceEngine(
                checkpoint_path=checkpoint_path,
                config=config,
                normalization_params=normalization_params
            )
            load_method = "loaded from provided config_dict"

        else:
            # Neither config.json nor config_dict available
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No config.json found at {config_path} and no config_dict provided. "
                    f"Either provide config_dict or use a checkpoint with saved config.json."
                )
            )

        load_time = time.time() - load_start_time

        logger.info(f"Model {load_method} via API in {load_time:.2f}s")

        return {
            "status": "success",
            "message": f"Model loaded from {experiment_name}",
            "model_type": inference_engine.config.model.model_type,
            "load_method": load_method,
            "load_time_s": load_time
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading model: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make a single-step prediction.

    The input sequence should be normalized if the model was trained on normalized data.
    Set denormalize=True to get predictions in original scale.
    """
    if inference_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Call /load_model first."
        )

    try:
        request_start_time = time.time()

        # Convert to numpy array
        input_array = np.array(request.input_sequence, dtype=np.float32)

        # Make prediction
        prediction_start = time.time()
        predictions = inference_engine.predict(
            input_array,
            denormalize=request.denormalize
        )
        prediction_time = time.time() - prediction_start

        total_time = time.time() - request_start_time

        logger.info(
            f"Prediction request: prediction={prediction_time*1000:.2f}ms, "
            f"total={total_time*1000:.2f}ms"
        )

        return {
            "predictions": predictions.tolist(),
            "model_type": inference_engine.config.model.model_type,
            "sequence_length": inference_engine.config.data.sequence_length,
            "forecast_horizon": inference_engine.config.data.forecast_horizon,
            "inference_time_ms": prediction_time * 1000
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_sequence", response_model=PredictionResponse)
async def predict_sequence(request: SequencePredictionRequest):
    """
    Make multi-step prediction using autoregressive approach.

    Each prediction is fed back as input for the next step.
    Useful for long-horizon forecasting.
    """
    if inference_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Call /load_model first."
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
            denormalize=request.denormalize
        )
        prediction_time = time.time() - prediction_start

        total_time = time.time() - request_start_time

        logger.info(
            f"Sequence prediction request: num_steps={request.num_steps}, "
            f"prediction={prediction_time*1000:.2f}ms, total={total_time*1000:.2f}ms"
        )

        return {
            "predictions": predictions.tolist(),
            "model_type": inference_engine.config.model.model_type,
            "sequence_length": inference_engine.config.data.sequence_length,
            "forecast_horizon": request.num_steps,
            "inference_time_ms": prediction_time * 1000
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Sequence prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Make batch predictions for multiple sequences.

    Optimized for high-throughput inference by processing all sequences in a single batch.
    More efficient than calling /predict multiple times.

    The input sequences should be normalized if the model was trained on normalized data.
    Set denormalize=True to get predictions in original scale.
    """
    if inference_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Call /load_model first."
        )

    try:
        request_start_time = time.time()

        # Convert to numpy array (batch_size, sequence_length, num_features)
        input_array = np.array(request.input_sequences, dtype=np.float32)
        batch_size = input_array.shape[0]

        # Make batch prediction
        prediction_start = time.time()
        predictions = inference_engine.predict(
            input_array,
            denormalize=request.denormalize
        )
        prediction_time = time.time() - prediction_start

        total_time = time.time() - request_start_time
        avg_time = prediction_time / batch_size if batch_size > 0 else 0

        logger.info(
            f"Batch prediction request: batch_size={batch_size}, "
            f"total_inference={prediction_time*1000:.2f}ms, "
            f"avg_per_sample={avg_time*1000:.2f}ms, "
            f"total={total_time*1000:.2f}ms"
        )

        return {
            "predictions": predictions.tolist(),
            "model_type": inference_engine.config.model.model_type,
            "sequence_length": inference_engine.config.data.sequence_length,
            "forecast_horizon": inference_engine.config.data.forecast_horizon,
            "batch_size": batch_size,
            "inference_time_ms": prediction_time * 1000,
            "avg_inference_time_ms": avg_time * 1000
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
