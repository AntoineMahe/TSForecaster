#!/usr/bin/env python3
"""
Inference Engine for Forcast models.

Loads trained models and provides predictions for real-time applications
like robot control, financial trading, etc.
"""

import logging
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import Config
from models import CNN, GRU, LSTM, MHCNN, MLP, RNN, Attention, MultiHeadAttention

logger = logging.getLogger(__name__)


class InferenceEngine:
    """
    Inference engine for loading and using trained Forcast models.

    Supports:
    - Loading from checkpoints
    - Real-time predictions
    - Batch predictions
    - Normalization/denormalization
    """

    MODEL_CLASSES = {
        "MLP": MLP,
        "CNN": CNN,
        "MHCNN": MHCNN,
        "RNN": RNN,
        "LSTM": LSTM,
        "GRU": GRU,
        "Attention": Attention,
        "MultiHeadAttention": MultiHeadAttention,
        "MHA": MultiHeadAttention,
    }

    def __init__(
        self,
        checkpoint_path: str | Path,
        config: Config | None = None,
        normalization_params: dict | None = None,
    ):
        """
        Initialize inference engine.

        Args:
            checkpoint_path: Path to model checkpoint directory
            config: Model configuration (required if not loading from saved config)
            normalization_params: Dict with 'mean' and 'std' for denormalization
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.config = config
        self.normalization_params = normalization_params
        self.model = None
        self.checkpoint = None

        self._load_model()

        logger.info(f"InferenceEngine initialized from: {checkpoint_path}")

    def _load_model(self):
        """Load model from checkpoint."""
        load_start_time = time.time()

        if not self.checkpoint_path.exists():
            raise ValueError(f"Checkpoint path does not exist: {self.checkpoint_path}")

        # Find the actual checkpoint files
        ckpt_files = list(self.checkpoint_path.glob("ckpt-*.index"))
        if not ckpt_files:
            # Check parent directory
            ckpt_files = list(self.checkpoint_path.parent.glob("ckpt-*.index"))

        if not ckpt_files:
            raise ValueError(f"No checkpoint files found in {self.checkpoint_path}")

        # Get the latest checkpoint
        latest_ckpt = max(ckpt_files, key=lambda p: int(p.stem.split("-")[1]))
        ckpt_prefix = str(latest_ckpt.parent / latest_ckpt.stem.replace(".index", ""))

        logger.info(f"Loading checkpoint: {ckpt_prefix}")

        # Create model instance
        if self.config is None:
            raise ValueError("Config is required to create model")

        model_class = self.MODEL_CLASSES.get(self.config.model.model_type)
        if model_class is None:
            raise ValueError(f"Unknown model type: {self.config.model.model_type}")

        output_dim = self.config.data.get_num_outputs()

        # Special handling for MultiHeadAttention
        if self.config.model.model_type in ["MultiHeadAttention", "MHA"]:
            self.model = model_class(self.config, output_dim=output_dim, num_heads=4)
        else:
            self.model = model_class(self.config, output_dim=output_dim)

        # Build model by running a dummy forward pass
        dummy_input = tf.zeros(
            (1, self.config.data.sequence_length, len(self.config.data.features))
        )
        _ = self.model(dummy_input, training=False)

        # Load weights
        self.checkpoint = tf.train.Checkpoint(model=self.model)
        status = self.checkpoint.restore(ckpt_prefix)
        status.expect_partial()  # Ignore optimizer state

        load_time = time.time() - load_start_time

        logger.info(
            f"Model loaded: {self.config.model.model_type} (took {load_time:.2f}s)"
        )
        logger.info(
            f"  Input shape: (batch, {self.config.data.sequence_length}, "
            f"{len(self.config.data.features)})"
        )
        logger.info(
            f"  Output shape: (batch, {self.config.data.forecast_horizon}, "
            f"{output_dim})"
        )

    def predict(self, input_data: np.ndarray, denormalize: bool = True) -> np.ndarray:
        """
        Make prediction on input data.

        Args:
            input_data: Input array of shape (sequence_length, num_features)
                       or (batch_size, sequence_length, num_features)
            denormalize: Whether to denormalize predictions

        Returns:
            Predictions of shape (forecast_horizon, output_dim)
            or (batch_size, forecast_horizon, output_dim)
        """
        predict_start_time = time.time()

        # Handle single sequence
        if input_data.ndim == 2:
            input_data = np.expand_dims(input_data, axis=0)
            squeeze_output = True
        else:
            squeeze_output = False

        # Validate shape
        expected_shape = (
            input_data.shape[0],
            self.config.data.sequence_length,
            len(self.config.data.features),
        )
        if input_data.shape != expected_shape:
            raise ValueError(
                f"Input shape {input_data.shape} does not match expected "
                f"{expected_shape}"
            )

        # Convert to tensor
        input_tensor = tf.convert_to_tensor(input_data, dtype=tf.float32)

        # Run prediction
        inference_start = time.time()
        predictions = self.model(input_tensor, training=False).numpy()
        inference_time = time.time() - inference_start

        # Denormalize if requested
        if denormalize and self.normalization_params is not None:
            predictions = self._denormalize(predictions)

        # Squeeze if single sequence
        if squeeze_output:
            predictions = predictions[0]

        total_time = time.time() - predict_start_time

        logger.debug(
            f"Prediction completed: batch_size={input_data.shape[0]}, "
            f"inference={inference_time * 1000:.2f}ms, total={total_time * 1000:.2f}ms"
        )

        return predictions

    def predict_sequence(
        self, initial_input: np.ndarray, num_steps: int, denormalize: bool = True
    ) -> np.ndarray:
        """
        Make multi-step prediction by using predictions as inputs.

        Args:
            initial_input: Initial input of shape (sequence_length, num_features)
            num_steps: Number of steps to predict ahead
            denormalize: Whether to denormalize predictions

        Returns:
            Predictions of shape (num_steps, output_dim)
        """
        sequence_start_time = time.time()

        predictions = []
        current_input = initial_input.copy()
        step_times = []

        for _ in range(num_steps):
            step_start = time.time()

            # Predict next step (returns shape (1, output_dim))
            pred = self.predict(current_input, denormalize=False)
            predictions.append(pred.squeeze(0))  # Remove forecast_horizon dimension

            # Update input: shift left and append prediction
            # Assumes output_dim == num_features (autoregressive)
            current_input = np.roll(current_input, -1, axis=0)
            current_input[-1] = pred.squeeze(0)

            step_times.append(time.time() - step_start)

        predictions = np.array(predictions)

        if denormalize and self.normalization_params is not None:
            predictions = self._denormalize(predictions)

        total_time = time.time() - sequence_start_time
        avg_step_time = np.mean(step_times)

        logger.debug(
            f"Sequence prediction completed: num_steps={num_steps}, "
            f"avg_step={avg_step_time * 1000:.2f}ms, total={total_time * 1000:.2f}ms"
        )

        return predictions

    def _denormalize(self, data: np.ndarray) -> np.ndarray:
        """Denormalize data using stored parameters."""
        mean = self.normalization_params["mean"]
        std = self.normalization_params["std"]

        # Get indices of target columns
        target_indices = self.config.data.get_target_indices()

        # Only denormalize target columns
        denormalized = data.copy()
        for i, idx in enumerate(target_indices):
            denormalized[..., i] = data[..., i] * std[idx] + mean[idx]

        return denormalized

    @classmethod
    def from_experiment(
        cls,
        experiment_name: str,
        checkpoint_dir: str = "./checkpoints",
        normalization_params: dict | None = None,
    ) -> "InferenceEngine":
        """
        Load model from experiment name.

        Automatically loads config.json from the checkpoint directory.

        Args:
            experiment_name: Name of the experiment (e.g., 'MLP_easy_20251128_180313')
            checkpoint_dir: Base checkpoint directory
            normalization_params: Normalization parameters (optional, can be None)

        Returns:
            InferenceEngine instance

        Raises:
            FileNotFoundError: If config.json is not found in checkpoint directory
        """
        from config import Config

        # Checkpoint path: try subdirectory first (old structure), then direct (new
        # structure)
        experiment_dir = Path(checkpoint_dir) / experiment_name
        config_path = experiment_dir / "config.json"

        # Check if checkpoints are in subdirectory (old structure) or direct (new
        # structure)
        checkpoint_path_nested = experiment_dir / experiment_name
        checkpoint_path_direct = experiment_dir

        if checkpoint_path_nested.exists():
            checkpoint_path = checkpoint_path_nested
        else:
            checkpoint_path = checkpoint_path_direct

        logger.info(f"Loading from experiment: {experiment_name}")

        # Load config from JSON
        if not config_path.exists():
            raise FileNotFoundError(
                f"config.json not found at {config_path}. "
                "This checkpoint may have been created before auto-config saving was "
                "implemented. "
                f"Please pass config explicitly to InferenceEngine() instead."
            )

        config = Config.from_json(config_path)
        logger.info(f"Loaded config from: {config_path}")

        return cls(
            checkpoint_path=checkpoint_path,
            config=config,
            normalization_params=normalization_params,
        )
