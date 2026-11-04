#!/usr/bin/env python3
"""
Multi-step prediction and trajectory evaluation for time-series forecasting.

This module implements two types of multi-step prediction:

1. **Direct Multi-Step**: Model directly outputs N future steps at once
   - Uses forecast_horizon parameter in model
   - Fast, single forward pass
   - Example: forecast_horizon=5 predicts t+1, t+2, ..., t+5

2. **Autoregressive Trajectory**: Model predicts 1 step, feeds it back, repeats
   - Iterative prediction over long horizons
   - Evaluates error accumulation
   - Critical for RSS paper reproduction (50 trajectories × 20 steps)

References:
    - RSS paper: Multi-step trajectory evaluation with 20-step predictions
    - Original TF1: Deep-Model-Identification-Toolbox/networks/train.py:178-207
"""

import logging

import numpy as np
import tensorflow as tf


class MultiStepEvaluator:
    """
    Evaluator for multi-step prediction and trajectory forecasting.

    Supports:
    - Direct multi-step evaluation (model's native forecast_horizon)
    - Autoregressive trajectory prediction (feeding predictions back)
    - Per-trajectory error statistics (mean, std, worst-case)
    - Batch trajectory evaluation for efficiency
    """

    def __init__(self, model: tf.keras.Model, config):
        """
        Initialize multi-step evaluator.

        Args:
            model: Trained forecasting model
            config: Configuration object
        """
        self.model = model
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Trajectory settings
        self.sequence_length = config.data.sequence_length
        self.forecast_horizon = config.data.forecast_horizon
        self.output_dim = getattr(model, "output_dim", 1)

    def predict_trajectory(
        self,
        initial_sequence: tf.Tensor,
        trajectory_length: int,
        ground_truth: tf.Tensor | None = None,
        use_stateful: bool = False,
    ) -> tuple[tf.Tensor, dict[str, float] | None]:
        """
        Autoregressive trajectory prediction.

        Predicts trajectory_length steps into the future by iteratively:
        1. Predict next step(s) using current sequence
        2. Append prediction to sequence
        3. Remove oldest timestep(s)
        4. Repeat

        Args:
            initial_sequence: Initial input sequence [batch, seq_len, features]
            trajectory_length: Number of steps to predict ahead
            ground_truth: Optional ground truth for error calculation [batch, traj_len,
            output_dim]
            use_stateful: If True, uses model's stateful mode (for RNNs)

        Returns:
            predictions: Predicted trajectory [batch, trajectory_length, output_dim]
            metrics: Optional dict with RMSE, MAE if ground_truth provided
        """
        batch_size = tf.shape(initial_sequence)[0]
        predictions = []

        # Start with initial sequence
        current_sequence = initial_sequence

        # Reset states for stateful RNNs
        if use_stateful and hasattr(self.model, "reset_states"):
            self.model.reset_states()

        # Iteratively predict trajectory
        for step in range(trajectory_length):
            # Predict next step(s)
            # Output shape: [batch, forecast_horizon, output_dim]
            pred = self.model(current_sequence, training=False)

            # Take only first prediction (t+1) for autoregressive mode
            # Shape: [batch, 1, output_dim]
            next_step = pred[:, 0:1, :]
            predictions.append(next_step)

            # Update sequence: remove oldest, append newest
            # current_sequence: [batch, seq_len, features]
            # We need to handle multi-feature inputs where only some features are
            # predicted

            feature_dim = tf.shape(current_sequence)[-1].numpy()

            if self.output_dim == feature_dim:
                # All features are predicted - simple case
                new_sequence = tf.concat(
                    [current_sequence[:, 1:, :], next_step], axis=1
                )
            else:
                # Partial prediction - need to combine prediction with ground truth or
                # zeros
                # This handles cases like predicting velocity but input includes
                # position
                if ground_truth is not None and step < ground_truth.shape[1]:
                    # Use ground truth features from next timestep
                    # ground_truth: [batch, traj_len, output_dim]
                    # We need full feature vector but only have output_dim predictions
                    # Strategy: Use prediction for output dims, pad with zeros for extra
                    # dims
                    padding = tf.zeros(
                        [batch_size, 1, feature_dim - self.output_dim],
                        dtype=next_step.dtype,
                    )
                    next_features = tf.concat([next_step, padding], axis=-1)
                else:
                    # Pad prediction to match input dimensionality
                    # Assumes predicted features come first
                    padding = tf.zeros(
                        [batch_size, 1, feature_dim - self.output_dim],
                        dtype=next_step.dtype,
                    )
                    next_features = tf.concat([next_step, padding], axis=-1)

                new_sequence = tf.concat(
                    [current_sequence[:, 1:, :], next_features], axis=1
                )

            current_sequence = new_sequence

        # Concatenate all predictions
        # Shape: [batch, trajectory_length, output_dim]
        predictions = tf.concat(predictions, axis=1)

        # Compute metrics if ground truth provided
        metrics = None
        if ground_truth is not None:
            metrics = self._compute_trajectory_metrics(predictions, ground_truth)

        return predictions, metrics

    def _compute_trajectory_metrics(
        self, predictions: tf.Tensor, ground_truth: tf.Tensor
    ) -> dict[str, float]:
        """
        Compute error metrics for trajectory predictions.

        Following RSS paper methodology:
        - Per-trajectory RMSE
        - Mean RMSE across trajectories
        - Std of RMSE across trajectories
        - Per-timestep error evolution

        Args:
            predictions: Predicted trajectories [batch, traj_len, output_dim]
            ground_truth: Ground truth trajectories [batch, traj_len, output_dim]

        Returns:
            dict: Metrics including rmse, mae, per_traj_rmse, per_step_rmse
        """
        # Ensure same shape
        pred_len = tf.shape(predictions)[1]
        gt_len = tf.shape(ground_truth)[1]
        min_len = tf.minimum(pred_len, gt_len)

        predictions = predictions[:, :min_len, :]
        ground_truth = ground_truth[:, :min_len, :]

        # Squared error: [batch, traj_len, output_dim]
        squared_error = tf.square(predictions - ground_truth)

        # Per-trajectory RMSE: [batch, output_dim]
        per_traj_rmse = tf.sqrt(tf.reduce_mean(squared_error, axis=1))

        # Overall RMSE: [output_dim]
        overall_rmse = tf.sqrt(tf.reduce_mean(squared_error, axis=[0, 1]))

        # Per-timestep RMSE: [traj_len, output_dim]
        per_step_rmse = tf.sqrt(tf.reduce_mean(squared_error, axis=0))

        # MAE
        mae = tf.reduce_mean(tf.abs(predictions - ground_truth))

        # Std of per-trajectory RMSE: [output_dim]
        rmse_std = tf.math.reduce_std(per_traj_rmse, axis=0)

        metrics = {
            "rmse": float(tf.reduce_mean(overall_rmse).numpy()),
            "mae": float(mae.numpy()),
            "rmse_per_dim": overall_rmse.numpy().tolist(),
            "rmse_std": float(tf.reduce_mean(rmse_std).numpy()),
            "worst_case_rmse": float(tf.reduce_max(per_traj_rmse).numpy()),
            "per_step_rmse": per_step_rmse.numpy().tolist(),
        }

        return metrics

    def evaluate_on_trajectories(
        self,
        dataset: tf.data.Dataset,
        trajectory_length: int = 20,
        num_trajectories: int | None = None,
        use_stateful: bool = False,
    ) -> dict[str, float]:
        """
        Evaluate model on multiple trajectories.

        This is the key evaluation for RSS paper reproduction:
        - Sample N trajectories from dataset
        - Predict trajectory_length steps for each
        - Compute aggregated statistics

        Args:
            dataset: Dataset yielding (x, y) where:
                     x: [batch, seq_len, features]
                     y: [batch, trajectory_length, output_dim]
            trajectory_length: Number of steps to predict (default: 20 for RSS)
            num_trajectories: Limit number of trajectories (None = use all)
            use_stateful: Use stateful RNN mode

        Returns:
            dict: Aggregated metrics across all trajectories
        """
        all_predictions = []
        all_ground_truths = []
        trajectories_evaluated = 0

        self.logger.info(
            f"Evaluating on trajectories: length={trajectory_length}, "
            f"num_trajectories={num_trajectories or 'all'}"
        )

        for batch_x, batch_y in dataset:
            # Predict trajectory
            predictions, _ = self.predict_trajectory(
                initial_sequence=batch_x,
                trajectory_length=trajectory_length,
                ground_truth=batch_y,
                use_stateful=use_stateful,
            )

            all_predictions.append(predictions)
            all_ground_truths.append(batch_y)

            trajectories_evaluated += tf.shape(batch_x)[0].numpy()

            # Check if we've evaluated enough
            if (
                num_trajectories is not None
                and trajectories_evaluated >= num_trajectories
            ):
                break

        # Concatenate all batches
        all_predictions = tf.concat(all_predictions, axis=0)
        all_ground_truths = tf.concat(all_ground_truths, axis=0)

        # Limit to exact number if specified
        if num_trajectories is not None:
            all_predictions = all_predictions[:num_trajectories]
            all_ground_truths = all_ground_truths[:num_trajectories]

        # Compute final metrics
        metrics = self._compute_trajectory_metrics(all_predictions, all_ground_truths)
        metrics["num_trajectories"] = int(all_predictions.shape[0])

        self.logger.info(
            f"Trajectory evaluation complete: {metrics['num_trajectories']} "
            "trajectories, "
            f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}"
        )

        return metrics

    def evaluate_direct_multistep(
        self, dataset: tf.data.Dataset, num_batches: int | None = None
    ) -> dict[str, float]:
        """
        Evaluate direct multi-step predictions.

        Uses model's native forecast_horizon to predict multiple steps at once.
        Faster than autoregressive but only works for forecast_horizon steps.

        Args:
            dataset: Dataset yielding (x, y) where:
                     x: [batch, seq_len, features]
                     y: [batch, forecast_horizon, output_dim]
            num_batches: Limit number of batches (None = use all)

        Returns:
            dict: Metrics for direct multi-step prediction
        """
        all_predictions = []
        all_ground_truths = []

        for batches_evaluated, (batch_x, batch_y) in enumerate(dataset, start=1):
            # Single forward pass predicts all forecast_horizon steps
            predictions = self.model(batch_x, training=False)

            all_predictions.append(predictions)
            all_ground_truths.append(batch_y)

            if num_batches is not None and batches_evaluated >= num_batches:
                break

        # Concatenate and compute metrics
        all_predictions = tf.concat(all_predictions, axis=0)
        all_ground_truths = tf.concat(all_ground_truths, axis=0)

        metrics = self._compute_trajectory_metrics(all_predictions, all_ground_truths)
        metrics["num_samples"] = int(all_predictions.shape[0])
        metrics["forecast_horizon"] = self.forecast_horizon

        self.logger.info(
            f"Direct multi-step evaluation: {metrics['num_samples']} samples, "
            f"horizon={self.forecast_horizon}, RMSE={metrics['rmse']:.4f}"
        )

        return metrics


def create_trajectory_dataset(
    x_data: np.ndarray,
    y_data: np.ndarray,
    sequence_length: int,
    trajectory_length: int,
    batch_size: int = 32,
    stride: int = 1,
    pin_to_cpu: bool = True,
) -> tf.data.Dataset:
    """
    Create dataset for trajectory evaluation.

    Extracts sequences suitable for long-horizon trajectory prediction.

    Args:
        x_data: Input data [num_samples, features]
        y_data: Target data [num_samples, output_features]
        sequence_length: Length of input sequence
        trajectory_length: Length of prediction horizon
        batch_size: Batch size
        stride: Stride between samples (default: 1)

    Returns:
        tf.data.Dataset yielding (x_batch, y_batch) where:
            x_batch: [batch, sequence_length, features]
            y_batch: [batch, trajectory_length, output_features]
    """
    sequences_x = []
    sequences_y = []

    # Create trajectory samples
    total_length = sequence_length + trajectory_length
    for i in range(0, len(x_data) - total_length + 1, stride):
        # Input sequence
        seq_x = x_data[i : i + sequence_length]

        # Target trajectory (next trajectory_length steps)
        seq_y = y_data[i + sequence_length : i + total_length]

        sequences_x.append(seq_x)
        sequences_y.append(seq_y)

    # Convert to arrays
    sequences_x = np.array(sequences_x, dtype=np.float32)
    sequences_y = np.array(sequences_y, dtype=np.float32)

    # Pin source tensors to host memory by default — without this, large
    # evaluation arrays get uploaded to GPU as a single block and OOM
    # (same as data_pipeline.py; the JINT v3 repro hit this on 9.6M
    # windows). Pass pin_to_cpu=False to skip if you have a small dataset
    # and want GPU-resident sources.
    if pin_to_cpu:
        with tf.device("/CPU:0"):
            dataset = tf.data.Dataset.from_tensor_slices((sequences_x, sequences_y))
    else:
        dataset = tf.data.Dataset.from_tensor_slices((sequences_x, sequences_y))
    dataset = dataset.batch(batch_size, drop_remainder=True)

    return dataset
