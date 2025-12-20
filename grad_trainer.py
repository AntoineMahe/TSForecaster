#!/usr/bin/env python3
"""
GRAD (Gradient-Based Sampling) Trainer.

Implements gradient upper-bound prioritization sampling scheme from the original
Deep-Model-Identification-Toolbox.

Algorithm:
1. Sample a superbatch (larger batch, e.g., 256 samples)
2. Compute gradient norm for each sample
3. Use gradient norms as sampling probabilities
4. Resample regular batch from superbatch based on gradients
5. Apply importance sampling weights to correct bias

Reference: Deep-Model-Identification-Toolbox/networks/samplers.py (GRADSampler)
"""

import tensorflow as tf
import numpy as np
import logging
from typing import Tuple, Optional
from trainer import Trainer


class GRADTrainer(Trainer):
    """
    Trainer with Gradient-Based Sampling (GRAD).

    GRAD prioritizes samples with high gradients by:
    1. Sampling a large superbatch
    2. Computing per-sample gradient norms
    3. Resampling based on gradient magnitudes
    4. Weighting loss by importance sampling weights

    This focuses training on "hard" samples (high gradient = high error).
    """

    def __init__(self, model: tf.keras.Model, config, use_grad: bool = False):
        """
        Initialize GRAD trainer.

        Args:
            model: tf.keras.Model to train
            config: Configuration object
            use_grad: Whether to use GRAD sampling (default: False for compatibility)
        """
        super().__init__(model, config)
        self.use_grad = use_grad

        if use_grad:
            self.superbatch_size = config.training.superbatch_size
            if self.superbatch_size is None:
                raise ValueError("GRAD training requires superbatch_size parameter")

            self.logger.info(f"GRAD enabled - superbatch_size={self.superbatch_size}")

            # Ensure superbatch is larger than batch
            if self.superbatch_size <= config.training.batch_size:
                raise ValueError(
                    f"superbatch_size ({self.superbatch_size}) must be > "
                    f"batch_size ({config.training.batch_size})"
                )

    def compute_sample_gradients(self, x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        """
        Compute per-sample gradient norms.

        This computes the gradient of loss w.r.t. each sample by computing
        gradients for each sample individually.

        Args:
            x: Input batch (superbatch_size, sequence_length, features)
            y: Target batch (superbatch_size, horizon, output_dim)

        Returns:
            Gradient norms for each sample (superbatch_size,)
        """
        batch_size = x.shape[0]
        grad_norms = []

        # Compute gradient for each sample individually
        for i in range(batch_size):
            x_i = tf.expand_dims(x[i], 0)  # (1, seq, features)
            y_i = tf.expand_dims(y[i], 0)  # (1, horizon, output_dim)

            with tf.GradientTape() as tape:
                pred_i = self.model(x_i, training=True)
                # Ensure consistent dtypes
                y_i = tf.cast(y_i, pred_i.dtype)

                if self.is_distributional:
                    # For distributional models: pred_i = (1, horizon, features, n_quantiles)
                    from models.distributional.quantile import quantile_loss

                    horizon = tf.shape(pred_i)[1]
                    losses_per_horizon = []

                    for h in tf.range(horizon):
                        preds_h = pred_i[:, h, :, :]  # (1, features, n_quantiles)
                        targets_h = y_i[:, h, :]  # (1, features)
                        loss_h = quantile_loss(targets_h, preds_h, self.model.dist_head.quantiles)
                        losses_per_horizon.append(loss_h)

                    loss_i = tf.reduce_mean(tf.stack(losses_per_horizon))
                else:
                    # Standard MSE loss
                    loss_i = tf.reduce_mean(tf.square(y_i - pred_i))

            # Compute gradients
            grads = tape.gradient(loss_i, self.model.trainable_variables)

            # Compute total gradient norm across all parameters
            total_norm = 0.0
            for grad in grads:
                if grad is not None:
                    total_norm += tf.reduce_sum(tf.square(grad))

            grad_norms.append(tf.sqrt(total_norm))

        return tf.stack(grad_norms)

    def sample_batch_from_superbatch(
        self,
        superbatch_x: tf.Tensor,
        superbatch_y: tf.Tensor,
        grad_norms: tf.Tensor,
        batch_size: int
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Sample a batch from superbatch using gradient-based probabilities.

        Args:
            superbatch_x: Superbatch inputs
            superbatch_y: Superbatch targets
            grad_norms: Gradient norms for each sample
            batch_size: Desired batch size

        Returns:
            (batch_x, batch_y, importance_weights)
        """
        # Convert gradient norms to sampling probabilities
        grad_norms_np = grad_norms.numpy()
        probs = grad_norms_np / np.sum(grad_norms_np)

        # Sample indices based on gradient probabilities
        indices = np.random.choice(
            self.superbatch_size,
            size=batch_size,
            replace=False,
            p=probs
        )

        # Extract batch
        batch_x = tf.gather(superbatch_x, indices)
        batch_y = tf.gather(superbatch_y, indices)

        # Compute importance sampling weights
        # w_i = 1 / (N * p_i) where N is superbatch_size
        sample_probs = probs[indices]
        weights = 1.0 / (self.superbatch_size * sample_probs)

        return batch_x, batch_y, tf.constant(weights, dtype=tf.float32)

    def train_step_grad(
        self,
        x: tf.Tensor,
        y: tf.Tensor,
        weights: tf.Tensor
    ) -> tf.Tensor:
        """
        Training step with importance sampling weights.

        Args:
            x: Input batch
            y: Target batch
            weights: Importance sampling weights

        Returns:
            Loss value
        """
        with tf.GradientTape() as tape:
            predictions = self.model(x, training=True)
            # Ensure consistent dtypes
            y = tf.cast(y, predictions.dtype)

            if self.is_distributional:
                # For distributional models: predictions = (batch, horizon, features, n_quantiles)
                from models.distributional.quantile import quantile_loss

                horizon = tf.shape(predictions)[1]
                batch_size = tf.shape(predictions)[0]

                # Compute per-sample losses for each horizon
                per_sample_losses_per_horizon = []
                for h in tf.range(horizon):
                    preds_h = predictions[:, h, :, :]  # (batch, features, n_quantiles)
                    targets_h = y[:, h, :]  # (batch, features)
                    loss_h = quantile_loss(targets_h, preds_h, self.model.dist_head.quantiles)
                    per_sample_losses_per_horizon.append(loss_h)

                # Average across horizons: (batch,)
                sample_losses = tf.reduce_mean(tf.stack(per_sample_losses_per_horizon, axis=1), axis=1)

                # Use median for MAE metric
                quantiles = self.model.dist_head.quantiles
                median_idx = tf.argmin(tf.abs(quantiles - 0.5))
                median_preds = predictions[:, :, :, median_idx]
            else:
                # Per-sample losses (MSE reduced over horizon and features)
                sample_losses = tf.reduce_mean(tf.square(y - predictions), axis=[1, 2])
                median_preds = predictions

            # Weighted loss
            weighted_loss = tf.reduce_mean(weights * sample_losses)

        # Compute and apply gradients
        gradients = tape.gradient(weighted_loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))

        # Update metrics (unweighted for fair comparison)
        self.train_loss_metric.update_state(sample_losses)
        self.train_mae_metric.update_state(y, median_preds)

        return weighted_loss

    def train_epoch_grad(self, dataset: tf.data.Dataset) -> Tuple[float, float]:
        """
        Train one epoch with GRAD sampling.

        Args:
            dataset: Training dataset

        Returns:
            (average_loss, average_mae)
        """
        self.train_loss_metric.reset_states()
        self.train_mae_metric.reset_states()

        batch_count = 0
        regular_batch_size = self.config.training.batch_size

        # Collect superbatches
        superbatch_x_list = []
        superbatch_y_list = []

        for x_batch, y_batch in dataset:
            superbatch_x_list.append(x_batch)
            superbatch_y_list.append(y_batch)

            # When we have enough for a superbatch
            if len(superbatch_x_list) * x_batch.shape[0] >= self.superbatch_size:
                # Concatenate to form superbatch
                superbatch_x = tf.concat(superbatch_x_list[:self.superbatch_size // x_batch.shape[0]], axis=0)
                superbatch_y = tf.concat(superbatch_y_list[:self.superbatch_size // x_batch.shape[0]], axis=0)

                # Trim to exact superbatch size
                superbatch_x = superbatch_x[:self.superbatch_size]
                superbatch_y = superbatch_y[:self.superbatch_size]

                # Compute gradients for superbatch
                grad_norms = self.compute_sample_gradients(superbatch_x, superbatch_y)

                # Sample regular batch based on gradients
                batch_x, batch_y, weights = self.sample_batch_from_superbatch(
                    superbatch_x, superbatch_y, grad_norms, regular_batch_size
                )

                # Train step with importance weights
                loss = self.train_step_grad(batch_x, batch_y, weights)

                batch_count += 1

                if batch_count % self.config.logging.log_frequency == 0:
                    self.logger.info(
                        f"  Batch {batch_count}: "
                        f"loss={loss:.4f}, "
                        f"mae={self.train_mae_metric.result():.4f}"
                    )

                # Clear lists
                superbatch_x_list = []
                superbatch_y_list = []

        avg_loss = self.train_loss_metric.result().numpy()
        avg_mae = self.train_mae_metric.result().numpy()

        return avg_loss, avg_mae

    def train(self, train_dataset: tf.data.Dataset, val_dataset: tf.data.Dataset):
        """
        Train model with GRAD or standard training.

        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
        """
        if not self.use_grad:
            # Use standard training
            return super().train(train_dataset, val_dataset)

        # GRAD training
        self.logger.info("=" * 70)
        self.logger.info("Starting GRAD training")
        self.logger.info(f"Superbatch size: {self.superbatch_size}")
        self.logger.info(f"Batch size: {self.config.training.batch_size}")
        self.logger.info("=" * 70)

        for epoch in range(self.config.training.epochs):
            epoch_start = tf.timestamp()

            # Train one epoch with GRAD
            train_loss, train_mae = self.train_epoch_grad(train_dataset)

            # Validate
            val_loss, val_mae = self.validate(val_dataset)

            epoch_time = tf.timestamp() - epoch_start

            self.logger.info(
                f"Epoch {epoch + 1}/{self.config.training.epochs} ({epoch_time:.1f}s) - "
                f"train_loss: {train_loss:.4f}, train_mae: {train_mae:.4f}, "
                f"val_loss: {val_loss:.4f}, val_mae: {val_mae:.4f}"
            )

            # Checkpointing
            val_loss_value = float(val_loss.numpy()) if hasattr(val_loss, 'numpy') else float(val_loss)
            best_val_loss_value = float(self.best_val_loss.numpy())

            if val_loss_value < best_val_loss_value:
                self.best_val_loss.assign(val_loss_value)
                checkpoint_path = self.checkpoint_manager.save()
                self.logger.info(f"  New best model! Saved checkpoint: {checkpoint_path}")

            # TensorBoard logging
            with self.train_writer.as_default():
                tf.summary.scalar('loss', train_loss, step=epoch)
                tf.summary.scalar('mae', train_mae, step=epoch)

            with self.val_writer.as_default():
                tf.summary.scalar('loss', val_loss, step=epoch)
                tf.summary.scalar('mae', val_mae, step=epoch)

        self.logger.info("=" * 70)
        self.logger.info("GRAD Training Complete!")
        self.logger.info(f"Best validation loss: {float(self.best_val_loss.numpy()):.4f}")
        self.logger.info("=" * 70)
