#!/usr/bin/env python3
"""
PER (Prioritized Experience Replay) Trainer.

Extends the base Trainer to support importance sampling weights and
priority updates for experience replay.
"""

import tensorflow as tf

from trainer import Trainer
from training.per import PrioritizedReplayBuffer


class PERTrainer(Trainer):
    """
    Trainer with Prioritized Experience Replay support.

    Extends base Trainer to:
    1. Accept importance sampling weights in train_step
    2. Return per-sample errors for priority updates
    3. Manage PER buffer alongside dataset

    Usage:
        # Standard dataset training (no PER)
        trainer = PERTrainer(model, config)
        trainer.train(train_ds, val_ds)

        # PER training with buffer
        trainer = PERTrainer(model, config, use_per=True)
        trainer.train_with_per(train_ds, val_ds, per_buffer)
    """

    def __init__(self, model: tf.keras.Model, config, use_per: bool = False):
        """
        Initialize PER trainer.

        Args:
            model: tf.keras.Model to train
            config: Configuration object
            use_per: Whether to use PER training (default: False)
        """
        super().__init__(model, config)
        self.use_per = use_per

        # PER-specific configuration
        if use_per:
            self.per_alpha = getattr(config.training, "per_alpha", 0.6)
            self.per_beta = getattr(config.training, "per_beta", 0.4)
            self.per_epsilon = getattr(config.training, "per_epsilon", 1e-7)

            self.logger.info(
                f"PER enabled - alpha={self.per_alpha}, beta={self.per_beta}"
            )

    @tf.function
    def train_step_per(self, x, y, weights):
        """
        Single training step with importance sampling weights.

        Args:
            x: Input tensor (batch, sequence_length, features)
            y: Target tensor (batch, forecast_horizon, output_dim)
            weights: Importance sampling weights (batch,)

        Returns:
            weighted_loss: Weighted scalar loss
            errors: Per-sample errors for priority update (batch,)
        """
        with tf.GradientTape() as tape:
            predictions = self.model(x, training=True)

            if self.is_distributional:
                # For distributional models: predictions = (batch, horizon, features,
                # n_quantiles)
                from models.distributional.quantile import quantile_loss

                horizon = tf.shape(predictions)[1]

                # Compute per-sample quantile losses for each horizon
                per_sample_losses_per_horizon = []
                for h in tf.range(horizon):
                    preds_h = predictions[:, h, :, :]  # (batch, features, n_quantiles)
                    targets_h = y[:, h, :]  # (batch, features)
                    # quantile_loss returns per-sample losses (batch,)
                    loss_h = quantile_loss(
                        targets_h,
                        preds_h,
                        self.model.dist_head.quantiles,
                        crossing_penalty_weight=self.config.model.crossing_penalty_weight,
                    )
                    per_sample_losses_per_horizon.append(loss_h)

                # Average across horizons: (batch,)
                per_sample_losses = tf.reduce_mean(
                    tf.stack(per_sample_losses_per_horizon, axis=1), axis=1
                )

                # Use median for MAE metric
                # Convert ListWrapper to Tensor for arithmetic operations
                quantiles = tf.constant(
                    self.model.dist_head.quantiles, dtype=tf.float32
                )
                median_idx = tf.argmin(tf.abs(quantiles - 0.5))
                median_preds = predictions[:, :, :, median_idx]
            else:
                # Standard point-estimate models — reduce all non-batch
                # axes so this works for both 2D outputs (B, T) and 3D
                # multi-horizon outputs (B, H, T). Without this the
                # weights tensor (B,) cannot broadcast against the
                # mean_squared_error result (B, H).
                sq = tf.square(tf.cast(y, predictions.dtype) - predictions)
                reduce_axes = list(range(1, len(sq.shape)))
                per_sample_losses = tf.reduce_mean(sq, axis=reduce_axes)
                median_preds = predictions

            # Apply importance sampling weights
            weighted_losses = per_sample_losses * weights

            # Reduce to scalar for backprop
            loss = tf.reduce_mean(weighted_losses)

        # Compute gradients
        gradients = tape.gradient(loss, self.model.trainable_variables)

        # Apply gradients
        self.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables, strict=True)
        )

        # Update metrics
        self.train_loss_metric.update_state(loss)
        self.train_mae_metric.update_state(y, median_preds)

        # Return errors for priority update (use sqrt(MSE) as TD-error proxy)
        errors = tf.sqrt(per_sample_losses + self.per_epsilon)

        return loss, errors

    def train_epoch_per(self, per_buffer: PrioritizedReplayBuffer, batch_size: int):
        """
        Train for one epoch using PER buffer.

        Args:
            per_buffer: PrioritizedReplayBuffer with experiences
            batch_size: Batch size for sampling

        Returns:
            Average loss and MAE for the epoch
        """
        self.train_loss_metric.reset_states()
        self.train_mae_metric.reset_states()

        # Calculate number of batches based on buffer size
        num_batches = max(1, len(per_buffer) // batch_size)

        for batch_idx in range(num_batches):
            # Sample batch from PER buffer
            X_batch, y_batch, weights, indices = per_buffer.sample(batch_size)

            # Convert to tensors
            X_batch = tf.constant(X_batch, dtype=tf.float32)
            y_batch = tf.constant(y_batch, dtype=tf.float32)
            weights = tf.constant(weights, dtype=tf.float32)

            # Training step with weights
            loss, errors = self.train_step_per(X_batch, y_batch, weights)

            # Update priorities in buffer
            per_buffer.update_priorities(indices, errors.numpy())

            self.global_step.assign_add(1)

            # Log periodically
            if (batch_idx + 1) % self.config.logging.log_frequency == 0:
                self.logger.info(
                    f"  Batch {batch_idx + 1}/{num_batches}: "
                    f"loss={loss:.4f}, "
                    f"mae={self.train_mae_metric.result():.4f}, "
                    f"beta={per_buffer.beta:.3f}"
                )

        avg_loss = self.train_loss_metric.result()
        avg_mae = self.train_mae_metric.result()

        return avg_loss, avg_mae

    def train_with_per(
        self,
        train_dataset,
        val_dataset,
        per_buffer: PrioritizedReplayBuffer,
        batch_size: int | None = None,
    ):
        """
        Main training loop with PER.

        Args:
            train_dataset: Training tf.data.Dataset (used only for validation)
            val_dataset: Validation tf.data.Dataset
            per_buffer: PrioritizedReplayBuffer with training experiences
            batch_size: Batch size for PER sampling (default: from config)
        """
        if batch_size is None:
            batch_size = self.config.training.batch_size

        self.logger.info("=" * 70)
        self.logger.info("Starting PER training")
        self.logger.info(f"Buffer size: {len(per_buffer)}, Batch size: {batch_size}")
        self.logger.info("=" * 70)

        for epoch in range(self.config.training.epochs):
            import time

            epoch_start_time = time.time()

            # Train with PER
            train_loss, train_mae = self.train_epoch_per(per_buffer, batch_size)

            # Validate (standard dataset)
            val_loss, val_mae = self.validate(val_dataset)

            epoch_time = time.time() - epoch_start_time

            # Log to console
            self.logger.info(
                f"Epoch {epoch + 1}/{self.config.training.epochs} "
                f"({epoch_time:.1f}s) - "
                f"train_loss: {train_loss:.4f}, train_mae: {train_mae:.4f}, "
                f"val_loss: {val_loss:.4f}, val_mae: {val_mae:.4f}"
            )

            # Log to TensorBoard
            with self.train_writer.as_default():
                tf.summary.scalar("loss", train_loss, step=epoch)
                tf.summary.scalar("mae", train_mae, step=epoch)
                tf.summary.scalar("per_beta", per_buffer.beta, step=epoch)

            with self.val_writer.as_default():
                tf.summary.scalar("loss", val_loss, step=epoch)
                tf.summary.scalar("mae", val_mae, step=epoch)

            # Check for improvement
            val_loss_value = (
                float(val_loss.numpy())
                if hasattr(val_loss, "numpy")
                else float(val_loss)
            )
            best_val_loss_value = float(self.best_val_loss.numpy())

            if val_loss_value < best_val_loss_value:
                self.best_val_loss.assign(val_loss_value)
                self.epochs_without_improvement.assign(0)

                # Save checkpoint
                save_path = self.checkpoint_manager.save()
                self.logger.info(f"  New best model! Saved checkpoint: {save_path}")
            else:
                self.epochs_without_improvement.assign_add(1)

            # Early stopping
            epochs_no_improve = int(self.epochs_without_improvement.numpy())
            if epochs_no_improve >= self.config.training.patience:
                self.logger.info(
                    f"Early stopping after {epoch + 1} epochs "
                    f"(no improvement for {self.config.training.patience} epochs)"
                )
                break

        self.logger.info("=" * 70)
        self.logger.info(
            "PER training complete! Best val_loss: "
            f"{float(self.best_val_loss.numpy()):.4f}"
        )
        self.logger.info("=" * 70)

    def populate_per_buffer_from_dataset(
        self,
        dataset,
        per_buffer: PrioritizedReplayBuffer,
        max_samples: int | None = None,
    ) -> int:
        """
        Populate PER buffer from a tf.data.Dataset.

        Useful for initializing the buffer with data from the training set.
        Computes initial errors using current model predictions.

        Args:
            dataset: tf.data.Dataset yielding (X, y) batches
            per_buffer: PrioritizedReplayBuffer to populate
            max_samples: Maximum number of samples to add (None = all)

        Returns:
            Number of samples added
        """
        self.logger.info("Populating PER buffer from dataset...")

        count = 0
        for X_batch, y_batch in dataset:
            # Get predictions for initial error estimation
            predictions = self.model(X_batch, training=False)

            # Per-sample RMSE — reduce all non-batch axes so this works for
            # both 2D point-estimate outputs (B, T) and 3D multi-horizon
            # outputs (B, H, T).
            sq = tf.square(tf.cast(y_batch, predictions.dtype) - predictions)
            reduce_axes = list(range(1, len(sq.shape)))
            per_sample_mse = tf.reduce_mean(sq, axis=reduce_axes)
            errors = tf.sqrt(per_sample_mse + self.per_epsilon).numpy()

            # Materialize the whole batch to numpy once instead of per-sample.
            # On a 700k-window dataset, the per-sample tensor->numpy roundtrip
            # was the dominant cost (~hour scale). The buffer's add() is still
            # O(log n) per call but operates on numpy arrays now.
            X_np = X_batch.numpy()
            y_np = y_batch.numpy()
            n_in_batch = X_np.shape[0]
            if max_samples is not None:
                n_in_batch = min(n_in_batch, max_samples - count)
            for i in range(n_in_batch):
                per_buffer.add(X_np[i], y_np[i], error=float(errors[i]))
            count += n_in_batch
            if max_samples is not None and count >= max_samples:
                break

        self.logger.info(f"Added {count} samples to PER buffer")
        return count
