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

import numpy as np
import tensorflow as tf

from trainer import Trainer
from utils.profiling import PhaseProfiler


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

            # Choose between gradient-based and loss-based sampling.
            # Default False: use the paper's gradient-upper-bound (∂L/∂ŷ)
            # — the JINT v3 reproduction showed that the loss-based proxy
            # makes GRAD functionally equivalent to PER and breaks the
            # paper's algorithmic claim. The proxy is still available for
            # users who deliberately want a cheap loss-magnitude
            # prioritization (set grad_use_loss_based=True).
            self.grad_use_loss_based = getattr(
                config.training, "grad_use_loss_based", False
            )

            sampling_method = (
                "loss-based (fast proxy; not the paper's GRAD)"
                if self.grad_use_loss_based
                else "gradient-upper-bound (paper's GRAD: ∂L/∂ŷ)"
            )
            self.logger.info(
                f"GRAD enabled - superbatch_size={self.superbatch_size}, "
                f"method={sampling_method}"
            )

            # Ensure superbatch is larger than batch
            if self.superbatch_size <= config.training.batch_size:
                raise ValueError(
                    f"superbatch_size ({self.superbatch_size}) must be > "
                    f"batch_size ({config.training.batch_size})"
                )

            # Time profiling using enhanced profiling system
            profiling_enabled = getattr(config.training, "enable_profiling", False)
            self.profiler = PhaseProfiler(enabled=profiling_enabled)
            if profiling_enabled:
                self.logger.info(
                    "Time profiling ENABLED - using PhaseProfiler for performance "
                    "tracking"
                )

    def compute_sample_gradients(self, x, y: tf.Tensor) -> tf.Tensor:
        """Per-sample gradient-upper-bound priorities.

        Implements the Katharopoulos & Fleuret (2018) upper-bound used in
        the paper: norm of the gradient of each per-sample loss with
        respect to the network's predicted output (the last activation
        layer). This bounds the per-sample parameter-gradient norm and is
        what the paper's reference implementation computes — see
        ``RSS-2020`` branch ``networks/models.py:92, 169``::

            self.grad = tf.norm(tf.gradients(self.s_loss, self.y_), axis=2)

        Crucially this is *not* the gradient w.r.t. ``self.model.trainable_variables``
        (which the previous version of this method computed). The
        parameter-gradient norm is a different signal, expensive to obtain
        per-sample, and not what the paper claims.

        Implementation: one batched forward pass + one batched backward
        pass. ``tf.GradientTape.watch(predictions)`` makes the predictions
        tensor a gradient source even though it is not a ``tf.Variable``.
        Because each per-sample loss only depends on its own row of
        ``predictions``, the gradient of the *sum* of per-sample losses
        w.r.t. predictions equals the per-sample gradients stacked on the
        batch axis.

        Distributional models still fall back to the loss-based proxy —
        differentiating the quantile loss through the model's quantile
        head adds machinery the paper does not address.

        Args:
            x: Superbatch inputs — tensor ``(B, seq, feat)`` or dict thereof.
            y: Superbatch targets ``(B, horizon, n_targets)``.

        Returns:
            Per-sample priorities ``(B,)``.
        """
        if self.is_distributional:
            # Distributional priors: keep the cheap loss proxy (paper had
            # no distributional output, so no equivalent upper-bound is defined).
            return self.compute_sample_priorities_loss_based(x, y)

        with tf.GradientTape() as tape:
            predictions = self.model(x, training=True)
            tape.watch(predictions)
            y_cast = tf.cast(y, predictions.dtype)
            sq = tf.square(y_cast - predictions)
            reduce_axes = list(range(1, len(sq.shape)))
            per_sample_losses = tf.reduce_mean(sq, axis=reduce_axes)
            # Sum-then-tape pattern: each sample's loss is independent of
            # other samples' predictions, so the gradient w.r.t.
            # predictions partitions cleanly along the batch axis.
            scalar_loss = tf.reduce_sum(per_sample_losses)

        grad_wrt_pred = tape.gradient(scalar_loss, predictions)
        norm_axes = list(range(1, len(grad_wrt_pred.shape)))
        grad_norms = tf.sqrt(
            tf.reduce_sum(tf.square(grad_wrt_pred), axis=norm_axes)
            + tf.constant(1e-12, dtype=grad_wrt_pred.dtype)
        )
        return grad_norms

    def compute_sample_priorities_loss_based(self, x, y: tf.Tensor) -> tf.Tensor:
        """
        Compute per-sample priorities using loss (MUCH faster than gradients).

        This is a vectorized, single-pass implementation that:
        1. Runs one batched forward pass (instead of N individual passes)
        2. Computes per-sample losses
        3. Uses losses as sampling priorities (high loss = hard sample)

        Performance: ~200x faster than gradient-based sampling.
        Theory: Loss magnitude is a good proxy for gradient magnitude.

        Args:
            x: Input batch - either tensor (superbatch_size, sequence_length, features)
               or dict of tensors for multi-granularity
            y: Target batch (superbatch_size, horizon, output_dim)

        Returns:
            Loss values for each sample (superbatch_size,) - used as priorities
        """
        # Single batched forward pass with dropout active for realistic priorities
        predictions = self.model(x, training=True)

        # Ensure consistent dtypes
        y = tf.cast(y, predictions.dtype)

        if self.is_distributional:
            # For distributional models: predictions = (batch, horizon, features,
            # n_quantiles)
            from models.distributional.quantile import quantile_loss

            horizon = tf.shape(predictions)[1]

            # Compute per-sample losses efficiently
            sample_losses = []

            for h in range(horizon):
                # Extract predictions and targets for this horizon step
                preds_h = predictions[:, h, :, :]  # (batch, features, n_quantiles)
                targets_h = y[:, h, :]  # (batch, features)

                # Compute quantile loss for each sample
                # quantile_loss returns per-sample losses when given batched inputs
                loss_h = quantile_loss(
                    targets_h,
                    preds_h,
                    self.model.dist_head.quantiles,
                    crossing_penalty_weight=self.config.model.crossing_penalty_weight,
                )
                sample_losses.append(loss_h)

            # Weighted or average across horizon: (batch,)
            stacked = tf.stack(sample_losses, axis=1)  # (batch, horizon)
            if self._horizon_weights is not None:
                per_sample_losses = tf.reduce_sum(
                    stacked * self._horizon_weights[tf.newaxis, :], axis=1
                )
            else:
                per_sample_losses = tf.reduce_mean(stacked, axis=1)
        else:
            # Standard point prediction: MSE per sample
            # Reduce over horizon and features: (batch,)
            per_sample_losses = tf.reduce_mean(tf.square(y - predictions), axis=[1, 2])

        return per_sample_losses

    def sample_batch_from_superbatch(
        self,
        superbatch_x,
        superbatch_y: tf.Tensor,
        priorities: tf.Tensor,
        batch_size: int,
    ):
        """
        Sample a batch from superbatch using priority-based probabilities.

        Args:
            superbatch_x: Superbatch inputs - either tensor or dict of tensors
            superbatch_y: Superbatch targets
            priorities: Priority values for each sample (gradient norms or losses)
            batch_size: Desired batch size

        Returns:
            (batch_x, batch_y, importance_weights)
        """
        # Convert priorities to sampling probabilities
        priorities_np = priorities.numpy()
        probs = priorities_np / np.sum(priorities_np)

        # Sample indices based on gradient probabilities
        indices = np.random.choice(
            self.superbatch_size, size=batch_size, replace=False, p=probs
        )

        # Extract batch
        if isinstance(superbatch_x, dict):
            # Multi-granularity: gather from each granularity
            batch_x = {
                gran: tf.gather(tensor, indices)
                for gran, tensor in superbatch_x.items()
            }
        else:
            batch_x = tf.gather(superbatch_x, indices)

        batch_y = tf.gather(superbatch_y, indices)

        # Compute importance sampling weights
        # w_i = 1 / (N * p_i) where N is superbatch_size
        sample_probs = probs[indices]
        weights = 1.0 / (self.superbatch_size * sample_probs)

        return batch_x, batch_y, tf.constant(weights, dtype=tf.float32)

    def train_step_grad(
        self, x: tf.Tensor, y: tf.Tensor, weights: tf.Tensor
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
                # For distributional models: predictions = (batch, horizon, features,
                # n_quantiles)
                from models.distributional.quantile import quantile_loss

                horizon = tf.shape(predictions)[1]

                # Compute per-sample losses for each horizon
                per_sample_losses_per_horizon = []
                for h in tf.range(horizon):
                    preds_h = predictions[:, h, :, :]  # (batch, features, n_quantiles)
                    targets_h = y[:, h, :]  # (batch, features)
                    loss_h = quantile_loss(
                        targets_h,
                        preds_h,
                        self.model.dist_head.quantiles,
                        crossing_penalty_weight=self.config.model.crossing_penalty_weight,
                    )
                    per_sample_losses_per_horizon.append(loss_h)

                # Weighted or average across horizons: (batch,)
                stacked = tf.stack(
                    per_sample_losses_per_horizon, axis=1
                )  # (batch, horizon)
                if self._horizon_weights is not None:
                    sample_losses = tf.reduce_sum(
                        stacked * self._horizon_weights[tf.newaxis, :], axis=1
                    )
                else:
                    sample_losses = tf.reduce_mean(stacked, axis=1)

                # Use median for MAE metric
                # Convert ListWrapper to Tensor for arithmetic operations
                quantiles = tf.constant(
                    self.model.dist_head.quantiles, dtype=tf.float32
                )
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
        self.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables, strict=True)
        )

        # Update metrics with importance sampling weights
        # This ensures logged metrics match what the model is actually optimizing
        self.train_loss_metric.update_state(sample_losses, sample_weight=weights)
        self.train_mae_metric.update_state(y, median_preds, sample_weight=weights)

        return weighted_loss

    def train_epoch_grad(self, dataset: tf.data.Dataset) -> tuple[float, float]:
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

            # Get batch size (handle both tensor and dict inputs)
            if isinstance(x_batch, dict):
                current_batch_size = list(x_batch.values())[0].shape[0]
            else:
                current_batch_size = x_batch.shape[0]

            # When we have enough for a superbatch
            if len(superbatch_x_list) * current_batch_size >= self.superbatch_size:
                # How many batches to use
                num_batches = self.superbatch_size // current_batch_size

                # Concatenate to form superbatch
                if isinstance(superbatch_x_list[0], dict):
                    # Multi-granularity: concatenate each granularity separately
                    superbatch_x = {}
                    for gran in superbatch_x_list[0]:
                        superbatch_x[gran] = tf.concat(
                            [batch[gran] for batch in superbatch_x_list[:num_batches]],
                            axis=0,
                        )[: self.superbatch_size]  # Trim to exact size
                else:
                    superbatch_x = tf.concat(superbatch_x_list[:num_batches], axis=0)[
                        : self.superbatch_size
                    ]

                superbatch_y = tf.concat(superbatch_y_list[:num_batches], axis=0)[
                    : self.superbatch_size
                ]

                # Compute priorities for superbatch (gradient-based or loss-based)
                if self.grad_use_loss_based:
                    # FAST: Single forward pass to get per-sample losses
                    priorities = self.compute_sample_priorities_loss_based(
                        superbatch_x, superbatch_y
                    )
                else:
                    # SLOW: Individual forward+backward passes to get per-sample
                    # gradients
                    priorities = self.compute_sample_gradients(
                        superbatch_x, superbatch_y
                    )

                # Sample regular batch based on priorities
                batch_x, batch_y, weights = self.sample_batch_from_superbatch(
                    superbatch_x, superbatch_y, priorities, regular_batch_size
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

    def _save_profiling_report(self, final: bool = False, epoch: int = None):
        """
        Save profiling report to JSON file.

        Args:
            final: Whether this is the final report (end of training)
            epoch: Current epoch number (for periodic saves)
        """
        import time as time_module
        from pathlib import Path

        # Save JSON report
        profiling_dir = Path(self.config.logging.checkpoint_dir) / "profiling"
        profiling_dir.mkdir(parents=True, exist_ok=True)

        timestamp = time_module.strftime("%Y%m%d_%H%M%S")

        if final:
            filename = f"profiling_final_{timestamp}.json"
        elif epoch is not None:
            filename = f"profiling_epoch{epoch:03d}.json"
        else:
            filename = f"profiling_{timestamp}.json"

        report_path = profiling_dir / filename

        metadata = {
            "superbatch_size": self.superbatch_size,
            "batch_size": self.config.training.batch_size,
            "epochs_completed": epoch
            if epoch is not None
            else self.config.training.epochs,
            "epochs_total": self.config.training.epochs,
            "grad_use_loss_based": self.grad_use_loss_based,
            "final": final,
        }

        self.profiler.save_report(str(report_path), metadata=metadata)

        if not final:
            self.logger.info(f"  Profiling checkpoint saved: {report_path.name}")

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
            with self.profiler.profile("epoch_total"):
                # Train one epoch with GRAD
                with self.profiler.profile("training"):
                    train_loss, train_mae = self.train_epoch_grad(train_dataset)

                # Validate
                with self.profiler.profile("validation"):
                    val_loss, val_mae = self.validate(val_dataset)

            # Get epoch time for logging
            epoch_time = (
                self.profiler.stats.get("epoch_total", [0])[-1]
                if self.profiler.stats
                else 0
            )

            self.logger.info(
                f"Epoch {epoch + 1}/{self.config.training.epochs} ({epoch_time:.1f}s) "
                "- "
                f"train_loss: {train_loss:.4f}, train_mae: {train_mae:.4f}, "
                f"val_loss: {val_loss:.4f}, val_mae: {val_mae:.4f}"
            )

            # Checkpointing
            val_loss_value = (
                float(val_loss.numpy())
                if hasattr(val_loss, "numpy")
                else float(val_loss)
            )
            best_val_loss_value = float(self.best_val_loss.numpy())

            if val_loss_value < best_val_loss_value:
                self.best_val_loss.assign(val_loss_value)
                self.epochs_without_improvement.assign(0)
                checkpoint_path = self.checkpoint_manager.save()
                self.logger.info(
                    f"  New best model! Saved checkpoint: {checkpoint_path}"
                )

                # Save best weights separately (not managed by checkpoint_manager)
                checkpoint_dir = (
                    self.config.logging.checkpoint_dir / self.config.experiment_name
                )
                best_weights_path = checkpoint_dir / "best_weights" / "best_model"
                self.model.save_weights(str(best_weights_path))
                self.best_model_weights_path = str(best_weights_path)
                self.logger.info(f"  Best weights saved: {best_weights_path}")
            else:
                self.epochs_without_improvement.assign_add(1)

            # TensorBoard logging
            with self.train_writer.as_default():
                tf.summary.scalar("loss", train_loss, step=epoch)
                tf.summary.scalar("mae", train_mae, step=epoch)

            with self.val_writer.as_default():
                tf.summary.scalar("loss", val_loss, step=epoch)
                tf.summary.scalar("mae", val_mae, step=epoch)

            # Learning rate reduction on plateau
            epochs_no_improve = int(self.epochs_without_improvement.numpy())
            reduce_lr_patience = getattr(self.config.training, "reduce_lr_patience", 5)
            reduce_lr_factor = getattr(self.config.training, "reduce_lr_factor", 0.5)
            min_lr = getattr(self.config.training, "min_learning_rate", 1e-6)

            if epochs_no_improve > 0 and epochs_no_improve % reduce_lr_patience == 0:
                old_lr = float(self.optimizer.learning_rate.numpy())
                new_lr = max(old_lr * reduce_lr_factor, min_lr)
                if new_lr < old_lr:
                    self.optimizer.learning_rate.assign(new_lr)
                    self.logger.info(
                        f"  Reduced learning rate: {old_lr:.2e} -> {new_lr:.2e}"
                    )

            # Early stopping
            if epochs_no_improve >= self.config.training.patience:
                self.logger.info(
                    f"Early stopping after {epoch + 1} epochs "
                    f"(no improvement for {self.config.training.patience} epochs)"
                )
                break

            # Periodic profiling save (every 5 epochs) for early stopping safety
            if self.profiler.enabled and (epoch + 1) % 5 == 0:
                self._save_profiling_report(final=False, epoch=epoch + 1)

        self.logger.info("=" * 70)
        self.logger.info("GRAD Training Complete!")
        self.logger.info(
            f"Best validation loss: {float(self.best_val_loss.numpy()):.4f}"
        )
        self.logger.info("=" * 70)

        # Save and print profiling report (final)
        if self.profiler.enabled:
            self._save_profiling_report(final=True)
            self.profiler.print_summary()
