#!/usr/bin/env python3
"""
Continuous RNN Training Scheme

This training scheme is specifically designed for stateful RNN models (LSTM, GRU,
SimpleRNN).
The key difference from uniform training is that the hidden state is preserved across
batches within an epoch, allowing the model to maintain temporal continuity.

Algorithm:
1. At the start of each epoch: Reset RNN hidden states
2. During epoch: Train on batches sequentially WITHOUT shuffling, maintaining hidden
state
3. At the end of epoch: Evaluate on validation set (reset states between trajectories)
4. Repeat for next epoch

This is critical for RSS paper reproduction where continuous-time prediction is
evaluated.

References:
    - RSS paper: "Deep Model Identification Toolbox" (Section on RNN architectures)
    - Original TF1 implementation: Deep-Model-Identification-Toolbox/networks/
"""

import logging

import tensorflow as tf


class ContinuousRNNTrainer:
    """
    Trainer for continuous RNN mode with stateful hidden states.

    Key Features:
    - Stateful RNN models (hidden state persists across batches)
    - No shuffling within epochs (maintains temporal order)
    - Reset states only at epoch boundaries
    - Proper validation with trajectory-based evaluation

    Requirements:
    - Model must be stateful RNN (LSTM, GRU, or SimpleRNN with stateful=True)
    - Model must have reset_states() method
    - Data must be sorted chronologically (no shuffling)
    """

    def __init__(self, model: tf.keras.Model, config):
        """
        Initialize continuous RNN trainer.

        Args:
            model: Stateful RNN model (must have reset_states() method)
            config: Configuration object

        Raises:
            ValueError: If model is not stateful or doesn't have reset_states()
        """
        self.model = model
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Validate model is stateful RNN
        if not hasattr(model, "stateful") or not model.stateful:
            raise ValueError(
                "ContinuousRNNTrainer requires a stateful RNN model. "
                "Initialize your model with stateful=True and batch_size=<fixed_size>"
            )

        if not hasattr(model, "reset_states"):
            raise ValueError(
                "Model must have reset_states() method for continuous training"
            )

        # Setup optimizer
        self.optimizer = self._create_optimizer()

        # Setup loss function
        self.loss_fn = self._create_loss_function()

        # Setup metrics
        self.train_loss_metric = tf.keras.metrics.Mean(name="train_loss")
        self.train_mae_metric = tf.keras.metrics.MeanAbsoluteError(name="train_mae")
        self.val_loss_metric = tf.keras.metrics.Mean(name="val_loss")
        self.val_mae_metric = tf.keras.metrics.MeanAbsoluteError(name="val_mae")

        # Training state
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0

        self.logger.info(
            f"Initialized ContinuousRNNTrainer for {config.model.model_type} "
            f"(stateful mode, no shuffling)"
        )

    def _create_optimizer(self) -> tf.keras.optimizers.Optimizer:
        """Create optimizer based on config."""
        tc = self.config.training
        if tc.lr_warmup_steps > 0 or tc.lr_decay_steps > 0 or tc.clipnorm is not None:
            raise ValueError(
                "ContinuousRNNTrainer does not support LR schedules or gradient "
                "clipping: unset lr_warmup_steps, lr_decay_steps and clipnorm "
                f"(got {tc.lr_warmup_steps}, {tc.lr_decay_steps}, {tc.clipnorm})"
            )
        lr = tc.learning_rate

        if self.config.training.optimizer.lower() == "adam":
            return tf.keras.optimizers.Adam(learning_rate=lr)
        elif self.config.training.optimizer.lower() == "sgd":
            return tf.keras.optimizers.SGD(learning_rate=lr)
        elif self.config.training.optimizer.lower() == "rmsprop":
            return tf.keras.optimizers.RMSprop(learning_rate=lr)
        else:
            self.logger.warning(
                f"Unknown optimizer {self.config.training.optimizer}, using Adam"
            )
            return tf.keras.optimizers.Adam(learning_rate=lr)

    def _create_loss_function(self):
        """Create loss function based on config."""
        if self.config.training.loss == "mse":
            return tf.keras.losses.MeanSquaredError()
        elif self.config.training.loss == "mae":
            return tf.keras.losses.MeanAbsoluteError()
        elif self.config.training.loss == "huber":
            return tf.keras.losses.Huber()
        else:
            self.logger.warning(f"Unknown loss {self.config.training.loss}, using MSE")
            return tf.keras.losses.MeanSquaredError()

    @tf.function
    def _train_step(self, x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """
        Single training step with gradient update.

        Note: Does NOT reset hidden states - maintains continuity across batches.

        Args:
            x: Input batch [batch_size, seq_len, features]
            y: Target batch [batch_size, forecast_horizon, output_dim]

        Returns:
            loss: Scalar loss value
            predictions: Model predictions
        """
        with tf.GradientTape() as tape:
            # Forward pass - hidden state carries over from previous batch
            predictions = self.model(x, training=True)
            loss = self.loss_fn(y, predictions)

        # Compute gradients and update weights
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables, strict=True)
        )

        return loss, predictions

    @tf.function
    def _val_step(self, x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """
        Single validation step (no gradient update).

        Args:
            x: Input batch [batch_size, seq_len, features]
            y: Target batch [batch_size, forecast_horizon, output_dim]

        Returns:
            loss: Scalar loss value
            predictions: Model predictions
        """
        predictions = self.model(x, training=False)
        loss = self.loss_fn(y, predictions)
        return loss, predictions

    def train_epoch(self, train_dataset: tf.data.Dataset, epoch: int) -> dict:
        """
        Train for one epoch with continuous hidden state.

        Key behavior:
        1. Reset states at START of epoch
        2. Process batches sequentially (no shuffle) maintaining hidden state
        3. Return aggregated metrics

        Args:
            train_dataset: Training dataset (must NOT be shuffled for continuous mode)
            epoch: Current epoch number

        Returns:
            dict: Metrics (loss, mae)
        """
        # Reset metrics
        self.train_loss_metric.reset_state()
        self.train_mae_metric.reset_state()

        # CRITICAL: Reset hidden states at epoch boundary
        self.logger.debug(f"Epoch {epoch}: Resetting RNN hidden states")
        self.model.reset_states()

        for num_batches, (x_batch, y_batch) in enumerate(train_dataset, start=1):
            # Train step - hidden state carries over from previous batch
            loss, predictions = self._train_step(x_batch, y_batch)

            # Update metrics
            self.train_loss_metric.update_state(loss)
            self.train_mae_metric.update_state(y_batch, predictions)

            self.global_step += 1

            # Log progress every 10% of epoch
            if num_batches % max(1, int(len(train_dataset) / 10)) == 0:
                self.logger.debug(
                    f"Epoch {epoch} [{num_batches}/{len(train_dataset)}]: "
                    f"loss={loss:.4f}"
                )

        # Get epoch metrics
        metrics = {
            "loss": float(self.train_loss_metric.result()),
            "mae": float(self.train_mae_metric.result()),
        }

        self.logger.info(
            f"Epoch {epoch} training: loss={metrics['loss']:.4f}, "
            f"mae={metrics['mae']:.4f}"
        )

        return metrics

    def validate(self, val_dataset: tf.data.Dataset, epoch: int) -> dict:
        """
        Validate model on validation set.

        For continuous RNN, we reset states between validation trajectories
        to evaluate independent prediction capability.

        Args:
            val_dataset: Validation dataset
            epoch: Current epoch number

        Returns:
            dict: Validation metrics (loss, mae)
        """
        # Reset metrics
        self.val_loss_metric.reset_state()
        self.val_mae_metric.reset_state()

        # Reset states before validation (each validation batch is independent)
        self.model.reset_states()

        for x_batch, y_batch in val_dataset:
            loss, predictions = self._val_step(x_batch, y_batch)

            # Update metrics
            self.val_loss_metric.update_state(loss)
            self.val_mae_metric.update_state(y_batch, predictions)

        # Get validation metrics
        metrics = {
            "loss": float(self.val_loss_metric.result()),
            "mae": float(self.val_mae_metric.result()),
        }

        self.logger.info(
            f"Epoch {epoch} validation: loss={metrics['loss']:.4f}, "
            f"mae={metrics['mae']:.4f}"
        )

        return metrics

    def train(
        self,
        train_dataset: tf.data.Dataset,
        val_dataset: tf.data.Dataset,
        epochs: int | None = None,
    ) -> dict:
        """
        Full training loop for continuous RNN.

        Args:
            train_dataset: Training dataset (NOT shuffled)
            val_dataset: Validation dataset
            epochs: Number of epochs (uses config if None)

        Returns:
            dict: Training history
        """
        if epochs is None:
            epochs = self.config.training.epochs

        self.logger.info(
            f"Starting continuous RNN training for {epochs} epochs "
            f"(batch_size={self.config.training.batch_size}, "
            f"patience={self.config.training.patience})"
        )

        history = {"train_loss": [], "train_mae": [], "val_loss": [], "val_mae": []}

        for epoch in range(epochs):
            self.logger.info(f"\n{'=' * 60}")
            self.logger.info(f"Epoch {epoch + 1}/{epochs}")
            self.logger.info(f"{'=' * 60}")

            # Train epoch with continuous hidden state
            train_metrics = self.train_epoch(train_dataset, epoch + 1)

            # Validate (reset states between trajectories)
            val_metrics = self.validate(val_dataset, epoch + 1)

            # Update history
            history["train_loss"].append(train_metrics["loss"])
            history["train_mae"].append(train_metrics["mae"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_mae"].append(val_metrics["mae"])

            # Check for improvement
            current_val_loss = val_metrics["loss"]
            if current_val_loss < self.best_val_loss:
                improvement = self.best_val_loss - current_val_loss
                self.best_val_loss = current_val_loss
                self.epochs_without_improvement = 0

                self.logger.info(
                    f"✓ Validation loss improved by {improvement:.6f} "
                    f"(new best: {self.best_val_loss:.6f})"
                )
            else:
                self.epochs_without_improvement += 1
                self.logger.info(
                    f"✗ No improvement for {self.epochs_without_improvement} epochs "
                    f"(best: {self.best_val_loss:.6f})"
                )

            # Early stopping
            if (
                self.config.training.patience > 0
                and self.epochs_without_improvement >= self.config.training.patience
            ):
                self.logger.info(
                    f"\nEarly stopping triggered after {epoch + 1} epochs "
                    f"(no improvement for {self.epochs_without_improvement} epochs)"
                )
                break

        self.logger.info(f"\n{'=' * 60}")
        self.logger.info("Training complete!")
        self.logger.info(f"Best validation loss: {self.best_val_loss:.6f}")
        self.logger.info(f"{'=' * 60}\n")

        return history
