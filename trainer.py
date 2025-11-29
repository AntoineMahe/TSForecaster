#!/usr/bin/env python3
"""
Training infrastructure using TensorFlow 2.x eager execution and tf.GradientTape.
"""

import tensorflow as tf
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple
import time
from monitoring.training_metrics import TrainingMetrics


class Trainer:
    """
    Trainer class for time-series forecasting models.

    Handles training loop, validation, checkpointing, and TensorBoard logging.
    Uses tf.GradientTape for gradient computation (TF2 style).
    """

    def __init__(self, model: tf.keras.Model, config):
        """
        Initialize trainer.

        Args:
            model: tf.keras.Model to train
            config: Configuration object
        """
        self.model = model
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Setup optimizer
        self.optimizer = self._create_optimizer()

        # Setup loss function
        self.loss_fn = self._create_loss_function()

        # Setup metrics
        self.train_loss_metric = tf.keras.metrics.Mean(name='train_loss')
        self.train_mae_metric = tf.keras.metrics.MeanAbsoluteError(name='train_mae')
        self.val_loss_metric = tf.keras.metrics.Mean(name='val_loss')
        self.val_mae_metric = tf.keras.metrics.MeanAbsoluteError(name='val_mae')

        # Setup checkpointing
        self.checkpoint, self.checkpoint_manager = self._setup_checkpointing()

        # Setup TensorBoard
        self.train_writer, self.val_writer = self._setup_tensorboard()

        # Training state
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0

        # Prometheus metrics (optional)
        self.metrics = None
        if getattr(config.training, 'enable_prometheus', False):
            try:
                self.metrics = TrainingMetrics(
                    experiment_name=config.experiment_name,
                    model_type=config.model.model_type,
                    product=config.data.product,
                    training_scheme=getattr(config.training, 'training_scheme', 'uniform'),
                    port=getattr(config.training, 'prometheus_port', 8001)
                )
                self.metrics.start_server()

                # Set configuration info
                self.metrics.set_model_config({
                    'model_type': config.model.model_type,
                    'hidden_units': str(config.model.hidden_units),
                    'dropout': config.model.dropout,
                    'activation': config.model.activation
                })
                self.metrics.set_data_config({
                    'sequence_length': config.data.sequence_length,
                    'forecast_horizon': config.data.forecast_horizon,
                    'features': str(config.data.features)
                })
                self.metrics.set_training_config({
                    'optimizer': config.training.optimizer,
                    'learning_rate': config.training.learning_rate,
                    'batch_size': config.training.batch_size,
                    'epochs': config.training.epochs,
                    'patience': config.training.patience,
                    'loss': config.training.loss
                })

                self.logger.info("Prometheus metrics enabled")
            except Exception as e:
                self.logger.warning(f"Failed to initialize Prometheus metrics: {e}")
                self.metrics = None

        self.logger.info(f"Trainer initialized for {config.experiment_name}")
        self.logger.info(f"Optimizer: {config.training.optimizer}, LR: {config.training.learning_rate}")
        self.logger.info(f"Loss: {config.training.loss}")

    def _create_optimizer(self) -> tf.keras.optimizers.Optimizer:
        """Create optimizer from config."""
        lr = self.config.training.learning_rate
        optimizer_name = self.config.training.optimizer.lower()

        if optimizer_name == 'adam':
            return tf.keras.optimizers.Adam(learning_rate=lr)
        elif optimizer_name == 'sgd':
            return tf.keras.optimizers.SGD(learning_rate=lr)
        elif optimizer_name == 'rmsprop':
            return tf.keras.optimizers.RMSprop(learning_rate=lr)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

    def _create_loss_function(self):
        """Create loss function from config."""
        loss_name = self.config.training.loss.lower()

        if loss_name in ['mse', 'l2']:
            return tf.keras.losses.MeanSquaredError()
        elif loss_name == 'mae':
            return tf.keras.losses.MeanAbsoluteError()
        elif loss_name == 'huber':
            return tf.keras.losses.Huber()
        else:
            raise ValueError(f"Unknown loss: {loss_name}")

    def _setup_checkpointing(self) -> Tuple[tf.train.Checkpoint, tf.train.CheckpointManager]:
        """Setup model checkpointing."""
        checkpoint = tf.train.Checkpoint(
            optimizer=self.optimizer,
            model=self.model,
            step=tf.Variable(0)
        )

        checkpoint_dir = self.config.logging.checkpoint_dir / self.config.experiment_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        manager = tf.train.CheckpointManager(
            checkpoint,
            directory=str(checkpoint_dir),
            max_to_keep=3
        )

        # Save config.json once when setting up checkpointing
        config_path = checkpoint_dir / 'config.json'
        self.config.to_json(config_path)
        self.logger.info(f"Configuration saved to: {config_path}")

        self.logger.info(f"Checkpoints will be saved to: {checkpoint_dir}")
        return checkpoint, manager

    def _setup_tensorboard(self) -> Tuple[tf.summary.SummaryWriter, tf.summary.SummaryWriter]:
        """Setup TensorBoard writers."""
        tb_dir = self.config.logging.tensorboard_dir / self.config.experiment_name
        train_writer = tf.summary.create_file_writer(str(tb_dir / 'train'))
        val_writer = tf.summary.create_file_writer(str(tb_dir / 'val'))

        self.logger.info(f"TensorBoard logs: {tb_dir}")
        return train_writer, val_writer

    @tf.function
    def train_step(self, x, y):
        """
        Single training step using tf.GradientTape.

        Args:
            x: Input tensor (batch, sequence_length, features)
            y: Target tensor (batch, forecast_horizon, output_dim)

        Returns:
            loss: Scalar loss value
        """
        with tf.GradientTape() as tape:
            predictions = self.model(x, training=True)
            loss = self.loss_fn(y, predictions)

        # Compute gradients
        gradients = tape.gradient(loss, self.model.trainable_variables)

        # Apply gradients
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))

        # Update metrics
        self.train_loss_metric.update_state(loss)
        self.train_mae_metric.update_state(y, predictions)

        return loss

    @tf.function
    def val_step(self, x, y):
        """
        Single validation step.

        Args:
            x: Input tensor
            y: Target tensor

        Returns:
            loss: Scalar loss value
        """
        predictions = self.model(x, training=False)
        loss = self.loss_fn(y, predictions)

        # Update metrics
        self.val_loss_metric.update_state(loss)
        self.val_mae_metric.update_state(y, predictions)

        return loss

    def train_epoch(self, train_dataset, epoch: int = 0):
        """
        Train for one epoch.

        Args:
            train_dataset: tf.data.Dataset of (x, y) tuples
            epoch: Current epoch number (for metrics)

        Returns:
            Average loss for the epoch
        """
        self.train_loss_metric.reset_states()
        self.train_mae_metric.reset_states()

        num_batches = 0
        step_start_time = time.time()

        for x_batch, y_batch in train_dataset:
            step_time_start = time.time()
            loss = self.train_step(x_batch, y_batch)
            step_time = time.time() - step_time_start

            self.global_step += 1
            num_batches += 1

            # Update Prometheus metrics per step
            if self.metrics:
                batch_size = x_batch.shape[0] if hasattr(x_batch, 'shape') else None
                self.metrics.update_training_step(
                    epoch=epoch,
                    step=num_batches,
                    loss=float(loss.numpy() if hasattr(loss, 'numpy') else loss),
                    mae=float(self.train_mae_metric.result().numpy()),
                    batch_size=batch_size,
                    step_time=step_time
                )

            # Log periodically
            if num_batches % self.config.logging.log_frequency == 0:
                self.logger.info(
                    f"  Batch {num_batches}: "
                    f"loss={loss:.4f}, "
                    f"mae={self.train_mae_metric.result():.4f}"
                )

                # Update system metrics periodically
                if self.metrics:
                    self.metrics.update_system_metrics()

        avg_loss = self.train_loss_metric.result()
        avg_mae = self.train_mae_metric.result()

        return avg_loss, avg_mae

    def validate(self, val_dataset):
        """
        Run validation.

        Args:
            val_dataset: tf.data.Dataset of (x, y) tuples

        Returns:
            Average validation loss
        """
        self.val_loss_metric.reset_states()
        self.val_mae_metric.reset_states()

        for x_batch, y_batch in val_dataset:
            self.val_step(x_batch, y_batch)

        avg_loss = self.val_loss_metric.result()
        avg_mae = self.val_mae_metric.result()

        return avg_loss, avg_mae

    def train(self, train_dataset, val_dataset):
        """
        Main training loop.

        Args:
            train_dataset: Training tf.data.Dataset
            val_dataset: Validation tf.data.Dataset
        """
        self.logger.info("=" * 70)
        self.logger.info("Starting training")
        self.logger.info("=" * 70)

        # Set training active
        if self.metrics:
            self.metrics.set_training_active(True)

        for epoch in range(self.config.training.epochs):
            epoch_start_time = time.time()

            # Train
            train_loss, train_mae = self.train_epoch(train_dataset, epoch=epoch+1)

            # Validate
            val_loss, val_mae = self.validate(val_dataset)

            epoch_time = time.time() - epoch_start_time

            # Log to console
            self.logger.info(
                f"Epoch {epoch+1}/{self.config.training.epochs} "
                f"({epoch_time:.1f}s) - "
                f"train_loss: {train_loss:.4f}, train_mae: {train_mae:.4f}, "
                f"val_loss: {val_loss:.4f}, val_mae: {val_mae:.4f}"
            )

            # Log to TensorBoard
            with self.train_writer.as_default():
                tf.summary.scalar('loss', train_loss, step=epoch)
                tf.summary.scalar('mae', train_mae, step=epoch)

            with self.val_writer.as_default():
                tf.summary.scalar('loss', val_loss, step=epoch)
                tf.summary.scalar('mae', val_mae, step=epoch)

            # Check for improvement
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0

                # Save checkpoint
                save_path = self.checkpoint_manager.save()
                self.logger.info(f"  New best model! Saved checkpoint: {save_path}")

                # Update metrics
                if self.metrics:
                    self.metrics.save_checkpoint()
            else:
                self.epochs_without_improvement += 1

            # Update Prometheus metrics
            if self.metrics:
                self.metrics.update_validation(
                    epoch=epoch+1,
                    val_loss=float(val_loss.numpy()),
                    val_mae=float(val_mae.numpy()),
                    is_best=is_best
                )
                self.metrics.complete_epoch(epoch=epoch+1, duration=epoch_time)

            # Early stopping
            if self.epochs_without_improvement >= self.config.training.patience:
                self.logger.info(
                    f"Early stopping after {epoch+1} epochs "
                    f"(no improvement for {self.config.training.patience} epochs)"
                )

                # Update metrics
                if self.metrics:
                    self.metrics.trigger_early_stopping()

                break

        # Training complete
        if self.metrics:
            self.metrics.set_training_active(False)

        self.logger.info("=" * 70)
        self.logger.info(f"Training complete! Best val_loss: {self.best_val_loss:.4f}")
        self.logger.info("=" * 70)

    def restore_best_checkpoint(self):
        """Restore the best checkpoint."""
        if self.checkpoint_manager.latest_checkpoint:
            self.checkpoint.restore(self.checkpoint_manager.latest_checkpoint)
            self.logger.info(f"Restored checkpoint: {self.checkpoint_manager.latest_checkpoint}")
        else:
            self.logger.warning("No checkpoint found to restore")
