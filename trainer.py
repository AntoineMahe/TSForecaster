#!/usr/bin/env python3
"""
Training infrastructure using TensorFlow 2.x eager execution and tf.GradientTape.
"""

import json
import logging
import random as _py_random
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

from experiment_manager import ExperimentManager, ExperimentStatus
from models.distributional.base import DistributionalModel
from models.distributional.quantile import quantile_loss
from monitoring.power_metrics import PowerMetrics
from monitoring.training_metrics import TrainingMetrics
from training.lr_schedules import WarmupCosineDecay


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

        # Check if model is distributional
        # Either DistributionalModel or has dist_head attribute (e.g.,
        # MultiGranularityAttention)
        self.is_distributional = isinstance(model, DistributionalModel) or hasattr(
            model, "dist_head"
        )

        # Horizon weights for weighted loss across forecast steps
        hw = getattr(config.training, "horizon_weights", None)
        if hw is not None:
            hw_tensor = tf.constant(hw, dtype=tf.float32)
            self._horizon_weights = hw_tensor / tf.reduce_sum(hw_tensor)
        else:
            self._horizon_weights = None

        # Setup optimizer
        self.optimizer = self._create_optimizer()

        # Setup loss function
        self.loss_fn = self._create_loss_function()

        # Setup metrics
        self.train_loss_metric = tf.keras.metrics.Mean(name="train_loss")
        self.train_mae_metric = tf.keras.metrics.MeanAbsoluteError(name="train_mae")
        self.val_loss_metric = tf.keras.metrics.Mean(name="val_loss")
        self.val_mae_metric = tf.keras.metrics.MeanAbsoluteError(name="val_mae")

        # Training state (must be created BEFORE checkpointing setup)
        self.current_epoch = tf.Variable(0, dtype=tf.int32, name="current_epoch")
        self.global_step = tf.Variable(0, dtype=tf.int32, name="global_step")
        self.best_val_loss = tf.Variable(
            float("inf"), dtype=tf.float32, name="best_val_loss"
        )
        self.epochs_without_improvement = tf.Variable(
            0, dtype=tf.int32, name="epochs_without_improvement"
        )

        # Best model weights path (separate from checkpoint manager)
        self.best_model_weights_path = None

        # Signal handling for graceful shutdown
        self.shutdown_requested = False
        self._setup_signal_handlers()

        # Setup checkpointing (after training state variables are created)
        self.checkpoint, self.checkpoint_manager = self._setup_checkpointing()

        # Setup TensorBoard
        self.train_writer, self.val_writer = self._setup_tensorboard()

        # Experiment tracking (optional)
        self.experiment_manager = None
        self.experiment_id = None

        if getattr(
            config.training, "enable_experiment_tracking", True
        ):  # Default: enabled
            try:
                db_path = getattr(
                    config.logging, "experiment_db_path", "experiments.db"
                )
                self.experiment_manager = ExperimentManager(db_path=db_path)

                # Check if experiment already exists (resumption)
                existing_exp = self.experiment_manager.get_experiment(
                    name=config.experiment_name
                )

                if existing_exp:
                    self.experiment_id = existing_exp.id
                    self.logger.info(
                        f"Found existing experiment: {config.experiment_name} (ID: "
                        f"{self.experiment_id})"
                    )
                else:
                    # Create new experiment
                    self.experiment_id = self.experiment_manager.create_experiment(
                        name=config.experiment_name,
                        model_type=config.model.model_type,
                        config=config,
                        training_scheme=getattr(
                            config.training, "training_scheme", "uniform"
                        ),
                        total_epochs=config.training.epochs,
                        git_commit=self._get_git_commit(),
                    )
                    self.logger.info(
                        f"Created new experiment: {config.experiment_name} (ID: "
                        f"{self.experiment_id})"
                    )

            except Exception as e:
                self.logger.warning(f"Failed to initialize experiment tracking: {e}")
                self.experiment_manager = None
                self.experiment_id = None

        # Prometheus metrics (optional)
        self.metrics = None
        self.power_metrics = None

        if getattr(config.training, "enable_prometheus", False):
            try:
                pushgateway_url = getattr(
                    config.training, "pushgateway_url", "pushgateway:9091"
                )
                self.metrics = TrainingMetrics(
                    experiment_name=config.experiment_name,
                    model_type=config.model.model_type,
                    product=config.data.product,
                    training_scheme=getattr(
                        config.training, "training_scheme", "uniform"
                    ),
                    pushgateway_url=pushgateway_url,
                )

                # Set configuration info
                self.metrics.set_model_config(
                    {
                        "model_type": config.model.model_type,
                        "hidden_units": str(config.model.hidden_units),
                        "dropout": config.model.dropout,
                        "activation": config.model.activation,
                    }
                )
                self.metrics.set_data_config(
                    {
                        "sequence_length": config.data.sequence_length,
                        "forecast_horizon": config.data.forecast_horizon,
                        "features": str(config.data.features),
                    }
                )
                self.metrics.set_training_config(
                    {
                        "optimizer": config.training.optimizer,
                        "learning_rate": config.training.learning_rate,
                        "batch_size": config.training.batch_size,
                        "epochs": config.training.epochs,
                        "patience": config.training.patience,
                        "loss": config.training.loss,
                    }
                )

                self.logger.info("Prometheus metrics enabled")

                # Initialize power monitoring (if enabled)
                if getattr(
                    config.training, "enable_power_monitoring", True
                ):  # Default: enabled
                    try:
                        pushgateway_url = getattr(
                            config.training, "pushgateway_url", "pushgateway:9091"
                        )
                        self.power_metrics = PowerMetrics(
                            experiment_name=config.experiment_name,
                            model_type=config.model.model_type,
                            product=config.data.product,
                            update_interval=getattr(
                                config.training, "power_update_interval", 1.0
                            ),
                            pushgateway_url=pushgateway_url,
                        )
                        self.logger.info("Power monitoring enabled")
                    except Exception as e:
                        self.logger.warning(
                            f"Failed to initialize power monitoring: {e}"
                        )
                        self.power_metrics = None

            except Exception as e:
                self.logger.warning(f"Failed to initialize Prometheus metrics: {e}")
                self.metrics = None
                self.power_metrics = None

        self.logger.info(f"Trainer initialized for {config.experiment_name}")
        self.logger.info(
            f"Optimizer: {config.training.optimizer}, LR: "
            f"{config.training.learning_rate}"
        )
        self.logger.info(f"Loss: {config.training.loss}")

    def _make_optimizer(self, learning_rate) -> tf.keras.optimizers.Optimizer:
        """Build the configured optimizer family with optional gradient clipping.

        Args:
            learning_rate: Constant rate or a LearningRateSchedule

        Raises:
            ValueError: Unknown optimizer name or non-positive clipnorm
        """
        tc = self.config.training
        kwargs = {}
        if tc.clipnorm is not None:
            if tc.clipnorm <= 0:
                raise ValueError(f"clipnorm must be > 0 when set, got {tc.clipnorm}")
            kwargs["global_clipnorm"] = tc.clipnorm

        optimizer_name = tc.optimizer.lower()
        if optimizer_name == "adam":
            return tf.keras.optimizers.Adam(learning_rate=learning_rate, **kwargs)
        elif optimizer_name == "sgd":
            return tf.keras.optimizers.SGD(learning_rate=learning_rate, **kwargs)
        elif optimizer_name == "rmsprop":
            return tf.keras.optimizers.RMSprop(learning_rate=learning_rate, **kwargs)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

    def _create_optimizer(self) -> tf.keras.optimizers.Optimizer:
        """Create optimizer from config (constant LR or warm-up/cosine schedule)."""
        tc = self.config.training
        lr = tc.learning_rate

        if tc.lr_warmup_steps > 0 or tc.lr_decay_steps > 0:
            # Reduce-on-plateau assigns optimizer.learning_rate, which a
            # schedule would silently overwrite on the next step. It can only
            # fire within min(patience, epochs) epochs, so refuse the mix.
            if tc.reduce_lr_patience <= min(tc.patience, tc.epochs):
                raise ValueError(
                    "LR schedule (lr_warmup_steps/lr_decay_steps) cannot be "
                    "combined with reduce-on-plateau: "
                    f"reduce_lr_patience={tc.reduce_lr_patience}, "
                    f"patience={tc.patience}, epochs={tc.epochs}. Disable "
                    "reduce-LR by setting reduce_lr_patience above "
                    "patience and epochs."
                )
            lr = WarmupCosineDecay(
                peak=tc.learning_rate,
                warmup_steps=tc.lr_warmup_steps,
                decay_steps=tc.lr_decay_steps,
                min_fraction=tc.lr_min_fraction,
            )
        return self._make_optimizer(lr)

    def _create_loss_function(self):
        """Create loss function from config."""
        # For distributional models, we handle loss in train_step directly
        if self.is_distributional:
            return None  # Will use quantile_loss in train_step

        loss_name = self.config.training.loss.lower()

        if loss_name in ["mse", "l2"]:
            return tf.keras.losses.MeanSquaredError()
        elif loss_name == "mae":
            return tf.keras.losses.MeanAbsoluteError()
        elif loss_name == "huber":
            return tf.keras.losses.Huber()
        else:
            raise ValueError(f"Unknown loss: {loss_name}")

    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown."""

        def signal_handler(signum, frame):
            signame = signal.Signals(signum).name
            self.logger.warning(
                f"Received {signame}, will shutdown gracefully after current epoch"
            )
            self.shutdown_requested = True

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    def _get_git_commit(self) -> str:
        """Get current git commit hash."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return "unknown"

    def _setup_checkpointing(
        self,
    ) -> tuple[tf.train.Checkpoint, tf.train.CheckpointManager]:
        """Setup model checkpointing with full training state."""
        # Create checkpoint with all training state
        checkpoint = tf.train.Checkpoint(
            optimizer=self.optimizer,
            model=self.model,
            current_epoch=self.current_epoch,
            global_step=self.global_step,
            best_val_loss=self.best_val_loss,
            epochs_without_improvement=self.epochs_without_improvement,
        )

        checkpoint_dir = (
            self.config.logging.checkpoint_dir / self.config.experiment_name
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        manager = tf.train.CheckpointManager(
            checkpoint, directory=str(checkpoint_dir), max_to_keep=3
        )

        # Setup best weights directory (separate from checkpoint manager)
        best_weights_dir = checkpoint_dir / "best_weights"
        best_weights_dir.mkdir(parents=True, exist_ok=True)
        best_weights_path = best_weights_dir / "best_model"

        has_best = (best_weights_dir / "best_model.index").exists()
        if (manager.latest_checkpoint or has_best) and not self.config.logging.resume:
            raise RuntimeError(
                f"Checkpoint directory {checkpoint_dir} already contains a "
                "checkpoint. Use a fresh experiment_name/checkpoint_dir, or set "
                "logging.resume=True (--resume) to continue that run."
            )

        # Check for existing best weights (resume support)
        if (best_weights_dir / "best_model.index").exists():
            self.best_model_weights_path = str(best_weights_path)
            self.logger.info(
                f"Found existing best weights: {self.best_model_weights_path}"
            )

        # Try to restore from latest checkpoint
        if manager.latest_checkpoint:
            checkpoint.restore(manager.latest_checkpoint)
            self.logger.info(f"Restored from checkpoint: {manager.latest_checkpoint}")
            self.logger.info(
                f"  Epoch: {int(self.current_epoch.numpy())}, "
                f"Step: {int(self.global_step.numpy())}, "
                f"Best val_loss: {float(self.best_val_loss.numpy()):.4f}, "
                "Epochs w/o improvement: "
                f"{int(self.epochs_without_improvement.numpy())}"
            )

            # Restore random state if exists
            random_state_path = checkpoint_dir / "random_state.json"
            if random_state_path.exists():
                self._restore_random_state(random_state_path)
        else:
            self.logger.info("No checkpoint found, starting from scratch")

        # Save config.json once when setting up checkpointing
        config_path = checkpoint_dir / "config.json"
        self.config.to_json(config_path)
        self.logger.info(f"Configuration saved to: {config_path}")

        self.logger.info(f"Checkpoints will be saved to: {checkpoint_dir}")
        return checkpoint, manager

    def _save_checkpoint_metadata(
        self, checkpoint_path: str, epoch: int, is_best: bool = False
    ):
        """Save checkpoint metadata including timestamp, git commit, etc."""
        checkpoint_dir = Path(checkpoint_path).parent
        metadata_path = checkpoint_dir / f"checkpoint_{epoch:04d}_metadata.json"

        metadata = {
            "epoch": epoch,
            "global_step": int(self.global_step.numpy()),
            "best_val_loss": float(self.best_val_loss.numpy()),
            "epochs_without_improvement": int(self.epochs_without_improvement.numpy()),
            "timestamp": datetime.now().isoformat(),
            "git_commit": self._get_git_commit(),
            "config_hash": hash(str(self.config)),
            "is_best": is_best,
            "checkpoint_path": str(checkpoint_path),
        }

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        # Save random state separately for deterministic resumption
        random_state_path = checkpoint_dir / "random_state.json"
        self._save_random_state(random_state_path)

    def _save_random_state(self, path: Path):
        """Save NumPy, Python and (best-effort) TF random state.

        Earlier versions only saved the NumPy MT19937 key array and rebuilt
        the rest of the state tuple from hardcoded constants on restore —
        that produced a state that was *plausible* but not bit-equivalent
        to the saved one, breaking the "deterministic resumption" claim.
        We now persist the full state for both NumPy and Python's
        ``random`` module, plus the TF global generator state when one is
        active.
        """
        np_full = (
            np.random.get_state()
        )  # ('MT19937', key_array, pos, has_gauss, cached_gauss)
        py_full = _py_random.getstate()

        state = {
            "numpy": {
                "bit_generator": np_full[0],
                "key": np_full[1].tolist(),
                "pos": int(np_full[2]),
                "has_gauss": int(np_full[3]),
                "cached_gauss": float(np_full[4]),
            },
            # Python's random.getstate() returns (version, internal_state_tuple,
            # gauss_next).
            # The internal state is itself a long tuple of ints; tolist
            # would be a no-op but we explicitly cast for json safety.
            "python": {
                "version": py_full[0],
                "state": list(py_full[1]),
                "gauss_next": py_full[2],
            },
        }

        # TF global generator: only present if user (or a caller) created
        # one. tf.random.set_seed alone uses the older legacy random
        # source; its state isn't directly serialisable via the public API,
        # so we save what we can and accept lower fidelity for that path.
        try:
            gen = tf.random.experimental.get_global_generator()
            state["tf_global_generator"] = gen.state.numpy().tolist()
        except (AttributeError, RuntimeError):
            state["tf_global_generator"] = None

        with open(path, "w") as f:
            json.dump(state, f)

    def _restore_random_state(self, path: Path):
        """Restore NumPy, Python and (best-effort) TF random state."""
        with open(path) as f:
            state = json.load(f)

        np_state = (
            state["numpy"]["bit_generator"],
            np.array(state["numpy"]["key"], dtype=np.uint32),
            state["numpy"]["pos"],
            state["numpy"]["has_gauss"],
            state["numpy"]["cached_gauss"],
        )
        np.random.set_state(np_state)

        py_state = (
            state["python"]["version"],
            tuple(state["python"]["state"]),
            state["python"]["gauss_next"],
        )
        _py_random.setstate(py_state)

        tf_state = state.get("tf_global_generator")
        if tf_state is not None:
            try:
                gen = tf.random.experimental.get_global_generator()
                gen.state.assign(tf.constant(tf_state, dtype=gen.state.dtype))
            except (AttributeError, RuntimeError):
                # Restore best-effort: if we can't reach the generator now
                # but did when saving, we lose the TF state. Logged but
                # not fatal.
                self.logger.warning(
                    "Could not restore TF global generator state — "
                    "TF-level randomness will diverge from the saved run."
                )

        self.logger.info("Restored random state for deterministic resumption")

    def _setup_tensorboard(
        self,
    ) -> tuple[tf.summary.SummaryWriter, tf.summary.SummaryWriter]:
        """Setup TensorBoard writers."""
        tb_dir = self.config.logging.tensorboard_dir / self.config.experiment_name
        train_writer = tf.summary.create_file_writer(str(tb_dir / "train"))
        val_writer = tf.summary.create_file_writer(str(tb_dir / "val"))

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

            if self.is_distributional:
                # For distributional models: predictions = (batch, horizon, features,
                # n_quantiles)
                # Compute quantile loss for each horizon step
                horizon = tf.shape(predictions)[1]

                # Use TensorArray to collect losses in tf.function
                losses = tf.TensorArray(
                    dtype=tf.float32, size=horizon, dynamic_size=False
                )

                for h in tf.range(horizon):
                    preds_h = predictions[:, h, :, :]  # (batch, features, n_quantiles)
                    targets_h = y[:, h, :]  # (batch, features)
                    loss_h = quantile_loss(
                        targets_h,
                        preds_h,
                        self.model.dist_head.quantiles,
                        crossing_penalty_weight=self.config.model.crossing_penalty_weight,
                    )
                    losses = losses.write(
                        h, tf.reduce_mean(loss_h)
                    )  # Write scalar loss

                # Weighted or average loss across horizons
                stacked = losses.stack()
                if self._horizon_weights is not None:
                    loss = tf.reduce_sum(stacked * self._horizon_weights)
                else:
                    loss = tf.reduce_mean(stacked)

                # For MAE metric, use median (50th percentile) predictions
                # Find index of median quantile
                quantiles = tf.constant(
                    self.model.dist_head.quantiles, dtype=tf.float32
                )
                median_idx = tf.argmin(tf.abs(quantiles - 0.5))
                median_preds = predictions[
                    :, :, :, median_idx
                ]  # (batch, horizon, features)
            else:
                # Standard point-estimate models
                loss = self.loss_fn(y, predictions)
                median_preds = predictions

        # Compute gradients
        gradients = tape.gradient(loss, self.model.trainable_variables)

        # Apply gradients
        self.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables, strict=True)
        )

        # Update metrics
        self.train_loss_metric.update_state(loss)
        self.train_mae_metric.update_state(y, median_preds)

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

        if self.is_distributional:
            # For distributional models: predictions = (batch, horizon, features,
            # n_quantiles)
            horizon = tf.shape(predictions)[1]

            # Use TensorArray to collect losses in tf.function
            losses = tf.TensorArray(dtype=tf.float32, size=horizon, dynamic_size=False)

            for h in tf.range(horizon):
                preds_h = predictions[:, h, :, :]  # (batch, features, n_quantiles)
                targets_h = y[:, h, :]  # (batch, features)
                loss_h = quantile_loss(
                    targets_h,
                    preds_h,
                    self.model.dist_head.quantiles,
                    crossing_penalty_weight=self.config.model.crossing_penalty_weight,
                )
                losses = losses.write(h, tf.reduce_mean(loss_h))  # Write scalar loss

            # Weighted or average loss across horizons
            stacked = losses.stack()
            if self._horizon_weights is not None:
                loss = tf.reduce_sum(stacked * self._horizon_weights)
            else:
                loss = tf.reduce_mean(stacked)

            # Use median predictions for MAE metric
            quantiles = tf.constant(self.model.dist_head.quantiles, dtype=tf.float32)
            median_idx = tf.argmin(tf.abs(quantiles - 0.5))
            median_preds = predictions[:, :, :, median_idx]
        else:
            loss = self.loss_fn(y, predictions)
            median_preds = predictions

        # Update metrics
        self.val_loss_metric.update_state(loss)
        self.val_mae_metric.update_state(y, median_preds)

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
        self.train_loss_metric.reset_state()
        self.train_mae_metric.reset_state()

        for num_batches, (x_batch, y_batch) in enumerate(train_dataset, start=1):
            step_time_start = time.time()
            loss = self.train_step(x_batch, y_batch)
            step_time = time.time() - step_time_start

            self.global_step.assign_add(1)

            # Update Prometheus metrics per step
            if self.metrics:
                batch_size = x_batch.shape[0] if hasattr(x_batch, "shape") else None
                self.metrics.update_training_step(
                    epoch=epoch,
                    step=num_batches,
                    loss=float(loss.numpy() if hasattr(loss, "numpy") else loss),
                    mae=float(self.train_mae_metric.result().numpy()),
                    batch_size=batch_size,
                    step_time=step_time,
                )

            # Update power metrics with samples processed
            if self.power_metrics:
                batch_size = x_batch.shape[0] if hasattr(x_batch, "shape") else 0
                self.power_metrics.update_samples_processed(batch_size)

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
        self.val_loss_metric.reset_state()
        self.val_mae_metric.reset_state()

        for x_batch, y_batch in val_dataset:
            self.val_step(x_batch, y_batch)

        avg_loss = self.val_loss_metric.result()
        avg_mae = self.val_mae_metric.result()

        return avg_loss, avg_mae

    def train(self, train_dataset, val_dataset):
        """
        Main training loop with resumption support.

        Args:
            train_dataset: Training tf.data.Dataset
            val_dataset: Validation tf.data.Dataset
        """
        # Get starting epoch (may be resumed from checkpoint)
        start_epoch = int(self.current_epoch.numpy())
        total_epochs = self.config.training.epochs

        self.logger.info("=" * 70)
        if start_epoch > 0:
            self.logger.info(
                f"Resuming training from epoch {start_epoch + 1}/{total_epochs}"
            )
        else:
            self.logger.info("Starting training")
        self.logger.info("=" * 70)

        # Mark experiment as running
        if self.experiment_manager and self.experiment_id:
            self.experiment_manager.update_status(
                self.experiment_id, ExperimentStatus.RUNNING, current_epoch=start_epoch
            )

        # Set training active
        if self.metrics:
            self.metrics.set_training_active(True)

        # Start power monitoring
        if self.power_metrics:
            self.power_metrics.start_monitoring()

        # Get checkpoint frequency from config (default: save every 5 epochs)
        checkpoint_frequency = getattr(self.config.training, "checkpoint_frequency", 5)

        for epoch in range(start_epoch, total_epochs):
            epoch_start_time = time.time()

            # Train
            train_loss, train_mae = self.train_epoch(train_dataset, epoch=epoch + 1)

            # Validate
            val_loss, val_mae = self.validate(val_dataset)

            epoch_time = time.time() - epoch_start_time

            # Update current epoch
            self.current_epoch.assign(epoch + 1)

            # Log to console
            self.logger.info(
                f"Epoch {epoch + 1}/{total_epochs} "
                f"({epoch_time:.1f}s) - "
                f"train_loss: {train_loss:.4f}, train_mae: {train_mae:.4f}, "
                f"val_loss: {val_loss:.4f}, val_mae: {val_mae:.4f}"
            )

            # Log to TensorBoard
            with self.train_writer.as_default():
                tf.summary.scalar("loss", train_loss, step=epoch)
                tf.summary.scalar("mae", train_mae, step=epoch)

            with self.val_writer.as_default():
                tf.summary.scalar("loss", val_loss, step=epoch)
                tf.summary.scalar("mae", val_mae, step=epoch)

            # Check for improvement
            val_loss_value = float(val_loss.numpy())
            best_val_loss_value = float(self.best_val_loss.numpy())
            is_best = val_loss_value < best_val_loss_value

            if is_best:
                self.best_val_loss.assign(val_loss_value)
                self.epochs_without_improvement.assign(0)

                # Save checkpoint
                save_path = self.checkpoint_manager.save()
                self.logger.info(f"  New best model! Saved checkpoint: {save_path}")
                self._save_checkpoint_metadata(save_path, epoch + 1, is_best=True)

                # Save best weights separately (not managed by checkpoint_manager)
                checkpoint_dir = (
                    self.config.logging.checkpoint_dir / self.config.experiment_name
                )
                best_weights_path = checkpoint_dir / "best_weights" / "best_model"
                self.model.save_weights(str(best_weights_path))
                self.best_model_weights_path = str(best_weights_path)
                self.logger.info(f"  Best weights saved: {best_weights_path}")

                # Update metrics
                if self.metrics:
                    self.metrics.save_checkpoint()
            else:
                self.epochs_without_improvement.assign_add(1)

            # Periodic checkpoint (every N epochs)
            if (epoch + 1) % checkpoint_frequency == 0:
                save_path = self.checkpoint_manager.save()
                self.logger.info(f"  Periodic checkpoint saved: {save_path}")
                self._save_checkpoint_metadata(save_path, epoch + 1, is_best=False)

            # Log to experiment database
            if self.experiment_manager and self.experiment_id:
                self.experiment_manager.log_epoch_metrics(
                    exp_id=self.experiment_id,
                    epoch=epoch + 1,
                    train_loss=float(train_loss.numpy()),
                    train_mae=float(train_mae.numpy()),
                    val_loss=val_loss_value,
                    val_mae=float(val_mae.numpy()),
                    learning_rate=float(self.optimizer.learning_rate.numpy()),
                    duration_seconds=epoch_time,
                )

                # Update experiment status
                self.experiment_manager.update_status(
                    exp_id=self.experiment_id,
                    status=ExperimentStatus.RUNNING,
                    current_epoch=epoch + 1,
                    best_val_loss=float(self.best_val_loss.numpy()),
                    best_val_mae=float(val_mae.numpy()) if is_best else None,
                )

            # Update Prometheus metrics
            if self.metrics:
                self.metrics.update_validation(
                    epoch=epoch + 1,
                    val_loss=val_loss_value,
                    val_mae=float(val_mae.numpy()),
                    is_best=is_best,
                )
                self.metrics.complete_epoch(epoch=epoch + 1, duration=epoch_time)
                # Push metrics to Pushgateway after each epoch
                self.metrics.push()

            # Push power metrics to Pushgateway
            if self.power_metrics:
                self.power_metrics.push()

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

                # Save final checkpoint
                save_path = self.checkpoint_manager.save()
                self.logger.info(f"  Final checkpoint saved: {save_path}")
                self._save_checkpoint_metadata(save_path, epoch + 1, is_best=False)

                # Update metrics
                if self.metrics:
                    self.metrics.trigger_early_stopping()

                # Mark experiment as completed (early stopping)
                if self.experiment_manager and self.experiment_id:
                    self.experiment_manager.mark_completed(self.experiment_id)

                break

            # Check for graceful shutdown request
            if self.shutdown_requested:
                self.logger.warning(
                    "Shutdown requested, saving checkpoint and exiting..."
                )
                save_path = self.checkpoint_manager.save()
                self.logger.info(f"  Checkpoint saved: {save_path}")
                self._save_checkpoint_metadata(save_path, epoch + 1, is_best=False)

                # Mark experiment as interrupted
                if self.experiment_manager and self.experiment_id:
                    self.experiment_manager.mark_interrupted(self.experiment_id)

                break

        # Training complete - mark as completed if not already marked
        if self.experiment_manager and self.experiment_id:
            exp = self.experiment_manager.get_experiment(exp_id=self.experiment_id)
            if exp and exp.status not in [
                ExperimentStatus.COMPLETED.value,
                ExperimentStatus.INTERRUPTED.value,
            ]:
                self.experiment_manager.mark_completed(self.experiment_id)

        # Training complete
        if self.metrics:
            self.metrics.set_training_active(False)

        # Stop power monitoring and print report
        if self.power_metrics:
            self.power_metrics.stop_monitoring()
            self.power_metrics.print_power_report()

        self.logger.info("=" * 70)
        self.logger.info(
            f"Training complete! Best val_loss: {float(self.best_val_loss.numpy()):.4f}"
        )
        self.logger.info("=" * 70)

    def load_pretrained_weights(self, path: str):
        """
        Load pretrained model weights for transfer learning.

        Args:
            path: Path to saved weights (e.g., from model.save_weights())
        """
        self.model.load_weights(path)
        self.logger.info(f"Loaded pretrained weights from: {path}")

        # Reset training state for fresh finetuning
        self.current_epoch.assign(0)
        self.global_step.assign(0)
        self.best_val_loss.assign(float("inf"))
        self.epochs_without_improvement.assign(0)
        self.best_model_weights_path = None
        self.logger.info("Reset training state for finetuning")

    def prepare_for_finetuning(self, lr: float):
        """
        Create fresh optimizer with new learning rate for finetuning.

        Args:
            lr: Learning rate for finetuning
        """
        old_lr = float(self.optimizer.learning_rate.numpy())

        # Honour the configured optimizer family — finetuning shouldn't
        # silently swap the user's SGD/RMSprop choice for Adam.
        optimizer_name = self.config.training.optimizer.lower()
        self.optimizer = self._make_optimizer(lr)

        self.logger.info(
            f"Created fresh {optimizer_name} optimizer for finetuning: "
            f"LR {old_lr:.2e} -> {lr:.2e}"
        )

        # Re-create checkpoint with new optimizer.
        self.checkpoint = tf.train.Checkpoint(
            optimizer=self.optimizer,
            model=self.model,
            current_epoch=self.current_epoch,
            global_step=self.global_step,
            best_val_loss=self.best_val_loss,
            epochs_without_improvement=self.epochs_without_improvement,
        )

        # CheckpointManager keeps an internal reference to the original
        # checkpoint object, so without this rebuild future ``manager.save``
        # calls would persist the OLD optimizer state. Rebuild the manager
        # against the new checkpoint, pointing at the same directory.
        checkpoint_dir = (
            self.config.logging.checkpoint_dir / self.config.experiment_name
        )
        self.checkpoint_manager = tf.train.CheckpointManager(
            self.checkpoint, directory=str(checkpoint_dir), max_to_keep=3
        )

    def restore_best_checkpoint(self):
        """Restore the best model weights.

        Falls back to the latest checkpoint when no best-weights path is set —
        this is benign because the only paths that null-out best_model_weights_path
        (load_pretrained_weights, fresh init) also have not yet recorded any
        validation improvement, so "latest" and "best" are equivalent.
        """
        if self.best_model_weights_path:
            self.model.load_weights(self.best_model_weights_path)
            self.logger.info(f"Restored best weights: {self.best_model_weights_path}")
        elif self.checkpoint_manager.latest_checkpoint:
            self.checkpoint.restore(self.checkpoint_manager.latest_checkpoint)
            self.logger.info(
                "No best weights found, restored latest checkpoint: "
                f"{self.checkpoint_manager.latest_checkpoint}"
            )
        else:
            self.logger.warning("No checkpoint found to restore")
