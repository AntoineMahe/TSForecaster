#!/usr/bin/env python3
"""
Prometheus metrics for TSForecaster training monitoring.

Provides comprehensive metrics for long-running training experiments:
- Training loss and metrics over time
- Validation performance
- Training speed and throughput
- Model and data configuration
- GPU utilization and memory
- Early stopping and convergence tracking

Metrics are exposed on port 8001 and scraped by Prometheus.
"""

import logging
import time
import psutil
from typing import Optional, Dict, Any
from prometheus_client import (
    Counter, Gauge, Histogram, Info, Summary,
    CollectorRegistry, push_to_gateway
)

logger = logging.getLogger(__name__)


class TrainingMetrics:
    """
    Prometheus metrics collector for training experiments.

    Usage:
        metrics = TrainingMetrics(
            experiment_name="lstm_btc_eur_5m",
            model_type="LSTM",
            product="btc_eur_5m"
        )
        metrics.start_server(port=8001)

        # During training
        metrics.update_training_step(epoch=1, step=100, loss=0.05)
        metrics.update_validation(epoch=1, val_loss=0.06, val_mae=0.03)
    """

    def __init__(
        self,
        experiment_name: str,
        model_type: str,
        product: str,
        training_scheme: str = "uniform",
        pushgateway_url: str = "pushgateway:9091"
    ):
        """
        Initialize training metrics.

        Args:
            experiment_name: Unique experiment identifier
            model_type: Model architecture (MLP, LSTM, CNN, etc.)
            product: Data product being trained on
            training_scheme: Training scheme (uniform, per, grad, etc.)
            pushgateway_url: Pushgateway URL for pushing metrics
        """
        self.experiment_name = experiment_name
        self.model_type = model_type
        self.product = product
        self.training_scheme = training_scheme
        self.pushgateway_url = pushgateway_url

        # Create custom registry for this experiment
        self.registry = CollectorRegistry()

        # Common labels for all metrics
        self.labels = {
            'experiment': experiment_name,
            'model': model_type,
            'product': product,
            'scheme': training_scheme
        }

        # Training progress metrics
        self.epoch_counter = Counter(
            'tsforecaster_training_epochs_total',
            'Total number of training epochs completed',
            labelnames=list(self.labels.keys()),
            registry=self.registry
        )

        self.step_counter = Counter(
            'tsforecaster_training_steps_total',
            'Total number of training steps (batches) completed',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Loss metrics
        self.train_loss = Gauge(
            'tsforecaster_training_loss',
            'Current training loss',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.val_loss = Gauge(
            'tsforecaster_validation_loss',
            'Current validation loss',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.train_mae = Gauge(
            'tsforecaster_training_mae',
            'Current training Mean Absolute Error',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.val_mae = Gauge(
            'tsforecaster_validation_mae',
            'Current validation Mean Absolute Error',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Best performance tracking
        self.best_val_loss = Gauge(
            'tsforecaster_best_validation_loss',
            'Best validation loss achieved so far',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.epochs_since_improvement = Gauge(
            'tsforecaster_epochs_since_improvement',
            'Number of epochs since validation loss improved',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Training speed metrics
        self.epoch_duration = Histogram(
            'tsforecaster_epoch_duration_seconds',
            'Time taken to complete an epoch',
            labelnames=list(self.labels.keys()),
            buckets=(10, 30, 60, 120, 300, 600, 1800, 3600)  # 10s to 1h
        ,
        registry=self.registry
    )

        self.step_duration = Summary(
            'tsforecaster_step_duration_seconds',
            'Time taken per training step (batch)',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.samples_per_second = Gauge(
            'tsforecaster_training_samples_per_second',
            'Training throughput in samples/second',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Model configuration (Info metric)
        self.model_config = Info(
            'tsforecaster_model_config',
            'Model configuration details',
            labelnames=['experiment', 'model', 'product']
        ,
        registry=self.registry
    )

        # Data configuration
        self.data_config = Info(
            'tsforecaster_data_config',
            'Data configuration details',
            labelnames=['experiment', 'product']
        ,
        registry=self.registry
    )

        # Training configuration
        self.training_config = Info(
            'tsforecaster_training_config',
            'Training configuration details',
            labelnames=['experiment', 'scheme']
        ,
        registry=self.registry
    )

        # Early stopping state
        self.early_stopping_triggered = Gauge(
            'tsforecaster_early_stopping_triggered',
            'Whether early stopping has been triggered (0=no, 1=yes)',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # System resource metrics
        self.cpu_usage = Gauge(
            'tsforecaster_cpu_usage_percent',
            'CPU usage percentage',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.memory_usage = Gauge(
            'tsforecaster_memory_usage_bytes',
            'Memory usage in bytes',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.gpu_memory_used = Gauge(
            'tsforecaster_gpu_memory_used_bytes',
            'GPU memory used in bytes',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.gpu_memory_total = Gauge(
            'tsforecaster_gpu_memory_total_bytes',
            'Total GPU memory in bytes',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Stateful RNN specific metrics
        self.state_resets = Counter(
            'tsforecaster_rnn_state_resets_total',
            'Number of times RNN hidden states were reset',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Training scheme specific metrics (PER, GRAD)
        self.priority_updates = Counter(
            'tsforecaster_per_priority_updates_total',
            'Number of priority buffer updates (PER only)',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.superbatch_samples = Counter(
            'tsforecaster_grad_superbatch_samples_total',
            'Number of superbatch samples processed (GRAD only)',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Checkpoint metrics
        self.checkpoints_saved = Counter(
            'tsforecaster_checkpoints_saved_total',
            'Total number of checkpoints saved',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Training status
        self.training_active = Gauge(
            'tsforecaster_training_active',
            'Whether training is currently active (1) or not (0)',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Timestamps
        self.training_start_time = Gauge(
            'tsforecaster_training_start_timestamp',
            'Unix timestamp when training started',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        self.last_update_time = Gauge(
            'tsforecaster_last_update_timestamp',
            'Unix timestamp of last metrics update',
            labelnames=list(self.labels.keys())
        ,
        registry=self.registry
    )

        # Multi-step prediction metrics (for RSS paper)
        self.multistep_loss = Gauge(
            'tsforecaster_multistep_loss',
            'Multi-step prediction loss',
            labelnames=list(self.labels.keys()) + ['horizon']
        ,
        registry=self.registry
    )

        logger.info(f"Initialized training metrics for experiment: {experiment_name}")

    def push(self):
        """
        Push current metrics to Pushgateway.

        This should be called periodically during training (e.g., after each epoch).
        Metrics persist in Pushgateway even after training completes.
        """
        try:
            push_to_gateway(
                self.pushgateway_url,
                job='tsforecaster_training',
                registry=self.registry,
                grouping_key=self.labels
            )
            logger.debug(f"Pushed metrics to {self.pushgateway_url}")
        except Exception as e:
            logger.warning(f"Failed to push metrics to Pushgateway: {e}")

    def update_training_step(
        self,
        epoch: int,
        step: int,
        loss: float,
        mae: Optional[float] = None,
        batch_size: Optional[int] = None,
        step_time: Optional[float] = None
    ):
        """
        Update metrics after each training step.

        Args:
            epoch: Current epoch number
            step: Current step number within epoch
            loss: Training loss for this step
            mae: Training MAE for this step (optional)
            batch_size: Batch size for throughput calculation
            step_time: Time taken for this step in seconds
        """
        self.step_counter.labels(**self.labels).inc()
        self.train_loss.labels(**self.labels).set(loss)

        if mae is not None:
            self.train_mae.labels(**self.labels).set(mae)

        if step_time is not None:
            self.step_duration.labels(**self.labels).observe(step_time)

            if batch_size is not None and step_time > 0:
                throughput = batch_size / step_time
                self.samples_per_second.labels(**self.labels).set(throughput)

        self.last_update_time.labels(**self.labels).set(time.time())

    def update_validation(
        self,
        epoch: int,
        val_loss: float,
        val_mae: Optional[float] = None,
        is_best: bool = False
    ):
        """
        Update validation metrics.

        Args:
            epoch: Current epoch number
            val_loss: Validation loss
            val_mae: Validation MAE (optional)
            is_best: Whether this is the best validation loss so far
        """
        self.val_loss.labels(**self.labels).set(val_loss)

        if val_mae is not None:
            self.val_mae.labels(**self.labels).set(val_mae)

        if is_best:
            self.best_val_loss.labels(**self.labels).set(val_loss)
            self.epochs_since_improvement.labels(**self.labels).set(0)
        else:
            # Increment epochs since improvement
            current = self.epochs_since_improvement.labels(**self.labels)._value.get()
            self.epochs_since_improvement.labels(**self.labels).set(current + 1)

        self.last_update_time.labels(**self.labels).set(time.time())

    def complete_epoch(self, epoch: int, duration: float):
        """
        Mark epoch completion.

        Args:
            epoch: Epoch number that just completed
            duration: Time taken for the epoch in seconds
        """
        self.epoch_counter.labels(**self.labels).inc()
        self.epoch_duration.labels(**self.labels).observe(duration)
        self.last_update_time.labels(**self.labels).set(time.time())

    def update_system_metrics(self):
        """Update system resource usage metrics."""
        try:
            # CPU and memory
            self.cpu_usage.labels(**self.labels).set(psutil.cpu_percent())
            memory = psutil.virtual_memory()
            self.memory_usage.labels(**self.labels).set(memory.used)

            # GPU metrics (if available)
            try:
                import tensorflow as tf
                gpus = tf.config.list_physical_devices('GPU')
                if gpus:
                    # Note: TensorFlow doesn't expose detailed GPU memory stats easily
                    # This is a placeholder - actual implementation would use nvidia-smi or pynvml
                    pass
            except Exception as e:
                logger.debug(f"Could not get GPU metrics: {e}")

        except Exception as e:
            logger.warning(f"Error updating system metrics: {e}")

    def set_model_config(self, config: Dict[str, Any]):
        """
        Set model configuration info.

        Args:
            config: Dictionary of model configuration parameters
        """
        # Convert all values to strings for Info metric
        config_str = {k: str(v) for k, v in config.items()}
        self.model_config.labels(
            experiment=self.experiment_name,
            model=self.model_type,
            product=self.product
        ).info(config_str)

    def set_data_config(self, config: Dict[str, Any]):
        """
        Set data configuration info.

        Args:
            config: Dictionary of data configuration parameters
        """
        config_str = {k: str(v) for k, v in config.items()}
        self.data_config.labels(
            experiment=self.experiment_name,
            product=self.product
        ).info(config_str)

    def set_training_config(self, config: Dict[str, Any]):
        """
        Set training configuration info.

        Args:
            config: Dictionary of training configuration parameters
        """
        config_str = {k: str(v) for k, v in config.items()}
        self.training_config.labels(
            experiment=self.experiment_name,
            scheme=self.training_scheme
        ).info(config_str)

    def set_training_active(self, active: bool):
        """
        Set whether training is currently active.

        Args:
            active: True if training is running, False otherwise
        """
        self.training_active.labels(**self.labels).set(1 if active else 0)

        if active:
            self.training_start_time.labels(**self.labels).set(time.time())

    def trigger_early_stopping(self):
        """Mark that early stopping has been triggered."""
        self.early_stopping_triggered.labels(**self.labels).set(1)
        logger.info("Early stopping triggered - metric updated")

    def save_checkpoint(self):
        """Increment checkpoint counter."""
        self.checkpoints_saved.labels(**self.labels).inc()

    def reset_rnn_state(self):
        """Increment RNN state reset counter (for continuous RNN)."""
        self.state_resets.labels(**self.labels).inc()

    def update_per_priority(self, num_updates: int = 1):
        """
        Update PER priority buffer update counter.

        Args:
            num_updates: Number of priority updates
        """
        self.priority_updates.labels(**self.labels).inc(num_updates)

    def update_grad_superbatch(self, num_samples: int):
        """
        Update GRAD superbatch sample counter.

        Args:
            num_samples: Number of samples in superbatch
        """
        self.superbatch_samples.labels(**self.labels).inc(num_samples)

    def update_multistep_loss(self, horizon: int, loss: float):
        """
        Update multi-step prediction loss.

        Args:
            horizon: Forecast horizon (1, 5, etc.)
            loss: Multi-step loss value
        """
        labels = {**self.labels, 'horizon': str(horizon)}
        self.multistep_loss.labels(**labels).set(loss)
