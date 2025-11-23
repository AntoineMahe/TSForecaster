#!/usr/bin/env python3
"""
Base model class for all forecasting models.
"""

import tensorflow as tf
import logging
from typing import Dict, Any


class BaseForecaster(tf.keras.Model):
    """
    Base class for all time-series forecasting models.

    All models should inherit from this class and implement the call() method.
    Provides common functionality for logging, metrics, and model management.
    """

    def __init__(self, config, name=None, **kwargs):
        """
        Initialize base forecaster.

        Args:
            config: Configuration object with model parameters
            name: Optional model name
            **kwargs: Additional arguments passed to tf.keras.Model
        """
        super().__init__(name=name, **kwargs)
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initializing {self.__class__.__name__}")

    def call(self, inputs, training=False):
        """
        Forward pass through the model.

        Args:
            inputs: Input tensor of shape (batch, sequence_length, features)
            training: Boolean indicating training mode

        Returns:
            Predictions of shape (batch, forecast_horizon, output_dim)
        """
        raise NotImplementedError("Subclasses must implement call() method")

    def get_config(self) -> Dict[str, Any]:
        """
        Get model configuration for serialization.

        Returns:
            Dictionary of configuration parameters
        """
        return {
            'model_type': self.__class__.__name__,
            'hidden_units': getattr(self.config.model, 'hidden_units', None),
            'dropout': getattr(self.config.model, 'dropout', None),
            'activation': getattr(self.config.model, 'activation', None),
        }

    def summary_with_config(self):
        """Print model summary along with configuration."""
        self.logger.info("=" * 70)
        self.logger.info(f"Model: {self.__class__.__name__}")
        self.logger.info("=" * 70)
        self.summary(print_fn=self.logger.info)
        self.logger.info("\nConfiguration:")
        for key, value in self.get_config().items():
            self.logger.info(f"  {key}: {value}")
        self.logger.info("=" * 70)
