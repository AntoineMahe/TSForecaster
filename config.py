#!/usr/bin/env python3
"""
Configuration management for TSForecaster training.
Combines environment variables (.env) with command-line arguments.
"""

import argparse
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import logging

logger = logging.getLogger(__name__)

# Anchor default output paths to the project root (this file's directory)
# instead of the launcher's cwd, so scripts run from anywhere still write
# outputs into the project tree rather than materialising stray folders
# elsewhere on disk.
_PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class DataConfig:
    """Data-related configuration."""

    product: str  # e.g., 'btc_eur_5m' (postgres) or 'easy' (synthetic)
    sequence_length: int = 12  # Input window size
    forecast_horizon: int = 1  # Number of steps to predict
    train_ratio: float = 0.7
    val_ratio: float = 0.2
    test_ratio: float = 0.1
    features: List[str] = field(
        default_factory=lambda: ["open", "high", "low", "close", "volume"]
    )

    # Target column(s) configuration - multivariate support
    target_columns: Optional[List[str]] = None  # None = predict all features (default)
    target_column: Optional[str] = None  # Deprecated, kept for backward compatibility

    # K-Fold Cross-Validation configuration
    use_kfold: bool = False  # Enable k-fold cross-validation
    n_folds: int = 5  # Number of folds (default: 5)
    test_idx: int = 4  # Index of test fold (0 to n_folds-1)
    val_idx: int = 3  # Index of validation fold after test removal (0 to n_folds-2)
    run_all_folds: bool = False  # Run all fold combinations (exhaustive k-fold CV)

    # Data source configuration
    source_type: str = "postgres"  # 'postgres', 'synthetic', 'csv', 'hdf5'
    data_dir: Optional[str] = None  # For CSV/HDF5 source
    num_timesteps: int = 10000  # For synthetic source
    use_pandas: bool = True  # For HDF5 source: use pandas.read_hdf() vs h5py

    # Multi-granularity configuration
    use_multi_granularity: bool = False  # Enable multi-granularity inputs
    granularities: Optional[List[str]] = None  # e.g., ['5m', '15m', '1h']
    steps_per_granularity: Optional[
        Dict[str, int]
    ] = None  # e.g., {'5m': 10, '15m': 10, '1h': 10}

    # Runtime granularity computation
    compute_runtime_granularities: bool = (
        False  # Compute coarser granularities from base at runtime
    )
    base_granularity_for_computation: Optional[
        str
    ] = None  # Base granularity (default: inferred from product name)

    # Stratified time sampling (for reducing dataset size while preserving diversity)
    # Stratified sampling always applies to training data only (val/test remain contiguous)
    use_stratified_sampling: bool = False  # Enable/disable stratified sampling
    stratified_ratio: float = (
        0.8  # Fraction of training data to sample (0 < ratio <= 1.0)
    )
    stratified_periods: int = (
        3  # Number of periods to sample from (beginning/middle/end)
    )
    stratified_strategy: str = (
        "distributed"  # Sampling strategy: 'distributed', 'recent', 'edges'
    )

    def get_target_indices(self) -> List[int]:
        """
        Get indices of target columns to predict.

        Returns:
            List of column indices to predict

        Default behavior: Predict ALL features
        """
        # Backward compatibility: single target_column
        if self.target_column is not None and self.target_columns is None:
            return [self.features.index(self.target_column)]

        # Explicit target_columns list
        if self.target_columns is not None:
            return [self.features.index(col) for col in self.target_columns]

        # Default: predict all features
        return list(range(len(self.features)))

    def get_num_outputs(self) -> int:
        """Get number of output features."""
        return len(self.get_target_indices())


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    model_type: str  # e.g., 'MLP', 'LSTM', 'CNN'
    hidden_units: List[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.0
    l2_regularization: float = 1e-4  # L2 weight regularization (0 = disabled)
    activation: str = "relu"

    # LSTM/GRU specific
    lstm_units: List[int] = field(
        default_factory=lambda: [64, 32]
    )  # LSTM/GRU hidden state sizes (defaults to [64, 32])
    recurrent_dropout: float = 0.0

    # CNN specific
    conv_filters: List[int] = field(
        default_factory=lambda: [32, 64, 128]
    )  # CNN filter counts (default: [32, 64, 128])
    kernel_size: int = 3
    pool_size: int = 2
    kernel_sizes: List[int] = field(
        default_factory=lambda: [3, 4, 5, 6]
    )  # MHCNN: multiple kernel sizes (default: [3,4,5,6])

    # Attention specific
    attention_dim: int = 64

    # Distributional forecasting
    use_distributional: bool = False  # Enable distributional forecasting
    distribution_type: str = (
        "quantile"  # 'quantile', 'categorical', 'mdn', 'evidential'
    )
    quantiles: List[float] = field(
        default_factory=lambda: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    )  # For quantile regression
    # Penalty weight for quantile crossing (0 = disabled). Note: this only
    # has effect when the quantile head's ``enforce_monotonicity=False`` —
    # the default monotone head (cumsum-of-softplus) makes crossing
    # impossible by construction, so the penalty term is identically zero.
    crossing_penalty_weight: float = 1.0


@dataclass
class TrainingConfig:
    """Training loop configuration."""

    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.001
    optimizer: str = "adam"
    loss: str = "mse"
    patience: int = 10  # Early stopping patience

    # Learning rate scheduling (reduce on plateau)
    reduce_lr_patience: int = 5  # Reduce LR after N epochs without improvement
    reduce_lr_factor: float = 0.5  # Multiply LR by this factor on plateau
    min_learning_rate: float = 1e-6  # Floor for LR reduction

    # Advanced training schemes
    training_scheme: str = "uniform"  # 'uniform', 'per', 'grad', 'coteaching'

    # PER (Prioritized Experience Replay) parameters
    per_alpha: Optional[float] = None
    per_beta: Optional[float] = None
    per_epsilon: float = 1e-7
    per_refresh_rate: Optional[int] = None

    # GRAD (Gradient-based) parameters
    superbatch_size: Optional[int] = None
    grad_use_loss_based: bool = (
        True  # True: fast loss-based, False: slow gradient-based
    )

    # Horizon weighting
    horizon_weights: Optional[List[float]] = None  # Per-step loss weights
    target_offset: int = 0  # Skip N timesteps before target starts

    # Transfer learning
    pretrain_product: Optional[str] = None  # Product for pretraining stage
    finetune_product: Optional[str] = None  # Product for finetuning stage
    finetune_epochs: Optional[int] = None  # Epochs for finetuning stage
    finetune_learning_rate: Optional[float] = None  # LR for finetuning stage

    # Co-teaching parameters
    tau: Optional[float] = None
    k_iter: Optional[int] = None

    # Monitoring and tracking
    enable_prometheus: bool = True  # Enable Prometheus metrics export
    prometheus_port: int = 8001  # Port for Prometheus metrics endpoint
    enable_power_monitoring: bool = True  # Enable GPU/CPU power monitoring
    enable_experiment_tracking: bool = True  # Enable SQLite experiment database
    enable_checkpointing: bool = True  # Enable checkpoint saving
    checkpoint_frequency: int = 5  # Save checkpoint every N epochs
    enable_tensorboard: bool = True  # Enable TensorBoard logging
    enable_profiling: bool = False  # Enable PhaseProfiler for timing analysis


@dataclass
class LoggingConfig:
    """Logging and checkpointing configuration."""

    log_dir: Path = field(default_factory=lambda: _PROJECT_ROOT / "logs")
    checkpoint_dir: Path = field(default_factory=lambda: _PROJECT_ROOT / "checkpoints")
    result_dir: Path = field(default_factory=lambda: _PROJECT_ROOT / "results")
    tensorboard_dir: Path = field(
        default_factory=lambda: _PROJECT_ROOT / "logs" / "tensorboard"
    )
    log_frequency: int = 10  # Log every N batches
    save_best_only: bool = True


@dataclass
class Config:
    """Complete configuration for TSForecaster training."""

    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    logging: LoggingConfig

    # Experiment metadata
    experiment_name: Optional[str] = None
    seed: int = 42

    def __post_init__(self):
        """Create directories and validate configuration."""
        if self.experiment_name is None:
            self.experiment_name = self._generate_experiment_name()

        self._create_directories()
        self._validate()

    def _generate_experiment_name(self) -> str:
        """Generate experiment name from config."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{self.model.model_type}_{self.data.product}_{timestamp}"

    def _create_directories(self):
        """Create necessary directories."""
        for dir_path in [
            self.logging.log_dir,
            self.logging.checkpoint_dir,
            self.logging.result_dir,
            self.logging.tensorboard_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

    def _validate(self):
        """Validate configuration parameters."""
        # Check training scheme requirements
        scheme = self.training.training_scheme.lower()

        if scheme == "per":
            # Requires per_alpha, per_beta
            required = ["per_alpha", "per_beta"]
            missing = [p for p in required if getattr(self.training, p) is None]
            if missing:
                raise ValueError(f"PER training scheme requires: {', '.join(missing)}")
            # Set defaults for optional PER parameters
            if self.training.per_epsilon is None:
                self.training.per_epsilon = 1e-6
            if self.training.per_refresh_rate is None:
                self.training.per_refresh_rate = (
                    1000  # Default: refresh every 1000 steps
                )

        elif scheme == "grad":
            if self.training.superbatch_size is None:
                raise ValueError(
                    "GRAD training scheme requires superbatch_size parameter"
                )

        elif scheme == "coteaching":
            if self.training.tau is None or self.training.k_iter is None:
                raise ValueError("Co-teaching requires tau and k_iter parameters")

        elif scheme not in ["uniform"]:
            raise ValueError(
                f"Unknown training scheme: '{scheme}'. "
                f"Supported: uniform, per, grad, coteaching"
            )

        # Validate data split ratios
        total_ratio = self.data.train_ratio + self.data.val_ratio + self.data.test_ratio
        if not 0.99 <= total_ratio <= 1.01:
            raise ValueError(f"Data split ratios must sum to 1.0, got {total_ratio}")

        # Validate stratified sampling ratio
        if self.data.use_stratified_sampling:
            if not 0 < self.data.stratified_ratio <= 1.0:
                raise ValueError(
                    f"stratified_ratio must be in range (0, 1.0], got {self.data.stratified_ratio}"
                )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.

        Converts Path objects to strings for JSON serialization.

        Returns:
            Dictionary representation of config
        """

        def convert_paths(obj):
            """Recursively convert Path objects to strings."""
            if isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, dict):
                return {k: convert_paths(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_paths(item) for item in obj]
            else:
                return obj

        config_dict = asdict(self)
        return convert_paths(config_dict)

    def to_json(self, filepath: Path):
        """
        Save configuration to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

        logger.info(f"Configuration saved to: {filepath}")

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """
        Create Config from dictionary.

        Converts string paths back to Path objects.

        Args:
            config_dict: Dictionary representation of config

        Returns:
            Config instance
        """

        def convert_to_paths(obj, key):
            """Convert specific string fields back to Path objects."""
            path_keys = {
                "log_dir",
                "checkpoint_dir",
                "result_dir",
                "tensorboard_dir",
                "data_dir",
            }
            if key in path_keys and isinstance(obj, str):
                return Path(obj)
            return obj

        # Convert logging paths
        if "logging" in config_dict:
            for key in ["log_dir", "checkpoint_dir", "result_dir", "tensorboard_dir"]:
                if key in config_dict["logging"]:
                    config_dict["logging"][key] = Path(config_dict["logging"][key])

        # Convert data_dir if present
        if "data" in config_dict and "data_dir" in config_dict["data"]:
            if config_dict["data"]["data_dir"] is not None:
                config_dict["data"]["data_dir"] = Path(config_dict["data"]["data_dir"])

        return cls(
            data=DataConfig(**config_dict["data"]),
            model=ModelConfig(**config_dict["model"]),
            training=TrainingConfig(**config_dict["training"]),
            logging=LoggingConfig(**config_dict["logging"]),
            experiment_name=config_dict.get("experiment_name"),
            seed=config_dict.get("seed", 42),
        )

    @classmethod
    def from_json(cls, filepath: Path) -> "Config":
        """
        Load configuration from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            Config instance
        """
        filepath = Path(filepath)

        with open(filepath, "r") as f:
            config_dict = json.load(f)

        logger.info(f"Configuration loaded from: {filepath}")
        return cls.from_dict(config_dict)


def parse_args() -> Config:
    """Parse command-line arguments and create Config object."""
    parser = argparse.ArgumentParser(
        description="Train time-series forecasting models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data arguments
    data_group = parser.add_argument_group("data", "Data configuration")
    data_group.add_argument(
        "--source-type",
        type=str,
        default="postgres",
        choices=["postgres", "synthetic", "csv", "hdf5", "h5", "rss", "rss_boat"],
        help="Data source type",
    )
    data_group.add_argument(
        "--product",
        type=str,
        required=True,
        help="Product to train on (e.g., btc_eur_5m or easy/medium/hard for synthetic)",
    )
    data_group.add_argument(
        "--sequence-length", type=int, default=12, help="Input sequence length"
    )
    data_group.add_argument(
        "--forecast-horizon", type=int, default=1, help="Number of steps to forecast"
    )
    data_group.add_argument("--train-ratio", type=float, default=0.7)
    data_group.add_argument("--val-ratio", type=float, default=0.2)
    data_group.add_argument("--test-ratio", type=float, default=0.1)
    data_group.add_argument(
        "--target-columns",
        type=str,
        nargs="*",
        default=None,
        help="Columns to predict (default: all features). "
        "Examples: --target-columns close  OR  "
        "--target-columns vel_x vel_y vel_z",
    )
    data_group.add_argument(
        "--target-column",
        type=str,
        default=None,
        help="Single column to predict (deprecated, use --target-columns)",
    )
    data_group.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing HDF5 data files (required for h5/hdf5 source types)",
    )
    data_group.add_argument(
        "--features",
        type=str,
        nargs="*",
        default=None,
        help="Feature column names (default: [open, high, low, close, volume]). "
        "For auto-generated names use: --features auto",
    )

    # K-Fold Cross-Validation arguments
    kfold_group = parser.add_argument_group("kfold", "K-Fold Cross-Validation")
    kfold_group.add_argument(
        "--use-kfold",
        action="store_true",
        default=False,
        help="Enable k-fold cross-validation (overrides ratio-based splitting)",
    )
    kfold_group.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of folds for cross-validation (default: 5)",
    )
    kfold_group.add_argument(
        "--test-idx",
        type=int,
        default=4,
        help="Index of test fold (0 to n_folds-1, default: 4)",
    )
    kfold_group.add_argument(
        "--val-idx",
        type=int,
        default=3,
        help="Index of validation fold after test removal (0 to n_folds-2, default: 3)",
    )
    kfold_group.add_argument(
        "--run-all-folds",
        action="store_true",
        default=False,
        help="Run all fold combinations for exhaustive k-fold CV",
    )

    # Stratified sampling arguments
    sampling_group = parser.add_argument_group("sampling", "Stratified time sampling")
    sampling_group.add_argument(
        "--use-stratified-sampling",
        action="store_true",
        default=False,
        help="Enable stratified time sampling (applies to training data only, preserves val/test contiguity)",
    )
    sampling_group.add_argument(
        "--stratified-ratio",
        type=float,
        default=0.8,
        help="Fraction of training data to sample (0 < ratio <= 1.0, default: 0.8)",
    )
    sampling_group.add_argument(
        "--stratified-periods",
        type=int,
        default=3,
        help="Number of periods to sample from (default: 3)",
    )
    sampling_group.add_argument(
        "--stratified-strategy",
        type=str,
        default="distributed",
        choices=["distributed", "recent", "edges"],
        help="Sampling strategy: distributed, recent, edges (default: distributed)",
    )

    # Model arguments
    model_group = parser.add_argument_group("model", "Model architecture")
    model_group.add_argument(
        "--model", type=str, required=True, help="Model type (MLP, LSTM, CNN, etc.)"
    )
    model_group.add_argument("--hidden-units", type=int, nargs="+", default=[64, 32])
    model_group.add_argument(
        "--lstm-units",
        type=int,
        nargs="+",
        default=[64, 32],
        help="LSTM/RNN hidden state sizes (default: [64, 32])",
    )
    model_group.add_argument("--dropout", type=float, default=0.0)
    model_group.add_argument("--activation", type=str, default="relu")

    # Distributional forecasting arguments
    dist_group = parser.add_argument_group(
        "distributional", "Distributional forecasting"
    )
    dist_group.add_argument(
        "--use-distributional",
        action="store_true",
        default=False,
        help="Enable distributional forecasting (predicts full distribution)",
    )
    dist_group.add_argument(
        "--distribution-type",
        type=str,
        default="quantile",
        choices=["quantile", "categorical", "mdn", "evidential"],
        help="Type of distribution to learn (default: quantile)",
    )
    dist_group.add_argument(
        "--quantiles",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95],
        help="Quantile levels for quantile regression (default: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])",
    )
    dist_group.add_argument(
        "--crossing-penalty-weight",
        type=float,
        default=1.0,
        help="Penalty weight for quantile crossing (0 = disabled, default: 1.0)",
    )

    # Training arguments
    train_group = parser.add_argument_group("training", "Training configuration")
    train_group.add_argument("--batch-size", type=int, default=32)
    train_group.add_argument("--epochs", type=int, default=100)
    train_group.add_argument("--learning-rate", type=float, default=0.001)
    train_group.add_argument("--optimizer", type=str, default="adam")
    train_group.add_argument("--loss", type=str, default="mse")
    train_group.add_argument("--patience", type=int, default=10)
    train_group.add_argument(
        "--reduce-lr-patience",
        type=int,
        default=5,
        help="Reduce LR after N epochs without improvement (default: 5)",
    )
    train_group.add_argument(
        "--reduce-lr-factor",
        type=float,
        default=0.5,
        help="Multiply LR by this factor on plateau (default: 0.5)",
    )
    train_group.add_argument(
        "--min-learning-rate",
        type=float,
        default=1e-6,
        help="Floor for LR reduction (default: 1e-6)",
    )
    train_group.add_argument(
        "--training-scheme",
        type=str,
        default="uniform",
        choices=["uniform", "per", "grad", "coteaching"],
    )

    # PER arguments
    per_group = parser.add_argument_group("per", "Prioritized Experience Replay")
    per_group.add_argument("--per-alpha", type=float)
    per_group.add_argument("--per-beta", type=float)
    per_group.add_argument("--per-epsilon", type=float, default=1e-7)
    per_group.add_argument("--per-refresh-rate", type=int)

    # GRAD arguments
    grad_group = parser.add_argument_group("grad", "Gradient-based sampling")
    grad_group.add_argument("--superbatch-size", type=int)
    grad_group.add_argument(
        "--grad-use-loss-based",
        action="store_true",
        default=True,
        help="Use fast loss-based sampling (default) instead of slow gradient-based",
    )
    grad_group.add_argument(
        "--grad-use-gradient-based",
        dest="grad_use_loss_based",
        action="store_false",
        help="Use slow gradient-based sampling instead of fast loss-based",
    )

    # Co-teaching arguments
    coteach_group = parser.add_argument_group("coteaching", "Co-teaching")
    coteach_group.add_argument("--tau", type=float)
    coteach_group.add_argument("--k-iter", type=int)

    # Monitoring arguments
    monitor_group = parser.add_argument_group("monitoring", "Prometheus monitoring")
    monitor_group.add_argument(
        "--enable-prometheus",
        action="store_true",
        default=True,
        help="Enable Prometheus metrics export for monitoring (default: enabled)",
    )
    monitor_group.add_argument(
        "--disable-prometheus",
        dest="enable_prometheus",
        action="store_false",
        help="Disable Prometheus metrics export",
    )
    monitor_group.add_argument(
        "--prometheus-port",
        type=int,
        default=8001,
        help="Port for Prometheus metrics endpoint (default: 8001)",
    )

    # Logging arguments
    log_group = parser.add_argument_group("logging", "Logging configuration")
    log_group.add_argument("--log-dir", type=Path, default=_PROJECT_ROOT / "logs")
    log_group.add_argument(
        "--checkpoint-dir", type=Path, default=_PROJECT_ROOT / "checkpoints"
    )
    log_group.add_argument("--result-dir", type=Path, default=_PROJECT_ROOT / "results")
    log_group.add_argument("--experiment-name", type=str)
    log_group.add_argument("--log-frequency", type=int, default=10)

    # Misc arguments
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Handle features argument
    if args.features is not None:
        if args.features == ["auto"] or args.features == "auto":
            features = None  # Will be detected from data
        else:
            features = args.features
    else:
        features = ["open", "high", "low", "close", "volume"]  # Default crypto features

    # Build Config from args
    config = Config(
        data=DataConfig(
            product=args.product,
            sequence_length=args.sequence_length,
            forecast_horizon=args.forecast_horizon,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            target_columns=args.target_columns,
            target_column=args.target_column,
            use_kfold=args.use_kfold,
            n_folds=args.n_folds,
            test_idx=args.test_idx,
            val_idx=args.val_idx,
            run_all_folds=args.run_all_folds,
            source_type=args.source_type,
            data_dir=args.data_dir,
            features=features,
            use_stratified_sampling=args.use_stratified_sampling,
            stratified_ratio=args.stratified_ratio,
            stratified_periods=args.stratified_periods,
            stratified_strategy=args.stratified_strategy,
        ),
        model=ModelConfig(
            model_type=args.model,
            hidden_units=args.hidden_units,
            lstm_units=args.lstm_units,
            dropout=args.dropout,
            activation=args.activation,
            use_distributional=args.use_distributional,
            distribution_type=args.distribution_type,
            quantiles=args.quantiles,
            crossing_penalty_weight=args.crossing_penalty_weight,
        ),
        training=TrainingConfig(
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            optimizer=args.optimizer,
            loss=args.loss,
            patience=args.patience,
            reduce_lr_patience=args.reduce_lr_patience,
            reduce_lr_factor=args.reduce_lr_factor,
            min_learning_rate=args.min_learning_rate,
            training_scheme=args.training_scheme,
            per_alpha=args.per_alpha,
            per_beta=args.per_beta,
            per_epsilon=args.per_epsilon,
            per_refresh_rate=args.per_refresh_rate,
            superbatch_size=args.superbatch_size,
            grad_use_loss_based=args.grad_use_loss_based,
            tau=args.tau,
            k_iter=args.k_iter,
            enable_prometheus=args.enable_prometheus,
            prometheus_port=args.prometheus_port,
        ),
        logging=LoggingConfig(
            log_dir=args.log_dir,
            checkpoint_dir=args.checkpoint_dir,
            result_dir=args.result_dir,
            log_frequency=args.log_frequency,
        ),
        experiment_name=args.experiment_name,
        seed=args.seed,
    )

    logger.info(f"Configuration loaded for experiment: {config.experiment_name}")
    return config
