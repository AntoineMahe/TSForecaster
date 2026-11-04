#!/usr/bin/env python3
"""
Experiment tracking and management using SQLite.

Provides persistent storage for experiment metadata, metrics, and results.
Enables experiment resumption, comparison, and result aggregation.
"""

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ExperimentStatus(Enum):
    """Experiment status enum."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


@dataclass
class Experiment:
    """Experiment metadata."""

    id: int | None = None
    name: str = ""
    model_type: str = ""
    training_scheme: str = "uniform"
    config_json: str = "{}"
    status: str = ExperimentStatus.PENDING.value
    start_time: str | None = None
    end_time: str | None = None
    current_epoch: int = 0
    total_epochs: int = 0
    best_val_loss: float | None = None
    best_val_mae: float | None = None
    checkpoint_path: str | None = None
    git_commit: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Experiment":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class ExperimentMetric:
    """Per-epoch metrics for an experiment."""

    id: int | None = None
    experiment_id: int = 0
    epoch: int = 0
    train_loss: float | None = None
    train_mae: float | None = None
    val_loss: float | None = None
    val_mae: float | None = None
    learning_rate: float | None = None
    duration_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class ExperimentManager:
    """
    Manager for experiment tracking using SQLite database.

    Provides:
    - Experiment creation and tracking
    - Status updates (pending, running, completed, failed, interrupted)
    - Metric logging per epoch
    - Experiment comparison and reporting
    - Automatic resume support

    Usage:
        manager = ExperimentManager()

        # Create experiment
        exp_id = manager.create_experiment(
            name="LSTM_btc_run0",
            model_type="LSTM",
            config=config
        )

        # Update during training
        manager.update_status(exp_id, ExperimentStatus.RUNNING)
        manager.log_epoch_metrics(exp_id, epoch=1, train_loss=0.05, val_loss=0.06)

        # Mark completed
        manager.update_status(exp_id, ExperimentStatus.COMPLETED)
    """

    def __init__(self, db_path: str = "experiments.db"):
        """
        Initialize experiment manager.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_database()
        logger.info(f"ExperimentManager initialized with database: {self.db_path}")

    def _init_database(self):
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Experiments table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    model_type TEXT NOT NULL,
                    training_scheme TEXT DEFAULT 'uniform',
                    config_json TEXT,
                    status TEXT DEFAULT 'pending',
                    start_time TIMESTAMP,
                    end_time TIMESTAMP,
                    current_epoch INTEGER DEFAULT 0,
                    total_epochs INTEGER DEFAULT 0,
                    best_val_loss REAL,
                    best_val_mae REAL,
                    checkpoint_path TEXT,
                    git_commit TEXT,
                    notes TEXT
                )
            """)

            # Experiment metrics table (per-epoch)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS experiment_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    epoch INTEGER NOT NULL,
                    train_loss REAL,
                    train_mae REAL,
                    val_loss REAL,
                    val_mae REAL,
                    learning_rate REAL,
                    duration_seconds REAL,
                    FOREIGN KEY(experiment_id) REFERENCES experiments(id),
                    UNIQUE(experiment_id, epoch)
                )
            """)

            # Experiment trajectories table (for multi-step evaluation)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS experiment_trajectories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    trajectory_idx INTEGER NOT NULL,
                    trajectory_rmse REAL,
                    trajectory_mae REAL,
                    timestep_errors TEXT,
                    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
                )
            """)

            # Create indices for faster queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_experiments_status
                ON experiments(status)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_experiments_model_type
                ON experiments(model_type)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_metrics_experiment
                ON experiment_metrics(experiment_id)
            """)

            conn.commit()

    def create_experiment(
        self,
        name: str,
        model_type: str,
        config: Any,
        training_scheme: str = "uniform",
        total_epochs: int = 100,
        git_commit: str | None = None,
        notes: str | None = None,
    ) -> int:
        """
        Create a new experiment.

        Args:
            name: Unique experiment name
            model_type: Model architecture (MLP, LSTM, etc.)
            config: Configuration object (will be serialized to JSON)
            training_scheme: Training scheme (uniform, per, grad, etc.)
            total_epochs: Total number of epochs to train
            git_commit: Git commit hash
            notes: Optional notes

        Returns:
            Experiment ID

        Raises:
            ValueError: If experiment with same name already exists
        """
        # Serialize config to JSON
        if hasattr(config, "to_dict"):
            config_json = json.dumps(config.to_dict())
        elif hasattr(config, "__dict__"):
            config_json = json.dumps(config.__dict__, default=str)
        else:
            config_json = json.dumps(config, default=str)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            try:
                cursor.execute(
                    """
                    INSERT INTO experiments (
                        name, model_type, training_scheme, config_json,
                        status, total_epochs, git_commit, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        name,
                        model_type,
                        training_scheme,
                        config_json,
                        ExperimentStatus.PENDING.value,
                        total_epochs,
                        git_commit,
                        notes,
                    ),
                )
                conn.commit()
                exp_id = cursor.lastrowid
                logger.info(f"Created experiment: {name} (ID: {exp_id})")
                return exp_id

            except sqlite3.IntegrityError as err:
                raise ValueError(
                    f"Experiment with name '{name}' already exists"
                ) from err

    def get_experiment(
        self, name: str | None = None, exp_id: int | None = None
    ) -> Experiment | None:
        """
        Get experiment by name or ID.

        Args:
            name: Experiment name
            exp_id: Experiment ID

        Returns:
            Experiment object or None if not found
        """
        if name is None and exp_id is None:
            raise ValueError("Either name or exp_id must be provided")

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            if name:
                cursor.execute("SELECT * FROM experiments WHERE name = ?", (name,))
            else:
                cursor.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,))

            row = cursor.fetchone()
            if row:
                return Experiment(**dict(row))
            return None

    def list_experiments(
        self,
        status: str | None = None,
        model_type: str | None = None,
        limit: int | None = None,
    ) -> list[Experiment]:
        """
        List experiments with optional filtering.

        Args:
            status: Filter by status (running, completed, etc.)
            model_type: Filter by model type
            limit: Maximum number of results

        Returns:
            List of Experiment objects
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            query = "SELECT * FROM experiments WHERE 1=1"
            params = []

            if status:
                query += " AND status = ?"
                params.append(status)

            if model_type:
                query += " AND model_type = ?"
                params.append(model_type)

            query += " ORDER BY id DESC"

            if limit:
                query += " LIMIT ?"
                params.append(limit)

            cursor.execute(query, params)
            rows = cursor.fetchall()

            return [Experiment(**dict(row)) for row in rows]

    def update_status(
        self,
        exp_id: int,
        status: ExperimentStatus,
        current_epoch: int | None = None,
        best_val_loss: float | None = None,
        best_val_mae: float | None = None,
        checkpoint_path: str | None = None,
    ):
        """
        Update experiment status.

        Args:
            exp_id: Experiment ID
            status: New status
            current_epoch: Current epoch number
            best_val_loss: Best validation loss so far
            best_val_mae: Best validation MAE so far
            checkpoint_path: Path to checkpoint
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Build update query dynamically
            updates = ["status = ?"]
            params = [status.value]

            if status == ExperimentStatus.RUNNING:
                updates.append("start_time = ?")
                params.append(datetime.now().isoformat())

            if status in [
                ExperimentStatus.COMPLETED,
                ExperimentStatus.FAILED,
                ExperimentStatus.INTERRUPTED,
            ]:
                updates.append("end_time = ?")
                params.append(datetime.now().isoformat())

            if current_epoch is not None:
                updates.append("current_epoch = ?")
                params.append(current_epoch)

            if best_val_loss is not None:
                updates.append("best_val_loss = ?")
                params.append(best_val_loss)

            if best_val_mae is not None:
                updates.append("best_val_mae = ?")
                params.append(best_val_mae)

            if checkpoint_path is not None:
                updates.append("checkpoint_path = ?")
                params.append(str(checkpoint_path))

            params.append(exp_id)

            query = f"UPDATE experiments SET {', '.join(updates)} WHERE id = ?"
            cursor.execute(query, params)
            conn.commit()

            logger.info(f"Updated experiment {exp_id} status to {status.value}")

    def log_epoch_metrics(
        self,
        exp_id: int,
        epoch: int,
        train_loss: float | None = None,
        train_mae: float | None = None,
        val_loss: float | None = None,
        val_mae: float | None = None,
        learning_rate: float | None = None,
        duration_seconds: float | None = None,
    ):
        """
        Log metrics for an epoch.

        Args:
            exp_id: Experiment ID
            epoch: Epoch number
            train_loss: Training loss
            train_mae: Training MAE
            val_loss: Validation loss
            val_mae: Validation MAE
            learning_rate: Learning rate used
            duration_seconds: Time taken for epoch
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            cursor.execute(
                """
                INSERT OR REPLACE INTO experiment_metrics (
                    experiment_id, epoch, train_loss, train_mae,
                    val_loss, val_mae, learning_rate, duration_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    exp_id,
                    epoch,
                    train_loss,
                    train_mae,
                    val_loss,
                    val_mae,
                    learning_rate,
                    duration_seconds,
                ),
            )

            conn.commit()

    def get_experiment_metrics(self, exp_id: int) -> list[ExperimentMetric]:
        """
        Get all metrics for an experiment.

        Args:
            exp_id: Experiment ID

        Returns:
            List of ExperimentMetric objects
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute(
                """
                SELECT * FROM experiment_metrics
                WHERE experiment_id = ?
                ORDER BY epoch
            """,
                (exp_id,),
            )

            rows = cursor.fetchall()
            return [ExperimentMetric(**dict(row)) for row in rows]

    def mark_completed(self, exp_id: int):
        """Mark experiment as completed."""
        self.update_status(exp_id, ExperimentStatus.COMPLETED)

    def mark_failed(self, exp_id: int, error_message: str):
        """Mark experiment as failed with error message."""
        self.update_status(exp_id, ExperimentStatus.FAILED)

        # Store error in notes
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE experiments SET notes = ? WHERE id = ?",
                (f"Error: {error_message}", exp_id),
            )
            conn.commit()

    def mark_interrupted(self, exp_id: int):
        """Mark experiment as interrupted."""
        self.update_status(exp_id, ExperimentStatus.INTERRUPTED)

    def delete_experiment(self, exp_id: int):
        """
        Delete experiment and all associated data.

        Args:
            exp_id: Experiment ID
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Delete metrics
            cursor.execute(
                "DELETE FROM experiment_metrics WHERE experiment_id = ?", (exp_id,)
            )

            # Delete trajectories
            cursor.execute(
                "DELETE FROM experiment_trajectories WHERE experiment_id = ?", (exp_id,)
            )

            # Delete experiment
            cursor.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))

            conn.commit()
            logger.info(f"Deleted experiment {exp_id}")

    def get_summary(self) -> dict[str, Any]:
        """
        Get summary statistics for all experiments.

        Returns:
            Dictionary with summary statistics
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Total experiments
            cursor.execute("SELECT COUNT(*) FROM experiments")
            total = cursor.fetchone()[0]

            # By status
            cursor.execute("""
                SELECT status, COUNT(*)
                FROM experiments
                GROUP BY status
            """)
            by_status = dict(cursor.fetchall())

            # By model type
            cursor.execute("""
                SELECT model_type, COUNT(*)
                FROM experiments
                GROUP BY model_type
            """)
            by_model = dict(cursor.fetchall())

            # Best experiments
            cursor.execute("""
                SELECT name, model_type, best_val_loss
                FROM experiments
                WHERE best_val_loss IS NOT NULL
                ORDER BY best_val_loss ASC
                LIMIT 5
            """)
            best_experiments = [
                {"name": row[0], "model": row[1], "loss": row[2]}
                for row in cursor.fetchall()
            ]

            return {
                "total_experiments": total,
                "by_status": by_status,
                "by_model_type": by_model,
                "best_experiments": best_experiments,
            }
