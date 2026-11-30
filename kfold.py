#!/usr/bin/env python3
"""
K-Fold Cross-Validation utilities for time-series forecasting.

Based on Deep-Model-Identification-Toolbox implementation with TensorFlow 2.x migration.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class FoldIndices:
    """Holds train/val/test indices for a single fold."""

    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int
    fold_number: int


class KFoldSplitter:
    """
    K-Fold Cross-Validation splitter for time-series data.

    Implements the two-stage splitting strategy from Deep-Model-Identification-Toolbox:
    1. Split entire dataset into k folds
    2. Select test fold at index test_idx
    3. Re-split remaining (k-1) folds and select validation fold at val_idx
    4. Remaining folds become training set

    This approach maintains chronological ordering within each fold, which is
    critical for time-series data where temporal continuity matters.
    """

    def __init__(self, n_folds: int = 5, test_idx: int = 4, val_idx: int = 3):
        """
        Initialize K-Fold splitter.

        Args:
            n_folds: Number of folds (default: 5)
            test_idx: Index of test fold (0 to n_folds-1)
            val_idx: Index of validation fold after test removal (0 to n_folds-2)
        """
        if n_folds < 3:
            raise ValueError(f"n_folds must be >= 3, got {n_folds}")

        if not (0 <= test_idx < n_folds):
            raise ValueError(f"test_idx must be in [0, {n_folds - 1}], got {test_idx}")

        if not (0 <= val_idx < n_folds - 1):
            raise ValueError(f"val_idx must be in [0, {n_folds - 2}], got {val_idx}")

        self.n_folds = n_folds
        self.test_idx = test_idx
        self.val_idx = val_idx

        logger.info(
            f"Initialized {n_folds}-fold CV with test_idx={test_idx}, val_idx={val_idx}"
        )

    def split_array(
        self,
        data: np.ndarray,
        train_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Split numpy array into train/val/test using k-fold strategy.

        Args:
            data: Input array (samples, ...) - any shape with samples in first dimension
            train_transform: Optional callable to transform training data only.
                Applied AFTER splitting, leaving val/test untouched.

        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        n_samples = data.shape[0]

        # Truncate to ensure even division
        truncated_length = self.n_folds * (n_samples // self.n_folds)
        if truncated_length < n_samples:
            logger.warning(
                f"Truncating {n_samples} samples to {truncated_length} "
                f"for even {self.n_folds}-fold split"
            )
            data = data[:truncated_length]

        # Stage 1: Split into k folds
        folds = np.array_split(data, self.n_folds)

        # Select test fold
        test_data = folds[self.test_idx]

        # Stage 2: Re-split remaining folds
        remaining_folds = [folds[i] for i in range(self.n_folds) if i != self.test_idx]
        remaining_data = np.concatenate(remaining_folds, axis=0)

        # Ensure even division for re-split
        remaining_length = len(remaining_data)
        n_remaining_folds = self.n_folds - 1
        truncated_remaining = n_remaining_folds * (
            remaining_length // n_remaining_folds
        )

        if truncated_remaining < remaining_length:
            remaining_data = remaining_data[:truncated_remaining]

        # Re-split into (k-1) folds
        remaining_folds = np.array_split(remaining_data, n_remaining_folds)

        # Select validation fold
        val_data = remaining_folds[self.val_idx]

        # Remaining folds are training
        train_folds = [
            remaining_folds[i] for i in range(n_remaining_folds) if i != self.val_idx
        ]
        train_data = np.concatenate(train_folds, axis=0)

        logger.info(
            f"Split {n_samples} samples -> "
            f"train={len(train_data)}, val={len(val_data)}, test={len(test_data)}"
        )

        # Apply optional transform to training data only
        if train_transform is not None:
            original_train_len = len(train_data)
            train_data = train_transform(train_data)
            logger.info(
                f"Applied train_transform: {original_train_len} -> {len(train_data)} "
                "samples"
            )

        return train_data, val_data, test_data

    def split_dataframe(
        self,
        df: pd.DataFrame,
        train_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split pandas DataFrame into train/val/test using k-fold strategy.

        Args:
            df: Input DataFrame (rows are samples)
            train_transform: Optional callable to transform training data only.
                Applied AFTER splitting, leaving val/test untouched.
                Useful for stratified sampling that's compatible with k-fold.

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        n_samples = len(df)

        # Truncate to ensure even division
        truncated_length = self.n_folds * (n_samples // self.n_folds)
        if truncated_length < n_samples:
            logger.warning(
                f"Truncating {n_samples} samples to {truncated_length} "
                f"for even {self.n_folds}-fold split"
            )
            df = df.iloc[:truncated_length]

        # Calculate fold size
        fold_size = truncated_length // self.n_folds

        # Stage 1: Define fold boundaries
        fold_starts = [i * fold_size for i in range(self.n_folds)]
        fold_ends = [(i + 1) * fold_size for i in range(self.n_folds)]

        # Select test fold
        test_start = fold_starts[self.test_idx]
        test_end = fold_ends[self.test_idx]
        test_df = df.iloc[test_start:test_end].copy()

        # Stage 2: Get remaining data (exclude test fold)
        if self.test_idx == 0:
            remaining_df = df.iloc[test_end:].copy()
        elif self.test_idx == self.n_folds - 1:
            remaining_df = df.iloc[:test_start].copy()
        else:
            remaining_df = pd.concat([df.iloc[:test_start], df.iloc[test_end:]]).copy()

        # Re-split remaining data into (k-1) folds
        n_remaining = len(remaining_df)
        n_remaining_folds = self.n_folds - 1
        remaining_fold_size = n_remaining // n_remaining_folds

        # Calculate validation fold boundaries in remaining data
        val_start_in_remaining = self.val_idx * remaining_fold_size
        val_end_in_remaining = (self.val_idx + 1) * remaining_fold_size

        val_df = remaining_df.iloc[val_start_in_remaining:val_end_in_remaining].copy()

        # Training data is remaining after validation removal
        if self.val_idx == 0:
            train_df = remaining_df.iloc[val_end_in_remaining:].copy()
        elif self.val_idx == n_remaining_folds - 1:
            train_df = remaining_df.iloc[:val_start_in_remaining].copy()
        else:
            train_df = pd.concat(
                [
                    remaining_df.iloc[:val_start_in_remaining],
                    remaining_df.iloc[val_end_in_remaining:],
                ]
            ).copy()

        logger.info(
            f"Split {n_samples} samples -> "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

        # Apply optional transform to training data only
        if train_transform is not None:
            original_train_len = len(train_df)
            train_df = train_transform(train_df)
            logger.info(
                f"Applied train_transform: {original_train_len} -> {len(train_df)} "
                "samples"
            )

        return train_df, val_df, test_df

    def get_all_fold_combinations(self) -> list[tuple[int, int]]:
        """
        Get all valid (test_idx, val_idx) combinations for exhaustive k-fold CV.

        For k-fold cross-validation, we iterate through all k choices of test fold,
        and for each, iterate through all (k-1) choices of validation fold.

        Returns:
            List of (test_idx, val_idx) tuples
        """
        combinations = []
        for test_idx in range(self.n_folds):
            for val_idx in range(self.n_folds - 1):
                combinations.append((test_idx, val_idx))

        logger.info(
            f"Generated {len(combinations)} fold combinations "
            f"for {self.n_folds}-fold CV"
        )

        return combinations


class KFoldResults:
    """
    Aggregates results across multiple k-fold cross-validation runs.
    """

    def __init__(self, n_folds: int):
        """
        Initialize results aggregator.

        Args:
            n_folds: Number of folds
        """
        self.n_folds = n_folds
        self.fold_results = []
        self.logger = logging.getLogger(self.__class__.__name__)

    def add_fold_result(
        self,
        fold_number: int,
        test_loss: float,
        test_mae: float,
        val_loss: float,
        val_mae: float,
        test_idx: int,
        val_idx: int,
        additional_metrics: dict | None = None,
    ):
        """
        Add results from a single fold.

        Args:
            fold_number: Fold number (0-indexed)
            test_loss: Test set loss
            test_mae: Test set MAE
            val_loss: Validation set loss
            val_mae: Validation set MAE
            test_idx: Test fold index used
            val_idx: Validation fold index used
            additional_metrics: Optional dict of additional metrics
        """
        result = {
            "fold_number": fold_number,
            "test_idx": test_idx,
            "val_idx": val_idx,
            "test_loss": test_loss,
            "test_mae": test_mae,
            "val_loss": val_loss,
            "val_mae": val_mae,
        }

        if additional_metrics:
            result.update(additional_metrics)

        self.fold_results.append(result)

        self.logger.info(
            f"Fold {fold_number} (test={test_idx}, val={val_idx}): "
            f"test_loss={test_loss:.6f}, test_mae={test_mae:.6f}"
        )

    def get_summary_statistics(self) -> dict:
        """
        Compute summary statistics across all folds.

        Returns:
            Dictionary with mean and std of metrics
        """
        if not self.fold_results:
            raise ValueError("No fold results available")

        test_losses = [r["test_loss"] for r in self.fold_results]
        test_maes = [r["test_mae"] for r in self.fold_results]
        val_losses = [r["val_loss"] for r in self.fold_results]
        val_maes = [r["val_mae"] for r in self.fold_results]

        summary = {
            "n_folds": len(self.fold_results),
            "test_loss_mean": np.mean(test_losses),
            "test_loss_std": np.std(test_losses),
            "test_mae_mean": np.mean(test_maes),
            "test_mae_std": np.std(test_maes),
            "val_loss_mean": np.mean(val_losses),
            "val_loss_std": np.std(val_losses),
            "val_mae_mean": np.mean(val_maes),
            "val_mae_std": np.std(val_maes),
        }

        self.logger.info("=" * 70)
        self.logger.info(f"K-Fold CV Summary ({summary['n_folds']} folds)")
        self.logger.info("=" * 70)
        self.logger.info(
            f"Test Loss:  {summary['test_loss_mean']:.6f} ± "
            f"{summary['test_loss_std']:.6f}"
        )
        self.logger.info(
            f"Test MAE:   {summary['test_mae_mean']:.6f} ± "
            f"{summary['test_mae_std']:.6f}"
        )
        self.logger.info(
            f"Val Loss:   {summary['val_loss_mean']:.6f} ± "
            f"{summary['val_loss_std']:.6f}"
        )
        self.logger.info(
            f"Val MAE:    {summary['val_mae_mean']:.6f} ± {summary['val_mae_std']:.6f}"
        )
        self.logger.info("=" * 70)

        return summary

    def save_results(self, filepath: str):
        """
        Save detailed fold results to file.

        Args:
            filepath: Path to save results (JSON format)
        """
        import json

        output = {
            "summary": self.get_summary_statistics(),
            "fold_results": self.fold_results,
        }

        with open(filepath, "w") as f:
            json.dump(output, f, indent=2)

        self.logger.info(f"Saved k-fold results to {filepath}")

    def get_best_fold(self, metric: str = "test_loss") -> dict:
        """
        Get the fold with the best (lowest) metric.

        Args:
            metric: Metric to use for selection (default: 'test_loss')

        Returns:
            Dictionary of best fold's results
        """
        if not self.fold_results:
            raise ValueError("No fold results available")

        best_fold = min(self.fold_results, key=lambda x: x[metric])

        self.logger.info(
            f"Best fold (by {metric}): Fold {best_fold['fold_number']} "
            f"with {metric}={best_fold[metric]:.6f}"
        )

        return best_fold
