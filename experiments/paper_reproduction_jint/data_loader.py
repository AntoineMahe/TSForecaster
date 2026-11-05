"""File-fold-aware data loader for the JINT Heron-USV reproduction.

Each ``simu_heron_walk_*.bag.h5`` file in ``boat_simu/`` stores a single
continuous trajectory under the ``train_X`` key as a 2D array of shape
``(n_samples, 6)`` with row layout ``[t | v_lin, v_lat, v_rot | cmd_lin,
cmd_ang]``. The timestamp ``t`` is dropped on read, so models see
``[state(3) | cmd(2)]`` and ``state_indices=(0, 1, 2)`` selects the three
velocities (the original toolbox ran with ``--timestamp_idx 0``).

Standard pipeline assumptions break here for two reasons that the v1
RSS-Kingfisher reproduction surfaced:

    * splitting by row across files would join trajectories from
      different days/sessions into the same window;
    * windowing across file boundaries is meaningless.

This loader therefore splits *by file* (matching the paper's 5-fold CV
that picks one bag for test, others for train+val), and builds sliding
windows *within* each file only. State and command channels are kept
side-by-side to match the original `tf_graph.GraphMLP` input layout.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)


_HDF5_KEYS = ("train_X", "data", "dataset")

# Column 0 of every boat_simu file is a timestamp (0.2 s step, 5 Hz).
TIMESTAMP_COLUMN = 0


@dataclass
class JINTNormalizationStats:
    mean: np.ndarray
    std: np.ndarray

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def _drop_timestamp(arr: np.ndarray, path: Path) -> np.ndarray:
    """Validate and remove the timestamp column ``TIMESTAMP_COLUMN``.

    Raises if the column is not strictly increasing, i.e. if a file does not
    follow the ``[t | state | cmd]`` layout (fail loudly rather than silently
    treating a timestamp as a state variable, the pre-fix bug).
    """
    t = arr[:, TIMESTAMP_COLUMN]
    if arr.shape[0] > 1 and not np.all(np.diff(t) > 0):
        raise ValueError(
            f"{path}: column {TIMESTAMP_COLUMN} is not a strictly increasing "
            "timestamp; unexpected file layout"
        )
    return np.delete(arr, TIMESTAMP_COLUMN, axis=1)


def _read_one_file(path: Path) -> np.ndarray:
    """Return one trajectory as ``(T, n_state + n_cmd)`` float32, timestamp removed.

    Files store ``[t, state..., cmd...]`` (the original toolbox ran with
    ``--timestamp_idx 0``); the timestamp is dropped here so that column 0 of
    the result is the first state variable.
    """
    with h5py.File(path, "r") as f:
        for key in _HDF5_KEYS:
            if key in f:
                arr = np.asarray(f[key], dtype=np.float32)
                break
        else:
            first = list(f.keys())[0]
            logger.warning("hdf5: %s falling back to first key=%r", path.name, first)
            arr = np.asarray(f[first], dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected 2D array, got shape {arr.shape}")
    return _drop_timestamp(arr, path)


def discover_files(data_dir: Path, pattern: str = "*.bag.h5") -> list[Path]:
    """Return a sorted list of trajectory files (deterministic order)."""
    files = sorted(data_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} in {data_dir}")
    return files


def kfold_split_files(
    files: list[Path], *, n_folds: int, test_idx: int, val_idx: int
) -> tuple[list[Path], list[Path], list[Path]]:
    """Split file list into train / val / test by file index.

    Matches the paper's CV scheme: one fold for test, one for val, rest
    for train. ``test_idx`` and ``val_idx`` must be 1..n_folds and
    different from each other.
    """
    if not (1 <= test_idx <= n_folds) or not (1 <= val_idx <= n_folds):
        raise ValueError(f"test_idx and val_idx must be in [1, {n_folds}]")
    if test_idx == val_idx:
        raise ValueError("test_idx must differ from val_idx")
    folds: list[list[Path]] = [[] for _ in range(n_folds)]
    for i, p in enumerate(files):
        folds[i % n_folds].append(p)
    test_files = folds[test_idx - 1]
    val_files = folds[val_idx - 1]
    train_files = [
        p
        for k, group in enumerate(folds, start=1)
        if k not in (test_idx, val_idx)
        for p in group
    ]
    return train_files, val_files, test_files


def _build_windows_one(
    arr: np.ndarray,
    *,
    sequence_length: int,
    horizon: int,
    state_indices: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window one continuous trajectory.

    Returns ``(X, y)`` where ``X`` is ``(N, sequence_length, n_features)``
    and ``y`` is ``(N, horizon, len(state_indices))``.
    """
    T, F = arr.shape
    N = T - sequence_length - horizon + 1
    if N <= 0:
        return (
            np.empty((0, sequence_length, F), dtype=np.float32),
            np.empty((0, horizon, len(state_indices)), dtype=np.float32),
        )

    state = arr[:, list(state_indices)]
    X = np.stack([arr[i : i + sequence_length] for i in range(N)], axis=0)
    y = np.stack(
        [state[i + sequence_length : i + sequence_length + horizon] for i in range(N)],
        axis=0,
    )
    return X.astype(np.float32, copy=False), y.astype(np.float32, copy=False)


def _windows_for_files(
    files: list[Path],
    *,
    sequence_length: int,
    horizon: int,
    state_indices: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build per-file windows then concatenate. Returns (X, y, n_total_steps)."""
    Xs, ys = [], []
    n_steps = 0
    for p in files:
        arr = _read_one_file(p)
        n_steps += arr.shape[0]
        Xi, yi = _build_windows_one(
            arr,
            sequence_length=sequence_length,
            horizon=horizon,
            state_indices=state_indices,
        )
        if Xi.shape[0] > 0:
            Xs.append(Xi)
            ys.append(yi)
    if not Xs:
        raise RuntimeError("All files were too short to produce a single window")
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    return X, y, n_steps


def _make_dataset(
    X: np.ndarray, y: np.ndarray, *, batch_size: int, shuffle: bool
) -> tf.data.Dataset:
    with tf.device("/CPU:0"):
        ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(X), 100_000), reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_jint_datasets(
    data_dir: Path,
    *,
    sequence_length: int = 6,
    horizon: int = 5,
    batch_size: int = 16,
    n_folds: int = 5,
    test_idx: int = 1,
    val_idx: int = 2,
    state_indices: tuple[int, ...] = (0, 1, 2),
    file_glob: str = "*.bag.h5",
    max_train_windows: int | None = None,
    seed: int = 42,
) -> tuple[
    tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, JINTNormalizationStats, dict
]:
    """Load Heron USV bag files, fold-split, normalize, window, datasetify.

    Args:
        data_dir: directory containing the per-trajectory ``.bag.h5`` files.
        sequence_length: input window length (paper: 6).
        horizon: forecast horizon (1 for single-step, 5 for multi-step).
        batch_size: paper default 16.
        n_folds: K for K-fold CV (paper: 5).
        test_idx, val_idx: which fold is test / val (1-indexed).
        state_indices: which columns (after the timestamp is dropped) are
            the predicted state. Default ``(0, 1, 2)`` = v_lin, v_lat, v_rot.
        file_glob: glob to use under ``data_dir``.

    Returns:
        ``(train_ds, val_ds, test_ds, norm_stats, info)`` where ``info`` is
        a dict with file counts and shape diagnostics.
    """
    files = discover_files(data_dir, pattern=file_glob)
    train_f, val_f, test_f = kfold_split_files(
        files, n_folds=n_folds, test_idx=test_idx, val_idx=val_idx
    )
    logger.info(
        "Files: total=%d  train=%d  val=%d  test=%d  (fold test=%d val=%d / %d)",
        len(files),
        len(train_f),
        len(val_f),
        len(test_f),
        test_idx,
        val_idx,
        n_folds,
    )

    X_tr, y_tr, n_tr = _windows_for_files(
        train_f,
        sequence_length=sequence_length,
        horizon=horizon,
        state_indices=state_indices,
    )
    if max_train_windows is not None and X_tr.shape[0] > max_train_windows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X_tr.shape[0], size=max_train_windows, replace=False)
        X_tr = X_tr[idx]
        y_tr = y_tr[idx]
        logger.info(
            "Capped train windows to %d (random subsample, seed=%d)",
            max_train_windows,
            seed,
        )
    X_va, y_va, n_va = _windows_for_files(
        val_f,
        sequence_length=sequence_length,
        horizon=horizon,
        state_indices=state_indices,
    )
    X_te, y_te, n_te = _windows_for_files(
        test_f,
        sequence_length=sequence_length,
        horizon=horizon,
        state_indices=state_indices,
    )

    # Per-feature normalization on training data only. Compute on the
    # flat (steps, features) view so X and y use the same stats.
    flat_tr = X_tr.reshape(-1, X_tr.shape[-1])
    mean = flat_tr.mean(axis=0)
    std = flat_tr.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    norm = JINTNormalizationStats(
        mean=mean.astype(np.float32), std=std.astype(np.float32)
    )

    def _norm_X(X):
        return (X - norm.mean) / norm.std

    def _norm_y(y):
        return (y - norm.mean[list(state_indices)]) / norm.std[list(state_indices)]

    X_tr, y_tr = _norm_X(X_tr), _norm_y(y_tr)
    X_va, y_va = _norm_X(X_va), _norm_y(y_va)
    X_te, y_te = _norm_X(X_te), _norm_y(y_te)

    info = {
        "n_files": {"train": len(train_f), "val": len(val_f), "test": len(test_f)},
        "n_steps": {"train": int(n_tr), "val": int(n_va), "test": int(n_te)},
        "n_windows": {
            "train": int(X_tr.shape[0]),
            "val": int(X_va.shape[0]),
            "test": int(X_te.shape[0]),
        },
        "n_features": int(X_tr.shape[-1]),
        "n_targets": int(y_tr.shape[-1]),
        "fold": {"test_idx": test_idx, "val_idx": val_idx, "n_folds": n_folds},
    }
    logger.info("JINT loader info: %s", info)

    train_ds = _make_dataset(X_tr, y_tr, batch_size=batch_size, shuffle=True)
    val_ds = _make_dataset(X_va, y_va, batch_size=batch_size, shuffle=False)
    test_ds = _make_dataset(X_te, y_te, batch_size=batch_size, shuffle=False)
    return train_ds, val_ds, test_ds, norm, info
