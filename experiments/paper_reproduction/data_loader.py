"""Trajectory-aware data loader for the RSS boat paper reproduction.

The standard ``TimeSeriesDataPipeline`` flattens all trajectories into a
single continuous timeline before windowing, which (a) creates windows
that span trajectory boundaries — physically meaningless joins where
trajectory N's tail and trajectory N+1's head are stitched together —
and (b) splits train/val/test by row, leaking the same trajectory across
splits.

The paper treats each (125-timestep) trajectory as an independent
sample. This loader follows that convention:

    1. Read ``170217/final_data.h5`` → (n_trajectories, 125, 9)
    2. Keep features [3, 4, 6, 7] = (v_lin, v_rot, cmd_lin_x, cmd_ang_z)
    3. Split *trajectories* 70 / 15 / 15 (no leakage across the splits)
    4. Compute normalization stats from *train trajectories only*
    5. Build windows *within each trajectory* — a 12-step input cannot
       reach into a different trajectory.
    6. Return three ``tf.data.Dataset`` objects + the normalizer for any
       downstream denormalization needs.

Targets are the trajectory's first two channels (v_lin, v_rot) at
horizon offsets ``[1, 2, 3, 4, 5]``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)


_FEATURE_INDICES = (3, 4, 6, 7)
_FEATURE_NAMES = ("v_lin", "v_rot", "cmd_linear_x", "cmd_angular_z")
_TARGET_INDICES = (0, 1)
_TRAJECTORY_LENGTH = 125
_UNIT_SIZE = 9
_HDF5_KEYS = ("train_X", "data", "dataset")


@dataclass
class NormalizationStats:
    """Per-feature mean/std fit on the train split only."""

    mean: np.ndarray
    std: np.ndarray

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def _read_trajectories(h5_path: Path) -> np.ndarray:
    """Return raw trajectories as ``(n_traj, 125, 4)`` float32."""

    with h5py.File(h5_path, "r") as f:
        for key in _HDF5_KEYS:
            if key in f:
                raw = np.asarray(f[key])
                logger.info("HDF5: read key=%r shape=%s", key, raw.shape)
                break
        else:
            first = list(f.keys())[0]
            raw = np.asarray(f[first])
            logger.warning(
                "HDF5: falling back to first key=%r shape=%s", first, raw.shape
            )

    if raw.ndim != 2 or raw.shape[1] != _TRAJECTORY_LENGTH * _UNIT_SIZE:
        raise ValueError(
            f"Unexpected HDF5 shape {raw.shape}; expected (n_traj, "
            f"{_TRAJECTORY_LENGTH * _UNIT_SIZE})"
        )
    n_traj = raw.shape[0]
    reshaped = raw.reshape(n_traj, _TRAJECTORY_LENGTH, _UNIT_SIZE).astype(np.float32)
    extracted = reshaped[:, :, list(_FEATURE_INDICES)]
    logger.info(
        "Extracted %d trajectories x %d steps x %d features",
        n_traj,
        _TRAJECTORY_LENGTH,
        len(_FEATURE_INDICES),
    )
    return extracted


def _build_windows(
    trajectories: np.ndarray,
    *,
    sequence_length: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(X, y)`` windows that stay inside each trajectory.

    Args:
        trajectories: ``(n_traj, T, n_features)``.
        sequence_length: input window length.
        horizon: forecast horizon.

    Returns:
        X: ``(n_traj * n_windows_per_traj, sequence_length, n_features)``
        y: ``(n_traj * n_windows_per_traj, horizon, n_targets)``
    """
    n_traj, traj_len, _ = trajectories.shape
    n_windows = traj_len - sequence_length - horizon + 1
    if n_windows <= 0:
        raise ValueError(
            f"Trajectory length {traj_len} too short for sequence_length="
            f"{sequence_length} + horizon={horizon}"
        )

    X_chunks, y_chunks = [], []
    targets = trajectories[:, :, list(_TARGET_INDICES)]
    for start in range(n_windows):
        X_chunks.append(trajectories[:, start : start + sequence_length, :])
        y_chunks.append(
            targets[:, start + sequence_length : start + sequence_length + horizon, :]
        )

    X = np.concatenate(X_chunks, axis=0)
    y = np.concatenate(y_chunks, axis=0)
    logger.info(
        "Built windows: X=%s y=%s (per trajectory: %d)", X.shape, y.shape, n_windows
    )
    return X, y


def _make_dataset(
    X: np.ndarray, y: np.ndarray, *, batch_size: int, shuffle: bool
) -> tf.data.Dataset:
    with tf.device("/CPU:0"):
        ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(X), 100_000), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_paper_datasets(
    h5_path: Path,
    *,
    sequence_length: int = 12,
    horizon: int = 5,
    batch_size: int = 32,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    max_trajectories: int | None = None,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, NormalizationStats]:
    """Load, split-by-trajectory, normalize, window, and dataset-ify.

    Args:
        h5_path: path to ``final_data.h5``.
        sequence_length: input window length (paper: 12).
        horizon: forecast horizon (paper: 5).
        batch_size: batch size (paper: 32).
        train_ratio / val_ratio: split fractions (test gets the rest).
        max_trajectories: if set, cap the *total* number of trajectories
            used (selected after shuffling). Useful to keep run time
            close to the paper's compute budget — the full 110k
            trajectories yield ~12M training windows, vs ~320k samples
            seen in the paper's 10k iterations.
        seed: RNG seed for the trajectory shuffle.

    Returns:
        ``(train_ds, val_ds, test_ds, norm_stats)``.
    """
    rng = np.random.default_rng(seed)
    trajectories = _read_trajectories(h5_path)

    if max_trajectories is not None and max_trajectories < len(trajectories):
        idx = rng.choice(len(trajectories), size=max_trajectories, replace=False)
        trajectories = trajectories[idx]
        logger.info("Capped to %d trajectories (seed=%d)", max_trajectories, seed)

    perm = rng.permutation(len(trajectories))
    trajectories = trajectories[perm]

    n = len(trajectories)
    n_train = int(round(train_ratio * n))
    n_val = int(round(val_ratio * n))
    train_traj = trajectories[:n_train]
    val_traj = trajectories[n_train : n_train + n_val]
    test_traj = trajectories[n_train + n_val :]
    logger.info(
        "Split by trajectory: train=%d val=%d test=%d (total=%d)",
        len(train_traj),
        len(val_traj),
        len(test_traj),
        n,
    )

    # Normalize using train statistics only.
    train_flat = train_traj.reshape(-1, train_traj.shape[-1])
    mean = train_flat.mean(axis=0)
    std = train_flat.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)  # avoid div-by-zero on near-constant features
    norm = NormalizationStats(mean=mean.astype(np.float32), std=std.astype(np.float32))
    logger.info("Train normalization: mean=%s std=%s", mean, std)

    train_norm = norm.normalize(train_traj)
    val_norm = norm.normalize(val_traj)
    test_norm = norm.normalize(test_traj)

    X_tr, y_tr = _build_windows(
        train_norm, sequence_length=sequence_length, horizon=horizon
    )
    X_va, y_va = _build_windows(
        val_norm, sequence_length=sequence_length, horizon=horizon
    )
    X_te, y_te = _build_windows(
        test_norm, sequence_length=sequence_length, horizon=horizon
    )

    train_ds = _make_dataset(X_tr, y_tr, batch_size=batch_size, shuffle=True)
    val_ds = _make_dataset(X_va, y_va, batch_size=batch_size, shuffle=False)
    test_ds = _make_dataset(X_te, y_te, batch_size=batch_size, shuffle=False)
    return train_ds, val_ds, test_ds, norm


def feature_names() -> tuple[str, ...]:
    return _FEATURE_NAMES


def target_names() -> tuple[str, ...]:
    return tuple(_FEATURE_NAMES[i] for i in _TARGET_INDICES)
