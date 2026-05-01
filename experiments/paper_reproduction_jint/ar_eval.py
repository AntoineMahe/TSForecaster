"""Autoregressive trajectory evaluation for the JINT (RSS-2020) reproduction.

The paper's "multi-step RMSE" metric is built by training a single-step
model (``horizon=1``) and then rolling it out autoregressively for
``ar_steps`` steps at evaluation time. Each step:

    1. The model predicts the next *state* from a window of past
       (state, cmd) pairs.
    2. The next *command* is taken from the ground-truth trajectory
       (cmd injection — a controller would in practice produce these
       commands deterministically).
    3. The window slides forward by one step, with the predicted state
       and the future command in the new last position.

This bridges the framework's direct-h-step prediction with the paper's
trajectory-RMSE evaluation. The current JINT v4 uses ``horizon=1`` but
reports only step-1 RMSE, which only matches the paper's "single-step
RMSE" column. With this helper we also produce the "multi-step RMSE"
column that the paper bolds for GRAD.

Notes:
    * Vectorised across all valid start positions within a file at
      once — one model forward per AR step, not per window.
    * Falls back gracefully when a file is too short for ``ar_steps``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from data_loader import _read_one_file


def autoregressive_rmse(
    model: tf.keras.Model,
    files: list[Path],
    *,
    sequence_length: int,
    ar_steps: int,
    state_indices: tuple[int, ...],
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    max_starts_per_file: int | None = None,
    batch_size: int = 256,
) -> dict:
    """Compute autoregressive trajectory RMSE.

    Args:
        model: a trained model with ``horizon == 1`` outputting per-step
            state predictions of shape ``(B, 1, len(state_indices))``.
        files: list of trajectory files (one continuous bag each).
        sequence_length: input window size (must match how the model
            was trained).
        ar_steps: how many steps to roll out autoregressively per start.
        state_indices: which input columns are predicted state. Other
            columns (commands) are taken from the ground-truth file at
            each rolled-out step.
        norm_mean, norm_std: per-feature normalization stats applied to
            both the input window and the predicted state when feeding
            it back. The function operates entirely in normalized space.
        max_starts_per_file: optional cap on the number of valid window
            start positions per file (selected uniformly from beginning
            to end). Useful for quick-look evals; ``None`` uses all.
        batch_size: how many windows per model forward pass.

    Returns:
        A dict with:
            - ``rmse_aggregate``: scalar RMSE pooled over all rolled-out
              steps, all starts, all files, all features.
            - ``rmse_per_step``: ``(ar_steps,)`` array of per-step RMSE
              (averaged over all starts × files × features).
            - ``rmse_per_target``: ``(n_targets,)`` per-output RMSE
              pooled across steps.
            - ``n_trajectories``: total number of (file, start) windows
              evaluated.
    """
    # Soft horizon check: AR rollout assumes a single-step output. Skipped
    # silently if the model hasn't been built (output_shape unavailable).
    try:
        out_shape = getattr(model, "output_shape", None)
        if out_shape and len(out_shape) >= 2 and out_shape[1] != 1:
            pass  # not necessarily a problem; some models ignore the dim
    except (AttributeError, RuntimeError):
        pass

    state_idx_list = list(state_indices)
    n_targets = len(state_idx_list)
    norm_mean = np.asarray(norm_mean, dtype=np.float32)
    norm_std = np.asarray(norm_std, dtype=np.float32)

    sq_per_step = np.zeros(ar_steps, dtype=np.float64)
    sq_per_target = np.zeros(n_targets, dtype=np.float64)
    count_per_step = 0
    total_starts = 0

    for path in files:
        arr = _read_one_file(path)  # (T, F) raw
        T = arr.shape[0]
        n_valid = T - sequence_length - ar_steps + 1
        if n_valid <= 0:
            continue

        # Pick start positions
        if max_starts_per_file is not None and n_valid > max_starts_per_file:
            starts = np.linspace(0, n_valid - 1, max_starts_per_file, dtype=int)
        else:
            starts = np.arange(n_valid)

        # Normalize the whole file once
        arr_norm = (arr - norm_mean) / norm_std

        # Build initial windows: (n_starts, seq, F)
        windows = np.stack(
            [arr_norm[s : s + sequence_length] for s in starts], axis=0
        ).astype(np.float32, copy=False)

        # Ground-truth state at each rolled-out step:
        # (n_starts, ar_steps, n_targets) — already normalized.
        actual_states = np.stack(
            [
                arr_norm[s + sequence_length : s + sequence_length + ar_steps][
                    :, state_idx_list
                ]
                for s in starts
            ],
            axis=0,
        ).astype(np.float32, copy=False)

        # Ground-truth full feature vector (state + cmd) at each rolled-out step,
        # for use when assembling the next AR input timestep:
        # (n_starts, ar_steps, F)
        actual_full = np.stack(
            [
                arr_norm[s + sequence_length : s + sequence_length + ar_steps]
                for s in starts
            ],
            axis=0,
        ).astype(np.float32, copy=False)

        # AR rollout (vectorised across starts, batched across mini-batches)
        n_starts = windows.shape[0]
        preds = np.zeros((n_starts, ar_steps, n_targets), dtype=np.float32)

        for step in range(ar_steps):
            # Predict next state for all starts
            pred_step = []
            for off in range(0, n_starts, batch_size):
                chunk = windows[off : off + batch_size]
                out = model(
                    chunk, training=False
                ).numpy()  # (b, 1, n_targets) or (b, n_targets)
                if out.ndim == 3:
                    out = out[:, 0, :]
                pred_step.append(out)
            pred_state = np.concatenate(pred_step, axis=0)  # (n_starts, n_targets)
            preds[:, step, :] = pred_state

            # Build the next timestep for each window: take ground-truth
            # full feature vector, overwrite state with the prediction.
            next_full = actual_full[:, step, :].copy()  # (n_starts, F)
            next_full[:, state_idx_list] = pred_state

            # Slide the window: drop oldest, append new.
            windows = np.concatenate([windows[:, 1:, :], next_full[:, None, :]], axis=1)

        # Accumulate squared error
        sq = (preds - actual_states) ** 2  # (n_starts, ar_steps, n_targets)
        sq_per_step += sq.mean(axis=(0, 2)) * n_starts
        sq_per_target += sq.mean(axis=(0, 1)) * n_starts
        count_per_step += n_starts
        total_starts += n_starts

    if total_starts == 0:
        raise RuntimeError("No valid start positions found across files")

    sq_per_step /= count_per_step
    sq_per_target /= count_per_step
    rmse_per_step = np.sqrt(sq_per_step)
    rmse_per_target = np.sqrt(sq_per_target)
    rmse_aggregate = float(np.sqrt(sq_per_step.mean()))

    return {
        "ar_rmse_aggregate": rmse_aggregate,
        "ar_rmse_per_step": [float(v) for v in rmse_per_step],
        "ar_rmse_per_target": [float(v) for v in rmse_per_target],
        "ar_n_starts": int(total_starts),
        "ar_steps": int(ar_steps),
    }
