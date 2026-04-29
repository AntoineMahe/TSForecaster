"""Runtime probe for the TF 2.17 / cuDNN 9 RNN-API mismatch.

Background
----------
Starting with cuDNN 9.0 the RNN ops require the caller to pass an array of
per-batch sequence lengths. TF 2.17's Keras LSTM/GRU wrapper still calls
cuDNN's RNN op in the older style (no sequence_lengths). When cuDNN is 9.0+
this raises::

    InternalError: Failed to call DoRnnForward ...
    E dnn.cc:1173] Sequence lengths for RNN are required from CUDNN 9.0+

The breakage is purely between TF 2.17 and cuDNN 9.0+. CUDA itself, matmul,
Dense, Conv, Attention all run fine on GPU. Only the cuDNN RNN dispatch
fails.

Workaround
----------
TF Keras only routes LSTM/GRU through cuDNN when several conditions are met
(no recurrent_dropout, no unrolling, default activations, etc). Setting
``unroll=True`` forces the standard kernel and bypasses cuDNN entirely. The
trade-off is a slightly larger graph at build time and somewhat slower
training for long sequences — for TSForecaster's typical sequence lengths
(<= ~100) the impact is small.

This module probes once at import time whether cuDNN RNN works on the
current stack and exposes ``USE_UNROLL`` for the three RNN model files
(``lstm.py``, ``rnn.py``, the GRU class) to consume.

The probe can be overridden with the environment variable
``TSF_DISABLE_CUDNN_RNN`` — set to ``1`` to force ``unroll=True``,
``0`` to force ``unroll=False`` regardless of probe result.
"""

from __future__ import annotations

import logging
import os

import tensorflow as tf

_logger = logging.getLogger(__name__)


def _env_override() -> bool | None:
    raw = os.environ.get("TSF_DISABLE_CUDNN_RNN")
    if raw is None:
        return None
    raw = raw.strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True  # force unroll
    if raw in ("0", "false", "no", "off"):
        return False  # force cuDNN path
    _logger.warning(
        "TSF_DISABLE_CUDNN_RNN=%r is not a recognised boolean — ignoring.", raw
    )
    return None


def _probe_cudnn_rnn_works() -> bool:
    """Try a one-cell LSTM forward pass on GPU. Return True iff it succeeds.

    On CPU-only hosts the probe short-circuits to True (cuDNN isn't used at
    all on CPU, so unroll choice is performance-neutral; keep the default
    fast path).
    """
    if not tf.config.list_physical_devices("GPU"):
        return True  # No GPU → cuDNN not invoked; default unroll=False is fine
    try:
        with tf.device("/GPU:0"):
            x = tf.random.normal((1, 4, 2))
            layer = tf.keras.layers.LSTM(2)
            _ = layer(x)
        return True
    except Exception as exc:  # noqa: BLE001 — we genuinely catch anything
        _logger.warning(
            "cuDNN RNN probe failed (%s: %s). Switching LSTM/GRU/RNN layers "
            "to unroll=True to bypass the broken cuDNN dispatch. Set "
            "TSF_DISABLE_CUDNN_RNN=0 to force the cuDNN path anyway.",
            type(exc).__name__,
            str(exc).splitlines()[0][:200] if str(exc) else "<no message>",
        )
        return False


def _decide() -> bool:
    """Return True if RNN layers should use ``unroll=True`` on this stack."""
    override = _env_override()
    if override is not None:
        return override
    return not _probe_cudnn_rnn_works()


# Module-level cache: probe runs exactly once per process.
USE_UNROLL: bool = _decide()
