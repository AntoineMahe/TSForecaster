#!/usr/bin/env python3
"""Regression tests for multi-granularity causality (no future-data leak).

Locks in the fix for the look-ahead bug in
``compute_granularity_from_base`` + ``synchronize_granularities``: coarse
bars must be timestamped such that, after a forward-fill alignment to the
base timeline, the bar visible at base time ``t`` was fully observable at
time ``<= t``.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from multi_granularity_pipeline import compute_granularity_from_base  # noqa: E402


class TestCoarseBarCausality(unittest.TestCase):
    """The coarse bar visible at base time t must contain only data <= t."""

    def _make_5m_frame(self, n_hours: int = 4) -> pd.DataFrame:
        """Build a 5-minute OHLCV frame whose 'close' equals the timestamp's
        minute-of-day. That gives a free oracle: the close of any coarse bar
        is exactly the minute-of-day of its newest 5m component.

        ``periods = n_hours * 12 + 1`` so the right edge of the final 1h
        window (``00:00 + n_hours h``) is included as a 5m bar; otherwise
        the last hour bar would be incomplete and miss its rightmost 5m
        sample.
        """
        start = pd.Timestamp("2026-01-01 00:00")
        index = pd.date_range(start, periods=n_hours * 12 + 1, freq="5min")
        minutes = np.array([ts.hour * 60 + ts.minute for ts in index], dtype=float)
        return pd.DataFrame(
            {
                "open": minutes,
                "high": minutes,
                "low": minutes,
                "close": minutes,
                "volume": 1.0,
            },
            index=index,
        )

    def test_1h_bar_close_equals_window_end(self):
        """A 1h bar timestamped X must close at minute-of-day(X), not earlier.

        With the bug (label='left'): bar at 01:00 covers [01:00, 02:00) →
        close == 115 (price at 01:55). After fix (label='right'): bar at
        01:00 covers (00:00, 01:00] → close == 60 (price at 01:00).
        """
        df_5m = self._make_5m_frame(n_hours=4)
        df_1h = compute_granularity_from_base(df_5m, "1h", "5min")

        # First fully-observed 1h bar must be timestamped at the END of its
        # aggregation window, with close == minute-of-day at that timestamp.
        for ts, row in df_1h.iterrows():
            expected_close = ts.hour * 60 + ts.minute
            self.assertEqual(
                row["close"],
                expected_close,
                f"Bar at {ts}: close={row['close']} but expected "
                f"{expected_close} (minute-of-day at bar timestamp). "
                "Off-by-period suggests label='left' regression.",
            )

    def test_no_future_leak_after_ffill(self):
        """At base time t, the ffill-aligned coarse bar must close at <= t.

        This is the end-to-end leakage check: we replicate the alignment
        used by ``MultiGranularityDataPipeline.synchronize_granularities``
        and assert no coarse bar exposes data from after the current base
        timestamp.
        """
        df_5m = self._make_5m_frame(n_hours=4)
        df_1h = compute_granularity_from_base(df_5m, "1h", "5min")

        # Replicate the ffill alignment used in production
        aligned = df_1h.reindex(df_5m.index, method="ffill").bfill()

        for base_ts, row in aligned.iterrows():
            base_minute = base_ts.hour * 60 + base_ts.minute
            coarse_close = row["close"]
            self.assertLessEqual(
                coarse_close,
                base_minute,
                f"Future leak at base time {base_ts}: aligned 1h close="
                f"{coarse_close} (minute {coarse_close}) > base minute "
                f"{base_minute}. The model would see data from "
                f"{coarse_close - base_minute} minutes in the future.",
            )


if __name__ == "__main__":
    unittest.main()
