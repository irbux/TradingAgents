"""The reference close a decision's target is checked against.

Reads the same rows as the ``get_verified_market_snapshot`` tool: the last
OHLCV row on or before the trade date, with gaps not filled. So the check uses
the number the market analyst is told to trust, and it has no look-ahead.
"""

from __future__ import annotations

import logging
import math

import pandas as pd

from tradingagents.dataflows.vendors.yahoo.snapshot import _verified_rows

logger = logging.getLogger(__name__)


def latest_verified_close(symbol: str, as_of_date: str) -> tuple[float, str] | None:
    """``(close, date)`` of the last verified row on or before ``as_of_date``, else ``None``.

    Never raises, never sleeps or retries beyond the data layer's own rules: a
    decision without a reference close is marked incomplete, it does not fail.
    """
    if not symbol or not as_of_date:
        return None
    try:
        rows = _verified_rows(symbol, str(as_of_date))
        latest = rows.iloc[-1]
        close = float(latest["Close"])
        if not math.isfinite(close) or close <= 0:
            return None
        return close, pd.Timestamp(latest["Date"]).strftime("%Y-%m-%d")
    except Exception as exc:  # noqa: BLE001 - no reference close is a reported state, not an error
        logger.info("No verified close for %s on %s (%s)", symbol, as_of_date, type(exc).__name__)
        return None
