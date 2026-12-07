"""Tests for the multi-timeframe SuperTrend indicator.

Ported from BichengWang/TradingAgents commit 2dbd6d0e (PR #40) and adapted to
the v0.7.1 layout.

stockstats computes the SuperTrend line itself (14-period ATR, 3x multiplier);
the custom layer resamples OHLCV to weekly/monthly bars and reports per-tier
direction, trailing-stop level and distance. No network: pure functions take
hand-built frames; the window test monkeypatches ``load_ohlcv``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tradingagents.dataflows import indicator_custom as su
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.alpha_vantage import registry_indicators as av
from tradingagents.dataflows.vendors.yahoo import (
    market as yahoo_market,
    registry_indicators as yf_reg,
)


def _ohlcv(closes, end="2026-06-04"):
    """OHLCV frame of ``len(closes)`` business days ending at ``end``."""
    dates = pd.bdate_range(end=end, periods=len(closes))
    closes = [float(c) for c in closes]
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": closes,
            "High": [c + 1 for c in closes],
            "Low": [c - 1 for c in closes],
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        }
    )


@pytest.mark.unit
class TestSupertrendByTimeframe:
    def test_returns_all_three_tier_keys(self):
        snaps = su.supertrend_by_timeframe(_ohlcv([100 + i for i in range(320)]))
        assert set(snaps) == {"weekly", "monthly", "daily"}

    def test_uptrend_has_stop_below_close_on_all_tiers(self):
        snaps = su.supertrend_by_timeframe(_ohlcv([100 + i for i in range(320)]))
        for tier, snap in snaps.items():
            assert snap is not None, f"{tier} tier missing"
            assert snap["direction"] == "up"
            assert snap["level"] > 0
            assert snap["distance_pct"] > 0  # close sits above the stop

    def test_downtrend_has_stop_above_close(self):
        snaps = su.supertrend_by_timeframe(_ohlcv([800 - i * 2 for i in range(320)]))
        assert snaps["daily"]["direction"] == "down"
        assert snaps["daily"]["distance_pct"] < 0

    def test_as_of_date_excludes_future_bars(self):
        # A crash after the cutoff must not flip the trend read at the cutoff.
        df = _ohlcv([100 + i for i in range(300)] + [10.0] * 20)
        cutoff = df["Date"].iloc[299].strftime("%Y-%m-%d")
        snaps = su.supertrend_by_timeframe(df, cutoff)
        assert snaps["daily"]["direction"] == "up"

    def test_short_history_is_none(self):
        snaps = su.supertrend_by_timeframe(_ohlcv([100.0]))
        assert snaps["daily"] is None

    def test_empty_frame_is_all_none(self):
        empty = pd.DataFrame(
            {"Date": [], "Open": [], "High": [], "Low": [], "Close": [], "Volume": []}
        )
        assert su.supertrend_by_timeframe(empty) == {
            "weekly": None,
            "monthly": None,
            "daily": None,
        }


@pytest.mark.unit
class TestFormatSupertrendBlock:
    def test_lists_three_tiers_with_direction_and_stop(self):
        block = su.format_supertrend_block(
            {
                "weekly": {"direction": "up", "level": 123.45, "distance_pct": 4.5},
                "monthly": {"direction": "down", "level": 150.0, "distance_pct": -2.25},
                "daily": {"direction": "up", "level": 130.0, "distance_pct": 0.8},
            }
        )
        for token in ("Tier 1", "Tier 2", "Tier 3", "Weekly", "Monthly", "Daily"):
            assert token in block
        assert "UP — trailing stop 123.45" in block
        assert "DOWN — trailing stop 150.00" in block
        assert "+4.50%" in block and "-2.25%" in block

    def test_missing_tier_reads_as_insufficient_history(self):
        block = su.format_supertrend_block({"weekly": None, "monthly": None, "daily": None})
        assert block.count("insufficient history") == 3


@pytest.mark.unit
class TestYFinanceWindowWiring:
    def test_supertrend_returns_tiered_block_without_valueerror(self, monkeypatch):
        frame = _ohlcv([100 + i for i in range(320)])
        monkeypatch.setattr(yahoo_market, "load_ohlcv", lambda symbol, as_of_date, fill_gaps=True: frame)

        out = yf_reg.get_indicator_window("AAPL", "supertrend", "2026-06-04", 30)
        for token in ("Tier 1", "Tier 2", "Tier 3", "trailing stop", "SuperTrend"):
            assert token in out

    def test_a_failed_computation_becomes_no_market_data(self, monkeypatch):
        """An untyped exception out of a tool ends the run; it must be typed."""

        def broken(*args, **kwargs):
            raise KeyError("supertrend_14")

        monkeypatch.setattr(
            yahoo_market, "load_ohlcv",
            lambda symbol, as_of_date, fill_gaps=True: _ohlcv([100 + i for i in range(320)]),
        )
        monkeypatch.setattr(su, "supertrend_by_timeframe", broken)
        with pytest.raises(NoMarketDataError):
            yf_reg.get_indicator_window("AAPL", "supertrend", "2026-06-04", 30)


@pytest.mark.unit
class TestAlphaVantageFallback:
    def test_supertrend_raises_so_router_falls_back_to_yfinance(self):
        with pytest.raises(NoMarketDataError):
            av.get_indicator("AAPL", "supertrend", "2026-06-04", 30)
