"""Tests for MFI wiring and the Alpha Vantage fallback contract.

Ported from BichengWang/TradingAgents commit 2dbd6d0e (PR #40) and adapted to
the v0.7.1 layout and error types.

stockstats computes MFI on a 0-1 scale while the conventional (and Alpha
Vantage) scale is 0-100. These tests pin the 0-100 rescale in both the tool
output and the snapshot, and pin the vendor contract that Alpha Vantage
*raises* ``NoMarketDataError`` for names it cannot serve (returning prose would
short-circuit ``route_to_vendor``'s fallback chain, which only advances on
exceptions).

No network: hand-built frames, monkeypatched ``load_ohlcv`` and
``_make_api_request``.
"""

from __future__ import annotations

import pandas as pd
import pytest
from stockstats import wrap

from tradingagents.dataflows import indicator_registry as reg, router
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.alpha_vantage import registry_indicators as av
from tradingagents.dataflows.vendors.yahoo import (
    market as yahoo_market,
    registry_indicators as yf_reg,
    snapshot,
)


def _ohlcv(closes, end="2026-06-04", volumes=None):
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
            "Volume": volumes or [1_000_000] * len(closes),
        }
    )


def _patch_market(monkeypatch, frame):
    monkeypatch.setattr(
        yahoo_market, "load_ohlcv", lambda symbol, as_of_date, fill_gaps=True: frame
    )


@pytest.mark.unit
class TestMfiRescale:
    def test_window_values_are_stockstats_times_100(self, monkeypatch):
        """The tool reports exactly stockstats' mfi rescaled to 0-100."""
        frame = _ohlcv([100 + (i % 9) - 4 for i in range(60)])
        _patch_market(monkeypatch, frame)

        expected = wrap(frame.copy())
        expected_last = float(expected["mfi"].iloc[-1]) * 100.0

        out = yf_reg.get_indicator_window("AAPL", "mfi", "2026-06-04", 5)
        reported = float(out.split("2026-06-04: ")[1].splitlines()[0])
        assert reported == pytest.approx(expected_last)

    def test_rising_series_reads_overbought_on_0_100_scale(self, monkeypatch):
        """All-positive money flow saturates MFI at the top of the 0-100
        range — on the raw stockstats scale it would read below 1.0."""
        _patch_market(monkeypatch, _ohlcv([100 + i for i in range(60)]))

        out = yf_reg.get_indicator_window("AAPL", "mfi", "2026-06-04", 5)
        reported = float(out.split("2026-06-04: ")[1].splitlines()[0])
        assert reported > 80  # overbought per the description's threshold

    def test_weekend_rows_are_not_rescaled(self, monkeypatch):
        _patch_market(monkeypatch, _ohlcv([100 + i for i in range(60)]))

        out = yf_reg.get_indicator_window("AAPL", "mfi", "2026-06-04", 7)
        assert "N/A: Not a trading day (weekend or holiday)" in out

    def test_per_day_fallback_is_rescaled_too(self, monkeypatch):
        """When the bulk read fails, the per-day values get the same scale."""
        frame = _ohlcv([100 + (i % 9) - 4 for i in range(60)])
        _patch_market(monkeypatch, frame)

        def broken_bulk(*args, **kwargs):
            raise RuntimeError("bulk read failed")

        monkeypatch.setattr(yahoo_market, "_get_stock_stats_bulk", broken_bulk)
        expected_last = float(wrap(frame.copy())["mfi"].iloc[-1]) * 100.0

        out = yf_reg.get_indicator_window("AAPL", "mfi", "2026-06-04", 2)
        reported = float(out.split("2026-06-04: ")[1].splitlines()[0])
        assert reported == pytest.approx(expected_last)

    def test_snapshot_reports_mfi_on_0_100_scale(self, monkeypatch):
        frame = _ohlcv([100 + i for i in range(60)])
        monkeypatch.setattr(snapshot, "load_ohlcv", lambda s, d, fill_gaps=True: frame)

        snap = snapshot.build_verified_market_snapshot("COF", "2026-06-04")
        mfi_rows = [ln for ln in snap.splitlines() if ln.startswith("| mfi |")]
        assert len(mfi_rows) == 1
        value = float(mfi_rows[0].split("|")[2].strip())
        assert 1.0 < value <= 100.0  # rescaled, not the raw 0-1 reading

    def test_mfi_is_in_prompt_and_snapshot_defaults(self):
        assert "- mfi:" in reg.render_prompt_section()
        assert "mfi" in reg.snapshot_indicators()


@pytest.mark.unit
class TestAlphaVantageContract:
    def test_vwma_raises_so_router_falls_back(self):
        """Regression for the short-circuit bug: AV used to *return* an
        informative paragraph for vwma, which route_to_vendor treated as a
        successful result and never tried yfinance."""
        with pytest.raises(NoMarketDataError):
            av.get_indicator("AAPL", "vwma", "2026-06-04", 30)

    def test_route_to_vendor_falls_back_to_yfinance_for_vwma(self, monkeypatch):
        """End-to-end: with Alpha Vantage first in the configured chain, vwma
        still returns yfinance-computed values. v0.7.1 only falls back to a
        vendor that the config lists."""
        _patch_market(monkeypatch, _ohlcv([100 + i for i in range(60)]))
        set_config({"tool_vendors": {"get_indicators": "alpha_vantage,yfinance"}})

        out = router.route_to_vendor("get_indicators", "AAPL", "vwma", "2026-06-04", 5)
        assert out.startswith("## vwma values")

    def test_alpha_vantage_alone_reports_no_data_for_vwma(self):
        """Without yfinance in the chain, the router reports no data; it
        does not reach a vendor that the config does not list."""
        set_config({"tool_vendors": {"get_indicators": "alpha_vantage"}})

        out = router.route_to_vendor("get_indicators", "AAPL", "vwma", "2026-06-04", 5)
        assert out.startswith("NO_DATA_AVAILABLE")

    def test_every_name_either_requests_or_raises(self, monkeypatch):
        """The permanent contract: for every registered name, Alpha Vantage
        either issues an API request (served names) or raises
        NoMarketDataError (unsupported names). It never returns prose without
        a request — that is exactly the short-circuit shape."""
        for name, spec in reg.INDICATORS.items():
            calls = []

            def fake_request(function, params, _calls=calls, _spec=spec):
                _calls.append(function)
                return f"time,{_spec.av_column}\n2026-06-04,42\n"

            monkeypatch.setattr(av, "_make_api_request", fake_request)

            if spec.av_function is None:
                with pytest.raises(NoMarketDataError):
                    av.get_indicator("AAPL", name, "2026-06-04", 30)
                assert calls == []
            else:
                out = av.get_indicator("AAPL", name, "2026-06-04", 30)
                assert calls == [spec.av_function]
                assert f"## {name.upper()} values" in out

    def test_alpha_vantage_serves_17_names(self):
        assert sorted(av.served_names()) == sorted([
            "close_50_sma", "close_200_sma", "close_10_ema", "macd", "macds", "macdh",
            "rsi", "boll", "boll_ub", "boll_lb", "atr",
            "stochrsi", "adx", "pdi", "mdi", "obv", "mfi",
        ])

    def test_mfi_request_carries_time_period_without_series_type(self, monkeypatch):
        """D2: mfi keeps the PR's Alpha Vantage mapping and returns a value."""
        captured = {}

        def fake_request(function, params):
            captured["function"] = function
            captured["params"] = params
            return "time,MFI\n2026-06-04,77.7\n"

        monkeypatch.setattr(av, "_make_api_request", fake_request)
        out = av.get_indicator("AAPL", "mfi", "2026-06-04", 30)

        assert captured["function"] == "MFI"
        assert captured["params"]["time_period"] == "14"
        assert "series_type" not in captured["params"]
        assert "2026-06-04: 77.7" in out

    def test_an_unexpected_failure_becomes_no_market_data(self, monkeypatch):
        """An untyped exception out of a vendor would end the run."""

        def broken(function, params):
            raise RuntimeError("socket closed")

        monkeypatch.setattr(av, "_make_api_request", broken)
        with pytest.raises(NoMarketDataError):
            av.get_indicator("AAPL", "adx", "2026-06-04", 30)
