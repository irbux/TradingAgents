"""Tests for the indicators the registry adds: OBV, SuperTrend and the
ADX/KDJ/StochRSI stockstats natives.

Ported from BichengWang/TradingAgents commit 2dbd6d0e (PR #40) and adapted to
the v0.7.1 layout. The generic every-name-computes loop lives in
``test_indicator_registry``; this file pins the behaviours specific to the new
names: OBV's manual cumsum math and windowed rendering, the agent-facing
``mdi`` -> stockstats ``ndi`` column mapping, the new names in the prompt menu
and the snapshot, and the acceptance check that the market analyst can request
each new indicator through the ``get_indicators`` tool.

No network: hand-built frames, monkeypatched ``load_ohlcv``.
"""

from __future__ import annotations

import pandas as pd
import pytest
from stockstats import wrap

from tradingagents.dataflows import indicator_custom as ic, indicator_registry as reg
from tradingagents.dataflows.vendors.yahoo import (
    market as yahoo_market,
    registry_indicators as yf_reg,
    snapshot,
)

NEW_NAMES = ("stochrsi", "kdjk", "kdjd", "kdjj", "adx", "pdi", "mdi", "supertrend", "obv")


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
class TestComputeObv:
    def test_matches_manual_signed_cumsum(self):
        # up day +200, down day -300, unchanged day adds nothing
        frame = _ohlcv([10.0, 11.0, 11.0, 9.0], volumes=[100, 200, 250, 300])
        obv = ic.compute_obv(frame)
        assert list(obv) == [0.0, 200.0, 200.0, -100.0]

    def test_first_bar_contributes_nothing(self):
        frame = _ohlcv([10.0], volumes=[5_000])
        assert list(ic.compute_obv(frame)) == [0.0]

    def test_is_date_indexed(self):
        frame = _ohlcv([10.0, 11.0, 12.0])
        obv = ic.compute_obv(frame)
        assert list(obv.index) == list(pd.DatetimeIndex(frame["Date"]))

    def test_rising_series_rises_with_price(self):
        obv = ic.compute_obv(_ohlcv([100 + i for i in range(30)]))
        assert obv.iloc[-1] > obv.iloc[0]


@pytest.mark.unit
class TestObvWindowWiring:
    def test_obv_renders_as_windowed_daily_listing(self, monkeypatch):
        frame = _ohlcv([10.0, 11.0, 11.0, 9.0], volumes=[100, 200, 250, 300])
        _patch_market(monkeypatch, frame)

        out = yf_reg.get_indicator_window("AAPL", "obv", "2026-06-04", 3)
        assert out.startswith("## obv values from 2026-06-01 to 2026-06-04:")
        assert "2026-06-04: -100.0" in out
        assert reg.INDICATORS["obv"].description in out

    def test_obv_failure_becomes_no_market_data(self, monkeypatch):
        """An untyped exception out of a tool ends the run; it must be typed."""
        from tradingagents.dataflows.errors import NoMarketDataError

        _patch_market(monkeypatch, pd.DataFrame({"Date": ["2026-06-04"], "Close": [1.0]}))
        with pytest.raises(NoMarketDataError):
            yf_reg.get_indicator_window("AAPL", "obv", "2026-06-04", 3)


@pytest.mark.unit
class TestMdiColumnMapping:
    def test_mdi_resolves_to_stockstats_ndi(self):
        # stockstats has no `mdi` handler — the conventional agent-facing name
        # maps to its `ndi` column.
        assert reg.resolve_column("mdi") == "ndi"

    def test_mdi_window_values_are_ndi_values(self, monkeypatch):
        closes = [100 + ((i * 7) % 13) - 6 for i in range(120)]
        frame = _ohlcv(closes)
        _patch_market(monkeypatch, frame)

        expected = float(wrap(frame.copy())["ndi"].iloc[-1])
        out = yf_reg.get_indicator_window("AAPL", "mdi", "2026-06-04", 3)
        reported = float(out.split("2026-06-04: ")[1].splitlines()[0])
        assert reported == pytest.approx(expected)


@pytest.mark.unit
class TestMenuAndSnapshotAdditions:
    def test_new_names_appear_in_prompt_menu(self):
        section = reg.render_prompt_section()
        for name in (*NEW_NAMES, "mfi"):
            assert f"- {name}: " in section
        assert "Trend Strength:" in section
        assert "Stochastic:" in section

    def test_snapshot_gains_mfi_adx_kdjk_only(self):
        names = reg.snapshot_indicators()
        legacy = (
            "close_10_ema", "close_50_sma", "close_200_sma",
            "rsi", "boll", "boll_ub", "boll_lb",
            "macd", "macds", "macdh", "atr",
        )
        assert names[:11] == legacy  # v0.7.1 rows keep their order
        assert names == (*legacy, "mfi", "adx", "kdjk")
        assert names == snapshot.DEFAULT_SNAPSHOT_INDICATORS

    def test_snapshot_computes_new_indicators(self, monkeypatch):
        frame = _ohlcv([100 + ((i * 7) % 13) - 6 for i in range(320)])
        monkeypatch.setattr(snapshot, "load_ohlcv", lambda s, d, fill_gaps=True: frame)

        snap = snapshot.build_verified_market_snapshot("COF", "2026-06-04")
        for name in ("mfi", "adx", "kdjk"):
            rows = [ln for ln in snap.splitlines() if ln.startswith(f"| {name} |")]
            assert len(rows) == 1, f"snapshot missing {name}"
            assert "N/A" not in rows[0], f"snapshot failed to compute {name}: {rows[0]}"

        indicator_rows = [
            ln.split("|")[1].strip() for ln in snap.splitlines()
            if ln.startswith("| ") and ln.split("|")[1].strip() in reg.INDICATORS
        ]
        assert tuple(indicator_rows) == reg.snapshot_indicators()


@pytest.mark.unit
class TestAnalystCanRequestNewIndicators:
    """Acceptance: the market analyst can request each new indicator through
    the registry, from the tool it is given and the menu it is shown."""

    @pytest.mark.parametrize("name", NEW_NAMES)
    def test_get_indicators_tool_serves_each_new_name(self, monkeypatch, name):
        from tradingagents.agents.tools import get_indicators

        _patch_market(monkeypatch, _ohlcv([100 + ((i * 7) % 13) - 6 + i * 0.2 for i in range(320)]))

        out = get_indicators.func("AAPL", name, "2026-06-04", 5, trade_date="2026-06-04")

        for bad in ("DATA_UNAVAILABLE", "NO_DATA_AVAILABLE", "Indicator"):
            assert not out.startswith(bad), out
        assert reg.INDICATORS[name].description in out

    def test_market_analyst_prompt_lists_all_22_names(self, monkeypatch):
        import tradingagents.agents.analysts.market_analyst as market

        captured = {}

        def fake_take_turn(prompt, llm, tools, messages):
            captured["text"] = prompt.format(messages=[])
            return object(), ""

        monkeypatch.setattr(market, "take_turn", fake_take_turn)
        node = market.create_market_analyst(llm=None)
        node({"trade_date": "2026-06-04", "company_of_interest": "AAPL", "messages": []})

        text = captured["text"]
        assert len(reg.INDICATORS) == 22
        for name in reg.INDICATORS:
            assert f"- {name}: " in text, f"{name} missing from the analyst menu"
        assert "one trend, one momentum, one volatility and one volume signal" in text
        assert "exhaustion/stretch" not in text
        assert "tool-call date ranges" in text
