"""The registry modules and the v0.7.1 indicator functions give the same answer.

The router now sends ``get_indicators`` to the registry modules
(``vendors/yahoo/registry_indicators.py`` and
``vendors/alpha_vantage/registry_indicators.py``). The v0.7.1 functions stay in
``vendors/yahoo/market.py`` and ``vendors/alpha_vantage/indicator.py`` unchanged.
For every indicator that v0.7.1 already offered, with default config, both
paths must stay equal. When a later upstream merge changes the v0.7.1 code,
this test fails and shows the difference.

No network: a hand-built frame, monkeypatched ``load_ohlcv`` and
``_make_api_request``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tradingagents.dataflows.vendors.alpha_vantage import (
    indicator as legacy_av,
    registry_indicators as av,
)
from tradingagents.dataflows.vendors.yahoo import (
    market as yahoo_market,
    registry_indicators as yf_reg,
)

# The 12 names of the v0.7.1 market analyst menu.
V071_MENU_NAMES = (
    "close_50_sma", "close_200_sma", "close_10_ema",
    "macd", "macds", "macdh", "rsi",
    "boll", "boll_ub", "boll_lb", "atr", "vwma",
)

# The 11 names that the v0.7.1 Alpha Vantage function serves.
V071_ALPHA_VANTAGE_NAMES = tuple(n for n in V071_MENU_NAMES if n != "vwma")

# One CSV with every column the 11 names read, so both paths find theirs.
_AV_HEADER = (
    "time,SMA,EMA,MACD,MACD_Signal,MACD_Hist,RSI,"
    "Real Middle Band,Real Upper Band,Real Lower Band,ATR"
)


def _ohlcv(n=320, end="2026-06-04"):
    dates = pd.bdate_range(end=end, periods=n)
    closes = [100.0 + ((i * 7) % 13) - 6 + i * 0.15 for i in range(n)]
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": closes,
            "High": [c + 1.25 for c in closes],
            "Low": [c - 0.75 for c in closes],
            "Close": closes,
            "Volume": [1_000_000 + (i % 5) * 37_000 for i in range(n)],
        }
    )


def _av_csv() -> str:
    """Alpha Vantage CSV, newest row first, as the API sends it."""
    rows = []
    for i, day in enumerate(pd.bdate_range(end="2026-06-04", periods=40)):
        values = ",".join(f"{10 + i + k * 0.5:.4f}" for k in range(10))
        rows.append(f"{day:%Y-%m-%d},{values}")
    return "\n".join([_AV_HEADER, *reversed(rows)]) + "\n"


@pytest.mark.unit
@pytest.mark.parametrize("name", V071_MENU_NAMES)
def test_yahoo_window_is_byte_identical_to_v071(monkeypatch, name):
    frame = _ohlcv()
    monkeypatch.setattr(
        yahoo_market, "load_ohlcv", lambda symbol, as_of_date, fill_gaps=True: frame.copy()
    )

    # 10 days back from a Thursday crosses a weekend, so the
    # "Not a trading day" rows are compared too.
    legacy = yahoo_market.get_stock_stats_indicators_window("AAPL", name, "2026-06-04", 10)
    ported = yf_reg.get_indicator_window("AAPL", name, "2026-06-04", 10)

    assert ported == legacy


@pytest.mark.unit
@pytest.mark.parametrize("name", V071_MENU_NAMES)
def test_yahoo_per_day_fallback_is_byte_identical_to_v071(monkeypatch, name):
    """When the bulk read fails, both paths fall back per day the same way."""
    frame = _ohlcv()
    monkeypatch.setattr(
        yahoo_market, "load_ohlcv", lambda symbol, as_of_date, fill_gaps=True: frame.copy()
    )

    def broken_bulk(*args, **kwargs):
        raise RuntimeError("bulk read failed")

    monkeypatch.setattr(yahoo_market, "_get_stock_stats_bulk", broken_bulk)

    legacy = yahoo_market.get_stock_stats_indicators_window("AAPL", name, "2026-06-04", 4)
    ported = yf_reg.get_indicator_window("AAPL", name, "2026-06-04", 4)

    assert ported == legacy


@pytest.mark.unit
@pytest.mark.parametrize("name", V071_ALPHA_VANTAGE_NAMES)
def test_alpha_vantage_request_and_text_match_v071(monkeypatch, name):
    csv = _av_csv()
    calls: dict[str, list] = {"legacy": [], "ported": []}

    def recorder(key):
        def fake_request(function, params):
            calls[key].append((function, dict(params)))
            return csv
        return fake_request

    monkeypatch.setattr(legacy_av, "_make_api_request", recorder("legacy"))
    monkeypatch.setattr(av, "_make_api_request", recorder("ported"))

    legacy = legacy_av.get_indicator("AAPL", name, "2026-06-04", 10)
    ported = av.get_indicator("AAPL", name, "2026-06-04", 10)

    assert calls["ported"] == calls["legacy"]
    assert len(calls["ported"]) == 1
    assert ported == legacy
    assert "No data available" not in ported


# The names whose Alpha Vantage request carries a series_type.
_SERIES_NAMES = tuple(
    n for n in V071_ALPHA_VANTAGE_NAMES if n != "atr"
)


@pytest.mark.unit
@pytest.mark.parametrize("name", _SERIES_NAMES)
@pytest.mark.parametrize("series_type", ["open", "high", "low"])
def test_a_series_type_override_does_not_change_a_close_indicator(monkeypatch, name, series_type):
    """v0.7.1 always read the close series. A caller's series_type must not
    turn close_50_sma into an average of opening prices."""
    csv = _av_csv()
    calls: list = []

    def fake_request(function, params):
        calls.append((function, dict(params)))
        return csv

    monkeypatch.setattr(av, "_make_api_request", fake_request)

    with_close = av.get_indicator("AAPL", name, "2026-06-04", 10, series_type="close")
    with_override = av.get_indicator("AAPL", name, "2026-06-04", 10, series_type=series_type)

    assert with_override == with_close
    assert calls[1] == calls[0]
    assert calls[1][1]["series_type"] == "close"


@pytest.mark.unit
def test_a_series_type_override_matches_v071_for_close_50_sma(monkeypatch):
    csv = _av_csv()
    calls: dict[str, list] = {"legacy": [], "ported": []}

    def recorder(key):
        def fake_request(function, params):
            calls[key].append((function, dict(params)))
            return csv
        return fake_request

    monkeypatch.setattr(legacy_av, "_make_api_request", recorder("legacy"))
    monkeypatch.setattr(av, "_make_api_request", recorder("ported"))

    legacy = legacy_av.get_indicator("AAPL", "close_50_sma", "2026-06-04", 10, series_type="open")
    ported = av.get_indicator("AAPL", "close_50_sma", "2026-06-04", 10, series_type="open")

    assert ported == legacy
    assert calls["ported"] == calls["legacy"]
    assert calls["ported"][0][1]["series_type"] == "close"
