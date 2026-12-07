"""Tests for config-driven indicator parameter overrides.

Ported from BichengWang/TradingAgents commit 2dbd6d0e (PR #40) and adapted to
the v0.7.1 layout.

The ``indicator_params`` config key remaps an indicator's window without
changing its agent-facing name: ``{"rsi": {"window": 7}}`` keeps the name
``rsi`` in prompts and reports but computes ``rsi_7``. The override must flow
identically through the get_indicators tool window, the verified snapshot and
the Alpha Vantage request params — and an empty config must stay byte-level
on the legacy bare column names.

No network: hand-built frames, monkeypatched ``load_ohlcv`` /
``_make_api_request``. ``tests/conftest.py`` resets the config for each test.
"""

from __future__ import annotations

import pandas as pd
import pytest
from stockstats import wrap

from tradingagents.dataflows import indicator_registry as reg
from tradingagents.dataflows.config import run_config, set_config
from tradingagents.dataflows.vendors.alpha_vantage import registry_indicators as av
from tradingagents.dataflows.vendors.yahoo import (
    market as yahoo_market,
    registry_indicators as yf_reg,
    snapshot,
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


def _patch_market(monkeypatch, frame):
    monkeypatch.setattr(
        yahoo_market, "load_ohlcv", lambda symbol, as_of_date, fill_gaps=True: frame
    )


@pytest.fixture
def indicator_params():
    """Set indicator_params for one test. conftest restores the config after it."""

    def _set(params: dict):
        set_config({"indicator_params": params})

    return _set


@pytest.mark.unit
class TestResolveColumn:
    def test_defaults_resolve_to_legacy_bare_columns(self):
        for name in ("rsi", "boll", "boll_ub", "boll_lb", "atr", "vwma", "mfi", "kdjk"):
            assert reg.resolve_column(name, reg.effective_params(name, {})) == name
        assert reg.resolve_column("close_50_sma", reg.effective_params("close_50_sma", {})) == "close_50_sma"

    def test_override_resolves_to_windowed_column(self):
        assert reg.resolve_column("rsi", {"window": 7}) == "rsi_7"
        assert reg.resolve_column("close_50_sma", {"window": 20}) == "close_20_sma"
        # stockstats appends the window suffix *after* the band suffix
        assert reg.resolve_column("boll_ub", {"window": 30}) == "boll_ub_30"
        assert reg.resolve_column("mdi", {"window": 21}) == "ndi_21"

    def test_unknown_override_keys_are_ignored(self):
        params = reg.effective_params("rsi", {"rsi": {"bogus": 99}})
        assert params == {"window": 14}
        assert reg.resolve_column("rsi", params) == "rsi"

    def test_non_parameterizable_names_keep_their_column(self):
        # adx's smoothing windows are stockstats class attributes; macd only
        # supports the awkward comma form — both stay fixed.
        assert reg.resolve_column("adx", reg.effective_params("adx", {"adx": {"window": 21}})) == "adx"
        assert reg.resolve_column("macd", reg.effective_params("macd", {})) == "macd"


@pytest.mark.unit
class TestWindowValidation:
    """A bad window would build a malformed stockstats column; it must raise."""

    @pytest.mark.parametrize("bad", [0, -3, 7.0, "7", None, True, [7]])
    def test_bad_window_raises_value_error(self, bad):
        with pytest.raises(ValueError, match="window"):
            reg.effective_params("rsi", {"rsi": {"window": bad}})

    def test_good_window_is_accepted(self):
        assert reg.effective_params("rsi", {"rsi": {"window": 1}}) == {"window": 1}
        assert reg.effective_params("boll", {"boll": {"window": 30}}) == {"window": 30}

    def test_bad_window_in_config_reaches_the_tool_as_text(self, monkeypatch, indicator_params):
        """The get_indicators tool turns a ValueError into text, so the run goes on."""
        from tradingagents.agents.tools import get_indicators

        _patch_market(monkeypatch, _ohlcv([100 + i % 7 for i in range(60)]))
        indicator_params({"rsi": {"window": "7"}})
        out = get_indicators.func("AAPL", "rsi", "2026-06-04", 3, trade_date="2026-06-04")
        assert "must be an int of 1 or more" in out

    def test_run_config_is_read(self):
        """effective_params reads get_config(), so a per-run config applies."""
        with run_config({"indicator_params": {"rsi": {"window": 9}}}):
            assert reg.effective_params("rsi") == {"window": 9}
        assert reg.effective_params("rsi") == {"window": 14}


@pytest.mark.unit
class TestMalformedOverride:
    """An override that is not a dict must raise a clear ValueError, not an
    AttributeError that would end the run."""

    @pytest.mark.parametrize("bad", [14, [1, 2]], ids=["int", "list"])
    def test_non_dict_override_raises_value_error(self, bad):
        with pytest.raises(ValueError, match=r"indicator_params\['supertrend'\] must be a dict"):
            reg.effective_params("supertrend", {"supertrend": bad})

    @pytest.mark.parametrize("bad", [14, [1, 2]], ids=["int", "list"])
    def test_non_dict_override_from_config_reaches_the_tool_as_text(
        self, monkeypatch, indicator_params, bad
    ):
        from tradingagents.agents.tools import get_indicators

        _patch_market(monkeypatch, _ohlcv([100 + i for i in range(320)]))
        indicator_params({"supertrend": bad})
        out = get_indicators.func("AAPL", "supertrend", "2026-06-04", 30, trade_date="2026-06-04")
        assert "indicator_params['supertrend'] must be a dict" in out

    def test_falsy_non_dict_override_is_rejected_too(self):
        with pytest.raises(ValueError, match="must be a dict"):
            reg.effective_params("supertrend", {"supertrend": 0})

    def test_non_dict_indicator_params_raises_value_error(self):
        with pytest.raises(ValueError, match="indicator_params must be a dict"):
            reg.effective_params("rsi", [("rsi", {"window": 7})])

    def test_explicit_none_override_raises_value_error(self):
        """{"supertrend": None} must not silently select the default window."""
        with pytest.raises(ValueError, match=r"indicator_params\['supertrend'\] must be a dict"):
            reg.effective_params("supertrend", {"supertrend": None})

    def test_explicit_none_override_in_config_raises_value_error(self, indicator_params):
        indicator_params({"supertrend": None})
        with pytest.raises(ValueError, match=r"indicator_params\['supertrend'\] must be a dict"):
            reg.effective_params("supertrend")

    @pytest.mark.parametrize("bad", [[], False, 0, "", None], ids=["list", "false", "zero", "empty_str", "none"])
    def test_falsy_non_dict_config_value_raises_value_error(self, bad):
        """A falsy malformed top-level value must not be replaced by {}."""
        from tradingagents.dataflows import config as config_module

        config_module._config["indicator_params"] = bad  # set_config would merge, not replace
        with pytest.raises(ValueError, match="indicator_params must be a dict"):
            reg.effective_params("rsi")

    def test_absent_config_key_uses_defaults(self):
        from tradingagents.dataflows import config as config_module

        del config_module._config["indicator_params"]
        assert reg.effective_params("rsi") == {"window": 14}

    def test_empty_dict_config_uses_defaults(self):
        assert reg.effective_params("supertrend") == {"window": 14}

    def test_other_names_are_not_affected(self):
        assert reg.effective_params("rsi", {"supertrend": 14}) == {"window": 14}


@pytest.mark.unit
class TestWindowToolRespectsOverrides:
    def test_rsi_window_7_matches_direct_stockstats_rsi_7(self, monkeypatch, indicator_params):
        frame = _ohlcv([100 + ((i * 7) % 13) - 6 for i in range(120)])
        _patch_market(monkeypatch, frame)

        ss = wrap(frame.copy())
        expected_7 = float(ss["rsi_7"].iloc[-1])
        expected_14 = float(ss["rsi"].iloc[-1])

        indicator_params({"rsi": {"window": 7}})
        out = yf_reg.get_indicator_window("AAPL", "rsi", "2026-06-04", 3)
        reported = float(out.split("2026-06-04: ")[1].splitlines()[0])

        assert reported == pytest.approx(expected_7)
        assert reported != pytest.approx(expected_14)
        assert "## rsi (window=7) values" in out  # header shows effective params

    def test_default_config_keeps_legacy_header(self, monkeypatch):
        _patch_market(monkeypatch, _ohlcv([100 + i % 7 for i in range(60)]))

        out = yf_reg.get_indicator_window("AAPL", "rsi", "2026-06-04", 3)
        assert out.startswith("## rsi values from ")
        assert "(window=" not in out

    def test_supertrend_window_override_shows_in_block(self, monkeypatch, indicator_params):
        _patch_market(monkeypatch, _ohlcv([100 + i for i in range(320)]))

        indicator_params({"supertrend": {"window": 10}})
        out = yf_reg.get_indicator_window("AAPL", "supertrend", "2026-06-04", 30)
        assert "SuperTrend (10-period" in out


@pytest.mark.unit
class TestSnapshotRespectsOverrides:
    def test_snapshot_rsi_uses_configured_window(self, monkeypatch, indicator_params):
        frame = _ohlcv([100 + ((i * 7) % 13) - 6 for i in range(120)])
        monkeypatch.setattr(snapshot, "load_ohlcv", lambda s, d, fill_gaps=True: frame)

        ss = wrap(frame.copy())
        expected_7 = float(ss["rsi_7"].iloc[-1])

        indicator_params({"rsi": {"window": 7}})
        snap = snapshot.build_verified_market_snapshot("COF", "2026-06-04")
        rsi_rows = [ln for ln in snap.splitlines() if ln.startswith("| rsi |")]
        assert len(rsi_rows) == 1
        assert float(rsi_rows[0].split("|")[2].strip()) == pytest.approx(expected_7, abs=0.01)

    def test_snapshot_reads_a_name_outside_the_registry_as_a_raw_column(self, monkeypatch):
        """v0.7.1 behaviour of the ``indicators`` argument: any stockstats column works."""
        frame = _ohlcv([100 + ((i * 7) % 13) - 6 for i in range(120)])
        monkeypatch.setattr(snapshot, "load_ohlcv", lambda s, d, fill_gaps=True: frame)

        snap = snapshot.build_verified_market_snapshot("COF", "2026-06-04", indicators=["rsi_6"])
        rows = [ln for ln in snap.splitlines() if ln.startswith("| rsi_6 |")]
        assert len(rows) == 1
        assert "N/A" not in rows[0]


@pytest.mark.unit
class TestAlphaVantageRespectsOverrides:
    def test_overridden_window_is_sent_as_time_period(self, monkeypatch, indicator_params):
        captured = {}

        def fake_request(function, params):
            captured["params"] = params
            return "time,RSI\n2026-06-04,55.5\n"

        monkeypatch.setattr(av, "_make_api_request", fake_request)

        indicator_params({"rsi": {"window": 7}})
        av.get_indicator("AAPL", "rsi", "2026-06-04", 30)
        assert captured["params"]["time_period"] == "7"
