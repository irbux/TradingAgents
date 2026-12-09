"""The supported list (trada-0002, tests T26 and T6 identity)."""

from __future__ import annotations

import importlib
import re

import pytest

from tradingagents.dataflows import supported_securities as ss
from tradingagents.dataflows.symbols import normalize_symbol

# A change to an entry needs a new LIST_VERSION and a new pinned digest.
PINNED = {"2026-12-08.1": "077371c25087b3770c705380e0da4ed1620f1b0997392df3680053ab79b89aa8"}

EXPECTED = {   # ticker: (issue type, venue, FIGI)
    "SPY": ("etf", "ARCX", "BBG000BDTF76"), "IJR": ("etf", "ARCX", "BBG000BWCST0"),
    "EFA": ("etf", "ARCX", "BBG000D2LV99"), "EEM": ("etf", "ARCX", "BBG000M0P9K5"),
    "IYR": ("etf", "ARCX", "BBG000BXW8C8"), "IEF": ("etf", "XNAS", "BBG000BHR508"),
    "TLT": ("etf", "XNAS", "BBG000BJL314"), "LQD": ("etf", "ARCX", "BBG000BBVCY4"),
    "GLD": ("commodity_trust", "ARCX", "BBG000CRGBW9"),
}


@pytest.mark.unit
def test_the_production_list_is_pinned():
    assert ss.active_list() is ss.PRODUCTION_LIST
    assert ss.PRODUCTION_LIST.version == ss.LIST_VERSION
    assert ss.entries_digest(ss.PRODUCTION_LIST) == PINNED[ss.LIST_VERSION]


@pytest.mark.unit
def test_the_nine_entries():
    entries = {e.ticker: e for e in ss.PRODUCTION_LIST.entries}
    assert set(entries) == set(EXPECTED)
    for ticker, (issue_type, venue, figi) in EXPECTED.items():
        entry = entries[ticker]
        assert (entry.issue_type, entry.venue, entry.issue_id) == (issue_type, venue, figi)
        assert entry.issue_id_type == "FIGI" and re.fullmatch(r"BBG[0-9A-Z]{9}", entry.issue_id)
        assert entry.currency == "USD" and entry.issue_type in ss.ISSUE_TYPES
        assert (entry.valid_from, entry.valid_to, entry.verified_on) == ("2026-12-08", "2027-12-31", "2026-12-08")
        assert len(entry.sources) == 3
        assert any("nasdaqtraded.txt" in s for s in entry.sources)
        assert any("Issuer product page" in s for s in entry.sources)
        assert any(f"figi {figi}" in s and "2026-12-08" in s for s in entry.sources)


@pytest.mark.unit
@pytest.mark.parametrize("ticker", sorted(EXPECTED))
def test_no_entry_has_a_data_layer_alias(ticker):
    assert normalize_symbol(ticker) == ticker


@pytest.mark.unit
def test_find_entry_uses_the_date_range():
    assert ss.find_entry("SPY", "2026-12-08").ticker == "SPY"
    assert ss.find_entry("SPY", "2027-12-31").ticker == "SPY"
    assert ss.find_entry("SPY", "2026-12-07") is None
    assert ss.find_entry("SPY", "2028-01-01") is None
    assert ss.find_entry("NVDA", "2026-12-08") is None
    assert ss.find_entry("SPY", "not a date") is None


@pytest.mark.unit
def test_ranges_of_one_ticker_do_not_overlap():
    entries = sorted(ss.PRODUCTION_LIST.entries, key=lambda e: (e.ticker, e.valid_from))
    for a, b in zip(entries, entries[1:], strict=False):
        assert a.ticker != b.ticker or a.valid_to < b.valid_from


@pytest.mark.unit
@pytest.mark.parametrize("ticker, asset_type, status, identity", [
    ("SPY", "stock", "listed", "listed"),
    ("NVDA", "stock", "not_supported", "not_supported"),
    ("WTI", "stock", "alias_conflict", "unproven"),
    ("GOLD", "stock", "alias_conflict", "unproven"),
    ("SPX", "stock", "alias_conflict", "unproven"),
    ("SPY", "crypto", "asset_type_not_stock", "unproven"),
])
def test_instrument_status(ticker, asset_type, status, identity):
    assert ss.instrument_status(ticker, asset_type, "2026-12-08")[0] == status
    instrument = ss.instrument_object(ticker, asset_type, "2026-12-08")
    assert instrument["identity"] == identity != "verified"
    assert instrument["list_version"] == ss.LIST_VERSION and instrument["asset_type"] == asset_type
    assert ("issue_id" in instrument) is (status == "listed")


@pytest.mark.unit
def test_the_synthetic_list_is_not_in_the_package():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("tradingagents.dataflows.synthetic_securities")
    assert not any(e.ticker.startswith("ZZT") for e in ss.PRODUCTION_LIST.entries)


@pytest.mark.unit
def test_a_test_can_swap_in_the_synthetic_list(monkeypatch):
    from tests.support import synthetic_securities

    synthetic_securities.use(monkeypatch)
    assert ss.active_list().version == "test-1"
    assert ss.find_entry("ZZTA", "2021-06-01").venue == "ARCX"
    assert ss.find_entry("SPY", "2026-12-08") is None
