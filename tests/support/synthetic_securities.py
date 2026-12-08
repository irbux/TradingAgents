"""A synthetic supported list for tests on dates before the production list starts.

It holds no real ticker. A test uses it through the ``synthetic_list`` fixture
pattern: ``use(monkeypatch)`` makes ``active_list()`` return it for 1 test.
"""

from __future__ import annotations

from tradingagents.dataflows import supported_securities as ss

SYNTHETIC_VERSION = "test-1"


def _entry(ticker, venue, figi, valid_from="2020-01-01", valid_to="2035-12-31", name=None):
    return ss.SecurityEntry(
        ticker=ticker, issue_name=name or f"Synthetic {ticker} Test Fund", issue_type="etf", venue=venue,
        venue_name=venue, currency="USD", issue_id=figi, issue_id_type="FIGI", valid_from=valid_from,
        valid_to=valid_to, sources=("synthetic test entry",), verified_on="2020-01-01")


SYNTHETIC_LIST = ss.SecurityList(SYNTHETIC_VERSION, (
    _entry("ZZTA", "ARCX", "BBGTEST0000A"),
    _entry("ZZTB", "XNAS", "BBGTEST0000B"),
))

# A reused ticker: 2 adjacent issues under 1 symbol (SME finding 3).
REUSED_LIST = ss.SecurityList("test-reused-1", (
    _entry("ZZTC", "ARCX", "BBGTESTOLD0C", valid_to="2026-12-07", name="Old ZZTC issue"),
    _entry("ZZTC", "ARCX", "BBGTESTNEW0C", valid_from="2026-12-08", name="New ZZTC issue"),
))


def use(monkeypatch, security_list=SYNTHETIC_LIST):
    monkeypatch.setattr(ss, "_ACTIVE_LIST", security_list)
    return security_list
