"""The observation rule and its helpers (trada-0002, tests T8, T9, T11, T27)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from tests.support import decision_states as ds, synthetic_securities
from tradingagents.dataflows import price_observation as po, us_sessions

DECIDED = ds.DECIDED


def check(obs, *, ticker=ds.TICKER, trade_date=ds.TRADE_DATE, as_of=DECIDED, decided_at=DECIDED,
          generated_at="2026-12-08T22:00:10Z"):
    return po.check_observation(obs, ticker=ticker, trade_date=trade_date, as_of=as_of,
                                decided_at=decided_at, generated_at=generated_at)


def at(text: str) -> datetime:
    return po.parse_time(text)


def observed(ticker, trade_date, session_date, acquired, captured, served=None, list_=None):
    """An observation and the times of a check that follows it by 1 second."""
    from datetime import date

    issue = (list_ or synthetic_securities.SYNTHETIC_LIST).entries
    day = date.fromisoformat(session_date)
    figi = next((e.issue_id for e in issue if e.ticker == ticker and e.valid_on(day)), None)
    obs = ds.observation(requested_symbol=ticker, vendor_symbol=ticker, trade_date=trade_date,
                         served_date=served or trade_date, session_date=session_date, acquired_at=acquired,
                         captured_at=captured, issue_id=figi,
                         list_version=(list_ or synthetic_securities.SYNTHETIC_LIST).version)
    decided = at(captured) + timedelta(seconds=1)
    return obs, {"ticker": ticker, "trade_date": trade_date, "decided_at": decided,
                     "as_of": po.evidence_cutoff(trade_date, decided), "generated_at": decided + timedelta(seconds=1)}


@pytest.mark.unit
def test_the_valid_observation_has_no_violation():
    assert check(ds.observation()) == []


# T27: 1 case for each of O1 to O12; each gives its code and no other.

@pytest.mark.unit
@pytest.mark.parametrize("obs, code", [
    (None, "observation_missing"),
    ({}, "observation_missing"),
    ({"status": "missing"}, "observation_missing"),
    (ds.observation(status="no_data"), "observation_no_data"),
    (ds.observation(status="unparseable"), "observation_unparseable"),
    (ds.observation(status="conflict"), "observation_conflict"),
    (ds.observation(status="date_not_trade_date"), "observation_date_not_trade_date"),
    (ds.observation(extra=1), "observation_malformed"),
    ({k: v for k, v in ds.observation().items() if k != "basis"}, "observation_malformed"),
    (ds.observation(price="100.5"), "observation_malformed"),
    (ds.observation(price=True), "observation_malformed"),
    (ds.observation(vendor="alpha_vantage"), "observation_malformed"),
    (ds.observation(basis="as_traded"), "observation_malformed"),
    (ds.observation(version=2), "observation_malformed"),
    (ds.observation(tool="get_stock_data"), "observation_malformed"),
    (ds.observation(calls=0), "observation_malformed"),
    (ds.observation(captured_at="2026-12-08 22:00:02"), "observation_malformed"),
])
def test_o1_shape_and_status(obs, code):
    assert check(obs) == [code]


@pytest.mark.unit
@pytest.mark.parametrize("change, code", [
    ({"requested_symbol": "QQQ"}, "symbol_differs"),                    # O2
    ({"vendor_symbol": "SPY.X"}, "symbol_differs"),
    ({"served_date": "2026-12-07"}, "date_differs"),                    # O3
    ({"trade_date": "2026-12-09"}, "date_differs"),
    ({"list_version": "2025-01-01.1"}, "list_differs"),                 # O4
    ({"issue_id": "BBG000BJL314"}, "list_differs"),                     # TLT's FIGI in a SPY observation
    ({"price": -1.0}, "bad_price"),                                     # O5
    ({"price": float("nan")}, "bad_price"),
    ({"price": float("inf")}, "bad_price"),
    ({"price_vendor_chains": {"get_stock_data": "yfinance,alpha_vantage", "get_indicators": "yfinance"}},
     "vendor_chain_not_yahoo_only"),                                    # O6
    ({"price_vendor_chains": {"get_stock_data": "yfinance", "get_indicators": "default"}},
     "vendor_chain_not_yahoo_only"),
    ({"price_vendor_chains": {"get_stock_data": "alpha_vantage", "get_indicators": "yfinance"}},
     "vendor_chain_not_yahoo_only"),
    ({"price_vendor_chains": {"get_stock_data": "yfinance"}}, "vendor_chain_not_yahoo_only"),
    ({"acquired_at": "2026-12-08T21:10:00Z"}, "observation_before_floor"),  # O7: 10 minutes after the close
    ({"acquired_at": "2026-12-08T21:29:59Z"}, "observation_before_floor"),
    ({"acquired_at": None, "acquisition": "unknown"}, "acquisition_unproven"),
    ({"acquired_at": None, "acquisition": "future"}, "acquisition_unproven"),
    ({"acquisition": "ambiguous"}, "acquisition_unproven"),
    ({"acquired_at": "2026-12-08T22:00:02.500000Z"}, "time_order"),    # O9: fetched after the capture
])
def test_each_rule_gives_its_code_and_no_other(change, code):
    assert check(ds.observation(**change)) == [code]


@pytest.mark.unit
def test_o4_not_supported():
    obs = ds.observation(requested_symbol="NVDA", vendor_symbol="NVDA", list_version=None, issue_id=None)
    assert check(obs, ticker="NVDA") == ["not_supported"]


@pytest.mark.unit
def test_o4_a_reused_ticker_needs_one_issue_for_session_and_trade_date(monkeypatch):
    """Adjacent entries of 1 ticker: both dated lookups succeed, for different issues."""
    reused = synthetic_securities.use(monkeypatch, synthetic_securities.REUSED_LIST)
    # Trade date on a Saturday-free path: trade 2026-12-08 (new issue), session 2026-12-07 (old issue).
    obs, times = observed("ZZTC", "2026-12-08", "2026-12-07", "2026-12-08T20:00:00Z", "2026-12-08T20:00:01Z",
                          list_=reused)
    assert obs["issue_id"] == "BBGTESTOLD0C"
    assert "list_differs" in po.check_observation(obs, **times)
    # The observation claims the trade-date issue instead: its session's entry differs.
    obs["issue_id"] = "BBGTESTNEW0C"
    assert "list_differs" in po.check_observation(obs, **times)


@pytest.mark.unit
def test_o5_bad_session(monkeypatch):
    synthetic_securities.use(monkeypatch)
    obs, times = observed("ZZTA", "2026-12-08", "2026-12-06", "2026-12-08T22:00:01Z", "2026-12-08T22:00:02Z")
    assert po.check_observation(obs, **times) == ["bad_session"]


@pytest.mark.unit
def test_o8_window_end():
    obs = ds.observation(captured_at="2026-12-09T21:30:00Z")
    decided = "2026-12-09T21:31:00Z"
    assert check(obs, decided_at=decided, as_of="2026-12-09T04:59:59Z",
                 generated_at="2026-12-09T21:31:01Z") == ["not_contemporaneous"]


@pytest.mark.unit
@pytest.mark.parametrize("as_of", ["2026-12-08T22:00:04Z", "2026-12-08T17:00:03-05:00:00", "2026-12-09T04:59:59Z"])
def test_o10_cutoff(as_of):
    assert check(ds.observation(), as_of=as_of) == ["cutoff_differs"]


@pytest.mark.unit
def test_o9_generated_before_decided():
    assert check(ds.observation(), generated_at="2026-12-08T22:00:02Z") == ["time_order"]


@pytest.mark.unit
def test_o11_an_older_session_in_the_right_time_order(monkeypatch):
    synthetic_securities.use(monkeypatch)
    obs, times = observed("ZZTA", "2026-12-08", "2026-12-07", "2026-12-08T20:00:00Z", "2026-12-08T20:00:01Z")
    assert po.check_observation(obs, **times) == []          # 15:00 New York: 2026-12-07 is current
    times["decided_at"] = at(ds.DECIDED)
    times["as_of"] = at(ds.DECIDED)
    times["generated_at"] = at(ds.DECIDED) + timedelta(seconds=1)
    assert po.check_observation(obs, **times) == ["not_current_at_cutoff"]
    assert po.reasons_for(["not_current_at_cutoff"]) == ["price_basis_unproven"]


@pytest.mark.unit
def test_o12_calendar_unavailable(monkeypatch):
    monkeypatch.setattr(us_sessions, "is_session", lambda day: None)
    assert check(ds.observation()) == ["calendar_unavailable"]


@pytest.mark.unit
def test_times_with_another_offset_name_the_same_instants():
    obs = ds.observation(acquired_at="2026-12-08T17:00:01-05:00", captured_at="2026-12-08T17:00:02-05:00")
    assert check(obs, as_of="2026-12-08T17:00:03-05:00", decided_at="2026-12-08T17:00:03-05:00") == []


@pytest.mark.unit
def test_reason_map():
    assert po.reasons_for(["not_supported"]) == ["instrument_not_supported"]
    assert po.reasons_for(["not_contemporaneous", "not_current_at_cutoff"]) == ["price_basis_unproven"]
    for code in ("observation_missing", "symbol_differs", "date_differs", "list_differs", "bad_price",
                 "bad_session", "vendor_chain_not_yahoo_only", "acquisition_unproven", "observation_before_floor",
                 "time_order", "cutoff_differs", "calendar_unavailable"):
        assert po.reasons_for([code]) == ["evidence_reference_mismatch"]


# T8: the table of section 6.5, 1 case for each row (New York times).

ROWS = [
    # trade date, session, acquired (UTC), captured (UTC), expected codes
    ("2026-12-08", "2026-12-08", "2026-12-08T22:00:00Z", "2026-12-08T22:00:01Z", []),       # Tue 17:00
    ("2026-12-08", "2026-12-08", "2026-12-09T13:00:00Z", "2026-12-09T13:00:01Z", []),       # Wed 08:00
    ("2026-12-08", "2026-12-08", "2026-12-09T15:00:00Z", "2026-12-09T15:00:01Z", []),       # Wed 10:00
    ("2026-12-09", "2026-12-09", "2026-12-09T15:00:00Z", "2026-12-09T15:00:01Z", ["observation_before_floor"]),
    ("2026-12-09", "2026-12-09", "2026-12-09T21:25:00Z", "2026-12-09T21:40:00Z", ["observation_before_floor"]),
    ("2026-12-09", "2026-12-09", "2026-12-09T21:40:00Z", "2026-12-09T21:40:01Z", []),       # fetched 16:40
    ("2026-12-08", "2026-12-08", "2026-12-09T21:45:00Z", "2026-12-09T21:45:01Z", ["not_contemporaneous"]),
    ("2026-12-11", "2026-12-11", "2026-12-13T15:00:00Z", "2026-12-13T15:00:01Z", []),       # Sunday
    ("2026-12-13", "2026-12-11", "2026-12-13T15:00:00Z", "2026-12-13T15:00:01Z", []),
    ("2026-12-08", "2026-12-08", "2026-12-20T15:00:00Z", "2026-12-20T15:00:01Z", ["not_contemporaneous"]),
]


@pytest.mark.unit
@pytest.mark.parametrize("trade_date, session, acquired, captured, expected", ROWS)
def test_capture_window_table(trade_date, session, acquired, captured, expected):
    from tradingagents.dataflows.supported_securities import PRODUCTION_LIST

    obs, times = observed("SPY", trade_date, session, acquired, captured, list_=PRODUCTION_LIST)
    assert po.check_observation(obs, **times) == expected


# T9: early close and holiday, on the synthetic list.

@pytest.mark.unit
@pytest.mark.parametrize("acquired, expected", [("2026-11-27T18:29:00Z", ["observation_before_floor"]),
                                                ("2026-11-27T18:31:00Z", [])])
def test_early_close_floor(monkeypatch, acquired, expected):
    synthetic_securities.use(monkeypatch)
    obs, times = observed("ZZTA", "2026-11-27", "2026-11-27", acquired, "2026-11-27T18:31:30Z")
    assert po.check_observation(obs, **times) == expected


@pytest.mark.unit
def test_holiday_trade_date(monkeypatch):
    synthetic_securities.use(monkeypatch)
    obs, times = observed("ZZTA", "2026-11-26", "2026-11-25", "2026-11-26T15:00:00Z", "2026-11-26T15:00:01Z")
    assert po.check_observation(obs, **times) == []
    obs, times = observed("ZZTA", "2026-11-26", "2026-11-25", "2026-11-27T18:31:00Z", "2026-11-27T18:31:01Z")
    assert po.check_observation(obs, **times) == ["not_contemporaneous"]


# Helpers.

@pytest.mark.unit
def test_keep_first():
    assert po.keep_first({}, {"a": 1}) == {"a": 1}
    assert po.keep_first(None, {"a": 1}) == {"a": 1}
    assert po.keep_first({"a": 1}, {"a": 2}) == {"a": 1}
    assert po.keep_first({"a": 1}, {}) == {"a": 1}


@pytest.mark.unit
@pytest.mark.parametrize("text", ["2026-12-08T22:00:00Z", "2026-12-08T22:00:00.5+01:00", "2026-12-08T17:00:00-05:00"])
def test_parse_time_accepts(text):
    assert po.parse_time(text).tzinfo is not None


@pytest.mark.unit
@pytest.mark.parametrize("text", ["2026-12-08T22:00:00+00:60", "2026-12-08T22:00:00+24:00", "2026-13-08T22:00:00Z",
                                  "2026-02-30T22:00:00Z", "2026-12-08 22:00:00Z", "2026-12-08T22:00:00", None, 5])
def test_parse_time_refuses(text):
    assert po.parse_time(text) is None


@pytest.mark.unit
def test_evidence_cutoff():
    assert po.evidence_cutoff("2026-12-08", at("2026-12-08T22:00:03Z")) == at("2026-12-08T22:00:03Z")
    assert po.evidence_cutoff("2026-12-08", at("2026-12-10T15:00:00Z")) == datetime(2026, 12, 9, 4, 59, 59,
                                                                                     tzinfo=UTC)


@pytest.mark.unit
def test_selection():
    ok = ds.observation()
    del ok["calls"]
    other = dict(ok, price=101.0, capture_id=ds.OTHER_CAPTURE_ID)
    earlier = dict(ok, served_date="2026-12-07")
    assert po.select_observation([])["status"] == "missing"
    assert po.select_observation([{"status": "no_data"}])["status"] == "no_data"
    assert po.select_observation([{"status": "unparseable"}])["status"] == "unparseable"
    assert po.select_observation([earlier])["status"] == "date_not_trade_date"
    assert po.select_observation([ok, other])["status"] == "conflict"
    same = po.select_observation([ok, dict(ok, capture_id=ds.OTHER_CAPTURE_ID)])
    assert same["status"] == "ok" and same["calls"] == 2 and same["capture_id"] == ds.OTHER_CAPTURE_ID
    assert po.select_observation([earlier, ok])["calls"] == 1
