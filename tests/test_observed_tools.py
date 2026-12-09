"""The snapshot capture at the market analyst's tool call (trada-0002, tests T28 and T25).

The real ``load_ohlcv`` and ``build_verified_market_snapshot`` run; only the
Yahoo download and the clock are scripted.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from tests import decision_sample_run as sample
from tradingagents.agents import observed_tools as ot, tools as upstream_tools
from tradingagents.dataflows import acquisition, price_observation as po, us_sessions
from tradingagents.dataflows.config import get_config, set_config
from tradingagents.dataflows.vendors.yahoo import ohlcv

TRADE = "2026-12-09"


def at(text: str) -> datetime:
    return po.parse_time(text)


class Yahoo(sample.ScriptedYahoo):
    close = sample.CLOSE

    def history(self, **kwargs):
        Yahoo.downloads.append(self.symbol)
        return sample.price_rows(Yahoo.close, end=TRADE)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A private cache directory, a scripted download and a settable clock."""
    saved = get_config()
    set_config({"data_cache_dir": str(tmp_path / "cache")})
    Yahoo.downloads = []
    Yahoo.close = sample.CLOSE
    monkeypatch.setattr(ohlcv.yf, "Ticker", Yahoo)
    clock = {"clock": sample.Clock(at("2026-12-09T21:40:00Z"))}
    monkeypatch.setattr(us_sessions, "utcnow", lambda: clock["clock"]())

    def set_clock(text):
        clock["clock"] = sample.Clock(at(text))

    yield set_clock, tmp_path / "cache" / "SPY-YFin-data.csv"
    set_config(saved)


def capture(curr_date=TRADE, trade_date=TRADE, symbol="SPY"):
    return ot.capture(symbol=symbol, curr_date=curr_date, look_back_days=30, trade_date=trade_date)


def check(record, trade_date=TRADE):
    obs = po.select_observation([record], trade_date)
    decided = at(record["captured_at"]) + timedelta(seconds=1)
    return po.check_observation(obs, ticker="SPY", trade_date=trade_date, as_of=po.evidence_cutoff(trade_date, decided),
                                decided_at=decided, generated_at=decided + timedelta(seconds=1))


@pytest.mark.unit
def test_the_record_holds_the_row_and_number_of_the_text(env):
    text, record = capture()
    expected_text = upstream_tools.get_verified_market_snapshot.func(
        symbol="SPY", curr_date=TRADE, look_back_days=30, trade_date=TRADE)
    assert text == expected_text                         # the analyst sees the upstream text unchanged
    parsed = po.parse_snapshot(text)
    assert (record["session_date"], record["price"]) == (parsed["session_date"], parsed["price"])
    assert (record["session_date"], record["price"], record["served_date"]) == (TRADE, sample.CLOSE, TRADE)
    assert set(record) == po.RECORD_KEYS
    assert record["status"] == "ok" and record["vendor"] == "yfinance"
    assert record["issue_id"] == "BBG000BDTF76" and record["list_version"] == "2026-12-08.1"
    assert record["price_vendor_chains"] == {"get_stock_data": "yfinance", "get_indicators": "yfinance"}
    assert len(record["capture_id"]) == 32


@pytest.mark.unit
def test_a_fresh_fetch_is_dated_by_the_time_before_its_request(env):
    set_clock, data_file = env
    set_clock("2026-12-09T21:40:00Z")
    _, record = capture()
    assert Yahoo.downloads == ["SPY"] and data_file.exists()
    assert record["acquisition"] == "fresh_fetch"
    # Clock reads: t_before 21:40:00, fetch start 21:40:01, t_after after it.
    assert record["acquired_at"] == "2026-12-09T21:40:01Z"
    assert at(record["acquired_at"]) < at(record["captured_at"])
    assert check(record) == []


@pytest.mark.unit
def test_a_cache_hit_keeps_the_time_of_the_fetch_that_wrote_it(env, monkeypatch):
    set_clock, _ = env
    set_clock("2026-12-09T21:25:00Z")                    # 16:25 New York: a provisional bar
    _, first = capture()
    monkeypatch.setattr(ohlcv, "_cache_is_fresh", lambda *a: True)
    set_clock("2026-12-09T21:40:00Z")                    # 16:40, served from the cache
    _, record = capture()
    assert Yahoo.downloads == ["SPY"]
    assert (record["acquisition"], record["acquired_at"]) == ("cache_generation", first["acquired_at"])
    assert check(record) == ["observation_before_floor"]


@pytest.mark.unit
def test_cache_replaced_during_the_call(env, monkeypatch):
    """SME case: the analyst reads 100.5 fetched at 16:25; a newer file replaces it before the call returns."""
    set_clock, data_file = env
    set_clock("2026-12-09T21:25:00Z")
    capture()
    monkeypatch.setattr(ohlcv, "_cache_is_fresh", lambda *a: True)
    real_read = pd.read_csv

    def read_then_replace(*args, **kwargs):
        frame = real_read(*args, **kwargs)
        newer = data_file.with_suffix(".new")
        sample.price_rows(101.0, end=TRADE).reset_index().to_csv(newer, index=False)
        os.replace(newer, data_file)                     # written at 16:38 by someone else
        return frame

    monkeypatch.setattr(ohlcv.pd, "read_csv", read_then_replace)
    set_clock("2026-12-09T21:38:01Z")
    _, record = capture()
    assert record["price"] == sample.CLOSE
    assert record["acquired_at"] == "2026-12-09T21:25:01Z"   # the data read, not the file now in place
    assert check(record) == ["observation_before_floor"]


@pytest.mark.unit
def test_a_cache_file_of_unknown_origin_has_no_acquisition_time(env, monkeypatch):
    """Missing timestamp: no fetch of this process wrote the generation that was read."""
    _, data_file = env
    data_file.parent.mkdir(parents=True)
    sample.price_rows(end=TRADE).reset_index().to_csv(data_file, index=False)
    monkeypatch.setattr(ohlcv, "_cache_is_fresh", lambda *a: True)
    _, record = capture()
    assert Yahoo.downloads == []
    assert (record["acquired_at"], record["acquisition"]) == (None, "unknown")
    assert check(record) == ["acquisition_unproven"]
    assert po.reasons_for(check(record)) == ["evidence_reference_mismatch"]


@pytest.mark.unit
def test_a_future_fetch_time_is_refused(env, monkeypatch):
    set_clock, data_file = env
    set_clock("2026-12-09T21:40:00Z")
    capture()
    acquisition.remember_written(data_file, at("2026-12-10T12:00:00Z"))
    monkeypatch.setattr(ohlcv, "_cache_is_fresh", lambda *a: True)
    _, record = capture()
    assert (record["acquired_at"], record["acquisition"]) == (None, "future")
    assert check(record) == ["acquisition_unproven"]


@pytest.mark.unit
@pytest.mark.parametrize("events, expected", [
    ([], (None, "unknown")),
    ([{"kind": "fresh_fetch", "started_at": at("2026-12-09T21:40:01Z")}] * 2, (None, "ambiguous")),
    ([{"kind": "cache", "started_at": None}], (None, "unknown")),
    ([{"kind": "cache", "started_at": datetime(2026, 12, 9, 21, 30)}], (None, "unknown")),     # naive
    ([{"kind": "cache", "started_at": at("2026-12-09T21:50:00Z")}], (None, "future")),
    ([{"kind": "fresh_fetch", "started_at": at("2026-12-09T21:39:00Z")}], (None, "inconsistent")),
    ([{"kind": "other", "started_at": at("2026-12-09T21:40:01Z")}], (None, "unknown")),
    ([{"kind": "fresh_fetch", "started_at": at("2026-12-09T21:40:01Z")}],
     (at("2026-12-09T21:40:01Z"), "fresh_fetch")),
    ([{"kind": "cache", "started_at": at("2026-12-09T21:35:00Z")}], (at("2026-12-09T21:35:00Z"), "cache_generation")),
    ([{"kind": "cache", "started_at": at("2026-12-09T21:35:00Z"), "changed": True}], (None, "changed")),
])
def test_acquisition_time(events, expected):
    assert ot.acquisition_time(events, at("2026-12-09T21:40:00Z"), at("2026-12-09T21:40:02Z")) == expected


@pytest.mark.unit
def test_loads_outside_a_capture_report_nothing(env):
    ohlcv.load_ohlcv("SPY", TRADE)            # no listener: no error, no event
    with acquisition.listen() as events:
        pass
    assert events == []


@pytest.mark.unit
def test_no_data_and_an_earlier_date(env, monkeypatch):
    _, record = capture(curr_date="2026-12-08")
    assert record["served_date"] == "2026-12-08" and record["trade_date"] == TRADE
    assert po.select_observation([record], TRADE)["status"] == "date_not_trade_date"

    def no_rows(self, **kwargs):
        return pd.DataFrame()

    monkeypatch.setattr(Yahoo, "history", no_rows)
    set_config({"data_cache_dir": str(get_config()["data_cache_dir"]) + "-empty"})
    text, record = capture()
    assert text.startswith(("NO_DATA_AVAILABLE", "DATA_UNAVAILABLE"))
    assert record["status"] == "no_data"
    assert po.select_observation([record], TRADE)["status"] == "no_data"


@pytest.mark.unit
def test_two_calls(env, monkeypatch):
    _, a = capture()
    _, b = capture()
    same = po.select_observation([a, b], TRADE)
    assert (same["status"], same["calls"], same["capture_id"]) == ("ok", 2, b["capture_id"])
    assert a["capture_id"] != b["capture_id"]
    assert po.select_observation([a, dict(b, price=101.0)], TRADE)["status"] == "conflict"


@pytest.mark.unit
def test_the_wrapper_calls_the_upstream_function_once_per_call(env, monkeypatch):
    calls = []
    real = upstream_tools.build_verified_market_snapshot

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(upstream_tools, "build_verified_market_snapshot", counted)
    message = ot.observed_market_snapshot.invoke({
        "type": "tool_call", "id": "call_1", "name": po.TOOL,
        "args": {"symbol": "SPY", "curr_date": TRADE, "trade_date": TRADE}})
    assert len(calls) == 1
    assert isinstance(message, ToolMessage) and message.name == po.TOOL
    assert message.content == real("SPY", TRADE, 30)
    assert message.artifact["status"] == "ok"                  # the model sees only the content
    assert ot.observed_market_snapshot.name == upstream_tools.get_verified_market_snapshot.name
    assert ot.observed_market_snapshot.args == upstream_tools.get_verified_market_snapshot.args
    assert Yahoo.downloads == ["SPY"]                          # no second price request


@pytest.mark.unit
def test_observation_update():
    record = {**dict.fromkeys(po.RECORD_KEYS), "status": "ok"}
    message = ToolMessage(content="x", tool_call_id="1", name=po.TOOL, artifact=record)
    assert ot.observation_update([message], AIMessage(content="", tool_calls=[
        {"name": po.TOOL, "args": {}, "id": "2"}])) == {}
    assert ot.observation_update([], AIMessage(content="report"))["price_observation"]["status"] == "missing"
    other = ToolMessage(content="x", tool_call_id="3", name="get_stock_data", artifact=record)
    assert ot.observation_update([other], AIMessage(content="r"))["price_observation"]["status"] == "missing"
    bad = ToolMessage(content="x", tool_call_id="4", name=po.TOOL, artifact="text")
    assert ot.observation_update([bad], AIMessage(content="r"))["price_observation"]["status"] == "unparseable"


@pytest.mark.unit
def test_the_chain_is_read_from_the_router(env):
    saved = get_config()
    set_config({"data_vendors": {**saved["data_vendors"], "core_stock_apis": "yfinance,alpha_vantage"}})
    try:
        _, record = capture()
    finally:
        set_config(saved)
    assert record["price_vendor_chains"]["get_stock_data"] == "yfinance,alpha_vantage"
    assert check(record) == ["vendor_chain_not_yahoo_only"]


@pytest.mark.unit
def test_now_is_utc():
    assert us_sessions.utcnow().tzinfo is not None
    assert abs(us_sessions.utcnow() - datetime.now(UTC)) < timedelta(seconds=5)


# Round 2, item 1: in-place changes during the read.

class _Handle:
    """An open handle whose first read runs ``before_read`` (another writer)."""

    def __init__(self, handle, before_read):
        self.handle, self.before_read = handle, before_read

    def fileno(self):
        return self.handle.fileno()

    def read(self, *args):
        self.before_read()
        return self.handle.read(*args)


def _during_read(monkeypatch, action):
    real = acquisition.read_cache
    monkeypatch.setattr(acquisition, "read_cache", lambda handle, path: real(_Handle(handle, action), path))


def _rewrite_in_place(data_file, close, keep_mtime=False):
    stat = os.stat(data_file)
    text = sample.price_rows(close, end=TRADE).reset_index().to_csv(index=False)
    with open(data_file, "r+", encoding="utf-8") as handle:     # same inode, no rename
        handle.write(text)
        handle.truncate()
    if keep_mtime:
        os.utime(data_file, ns=(stat.st_atime_ns, stat.st_mtime_ns))


@pytest.fixture
def registered(env, monkeypatch):
    """A cache file written by a fetch of this process at 21:35:01Z; later reads are cache hits."""
    set_clock, data_file = env
    set_clock("2026-12-09T21:35:00Z")
    _, first = capture()
    assert first["acquired_at"] == "2026-12-09T21:35:01Z"
    monkeypatch.setattr(ohlcv, "_cache_is_fresh", lambda *a: True)
    set_clock("2026-12-09T21:40:00Z")
    return data_file


@pytest.mark.unit
@pytest.mark.parametrize("keep_mtime", [False, True])
def test_an_in_place_refresh_during_the_read_is_undated(registered, monkeypatch, keep_mtime):
    """Review 2 finding 1: the close changed from 100.5 to 101.5 between fstat and read."""
    _during_read(monkeypatch, lambda: _rewrite_in_place(registered, 101.5, keep_mtime))
    _, record = capture()
    assert record["price"] == 101.5
    assert (record["acquired_at"], record["acquisition"]) == (None, "changed")
    assert check(record) == ["acquisition_unproven"]


@pytest.mark.unit
def test_an_in_place_restore_of_older_rows_is_undated(env, monkeypatch):
    """SME finding 1: the registered file held 101 fetched at 16:37:01; a writer put back 100 in place."""
    set_clock, data_file = env
    Yahoo.close = 101.0
    set_clock("2026-12-09T21:37:00Z")
    capture()
    monkeypatch.setattr(ohlcv, "_cache_is_fresh", lambda *a: True)
    _during_read(monkeypatch, lambda: _rewrite_in_place(data_file, 100.0))
    set_clock("2026-12-09T21:40:00Z")
    _, record = capture()
    assert record["price"] == 100.0 and record["acquired_at"] is None
    assert check(record) == ["acquisition_unproven"]


@pytest.mark.unit
def test_an_in_place_change_before_the_read_is_undated(registered):
    """Bytes that no fetch of this process wrote have no fetch time, even when the read is stable."""
    _rewrite_in_place(registered, 101.5, keep_mtime=True)
    _, record = capture()
    assert record["price"] == 101.5
    assert (record["acquired_at"], record["acquisition"]) == (None, "unknown")
    assert check(record) == ["acquisition_unproven"]


@pytest.mark.unit
def test_a_pathname_removed_after_the_read(registered, monkeypatch):
    """Review 2 finding 1: no FileNotFoundError, and the read is undated."""
    real_read = _Handle.read

    def read_then_remove(self, *args):
        data = real_read(self, *args)
        os.unlink(registered)
        return data

    monkeypatch.setattr(_Handle, "read", read_then_remove)
    _during_read(monkeypatch, lambda: None)
    _, record = capture()
    assert record["price"] == sample.CLOSE
    assert (record["acquired_at"], record["acquisition"]) == (None, "changed")
    assert check(record) == ["acquisition_unproven"]


@pytest.mark.unit
def test_freshness_uses_the_generation_that_was_read(env, monkeypatch):
    """The freshness decision gets the read handle's modification time, not the path's."""
    set_clock, data_file = env
    capture()
    seen = []
    monkeypatch.setattr(ohlcv, "_cache_is_fresh", lambda f, a, n, written_at=None: seen.append(written_at) or True)
    stat = os.stat(data_file)
    capture()
    assert seen == [stat.st_mtime]


@pytest.mark.unit
def test_a_call_whose_end_precedes_its_start_is_refused(registered, monkeypatch):
    """Review 2 finding 1: a reversed clock around a cache hit."""
    times = iter([at("2026-12-09T21:40:00Z"), at("2026-12-09T21:39:00Z")])
    monkeypatch.setattr(us_sessions, "utcnow", lambda: next(times))
    _, record = capture()
    assert (record["acquired_at"], record["acquisition"]) == (None, "inconsistent")
