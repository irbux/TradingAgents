"""The decision file writer (trada-0002, tests T14, T17, T29, T31)."""

from __future__ import annotations

import json
import os

import pytest

from tests.support import decision_states as ds
from tradingagents.decision import record as rec
from tradingagents.decision.record import DecisionContractError, build_decision_record
from tradingagents.decision.writer import write_decision_file


def built(final=None):
    return build_decision_record(final or ds.state(), now=ds.NOW)


def incomplete_dict() -> dict:
    return built(ds.state(obs={})).as_dict()


def listing(directory):
    return sorted(p.name for p in directory.iterdir()) if directory.exists() else []


@pytest.mark.unit
def test_the_file_is_named_by_ticker_and_date_and_holds_the_record(tmp_path):
    record = built()
    path = write_decision_file(record, tmp_path / "decisions")
    assert path.name == "SPY_2026-12-08.json"
    assert json.loads(path.read_text(encoding="utf-8")) == record.as_dict()
    assert listing(tmp_path / "decisions") == ["SPY_2026-12-08.json"]


@pytest.mark.unit
def test_a_second_write_replaces_the_file_and_leaves_no_temporary_file(tmp_path):
    first = write_decision_file(built(), tmp_path)
    second_record = built()
    second = write_decision_file(second_record, tmp_path)
    assert first == second
    assert json.loads(second.read_text())["run_id"] == second_record["run_id"]
    assert listing(tmp_path) == ["SPY_2026-12-08.json"]


@pytest.mark.unit
def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        write_decision_file(built(), tmp_path)
    assert listing(tmp_path) == []


# T31: direct writes.

@pytest.mark.unit
@pytest.mark.parametrize("make", [lambda: built().as_dict(), lambda: built(ds.state("Hold")).as_dict(),
                                  lambda: built(ds.state("Sell", fields={"price_target": 80.0})).as_dict()])
def test_a_plain_complete_dict_is_refused(tmp_path, make):
    data = make()
    assert data["complete"] is True
    with pytest.raises(DecisionContractError, match="plain dict"):
        write_decision_file(data, tmp_path / "d")
    assert not (tmp_path / "d").exists()


@pytest.mark.unit
def test_a_plain_incomplete_dict_with_a_target_is_refused(tmp_path):
    data = built().as_dict()
    data.update(complete=False, incomplete_reasons=["missing_confidence"])
    with pytest.raises(DecisionContractError, match="plain dict"):
        write_decision_file(data, tmp_path)


@pytest.mark.unit
def test_a_plain_incomplete_dict_without_target_is_written(tmp_path):
    data = incomplete_dict()
    assert data["complete"] is False and "target_price" not in data
    assert json.loads(write_decision_file(data, tmp_path).read_text()) == data


@pytest.mark.unit
@pytest.mark.parametrize("change", [{"rating": "Hold", "action": "buy"}, {"confidence": 0.9},
                                    {"official_close_checked": True}, {"ticker": "TLT"}])
def test_a_plain_dict_still_passes_the_producer_rules(tmp_path, change):
    data = incomplete_dict()
    data.update(change)
    with pytest.raises(DecisionContractError):
        write_decision_file(data, tmp_path)


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, "text", 5, ["list"]])
def test_other_types_are_refused(tmp_path, value):
    with pytest.raises(DecisionContractError):
        write_decision_file(value, tmp_path)


# T17: trade_date in the path.

@pytest.mark.unit
@pytest.mark.parametrize("trade_date", ["January", "2026-1-9", "2026-02-30", "../x", "2026-01-09/..", ...])
def test_a_bad_trade_date_creates_nothing(tmp_path, trade_date):
    data = incomplete_dict()
    if trade_date is ...:
        del data["trade_date"]
    else:
        data["trade_date"] = trade_date
    target = tmp_path / "out"
    with pytest.raises(DecisionContractError):
        write_decision_file(data, target)
    assert not target.exists()
    assert listing(tmp_path) == []


# T14 and T29: a rejected write leaves the earlier file as it was.

@pytest.mark.unit
@pytest.mark.parametrize("as_of", ["2026-12-08T22:00:03+00:60", "2026-12-08T22:00:03+24:00", "2026-13-08T22:00:03Z",
                                   "2026-02-30T22:00:03Z", "2026-12-08 22:00:03Z", "2026-12-08"])
def test_a_rejected_rewrite_keeps_the_earlier_file(tmp_path, as_of):
    first = write_decision_file(built(), tmp_path)
    before = first.read_bytes()
    data = incomplete_dict()
    data["as_of"] = as_of
    with pytest.raises(DecisionContractError):
        write_decision_file(data, tmp_path)
    assert first.read_bytes() == before
    assert listing(tmp_path) == ["SPY_2026-12-08.json"]


@pytest.mark.unit
def test_validate_record_agrees_with_parsed_instants():
    data = incomplete_dict()
    data["as_of"] = "2026-12-08T17:00:03-05:00"
    rec.validate_record(data)


class _Graph:
    """A graph double for ``run_and_write``: returns a stored state."""

    def __init__(self, final, tmp_path):
        self.final = final
        self.config = {"results_dir": str(tmp_path / "results")}

    def propagate(self, ticker, trade_date, **kwargs):
        return self.final, "x"

    def run_settings(self):
        return {"analysts": ["market", "social", "news", "fundamentals"]}


@pytest.mark.unit
def test_run_and_write_writes_to_the_default_directory(tmp_path, monkeypatch):
    from tradingagents.dataflows import us_sessions
    from tradingagents.decision.run import run_and_write

    monkeypatch.setattr(us_sessions, "utcnow", lambda: ds.NOW)
    state, record, path = run_and_write(_Graph(ds.state(), tmp_path), "SPY", "2026-12-08")
    assert path == tmp_path / "results" / "decisions" / "SPY_2026-12-08.json"
    assert record["complete"] is True


@pytest.mark.unit
def test_a_rejected_record_raises_and_the_command_exits_non_zero(tmp_path, monkeypatch, capsys):
    from tradingagents.dataflows import us_sessions
    from tradingagents.decision import __main__ as cli, run

    monkeypatch.setattr(us_sessions, "utcnow", lambda: ds.NOW)
    out = tmp_path / "decisions"
    first = write_decision_file(built(), out)
    before = first.read_bytes()

    def reject(record, directory):
        raise DecisionContractError("rejected")

    monkeypatch.setattr(run, "write_decision_file", reject)
    with pytest.raises(DecisionContractError):
        run.run_and_write(_Graph(ds.state(), tmp_path), "SPY", "2026-12-08", out)
    code = cli.main(["--ticker", "SPY", "--date", "2026-12-08", "--out", str(out)],
                    graph_factory=lambda analysts: _Graph(ds.state(), tmp_path))
    printed = capsys.readouterr()
    assert code != 0 and str(out) not in printed.out
    assert first.read_bytes() == before


@pytest.mark.unit
def test_the_command_prints_the_run_id_and_the_path_last(tmp_path, monkeypatch, capsys):
    from tradingagents.dataflows import us_sessions
    from tradingagents.decision import __main__ as cli

    monkeypatch.setattr(us_sessions, "utcnow", lambda: ds.NOW)
    out = tmp_path / "decisions"
    code = cli.main(["--ticker", "SPY", "--date", "2026-12-08", "--out", str(out)],
                    graph_factory=lambda analysts: _Graph(ds.state(), tmp_path))
    lines = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    assert lines[-1] == str((out / "SPY_2026-12-08.json").resolve())
    run_id = json.loads((out / "SPY_2026-12-08.json").read_text())["run_id"]
    assert f"run_id={run_id}" in lines


# T10, writer path: an observation that fails the rule cannot be written.

@pytest.mark.unit
@pytest.mark.parametrize("change", [
    {"requested_symbol": "QQQ", "vendor_symbol": "QQQ"},
    {"acquired_at": "2026-12-08T21:10:00Z"},
    {"session_date": "2026-12-07"},
    {"acquisition": "unknown"},
])
def test_a_record_with_a_failing_observation_is_refused(tmp_path, change):
    data = built().as_dict()
    data["price_observation"].update(change)
    data.update(complete=False, incomplete_reasons=["missing_confidence"])
    data.pop("target_price")
    with pytest.raises(DecisionContractError, match="observation rule"):
        write_decision_file(data, tmp_path)
    assert listing(tmp_path) == []


@pytest.mark.unit
def test_a_record_with_a_derived_cutoff_and_an_observation_is_refused(tmp_path):
    data = built().as_dict()
    data.update(evidence_cutoff_source="derived", complete=False, incomplete_reasons=["evidence_reference_mismatch"])
    data.pop("target_price")
    with pytest.raises(DecisionContractError, match="verified cutoff"):
        write_decision_file(data, tmp_path)
