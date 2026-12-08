"""Writing the decision file, ``run_and_write`` and the command line (trada-0002)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tradingagents.decision import (
    DecisionContractError,
    build_decision_record,
    run_and_write,
    write_decision_file,
)
from tradingagents.decision.__main__ import main

STATE = {
    "company_of_interest": "NVDA", "trade_date": "2026-01-09", "market_report": "M",
    "investment_plan": "P", "trader_investment_plan": "T",
    "final_trade_decision": "**Rating**: Hold", "final_rating": "Hold",
    "decision_fields": {"source": "structured", "retried": False},
}


def _record(**change):
    record = build_decision_record(STATE, now=datetime(2026, 12, 8, tzinfo=UTC))
    record.update(change)
    return record


@pytest.mark.unit
def test_the_file_is_named_by_ticker_and_date_and_holds_the_record(tmp_path):
    path = write_decision_file(_record(), tmp_path / "decisions")
    assert path == tmp_path / "decisions" / "NVDA_2026-01-09.json"
    assert json.loads(path.read_text(encoding="utf-8")) == _record(run_id=json.loads(path.read_text())["run_id"])
    assert path.read_text().startswith('{\n  "schema_version"')


@pytest.mark.unit
def test_an_invalid_record_writes_nothing(tmp_path):
    with pytest.raises(DecisionContractError):
        write_decision_file(_record(action="overweight"), tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.unit
def test_nan_is_never_written(tmp_path):
    with pytest.raises(DecisionContractError):
        write_decision_file(_record(current_price=float("nan")), tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.unit
def test_a_second_write_replaces_the_file_and_leaves_no_temporary_file(tmp_path):
    write_decision_file(_record(run_id="first-run-id"), tmp_path)
    path = write_decision_file(_record(run_id="second-run-id"), tmp_path)
    assert json.loads(path.read_text())["run_id"] == "second-run-id"
    assert [p.name for p in tmp_path.iterdir()] == ["NVDA_2026-01-09.json"]


@pytest.mark.unit
def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    import tradingagents.decision.writer as writer

    def fail(*a):
        raise OSError("disk full")
    monkeypatch.setattr(writer.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write_decision_file(_record(), tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.unit
def test_without_trade_date_the_file_uses_the_as_of_date(tmp_path):
    record = _record()
    del record["trade_date"]
    assert write_decision_file(record, tmp_path).name == "NVDA_2026-01-09.json"


class _FakeGraph:
    def __init__(self, tmp_path):
        self.config = {"results_dir": str(tmp_path / "results")}
        self.calls = []

    def propagate(self, ticker, trade_date, asset_type="stock", portfolio=None):
        self.calls.append((ticker, trade_date, asset_type))
        return {**STATE, "company_of_interest": ticker, "trade_date": trade_date}, "Hold"

    def run_settings(self):
        return {"analysts": ["market"], "llm_provider": "openai"}


@pytest.mark.unit
def test_run_and_write_defaults_to_the_results_directory(tmp_path):
    graph = _FakeGraph(tmp_path)
    state, record, path = run_and_write(graph, "NVDA", "2026-01-09", run_id="fixed-run-id")
    assert path == tmp_path / "results" / "decisions" / "NVDA_2026-01-09.json"
    assert record["run_id"] == "fixed-run-id" and record["settings"]["analysts"] == ["market"]
    assert state["trade_date"] == "2026-01-09"
    assert graph.calls == [("NVDA", "2026-01-09", "stock")]


@pytest.mark.unit
def test_the_command_line_prints_the_path_last(tmp_path, capsys):
    seen = []

    def factory(analysts):
        seen.append(list(analysts))
        return _FakeGraph(tmp_path)

    assert main(["--ticker", "NVDA", "--date", "2026-01-09", "--out", str(tmp_path / "out"),
                 "--analysts", "market", "news"], graph_factory=factory) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert Path(last) == (tmp_path / "out" / "NVDA_2026-01-09.json").resolve()
    assert seen == [["market", "news"]]
