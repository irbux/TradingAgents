"""End to end, offline: the real graph writes a decision file (trada-0002).

Runs ``tests/decision_sample_run.py``: a scripted fake LLM, every vendor served
in process, no network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage
from pydantic import Field

from tests import decision_sample_run as sample
from tradingagents.decision import validate_record
from tradingagents.memory.log import TradingMemoryLog

DECISION_FILE = Path("decisions") / "NVDA_2026-01-09.json"


def _memory_entries(out: Path) -> list:
    return TradingMemoryLog({"memory_log_path": str(out / "memory" / "trading_memory.md")}).load_entries()


@pytest.mark.unit
@pytest.mark.parametrize("scenario, source", [("complete", "structured"), ("free-text", "free_text")])
def test_a_complete_run_writes_a_valid_file(tmp_path, scenario, source):
    state, record, path = sample.run(tmp_path, scenario)

    assert path == tmp_path / DECISION_FILE
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    validate_record(on_disk)
    assert on_disk == record
    assert state["decision_fields"]["source"] == source
    assert (record["action"], record["complete"]) == ("buy", True)
    assert record["target_price"] == 120.0 and isinstance(record["target_price"], float)
    assert record["confidence"] == 0.7
    assert record["horizon_days"] == 90 and isinstance(record["horizon_days"], int)
    assert record["diagnostics"]["source"] == source
    assert record["diagnostics"]["reference_price"] == sample.REFERENCE_CLOSE
    assert set(record["analyst_reports"]) == {"market", "sentiment", "news", "fundamentals"}
    assert len(_memory_entries(tmp_path)) == 1


@pytest.mark.unit
def test_missing_target_scenario(tmp_path):
    _, record, path = sample.run(tmp_path, "missing-target")
    validate_record(json.loads(path.read_text()))
    assert record["complete"] is False and "target_price" not in record
    assert "missing_target_price" in record["incomplete_reasons"]
    assert record["diagnostics"]["retried"] is True


@pytest.mark.unit
def test_inconsistent_target_scenario(tmp_path):
    _, record, _ = sample.run(tmp_path, "inconsistent-target")
    assert (record["action"], record["complete"]) == ("buy", False)
    assert "target_price" not in record
    assert record["incomplete_reasons"] == ["target_inconsistent_with_action"]
    assert record["diagnostics"]["rejected_target_price"] < record["current_price"]


@pytest.mark.unit
def test_the_command_prints_the_file_path_last(tmp_path, capsys):
    assert sample.main(["--out", str(tmp_path), "--scenario", "complete"]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == str((tmp_path / DECISION_FILE).resolve())
    assert Path(last).is_file()


@pytest.mark.unit
def test_an_unknown_scenario_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown scenario"):
        sample.run(tmp_path, "nope")


class FailingModel(sample.ScriptedModel):
    """Raises once, on one call: the provider goes away mid-run."""

    fail_at: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if len(self.calls) + 1 == self.fail_at:
            self.calls.append("failed")
            raise RuntimeError("provider unavailable")
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.mark.unit
def test_a_resumed_run_also_writes_a_valid_file(tmp_path):
    model = FailingModel(answers=sample._structured_answers("complete"), fail_at=12)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        sample.run(tmp_path, model=model, checkpoint_enabled=True)
    assert not (tmp_path / DECISION_FILE).exists()

    state, record, path = sample.run(tmp_path, model=model, checkpoint_enabled=True)

    validate_record(json.loads(path.read_text()))
    assert state["decision_fields"]["target_price"] == 120.0
    assert (record["action"], record["complete"]) == ("buy", True)
    assert len(_memory_entries(tmp_path)) == 1


class SilentMarketModel(sample.ScriptedModel):
    """The market analyst files an empty report; every other answer is normal."""

    tool_turns: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs)
        names = {t.name for t in self.tools}
        if "get_stock_data" in names and isinstance(messages[-1], ToolMessage):
            result.generations[0].message.content = ""
        return result


@pytest.mark.unit
def test_an_empty_market_report_finishes_the_run_and_marks_the_decision_incomplete(tmp_path):
    from tradingagents.reporting import write_report_tree

    state, record, path = sample.run(tmp_path, model=SilentMarketModel(answers=sample._structured_answers("complete")))

    assert state["market_report"] == ""
    validate_record(json.loads(path.read_text()))
    assert record["complete"] is False
    assert "empty_report:market" in record["incomplete_reasons"]
    assert "market" not in record["analyst_reports"]
    report = write_report_tree(state, "NVDA", tmp_path / "report")
    assert report.is_file()
