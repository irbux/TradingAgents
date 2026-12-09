"""End to end, offline: the real graph captures a price and writes a decision file (trada-0002).

Tests T7, T19, T24, T32, T33, the empty-report and memory-log cases, and the
checkpoint namespace (SME finding 2). Runs ``tests/decision_sample_run.py``: a
scripted fake LLM, a scripted Yahoo download through the real ``load_ohlcv``,
every other vendor served in process, sockets refused.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from langchain_core.messages import ToolMessage

from tests import decision_sample_run as sample
from tradingagents.agents import observed_tools
from tradingagents.dataflows import price_observation as po
from tradingagents.decision import validate_record
from tradingagents.decision.record import check_producer_rules
from tradingagents.memory.log import TradingMemoryLog

SPY_FILE = Path("decisions") / "SPY_2026-12-08.json"
LATER = sample.CLOCK_START + timedelta(minutes=5)   # a resume runs later than the interrupted run

# Expected (action, complete, incomplete_reasons, has target) per scenario (section 6.12).
EXPECTED = {
    "complete": ("buy", True, []),
    "missing-target": ("buy", False, ["missing_target_price"]),
    "inconsistent-target": ("buy", False, ["target_inconsistent_with_action"]),
    "complete-buy": ("buy", True, []),
    "complete-sell": ("sell", True, []),
    "free-text": ("hold", False, ["no_rating", "unstructured_manager_answer"]),
    "no-observation": ("buy", False, ["evidence_reference_mismatch"]),
    "provisional": ("buy", False, ["evidence_reference_mismatch"]),
    "historical": ("buy", False, ["price_basis_unproven"]),
    "fallback-vendor": ("buy", False, ["evidence_reference_mismatch"]),
    "unsupported": ("buy", False, ["instrument_not_supported"]),
    "unsupported-hold": ("hold", True, []),
    "alias": ("buy", False, ["instrument_identity_unproven", "instrument_not_supported",
                             "evidence_reference_mismatch"]),
}


class Captures:
    """Counts the snapshot tool calls of a run and keeps their capture ids."""

    def __init__(self, monkeypatch):
        self.calls = 0
        self.ids: list[str] = []
        real = observed_tools.capture

        def counted(*args, **kwargs):
            self.calls += 1
            text, record = real(*args, **kwargs)
            self.ids.append(record["capture_id"])
            return text, record

        monkeypatch.setattr(observed_tools.observed_market_snapshot, "func", counted)


@pytest.fixture
def fast_tmp(tmp_path):
    """A private temporary directory in memory (``/dev/shm``) when there is one.

    The SQLite checkpoint saver and the upstream checkpoint helpers use
    separate connections; on a slow disk they wait on each other's writes.
    The tests and the real saver stay the same; only the storage is faster.
    """
    root = Path("/dev/shm")
    if not (root.is_dir() and os.access(root, os.W_OK)):
        yield tmp_path
        return
    path = Path(tempfile.mkdtemp(prefix="trada-0002-ckpt-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def memory_entries(out: Path) -> list:
    return TradingMemoryLog({"memory_log_path": str(out / "memory" / "trading_memory.md")}).load_entries()


def pm_calls(model) -> int:
    return sum(1 for kind in model.calls if kind == "DecisionFields")


# T24: the 13 scenarios (11 of the design note, plus 2 structured complete cases of fix round 3).

@pytest.mark.unit
@pytest.mark.parametrize("scenario", sample.SCENARIOS)
def test_each_scenario(tmp_path, scenario):
    state, record, path = sample.run(tmp_path, scenario)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == record.as_dict()
    validate_record(data)
    check_producer_rules(data)
    action, complete, reasons = EXPECTED[scenario]
    assert (data["action"], data["complete"], data["incomplete_reasons"]) == (action, complete, reasons)
    assert data["official_close_checked"] is False
    assert ("target_price" in data) is (complete and action != "hold")
    assert len(memory_entries(tmp_path)) == 1


@pytest.mark.unit
@pytest.mark.parametrize("scenario, source", [("complete", "structured"), ("complete-buy", "structured")])
def test_a_complete_run(tmp_path, scenario, source):
    state, record, path = sample.run(tmp_path, scenario)
    data = record.as_dict()
    assert path == tmp_path / SPY_FILE
    assert data["target_price"] == 120.0 and isinstance(data["target_price"], float)
    assert data["confidence"] == 0.7 and data["horizon_days"] == 90 and isinstance(data["horizon_days"], int)
    assert data["horizon_review_date"] == "2027-03-08"
    assert data["as_of"] == data["decided_at"]
    obs = data["price_observation"]
    assert (obs["price"], obs["session_date"], obs["vendor"], obs["acquisition"]) == (
        100.5, "2026-12-08", "yfinance", "fresh_fetch")
    assert data["instrument"]["identity"] == "listed" and data["instrument"]["list_version"] == "2026-12-08.1"
    assert data["diagnostics"]["source"] == source and data["diagnostics"]["fields_block"] == "ok"
    assert set(data["analyst_reports"]) == {"market", "sentiment", "news", "fundamentals"}
    assert state["price_observation"]["capture_id"] == obs["capture_id"]
    assert state["decision_fields"]["observation_capture_id"] == obs["capture_id"]


@pytest.mark.unit
def test_a_free_text_run_is_incomplete(tmp_path):
    """Owner decision 2026-12-08: a free-text answer is never complete and never gives a direction."""
    state, record, _ = sample.run(tmp_path, "free-text")
    data = record.as_dict()
    assert (data["rating"], data["action"], data["complete"]) == ("REVIEW", "hold", False)
    assert data["incomplete_reasons"] == ["no_rating", "unstructured_manager_answer"] and "target_price" not in data
    assert data["diagnostics"]["text_rating"] == "Overweight"
    assert data["diagnostics"]["source"] == "free_text" and data["diagnostics"]["unverified_target_price"] == 120.0
    assert data["confidence"] == 0.7 and data["horizon_days"] == 90
    assert state["decision_fields"]["retried"] is False


@pytest.mark.unit
def test_a_complete_sell_run(tmp_path):
    _, record, _ = sample.run(tmp_path, "complete-sell")
    data = record.as_dict()
    assert (data["rating"], data["action"], data["complete"], data["target_price"]) == (
        "Underweight", "sell", True, 95.0)


@pytest.mark.unit
@pytest.mark.parametrize("scenario, pm", [("no-observation", 1), ("unsupported", 1), ("missing-target", 2)])
def test_portfolio_manager_calls(tmp_path, scenario, pm):
    model = sample.model_for(sample.SCENARIOS[scenario])
    _, record, _ = sample.run(tmp_path, scenario, model)
    assert pm_calls(model) == pm


@pytest.mark.unit
def test_no_observation_details(tmp_path):
    _, record, _ = sample.run(tmp_path, "no-observation")
    data = record.as_dict()
    assert "price_observation" not in data and "target_price" not in data
    assert data["diagnostics"]["price_observation"]["status"] == "missing"
    assert data["diagnostics"]["model_current_price"] == 90.0


@pytest.mark.unit
@pytest.mark.parametrize("scenario, code", [("provisional", "observation_before_floor"),
                                            ("historical", "not_contemporaneous"),
                                            ("fallback-vendor", "vendor_chain_not_yahoo_only")])
def test_violation_codes(tmp_path, scenario, code):
    _, record, _ = sample.run(tmp_path, scenario)
    assert code in record["diagnostics"]["observation_violations"]


@pytest.mark.unit
def test_inconsistent_target_details(tmp_path):
    _, record, _ = sample.run(tmp_path, "inconsistent-target")
    assert record["diagnostics"]["unverified_target_price"] == 90.0
    assert record["price_observation"]["price"] == 100.5


# T7: no price data.

class NoRows(sample.ScriptedYahoo):
    def history(self, **kwargs):
        return pd.DataFrame()


@pytest.mark.unit
def test_no_price_data_never_gives_a_complete_buy(tmp_path):
    state, record, _ = sample.run(tmp_path, "complete", yahoo=NoRows)
    assert state["price_observation"]["status"] == "no_data"
    assert record["complete"] is False and "target_price" not in record
    assert "evidence_reference_mismatch" in record["incomplete_reasons"]


# T33: skipped or fallback price tools.

@pytest.mark.unit
@pytest.mark.parametrize("overrides", [
    {"data_vendors": {"core_stock_apis": "alpha_vantage"}},
    {"data_vendors": {"core_stock_apis": "yfinance,alpha_vantage"}},
    {"data_vendors": {"core_stock_apis": "default"}},
    {"data_vendors": {"technical_indicators": "default"}},
    {"tool_vendors": {"get_indicators": "alpha_vantage"}},
])
def test_a_price_tool_chain_other_than_yahoo(tmp_path, overrides):
    _, record, _ = sample.run(tmp_path, "complete", **overrides)
    assert record["incomplete_reasons"] == ["evidence_reference_mismatch"]
    assert "vendor_chain_not_yahoo_only" in record["diagnostics"]["observation_violations"]


@pytest.mark.unit
def test_a_run_without_the_market_analyst_has_no_observation(tmp_path):
    state, record, _ = sample.run(tmp_path, "complete", analysts=("social", "news", "fundamentals"))
    assert not state.get("price_observation")
    assert "evidence_reference_mismatch" in record["incomplete_reasons"]
    assert record["diagnostics"]["observation_violations"] == ["observation_missing"]


# Empty market report (PR #79 tests/test_empty_model_responses.py, adapted).

@pytest.mark.unit
def test_an_empty_market_report_finishes_the_run_and_marks_the_decision_incomplete(tmp_path):
    model = sample.model_for(sample.SCENARIOS["complete"])
    model.empty_for = (po.TOOL,)
    state, record, _ = sample.run(tmp_path, "complete", model)
    assert not state["market_report"].strip()
    assert "empty_report:market" in record["incomplete_reasons"] and record["complete"] is False
    from tradingagents.reporting import write_report_tree

    write_report_tree(state, "SPY", tmp_path / "report")
    assert (tmp_path / "report" / "complete_report.md").exists()
    assert len(memory_entries(tmp_path)) == 1


# T32: a replaced cache inside 1 run does not change the observation.

def rewrite_cache(out: Path, close: float):
    data_file = out / "cache" / "SPY-YFin-data.csv"
    sample.price_rows(close).reset_index().to_csv(data_file, index=False)


class Yahoo101(sample.ScriptedYahoo):
    rows = staticmethod(lambda: sample.price_rows(101.5))


@pytest.mark.unit
@pytest.mark.parametrize("rating, target, complete", [("Sell", 101.0, False), ("Overweight", 101.0, True)])
def test_a_cache_replaced_after_the_analyst_does_not_change_the_check(tmp_path, monkeypatch, rating, target,
                                                                    complete):
    spec = sample.Scenario(rating=rating, decision={"price_target": target})
    model = sample.model_for(spec)

    def replace(kind, messages):
        if kind == "DecisionFields":
            rewrite_cache(tmp_path, 101.5)
            monkeypatch.setattr(sample.ScriptedYahoo, "rows", staticmethod(lambda: sample.price_rows(101.5)))

    model.on_call = replace
    _, record, _ = sample.run(tmp_path, "complete", model)
    assert record["price_observation"]["price"] == 100.5
    assert record["complete"] is complete
    if not complete:
        assert record["incomplete_reasons"] == ["target_inconsistent_with_action"]


@pytest.mark.unit
def test_the_state_key_is_written_once():
    from langgraph.graph import END, START, StateGraph

    from tradingagents.agents.state import AgentState

    builder = StateGraph(AgentState)
    builder.add_node("first", lambda s: {"price_observation": {"price": 100.5}})
    builder.add_node("second", lambda s: {"price_observation": {"price": 101.5}})
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    final = builder.compile().invoke({"messages": []})
    assert final["price_observation"] == {"price": 100.5}


def interrupt(*args, **kwargs) -> None:
    """Run until the scripted failure, then drop the exception.

    A kept traceback keeps the frames of the interrupted run, and with them an
    open SQLite checkpoint write, alive: the resume then waits on the lock. That
    is upstream behaviour (``tests/test_graph_end_to_end.py`` waits too).
    """
    try:
        sample.run(*args, **kwargs)
    except RuntimeError as exc:
        message = str(exc)
    else:
        pytest.fail("the scripted failure did not happen")
    gc.collect()
    assert message == "provider unavailable"


# T19: checkpoints.

def market_wrap_up(kind, messages):
    """The market analyst's turn after its snapshot result."""
    return isinstance(messages, list) and any(isinstance(m, ToolMessage) and m.name == po.TOOL for m in messages)


def after_analysts(kind, messages):
    """The first call after the analysts: the run stops before the Portfolio Manager.

    (A failed structured call is caught upstream and falls back to free text,
    so the failure is put on a free-text call.)
    """
    return kind == "text"


@pytest.mark.unit
def test_an_interrupted_run_resumes_with_only_the_missing_calls(fast_tmp, monkeypatch):
    full = sample.model_for(sample.SCENARIOS["complete"])
    sample.run(fast_tmp / "full", "complete", full)

    model = sample.model_for(sample.SCENARIOS["complete"])
    model.fail_when = after_analysts
    captures = Captures(monkeypatch)
    interrupt(fast_tmp / "run", "complete", model, checkpoint_enabled=True)
    fail_at = model.failed[0]
    before = len(model.calls)
    state, record, _ = sample.run(fast_tmp / "run", "complete", model, clock_start=LATER, checkpoint_enabled=True)
    assert len(model.calls) - before == len(full.calls) - (fail_at - 1)
    assert captures.calls == 1 and record["complete"] is True
    original = captures.ids[0]
    assert state["price_observation"]["capture_id"] == original
    assert record["price_observation"]["capture_id"] == original
    assert state["decision_fields"]["observation_capture_id"] == original

    control = sample.model_for(sample.SCENARIOS["complete"])
    control.fail_when = after_analysts
    interrupt(fast_tmp / "control", "complete", control, checkpoint_enabled=False)
    before = len(control.calls)
    sample.run(fast_tmp / "control", "complete", control, checkpoint_enabled=False)
    assert len(control.calls) - before == len(full.calls)


@pytest.mark.unit
@pytest.mark.parametrize("where", [after_analysts, market_wrap_up], ids=["after-analysts", "inside-market-analyst"])
def test_a_replacement_between_interruption_and_resume_does_not_change_the_observation(fast_tmp, monkeypatch, where):
    spec = sample.Scenario(rating="Sell", decision={"price_target": 101.0})
    model = sample.model_for(spec)
    model.fail_when = where
    captures = Captures(monkeypatch)
    interrupt(fast_tmp, "complete", model, checkpoint_enabled=True)
    assert captures.calls == 1
    original = captures.ids[0]

    rewrite_cache(fast_tmp, 101.5)
    state, record, _ = sample.run(fast_tmp, "complete", model, yahoo=Yahoo101, clock_start=LATER,
                                  checkpoint_enabled=True)
    assert captures.calls == 1                                # the snapshot tool is not called again
    assert state["price_observation"]["price"] == 100.5
    assert state["price_observation"]["capture_id"] == original
    assert state["decision_fields"]["observation_capture_id"] == original
    assert record["price_observation"]["price"] == 100.5
    assert record["incomplete_reasons"] == ["target_inconsistent_with_action"]
    assert record["diagnostics"]["unverified_target_price"] == 101.0


@pytest.mark.unit
def test_two_fresh_runs_capture_their_own_price_and_id(fast_tmp, monkeypatch):
    """A completed run clears its checkpoint: the next run of the same ticker and date starts fresh."""
    captures = Captures(monkeypatch)
    first_state, first, _ = sample.run(fast_tmp, "complete", checkpoint_enabled=True)
    gc.collect()
    (fast_tmp / "cache" / "SPY-YFin-data.csv").unlink()
    second_state, second, _ = sample.run(fast_tmp, "complete", yahoo=Yahoo101, checkpoint_enabled=True)
    assert captures.calls == 2
    assert (first["price_observation"]["price"], second["price_observation"]["price"]) == (100.5, 101.5)
    assert first["price_observation"]["capture_id"] != second["price_observation"]["capture_id"]
    assert [first["price_observation"]["capture_id"], second["price_observation"]["capture_id"]] == captures.ids
    assert first["run_id"] != second["run_id"]


@pytest.mark.unit
def test_a_completed_state_built_again_later_keeps_its_evidence(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from tradingagents.decision import build_decision_record

    captures = Captures(monkeypatch)
    state, record, _ = sample.run(tmp_path, "complete")
    later = build_decision_record(state, settings=record["settings"],
                                  now=datetime(2026, 12, 10, 12, tzinfo=UTC)).as_dict()
    assert captures.calls == 1
    assert later["complete"] is True
    for key in ("as_of", "evidence_cutoff", "decided_at", "price_observation"):
        assert later[key] == record[key]
    assert later["generated_at"] > record["generated_at"]
