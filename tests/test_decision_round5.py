"""Regression tests for fix round 5 of trada-0002 (owner decision 2026-12-08).

1. The decision record's rating is the only truth: a free-text answer gives
   REVIEW in the state, the propagate() signal and the memory log too.
2. One visibility path for every required field.
"""

from __future__ import annotations

import pytest

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.agents.schemas import ResearchPlan, TraderProposal
from tradingagents.decision import fields as f
from tradingagents.decision.record import DecisionContractError, build_decision_record
from tradingagents.decision.writer import write_decision_file
from tradingagents.graph.trading_graph import TradingAgentsGraph


def capture_propagate(monkeypatch) -> list:
    """Records ``(graph, final_state, signal)`` of each propagate() call."""
    seen = []
    real = TradingAgentsGraph.propagate

    def propagate(self, *args, **kwargs):
        state, signal = real(self, *args, **kwargs)
        seen.append((self, state, signal))
        return state, signal

    monkeypatch.setattr(TradingAgentsGraph, "propagate", propagate)
    return seen


# Item 1: one rating.

@pytest.mark.unit
@pytest.mark.parametrize("rating", ["Sell", "Buy"])
def test_a_free_text_rating_is_review_everywhere(tmp_path, monkeypatch, rating):
    target = "95.0" if rating == "Sell" else "120.0"
    monkeypatch.setattr(sample, "FREE_TEXT", f"{ds.NARRATIVE}\n\nRating: {rating}\n\n{sample.block(target=target)}")
    seen = capture_propagate(monkeypatch)
    state, record, _ = sample.run(tmp_path, "free-text")
    graph, _, signal = seen[0]
    assert state["final_rating"] == signal == record["rating"] == "REVIEW"
    assert [e["rating"] for e in graph.memory_log.load_entries()] == ["REVIEW"]
    assert record["action"] == "hold" and record["diagnostics"]["text_rating"] == rating
    assert state["decision_fields"]["text_rating"] == rating


@pytest.mark.unit
@pytest.mark.parametrize("rating, action", [("Buy", "buy"), ("Sell", "sell"), ("Overweight", "buy"),
                                            ("Underweight", "sell")])
def test_the_writer_refuses_a_directional_unstructured_record(tmp_path, rating, action):
    data = build_decision_record(ds.state(text=sample.FREE_TEXT), now=ds.NOW).as_dict()
    data["diagnostics"]["source"] = "free_text"
    data["complete"], data["incomplete_reasons"] = False, ["no_rating", "unstructured_manager_answer"]
    data.update(rating=rating, action=action)
    data.pop("target_price", None)
    with pytest.raises(DecisionContractError):
        write_decision_file(data, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.unit
def test_the_writer_refuses_a_free_text_run_record_made_directional(tmp_path):
    """SME 1: the genuine incomplete free-text file, its text rating copied to the top level."""
    _, record, _ = sample.run(tmp_path / "run", "free-text")
    for rating, action in (("Buy", "buy"), ("Sell", "sell")):
        data = record.as_dict()
        data.update(rating=rating, action=action)
        with pytest.raises(DecisionContractError, match="stored typed rating"):
            write_decision_file(data, tmp_path / "out")


@pytest.mark.unit
def test_the_writer_refuses_a_structured_record_without_its_stored_rating(tmp_path):
    data = build_decision_record(ds.state(), now=ds.NOW).as_dict()
    del data["diagnostics"]["stored_rating"]
    data.update(complete=False, incomplete_reasons=["missing_typed_rating"])
    data.pop("target_price")
    with pytest.raises(DecisionContractError, match="stored typed rating"):
        write_decision_file(data, tmp_path)


# Item 2: one visibility path.

LINKS = "\n".join(f"[ref{i}]: https://example.org/{i}" for i in range(12))


@pytest.mark.unit
@pytest.mark.parametrize("key, reason", [("investment_plan", "empty_report:investment_plan"),
                                         ("trader_investment_plan", "empty_report:trader_investment_plan")])
def test_a_plan_of_link_definitions_is_empty_in_a_rebuild(key, reason):
    data = build_decision_record(ds.state(**{key: LINKS}), now=ds.NOW).as_dict()
    assert reason in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
def test_plans_of_link_definitions_through_the_graph(tmp_path):
    model = sample.model_for(sample.SCENARIOS["complete"])
    model.answers = {k: v for k, v in model.answers.items() if k not in (ResearchPlan, TraderProposal)}
    model.text_for = lambda messages: LINKS if ("As the Research Manager" in str(messages)
                                                or "You are a trading agent" in str(messages)) else None
    state, record, _ = sample.run(tmp_path, "complete", model)
    assert state["investment_plan"].strip() == LINKS and state["trader_investment_plan"].strip() == LINKS
    assert record["complete"] is False and "target_price" not in record.as_dict()
    assert {"empty_report:investment_plan", "empty_report:trader_investment_plan"} <= set(record["incomplete_reasons"])


@pytest.mark.unit
@pytest.mark.parametrize("value", [
    "```html\n<span></span>\n```",
    "`<br>`",
    "    <div></div>",
])
def test_code_text_is_visible(value):
    assert f.has_content(value), f.visible_text(value)


@pytest.mark.unit
@pytest.mark.parametrize("value", ["<template>draft</template>", "<template><p>draft</p></template>"])
def test_template_content_is_raw_html(value):
    # trada-0010 (owner decision 2026-12-09): raw HTML makes a report broken.
    assert f.has_raw_html(value)


@pytest.mark.unit
def test_a_template_market_report_is_broken():
    data = build_decision_record(ds.state(market_report="<template>draft</template>"), now=ds.NOW).as_dict()
    assert data["incomplete_reasons"] == ["raw_html_in_report:market"] and "target_price" not in data


@pytest.mark.unit
def test_a_fenced_html_market_report_stays_complete():
    data = build_decision_record(ds.state(market_report="```html\n<span></span>\n```"), now=ds.NOW).as_dict()
    assert data["complete"] is True
