"""Regression tests for fix round 4 of trada-0002 (owner decision 2026-12-08).

1. Only the stored, recognized typed rating of a structured answer gives a direction.
2. One content rule: visible text of the field rendered by the report's renderer.
3. Every answer that is not a typed structured one is incomplete, a Hold included.
"""

from __future__ import annotations

import pytest

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.dataflows import price_observation as po
from tradingagents.decision import fields as f, record as rec
from tradingagents.decision.record import DecisionContractError, build_decision_record
from tradingagents.decision.writer import write_decision_file


def build(final, **kwargs):
    kwargs.setdefault("now", ds.NOW)
    return build_decision_record(final, **kwargs)


def rebuild_and_write(state, out):
    record = build_decision_record(state)
    return record.as_dict(), write_decision_file(record, out)


# Item 1: the typed rating.

@pytest.mark.unit
def test_a_structured_run_rebuilt_without_its_typed_rating(tmp_path):
    state, record, _ = sample.run(tmp_path / "run", "complete")
    assert record["complete"] is True
    del state["final_rating"]
    data, path = rebuild_and_write(state, tmp_path / "rebuilt")
    assert (data["rating"], data["action"], data["complete"]) == ("REVIEW", "hold", False)
    assert "missing_typed_rating" in data["incomplete_reasons"] and "target_price" not in data
    assert data["diagnostics"]["text_rating"] == "Overweight" and path.exists()


@pytest.mark.unit
def test_a_wrong_side_sell_rebuilt_with_a_buy_first_line(tmp_path, monkeypatch):
    """Review 1 and SME 1: a Sell at 120 against 100.5; rating removed; rendered first line Buy."""
    monkeypatch.setitem(sample.SCENARIOS, "complete", sample.Scenario(rating="Sell"))
    state, record, _ = sample.run(tmp_path / "run", "complete")
    assert (record["action"], record["complete"]) == ("sell", False)
    assert "target_inconsistent_with_action" in record["incomplete_reasons"]
    del state["final_rating"]
    text = state["final_trade_decision"]
    state["final_trade_decision"] = "**Rating**: Buy" + text[text.index("\n"):]
    data, path = rebuild_and_write(state, tmp_path / "rebuilt")
    assert data["action"] == "hold" and data["complete"] is False and "target_price" not in data
    assert "missing_typed_rating" in data["incomplete_reasons"] and path.exists()


@pytest.mark.unit
@pytest.mark.parametrize("stored", [..., None, "", "Unrated", "buy", "Buy or Sell", 3])
def test_a_missing_or_unrecognized_typed_rating(stored):
    final = ds.state()
    if stored is ...:
        del final["final_rating"]
    else:
        final["final_rating"] = stored
    data = build(final).as_dict()
    assert (data["rating"], data["complete"]) == ("REVIEW", False) and "target_price" not in data
    assert "missing_typed_rating" in data["incomplete_reasons"]


@pytest.mark.unit
def test_a_free_text_rating_never_gives_a_direction():
    final = ds.state(text=sample.FREE_TEXT)
    final["decision_fields"]["source"] = "free_text"
    data = build(final).as_dict()
    assert (data["rating"], data["action"]) == ("REVIEW", "hold")
    assert data["diagnostics"]["text_rating"] == "Overweight"


@pytest.mark.unit
@pytest.mark.parametrize("change", [
    {"rating": "Buy", "action": "buy"},
    {"rating": "Overweight"},
])
def test_the_writer_never_takes_the_rating_from_free_text(change):
    data = build(ds.state()).as_dict()
    data["diagnostics"]["source"] = "decision_text"
    data.update(change)
    with pytest.raises(DecisionContractError, match="structured manager answer"):
        rec.check_producer_rules(data)


# Item 2: one content rule.

EMPTY_DOCUMENTS = [
    "<!DOCTYPE html><html><body></body></html>",
    '<span title="price > target"></span>',
    "[market]: https://example.org",
    "```markdown\n```",
    "<!-- note -->",
    "<script>alert(1)</script>",
    "<style>p { color: red }</style>",
    "<?xml version='1.0'?>",
    '<img alt="Revenue grew" src="x.png">',
]
VISIBLE_DOCUMENTS = [
    "Revenue grew 3% on firm demand.",
    "| Metric | Value |\n|---|---|\n| Close | 100.5 |",
    "```\nclose 100.5\n```",
    "[market report](https://example.org) shows demand",
    "![Revenue grew](x.png)",          # the report renderer has images off: the reader sees the text
]


@pytest.mark.unit
@pytest.mark.parametrize("value", EMPTY_DOCUMENTS)
def test_an_invisible_document_has_no_content(value):
    assert not f.has_content(value), f.visible_text(value)


@pytest.mark.unit
@pytest.mark.parametrize("value", VISIBLE_DOCUMENTS)
def test_a_visible_document_has_content(value):
    assert f.has_content(value)


# Raw HTML in a report makes it broken, visible words or not (trada-0010, owner decision 2026-12-09).
HTML_DOCUMENTS = ["<p>Revenue grew</p>", "<b>Up</b> on volume"]


def broken(value, name):
    return f"raw_html_in_report:{name}" if f.has_raw_html(value) else f"empty_report:{name}"


@pytest.mark.unit
@pytest.mark.parametrize("value", EMPTY_DOCUMENTS)
def test_an_invisible_market_report_is_empty(value):
    data = build(ds.state(market_report=value)).as_dict()
    assert broken(value, "market") in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
@pytest.mark.parametrize("value", HTML_DOCUMENTS)
def test_a_market_report_with_visible_html_is_broken(value):
    assert f.has_raw_html(value)
    data = build(ds.state(market_report=value)).as_dict()
    assert data["incomplete_reasons"] == ["raw_html_in_report:market"] and "target_price" not in data


@pytest.mark.unit
@pytest.mark.parametrize("value", VISIBLE_DOCUMENTS)
def test_a_visible_market_report_stays_complete(value):
    data = build(ds.state(market_report=value)).as_dict()
    assert data["complete"] is True and data["target_price"] == 120.0


@pytest.mark.unit
@pytest.mark.parametrize("value", EMPTY_DOCUMENTS[:5])
def test_an_invisible_structured_narrative_is_empty(value):
    data = build(ds.state(fields={"executive_summary": value, "investment_thesis": value})).as_dict()
    assert broken(value, "final_trade_decision") in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
@pytest.mark.parametrize("value", ["[market]: https://example.org", "```markdown\n```",
                                   "<!DOCTYPE html><html><body></body></html>", '<span title="price > target"></span>'])
def test_an_invisible_market_report_through_the_graph(tmp_path, value):
    model = sample.model_for(sample.SCENARIOS["complete"])
    model.report_for = {po.TOOL: value}
    _, record, _ = sample.run(tmp_path, "complete", model)
    assert record["complete"] is False and "target_price" not in record.as_dict()
    assert broken(value, "market") in record["incomplete_reasons"]


@pytest.mark.unit
def test_a_visible_html_market_report_through_the_graph(tmp_path):
    model = sample.model_for(sample.SCENARIOS["complete"])
    model.report_for = {po.TOOL: "<p>Close 100.5, trend up.</p>\n\n| Metric | Value |\n|---|---|\n| RSI | 55 |"}
    _, record, _ = sample.run(tmp_path, "complete", model)
    assert record["complete"] is False and "target_price" not in record.as_dict()
    assert record["incomplete_reasons"] == ["raw_html_in_report:market"]


@pytest.mark.unit
def test_an_invisible_structured_narrative_through_the_graph(tmp_path, monkeypatch):
    monkeypatch.setitem(sample.SCENARIOS, "complete", sample.Scenario(decision={
        "executive_summary": "<!DOCTYPE html><html><body></body></html>",
        "investment_thesis": '<span title="price > target"></span>'}))
    _, record, _ = sample.run(tmp_path, "complete")
    assert record["complete"] is False and "raw_html_in_report:final_trade_decision" in record["incomplete_reasons"]


@pytest.mark.unit
@pytest.mark.parametrize("value", EMPTY_DOCUMENTS + VISIBLE_DOCUMENTS + HTML_DOCUMENTS + ["<br />", "1.", "---"])
def test_the_content_rule_uses_the_reports_renderer(value):
    # The content rule tokenizes with the report's configuration, raw HTML on (trada-0010).
    from tradingagents.report_html import _markdown

    md, report = f._tokenizer(), _markdown()
    assert {**md.options, "html": False} == dict(report.options) and md.options["html"] is True
    assert md.get_active_rules() == report.get_active_rules()
    if "<" not in value:
        assert [(t.type, t.content) for t in md.parse(value)] == [(t.type, t.content) for t in report.parse(value)]


# Item 3: free-text Holds are incomplete.

HOLD_TEXT = f"{ds.NARRATIVE}\n\n**Rating**: Hold\n\n" + sample.block(target="not provided")


@pytest.mark.unit
def test_a_free_text_hold_through_the_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "FREE_TEXT", HOLD_TEXT)
    state, record, path = sample.run(tmp_path / "run", "free-text")
    data = record.as_dict()
    assert data["complete"] is False and "unstructured_manager_answer" in data["incomplete_reasons"]
    assert data["diagnostics"]["text_rating"] == "Hold" and path.exists()

    # The text-only rebuild of the same run.
    del state["decision_fields"], state["final_rating"]
    data, path = rebuild_and_write(state, tmp_path / "rebuilt")
    assert data["complete"] is False and "unstructured_manager_answer" in data["incomplete_reasons"]
    assert data["diagnostics"]["source"] == "decision_text" and path.exists()


@pytest.mark.unit
def test_a_text_only_hold_rebuild():
    final = ds.state("Hold", text=HOLD_TEXT)
    del final["decision_fields"], final["final_rating"]
    data = build(final).as_dict()
    assert data["complete"] is False and "unstructured_manager_answer" in data["incomplete_reasons"]


@pytest.mark.unit
def test_the_writer_refuses_a_complete_unstructured_hold():
    data = build(ds.state("Hold")).as_dict()
    assert data["complete"] is True
    data["diagnostics"]["source"] = "free_text"
    with pytest.raises(DecisionContractError, match="structured manager answer"):
        rec.check_producer_rules(data)


@pytest.mark.unit
def test_a_typed_structured_hold_stays_complete():
    data = build(ds.state("Hold")).as_dict()
    assert (data["action"], data["complete"], data["incomplete_reasons"]) == ("hold", True, [])
