"""Regression tests for review round 3 and the SME code re-check (trada-0002, fix round 3).

Owner decision 2026-12-08: only the Portfolio Manager's typed structured
answer can give a complete buy or sell. Each reproduced case of both reports
has a test here.
"""

from __future__ import annotations

import pytest

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.dataflows import price_observation as po, us_sessions
from tradingagents.decision import fields as f, record as rec
from tradingagents.decision.fields import DecisionFields
from tradingagents.decision.record import DecisionContractError, build_decision_record
from tradingagents.decision.writer import write_decision_file

N = ds.NARRATIVE
BLOCK = sample.block()
DESK_BLOCK = "\n".join("    " + line for line in BLOCK.splitlines())

# The manager answers of both reports (free text).
MANAGER_ANSWERS = {
    "buy-or-sell": f"{N}\n\nRating: Buy or Sell\n\n{BLOCK}",
    "sell-or-buy": f"{N}\n\nRating: Sell or Buy\n\n{sample.block(target='95.0')}",
    "revised-unrated": f"{N}\n\nRating: Buy\n\nRevised Rating: Unrated\n\n{BLOCK}",
    "fenced-quote": (f"{N}\n\nI do not issue a rating of my own.\n\nThe desk wrote:\n\n```\nRating: Buy\n```\n\n"
                     f"{BLOCK}"),
    "indented-quote": (f"{N}\n\n**Rating**: Buy\n\nI give no numeric target. Another desk wrote:\n\n"
                       f"{DESK_BLOCK}\n"),
    "unclosed-fence": f"{N}\n\n**Rating**: Buy\n\nThe desk's notes:\n\n```\n{BLOCK}\n",
    "plain-free-text": sample.FREE_TEXT,
}


def build(final, **kwargs):
    kwargs.setdefault("now", ds.NOW)
    return build_decision_record(final, **kwargs).as_dict()


def text_state(text, **extra):
    """A restored state whose manager answer was free text."""
    final = ds.state(text=text, **extra)
    final["decision_fields"] = {**final["decision_fields"], **f.fields_from_text(text), "source": "free_text"}
    final["final_rating"] = f.manager_rating(text)
    return final


# Item 1: ratings and targets.

@pytest.mark.unit
@pytest.mark.parametrize("name, rating", [
    ("buy-or-sell", "REVIEW"), ("sell-or-buy", "REVIEW"), ("revised-unrated", "REVIEW"),
    ("fenced-quote", "REVIEW"), ("indented-quote", "Buy"), ("unclosed-fence", "Buy"),
    ("plain-free-text", "Overweight"),
])
def test_the_manager_rating_of_each_answer(name, rating):
    assert f.manager_rating(MANAGER_ANSWERS[name]) == rating


@pytest.mark.unit
@pytest.mark.parametrize("name, status", [("indented-quote", "multiple"), ("unclosed-fence", "multiple"),
                                          ("plain-free-text", "ok")])
def test_a_quoted_field_block_is_not_the_managers(name, status):
    assert f.read_field_block(MANAGER_ANSWERS[name])[0] == status


@pytest.mark.unit
@pytest.mark.parametrize("name", list(MANAGER_ANSWERS))
def test_a_free_text_answer_through_the_graph_is_never_a_complete_trade(tmp_path, monkeypatch, name):
    monkeypatch.setattr(sample, "FREE_TEXT", MANAGER_ANSWERS[name])
    _, record, path = sample.run(tmp_path, "free-text")
    data = record.as_dict()
    assert data["complete"] is False and "target_price" not in data
    assert data["diagnostics"]["source"] == "free_text" and path.exists()
    if data["action"] in ("buy", "sell"):
        assert "unstructured_manager_answer" in data["incomplete_reasons"]
    else:
        assert "no_rating" in data["incomplete_reasons"]


@pytest.mark.unit
@pytest.mark.parametrize("name", list(MANAGER_ANSWERS))
def test_a_rebuild_from_decision_text_is_never_a_complete_trade(name):
    final = ds.state(text=MANAGER_ANSWERS[name])
    del final["final_rating"], final["decision_fields"]
    data = build(final)
    assert data["complete"] is False and "target_price" not in data
    assert data["diagnostics"]["source"] == "decision_text"


@pytest.mark.unit
@pytest.mark.parametrize("name", list(MANAGER_ANSWERS))
def test_a_restored_free_text_state_is_never_a_complete_trade(name):
    data = build(text_state(MANAGER_ANSWERS[name]))
    assert data["complete"] is False and "target_price" not in data


@pytest.mark.unit
def test_the_producer_rules_refuse_a_complete_unstructured_trade():
    data = build(ds.state())
    data["diagnostics"]["source"] = "free_text"
    with pytest.raises(DecisionContractError, match="structured manager answer"):
        rec.check_producer_rules(data)


@pytest.mark.unit
@pytest.mark.parametrize("thesis", [
    "The trader's line reads Rating: Buy, but I hold.",
    "Quoted desk note:\n\nRating: Buy\n\nI do not follow it.",
    "Quoted desk note:\n\n```\nRating: Buy\n```",
])
def test_a_structured_hold_that_quotes_another_rating_is_written(tmp_path, thesis):
    record = build_decision_record(ds.state("Hold", fields={"investment_thesis": thesis}), now=ds.NOW)
    data = record.as_dict()
    assert (data["rating"], data["action"], data["complete"]) == ("Hold", "hold", True)
    assert write_decision_file(record, tmp_path).exists()


@pytest.mark.unit
def test_a_structured_hold_through_the_graph_quotes_a_rating(tmp_path, monkeypatch):
    monkeypatch.setitem(sample.SCENARIOS, "complete", sample.Scenario(
        rating="Hold", decision={"investment_thesis": "The desk wrote:\n\nRating: Buy\n\nI hold."}))
    _, record, path = sample.run(tmp_path, "complete")
    assert (record["action"], record["complete"]) == ("hold", True) and path.exists()


@pytest.mark.unit
def test_a_structured_buy_that_quotes_another_rating_stays_complete():
    data = build(ds.state(fields={"investment_thesis": "The desk wrote Rating: Sell.\n\nRating: Sell\n\nI disagree."}))
    assert data["complete"] is True and data["target_price"] == 120.0


@pytest.mark.unit
@pytest.mark.parametrize("stored", ["Unrated", "Buy or Sell", "", None, 5])
def test_a_structured_rating_outside_the_5_values_is_review(stored):
    final = ds.state()
    final["final_rating"] = stored
    data = build(final)
    assert data["rating"] == "REVIEW" and data["complete"] is False and "target_price" not in data


@pytest.mark.unit
@pytest.mark.parametrize("first_line", ["**Rating**: Sell", "**Rating**: Buy or Sell", "Rating: Overweight", ""])
def test_a_typed_rating_that_differs_from_its_rendering_has_no_target(first_line):
    final = ds.state()
    text = final["final_trade_decision"]
    final["final_trade_decision"] = first_line + text[text.index("\n"):]
    data = build(final)
    assert data["complete"] is False and "target_price" not in data
    assert "rating_text_differs" in data["diagnostics"]["observation_violations"]


@pytest.mark.unit
def test_a_structured_hold_with_a_different_rendering_is_incomplete():
    final = ds.state("Hold")
    text = final["final_trade_decision"]
    final["final_trade_decision"] = "**Rating**: Buy" + text[text.index("\n"):]
    data = build(final)
    assert data["complete"] is False and "no_rating" in data["incomplete_reasons"]


@pytest.mark.unit
@pytest.mark.parametrize("text, rating", [
    ("**Rating**: Overweight\n\n**Executive Summary**: s", "Overweight"),
    ("**Rating**: Buy or Sell\n", "REVIEW"),
    ("Intro\n**Rating**: Buy", "REVIEW"),
    ("", "REVIEW"),
    (None, "REVIEW"),
])
def test_rendered_rating(text, rating):
    assert f.rendered_rating(text) == rating


# Item 2: selection.

@pytest.mark.unit
@pytest.mark.parametrize("argument", [{"analysts": ["market"]}, {"analysts": ["market", "news"]}, None])
def test_a_caller_cannot_add_market_to_the_saved_selection(argument):
    """Review 2 and SME 3: saved ["news"], a market report and a matching observation."""
    final = ds.state(run_settings={"analysts": ["news"]})
    data = build(final, settings=argument)
    assert data["complete"] is False and "target_price" not in data
    assert "empty_report:market" in data["incomplete_reasons"]
    assert data["diagnostics"]["run_analysts"] == ["news"]


@pytest.mark.unit
def test_a_caller_can_add_a_required_report():
    final = ds.state(run_settings={"analysts": ["market"]}, news_report="")
    assert build(final)["complete"] is True
    data = build(final, settings={"analysts": ["news"]})
    assert "empty_report:news" in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
def test_the_producer_rules_need_market_in_the_run_selection():
    data = build(ds.state())
    data["diagnostics"]["run_analysts"] = ["news"]
    with pytest.raises(DecisionContractError, match="market analyst"):
        rec.check_producer_rules(data)


# Item 3: visible content.

MARKUP_ONLY = ["<br />", "<br>", "<hr>", "<p></p>", "<p>&nbsp;</p>", "1.", "1.\n2.\n3.", "- \n- ", "<ul><li></li></ul>",
               "<!-- note -->", "| | |\n|---|---|", "**<br/>**", "> "]


@pytest.mark.unit
@pytest.mark.parametrize("value", MARKUP_ONLY)
def test_markup_only_has_no_content(value):
    assert not f.has_content(value)


@pytest.mark.unit
@pytest.mark.parametrize("value", ["<b>Revenue grew</b>", "1. Revenue grew", "&gt; 5% growth", "Up 3%"])
def test_visible_words_have_content(value):
    assert f.has_content(value)


def broken(value, name):
    """The reason of an unusable field: raw HTML (trada-0010) before an empty field."""
    return f"raw_html_in_report:{name}" if f.has_raw_html(value) else f"empty_report:{name}"


@pytest.mark.unit
@pytest.mark.parametrize("value", MARKUP_ONLY)
def test_a_markup_only_market_report_is_empty(value):
    data = build(ds.state(market_report=value))
    assert broken(value, "market") in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
@pytest.mark.parametrize("summary, thesis", [("<br>", "<hr>"), ("<br />", "<p></p>"), ("1.", "<p></p>")])
def test_a_markup_only_structured_narrative_is_empty(summary, thesis):
    data = build(ds.state(fields={"executive_summary": summary, "investment_thesis": thesis}))
    assert broken(thesis, "final_trade_decision") in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
def test_a_markup_only_structured_narrative_through_the_graph(tmp_path, monkeypatch):
    monkeypatch.setitem(sample.SCENARIOS, "complete", sample.Scenario(
        decision={"executive_summary": "<br>", "investment_thesis": "<hr>"}))
    _, record, _ = sample.run(tmp_path, "complete")
    assert record["complete"] is False and "target_price" not in record.as_dict()
    assert "raw_html_in_report:final_trade_decision" in record["incomplete_reasons"]


@pytest.mark.unit
def test_a_markup_only_free_text_hold_is_empty():
    text = "<br />\n\n**Rating**: Hold\n\n<p></p>\n\n" + sample.block(target="not provided")
    data = build(text_state(text))
    assert data["action"] == "hold" and "raw_html_in_report:final_trade_decision" in data["incomplete_reasons"]


@pytest.mark.unit
def test_markup_only_plans_are_empty():
    final = ds.state(investment_plan="**Recommendation**: Buy\n\n**Rationale**: <br>\n\n**Strategic Actions**: <p></p>",
                     trader_investment_plan="<br />\n<hr>")
    reasons = build(final)["incomplete_reasons"]
    assert "raw_html_in_report:investment_plan" in reasons and "raw_html_in_report:trader_investment_plan" in reasons


# Item 4: capture id.

@pytest.mark.unit
def test_a_capture_id_with_a_trailing_newline_is_refused():
    bad = ds.CAPTURE_ID + "\n"
    assert not po.is_capture_id(bad) and po.is_capture_id(ds.CAPTURE_ID)
    data = build(ds.state(obs=ds.observation(capture_id=bad), capture_id=bad))
    assert data["complete"] is False and "target_price" not in data


# Item 5: very long horizon strings and the calendar range.

LONG = "9" * 4301
LONG_TEXT = f"{N}\n\n**Rating**: Overweight\n\n" + sample.block(horizon=LONG, time_horizon="not provided")


@pytest.mark.unit
def test_a_4301_digit_horizon_is_missing():
    assert f.parse_horizon(LONG) == (None, None)
    assert f.horizon_from_time_horizon(f"{LONG} months") == (None, None)
    assert DecisionFields(rating="Buy", executive_summary="s", investment_thesis="t",
                          horizon_days=LONG).horizon_days is None


@pytest.mark.unit
def test_a_4301_digit_horizon_in_the_graph_writes_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "FREE_TEXT", LONG_TEXT)
    _, record, path = sample.run(tmp_path, "free-text")
    assert path.exists() and "horizon_days" not in record.as_dict()


@pytest.mark.unit
def test_a_4301_digit_horizon_in_a_rebuild():
    final = ds.state(text=LONG_TEXT)
    del final["decision_fields"]
    data = build(final)
    assert data["complete"] is False and "horizon_days" not in data


@pytest.mark.unit
@pytest.mark.parametrize("day", ["9999-12-31", "9999-12-30", "2300-01-01"])
def test_sessions_after_a_date_past_the_calendar(day):
    assert us_sessions.nth_session_after(day, 5) is None
