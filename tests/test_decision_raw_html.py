"""Reports and plans are plain Markdown: raw HTML makes a required field broken (trada-0010).

Owner decision 2026-12-09. A required field with an HTML token other than
``<br>`` or ``<hr>`` gives ``raw_html_in_report:<field>`` and no target. HTML
shown as code and escaped text are plain visible text.
"""

import pytest

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.agents.schemas import ResearchPlan, TraderProposal
from tradingagents.dataflows.price_observation import TOOL
from tradingagents.decision import build_decision_record
from tradingagents.decision.fields import has_content, has_raw_html, manager_rating, visible_text
from tradingagents.decision.record import (
    MIN_NARRATIVE_WORDS,
    REASON_ORDER,
    DecisionContractError,
    check_producer_rules,
    narrative_words,
)

pytestmark = pytest.mark.unit

LINKS = " ".join(["[ ](https://example.org)"] * 20)

# Every HTML case of the QA and review reports of trada-0010.
RAW_HTML = [
    pytest.param("<template>**draft only**</template>", id="template-bold"),
    pytest.param("<template>*draft only*</template>", id="template-italic"),
    pytest.param("<template>`draft only`</template>", id="template-code"),
    pytest.param("<template>[draft only](https://example.org)</template>", id="template-link"),
    pytest.param("<script>**draft only**</script>", id="script-bold"),
    pytest.param("<style>*draft only*</style>", id="style-italic"),
    pytest.param("<template>draft</template>", id="template"),
    pytest.param("<template>**draft**</template> **shown**", id="text-after-template"),
    pytest.param("**a** <template>*b*</template> `c`", id="code-after-template"),
    pytest.param("<template>**a** `</template>` *b*</template>", id="code-does-not-close"),
    pytest.param("<template>**a** <template>*b*</template> c</template> d", id="nested-template"),
    pytest.param("<style>**a**</style> <script>*b*</script> e", id="style-then-script"),
    pytest.param("<template>**draft**</tem`x`plate>still hidden</template>", id="split-tag-across-code"),
    pytest.param("<div>**not provided**</div>", id="div-with-markdown"),
    pytest.param(f"<div>{LINKS}</div>", id="div-with-links"),
    pytest.param("<div>\n`<template>`\n</div>", id="div-with-code"),
    pytest.param("<div>\n\n```\n<template>example</template>\n```\n\n</div>", id="fence-inside-div"),
    pytest.param("Rating: <div>**Buy**</div>", id="rating-in-div"),
    pytest.param(': <style>p::before{content:"</template>draft"}</style>', id="quoted-end-tag-in-css"),
    pytest.param('<style>p::before{content:"<template>"}</style> Revenue grew', id="quoted-start-tag-in-css"),
    pytest.param(": <script>const s = '</template>draft';</script>", id="quoted-end-tag-in-js"),
    pytest.param("<span>visible text</span>", id="visible-span"),
    pytest.param("<p>Revenue grew</p>", id="visible-paragraph"),
    pytest.param("Revenue grew <!-- note -->", id="comment"),
    pytest.param("<!DOCTYPE html>\nRevenue grew", id="declaration"),
    pytest.param("<?xml version='1.0'?> Revenue grew", id="processing-instruction"),
    pytest.param("<br class=\"x\"> Revenue grew", id="br-with-attribute"),
    pytest.param("<hr>\nRevenue grew", id="text-in-hr-block"),
]


@pytest.mark.parametrize("value", RAW_HTML)
def test_raw_html_is_found(value):
    assert has_raw_html(value)


@pytest.mark.parametrize("value", RAW_HTML)
@pytest.mark.parametrize("key, name", [
    ("market_report", "market"),
    ("news_report", "news"),
    ("investment_plan", "investment_plan"),
    ("trader_investment_plan", "trader_investment_plan"),
])
def test_raw_html_in_a_report_or_plan_is_broken(key, name, value):
    data = build_decision_record(ds.state(**{key: f"{ds.NARRATIVE}\n\n{value}"}), now=ds.NOW).as_dict()
    assert (data["complete"], data["incomplete_reasons"]) == (False, [f"raw_html_in_report:{name}"])
    assert "target_price" not in data


@pytest.mark.parametrize("value", RAW_HTML)
def test_raw_html_in_the_decision_narrative_is_broken(value):
    final = ds.state(fields={"investment_thesis": f"{ds.NARRATIVE}\n\n{value}"})
    data = build_decision_record(final, now=ds.NOW).as_dict()
    assert (data["complete"], data["incomplete_reasons"]) == (False, ["raw_html_in_report:final_trade_decision"])
    assert "target_price" not in data


def test_raw_html_in_a_free_text_decision_is_broken():
    text = f"{ds.NARRATIVE} <div>**Buy**</div>\n\n**Rating**: Hold\n\n" + sample.block(target="not provided")
    final = ds.state(text=text)
    final["decision_fields"]["source"] = "free_text"
    data = build_decision_record(final, now=ds.NOW).as_dict()
    assert "raw_html_in_report:final_trade_decision" in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.parametrize("key, name", [("market_report", "market"), ("investment_plan", "investment_plan"),
                                       ("trader_investment_plan", "trader_investment_plan")])
def test_raw_html_through_the_graph(tmp_path, key, name):
    value = f"<div>**{ds.NARRATIVE}**</div>"
    model = sample.model_for(sample.SCENARIOS["complete"])
    if key == "market_report":
        model.report_for = {TOOL: value}
    else:
        schema, prompt = {"investment_plan": (ResearchPlan, "As the Research Manager"),
                          "trader_investment_plan": (TraderProposal, "You are a trading agent")}[key]
        del model.answers[schema]
        model.text_for = lambda messages: value if prompt in str(messages) else None
    state, record, path = sample.run(tmp_path, "complete", model)
    assert state[key].strip() == value and path.exists()
    data = record.as_dict()
    assert (data["complete"], data["incomplete_reasons"]) == (False, [f"raw_html_in_report:{name}"])
    assert "target_price" not in data


def test_the_reasons_are_known():
    for name in ("market", "sentiment", "news", "fundamentals", "investment_plan", "trader_investment_plan",
                 "final_trade_decision"):
        assert f"raw_html_in_report:{name}" in REASON_ORDER


@pytest.mark.parametrize("change", [
    lambda d: d["analyst_reports"].update(market=d["analyst_reports"]["market"] + " <div>x</div>"),
    lambda d: d.update(decision_text=d["decision_text"] + "\n\n<!-- note -->"),
])
def test_the_writer_refuses_a_complete_record_with_raw_html(change):
    data = build_decision_record(ds.state(), now=ds.NOW).as_dict()
    check_producer_rules(data)
    change(data)
    with pytest.raises(DecisionContractError, match="raw HTML"):
        check_producer_rules(data)


# Controls: visible text as on 2b14b4de3, and a complete buy at 120.
CONTROLS = [
    pytest.param("plain text", "plain text", id="plain-text"),
    pytest.param("R&**D** spending rose", "R& D spending rose", id="r-and-d"),
    pytest.param("**bold** text", "bold text", id="bold"),
    pytest.param("line one<br>line two", "line one line two", id="br"),
    pytest.param("a<BR/>b", "a b", id="br-upper"),
    pytest.param("x<br />y", "x y", id="br-spaced"),
    pytest.param("Revenue grew\n\n<hr>\n\nMargins held", "Revenue grew Margins held", id="hr"),
    pytest.param("Revenue grew\n\n<HR/>", "Revenue grew", id="hr-upper"),
    pytest.param("`<template>`", "<template>", id="inline-code"),
    pytest.param("```html\n<template>x</template>\n```", "<template>x</template>", id="fenced-code"),
    pytest.param("    <div>indented</div>", "<div>indented</div>", id="indented-code"),
]


@pytest.mark.parametrize("value, expected", CONTROLS)
def test_plain_markdown_stays_complete(value, expected):
    assert (visible_text(value), has_content(value), has_raw_html(value)) == (expected, True, False)
    data = build_decision_record(ds.state(market_report=value), now=ds.NOW).as_dict()
    assert (data["complete"], data["target_price"]) == (True, 120.0)


def test_escaped_html_is_plain_text_and_raw_html_is_broken():
    # A departure from 2b14b4de3, which read escaped tags as HTML: the reader sees the tags as text.
    escaped, raw = "&lt;template&gt;draft&lt;/template&gt;", "<template>draft</template>"
    assert (visible_text(escaped), has_raw_html(escaped)) == ("<template>draft</template>", False)
    data = build_decision_record(ds.state(market_report=escaped), now=ds.NOW).as_dict()
    assert (data["complete"], data["target_price"]) == (True, 120.0)
    assert has_raw_html(raw)
    data = build_decision_record(ds.state(market_report=raw), now=ds.NOW).as_dict()
    assert (data["complete"], data["incomplete_reasons"]) == (False, ["raw_html_in_report:market"])


# The 13 sample scenarios give the same records as on 2b14b4de3.
@pytest.mark.parametrize("name, expected", [
    ("complete", ("buy", True, [], 120.0)),
    ("missing-target", ("buy", False, ["missing_target_price"], None)),
    ("inconsistent-target", ("buy", False, ["target_inconsistent_with_action"], None)),
    ("complete-buy", ("buy", True, [], 120.0)),
    ("complete-sell", ("sell", True, [], 95.0)),
    ("free-text", ("hold", False, ["no_rating", "unstructured_manager_answer"], None)),
    ("no-observation", ("buy", False, ["evidence_reference_mismatch"], None)),
    ("provisional", ("buy", False, ["evidence_reference_mismatch"], None)),
    ("historical", ("buy", False, ["price_basis_unproven"], None)),
    ("fallback-vendor", ("buy", False, ["evidence_reference_mismatch"], None)),
    ("unsupported", ("buy", False, ["instrument_not_supported"], None)),
    ("unsupported-hold", ("hold", True, [], None)),
    ("alias", ("buy", False, ["instrument_identity_unproven", "instrument_not_supported",
                              "evidence_reference_mismatch"], None)),
])
def test_the_sample_scenarios_are_as_on_the_base(tmp_path, name, expected):
    assert set(sample.SCENARIOS) == {"complete", "missing-target", "inconsistent-target", "complete-buy",
                                     "complete-sell", "free-text", "no-observation", "provisional", "historical",
                                     "fallback-vendor", "unsupported", "unsupported-hold", "alias"}
    _, record, _ = sample.run(tmp_path, name)
    data = record.as_dict()
    assert (data["action"], data["complete"], data["incomplete_reasons"], data.get("target_price")) == expected


# Review findings at 09eeea728 (trada-0010, round 2).

def test_a_placeholder_split_by_code_is_an_empty_market_report():
    value = "not&nbsp`provided`"
    assert visible_text(value) == "not provided" and not has_content(value)
    data = build_decision_record(ds.state(market_report=value), now=ds.NOW).as_dict()
    assert (data["complete"], data["incomplete_reasons"]) == (False, ["empty_report:market"])
    assert "target_price" not in data


def test_an_unfinished_tag_keeps_its_text():
    line = "Rating: Buy <**provisional**>"
    assert visible_text(line) == "Rating: Buy < provisional >"
    assert manager_rating(line) == "REVIEW"
    data = build_decision_record(ds.state(text=f"{ds.NARRATIVE}\n\n{line}\n"), now=ds.NOW).as_dict()
    assert data["diagnostics"]["text_rating"] == "REVIEW"


def test_a_character_reference_keeps_word_boundaries_at_the_threshold():
    plan = " ".join(ds.NARRATIVE.split()[:18]) + " R&**D**"
    assert narrative_words(plan) == MIN_NARRATIVE_WORDS == 20
    data = build_decision_record(ds.state(investment_plan=plan), now=ds.NOW).as_dict()
    assert (data["complete"], data["target_price"]) == (True, 120.0)


# Counts that narrative_words gave on 2b14b4de3 for the sample narratives.
@pytest.mark.parametrize("value, words", [
    pytest.param(ds.NARRATIVE, 28, id="narrative"),
    pytest.param(ds.RESEARCH_PLAN, 10, id="research-plan"),
    pytest.param(ds.TRADER_PLAN, 11, id="trader-plan"),
    pytest.param(ds.state()["sentiment_report"], 4, id="sentiment-report"),
    pytest.param(ds.state()["final_trade_decision"], 15, id="final-decision"),
    pytest.param(sample.FREE_TEXT, 30, id="free-text"),
])
def test_narrative_words_are_as_on_the_base(value, words):
    assert narrative_words(value) == words
