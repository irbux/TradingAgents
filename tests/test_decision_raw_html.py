"""Reports and plans are plain Markdown: raw HTML makes a required field broken (trada-0010).

Owner decisions 2026-12-09. A required field with any HTML token, ``<br>`` and
``<hr>`` included, gives ``raw_html_in_report:<field>`` and no target. HTML shown
as code and escaped text are plain visible text. The builder and the writer use
the same required fields (``report_reasons``).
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
from tradingagents.decision.writer import write_decision_file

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
    # No exception for line breaks and rules (owner decision, extra round).
    pytest.param("line one<br>line two", id="br"),
    pytest.param("a<BR/>b", id="br-upper"),
    pytest.param("x<br />y", id="br-spaced"),
    pytest.param("Revenue grew\n\n<hr>\n\nMargins held", id="hr"),
    pytest.param("Revenue grew\n\n<HR/>", id="hr-upper"),
    pytest.param("<hr><br>\n\nMargins held", id="adjacent-hr-br"),
    pytest.param("<hr>\n```html\n<b>x</b>\n```", id="hr-before-fence"),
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


# Extra round (owner decision 2026-12-09): one required-field rule for the builder and the writer.

SPAN = "Revenue <span>rose</span>"


def test_the_writer_refuses_an_incomplete_record_without_its_raw_html_reason(tmp_path):
    final = ds.state(market_report=f"{ds.NARRATIVE} {SPAN}", fields={"price_target": None})
    data = build_decision_record(final, now=ds.NOW).as_dict()
    assert data["incomplete_reasons"] == ["missing_target_price", "raw_html_in_report:market"]
    assert write_decision_file(data, tmp_path / "ok").exists()

    data["incomplete_reasons"] = ["missing_target_price"]     # a legacy record without the reason
    with pytest.raises(DecisionContractError, match=r"raw HTML without its reason \(raw_html_in_report:market\)"):
        write_decision_file(data, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


def test_the_writer_refuses_a_raw_html_reason_for_a_plain_field(tmp_path):
    data = build_decision_record(ds.state(fields={"price_target": None}), now=ds.NOW).as_dict()
    data["incomplete_reasons"] = ["missing_target_price", "raw_html_in_report:market"]
    with pytest.raises(DecisionContractError, match="not required or has no raw HTML"):
        write_decision_file(data, tmp_path)


@pytest.mark.parametrize("news", [SPAN, "<div>rose</div>"])
def test_an_unselected_raw_report_does_not_change_a_rebuild(tmp_path, news):
    final = ds.state(news_report=news, run_settings={"analysts": ["market"]})
    record = build_decision_record(final, now=ds.NOW)
    data = record.as_dict()
    assert (data["complete"], data["incomplete_reasons"], data["target_price"]) == (True, [], 120.0)
    assert write_decision_file(record, tmp_path).exists()


def test_a_market_report_outside_the_saved_selection_gets_one_reason(tmp_path):
    # The caller requires market, the run did not select it, and the report has raw HTML.
    final = ds.state(market_report=f"{ds.NARRATIVE} {SPAN}", run_settings={"analysts": ["news"]})
    record = build_decision_record(final, settings={"analysts": ["market", "news"]}, now=ds.NOW)
    data = record.as_dict()
    assert [r for r in data["incomplete_reasons"] if r.endswith(":market")] == ["empty_report:market"]
    assert "target_price" not in data and write_decision_file(record, tmp_path / "ok").exists()

    data["incomplete_reasons"] = sorted({*data["incomplete_reasons"], "raw_html_in_report:market"},
                                        key=REASON_ORDER.index)
    with pytest.raises(DecisionContractError, match="both an empty_report and a raw_html_in_report"):
        write_decision_file(data, tmp_path / "refused")


def test_a_raw_report_without_visible_text_is_kept_for_the_writer():
    # The record keeps the raw report, so the writer can check its reason.
    data = build_decision_record(ds.state(market_report="<!-- note -->"), now=ds.NOW).as_dict()
    assert data["incomplete_reasons"] == ["raw_html_in_report:market"]
    assert data["analyst_reports"]["market"] == "<!-- note -->"


# The agents that write a required field are told to write plain Markdown (owner decision 2026-12-09).

def test_each_writing_agent_is_told_to_write_plain_markdown(tmp_path):
    from tradingagents.decision.prompts import PLAIN_MARKDOWN

    assert PLAIN_MARKDOWN.strip() == "Write plain Markdown only and do not include any HTML tags."
    prompts = []
    model = sample.model_for(sample.SCENARIOS["complete"])
    model.on_call = lambda kind, messages: prompts.append(str(messages))
    _, record, _ = sample.run(tmp_path, "complete", model)
    assert (record["complete"], record["target_price"]) == (True, 120.0)
    for marker in ("tasked with analyzing financial markets",          # market analyst
                   "financial market sentiment analyst",               # sentiment analyst
                   "You are a news researcher",                        # news analyst
                   "analyzing fundamental information",                # fundamentals analyst
                   "As the Research Manager",                          # investment plan
                   "You are a trading agent",                          # trader plan
                   "As the Portfolio Manager"):                        # final decision
        found = [p for p in prompts if marker in p]
        assert found and all(PLAIN_MARKDOWN.strip() in p for p in found), marker


# Tiny fix (owner decision 2026-12-09): an unknown caller selection keeps the valid saved one.

UNKNOWN = {"analysts": ["market", "astrology"]}


def test_a_rebuild_with_an_unknown_caller_analyst_is_incomplete(tmp_path):
    state, record, _ = sample.run(tmp_path / "run", "complete")
    assert (record["complete"], record["target_price"]) == (True, 120.0)
    rebuilt = build_decision_record(state, settings=UNKNOWN)
    data = rebuilt.as_dict()
    assert (data["complete"], data["incomplete_reasons"]) == (False, ["analyst_selection_unknown"])
    assert "target_price" not in data
    assert data["diagnostics"]["run_analysts"] == state["run_settings"]["analysts"]
    assert write_decision_file(rebuilt, tmp_path / "rebuilt").exists()


def test_the_writer_accepts_the_base_record_for_an_unknown_caller_analyst(tmp_path):
    # 2b14b4de3 wrote this record without diagnostics.run_analysts.
    state, _, _ = sample.run(tmp_path / "run", "complete")
    data = build_decision_record(state, settings=UNKNOWN).as_dict()
    del data["diagnostics"]["run_analysts"]
    assert data["action"] == "buy" and data["incomplete_reasons"] == ["analyst_selection_unknown"]
    assert write_decision_file(data, tmp_path / "base").exists()


# QA at 2123e6898: the writer takes the required fields from the record's recorded selection.

def _incomplete_raw_market():
    final = ds.state(market_report=f"{ds.NARRATIVE} {SPAN}", fields={"price_target": None},
                     run_settings={"analysts": ["market", "news"]})
    data = build_decision_record(final, now=ds.NOW).as_dict()
    assert data["incomplete_reasons"] == ["missing_target_price", "raw_html_in_report:market"]
    data["incomplete_reasons"] = ["missing_target_price"]
    return data


def test_a_malformed_reason_is_a_contract_error(tmp_path):
    data = build_decision_record(ds.state(fields={"price_target": None}), now=ds.NOW).as_dict()
    data["incomplete_reasons"] = ["missing_target_price", {"reason": "x"}]
    with pytest.raises(DecisionContractError, match="incomplete_reasons must list known reason names"):
        check_producer_rules(data)


@pytest.mark.parametrize("settings", [None, {"analysts": ["news"]}], ids=["no-settings", "settings-omit-market"])
def test_the_writer_reads_the_recorded_run_selection(tmp_path, settings):
    data = _incomplete_raw_market()
    if settings is None:
        del data["settings"]
    else:
        data["settings"] = settings
    assert data["diagnostics"]["run_analysts"] == ["market", "news"]
    with pytest.raises(DecisionContractError, match=r"without its reason \(raw_html_in_report:market\)"):
        write_decision_file(data, tmp_path)
    assert not tmp_path.exists() or not any(tmp_path.iterdir())


def test_the_writer_refuses_a_raw_html_reason_for_an_unselected_report(tmp_path):
    final = ds.state(fields={"price_target": None}, run_settings={"analysts": ["market"]})
    data = build_decision_record(final, now=ds.NOW).as_dict()
    assert "news" in data["analyst_reports"] and not has_raw_html(data["analyst_reports"]["news"])
    data["incomplete_reasons"] = ["missing_target_price", "raw_html_in_report:news"]
    with pytest.raises(DecisionContractError, match=r"not required or has no raw HTML \(raw_html_in_report:news\)"):
        write_decision_file(data, tmp_path)
