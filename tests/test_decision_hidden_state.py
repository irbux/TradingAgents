"""Hidden HTML elements and word boundaries in the visible text of a field (trada-0010)."""

import pytest

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.decision import build_decision_record
from tradingagents.decision.fields import has_content, manager_rating, visible_text
from tradingagents.decision.record import MIN_NARRATIVE_WORDS, narrative_words

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value, expected", [
    pytest.param("<template>**draft**</template> **shown**", "shown", id="text-after-hidden"),
    pytest.param("**a** <template>*b*</template> `c`", "a c", id="code-after-hidden"),
    pytest.param("<template>**a** `</template>` *b*</template>", "", id="code-does-not-close"),
    pytest.param("`<template>` **shown**", "<template> shown", id="code-does-not-open"),
    pytest.param("<template>**a** <template>*b*</template> c</template> d", "d", id="nested-hidden"),
    pytest.param("<style>**a**</style> <script>*b*</script> e", "e", id="style-then-script"),
])
def test_hidden_state_spans_text_nodes(value, expected):
    assert visible_text(value) == expected
    assert has_content(value) is bool(expected)


# Review findings at 09eeea728 (trada-0010, round 2).

def test_a_placeholder_split_by_code_is_an_empty_market_report():
    value = "not&nbsp`provided`"
    assert visible_text(value) == "not provided" and not has_content(value)
    data = build_decision_record(ds.state(market_report=value), now=ds.NOW).as_dict()
    assert (data["complete"], data["incomplete_reasons"]) == (False, ["empty_report:market"])
    assert "target_price" not in data


def test_code_cannot_complete_a_closing_tag():
    value = "<template>**draft**</tem`x`plate>still hidden</template>"
    assert (visible_text(value), has_content(value)) == ("", False)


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
