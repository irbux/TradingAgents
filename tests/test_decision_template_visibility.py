"""Check visibility when inline Markdown splits hidden HTML elements."""

import pytest

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.agents.schemas import ResearchPlan, TraderProposal
from tradingagents.dataflows.price_observation import TOOL
from tradingagents.decision import build_decision_record
from tradingagents.decision.fields import has_content, has_raw_html, visible_text

HIDDEN_DRAFT = "<template>**draft only**</template>"

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", [
    pytest.param(HIDDEN_DRAFT, id="template-bold"),
    pytest.param("<template>*draft only*</template>", id="template-italic"),
    pytest.param("<template>`draft only`</template>", id="template-code"),
    pytest.param("<template>[draft only](https://example.org)</template>", id="template-link"),
    pytest.param("<script>**draft only**</script>", id="script-bold"),
    pytest.param("<style>*draft only*</style>", id="style-italic"),
])
def test_inline_markdown_inside_hidden_html_is_raw_html(value):
    # trada-0010 (owner decision 2026-12-09): raw HTML makes a field broken.
    assert has_raw_html(value)


@pytest.mark.parametrize("key, reason, schema, prompt, value", [
    pytest.param("market_report", "market", None, None, HIDDEN_DRAFT, id="market"),
    pytest.param("investment_plan", "investment_plan", ResearchPlan,
                 "As the Research Manager", HIDDEN_DRAFT, id="short-investment-plan"),
    pytest.param("trader_investment_plan", "trader_investment_plan", TraderProposal,
                 "You are a trading agent", HIDDEN_DRAFT, id="short-trader-plan"),
    pytest.param("investment_plan", "investment_plan", ResearchPlan,
                 "As the Research Manager", f"<template>**{ds.NARRATIVE}**</template>",
                 id="investment-plan"),
    pytest.param("trader_investment_plan", "trader_investment_plan", TraderProposal,
                 "You are a trading agent", f"<template>**{ds.NARRATIVE}**</template>",
                 id="trader-plan"),
])
def test_required_field_with_hidden_template_is_empty(tmp_path, key, reason, schema, prompt, value):
    model = sample.model_for(sample.SCENARIOS["complete"])
    if schema is None:
        model.report_for = {TOOL: value}
    else:
        del model.answers[schema]
        model.text_for = lambda messages: value if prompt in str(messages) else None

    state, record, _ = sample.run(tmp_path, "complete", model)
    assert state[key].strip() == value

    data = record.as_dict()
    assert (data["complete"], data["incomplete_reasons"], data.get("target_price")) == (
        False, [f"raw_html_in_report:{reason}"], None,
    )
    assert "target_price" not in data


@pytest.mark.parametrize("value, expected", [
    pytest.param("plain text", "plain text", id="plain-text"),
    pytest.param("**bold** text", "bold text", id="bold-text"),
    pytest.param("```html\n<template>x</template>\n```", "<template>x</template>", id="fenced-html"),
    pytest.param("`<template>`", "<template>", id="inline-code"),
])
def test_visible_market_report_stays_complete(value, expected):
    assert (visible_text(value), has_content(value), has_raw_html(value)) == (expected, True, False)

    data = build_decision_record(ds.state(market_report=value), now=ds.NOW).as_dict()
    assert (data["complete"], data["target_price"]) == (True, 120.0)


def test_visible_html_market_report_is_broken():
    value = "<span>visible text</span>"
    assert (visible_text(value), has_content(value), has_raw_html(value)) == ("visible text", True, True)
    data = build_decision_record(ds.state(market_report=value), now=ds.NOW).as_dict()
    assert (data["complete"], data["incomplete_reasons"]) == (False, ["raw_html_in_report:market"])
    assert "target_price" not in data
