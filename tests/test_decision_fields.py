"""Parsing the decision's numeric fields (trada-0002, from BichengWang/TradingAgents#79)."""

from __future__ import annotations

import math

import pytest

from tradingagents.agents.schemas import PortfolioDecision
from tradingagents.decision.fields import (
    DecisionFields,
    extract_price_target,
    field,
    fields_from_decision,
    fields_from_text,
    horizon_days_from_time_horizon,
    parse_confidence,
    parse_horizon_days,
    parse_money,
    parse_price,
    render_decision,
)

BASE = {"rating": "Buy", "executive_summary": "Build a small position.",
        "investment_thesis": "Supported by supplied evidence."}

# The 10 bad target strings of PR #79's test_reporting, plus "True".
BAD_TARGETS = ["not provided", "n/a", "0", "-10", "NaN", "inf", "10%", "100-120",
               "6 months", "20 basis points", "True"]


@pytest.mark.unit
@pytest.mark.parametrize("target", BAD_TARGETS)
def test_a_bad_target_string_gives_no_target(target):
    assert extract_price_target(f"**Price Target**: {target}") is None
    assert parse_price(target) is None
    assert DecisionFields(**BASE, price_target=target).price_target is None


@pytest.mark.unit
@pytest.mark.parametrize("value", ["n/a", "not provided", "2026-10-01", "15%", "150-160", "150 to 160", "nan",
                                   "inf", "6 months", "20 basis points", "15 percent", "6-month target",
                                   "6 trading days"])
def test_non_prices_are_not_prices(value):
    assert parse_money(value) is None


@pytest.mark.unit
def test_a_formatted_price_is_read():
    assert extract_price_target("**Price Target**: $1,234.50") == 1234.5
    assert DecisionFields(**BASE, price_target="$1,234.50").price_target == 1234.5


@pytest.mark.unit
def test_a_small_target_survives():
    decision = DecisionFields(**BASE, price_target=1e-5)
    assert decision.price_target == 1e-5
    assert extract_price_target(render_decision(decision)) == 1e-5
    assert parse_money("1e-5") == 1e-5


@pytest.mark.unit
def test_a_next_line_value_is_read_but_a_next_line_label_is_not():
    assert extract_price_target("**Price Target**:\n$120") == 120
    assert extract_price_target("**Price Target**:\n**Time Horizon**: 6 months") is None


@pytest.mark.unit
@pytest.mark.parametrize("text", ["**Confidence**: High", "**Confidence:** High", "- **Confidence:** **High**",
                                  "| Confidence | High |"])
def test_confidence_label_formats(text):
    assert field(text, "Confidence") == "High"
    assert fields_from_text(text)["confidence"] == 0.8


@pytest.mark.unit
@pytest.mark.parametrize("written, expected", [
    (0.65, 0.65), ("0.65", 0.65), ("65%", 0.65), ("High", 0.8), (" MEDIUM ", 0.6), ("low", 0.3),
    (0, 0.0), (1, 1.0), ("0.7 (strong evidence)", 0.7),
    (1.7, None), ("1.7", None), (-0.1, None), ("-0.1", None), ("very confident", None), ("None", None),
    (None, None), (True, None), (False, None), (float("nan"), None), ("0.6-0.8", None), ("high to medium", None),
])
def test_confidence(written, expected):
    assert parse_confidence(written) == expected
    assert DecisionFields(**BASE, confidence=written).confidence == expected


@pytest.mark.unit
@pytest.mark.parametrize("written, expected", [
    (90, 90), ("90", 90), (90.0, 90), ("90 days", 90),
    (0, None), (-5, None), ("-5", None), (2.5, None), ("2.5", None), ("3-6 months", None), (True, None), (None, None),
])
def test_horizon_days(written, expected):
    assert parse_horizon_days(written) == expected
    assert DecisionFields(**BASE, horizon_days=written).horizon_days == expected


@pytest.mark.unit
@pytest.mark.parametrize("text, days", [("3-6 months", 90), ("3–6 months", 90), ("2 weeks", 14), ("1 year", 365),
                                        ("1 quarter", 91), ("10 trading days", 10), ("12-month", 360),
                                        ("not provided", None), ("long term", None), (None, None)])
def test_horizon_from_time_horizon(text, days):
    assert horizon_days_from_time_horizon(text) == days


@pytest.mark.unit
def test_time_horizon_derives_horizon_days_when_missing():
    decision = DecisionFields(**BASE, time_horizon="3-6 months")
    assert decision.horizon_days is None
    assert fields_from_decision(decision)["horizon_days"] == 90
    assert fields_from_text("**Time Horizon**: 3-6 months")["horizon_days"] == 90
    # An explicit horizon wins over the text.
    assert fields_from_decision(DecisionFields(**BASE, time_horizon="3-6 months", horizon_days=30))[
        "horizon_days"] == 30


@pytest.mark.unit
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), "NaN", "Infinity", 0, -1, True,
                                     {}, [], "10%", "100-120"])
def test_a_bad_numeric_field_drops_only_that_field(invalid):
    decision = DecisionFields.model_validate({**BASE, "price_target": invalid, "current_price": invalid,
                                              "confidence": 0.7, "horizon_days": 90})
    assert decision.price_target is None and decision.current_price is None
    assert decision.rating.value == "Buy"
    assert decision.executive_summary == BASE["executive_summary"]
    assert decision.investment_thesis == BASE["investment_thesis"]
    assert decision.confidence == 0.7 and decision.horizon_days == 90
    dumped = decision.model_dump_json()
    assert "NaN" not in dumped and "Infinity" not in dumped


@pytest.mark.unit
def test_bad_confidence_and_horizon_keep_the_rest():
    decision = DecisionFields(**BASE, price_target=120, confidence="very confident", horizon_days="3-6 months")
    assert (decision.price_target, decision.confidence, decision.horizon_days) == (120.0, None, None)
    assert decision.rating.value == "Buy"


@pytest.mark.unit
def test_the_schema_has_a_docstring_and_no_numeric_constraints():
    assert DecisionFields.__doc__ and "target price" in DecisionFields.__doc__
    properties = DecisionFields.model_json_schema()["properties"]
    for name in ("price_target", "current_price", "confidence", "horizon_days"):
        assert not {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"} & set(
            str(properties[name])), name


@pytest.mark.unit
def test_render_adds_three_lines_and_no_rating_word():
    text = render_decision(DecisionFields(**BASE, price_target=120, current_price=100.5, confidence=0.7,
                                          horizon_days=90, time_horizon="3 months"))
    assert "**Price Target**: 120.0" in text
    assert "**Current Price**: 100.5" in text
    assert "**Confidence**: 0.7" in text
    assert "**Horizon Days**: 90" in text
    new_lines = text.split("**Time Horizon**")[1]
    assert "rating" not in new_lines.lower()
    missing = render_decision(DecisionFields(**BASE))
    for label in ("Current Price", "Confidence", "Horizon Days"):
        assert f"**{label}**: not provided" in missing


@pytest.mark.unit
def test_a_rendered_decision_reads_back_the_same_fields():
    decision = DecisionFields(**BASE, price_target=120, current_price=100.5, confidence=0.7, horizon_days=90)
    fields = fields_from_text(render_decision(decision))
    assert fields == fields_from_decision(decision)
    assert fields["target_price"] == 120.0 and fields["horizon_days"] == 90


@pytest.mark.unit
def test_a_plain_portfolio_decision_or_a_mock_reads_as_missing_fields():
    from unittest.mock import MagicMock

    plain = fields_from_decision(PortfolioDecision(**BASE, price_target=215.0, time_horizon="3-6 months"))
    assert plain["target_price"] == 215.0
    assert plain["confidence"] is None and plain["current_price"] is None
    assert plain["horizon_days"] == 90
    mocked = fields_from_decision(MagicMock())
    assert all(v is None for v in mocked.values())
    assert all(not (isinstance(v, float) and math.isnan(v)) for v in plain.values())
