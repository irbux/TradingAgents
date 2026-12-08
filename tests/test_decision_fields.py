"""Decision fields: strict whole-value parsers and the field block (trada-0002, tests T1 to T4).

Parser cases reuse inputs of BichengWang/TradingAgents#79 (tests/test_reporting.py,
tests/test_build_reports_site.py).
"""

from __future__ import annotations

import math

import pytest

from tradingagents.agents.schemas import PortfolioDecision, render_pm_decision
from tradingagents.decision import fields as f
from tradingagents.decision.fields import DecisionFields

ACCEPTED_PRICES = [("120", 120.0), ("120.5", 120.5), ("$1,234.50", 1234.5), ("USD 120", 120.0),
                   ("120 USD", 120.0), ("1e-05", 1e-05), ("US$120", 120.0), ("**$120.00**", 120.0), ("120.", 120.0)]
REJECTED_PRICES = ["¥120", "€120", "£120", "120 EUR", "12,50", "120,50", "1,2345", "120 or 140", "120-140",
                   "120 to 140", "120/140", "120 (base case)", "~120", "about 120", "10%", "-10", "0", "NaN",
                   "inf", "True", "not provided", "no target", "n/a", "6 months", "20 basis points", "100-120", ""]


def block(**values) -> str:
    lines = [f"{label}: {value}" for label, value in values.items()]
    return "### Decision Fields\n" + "\n".join(lines)


def text_value(label: str, value: str) -> dict:
    return f.fields_from_text("Narrative.\n\n" + block(**{label: value}).replace("_", " "))


# T1 price.

@pytest.mark.unit
@pytest.mark.parametrize("raw, expected", ACCEPTED_PRICES)
def test_accepted_prices(raw, expected):
    assert f.parse_price(raw) == expected
    assert DecisionFields(rating="Buy", executive_summary="e", investment_thesis="t",
                          price_target=raw).price_target == expected
    assert f.fields_from_text(f"### Decision Fields\nPrice Target: {raw}")["target_price"] == expected


@pytest.mark.unit
@pytest.mark.parametrize("raw", REJECTED_PRICES)
def test_rejected_prices(raw):
    assert f.parse_price(raw) is None
    decision = DecisionFields(rating="Buy", executive_summary="e", investment_thesis="t", price_target=raw,
                              current_price=raw)
    assert (decision.price_target, decision.current_price) == (None, None)
    assert f.fields_from_text(f"### Decision Fields\nPrice Target: {raw}")["target_price"] is None


@pytest.mark.unit
@pytest.mark.parametrize("raw", [0, -10, 0.0, float("nan"), float("inf"), True, False, None, [120], {"v": 1}])
def test_rejected_typed_prices(raw):
    assert f.parse_price(raw) is None


@pytest.mark.unit
def test_typed_prices():
    assert f.parse_price(120) == 120.0 and isinstance(f.parse_price(120), float)
    assert f.parse_price(1e-05) == 1e-05


# T2 confidence.

@pytest.mark.unit
@pytest.mark.parametrize("raw, value, source", [
    ("0.65", 0.65, "number"), (0.65, 0.65, "number"), ("65%", 0.65, "percent"), ("High", 0.8, "label"),
    (" MEDIUM ", 0.6, "label"), ("low.", 0.3, "label"), ("1e-05", 1e-05, "number"), (1, 1.0, "number"),
    ("0", 0.0, "number"), ("100%", 1.0, "percent"),
])
def test_confidence_is_read(raw, value, source):
    assert f.parse_confidence_detail(raw) == (value, source)
    decision = DecisionFields(rating="Buy", executive_summary="e", investment_thesis="t", confidence=raw)
    assert decision.confidence == value
    fields = f.fields_from_decision(decision)
    assert (fields["confidence"], fields["confidence_source"]) == (value, source)
    assert fields["confidence_raw"] == str(raw)[:80]
    assert f.fields_from_text(block(Confidence=raw))["confidence"] == value


@pytest.mark.unit
@pytest.mark.parametrize("raw", ["0.7 out of 10", "high uncertainty", "High (strong evidence)", "high to medium",
                                 "1.7", "-0.1", "very confident", None, True, False, float("nan"), "101%", "", "7/10"])
def test_confidence_is_missing(raw):
    assert f.parse_confidence(raw) is None
    assert DecisionFields(rating="Buy", executive_summary="e", investment_thesis="t", confidence=raw).confidence is None


# T3 horizon.

@pytest.mark.unit
@pytest.mark.parametrize("raw, days", [(90, 90), ("90", 90), ("90 days", 90), ("90 calendar days", 90), (90.0, 90)])
def test_horizon_days(raw, days):
    assert f.parse_horizon_days(raw) == days
    assert DecisionFields(rating="Buy", executive_summary="e", investment_thesis="t", horizon_days=raw).horizon_days == days


@pytest.mark.unit
@pytest.mark.parametrize("raw", [0, -5, 2.5, "3-6 months", True, None, "ninety", "90 months", float("nan")])
def test_bad_horizon_days(raw):
    assert f.parse_horizon_days(raw) is None


@pytest.mark.unit
@pytest.mark.parametrize("trade_date, raw, days, review", [
    ("2026-11-25", "10 trading days", 15, "2026-12-10"),
    ("2026-11-29", "1 trading day", 1, "2026-11-30"),
    ("2026-11-25", "10 business days", 15, "2026-12-10"),
    ("2026-11-25", "10 sessions", 15, "2026-12-10"),
])
def test_session_counts_are_converted_with_the_trade_date(trade_date, raw, days, review):
    fields = f.resolve_horizon(f.fields_from_text(block(**{"Horizon Days": raw})), trade_date)
    assert fields["horizon_days"] == days
    assert fields["horizon_days_source"] == "converted_from_sessions"
    assert fields["horizon_raw"] == raw
    assert f.review_date(trade_date, fields["horizon_days"]) == review
    structured = DecisionFields(rating="Buy", executive_summary="e", investment_thesis="t", horizon_days=raw)
    assert structured.horizon_days is None
    typed = f.resolve_horizon(f.fields_from_decision(structured), trade_date)
    assert (typed["horizon_days"], typed["horizon_raw"]) == (days, raw)


@pytest.mark.unit
def test_session_count_past_the_calendar_is_missing():
    fields = f.resolve_horizon(f.fields_from_text(block(**{"Horizon Days": "10 trading days"})), "2035-12-28")
    assert fields["horizon_days"] is None and fields["horizon_days_source"] is None


@pytest.mark.unit
@pytest.mark.parametrize("time_horizon, days", [("3-6 months", 90), ("3 months", 90), ("2 weeks", 14),
                                                ("1 quarter", 91), ("1 year", 365), ("3 to 6 months", 90),
                                                ("-3 months", None), ("1.5 years", None),
                                                ("within 3 months", None), ("6-3 months", None),
                                                ("3-3 months", None), ("long term", None)])
def test_horizon_derived_from_time_horizon(time_horizon, days):
    fields = f.fields_from_text(block(**{"Time Horizon": time_horizon}))
    assert fields["horizon_days"] == days
    assert fields["horizon_days_source"] == ("derived_from_text" if days else None)
    assert fields["time_horizon"] == time_horizon


# T4 field block.

@pytest.mark.unit
def test_a_target_outside_the_block_is_never_read():
    text = "Price Target: 200\n\nThe thesis quotes Price Target: 200 from an analyst."
    fields = f.fields_from_text(text)
    assert (fields["target_price"], fields["fields_block"]) == (None, "absent")

    with_block = text + "\n\n" + block(**{"Price Target": "120"})
    assert f.fields_from_text(with_block)["target_price"] == 120.0
    assert f.fields_from_text(text + "\n\n" + block(**{"Price Target": "not provided"}))["target_price"] is None


@pytest.mark.unit
@pytest.mark.parametrize("text, status", [
    (block(**{"Price Target": "120"}) + "\n\n" + block(**{"Price Target": "130"}), "multiple"),
    (block(**{"Price Target": "120", "Stop Loss": "90"}), "invalid"),
    (block(**{"Price Target": "120"}) + "\nPrice Target: 130", "invalid"),
    (block(**{"Price Target": "120"}) + "\nsome closing words", "invalid"),
    ("no block here", "absent"),
    ("", "absent"),
    (None, "absent"),
])
def test_block_status(text, status):
    fields = f.fields_from_text(text)
    assert fields["fields_block"] == status
    assert all(fields[k] is None for k in ("target_price", "confidence", "horizon_days"))


@pytest.mark.unit
@pytest.mark.parametrize("heading", ["# Decision Fields", "###### Decision Fields", "  ### Decision Fields  "])
def test_heading_levels(heading):
    status, values = f.read_field_block(f"{heading}\n- **Price Target**: 120\n\n**Confidence**: 0.7")
    assert status == "ok" and values == {"Price Target": "120", "Confidence": "0.7"}


@pytest.mark.unit
def test_render_decision_ends_with_the_block_and_reads_back():
    decision = DecisionFields(rating="Overweight", executive_summary="e", investment_thesis="t", price_target=120,
                              confidence=1e-05, horizon_days=90, time_horizon="3 months", current_price=100.5)
    text = f.render_decision(decision)
    assert text.startswith(render_pm_decision(decision))
    assert text.rstrip().splitlines()[-6] == f.BLOCK_HEADING
    back = f.fields_from_text(text)
    assert (back["target_price"], back["confidence"], back["horizon_days"], back["current_price"]) == (
        120.0, 1e-05, 90, 100.5)
    assert back["fields_block"] == "ok"


@pytest.mark.unit
def test_missing_values_print_not_provided():
    decision = DecisionFields(rating="Hold", executive_summary="e", investment_thesis="t")
    text = f.render_decision(decision)
    assert "Price Target: not provided" in text and "Confidence: not provided" in text


@pytest.mark.unit
def test_a_bad_field_drops_only_that_field():
    decision = DecisionFields(rating="Buy", executive_summary="Keep.", investment_thesis="Thesis.",
                              price_target="120 or 140", confidence=0.7, horizon_days=90)
    assert decision.rating.value == "Buy" and decision.executive_summary == "Keep."
    assert (decision.price_target, decision.confidence, decision.horizon_days) == (None, 0.7, 90)


@pytest.mark.unit
def test_a_plain_portfolio_decision_reads_as_missing():
    decision = PortfolioDecision(rating="Buy", executive_summary="e", investment_thesis="t", price_target=120.0)
    fields = f.fields_from_decision(decision)
    assert fields["target_price"] == 120.0 and fields["confidence"] is None and fields["horizon_days"] is None


@pytest.mark.unit
def test_empty_narrative_fields_are_recorded():
    decision = DecisionFields(rating="Buy", executive_summary="n/a", investment_thesis="  ")
    assert f.fields_from_decision(decision)["empty_fields"] == ["executive_summary", "investment_thesis"]


@pytest.mark.unit
def test_normalize_fields_drops_bad_stored_values():
    stored = {"target_price": "120", "confidence": float("nan"), "horizon_days": True, "current_price": -1,
              "fields_block": "weird", "empty_fields": ["x"], "confidence_source": "guess"}
    fields = f.normalize_fields(stored)
    assert fields["target_price"] == 120.0          # the same parser as every other path
    assert fields["confidence"] is None and fields["horizon_days"] is None and fields["current_price"] is None
    assert fields["fields_block"] is None and fields["empty_fields"] == [] and fields["confidence_source"] is None
    assert not any(isinstance(v, float) and not math.isfinite(v) for v in fields.values())


@pytest.mark.unit
@pytest.mark.parametrize("value, ok", [("Bulls carried it.", True), ("n/a", False), ("**None**", False),
                                       ("  -  ", False), ("TBD", False), (None, False), ("not available", False)])
def test_has_content(value, ok):
    assert f.has_content(value) is ok
