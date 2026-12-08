"""The decision record: field map, action map and ``complete`` rules (trada-0002)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pytest

from tradingagents.decision.record import (
    DecisionContractError,
    build_decision_record,
    validate_record,
)

NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
SETTINGS = {"analysts": ["market", "social", "news", "fundamentals"], "llm_provider": "openai",
            "deep_think_provider": None}
COMPLETE = {"target_price": 120.0, "confidence": 0.7, "horizon_days": 90, "current_price": 100.5,
            "time_horizon": "3 months", "reference_price": 100.5, "reference_price_date": "2026-01-09",
            "source": "structured", "retried": False}


def _state(rating="Overweight", fields=None, **extra):
    state = {
        "company_of_interest": "nvda", "trade_date": "2026-01-09",
        "market_report": "M", "sentiment_report": "S", "news_report": "N", "fundamentals_report": "F",
        "investment_plan": "P", "trader_investment_plan": "T",
        "final_trade_decision": f"**Rating**: {rating}", "final_rating": rating,
        "decision_fields": dict(COMPLETE if fields is None else fields),
    }
    state.update(extra)
    return state


def _record(state=None, **kwargs):
    kwargs.setdefault("settings", SETTINGS)
    kwargs.setdefault("now", NOW)
    record = build_decision_record(state or _state(), **kwargs)
    validate_record(record)
    return record


def _walk(value):
    yield value
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v)


@pytest.mark.unit
@pytest.mark.parametrize("rating, action", [("Buy", "buy"), ("Overweight", "buy"), ("Hold", "hold"),
                                            ("Underweight", "sell"), ("Sell", "sell"), ("REVIEW", "hold")])
def test_each_rating_maps_to_its_action(rating, action):
    fields = dict(COMPLETE, target_price=80.0) if action == "sell" else COMPLETE
    record = _record(_state(rating, fields))
    assert record["action"] == action and record["rating"] == rating
    if rating == "REVIEW":
        assert record["complete"] is False and record["incomplete_reasons"] == ["no_rating"]
    else:
        assert record["complete"] is True and record["incomplete_reasons"] == []


@pytest.mark.unit
def test_a_complete_buy_has_every_contract_field():
    record = _record()
    assert record["schema_version"] == "1.0"
    assert record["ticker"] == "NVDA"
    assert (record["target_price"], record["confidence"], record["horizon_days"]) == (120.0, 0.7, 90)
    assert isinstance(record["target_price"], float) and isinstance(record["horizon_days"], int)
    assert record["analyst_reports"] == {"market": "M", "sentiment": "S", "news": "N", "fundamentals": "F"}
    assert record["current_price"] == 100.5
    assert record["trade_date"] == "2026-01-09" and record["generated_at"] == "2026-12-08T12:00:00Z"
    assert "risk_profile" not in record
    assert record["diagnostics"]["reference_price_source"] == "verified_close"


@pytest.mark.unit
@pytest.mark.parametrize("missing", ["target_price", "confidence", "horizon_days"])
@pytest.mark.parametrize("rating", ["Buy", "Sell"])
def test_a_missing_field_on_a_buy_or_sell_is_incomplete(missing, rating):
    fields = dict(COMPLETE, **({"target_price": 80.0} if rating == "Sell" else {}))
    fields[missing] = None
    record = _record(_state(rating, fields))
    assert record["complete"] is False
    assert record["incomplete_reasons"] == [f"missing_{missing}"]
    assert missing not in record


@pytest.mark.unit
def test_a_hold_is_complete_without_the_numeric_fields():
    record = _record(_state("Hold", {"source": "structured", "retried": False}))
    assert record["complete"] is True
    assert not {"target_price", "confidence", "horizon_days"} & set(record)


@pytest.mark.unit
@pytest.mark.parametrize("rating, target, complete", [
    ("Buy", 100.5, False),        # equal to the close: strict inequality
    ("Buy", 90.0, False),
    ("Buy", 100.51, True),
    ("Sell", 100.5, False),
    ("Sell", 120.0, False),
    ("Sell", 80.0, True),         # a sell target below the close
])
def test_the_target_must_lie_on_the_side_of_the_action(rating, target, complete):
    record = _record(_state(rating, dict(COMPLETE, target_price=target)))
    assert record["complete"] is complete
    if complete:
        assert record["target_price"] == target
    else:
        assert record["incomplete_reasons"] == ["target_inconsistent_with_action"]
        assert "target_price" not in record
        assert record["diagnostics"]["rejected_target_price"] == target
        assert record["action"] == ("buy" if rating == "Buy" else "sell")   # never repaired


@pytest.mark.unit
def test_no_reference_price_is_incomplete():
    fields = dict(COMPLETE, reference_price=None, reference_price_date=None, current_price=None)
    record = _record(_state("Buy", fields))
    assert record["incomplete_reasons"] == ["no_reference_price"]
    assert record["target_price"] == 120.0


@pytest.mark.unit
def test_the_model_current_price_checks_the_target_without_a_close():
    fields = dict(COMPLETE, reference_price=None, reference_price_date=None, current_price=130.0)
    record = _record(_state("Buy", fields))
    assert record["incomplete_reasons"] == ["target_inconsistent_with_action"]
    assert record["diagnostics"]["reference_price_source"] == "model_current_price"


@pytest.mark.unit
@pytest.mark.parametrize("key, reason", [
    ("market_report", "empty_report:market"), ("sentiment_report", "empty_report:sentiment"),
    ("news_report", "empty_report:news"), ("fundamentals_report", "empty_report:fundamentals"),
    ("investment_plan", "empty_report:investment_plan"),
    ("trader_investment_plan", "empty_report:trader_investment_plan"),
])
def test_an_empty_report_is_incomplete(key, reason):
    record = _record(_state(**{key: "  \n"}))
    assert record["complete"] is False and record["incomplete_reasons"] == [reason]


@pytest.mark.unit
def test_an_empty_decision_text_is_incomplete():
    record = _record(_state("Hold", {}, final_trade_decision=""))
    assert "empty_report:final_trade_decision" in record["incomplete_reasons"]


@pytest.mark.unit
def test_an_unselected_analyst_report_may_be_empty():
    settings = {"analysts": ["market", "news"]}
    record = _record(_state(sentiment_report="", fundamentals_report=""), settings=settings)
    assert record["complete"] is True
    assert set(record["analyst_reports"]) == {"market", "news"}


@pytest.mark.unit
def test_the_record_holds_no_null_nan_or_infinity():
    fields = dict(COMPLETE, target_price=None, confidence=None, time_horizon=None)
    record = _record(_state("Buy", fields))
    for value in _walk(record):
        assert value is not None
        assert not (isinstance(value, float) and not math.isfinite(value))
    json.dumps(record, allow_nan=False)
    assert "deep_think_provider" not in record["settings"]


@pytest.mark.unit
@pytest.mark.parametrize("ticker", ["0700.HK", "^GSPC", "GC=F", "ABCDEFGHIJK", ""])
def test_a_ticker_outside_the_contract_raises(ticker):
    with pytest.raises(DecisionContractError):
        build_decision_record(_state(company_of_interest=ticker), now=NOW)


@pytest.mark.unit
def test_run_id_and_as_of():
    record = _record()
    assert len(record["run_id"]) >= 8
    assert record["as_of"] == "2026-01-09T23:59:59Z"
    assert _record(run_id="trada-0008-run")["run_id"] == "trada-0008-run"


@pytest.mark.unit
def test_as_of_is_never_in_the_future():
    now = datetime(2026, 1, 9, 15, 30, 0, tzinfo=UTC)
    record = _record(now=now)
    assert record["as_of"] == "2026-01-09T15:30:00Z"
    real = build_decision_record(_state(trade_date="2099-01-01"))
    parsed = datetime.fromisoformat(real["as_of"].replace("Z", "+00:00"))
    assert parsed <= datetime.now(UTC)


@pytest.mark.unit
def test_risk_profile_only_when_given():
    assert _record(risk_profile="moderate")["risk_profile"] == "moderate"


@pytest.mark.unit
def test_an_old_state_without_decision_fields_reads_the_decision_text():
    text = ("**Rating**: Overweight\n\n**Executive Summary**: s\n\n**Price Target**: 120\n\n"
            "**Time Horizon**: 3-6 months\n\n**Current Price**: 100.5\n\n**Confidence**: 0.7")
    state = _state(final_trade_decision=text)
    del state["decision_fields"]
    del state["final_rating"]
    record = _record(state)
    assert record["complete"] is True
    assert (record["target_price"], record["confidence"], record["horizon_days"]) == (120.0, 0.7, 90)
    assert record["diagnostics"]["source"] == "decision_text"
    assert record["diagnostics"]["reference_price_source"] == "model_current_price"


@pytest.mark.unit
@pytest.mark.parametrize("change, message", [
    ({"schema_version": "2.0"}, "schema_version"),
    ({"run_id": "short"}, "run_id"),
    ({"as_of": "2026-01-09"}, "as_of"),
    ({"as_of": "yesterday"}, "as_of"),
    ({"ticker": "nvda"}, "ticker"),
    ({"action": "overweight"}, "action"),
    ({"target_price": 0}, "target_price"),
    ({"target_price": True}, "target_price"),
    ({"target_price": None}, "target_price"),
    ({"confidence": 1.5}, "confidence"),
    ({"horizon_days": 2.5}, "horizon_days"),
    ({"horizon_days": True}, "horizon_days"),
    ({"complete": "yes"}, "complete"),
    ({"risk_profile": 3}, "risk_profile"),
    ({"analyst_reports": []}, "analyst_reports"),
    ({"current_price": float("nan")}, "NaN"),
])
def test_validate_rejects_each_contract_defect(change, message):
    record = {**_record(), **change}
    with pytest.raises(DecisionContractError, match=message):
        validate_record(record)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["schema_version", "run_id", "as_of", "ticker", "action", "complete"])
def test_validate_needs_each_required_field(key):
    record = _record()
    del record[key]
    with pytest.raises(DecisionContractError, match=key):
        validate_record(record)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["target_price", "confidence", "horizon_days"])
def test_a_complete_buy_must_carry_the_numeric_fields(key):
    record = _record()
    del record[key]
    with pytest.raises(DecisionContractError, match="complete buy"):
        validate_record(record)
    validate_record({**record, "complete": False})
