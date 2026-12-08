"""The Portfolio Manager's decision step (trada-0002, tests T15, T16, T25 and the prompt).

``decide`` makes at most 2 model calls, checks a buy or sell against the
market analyst's observation only, and makes no network request.
"""

from __future__ import annotations

import socket
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.dataflows import price_observation, router, us_sessions
from tradingagents.dataflows.vendors.yahoo import ohlcv
from tradingagents.decision import pm
from tradingagents.decision.fields import DecisionFields, render_block

COMPLETE = {"price_target": 120.0, "confidence": 0.7, "horizon_days": 90}
NO_TARGET = {"price_target": None, "confidence": 0.7, "horizon_days": 90}
NARRATIVE = ds.NARRATIVE


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(us_sessions, "utcnow", sample.Clock(price_observation.parse_time(ds.DECIDED)))


def decision(rating="Overweight", **fields):
    return DecisionFields(rating=rating, executive_summary="s", investment_thesis="t", **fields)


def free_text(rating="Overweight", target="120", confidence="0.7", horizon="90") -> str:
    values = {"Price Target": target, "Confidence": confidence, "Horizon Days": horizon}
    return f"{NARRATIVE}\n\n**Rating**: {rating}\n\n" + render_block(values)


def models(structured=(), texts=(), has_structured=True):
    """``(llm, structured_llm)``; each answer is served in order; an exception is raised."""
    llm = MagicMock()
    llm.invoke.side_effect = [t if isinstance(t, Exception) else AIMessage(content=t) for t in texts]
    if not has_structured:
        return llm, None
    structured_llm = MagicMock()
    structured_llm.invoke.side_effect = list(structured)
    return llm, structured_llm


def calls(llm, structured_llm):
    return llm.invoke.call_count + (structured_llm.invoke.call_count if structured_llm else 0)


def state(**changes):
    final = ds.state()
    final.pop("decision_fields")
    final.update(changes)
    return final


@pytest.mark.unit
def test_a_complete_structured_answer_makes_one_call():
    llm, structured_llm = models([decision(**COMPLETE)])
    text, rating, fields = pm.decide(llm, structured_llm, "prompt", state())
    assert calls(llm, structured_llm) == 1
    assert rating == "Overweight"
    assert (fields["target_price"], fields["confidence"], fields["horizon_days"]) == (120.0, 0.7, 90)
    assert fields["source"] == "structured" and fields["retried"] is False
    assert fields["observation_capture_id"] == ds.CAPTURE_ID and fields["observation_violations"] == []
    assert fields["decided_at"] == ds.DECIDED and fields["evidence_cutoff"] == ds.DECIDED
    assert text.rstrip().endswith("Current Price: not provided")


@pytest.mark.unit
@pytest.mark.parametrize("corrected", [True, False])
def test_an_incomplete_buy_makes_two_calls_never_three(corrected):
    second = decision(**COMPLETE) if corrected else decision(**NO_TARGET)
    llm, structured_llm = models([decision(**NO_TARGET), second, decision(**COMPLETE)])
    _, _, fields = pm.decide(llm, structured_llm, "prompt", state())
    assert calls(llm, structured_llm) == 2
    assert fields["retried"] is True and fields["correction_error"] is None
    assert fields["target_price"] == (120.0 if corrected else None)
    correction = structured_llm.invoke.call_args_list[1].args[0]
    assert correction.startswith("prompt") and "Correction required" in correction
    assert "no valid Price Target" in correction
    assert "100.5" in correction and "2026-12-08" in correction
    assert "Do not invent a target" in correction


@pytest.mark.unit
def test_a_wrong_side_target_gets_one_correction():
    llm, structured_llm = models([decision(**{**COMPLETE, "price_target": 90.0}), decision(**COMPLETE)])
    _, _, fields = pm.decide(llm, structured_llm, "prompt", state())
    assert calls(llm, structured_llm) == 2 and fields["target_price"] == 120.0
    assert "wrong side" in structured_llm.invoke.call_args_list[1].args[0]


@pytest.mark.unit
def test_a_hold_without_target_makes_one_call():
    llm, structured_llm = models([decision("Hold")])
    _, rating, fields = pm.decide(llm, structured_llm, "prompt", state())
    assert calls(llm, structured_llm) == 1 and rating == "Hold" and fields["retried"] is False
    assert fields["observation_violations"] is None


@pytest.mark.unit
def test_structured_failure_then_free_text_makes_two_calls():
    llm, structured_llm = models([RuntimeError("schema rejected")], [free_text(target="not provided")])
    text, rating, fields = pm.decide(llm, structured_llm, "prompt", state())
    assert calls(llm, structured_llm) == 2
    assert fields["source"] == "free_text" and fields["retried"] is False
    assert rating == "Overweight" and fields["target_price"] is None and fields["fields_block"] == "ok"


@pytest.mark.unit
def test_no_structured_support_makes_at_most_two_free_text_calls():
    llm, _ = models(texts=[free_text(target="not provided"), free_text(), free_text()], has_structured=False)
    _, _, fields = pm.decide(llm, None, "prompt", state())
    assert llm.invoke.call_count == 2
    assert fields["source"] == "free_text" and fields["retried"] is True and fields["target_price"] == 120.0


@pytest.mark.unit
def test_an_error_of_the_first_free_text_call_is_raised():
    llm, _ = models(texts=[RuntimeError("provider down")], has_structured=False)
    with pytest.raises(RuntimeError):
        pm.decide(llm, None, "prompt", state())


# T15: a failed correction keeps the first answer, with a stable code.

@pytest.mark.unit
def test_no_structured_answer():
    llm, structured_llm = models([decision(**NO_TARGET), RuntimeError("boom")])
    text, rating, fields = pm.decide(llm, structured_llm, "prompt", state())
    assert calls(llm, structured_llm) == 2 and llm.invoke.call_count == 0
    assert (fields["retried"], fields["correction_error"]) == (True, "no_structured_answer")
    assert rating == "Overweight" and fields["confidence"] == 0.7 and fields["target_price"] is None


@pytest.mark.unit
@pytest.mark.parametrize("second, code, error_type", [
    (TimeoutError("slow"), "call_failed", "TimeoutError"),
    ("", "empty_response", None),
    ("   \n ", "empty_response", None),
    (f"{NARRATIVE}\n\nNo rating here.", "unusable_answer", None),
])
def test_free_text_correction_errors(second, code, error_type):
    first = free_text(target="not provided")
    llm, _ = models(texts=[first, second, free_text()], has_structured=False)
    text, rating, fields = pm.decide(llm, None, "prompt", state())
    assert llm.invoke.call_count == 2
    assert text == first and rating == "Overweight" and fields["target_price"] is None
    assert (fields["retried"], fields["correction_error"], fields["correction_error_type"]) == (True, code, error_type)


@pytest.mark.unit
def test_structured_unusable_answer():
    llm, structured_llm = models([decision(**NO_TARGET), MagicMock(rating=MagicMock(value="Unrated"))])
    _, rating, fields = pm.decide(llm, structured_llm, "prompt", state())
    assert calls(llm, structured_llm) == 2
    assert rating == "Overweight" and fields["correction_error"] == "unusable_answer"


# No correction when a new answer cannot make the decision complete.

@pytest.mark.unit
@pytest.mark.parametrize("changes, violations", [
    ({"price_observation": {}}, ["observation_missing"]),
    ({"price_observation": {"status": "no_data"}}, ["observation_no_data"]),
    ({"price_observation": ds.observation(acquired_at="2026-12-08T21:10:00Z")}, ["observation_before_floor"]),
    ({"company_of_interest": "NVDA"}, None),
    ({"company_of_interest": "WTI"}, None),
])
def test_no_correction_without_a_valid_observation_or_a_listed_instrument(changes, violations):
    llm, structured_llm = models([decision(**NO_TARGET), decision(**COMPLETE)])
    _, _, fields = pm.decide(llm, structured_llm, "prompt", state(**changes))
    assert calls(llm, structured_llm) == 1 and fields["retried"] is False
    assert fields["observation_capture_id"] is None
    if violations is not None:
        assert fields["observation_violations"] == violations


@pytest.mark.unit
def test_the_model_price_never_checks_the_target():
    """No observation: the model's own current price does not make the target checkable."""
    llm, structured_llm = models([decision(**{**COMPLETE, "price_target": 100.0, "current_price": 90.0})])
    _, _, fields = pm.decide(llm, structured_llm, "prompt", state(price_observation={}))
    assert calls(llm, structured_llm) == 1
    assert fields["current_price"] == 90.0 and fields["observation_capture_id"] is None


@pytest.mark.unit
def test_a_session_count_is_converted():
    llm, structured_llm = models([decision(**{**COMPLETE, "horizon_days": "10 trading days"})])
    _, _, fields = pm.decide(llm, structured_llm, "prompt", state())
    assert fields["horizon_days"] == 14 and fields["horizon_days_source"] == "converted_from_sessions"


# T16 and T25: no vendor, no socket, at most 1 observation check per answer.

def _refuse(*args, **kwargs):
    raise AssertionError("the decision path made a vendor or network call")


@pytest.fixture
def no_network(monkeypatch):
    from curl_cffi import requests as curl_requests

    for method, vendors in router.VENDOR_METHODS.items():
        monkeypatch.setitem(router.VENDOR_METHODS, method, dict.fromkeys(vendors, _refuse))
    monkeypatch.setattr(ohlcv, "load_ohlcv", _refuse)
    monkeypatch.setattr(ohlcv.yf, "Ticker", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)
    monkeypatch.setattr(curl_requests.Session, "request", _refuse)
    checks = []
    real = pm.check_observation
    monkeypatch.setattr(pm, "check_observation", lambda *a, **k: checks.append(1) or real(*a, **k))
    return checks


@pytest.mark.unit
@pytest.mark.parametrize("answers, changes, expected_checks", [
    ([decision(**COMPLETE)], {}, 1),
    ([decision(**NO_TARGET), decision(**COMPLETE)], {}, 1),
    ([decision(**COMPLETE)], {"price_observation": {}}, 1),
    ([decision("Hold")], {}, 0),
    ([decision(**COMPLETE)], {"company_of_interest": "NVDA"}, 1),
])
def test_decide_makes_no_vendor_call(no_network, answers, changes, expected_checks):
    llm, structured_llm = models(answers)
    pm.decide(llm, structured_llm, "prompt", state(**changes))
    assert len(no_network) == expected_checks


# The prompt (PR #79 tests/test_structured_agent_prompts.py, adapted).

RISK = {"history": "h", "aggressive_history": "a", "conservative_history": "c", "neutral_history": "n",
        "current_aggressive_response": "", "current_conservative_response": "",
        "current_neutral_response": "", "latest_speaker": "Neutral", "count": 1}


def node_state(**extra):
    return {"company_of_interest": "SPY", "trade_date": "2026-12-08", "risk_debate_state": RISK,
            "investment_plan": "plan", "trader_investment_plan": "trader plan", **extra}


@pytest.mark.unit
def test_the_prompt_has_the_market_report_and_the_four_labels():
    captured = []
    structured_llm = MagicMock()
    structured_llm.invoke.side_effect = lambda p: captured.append(p) or decision("Hold")
    llm = MagicMock()
    llm.with_structured_output.return_value = structured_llm

    result = create_portfolio_manager(llm)(node_state(market_report="Verified 2026-12-08 close: $100.5",
                                                      fundamentals_report="P/E 30"))

    llm.with_structured_output.assert_called_once_with(DecisionFields)
    prompt = captured[0]
    assert "Verified 2026-12-08 close: $100.5" in prompt and "P/E 30" in prompt
    for label in ("Current Price", "Price Target", "Confidence", "Horizon Days"):
        assert f"**{label}**" in prompt
    assert "### Decision Fields" in prompt and "write nothing after them" in prompt
    assert "one number in US dollars" in prompt and "no range and no alternatives" in prompt
    assert "Underweight or Sell target lies below it" in prompt
    assert "Never substitute a current price, entry, or stop" in prompt
    assert result["decision_fields"]["source"] == "structured"
    assert result["final_rating"] == "Hold"


@pytest.mark.unit
def test_the_prompt_names_missing_reports():
    captured = []
    llm = MagicMock()
    llm.with_structured_output.side_effect = NotImplementedError
    llm.invoke.side_effect = lambda p: captured.append(p) or AIMessage(content="**Rating**: Hold")
    create_portfolio_manager(llm)(node_state())
    assert "No technical market report supplied." in captured[0]
    assert "No fundamentals report supplied." in captured[0]


@pytest.mark.unit
def test_the_builder_and_the_writer_make_no_vendor_call(no_network, tmp_path):
    from tradingagents.decision import build_decision_record, write_decision_file

    llm, structured_llm = models([decision(**COMPLETE)])
    final = state()
    final["final_trade_decision"], final["final_rating"], final["decision_fields"] = pm.decide(
        llm, structured_llm, "prompt", final)
    record = build_decision_record(final, now=ds.NOW)
    assert record["complete"] is True
    assert write_decision_file(record, tmp_path).exists()
