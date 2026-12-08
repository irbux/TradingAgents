"""The Portfolio Manager's decision step: call limits, correction and prompt (trada-0002)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.dataflows import reference_price
from tradingagents.dataflows.vendors.yahoo import snapshot
from tradingagents.decision.fields import DecisionFields
from tradingagents.decision.pm import correction_prompt, decide

STATE = {"company_of_interest": "NVDA", "trade_date": "2026-01-09"}
BASE = {"executive_summary": "s", "investment_thesis": "t"}
COMPLETE = {"price_target": 120.0, "confidence": 0.7, "horizon_days": 90}
REFERENCE = (100.5, "2026-01-09")


def _decision(rating="Overweight", **fields):
    return DecisionFields(rating=rating, **BASE, **fields)


def _models(structured_answers=None, texts=(), structured=True):
    """``(llm, structured_llm)``; each answer list is served in order."""
    llm = MagicMock()
    llm.invoke.side_effect = [AIMessage(content=t) for t in texts]
    if not structured:
        return llm, None
    structured_llm = MagicMock()
    structured_llm.invoke.side_effect = list(structured_answers or [])
    return llm, structured_llm


def _calls(llm, structured_llm):
    return llm.invoke.call_count + (structured_llm.invoke.call_count if structured_llm else 0)


def _lookup(found=REFERENCE):
    seen = []

    def lookup(ticker, trade_date):
        seen.append((ticker, trade_date))
        return found
    lookup.seen = seen
    return lookup


@pytest.mark.unit
def test_a_complete_structured_answer_makes_one_call():
    llm, structured_llm = _models([_decision(**COMPLETE)])
    text, rating, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup())
    assert _calls(llm, structured_llm) == 1
    assert rating == "Overweight"
    assert fields["target_price"] == 120.0 and fields["confidence"] == 0.7 and fields["horizon_days"] == 90
    assert fields["reference_price"] == 100.5 and fields["reference_price_date"] == "2026-01-09"
    assert fields["source"] == "structured" and fields["retried"] is False
    assert "**Horizon Days**: 90" in text


@pytest.mark.unit
@pytest.mark.parametrize("corrected", [True, False])
def test_an_incomplete_buy_makes_two_calls_never_three(corrected):
    second = _decision(**COMPLETE) if corrected else _decision(confidence=0.7, horizon_days=90)
    llm, structured_llm = _models([_decision(confidence=0.7, horizon_days=90), second])
    _, _, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup())
    assert _calls(llm, structured_llm) == 2
    assert fields["retried"] is True
    assert fields["target_price"] == (120.0 if corrected else None)
    correction = structured_llm.invoke.call_args_list[1].args[0]
    assert correction.startswith("prompt") and "Correction required" in correction
    assert "no valid Price Target" in correction


@pytest.mark.unit
def test_a_failed_correction_keeps_the_first_answer():
    llm, structured_llm = _models([_decision(confidence=0.7, horizon_days=90), RuntimeError("boom")])
    text, rating, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup())
    assert _calls(llm, structured_llm) == 2
    assert rating == "Overweight" and fields["confidence"] == 0.7 and fields["target_price"] is None


@pytest.mark.unit
def test_an_inconsistent_target_gets_one_correction_that_names_the_close():
    llm, structured_llm = _models([_decision(price_target=90.0, confidence=0.7, horizon_days=90),
                                   _decision(**COMPLETE)])
    _, _, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup())
    correction = structured_llm.invoke.call_args_list[1].args[0]
    assert "wrong side of the latest verified close" in correction
    assert "100.5 on 2026-01-09" in correction
    assert "Do not invent a target" in correction
    assert "copy the current, entry, or stop price" in correction
    assert fields["target_price"] == 120.0


@pytest.mark.unit
@pytest.mark.parametrize("rating", ["Hold"])
def test_a_hold_without_target_makes_one_call_and_no_lookup(rating):
    llm, structured_llm = _models([_decision(rating=rating)])
    lookup = _lookup()
    _, got, fields = decide(llm, structured_llm, "prompt", STATE, lookup=lookup)
    assert _calls(llm, structured_llm) == 1
    assert got == "Hold" and lookup.seen == []
    assert fields["retried"] is False and fields["reference_price"] is None


@pytest.mark.unit
def test_review_gets_no_correction():
    llm, structured_llm = _models(texts=["No call today."], structured=False)
    _, rating, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup())
    assert rating == "REVIEW" and llm.invoke.call_count == 1 and fields["retried"] is False


@pytest.mark.unit
def test_a_structured_failure_then_free_text_makes_two_calls():
    llm, structured_llm = _models([RuntimeError("bad json")], texts=["**Rating**: Buy\n\nNo target."])
    text, rating, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup())
    assert _calls(llm, structured_llm) == 2
    assert rating == "Buy" and text == "**Rating**: Buy\n\nNo target."
    assert fields["source"] == "free_text" and fields["retried"] is False
    assert fields["target_price"] is None


@pytest.mark.unit
@pytest.mark.parametrize("second, target", [
    ("**Rating**: Buy\n**Price Target**: 120\n**Confidence**: 0.7\n**Horizon Days**: 90", 120.0),
    ("I cannot answer.", None),   # no rating: keep the first answer
])
def test_without_structured_support_at_most_two_free_text_calls(second, target):
    first = "**Rating**: Buy\n**Price Target**: not provided"
    llm, structured_llm = _models(texts=[first, second], structured=False)
    text, rating, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup())
    assert llm.invoke.call_count == 2
    assert rating == "Buy" and fields["target_price"] == target
    assert fields["source"] == "free_text" and fields["retried"] is True
    assert text == (second if target else first)


@pytest.mark.unit
def test_a_free_text_answer_with_all_fields_makes_one_call():
    text = ("**Rating**: Sell\n**Current Price**: 100.5\n**Price Target**: 80\n**Confidence**: 65%\n"
            "**Time Horizon**: 3-6 months")
    llm, structured_llm = _models(texts=[text], structured=False)
    _, rating, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup())
    assert llm.invoke.call_count == 1
    assert rating == "Sell"
    assert (fields["target_price"], fields["confidence"], fields["horizon_days"]) == (80.0, 0.65, 90)


@pytest.mark.unit
@pytest.mark.parametrize("lookup", [lambda t, d: (_ for _ in ()).throw(OSError("offline")), lambda t, d: None])
def test_a_lookup_that_fails_gives_no_reference_and_no_error(lookup):
    llm, structured_llm = _models([_decision(**COMPLETE)])
    _, _, fields = decide(llm, structured_llm, "prompt", STATE, lookup=lookup)
    assert fields["reference_price"] is None and fields["reference_price_date"] is None
    assert _calls(llm, structured_llm) == 1


@pytest.mark.unit
def test_without_a_close_the_model_current_price_checks_the_target():
    llm, structured_llm = _models([_decision(current_price=100.0, price_target=95.0, confidence=0.7,
                                             horizon_days=90), _decision(current_price=100.0, **COMPLETE)])
    _, _, fields = decide(llm, structured_llm, "prompt", STATE, lookup=_lookup(None))
    assert _calls(llm, structured_llm) == 2 and fields["target_price"] == 120.0


@pytest.mark.unit
def test_correction_prompt_without_a_reference_close():
    text = correction_prompt("p", ["missing_confidence", "missing_horizon_days"], None)
    assert "no valid Confidence" in text and "no valid Horizon Days" in text
    assert "latest verified close is" not in text


# ---------------------------------------------------------------------------
# The node and its prompt
# ---------------------------------------------------------------------------

RISK = {"history": "h", "aggressive_history": "a", "conservative_history": "c", "neutral_history": "n",
        "current_aggressive_response": "", "current_conservative_response": "",
        "current_neutral_response": "", "latest_speaker": "Neutral", "count": 1}


def _node_state(**extra):
    return {"company_of_interest": "NVDA", "trade_date": "2026-01-09", "risk_debate_state": RISK,
            "investment_plan": "plan", "trader_investment_plan": "trader plan", **extra}


@pytest.mark.unit
def test_the_prompt_has_the_market_report_and_the_four_labels(monkeypatch):
    monkeypatch.setattr(reference_price, "_verified_rows", lambda *a: (_ for _ in ()).throw(OSError()))
    captured = []
    structured_llm = MagicMock()
    structured_llm.invoke.side_effect = lambda p: captured.append(p) or _decision(rating="Hold")
    llm = MagicMock()
    llm.with_structured_output.return_value = structured_llm

    result = create_portfolio_manager(llm)(_node_state(market_report="Verified 2026-01-09 close: $100.5",
                                                       fundamentals_report="P/E 30"))

    llm.with_structured_output.assert_called_once_with(DecisionFields)
    prompt = captured[0]
    assert "Verified 2026-01-09 close: $100.5" in prompt and "P/E 30" in prompt
    for label in ("Current Price", "Price Target", "Confidence", "Horizon Days"):
        assert f"**{label}**" in prompt
    assert "Never substitute a current price, entry, or stop" in prompt
    assert result["decision_fields"]["source"] == "structured"
    assert result["final_rating"] == "Hold"


@pytest.mark.unit
def test_the_prompt_names_missing_reports():
    captured = []
    llm = MagicMock()
    llm.with_structured_output.side_effect = NotImplementedError
    llm.invoke.side_effect = lambda p: captured.append(p) or AIMessage(content="**Rating**: Hold")
    create_portfolio_manager(llm)(_node_state())
    assert "No technical market report supplied." in captured[0]
    assert "No fundamentals report supplied." in captured[0]


# ---------------------------------------------------------------------------
# Reference close
# ---------------------------------------------------------------------------


def _prices(closes, end="2026-01-09"):
    return pd.DataFrame({"Date": pd.bdate_range(end=end, periods=len(closes)), "Open": 1.0, "High": 1.0,
                         "Low": 1.0, "Close": closes, "Volume": 1})


@pytest.mark.unit
def test_the_reference_close_is_the_last_row_on_or_before_the_date(monkeypatch):
    frame = _prices([98.0, 99.0, 100.5, 250.0], end="2026-01-12")   # the last row is after the date
    seen = {}
    monkeypatch.setattr(snapshot, "load_ohlcv",
                        lambda s, d, fill_gaps=True: seen.update(fill_gaps=fill_gaps) or frame.copy())
    assert reference_price.latest_verified_close("NVDA", "2026-01-09") == (100.5, "2026-01-09")
    assert seen["fill_gaps"] is False   # gaps are not filled


@pytest.mark.unit
def test_a_missing_close_gives_no_reference(monkeypatch):
    monkeypatch.setattr(snapshot, "load_ohlcv", lambda *a, **k: _prices([100.0, float("nan")]))
    assert reference_price.latest_verified_close("NVDA", "2026-01-09") is None


@pytest.mark.unit
@pytest.mark.parametrize("symbol, day", [("", "2026-01-09"), ("NVDA", None)])
def test_no_symbol_or_date_gives_no_reference(symbol, day):
    assert reference_price.latest_verified_close(symbol, day) is None


@pytest.mark.unit
def test_a_data_error_gives_no_reference(monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("vendor down")
    monkeypatch.setattr(snapshot, "load_ohlcv", fail)
    assert reference_price.latest_verified_close("NVDA", "2026-01-09") is None


@pytest.mark.unit
def test_the_lookup_reads_the_snapshot_rows():
    """Pins the private upstream function the lookup reuses (risk R8)."""
    assert reference_price._verified_rows is snapshot._verified_rows
