"""The decision record builder and the producer rules (trada-0002).

Tests T1 (structured buy), T5, T6, T10, T12, T13, T18, T20, T21, T22, T30, T31
and the SME implementation findings 3 (mutation, rating with a target).
"""

from __future__ import annotations

import copy
import json
import math
from datetime import UTC, datetime

import pytest

from tests.support import decision_states as ds
from tradingagents.dataflows import router
from tradingagents.dataflows.supported_securities import instrument_object
from tradingagents.decision import record as rec
from tradingagents.decision.record import (
    DecisionContractError,
    DecisionRecord,
    build_decision_record,
)

NOW = ds.NOW


def build(final_state, **kwargs):
    kwargs.setdefault("now", NOW)
    return build_decision_record(final_state, **kwargs)


def walk(value):
    yield value
    if isinstance(value, dict):
        for v in value.values():
            yield from walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk(v)


@pytest.mark.unit
def test_a_complete_buy():
    record = build(ds.state())
    assert isinstance(record, DecisionRecord)
    data = record.as_dict()
    assert (data["action"], data["complete"], data["target_price"]) == ("buy", True, 120.0)
    assert data["official_close_checked"] is False
    assert data["price_observation"]["capture_id"] == ds.CAPTURE_ID
    assert data["instrument"]["identity"] == "listed" and data["instrument"]["issue_id"] == ds.SPY_FIGI
    assert data["as_of"] == data["decided_at"] == data["evidence_cutoff"] == ds.DECIDED
    assert data["evidence_cutoff_source"] == "decision"
    assert data["horizon_review_date"] == "2027-03-08"
    assert data["generated_at"] == "2026-12-08T22:00:10Z"
    assert len(data["run_id"]) == 32
    assert "reference" not in data and "target_price" not in data["diagnostics"]


# T1: ambiguous structured targets give an incomplete buy.

@pytest.mark.unit
@pytest.mark.parametrize("target", ["120 or 140", "120,50", "12,50", "¥120"])
def test_an_ambiguous_target_in_a_structured_buy_is_incomplete(target):
    data = build(ds.state(fields={"price_target": target})).as_dict()
    assert data["complete"] is False and "target_price" not in data
    assert data["incomplete_reasons"] == ["missing_target_price"]


# T5: a saved buy rebuilt from text, with no observation.

@pytest.mark.unit
def test_a_saved_buy_rebuilt_from_text_without_observation():
    final = ds.state(fields={"price_target": 100.0, "current_price": 90.0})
    del final["decision_fields"], final["price_observation"]
    data = build(final).as_dict()
    # Fix round 4: the text never gives the direction; its rating is a diagnostic.
    assert (data["rating"], data["action"], data["complete"]) == ("REVIEW", "hold", False)
    assert "unstructured_manager_answer" in data["incomplete_reasons"]
    assert data["diagnostics"]["text_rating"] == "Overweight"
    assert "target_price" not in data and "price_observation" not in data
    assert data["diagnostics"]["model_current_price"] == 90.0
    assert data["diagnostics"]["unverified_target_price"] == 100.0
    assert data["diagnostics"]["source"] == "decision_text"
    assert data["evidence_cutoff_source"] == "derived"


# T6: identity.

@pytest.mark.unit
@pytest.mark.parametrize("ticker", ["WTI", "GOLD", "SPX"])
@pytest.mark.parametrize("rating", ["Overweight", "Hold"])
def test_an_alias_is_unproven(ticker, rating):
    data = build(ds.state(rating, ticker=ticker)).as_dict()
    assert "instrument_identity_unproven" in data["incomplete_reasons"] and data["complete"] is False
    assert data["instrument"]["identity"] == "unproven"


@pytest.mark.unit
def test_an_unsupported_buy_and_hold():
    nvda = ds.observation(requested_symbol="NVDA", vendor_symbol="NVDA", list_version=None, issue_id=None)
    buy = build(ds.state(ticker="NVDA", obs=nvda)).as_dict()
    assert buy["incomplete_reasons"] == ["instrument_not_supported"]
    assert buy["instrument"] == {"identity": "not_supported", "list_version": "2026-12-08.1", "asset_type": "stock"}
    hold = build(ds.state("Hold", ticker="NVDA")).as_dict()
    assert (hold["action"], hold["complete"]) == ("hold", True)
    assert hold["instrument"]["identity"] == "not_supported"


@pytest.mark.unit
def test_a_crypto_asset_type_is_unproven():
    data = build(ds.state("Hold", asset_type="crypto")).as_dict()
    assert data["incomplete_reasons"] == ["instrument_identity_unproven"]
    assert all(v != "verified" for v in walk(data))


# T7 (builder part): no data.

@pytest.mark.unit
def test_no_data_observation():
    data = build(ds.state(obs={"status": "no_data", "calls": 0})).as_dict()
    assert data["incomplete_reasons"] == ["evidence_reference_mismatch"]
    assert "target_price" not in data
    assert data["diagnostics"]["observation_violations"] == ["observation_no_data"]


# T10 builder path.

@pytest.mark.unit
@pytest.mark.parametrize("obs, code, reason", [
    (ds.observation(requested_symbol="QQQ", vendor_symbol="QQQ"), "symbol_differs", "evidence_reference_mismatch"),
    (ds.observation(acquired_at="2026-12-08T21:10:00Z"), "observation_before_floor", "evidence_reference_mismatch"),
    (ds.observation(acquired_at=None, acquisition="unknown"), "acquisition_unproven", "evidence_reference_mismatch"),
])
def test_a_bad_observation_gives_an_incomplete_record_without_target(obs, code, reason):
    data = build(ds.state(obs=obs)).as_dict()
    assert data["complete"] is False and "target_price" not in data and "price_observation" not in data
    assert code in data["diagnostics"]["observation_violations"]
    assert reason in data["incomplete_reasons"]
    assert data["diagnostics"]["unverified_target_price"] == 120.0


@pytest.mark.unit
@pytest.mark.parametrize("cutoff, decided", [(None, None), ("2026-12-08T22:00:04Z", ds.DECIDED),
                                             (ds.DECIDED, "2026-12-08T23:00:00Z")])
def test_a_missing_or_wrong_cutoff_is_derived(cutoff, decided):
    final = ds.state(decided=decided, cutoff=cutoff)
    if cutoff is None:
        del final["decision_fields"]["evidence_cutoff"], final["decision_fields"]["decided_at"]
    data = build(final).as_dict()
    assert data["evidence_cutoff_source"] == "derived" and data["complete"] is False
    assert "target_price" not in data
    assert "cutoff_derived" in data["diagnostics"]["observation_violations"]


@pytest.mark.unit
def test_the_capture_id_binds_the_manager_to_the_observation():
    data = build(ds.state(capture_id=ds.OTHER_CAPTURE_ID)).as_dict()
    assert data["incomplete_reasons"] == ["evidence_reference_mismatch"]
    assert data["diagnostics"]["observation_violations"] == ["capture_id_differs"]


@pytest.mark.unit
def test_a_rebuild_later_keeps_its_cutoff_and_stays_complete():
    later = build(ds.state(), now=datetime(2026, 12, 20, tzinfo=UTC)).as_dict()
    assert later["complete"] is True and later["as_of"] == ds.DECIDED
    assert later["generated_at"] == "2026-12-20T00:00:00Z"


# T11: captured after a later session completed.

@pytest.mark.unit
def test_a_capture_after_a_later_session_is_basis_unproven():
    obs = ds.observation(acquired_at="2026-12-09T21:45:00Z", captured_at="2026-12-09T21:45:01Z")
    final = ds.state(obs=obs, decided="2026-12-09T21:45:02Z", cutoff="2026-12-09T04:59:59Z")
    data = build(final, now=datetime(2026, 12, 9, 21, 46, tzinfo=UTC)).as_dict()
    assert data["incomplete_reasons"] == ["price_basis_unproven"]


# T12: the side check.

@pytest.mark.unit
@pytest.mark.parametrize("rating, target, complete", [
    ("Overweight", 100.5, False), ("Overweight", 100.51, True), ("Buy", 90.0, False),
    ("Sell", 100.5, False), ("Underweight", 100.49, True), ("Sell", 110.0, False),
])
def test_the_side_check_is_strict(rating, target, complete):
    data = build(ds.state(rating, fields={"price_target": target})).as_dict()
    assert data["complete"] is complete
    assert ("target_price" in data) is complete
    if not complete:
        assert data["incomplete_reasons"] == ["target_inconsistent_with_action"]
        assert data["diagnostics"]["unverified_target_price"] == target


@pytest.mark.unit
def test_a_hold_target_goes_to_diagnostics():
    data = build(ds.state("Hold", fields={"price_target": 130.0})).as_dict()
    assert data["complete"] is True and "target_price" not in data
    assert data["diagnostics"]["unverified_target_price"] == 130.0


# T13: stored NaN and bad types.

@pytest.mark.unit
def test_bad_stored_values_give_an_incomplete_clean_record(tmp_path):
    final = ds.state(obs=ds.observation(price=float("nan")))
    final["decision_fields"].update(confidence=float("nan"), target_price="120", horizon_days=True)
    record = build(final)
    data = record.as_dict()
    assert data["complete"] is False
    assert not any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in walk(data))
    json.dumps(data, allow_nan=False)
    from tradingagents.decision.writer import write_decision_file

    assert write_decision_file(record, tmp_path).exists()


@pytest.mark.unit
@pytest.mark.parametrize("bad", [{"diagnostics": {"x": None}}, {"diagnostics": {"x": [1, None]}},
                                 {"confidence": float("nan")}, {"analyst_reports": {"m": float("inf")}}])
def test_validate_record_refuses_null_nan_and_infinity(bad):
    data = build(ds.state()).as_dict()
    data.update(bad)
    with pytest.raises(DecisionContractError):
        rec.validate_record(data)


@pytest.mark.unit
def test_no_key_holds_null():
    for final in (ds.state(), ds.state("Hold"), ds.state(obs={}), ds.state(ticker="NVDA")):
        assert not any(v is None for v in walk(build(final).as_dict()))


# T18: rating.

@pytest.mark.unit
@pytest.mark.parametrize("stored", ["Unrated", "", None, "buy", "Strong Buy", 5])
def test_a_present_but_unknown_rating_is_review(stored):
    final = ds.state("Hold", final_rating=stored)
    final["final_trade_decision"] = final["final_trade_decision"].replace("**Rating**: Hold", "**Rating**: Buy")
    data = build(final).as_dict()
    assert (data["rating"], data["action"]) == ("REVIEW", "hold")
    assert data["incomplete_reasons"][0] == "no_rating" and "target_price" not in data
    if stored is not None:
        assert data["diagnostics"]["stored_rating"] == str(stored)[:40]


@pytest.mark.unit
def test_an_absent_rating_key_never_reads_the_prose():
    """Fix round 4: a structured state without its typed rating has no direction."""
    final = ds.state("Hold")
    del final["final_rating"]
    data = build(final).as_dict()
    assert (data["rating"], data["complete"]) == ("REVIEW", False)
    assert "missing_typed_rating" in data["incomplete_reasons"]
    assert data["diagnostics"]["text_rating"] == "Hold"


@pytest.mark.unit
@pytest.mark.parametrize("rating, action", [("Buy", "buy"), ("Overweight", "buy"), ("Hold", "hold"),
                                            ("Underweight", "sell"), ("Sell", "sell"), ("REVIEW", "hold")])
def test_rating_map(rating, action):
    assert rec.action_for(rating) == action


@pytest.mark.unit
def test_a_rating_that_differs_from_the_text_moves_the_target():
    """SME 3: an incomplete record does not carry a public target whose text says otherwise."""
    final = ds.state()
    final["final_trade_decision"] = final["final_trade_decision"].replace("**Rating**: Overweight",
                                                                          "**Rating**: Sell")
    data = build(final).as_dict()
    assert "target_price" not in data and data["complete"] is False
    assert "rating_text_differs" in data["diagnostics"]["observation_violations"]


@pytest.mark.unit
def test_fields_that_differ_from_the_block_are_not_trusted():
    final = ds.state()
    final["decision_fields"]["target_price"] = 150.0
    data = build(final).as_dict()
    assert data["complete"] is False and "target_price" not in data
    assert "fields_differ" in data["diagnostics"]["observation_violations"]


# T20: settings.

@pytest.mark.unit
@pytest.mark.parametrize("name, kept", [
    ("a:b@c", False), ("user:pass@host", False), ("https://host/v1", False), ("/home/x/key", False),
    ("../x", False), ("gpt 4o", False), ("a/b/c/d", False), ("x" * 81, False), ("a:b/c", False),
    ("gpt-4o", True), ("llama3:8b", True), ("anthropic/claude-3.5-sonnet:beta", True),
    ("anthropic.claude-3-5-sonnet-20240620-v1:0", True),
])
def test_model_names(name, kept):
    settings, dropped, _, _ = rec.allowlisted_settings({"deep_think_llm": name, "analysts": ["market"]}, {})
    assert ("deep_think_llm" in settings) is kept
    assert ("deep_think_llm" in dropped) is not kept


@pytest.mark.unit
def test_vendor_maps():
    argument = {
        "analysts": ["market"],
        "data_vendors": {"core_stock_apis": "yfinance", "unknown_category": "yfinance", "news_data": "evil",
                         "fundamental_data": "https://host/x", "technical_indicators": "yfinance,alpha_vantage"},
        "tool_vendors": {"get_indicators": "alpha_vantage", "get_stock_data": "default", "not_a_tool": "yfinance",
                         "get_news": "yfinance,evil"},
    }
    settings, dropped, _, _ = rec.allowlisted_settings(argument, {})
    assert settings["data_vendors"] == {"core_stock_apis": "yfinance", "technical_indicators": "yfinance,alpha_vantage"}
    assert settings["tool_vendors"] == {"get_indicators": "alpha_vantage", "get_stock_data": "default"}
    for key in ("data_vendors.unknown_category", "data_vendors.news_data", "data_vendors.fundamental_data",
                "tool_vendors.not_a_tool", "tool_vendors.get_news"):
        assert key in dropped


@pytest.mark.unit
def test_known_names_equal_the_router():
    assert rec.known_categories() == set(router.TOOLS_CATEGORIES)
    assert rec.known_methods() == set(router.VENDOR_METHODS)
    assert rec.known_vendors() == {v for vendors in router.VENDOR_METHODS.values() for v in vendors} | {"default"}
    assert rec.known_vendors() == {"yfinance", "alpha_vantage", "sec_edgar", "fred", "polymarket", "default"}


@pytest.mark.unit
def test_the_allowlist_is_the_run_settings_key_set():
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
    graph.config = {"llm_provider": "openai", "deep_think_llm": "gpt-4o", "quick_think_llm": "gpt-4o-mini"}
    graph.selected_analysts = ["market"]
    assert set(TradingAgentsGraph.run_settings(graph)) == set(rec.ALLOWED_SETTINGS)


@pytest.mark.unit
def test_other_settings_are_never_kept():
    settings, _, _, _ = rec.allowlisted_settings({"backend_url": "https://u:p@h", "api_key": "x",
                                                  "analysts": ["market"], "max_debate_rounds": True}, {})
    assert set(settings) == {"analysts"}


@pytest.mark.unit
def test_the_analyst_selection_is_a_union():
    final = ds.state(market_report="", run_settings={"analysts": ["market", "news"]})
    data = build(final, settings={"analysts": ["news"]}).as_dict()
    assert "empty_report:market" in data["incomplete_reasons"]
    assert data["settings"]["analysts"] == ["market", "news"]


@pytest.mark.unit
@pytest.mark.parametrize("argument, saved", [(None, None), ({"analysts": ["market", "astrology"]}, None),
                                             (None, {"analysts": "market"})])
def test_an_unknown_selection(argument, saved):
    final = ds.state("Hold", run_settings=saved)
    data = build(final, settings=argument).as_dict()
    assert "analyst_selection_unknown" in data["incomplete_reasons"]


# T21: content.

@pytest.mark.unit
@pytest.mark.parametrize("key, text, reason", [
    ("investment_plan", "**Recommendation**: Buy\n\n**Rationale**: n/a\n\n**Strategic Actions**: Scale in.",
     "empty_report:investment_plan"),
    ("trader_investment_plan", "**Action**: Buy\n\n**Reasoning**:\n\nFINAL TRANSACTION PROPOSAL: **BUY**",
     "empty_report:trader_investment_plan"),
    ("investment_plan", "Buy it.", "empty_report:investment_plan"),
    ("market_report", "  n/a ", "empty_report:market"),
    ("sentiment_report", "**Overall Sentiment:** **Neutral**\n**Confidence:** Low\n", "empty_report:sentiment"),
])
def test_empty_texts(key, text, reason):
    data = build(ds.state("Hold", **{key: text})).as_dict()
    assert data["incomplete_reasons"] == [reason]


@pytest.mark.unit
def test_an_empty_structured_thesis():
    data = build(ds.state("Hold", fields={"investment_thesis": "n/a"})).as_dict()
    assert data["incomplete_reasons"] == ["empty_report:final_trade_decision"]


@pytest.mark.unit
@pytest.mark.parametrize("text, ok", [
    ("**Rating**: Buy\n\n### Decision Fields\nPrice Target: 120\nConfidence: 0.7\nHorizon Days: 90", False),
    ("**Rating**: Buy\n\n**Executive Summary**: Buy it now.\n\n### Decision Fields\nPrice Target: 120", False),
    ("**Rating**: Buy\n\n**Executive Summary**: Buy now.\n\n**Investment Thesis**: Demand.\n\n"
     "### Decision Fields\nPrice Target: 120", True),
    (f"{ds.NARRATIVE}\n\n**Rating**: Buy\n\n### Decision Fields\nPrice Target: 120", True),
])
def test_free_text_decision_content(text, ok):
    final = ds.state(text=text)
    final["decision_fields"]["source"] = "free_text"
    reasons = build(final).as_dict()["incomplete_reasons"]
    assert ("empty_report:final_trade_decision" not in reasons) is ok


@pytest.mark.unit
def test_a_hold_with_all_texts_and_no_numbers_is_complete():
    data = build(ds.state("Hold", fields={"confidence": None, "horizon_days": None, "time_horizon": None})).as_dict()
    assert data["complete"] is True
    assert "confidence" not in data and "horizon_days" not in data and "horizon_review_date" not in data


@pytest.mark.unit
def test_narrative_words():
    assert rec.narrative_words("**Rating**: Buy\nPrice Target: 120\n# Heading\n---\nFINAL TRANSACTION PROPOSAL: BUY") == 0
    assert rec.narrative_words(ds.NARRATIVE) >= rec.MIN_NARRATIVE_WORDS


# Builder errors.

@pytest.mark.unit
@pytest.mark.parametrize("ticker", ["0700.HK", "^GSPC", "GC=F", "TOOLONGTICKER", ""])
def test_a_ticker_outside_the_contract_raises(ticker):
    with pytest.raises(DecisionContractError):
        build(ds.state("Hold", ticker=ticker))


@pytest.mark.unit
@pytest.mark.parametrize("trade_date", ["January", "2026-1-9", "2026-02-30", "../x", None])
def test_a_bad_trade_date_raises(trade_date):
    with pytest.raises(DecisionContractError):
        build(ds.state(trade_date=trade_date))


@pytest.mark.unit
def test_ticker_is_upper_case_and_as_of_is_not_in_the_future():
    data = build(ds.state("Hold", ticker="spy")).as_dict()
    assert data["ticker"] == "SPY"
    assert datetime.fromisoformat(data["as_of"].replace("Z", "+00:00")) <= NOW


@pytest.mark.unit
def test_risk_profile_only_when_given():
    assert "risk_profile" not in build(ds.state()).as_dict()
    assert build(ds.state(), risk_profile="moderate").as_dict()["risk_profile"] == "moderate"


# Mutation (SME 3) and T31: the record is the builder's.

@pytest.mark.unit
def test_changing_the_input_state_or_a_copy_does_not_change_the_record():
    final = ds.state()
    record = build(final)
    before = record.as_dict()
    final["price_observation"]["price"] = 1.0
    final["decision_fields"]["target_price"] = 1.0
    copy_ = record.as_dict()
    copy_["target_price"] = 1.0
    copy_["instrument"]["ticker"] = "TLT"
    assert record.as_dict() == before
    obs = record["price_observation"]
    obs["price"] = 2.0
    assert record["price_observation"]["price"] == ds.CLOSE
    with pytest.raises(AttributeError):
        record._data = {}
    with pytest.raises(TypeError):
        record._data["complete"] = False


@pytest.mark.unit
def test_a_decision_record_cannot_be_made_outside_the_builder():
    with pytest.raises(TypeError):
        DecisionRecord({"complete": True})
    with pytest.raises(TypeError):
        DecisionRecord._make({"complete": True}, object())


# T22 and T30: check_producer_rules, rule by rule.

def complete_buy() -> dict:
    return build(ds.state()).as_dict()


def complete_hold() -> dict:
    return build(ds.state("Hold")).as_dict()


def mutate(data, **changes):
    data = copy.deepcopy(data)
    for key, value in changes.items():
        if value is ...:
            data.pop(key, None)
        else:
            data[key] = value
    return data


@pytest.mark.unit
def test_the_built_records_pass():
    for data in (complete_buy(), complete_hold(), build(ds.state(obs={})).as_dict()):
        rec.check_producer_rules(data)


TLT = instrument_object("TLT", "stock", "2026-12-08")


@pytest.mark.unit
@pytest.mark.parametrize("make", [
    lambda: mutate(complete_buy(), incomplete_reasons=["missing_confidence"]),            # complete with reasons
    lambda: mutate(complete_buy(), complete=False),                                       # incomplete with none
    lambda: mutate(complete_hold(), complete=False, incomplete_reasons=["made_up"]),
    lambda: mutate(complete_hold(), complete=False, incomplete_reasons=["empty_report:weather"]),
    lambda: mutate(complete_buy(), price_observation=...),                               # target, no observation
    lambda: mutate(complete_buy(), target_price=99.0),                                   # wrong side (and block)
    lambda: mutate(complete_hold(), target_price=130.0),                                 # hold with a target
    lambda: mutate(complete_buy(), official_close_checked=...),
    lambda: mutate(complete_buy(), official_close_checked=True),
    lambda: mutate(complete_buy(), instrument={k: v for k, v in complete_buy()["instrument"].items()
                                               if k != "list_version"}),
    lambda: mutate(complete_buy(), instrument={**complete_buy()["instrument"], "ticker": "TLT"}),     # T30
    lambda: mutate(complete_buy(), instrument={**complete_buy()["instrument"], "venue": "XNAS"}),
    lambda: mutate(complete_buy(), instrument={**complete_buy()["instrument"], "issue_id": TLT["issue_id"]}),
    lambda: mutate(complete_buy(), instrument={**complete_buy()["instrument"], "currency": "EUR"}),
    lambda: mutate(complete_buy(), instrument={**complete_buy()["instrument"], "list_version": "2025-01-01.1"}),
    lambda: mutate(complete_buy(), instrument=TLT),
    lambda: mutate(complete_buy(), instrument={**complete_buy()["instrument"], "identity": "verified"}),
    lambda: mutate(complete_buy(), rating="Hold"),                                       # rating and action
    lambda: mutate(complete_buy(), action="sell"),
    lambda: mutate(complete_buy(), confidence=0.9),                                      # not the block
    lambda: mutate(complete_buy(), horizon_days=30),
    lambda: mutate(complete_buy(), horizon_review_date="2027-01-01"),
    lambda: mutate(complete_buy(), decision_text="**Rating**: Overweight"),              # no block
    lambda: mutate(complete_buy(), price_observation={**complete_buy()["price_observation"],
                                                      "issue_id": TLT["issue_id"]}),     # O4
    lambda: mutate(complete_buy(), evidence_cutoff_source="derived"),
    lambda: mutate(complete_buy(), as_of="2026-12-08T22:00:00Z"),
    lambda: mutate(mutate(complete_buy(), complete=False, incomplete_reasons=["missing_confidence"]),
                   decision_text=complete_buy()["decision_text"].replace("Overweight", "Sell")),
])
def test_producer_rules_refuse(make):
    with pytest.raises(DecisionContractError):
        rec.check_producer_rules(make())


@pytest.mark.unit
def test_a_wrong_side_target_with_a_matching_block_is_refused_by_the_target_rule():
    data = complete_buy()
    data["decision_text"] = data["decision_text"].replace("Price Target: 120.0", "Price Target: 99.0")
    data["target_price"] = 99.0
    with pytest.raises(DecisionContractError, match="wrong side of the observed price") as info:
        rec.check_producer_rules(data)
    assert "field block" not in str(info.value)


@pytest.mark.unit
def test_swapped_instrument_is_refused_by_the_instrument_rule():
    data = mutate(complete_buy(), instrument={**complete_buy()["instrument"], "ticker": "TLT"})
    with pytest.raises(DecisionContractError, match="^instrument differs from the supported list$"):
        rec.check_producer_rules(data)


@pytest.mark.unit
def test_an_incomplete_record_with_a_target_needs_its_rating_in_the_text():
    data = mutate(complete_buy(), complete=False, incomplete_reasons=["missing_confidence"])
    data["decision_text"] = data["decision_text"].replace("**Rating**: Overweight", "**Rating**: Sell")
    with pytest.raises(DecisionContractError, match="a record with a target needs its rating"):
        rec.check_producer_rules(data)


@pytest.mark.unit
def test_a_hold_with_a_target_is_refused_by_the_hold_rule():
    data = complete_hold()
    data["decision_text"] = data["decision_text"].replace("Price Target: not provided", "Price Target: 130.0")
    data["target_price"] = 130.0
    with pytest.raises(DecisionContractError, match="a hold cannot have a target_price"):
        rec.check_producer_rules(data)
