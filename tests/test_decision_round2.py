"""Regression tests for review round 2 and the SME code check (trada-0002).

Each test names the item of the combined list that it covers. Item 1 (cache
reads) is in ``tests/test_observed_tools.py``; items 9 and 11 are in
``tests/test_decision_sample_run.py``.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.dataflows import price_observation as po, us_sessions
from tradingagents.decision import fields as f, pm, record as rec
from tradingagents.decision.fields import DecisionFields
from tradingagents.decision.record import (
    DecisionContractError,
    DecisionRecord,
    build_decision_record,
)
from tradingagents.decision.writer import write_decision_file


def build(final, **kwargs):
    kwargs.setdefault("now", ds.NOW)
    return build_decision_record(final, **kwargs).as_dict()


# Item 2: the manager's own rating.

ABSTAINING = (f"{ds.NARRATIVE}\n\nRating: Unrated\n\nThe consensus rating: Buy is widely quoted, but I do not "
              "issue a direction of my own.\n\n### Decision Fields\nPrice Target: 120\nConfidence: 0.7\n"
              "Horizon Days: 90\nTime Horizon: 3 months\nCurrent Price: 100.5")


@pytest.mark.unit
@pytest.mark.parametrize("text, rating", [
    ("**Rating**: Overweight\n\nbody", "Overweight"),
    ("- **Rating**: **Sell**", "Sell"),
    ("## Final Rating: Buy", "Buy"),
    ("Our rating - Hold", "Hold"),
    ("Rating: Unrated\nconsensus rating: Buy", "REVIEW"),
    ("consensus rating: Buy", "REVIEW"),
    ("Trader's rating: Buy", "REVIEW"),
    ("Rating: N/A", "REVIEW"),
    ("Rating: Buy\nRating: Sell", "REVIEW"),
    ("Rating Scale: Buy, Overweight, Hold", "REVIEW"),
    ("The analysts rate it a Buy.", "REVIEW"),
    ("", "REVIEW"),
    (None, "REVIEW"),
])
def test_manager_rating(text, rating):
    assert f.manager_rating(text) == rating


@pytest.mark.unit
def test_a_free_text_abstention_is_review(monkeypatch):
    monkeypatch.setattr(us_sessions, "utcnow", sample.Clock(po.parse_time(ds.DECIDED)))
    llm = MagicMock()
    llm.invoke.side_effect = [AIMessage(content=ABSTAINING)]
    final = ds.state()
    final.pop("decision_fields")
    text, rating, fields = pm.decide(llm, None, "prompt", final)
    assert rating == "REVIEW" and llm.invoke.call_count == 1
    final.update(final_trade_decision=text, final_rating=rating, decision_fields=fields)
    data = build(final)
    assert (data["rating"], data["action"], data["complete"]) == ("REVIEW", "hold", False)
    assert "no_rating" in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
def test_an_old_state_never_reads_a_quoted_rating():
    final = ds.state(text=ABSTAINING)
    del final["final_rating"], final["decision_fields"]
    data = build(final)
    assert data["rating"] == "REVIEW" and "target_price" not in data


@pytest.mark.unit
def test_the_graph_writes_review_for_an_abstaining_manager(tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "FREE_TEXT", ABSTAINING)
    _, record, _ = sample.run(tmp_path, "free-text")
    assert (record["rating"], record["complete"]) == ("REVIEW", False)
    assert "target_price" not in record and "no_rating" in record["incomplete_reasons"]


# Item 3: the required market analyst.

@pytest.mark.unit
def test_a_saved_selection_without_market_cannot_give_a_complete_buy():
    final = ds.state(market_report="", run_settings={"analysts": ["news"]})
    data = build(final)
    assert data["complete"] is False and "target_price" not in data
    assert "empty_report:market" in data["incomplete_reasons"]


@pytest.mark.unit
@pytest.mark.parametrize("argument", [{"analysts": ["news"]}, {"analysts": []}, None])
def test_a_state_without_its_selection_is_unknown(argument):
    final = ds.state(market_report="")
    del final["run_settings"]
    data = build(final, settings=argument)
    assert data["complete"] is False and "target_price" not in data
    assert "analyst_selection_unknown" in data["incomplete_reasons"]


@pytest.mark.unit
def test_a_rebuild_of_a_run_state_keeps_its_selection(tmp_path):
    model = sample.model_for(sample.SCENARIOS["complete"])
    model.empty_for = (po.TOOL,)
    state, record, _ = sample.run(tmp_path, "complete", model)
    assert "empty_report:market" in record["incomplete_reasons"]
    assert state["run_settings"]["analysts"] == ["market", "social", "news", "fundamentals"]
    for argument in ({"analysts": ["news"]}, {"analysts": []}):
        again = build_decision_record(state, settings=argument).as_dict()
        assert again["complete"] is False and "target_price" not in again
        assert "empty_report:market" in again["incomplete_reasons"]


@pytest.mark.unit
@pytest.mark.parametrize("asset_type", [..., None, 5])
def test_a_missing_asset_type_keeps_identity_unproven(asset_type):
    final = ds.state()
    if asset_type is ...:
        del final["asset_type"]
    else:
        final["asset_type"] = asset_type
    data = build(final)
    assert data["instrument"]["identity"] == "unproven"
    assert "instrument_identity_unproven" in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
def test_the_producer_rules_need_the_market_report_for_a_complete_buy():
    data = build(ds.state())
    del data["analyst_reports"]["market"]
    with pytest.raises(DecisionContractError, match="market analyst"):
        rec.check_producer_rules(data)
    data = build(ds.state())
    data["settings"]["analysts"] = ["news"]
    with pytest.raises(DecisionContractError, match="market analyst"):
        rec.check_producer_rules(data)


# Item 4: the capture id.

@pytest.mark.unit
@pytest.mark.parametrize("capture_id", ["", "broken", "c" * 32, "0E2C56D8D18C4FE4996F8FD138FFE21D",
                                        "0e2c56d8d18c1fe4996f8fd138ffe21d"])
def test_a_malformed_capture_id_is_refused(capture_id):
    final = ds.state(obs=ds.observation(capture_id=capture_id), capture_id=capture_id)
    data = build(final)
    assert data["complete"] is False and "target_price" not in data
    assert data["diagnostics"]["observation_violations"] == ["observation_malformed"]


@pytest.mark.unit
@pytest.mark.parametrize("manager_id", ["", "broken", None])
def test_the_manager_needs_a_well_formed_capture_id(manager_id):
    final = ds.state()
    final["decision_fields"]["observation_capture_id"] = manager_id
    data = build(final)
    assert data["complete"] is False and "target_price" not in data
    assert "capture_id_differs" in data["diagnostics"]["observation_violations"]


@pytest.mark.unit
def test_is_capture_id():
    import uuid

    assert po.is_capture_id(uuid.uuid4().hex)
    assert not po.is_capture_id(str(uuid.uuid4()))


# Item 5: narrative.

@pytest.mark.unit
@pytest.mark.parametrize("value", ["---", "***", "___", "| |", "#", "- - -", "\n---\n"])
def test_markup_only_is_empty(value):
    assert not f.has_content(value)


@pytest.mark.unit
def test_a_markup_only_structured_narrative_is_empty():
    data = build(ds.state(fields={"executive_summary": "---", "investment_thesis": "---"}))
    assert "empty_report:final_trade_decision" in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
def test_a_markup_only_report_is_empty():
    data = build(ds.state(market_report="---"))
    assert "empty_report:market" in data["incomplete_reasons"]


@pytest.mark.unit
def test_a_restored_narrative_is_read_from_the_text_as_well():
    final = ds.state()
    final["final_trade_decision"] = (final["final_trade_decision"]
                                     .replace("Build the position over 2 weeks.", "")
                                     .replace("Steady demand and fair valuation support 120.", "---"))
    assert final["decision_fields"]["empty_fields"] == []
    data = build(final)
    assert "empty_report:final_trade_decision" in data["incomplete_reasons"] and "target_price" not in data


@pytest.mark.unit
def test_a_markup_only_free_text_decision_is_empty():
    text = "---\n\n**Rating**: Buy\n\n---\n\n" + f.render_block({"Price Target": 120.0})
    final = ds.state(text=text)
    final["decision_fields"]["source"] = "free_text"
    assert "empty_report:final_trade_decision" in build(final)["incomplete_reasons"]


# Item 6: no top-level target on an incomplete record.

@pytest.mark.unit
@pytest.mark.parametrize("changes, reason", [
    ({"fields": {"confidence": None}}, "missing_confidence"),
    ({"market_report": ""}, "empty_report:market"),
    ({"fields": {"investment_thesis": ""}}, "empty_report:final_trade_decision"),
    ({"news_report": "  "}, "empty_report:news"),
])
def test_an_incomplete_record_has_no_top_level_target(changes, reason):
    data = build(ds.state(**changes))
    assert data["incomplete_reasons"] == [reason] and "target_price" not in data
    assert data["diagnostics"]["unverified_target_price"] == 120.0
    assert "price_observation" in data                      # the observation itself passed


@pytest.mark.unit
def test_the_writer_refuses_a_target_on_an_incomplete_record():
    data = build(ds.state())
    data.update(complete=False, incomplete_reasons=["empty_report:news"])
    with pytest.raises(DecisionContractError, match="only on a complete record"):
        rec.check_producer_rules(data)


# Item 7: horizon overflow.

@pytest.mark.unit
@pytest.mark.parametrize("horizon", [3_000_000, 3_650_000, 2_932_897])
def test_an_unrepresentable_review_date_is_a_missing_horizon(tmp_path, horizon):
    record = build_decision_record(ds.state(fields={"horizon_days": horizon}), now=ds.NOW)
    data = record.as_dict()
    assert data["incomplete_reasons"] == ["missing_horizon_days"]
    assert "horizon_days" not in data and "horizon_review_date" not in data and "target_price" not in data
    assert write_decision_file(record, tmp_path).exists()


@pytest.mark.unit
def test_an_overflowing_horizon_gets_the_correction(monkeypatch):
    monkeypatch.setattr(us_sessions, "utcnow", sample.Clock(po.parse_time(ds.DECIDED)))
    first = DecisionFields(rating="Overweight", executive_summary="s", investment_thesis="t", price_target=120.0,
                           confidence=0.7, horizon_days=3_650_000)
    second = DecisionFields(rating="Overweight", executive_summary="s", investment_thesis="t", price_target=120.0,
                            confidence=0.7, horizon_days=90)
    structured = MagicMock()
    structured.invoke.side_effect = [first, second]
    final = ds.state()
    final.pop("decision_fields")
    _, _, fields = pm.decide(MagicMock(), structured, "prompt", final)
    assert structured.invoke.call_count == 2 and fields["horizon_days"] == 90
    assert "no valid Horizon Days" in structured.invoke.call_args_list[1].args[0]


@pytest.mark.unit
@pytest.mark.parametrize("n", [10_001, 10**9, 10**18, 2**63])
def test_a_huge_session_count_is_bounded(n):
    assert us_sessions.nth_session_after("2026-12-08", n) is None
    assert f.sessions_to_days("2026-12-08", n) is None


@pytest.mark.unit
def test_review_date_overflow():
    assert f.review_date("2026-12-08", 10**9) is None
    assert f.review_date("2026-12-08", 90) == "2027-03-08"


# Item 8: the writer boundary.

@pytest.mark.unit
def test_a_plain_dict_with_settings_outside_the_allowlist_is_refused(tmp_path):
    data = build(ds.state(obs={}))
    assert data["complete"] is False and "target_price" not in data
    for change in ({"backend_url": "https://example.invalid/v1"}, {"api_key": "x"},
                   {"deep_think_llm": "user:pass@host"}, {"data_vendors": {"core_stock_apis": "evil"}}):
        bad = copy.deepcopy(data)
        bad["settings"].update(change)
        with pytest.raises(DecisionContractError, match="allowlist"):
            write_decision_file(bad, tmp_path)
    assert not list(tmp_path.iterdir())
    assert write_decision_file(data, tmp_path).exists()


@pytest.mark.unit
@pytest.mark.parametrize("analysts", [[{"name": "market"}], [["market"]], [1], "market", [None]])
def test_a_non_string_analyst_name_is_unknown(analysts):
    final = ds.state("Hold", run_settings={"analysts": analysts})
    data = build(final, settings={"analysts": analysts})
    assert "analyst_selection_unknown" in data["incomplete_reasons"]


@pytest.mark.unit
def test_the_privileged_path_takes_only_the_concrete_type(tmp_path):
    record = build_decision_record(ds.state(), now=ds.NOW)

    class Lying(DecisionRecord):
        __slots__ = ()

        def as_dict(self):
            return {"complete": True}

    lying = object.__new__(Lying)
    object.__setattr__(lying, "_data", record._data)
    with pytest.raises(DecisionContractError):
        write_decision_file(lying, tmp_path)

    class DictRecord(dict):
        pass

    with pytest.raises(DecisionContractError):
        write_decision_file(DictRecord(build(ds.state(obs={}))), tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.unit
def test_the_dict_restriction_is_checked_on_the_detached_copy(monkeypatch, tmp_path):
    """The writer copies first; a change to the caller's dict after the copy is not published."""
    from tradingagents.decision import writer

    data = build(ds.state(obs={}))
    real_deepcopy = copy.deepcopy
    seen = []

    def copy_then_change(value, *args):
        detached = real_deepcopy(value, *args)
        if value is data:
            data["complete"] = True                  # the caller changes its dict after the copy
            seen.append(1)
        return detached

    monkeypatch.setattr(writer.copy, "deepcopy", copy_then_change)
    path = write_decision_file(data, tmp_path)
    assert seen and '"complete": false' in path.read_text()


# Item 10: a restored Hold with a derived cutoff.

@pytest.mark.unit
def test_a_restored_hold_with_a_derived_cutoff_is_written(tmp_path):
    final = ds.state("Hold", decided="2026-12-09T13:00:00Z")
    del final["decision_fields"]["evidence_cutoff"]
    record = build_decision_record(final, now=datetime(2026, 12, 9, 13, 0, 10, tzinfo=UTC))
    data = record.as_dict()
    assert data["evidence_cutoff_source"] == "derived"
    assert "price_observation" not in data
    assert data["diagnostics"]["price_observation"]["capture_id"] == ds.CAPTURE_ID
    assert (data["action"], data["complete"]) == ("hold", True)
    assert write_decision_file(record, tmp_path).exists()
