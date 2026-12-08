"""Decision files validate against the decision contract (JSON Schema).

The contract file lives outside this public repository. Set
``TRADA_DECISION_SCHEMA`` to its path to run these tests; without it they skip.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests import decision_sample_run as sample
from tradingagents.decision import build_decision_record, validate_record

SCHEMA_ENV = "TRADA_DECISION_SCHEMA"

pytestmark = pytest.mark.skipif(not os.environ.get(SCHEMA_ENV),
                                reason=f"{SCHEMA_ENV} is not set: no decision contract to validate against")


@pytest.fixture(scope="module")
def validator():
    from jsonschema import Draft202012Validator, FormatChecker

    schema = json.loads(Path(os.environ[SCHEMA_ENV]).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


@pytest.mark.unit
def test_the_format_checker_checks_date_time(validator):
    """Without rfc3339-validator the date-time format passes anything."""
    assert "date-time" in validator.format_checker.checkers
    assert not validator.format_checker.conforms("2026-01-09", "date-time")


@pytest.mark.unit
@pytest.mark.parametrize("scenario", sample.SCENARIOS)
def test_each_sample_run_file_validates(tmp_path, validator, scenario):
    _, record, path = sample.run(tmp_path, scenario)
    validator.validate(json.loads(path.read_text(encoding="utf-8")))
    expected_complete = scenario in ("complete", "free-text")
    assert record["complete"] is expected_complete


BASE_STATE = {
    "company_of_interest": "NVDA", "trade_date": "2026-01-09", "market_report": "M",
    "investment_plan": "P", "trader_investment_plan": "T",
}
FIELDS = {"target_price": 120.0, "confidence": 0.7, "horizon_days": 90, "reference_price": 100.5,
          "reference_price_date": "2026-01-09", "source": "structured", "retried": False}


@pytest.mark.unit
@pytest.mark.parametrize("rating, fields", [
    ("Overweight", FIELDS),
    ("Sell", dict(FIELDS, target_price=80.0)),
    ("Hold", {}),
    ("REVIEW", {}),
    ("Buy", dict(FIELDS, target_price=None)),
    ("Buy", dict(FIELDS, target_price=90.0)),
    ("Underweight", dict(FIELDS, confidence=None, horizon_days=None)),
])
def test_built_records_validate(validator, rating, fields):
    state = {**BASE_STATE, "final_rating": rating, "final_trade_decision": f"**Rating**: {rating}",
             "decision_fields": fields}
    record = build_decision_record(state, settings={"analysts": ["market"]}, risk_profile="moderate",
                                   now=datetime(2026, 12, 8, tzinfo=UTC))
    validate_record(record)
    validator.validate(record)


@pytest.mark.unit
@pytest.mark.parametrize("change", [{"action": "overweight"}, {"ticker": "0700.HK"}, {"as_of": "2026-01-09"},
                                    {"run_id": "short"}, {"target_price": 0}, {"confidence": 1.2},
                                    {"horizon_days": 0}])
def test_the_pure_python_check_and_the_schema_agree_on_defects(validator, change):
    from jsonschema import ValidationError

    from tradingagents.decision import DecisionContractError

    state = {**BASE_STATE, "final_rating": "Overweight", "final_trade_decision": "x", "decision_fields": FIELDS}
    record = {**build_decision_record(state, now=datetime(2026, 12, 8, tzinfo=UTC)), **change}
    with pytest.raises(DecisionContractError):
        validate_record(record)
    with pytest.raises(ValidationError):
        validator.validate(record)
