"""Decision files validate against the decision contract (JSON Schema).

The contract file lives outside this public repository. Set
``TRADA_DECISION_SCHEMA`` to its path to run these tests; without it they skip.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests import decision_sample_run as sample
from tests.support import decision_states as ds
from tradingagents.dataflows.price_observation import parse_time
from tradingagents.decision import build_decision_record, validate_record
from tradingagents.decision.record import DecisionContractError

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
    data = json.loads(path.read_text(encoding="utf-8"))
    validator.validate(data)
    assert data["official_close_checked"] is False


@pytest.mark.unit
@pytest.mark.parametrize("final", [
    ds.state(), ds.state("Hold"), ds.state("Sell", fields={"price_target": 80.0}),
    ds.state(obs={}), ds.state(ticker="NVDA"), ds.state("Hold", ticker="NVDA"), ds.state(ticker="WTI"),
    ds.state(fields={"price_target": 90.0}), ds.state(fields={"confidence": None, "horizon_days": None}),
    ds.state("Hold", final_rating="Unrated"),
], ids=["buy", "hold", "sell", "no-observation", "unsupported", "unsupported-hold", "alias", "wrong-side",
        "no-numbers", "review"])
def test_built_records_validate(validator, final):
    data = build_decision_record(final, risk_profile="moderate", now=ds.NOW).as_dict()
    validate_record(data)
    validator.validate(data)


@pytest.mark.unit
@pytest.mark.parametrize("change", [{"action": "overweight"}, {"ticker": "0700.HK"}, {"as_of": "2026-01-09"},
                                    {"run_id": "short"}, {"target_price": 0}, {"confidence": 1.2},
                                    {"horizon_days": 0}, {"as_of": "2026-12-08T22:00:03+00:60"}])
def test_both_checks_refuse_the_same_defects(validator, change):
    from jsonschema import ValidationError

    data = build_decision_record(ds.state(), now=ds.NOW).as_dict()
    data.update(change)
    with pytest.raises(DecisionContractError):
        validate_record(data)
    with pytest.raises(ValidationError):
        validator.validate(data)


# T14: validate_record and the format checker agree on 20 strings.

TIMES = [
    "2026-12-08T22:00:03Z", "2026-12-08T22:00:03.123456Z", "2026-12-08T17:00:03-05:00", "2026-12-08T22:00:03+00:00",
    "2026-12-08T23:59:59+23:59", "2024-02-29T00:00:00Z", "2026-12-08T22:00:03+00:60", "2026-12-08T22:00:03+24:00",
    "2026-13-08T22:00:03Z", "2026-02-30T22:00:03Z", "2026-12-08 22:00:03Z", "2026-12-08", "2026-12-08T22:00Z",
    "2026-12-08T24:00:00Z", "2026-12-08T22:60:00Z", "2026-12-08T22:00:03", "2025-02-29T00:00:00Z",
    "2026-12-08T22:00:03+0500", "2026-12-08T22:00:03.Z", "2026-12-32T22:00:03Z",
]


@pytest.mark.unit
@pytest.mark.parametrize("text", TIMES)
def test_rfc3339_agreement(validator, text):
    assert (parse_time(text) is not None) is validator.format_checker.conforms(text, "date-time")
