"""The decision record: one finished run as the decision contract states it.

``build_decision_record`` maps a final state to the record; ``validate_record``
checks the contract rules in pure Python. A run that cannot fill a required
field gives a valid record with ``complete=false`` and the reasons, never an
error and never a repaired decision.
"""

from __future__ import annotations

import math
import re
import uuid
from datetime import UTC, datetime
from typing import Any

from tradingagents.agents.rating import RATING_REVIEW, run_rating
from tradingagents.decision.fields import fields_from_text

SCHEMA_VERSION = "1.0"

ACTIONS = ("buy", "sell", "hold")
TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")

# The map v0.7.1 already uses (backtest ``_DIRECTION`` and the trader prompt).
ACTION_BY_RATING = {
    "Buy": "buy",
    "Overweight": "buy",
    "Hold": "hold",
    "Underweight": "sell",
    "Sell": "sell",
}

# Analyst keys as ``run_settings()["analysts"]`` lists them -> (record name, state key).
_ANALYST_REPORTS = {
    "market": ("market", "market_report"),
    "social": ("sentiment", "sentiment_report"),
    "news": ("news", "news_report"),
    "fundamentals": ("fundamentals", "fundamentals_report"),
}
_PLAN_KEYS = ("investment_plan", "trader_investment_plan", "final_trade_decision")
_REQUIRED = ("schema_version", "run_id", "as_of", "ticker", "action", "complete")
_NUMERIC = ("target_price", "confidence", "horizon_days")


class DecisionContractError(ValueError):
    """A decision record breaks the decision contract; no file is written."""


def action_for(rating: str) -> str:
    """The contract action for a 5-tier rating; ``REVIEW`` and unknown values hold."""
    return ACTION_BY_RATING.get(rating, "hold")


def target_is_consistent(action: str, target: float, reference: float) -> bool:
    """A buy target lies above the reference close, a sell target below it (strict)."""
    if action == "buy":
        return target > reference
    if action == "sell":
        return target < reference
    return True


def correctable_defects(action: str, fields: dict, reference: float | None) -> list[str]:
    """Defects of a buy or sell that a new answer from the model can fix."""
    if action not in ("buy", "sell"):
        return []
    defects = [f"missing_{name}" for name in _NUMERIC if fields.get(name) is None]
    target = fields.get("target_price")
    if target is not None and reference is not None and not target_is_consistent(action, target, reference):
        defects.append("target_inconsistent_with_action")
    return defects


def _format_time(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _as_of(trade_date: str | None, now: datetime) -> str:
    """The end of the trade date in UTC, but not later than ``now``."""
    if trade_date:
        try:
            end = datetime.strptime(str(trade_date), "%Y-%m-%d").replace(
                hour=23, minute=59, second=59, tzinfo=UTC)
            return _format_time(min(end, now))
        except ValueError:
            pass
    return _format_time(now)


def _drop_empty(value: Any) -> Any:
    """Drop ``None`` values at every depth: the contract has no nullable field."""
    if isinstance(value, dict):
        return {k: _drop_empty(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_drop_empty(v) for v in value if v is not None]
    return value


def _blank(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()


def build_decision_record(
    final_state: dict,
    *,
    run_id: str | None = None,
    settings: dict | None = None,
    risk_profile: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Map a finished run's state to a decision record.

    Raises ``DecisionContractError`` only when the ticker does not match the
    contract pattern. Every other defect gives ``complete=false``.
    """
    now = (now or datetime.now(UTC)).astimezone(UTC)
    ticker = str(final_state.get("company_of_interest") or "").strip().upper()
    if not TICKER_PATTERN.match(ticker):
        raise DecisionContractError(
            f"ticker {ticker!r} does not match the decision contract pattern {TICKER_PATTERN.pattern}")

    trade_date = final_state.get("trade_date")
    decision_text = final_state.get("final_trade_decision") or ""
    rating = run_rating(final_state)
    action = action_for(rating)

    stored = final_state.get("decision_fields")
    if isinstance(stored, dict) and stored:
        fields = dict(stored)
    else:
        # A state from an old state log or checkpoint: read the decision text.
        fields = {**fields_from_text(decision_text), "source": "decision_text", "retried": False}

    reference = fields.get("reference_price")
    reference_source = "verified_close" if reference is not None else None
    if reference is None and fields.get("current_price") is not None:
        reference, reference_source = fields["current_price"], "model_current_price"

    reasons: list[str] = []
    if rating == RATING_REVIEW:
        reasons.append("no_rating")
    target = fields.get("target_price")
    rejected_target = None
    if action in ("buy", "sell"):
        reasons += [f"missing_{name}" for name in _NUMERIC if fields.get(name) is None]
        if reference is None:
            reasons.append("no_reference_price")
        elif target is not None and not target_is_consistent(action, target, reference):
            reasons.append("target_inconsistent_with_action")
            rejected_target, target = target, None

    selected = (settings or {}).get("analysts") or []
    for key in selected:
        name, state_key = _ANALYST_REPORTS.get(key, (None, None))
        if state_key and _blank(final_state.get(state_key)):
            reasons.append(f"empty_report:{name}")
    reasons += [f"empty_report:{key}" for key in _PLAN_KEYS if _blank(final_state.get(key))]

    analyst_reports = {
        name: final_state[state_key]
        for name, state_key in _ANALYST_REPORTS.values()
        if not _blank(final_state.get(state_key))
    }

    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id or uuid.uuid4().hex,
        "as_of": _as_of(trade_date, now),
        "ticker": ticker,
        "action": action,
        "target_price": target,
        "confidence": fields.get("confidence"),
        "horizon_days": fields.get("horizon_days"),
        "complete": not reasons,
        "risk_profile": risk_profile,
        "analyst_reports": analyst_reports,
        # Extra properties: the contract allows them; the trader must not depend on them.
        "rating": rating,
        "trade_date": trade_date,
        "generated_at": _format_time(now),
        "current_price": fields.get("reference_price") or fields.get("current_price"),
        "time_horizon": fields.get("time_horizon"),
        "incomplete_reasons": reasons,
        "diagnostics": {
            "source": fields.get("source"),
            "retried": fields.get("retried"),
            "reference_price": reference,
            "reference_price_date": fields.get("reference_price_date") if reference_source == "verified_close" else None,
            "reference_price_source": reference_source,
            "model_current_price": fields.get("current_price"),
            "rejected_target_price": rejected_target,
        },
        "decision_text": decision_text,
        "settings": settings,
    }
    return _drop_empty(record)


def _finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(v) for v in value)
    return True


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _rfc3339(value: Any) -> bool:
    if not isinstance(value, str) or not re.match(
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$", value):
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def validate_record(record: dict) -> None:
    """Check a record against the decision contract; raise ``DecisionContractError`` on a defect."""
    if not isinstance(record, dict):
        raise DecisionContractError("a decision record must be an object")
    defects = [f"missing required field {key!r}" for key in _REQUIRED if key not in record]
    get = record.get
    if "schema_version" in record and get("schema_version") != SCHEMA_VERSION:
        defects.append(f"schema_version must be {SCHEMA_VERSION!r}")
    if "run_id" in record and not (isinstance(get("run_id"), str) and len(get("run_id")) >= 8):
        defects.append("run_id must be a string of 8 or more characters")
    if "as_of" in record and not _rfc3339(get("as_of")):
        defects.append("as_of must be an RFC 3339 date-time")
    if "ticker" in record and not (isinstance(get("ticker"), str) and TICKER_PATTERN.match(get("ticker"))):
        defects.append(f"ticker must match {TICKER_PATTERN.pattern}")
    if "action" in record and get("action") not in ACTIONS:
        defects.append(f"action must be one of {ACTIONS}")
    if "target_price" in record and not (_is_number(get("target_price")) and get("target_price") > 0):
        defects.append("target_price must be a number above 0")
    if "confidence" in record and not (_is_number(get("confidence")) and 0 <= get("confidence") <= 1):
        defects.append("confidence must be a number from 0 to 1")
    if "horizon_days" in record and not (isinstance(get("horizon_days"), int)
                                         and not isinstance(get("horizon_days"), bool)
                                         and get("horizon_days") >= 1):
        defects.append("horizon_days must be an integer of 1 or more")
    if "complete" in record and not isinstance(get("complete"), bool):
        defects.append("complete must be a boolean")
    if "risk_profile" in record and not isinstance(get("risk_profile"), str):
        defects.append("risk_profile must be a string")
    if "analyst_reports" in record and not isinstance(get("analyst_reports"), dict):
        defects.append("analyst_reports must be an object")
    if get("complete") is True and get("action") in ("buy", "sell"):
        defects += [f"a complete {get('action')} needs {key!r}" for key in _NUMERIC if key not in record]
    if not _finite(record):
        defects.append("the record holds NaN or infinity")
    if defects:
        raise DecisionContractError("; ".join(defects))
