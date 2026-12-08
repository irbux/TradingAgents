"""The decision's numeric fields: schema, rendering and parsers.

The Portfolio Manager states a target price, a confidence and a horizon with
its rating. ``DecisionFields`` asks for them on the structured path; the
parsers read them from free text when a provider gives only text, and from a
saved decision text that predates ``decision_fields`` in the state.

A bad value becomes ``None``. It never fails the whole decision: the decision
record then says which field is missing (``complete=false``).

The text parsers (``field``, ``clean_field_value``, ``parse_money``,
``extract_price_target``) are ported from BichengWang/TradingAgents#79
(``cli/report_fields.py``).
"""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import Field, field_validator

from tradingagents.agents.schemas import PortfolioDecision, render_pm_decision

NOT_PROVIDED = "not provided"

# Free-text confidence words, as PR #79 asked for them, and the number each
# stands for.
CONFIDENCE_WORDS = {"low": 0.3, "medium": 0.6, "high": 0.8}

# Calendar days for each unit of a free-text horizon ("3-6 months").
_DAYS_PER_UNIT = {"day": 1, "week": 7, "month": 30, "quarter": 91, "year": 365}


# ---------------------------------------------------------------------------
# Text parsers (ported from PR #79)
# ---------------------------------------------------------------------------


def field(text: str, name: str) -> str:
    """The value of a labelled line (``**Name**: value``) or table row, or ``""``.

    A value on the next line is read; a next line that is itself a label is not.
    """
    if not text:
        return ""
    m = re.search(
        rf"^[ \t]*(?:[-*][ \t]+|\d+[.)][ \t]+)?(?:\*\*)?{re.escape(name)}"
        rf"(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?(?:\n[ \t]*)?([^\n]+)$",
        text, flags=re.I | re.M,
    )
    if m:
        value = clean_field_value(m.group(1))
        if not re.match(r"(?:\*\*)?[A-Za-z][^\n:]*?(?:\*\*)?\s*:", value):
            return value
    m = re.search(
        rf"^\|\s*\*{{0,2}}{re.escape(name)}\*{{0,2}}\s*\|\s*(.+?)\s*\|",
        text,
        flags=re.I | re.M,
    )
    return clean_field_value(m.group(1)) if m else ""


def clean_field_value(value: str) -> str:
    return value.strip().strip("*").strip()


def parse_money(value: str) -> float | None:
    """A single positive price from text such as ``$1,234.50``, else ``None``.

    Percentages, ranges, durations and basis points are not prices.
    """
    value = value.strip().replace("**", "").replace(",", "")
    m = re.match(r"^(?:[$€£¥]\s*)?([0-9]+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?=$|\s|[();!?]|\.(?!\d))", value)
    if not m or re.match(
        r"\s*(?:%|(?:[-–—/]|to\b)\s*(?:[$€£¥]\s*)?\d|"
        r"(?:[-–—]\s*)?(?:(?:business|trading)\s+)?"
        r"(?:days?|weeks?|months?|quarters?|years?|hours?|minutes?|seconds?|[dwmqy]|"
        r"percent(?:age)?|basis\s+points?|bps?|times|multiple)\b)",
        value[m.end():], flags=re.I,
    ):
        return None
    number = float(m.group(1))
    return number if math.isfinite(number) and number > 0 else None


def extract_price_target(decision_text: str) -> float | None:
    """The decision's target price from its labelled lines, else ``None``."""
    for name in (
        "Price Target",
        "Target Price",
        "Near-term target",
        "Medium-term target",
        "Base-case target",
        "Fair Value",
        "Valuation Target",
    ):
        value = field(decision_text, name)
        if value:
            target = parse_money(value)
            if target is not None:
                return target
    return None


# ---------------------------------------------------------------------------
# Value parsers shared by the schema validators and the text path
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_price(value: Any) -> float | None:
    """A positive, finite price, else ``None``.

    ``None`` for a bool, NaN, infinity, 0, a negative number, a percentage, a
    range, or anything that is not a single number.
    """
    if _is_number(value):
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    if isinstance(value, str):
        return parse_money(value)
    return None


_CONFIDENCE_NUMBER = re.compile(r"^(\d+(?:\.\d+)?|\.\d+)\s*(%)?(?=$|\s|[(),;])")
_RANGE_AFTER = re.compile(r"\s*(?:[-–—/]|to\b)\s*\d", re.I)


def parse_confidence(value: Any) -> float | None:
    """A confidence from 0 to 1, else ``None``.

    Accepts a number from 0 to 1, a percentage ("65%" is 0.65), and the words
    low, medium and high (0.3, 0.6, 0.8).
    """
    if _is_number(value):
        number = float(value)
        return number if math.isfinite(number) and 0 <= number <= 1 else None
    if not isinstance(value, str):
        return None
    text = value.strip().replace("**", "").strip().lower()
    if not text:
        return None
    words = re.findall(r"[a-z]+", text)
    if words and words[0] in CONFIDENCE_WORDS and text.startswith(words[0]):
        # "High" or "High (strong evidence)"; not "high to medium".
        if not any(w in CONFIDENCE_WORDS for w in words[1:]):
            return CONFIDENCE_WORDS[words[0]]
        return None
    m = _CONFIDENCE_NUMBER.match(text)
    if not m or _RANGE_AFTER.match(text[m.end():]):
        return None
    number = float(m.group(1))
    if m.group(2):
        number /= 100
    return number if 0 <= number <= 1 else None


_HORIZON_DAYS_TEXT = re.compile(r"^(\d+)(?:\.0+)?\s*(?:(?:calendar\s+)?days?)?$", re.I)


def parse_horizon_days(value: Any) -> int | None:
    """A whole number of calendar days, 1 or more, else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and value >= 1:
            return int(value)
        return None
    if isinstance(value, str):
        m = _HORIZON_DAYS_TEXT.match(value.strip().replace("**", "").strip())
        if m:
            days = int(m.group(1))
            return days if days >= 1 else None
    return None


_TIME_HORIZON = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:(?:-|–|—|to)\s*\d+(?:\.\d+)?\s*)?[- ]?\s*"
    r"(?:(?:business|trading|calendar)\s+)?(day|week|month|quarter|year)s?\b",
    re.I,
)


def horizon_days_from_time_horizon(time_horizon: Any) -> int | None:
    """Calendar days from a text horizon; a range uses its lower bound.

    "3-6 months" gives 90, "2 weeks" 14, "1 year" 365.
    """
    if not isinstance(time_horizon, str):
        return None
    m = _TIME_HORIZON.search(time_horizon)
    if not m:
        return None
    days = round(float(m.group(1)) * _DAYS_PER_UNIT[m.group(2).lower()])
    return days if days >= 1 else None


def _clean_time_horizon(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or text.lower() in {NOT_PROVIDED, "n/a", "na", "none", "null", "unknown", "-"}:
        return None
    return text


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class DecisionFields(PortfolioDecision):
    """The Portfolio Manager's final decision with its numeric fields.

    Give the rating, the executive summary and the investment thesis. For a
    Buy, Overweight, Underweight or Sell rating also give the current price,
    a target price, a confidence and a horizon in days, all supported by the
    analysts' evidence. Omit a field that the evidence does not support; never
    invent a value to fill it.
    """

    current_price: float | None = Field(
        default=None,
        description=(
            "The latest verified close that the market report states, as an "
            "absolute number in the instrument's quote currency. Omit it if the "
            "report does not state one."
        ),
    )
    price_target: float | None = Field(
        default=None,
        description=(
            "One positive absolute target price in the instrument's quote "
            "currency, supported by the analysts' evidence (valuation or "
            "technical objective). Never a percentage or a range. Never "
            "substitute the current, entry or stop price. Omit it if the "
            "evidence does not support a target."
        ),
    )
    confidence: float | None = Field(
        default=None,
        description=(
            "Confidence in the decision as a number from 0 to 1. Below 0.4: weak "
            "or thin evidence. 0.4 to 0.7: mixed evidence. Above 0.7: strong and "
            "consistent evidence."
        ),
    )
    horizon_days: int | None = Field(
        default=None,
        description=(
            "The decision horizon as a whole number of calendar days, 1 or more "
            "(for example 90 for about 3 months)."
        ),
    )

    # Same name as the parent's validator, so this stricter rule replaces it.
    @field_validator("price_target", "current_price", mode="before")
    @classmethod
    def _nullish_float_to_none(cls, v):
        return parse_price(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence_or_none(cls, v):
        return parse_confidence(v)

    @field_validator("horizon_days", mode="before")
    @classmethod
    def _horizon_days_or_none(cls, v):
        return parse_horizon_days(v)

    @field_validator("time_horizon", mode="before")
    @classmethod
    def _time_horizon_or_none(cls, v):
        return _clean_time_horizon(v)


def _shown(value: Any) -> str:
    return NOT_PROVIDED if value is None else str(value)


def render_decision(decision: PortfolioDecision) -> str:
    """``render_pm_decision`` plus the Current Price, Confidence and Horizon Days lines."""
    parts = [render_pm_decision(decision)]
    for label, name in (("Current Price", "current_price"),
                        ("Confidence", "confidence"),
                        ("Horizon Days", "horizon_days")):
        parts.extend(["", f"**{label}**: {_shown(getattr(decision, name, None))}"])
    return "\n".join(parts)


def _with_derived_horizon(fields: dict) -> dict:
    if fields["horizon_days"] is None:
        fields["horizon_days"] = horizon_days_from_time_horizon(fields["time_horizon"])
    return fields


def fields_from_decision(decision: Any) -> dict:
    """The numeric fields of a structured decision.

    Uses ``getattr``: a plain ``PortfolioDecision`` (or a test double) has no
    ``confidence`` or ``horizon_days``, and those read as missing.
    """
    return _with_derived_horizon({
        "target_price": parse_price(getattr(decision, "price_target", None)),
        "confidence": parse_confidence(getattr(decision, "confidence", None)),
        "horizon_days": parse_horizon_days(getattr(decision, "horizon_days", None)),
        "current_price": parse_price(getattr(decision, "current_price", None)),
        "time_horizon": _clean_time_horizon(getattr(decision, "time_horizon", None)),
    })


def fields_from_text(text: str) -> dict:
    """The numeric fields read from a decision's labelled lines."""
    text = text if isinstance(text, str) else ""
    return _with_derived_horizon({
        "target_price": extract_price_target(text),
        "confidence": parse_confidence(field(text, "Confidence")),
        "horizon_days": parse_horizon_days(field(text, "Horizon Days")),
        "current_price": parse_price(field(text, "Current Price")),
        "time_horizon": _clean_time_horizon(field(text, "Time Horizon")),
    })
