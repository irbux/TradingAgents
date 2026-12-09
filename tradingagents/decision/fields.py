"""The decision's numeric fields: schema, rendering, the field block and strict parsers.

Every parser accepts a value only when the whole value matches its grammar,
after surrounding white space and Markdown ``*`` are removed. It never reads a
prefix of a longer text. Anything else is missing (``None``). The schema, the
text path and the record builder use the same parsers.

Trade fields are read only from the manager's own field block (``### Decision
Fields`` at the end of the decision). No other text is ever searched for them.

The label reader ``field`` and ``clean_field_value`` are ported from
BichengWang/TradingAgents#79 (``cli/report_fields.py``).
"""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import date, timedelta
from functools import lru_cache
from html.parser import HTMLParser
from typing import Any

from pydantic import Field, PrivateAttr, field_validator, model_validator

from tradingagents.agents.rating import RATING_REVIEW, RATINGS_5_TIER
from tradingagents.agents.schemas import PortfolioDecision, render_pm_decision
from tradingagents.dataflows import us_sessions

NOT_PROVIDED = "not provided"
BLOCK_HEADING = "### Decision Fields"
BLOCK_LABELS = ("Price Target", "Confidence", "Horizon Days", "Time Horizon", "Current Price")

# Confidence words and the number each stands for (PR #79 vocabulary).
CONFIDENCE_WORDS = {"low": 0.3, "medium": 0.6, "high": 0.8}
_DAYS_PER_UNIT = {"day": 1, "week": 7, "month": 30, "quarter": 91, "year": 365}

# Texts that hold no content (the PR #79 list).
EMPTY_VALUES = {"n/a", "na", "none", "null", "nil", "-", "tbd", "unknown", NOT_PROVIDED,
                "not available", "unavailable"}


# ---------------------------------------------------------------------------
# Ported label reader (PR #79)
# ---------------------------------------------------------------------------


def field(text: str, name: str) -> str:
    """The value of a labelled line (``**Name**: value``) or table row, or ``""``."""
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


class _TextNodes(HTMLParser):
    """The text nodes of an HTML document: no attributes, comments, declarations,
    processing instructions, or ``script``, ``style`` and ``template`` content.

    Each part is ``(text, is_code)``: text inside ``code`` or ``pre`` is code.
    """

    _HIDDEN = {"script", "style", "template"}
    _CODE = {"code", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[tuple[str, bool]] = []
        self._hidden = 0
        self._code = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._HIDDEN:
            self._hidden += 1
        elif tag in self._CODE:
            self._code += 1

    def handle_endtag(self, tag):
        if tag in self._HIDDEN and self._hidden:
            self._hidden -= 1
        elif tag in self._CODE and self._code:
            self._code -= 1

    def handle_data(self, data):
        if not self._hidden:
            self.parts.append((data, self._code > 0))


def _text_nodes(markup: str) -> list[tuple[str, bool]]:
    parser = _TextNodes()
    parser.feed(markup)
    parser.close()
    return parser.parts


class _RawHtml(_TextNodes):
    """One raw-HTML pass over all text nodes of one field, in document order.

    Inline Markdown splits a raw element across text nodes (``<template>**x**</template>``),
    so 1 parser reads them all and keeps the hidden-element state from node to node.
    Code text is never read as HTML: it does not open or close an element, and it
    is visible unless it lies inside a hidden element. Raw ``code`` tags do not make code.
    """

    _CODE: set[str] = set()

    def add_code(self, text: str) -> None:
        if not self._hidden:
            self.parts.append((text, True))


def _raw_html_pass(parts: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    parser = _RawHtml()
    for text, is_code in parts:
        if is_code:
            parser.add_code(text)
        else:
            parser.feed(text)
    parser.close()
    return parser.parts


def _raw_html_parts(parts: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Text that the renderer passed through as raw HTML, read as HTML until it does not change."""
    for _ in range(4):
        again = _raw_html_pass(parts)
        if again == parts:
            break
        parts = again
    return parts


@lru_cache(maxsize=1)
def _renderer():
    # The report's own Markdown renderer and configuration (tradingagents/report_html.py).
    from tradingagents.report_html import _markdown

    return _markdown()


def visible_text(value: Any) -> str:
    """The text a reader sees in a field, exactly as written, white space collapsed.

    The field is rendered once with the report's Markdown renderer and its text
    nodes are read with an HTML parser. Text the renderer shows as code is
    visible as it is. Other text can be raw HTML that the renderer passed
    through as text; it is read as HTML (hidden elements, comments and tags
    give no text). One parser reads all such text of the field in order, so a
    hidden element stays hidden when inline Markdown splits it.
    """
    if not isinstance(value, str) or not value.strip():
        return ""
    parts = _raw_html_parts(_text_nodes(_renderer().render(value)))
    return " ".join(" ".join(text for text, _ in parts).split())


def has_content(value: Any) -> bool:
    """Whether a reader can see text in the field: a letter or digit in its visible text.

    A placeholder of the PR #79 list ("n/a", "not provided") is not content.
    """
    text = visible_text(value)
    return any(c.isalnum() for c in text) and text.rstrip(".").strip().lower() not in EMPTY_VALUES


# ---------------------------------------------------------------------------
# Strict parsers (section 6.2)
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _clean(value: str) -> str:
    return value.strip().strip("*").strip()


_PRICE = re.compile(
    r"^(?:US\$|\$|USD\s?)?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\s?USD)?\.?$")


def parse_price(value: Any) -> float | None:
    """1 whole-value positive price in US dollars, else ``None`` (rule 1)."""
    if _is_number(value):
        number = float(value)
    elif isinstance(value, str):
        m = _PRICE.match(_clean(value))
        if not m:
            return None
        number = float(m.group(1).replace(",", ""))
    else:
        return None
    return number if math.isfinite(number) and number > 0 else None


_CONF_NUMBER = re.compile(r"^(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\.\d+)$")
_CONF_PERCENT = re.compile(r"^(\d+(?:\.\d+)?)\s?%$")
_CONF_LABEL = re.compile(r"^(low|medium|high)\.?$", re.I)


def parse_confidence_detail(value: Any) -> tuple[float | None, str | None]:
    """``(value, source)``; source is ``number``, ``percent`` or ``label`` (rule 2)."""
    if _is_number(value):
        number = float(value)
        return (number, "number") if math.isfinite(number) and 0 <= number <= 1 else (None, None)
    if not isinstance(value, str):
        return None, None
    text = _clean(value)
    if m := _CONF_LABEL.match(text):
        return CONFIDENCE_WORDS[m.group(1).lower()], "label"
    if m := _CONF_PERCENT.match(text):
        number = float(m.group(1)) / 100
        return (number, "percent") if 0 <= number <= 1 else (None, None)
    if m := _CONF_NUMBER.match(text):
        number = float(m.group(1))
        return (number, "number") if math.isfinite(number) and 0 <= number <= 1 else (None, None)
    return None, None


def parse_confidence(value: Any) -> float | None:
    return parse_confidence_detail(value)[0]


_DAYS_TEXT = re.compile(r"^(\d{1,9})(?:\s?(?:calendar\s)?days?)?$", re.I)
_SESSIONS_TEXT = re.compile(r"^(\d{1,9})\s?(?:trading days?|business days?|sessions?)$", re.I)


def parse_horizon(value: Any) -> tuple[int | None, int | None]:
    """``(calendar_days, sessions)`` from a ``Horizon Days`` value (rule 3)."""
    if isinstance(value, bool):
        return None, None
    if isinstance(value, int):
        return (value, None) if value >= 1 else (None, None)
    if isinstance(value, float):
        ok = math.isfinite(value) and value.is_integer() and value >= 1
        return (int(value), None) if ok else (None, None)
    if not isinstance(value, str):
        return None, None
    text = _clean(value)
    if m := _DAYS_TEXT.match(text):
        days = int(m.group(1))
        return (days, None) if days >= 1 else (None, None)
    if m := _SESSIONS_TEXT.match(text):
        sessions = int(m.group(1))
        return (None, sessions) if sessions >= 1 else (None, None)
    return None, None


def parse_horizon_days(value: Any) -> int | None:
    return parse_horizon(value)[0]


_TIME_HORIZON = re.compile(
    r"^(\d{1,9})(?:\s?(?:-|–|—|to)\s?(\d{1,9}))?\s?(day|week|month|quarter|year)s?$", re.I)


def horizon_from_time_horizon(text: Any) -> tuple[int | None, int | None]:
    """``(calendar_days, sessions)`` from a whole ``Time Horizon`` text; a range uses its lower bound."""
    if not isinstance(text, str):
        return None, None
    cleaned = _clean(text)
    if m := _TIME_HORIZON.match(cleaned):
        low, high = int(m.group(1)), m.group(2)
        if high is not None and int(high) <= low:
            return None, None
        days = low * _DAYS_PER_UNIT[m.group(3).lower()]
        return (days, None) if days >= 1 else (None, None)
    if m := _SESSIONS_TEXT.match(cleaned):
        sessions = int(m.group(1))
        return (None, sessions) if sessions >= 1 else (None, None)
    return None, None


def sessions_to_days(trade_date, sessions: int) -> int | None:
    """Calendar days from ``trade_date`` to its ``sessions``-th XNYS session after it."""
    day = _as_date(trade_date)
    target = us_sessions.nth_session_after(day, sessions) if day else None
    return (target - day).days if target else None


def _as_date(value) -> date | None:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def review_date(trade_date, horizon_days) -> str | None:
    """The trade date plus ``horizon_days``; ``None`` when that date cannot be represented."""
    day = _as_date(trade_date)
    if day is None or not isinstance(horizon_days, int) or isinstance(horizon_days, bool):
        return None
    try:
        return (day + timedelta(days=horizon_days)).isoformat()
    except OverflowError:
        return None


def _clean_time_horizon(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text[:200] if has_content(text) else None


def _raw_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return str(value)[:80]


# ---------------------------------------------------------------------------
# The manager's own rating
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def document_lines(text: str) -> list[tuple[str, bool]]:
    """``(line, quoted)`` for each line; quoted lines are not the author's own text.

    A line is quoted inside a fenced code block (an unclosed fence runs to the
    end), as an indented code line (4 spaces or a tab), or as a block quote (``>``).
    """
    result, fence = [], None
    for line in text.splitlines():
        m = _FENCE.match(line)
        if fence is not None:
            result.append((line, True))
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                    and not line.strip().strip(fence[0]):
                fence = None
            continue
        if m:
            fence = m.group(1)
            result.append((line, True))
            continue
        quoted = line.startswith(("    ", "\t")) or line.lstrip().startswith(">")
        result.append((line, quoted))
    return result


_OWN_RATING_LINE = re.compile(
    r"^ {0,3}(?:(?:[-+*\u2022]|\d+[.)])\s+)?[\s*_#]*"
    r"(?:(?:final|our|overall|my|recommended|revised|updated|new|current|adjusted|amended)\s+)*"
    r"rating[\s*_]*[:\-\u2010-\u2015](?P<value>.*)$", re.IGNORECASE)
_RATINGS = {r.lower(): r for r in RATINGS_5_TIER}


def _rating_value(value: str) -> str:
    """One whole recognized rating, or ``REVIEW`` ("Buy or Sell", "Unrated", "N/A")."""
    text = visible_text(value).strip().rstrip(".").strip()
    return _RATINGS.get(text.lower(), RATING_REVIEW)


def manager_rating(text: Any) -> str:
    """The rating the decision text gives as its own, or ``REVIEW``.

    Only the manager's own rating lines count ("**Rating**: X", "Final Rating: X",
    "Revised Rating: X"), outside fenced, indented and block-quoted text. Each
    such line must hold one whole recognized value, and all must agree. No such
    line, an abstention, an unknown value or a choice ("Buy or Sell") gives
    ``REVIEW``. A label of someone else ("consensus rating: Buy") is never read.
    It is used for free-text answers, diagnostics and a Hold; a free-text answer
    never gives a complete buy or sell.
    """
    if not isinstance(text, str):
        return RATING_REVIEW
    found = set()
    for line, quoted in document_lines(unicodedata.normalize("NFKC", text)):
        if not quoted and (m := _OWN_RATING_LINE.match(line)):
            found.add(_rating_value(m.group("value")))
    return found.pop() if len(found) == 1 else RATING_REVIEW


_RENDERED_RATING = re.compile(r"^\*\*Rating\*\*: (?P<value>[^\n]*)$")


def rendered_rating(text: Any) -> str:
    """The rating of a structured rendering: its first line, ``**Rating**: X``, else ``REVIEW``.

    ``render_pm_decision`` writes the typed rating on the first line. Quoted
    ratings later in the summary or thesis are not read.
    """
    if not isinstance(text, str) or not text:
        return RATING_REVIEW
    m = _RENDERED_RATING.match(text.split("\n", 1)[0])
    return _RATINGS.get(m.group("value").strip().lower(), RATING_REVIEW) if m else RATING_REVIEW


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class DecisionFields(PortfolioDecision):
    """The Portfolio Manager's final decision with its numeric fields.

    Give the rating, the executive summary and the investment thesis. For a
    Buy, Overweight, Underweight or Sell rating also give a target price, a
    confidence and a horizon in days, all supported by the analysts' evidence.
    Omit a field that the evidence does not support; never invent a value.
    """

    current_price: float | None = Field(
        default=None,
        description="The latest close that the market report states, as 1 number in US dollars. Omit it if "
                    "the report does not state one.",
    )
    price_target: float | None = Field(
        default=None,
        description="1 target price in US dollars, digits only (for example 123.45). No range, no "
                    "alternatives, no percentage. A Buy or Overweight target lies above the latest close; an "
                    "Underweight or Sell target lies below it. Never substitute the current, entry or stop "
                    "price. Omit it if the evidence does not support a target.",
    )
    confidence: float | None = Field(
        default=None,
        description="Confidence in the decision as 1 number from 0 to 1. Below 0.4: weak or thin evidence. "
                    "0.4 to 0.7: mixed evidence. Above 0.7: strong and consistent evidence.",
    )
    horizon_days: int | None = Field(
        default=None,
        description="The decision horizon as 1 whole number of calendar days counted from the analysis date "
                    "(for example 90 for about 3 months).",
    )

    _raw: dict = PrivateAttr(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _keep_raw(cls, data, handler):
        instance = handler(data)
        if isinstance(data, dict):
            instance._raw = {k: data.get(k) for k in ("price_target", "confidence", "horizon_days")}
        return instance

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


def _raw_of(decision: Any) -> dict:
    raw = getattr(decision, "_raw", None)
    return raw if isinstance(raw, dict) else {}


def _block_value(value: Any) -> str:
    if value is None:
        return NOT_PROVIDED
    if isinstance(value, float):
        return repr(value)
    return " ".join(str(value).split())


def render_block(values: dict) -> str:
    """The field block: the heading and 1 line for each label."""
    lines = [BLOCK_HEADING]
    for label in BLOCK_LABELS:
        lines.append(f"{label}: {_block_value(values.get(label))}")
    return "\n".join(lines)


def render_decision(decision: PortfolioDecision) -> str:
    """``render_pm_decision`` followed by the field block."""
    raw = _raw_of(decision)
    horizon = getattr(decision, "horizon_days", None)
    if not isinstance(horizon, int) or isinstance(horizon, bool):
        horizon = None
    if horizon is None and parse_horizon(raw.get("horizon_days"))[1] is not None:
        horizon = _clean(str(raw["horizon_days"]))   # a session count, converted by decide
    values = {
        "Price Target": parse_price(getattr(decision, "price_target", None)),
        "Confidence": parse_confidence(getattr(decision, "confidence", None)),
        "Horizon Days": horizon,
        "Time Horizon": _clean_time_horizon(getattr(decision, "time_horizon", None)),
        "Current Price": parse_price(getattr(decision, "current_price", None)),
    }
    return f"{render_pm_decision(decision)}\n\n{render_block(values)}"


# ---------------------------------------------------------------------------
# The field block (rule 5)
# ---------------------------------------------------------------------------

_HEADING = re.compile(r"^#{1,6}\s*Decision Fields$", re.I)
_BLOCK_LINE = re.compile(r"^(?:[-*+]\s+)?(?:\*\*)?([A-Za-z ]+?)(?:\*\*)?\s*:\s*(?:\*\*)?(.*?)(?:\*\*)?$")


def visible_heading(line: str) -> str:
    return line.strip().lstrip(">").strip().strip("`~").strip()


def read_field_block(text: Any) -> tuple[str, dict]:
    """``(status, {label: value})``; status is ``ok``, ``absent``, ``multiple`` or ``invalid``."""
    if not isinstance(text, str):
        return "absent", {}
    lines = document_lines(text)
    if any(quoted and _HEADING.match(visible_heading(line)) for line, quoted in lines):
        return "multiple", {}        # a quoted block is never the manager's own
    starts = [i for i, (line, quoted) in enumerate(lines) if not quoted and _HEADING.match(line.strip())]
    if not starts:
        return "absent", {}
    if len(starts) > 1:
        return "multiple", {}
    values: dict = {}
    labels = {label.lower(): label for label in BLOCK_LABELS}
    for line, quoted in lines[starts[0] + 1:]:
        if not line.strip():
            continue
        if quoted:
            return "invalid", {}
        m = _BLOCK_LINE.match(line.strip())
        label = labels.get(m.group(1).strip().lower()) if m else None
        if label is None or label in values:
            return "invalid", {}
        values[label] = m.group(2).strip()
    return "ok", values


# ---------------------------------------------------------------------------
# Field dicts
# ---------------------------------------------------------------------------

MANAGER_KEYS = ("target_price", "confidence", "horizon_days", "time_horizon", "current_price",
                "confidence_raw", "confidence_source", "horizon_raw", "horizon_days_source",
                "horizon_sessions", "fields_block", "empty_fields")


def _fields(target, confidence_raw, horizon_raw, time_horizon, current, block: str, empty=None) -> dict:
    confidence, confidence_source = parse_confidence_detail(confidence_raw)
    days, sessions = parse_horizon(horizon_raw)
    source = "stated" if days is not None else ("converted_from_sessions" if sessions else None)
    time_horizon = _clean_time_horizon(time_horizon)
    if days is None and sessions is None:
        days, sessions = horizon_from_time_horizon(time_horizon)
        source = "derived_from_text" if days is not None else (
            "converted_from_sessions" if sessions else None)
    return {
        "target_price": parse_price(target),
        "confidence": confidence,
        "horizon_days": days,
        "time_horizon": time_horizon,
        "current_price": parse_price(current),
        "confidence_raw": _raw_text(confidence_raw),
        "confidence_source": confidence_source,
        "horizon_raw": _raw_text(horizon_raw),
        "horizon_days_source": source,
        "horizon_sessions": sessions,
        "fields_block": block,
        "empty_fields": list(empty or []),
    }


def fields_from_decision(decision: Any) -> dict:
    """The fields of a structured decision, from its typed values only.

    Uses ``getattr``: a plain ``PortfolioDecision`` (or a test double) has no
    ``confidence`` or ``horizon_days``, and those read as missing.
    """
    raw = _raw_of(decision)
    confidence = raw.get("confidence", getattr(decision, "confidence", None))
    horizon = raw.get("horizon_days", getattr(decision, "horizon_days", None))
    typed_horizon = getattr(decision, "horizon_days", None)
    if parse_horizon(horizon) == (None, None):
        horizon = typed_horizon
    empty = [name for name in ("executive_summary", "investment_thesis")
             if not has_content(getattr(decision, name, None))]
    return _fields(getattr(decision, "price_target", None), confidence, horizon,
                   getattr(decision, "time_horizon", None), getattr(decision, "current_price", None),
                   "ok", empty)


def fields_from_text(text: Any) -> dict:
    """The fields of a decision text, read only from its field block."""
    status, values = read_field_block(text)
    if status != "ok":
        return _fields(None, None, None, None, None, status)
    return _fields(values.get("Price Target"), values.get("Confidence"), values.get("Horizon Days"),
                   values.get("Time Horizon"), values.get("Current Price"), status)


def resolve_horizon(fields: dict, trade_date) -> dict:
    """Convert a session-count horizon with the trade date; the result is a new dict.

    A horizon whose review date cannot be represented is missing.
    """
    fields = dict(fields)
    sessions = fields.get("horizon_sessions")
    if fields.get("horizon_days") is None and isinstance(sessions, int) and not isinstance(sessions, bool):
        fields["horizon_days"] = sessions_to_days(trade_date, sessions) if sessions >= 1 else None
        if fields["horizon_days"] is None:
            fields["horizon_days_source"] = None
    days = fields.get("horizon_days")
    if days is not None and _as_date(trade_date) is not None and review_date(trade_date, days) is None:
        # The review date cannot be represented: the horizon is missing.
        fields["horizon_days"] = None
        fields["horizon_days_source"] = None
    return fields


def normalize_fields(stored: Any) -> dict:
    """Pass every stored value through the parsers; a bad value becomes missing."""
    stored = stored if isinstance(stored, dict) else {}
    days, sessions = parse_horizon(stored.get("horizon_days"))
    stored_sessions = stored.get("horizon_sessions")
    if sessions is None and isinstance(stored_sessions, int) and not isinstance(stored_sessions, bool) \
            and stored_sessions >= 1:
        sessions = stored_sessions
    source = stored.get("horizon_days_source")
    block = stored.get("fields_block")
    empty = stored.get("empty_fields")
    return {
        "target_price": parse_price(stored.get("target_price")),
        "confidence": parse_confidence(stored.get("confidence")),
        "horizon_days": days,
        "time_horizon": _clean_time_horizon(stored.get("time_horizon")),
        "current_price": parse_price(stored.get("current_price")),
        "confidence_raw": _raw_text(stored.get("confidence_raw")) if isinstance(
            stored.get("confidence_raw"), str) else None,
        "confidence_source": stored.get("confidence_source") if stored.get("confidence_source") in (
            "number", "percent", "label") else None,
        "horizon_raw": _raw_text(stored.get("horizon_raw")) if isinstance(stored.get("horizon_raw"), str) else None,
        "horizon_days_source": source if source in (
            "stated", "derived_from_text", "converted_from_sessions") else None,
        "horizon_sessions": sessions,
        "fields_block": block if block in ("ok", "absent", "multiple", "invalid") else None,
        "empty_fields": [e for e in empty if e in ("executive_summary", "investment_thesis")]
        if isinstance(empty, list) else [],
    }
