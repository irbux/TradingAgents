"""The market analyst's price observation and the one rule that checks it.

Pure helpers: no network, no file. The observation is made from the call
records that the snapshot tool wrapper (``agents/observed_tools.py``) attached
to the analyst's tool messages; ``check_observation`` is the only rule that
decides whether it can back a buy or sell target.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, date, datetime

from tradingagents.dataflows import us_sessions
from tradingagents.dataflows.supported_securities import active_list, find_entry

TOOL = "get_verified_market_snapshot"
VERSION = 1
VENDOR = "yfinance"
BASIS = "yahoo_auto_adjusted_at_capture"
ROUTED_PRICE_TOOLS = ("get_stock_data", "get_indicators")
ACQUISITIONS = ("fresh_fetch", "cache_generation")

# The keys of a call record, and of an observation (which adds ``calls``).
RECORD_KEYS = frozenset({
    "tool", "version", "capture_id", "status", "requested_symbol", "vendor_symbol", "trade_date",
    "served_date", "session_date", "price", "vendor", "basis", "price_vendor_chains", "list_version",
    "issue_id", "acquired_at", "acquisition", "captured_at",
})
OBSERVATION_KEYS = RECORD_KEYS | {"calls"}

# Violation code -> incomplete reason.
REASON_BY_CODE = {
    "not_supported": "instrument_not_supported",
    "not_contemporaneous": "price_basis_unproven",
    "not_current_at_cutoff": "price_basis_unproven",
}
DEFAULT_REASON = "evidence_reference_mismatch"

_TIME = re.compile(
    r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])T([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d+)?"
    r"(Z|[+-]([01]\d|2[0-3]):[0-5]\d)$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------
# Time and date helpers shared by the decision package
# ---------------------------------------------------------------------------


def format_time(moment: datetime) -> str:
    """RFC 3339 in UTC with ``Z``; microseconds only when present."""
    text = moment.astimezone(UTC).isoformat()
    return text.replace("+00:00", "Z")


def parse_time(value) -> datetime | None:
    """A strict RFC 3339 date-time as an aware datetime, else ``None``."""
    if not isinstance(value, str) or not _TIME.match(value):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def parse_day(value) -> date | None:
    """A canonical ``YYYY-MM-DD`` calendar date, else ``None``."""
    if not isinstance(value, str) or not _DATE.match(value):
        return None
    try:
        day = date.fromisoformat(value)
    except ValueError:
        return None
    return day if day.isoformat() == value else None


def evidence_cutoff(trade_date, decided_at: datetime) -> datetime | None:
    """The earlier of 23:59:59 New York on ``trade_date`` and ``decided_at``."""
    end = us_sessions.end_of_day_new_york(trade_date)
    if end is None or decided_at is None:
        return None
    return min(end, decided_at)


# ---------------------------------------------------------------------------
# Capture helpers
# ---------------------------------------------------------------------------


def keep_first(current, new):
    """State reducer: the first non-empty value stays; later writes cannot replace it."""
    return current if current else new


_NO_DATA = ("DATA_UNAVAILABLE", "NO_DATA_AVAILABLE")
_REQUESTED = re.compile(r"^- Requested analysis date: (\d{4}-\d{2}-\d{2})$", re.M)
_LATEST = re.compile(r"^- Latest trading row used: (\d{4}-\d{2}-\d{2})$", re.M)
_CLOSE = re.compile(r"^\| Close \| ([^|]+) \|$", re.M)


def parse_snapshot(text) -> dict:
    """``status`` (ok, no_data, unparseable), ``served_date``, ``session_date``, ``price``."""
    if not isinstance(text, str):
        return {"status": "unparseable"}
    if text.lstrip().startswith(_NO_DATA):
        return {"status": "no_data"}
    latest_block = text.split("### Latest verified OHLCV row", 1)
    if len(latest_block) != 2:
        return {"status": "unparseable"}
    table = latest_block[1].split("###", 1)[0]
    requested, latest, close = _REQUESTED.findall(text), _LATEST.findall(text), _CLOSE.findall(table)
    if len(requested) != 1 or len(latest) != 1 or len(close) != 1:
        return {"status": "unparseable"}
    try:
        price = float(close[0].strip())
    except ValueError:
        return {"status": "unparseable"}
    if not math.isfinite(price) or price <= 0:
        return {"status": "unparseable"}
    return {"status": "ok", "served_date": requested[0], "session_date": latest[0], "price": price}


def select_observation(call_records, trade_date=None) -> dict:
    """The run's observation from the call records of the analyst's own history."""
    records = [r for r in call_records or [] if isinstance(r, dict)]
    if not records:
        return {"status": "missing", "calls": 0}
    ok = [r for r in records if r.get("status") == "ok"]
    if not ok:
        status = "no_data" if any(r.get("status") == "no_data" for r in records) else "unparseable"
        return {"status": status, "calls": len(records)}
    qualifying = [r for r in ok if r.get("served_date") == r.get("trade_date")
                  and (trade_date is None or r.get("trade_date") == trade_date)]
    if not qualifying:
        return {"status": "date_not_trade_date", "calls": len(records)}
    if len({(r.get("session_date"), r.get("price")) for r in qualifying}) > 1:
        return {"status": "conflict", "calls": len(records)}
    return {**qualifying[-1], "calls": len(qualifying)}


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_TYPES = {
    "tool": str, "capture_id": str, "status": str, "requested_symbol": str, "vendor_symbol": str,
    "trade_date": str, "served_date": str, "session_date": str, "vendor": str, "basis": str,
    "list_version": (str, type(None)), "issue_id": (str, type(None)), "acquired_at": (str, type(None)),
    "acquisition": str, "captured_at": str, "price_vendor_chains": dict,
}


# The form ``uuid.uuid4().hex`` gives: 32 lower-case hex digits, version 4, RFC 4122 variant.
_CAPTURE_ID = re.compile(r"^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$")


def is_capture_id(value) -> bool:
    """Whether ``value`` has the form of a capture id the wrapper generates."""
    return isinstance(value, str) and _CAPTURE_ID.fullmatch(value) is not None


def _malformed(obs: dict) -> bool:
    if set(obs) != OBSERVATION_KEYS:
        return True
    if not is_capture_id(obs.get("capture_id")):
        return True
    for key, kind in _TYPES.items():
        if not isinstance(obs[key], kind):
            return True
    if not (isinstance(obs["version"], int) and not isinstance(obs["version"], bool)):
        return True
    if not (isinstance(obs["calls"], int) and not isinstance(obs["calls"], bool) and obs["calls"] >= 1):
        return True
    if not _is_number(obs["price"]):
        return True
    if obs["tool"] != TOOL or obs["version"] != VERSION or obs["vendor"] != VENDOR or obs["basis"] != BASIS:
        return True
    if parse_time(obs["captured_at"]) is None or parse_day(obs["session_date"]) is None:
        return True
    return obs["acquired_at"] is not None and parse_time(obs["acquired_at"]) is None


def check_observation(obs, *, ticker, trade_date, as_of, decided_at, generated_at=None) -> list[str]:
    """All violation codes of ``obs`` for this record; an empty list means valid.

    ``as_of``, ``decided_at`` and ``generated_at`` are aware datetimes or RFC
    3339 strings. Every comparison uses parsed UTC instants.
    """
    if not isinstance(obs, dict) or not obs or obs.get("status") == "missing":
        return ["observation_missing"]
    if obs.get("status") != "ok":
        status = obs.get("status")
        return [f"observation_{status}" if isinstance(status, str) and re.fullmatch(r"[a-z_]{1,32}", status)
                else "observation_malformed"]
    if _malformed(obs):
        return ["observation_malformed"]

    as_of, decided_at = _instant(as_of), _instant(decided_at)
    generated_at = _instant(generated_at) if generated_at is not None else None
    trade_day = parse_day(trade_date) if isinstance(trade_date, str) else trade_date
    session_day = parse_day(obs["session_date"])
    captured_at, acquired_at = parse_time(obs["captured_at"]), parse_time(obs["acquired_at"])
    codes: list[str] = []

    # O2 symbol, O3 dates.
    if obs["requested_symbol"].upper() != ticker or obs["vendor_symbol"] != ticker:
        codes.append("symbol_differs")
    if trade_day is None or obs["trade_date"] != trade_day.isoformat() or obs["served_date"] != obs["trade_date"]:
        codes.append("date_differs")

    # O4 list entry of the observed session, bound to the trade-date instrument.
    entry = find_entry(ticker, session_day)
    if entry is None:
        codes.append("not_supported")
    else:
        trade_entry = find_entry(ticker, trade_day) if trade_day else None
        if (obs["list_version"] != active_list().version or obs["issue_id"] != entry.issue_id
                or (trade_entry is not None and trade_entry.issue_id != entry.issue_id)):
            codes.append("list_differs")

    # O5 price and session.
    if not (math.isfinite(obs["price"]) and obs["price"] > 0):
        codes.append("bad_price")
    session = us_sessions.is_session(session_day)
    if session is None:
        return [*codes, "calendar_unavailable"]
    if not session or (trade_day is not None and session_day > trade_day):
        codes.append("bad_session")

    # O6 effective vendor chain of the 2 routed price tools.
    if obs["price_vendor_chains"] != dict.fromkeys(ROUTED_PRICE_TOOLS, VENDOR):
        codes.append("vendor_chain_not_yahoo_only")

    # Acquisition time must be tied to the data the tool returned.
    if acquired_at is None or obs["acquisition"] not in ACQUISITIONS:
        codes.append("acquisition_unproven")

    close = us_sessions.session_close(session_day) if session else None
    following = us_sessions.next_session(session_day)
    following_close = us_sessions.session_close(following) if following else None
    if session and (close is None or following_close is None):
        return [*codes, "calendar_unavailable"]

    # O7 floor, O8 window end.
    if session and acquired_at is not None and acquired_at < close + us_sessions.CLOSE_FLOOR:
        codes.append("observation_before_floor")
    if session and captured_at >= following_close + us_sessions.CLOSE_FLOOR:
        codes.append("not_contemporaneous")

    # O9 order.
    if (decided_at is None or (acquired_at is not None and acquired_at > captured_at)
            or captured_at > decided_at or (generated_at is not None and decided_at > generated_at)):
        codes.append("time_order")

    # O10 cutoff.
    expected = evidence_cutoff(trade_day, decided_at) if trade_day and decided_at else None
    if (as_of is None or expected is None or as_of != expected
            or us_sessions.new_york_date(as_of) != trade_day):
        codes.append("cutoff_differs")

    # O11 no later session had completed at the cutoff.
    if as_of is not None and session:
        last = us_sessions.last_completed_session(as_of)
        if last is None:
            return [*codes, "calendar_unavailable"]
        if session_day < last:
            codes.append("not_current_at_cutoff")
    return codes


def _instant(value) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else None
    return parse_time(value)


def reasons_for(codes: list[str]) -> list[str]:
    """The incomplete reasons for a list of violation codes, without repeats, in a stable order."""
    reasons = []
    for code in codes:
        reason = REASON_BY_CODE.get(code, DEFAULT_REASON)
        if reason not in reasons:
            reasons.append(reason)
    return reasons
