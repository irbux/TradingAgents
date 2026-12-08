"""The market analyst's snapshot tool, with the price it served captured.

``observed_market_snapshot`` has the name, the arguments and the description
of ``get_verified_market_snapshot``. It calls the upstream tool function once
and returns its text unchanged; the model sees nothing new. The call record
goes to the tool message as its artifact, which the model does not see.

``observation_update`` makes the run's ``price_observation`` from the call
records in the analyst's own history, on its last turn. The state key keeps
its first value (``keep_first``), so no later write can replace it.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool

from tradingagents.agents import tools as upstream_tools
from tradingagents.dataflows import acquisition, router, us_sessions
from tradingagents.dataflows.price_observation import (
    BASIS,
    ROUTED_PRICE_TOOLS,
    TOOL,
    VENDOR,
    VERSION,
    format_time,
    parse_snapshot,
    select_observation,
)
from tradingagents.dataflows.supported_securities import active_list, find_entry
from tradingagents.dataflows.symbols import normalize_symbol


def _vendor_chains() -> dict:
    chains = {}
    for method in ROUTED_PRICE_TOOLS:
        try:
            chains[method] = router.get_vendor(router.get_category_for_method(method), method)
        except Exception:  # noqa: BLE001 - an unknown chain fails the rule, not the call
            chains[method] = "unknown"
    return chains


def acquisition_time(events: list, t_before: datetime, t_after: datetime) -> tuple[datetime | None, str]:
    """``(acquired_at, acquisition)`` for the 1 load of a snapshot call.

    A fresh fetch made during this call is dated by the time just before its
    request. A cache read is dated only when the exact bytes it read were
    written by a fetch of this process and the file did not change during the
    read. A call whose end precedes its start, and anything else, is
    ``(None, reason)``.
    """
    if t_after < t_before:
        return None, "inconsistent"
    if len(events) != 1:
        return None, "ambiguous" if events else "unknown"
    event = events[0]
    if event.get("changed"):
        return None, "changed"
    started = event.get("started_at")
    if not isinstance(started, datetime) or started.tzinfo is None:
        return None, "unknown"
    if started > t_after:
        return None, "future"
    if event.get("kind") == "fresh_fetch":
        return (started, "fresh_fetch") if started >= t_before else (None, "inconsistent")
    if event.get("kind") == "cache":
        return started, "cache_generation"
    return None, "unknown"


def capture(symbol: str, curr_date: str, look_back_days: int = 30, trade_date: str = "") -> tuple[str, dict]:
    """Call the upstream snapshot function once; return its text and 1 call record."""
    t_before = us_sessions.utcnow()
    with acquisition.listen() as events:
        text = upstream_tools.get_verified_market_snapshot.func(
            symbol=symbol, curr_date=curr_date, look_back_days=look_back_days, trade_date=trade_date)
    t_after = us_sessions.utcnow()

    parsed = parse_snapshot(text)
    vendor_symbol = normalize_symbol(symbol) if symbol else ""
    acquired_at, how = acquisition_time(list(events), t_before, t_after)
    session_date = parsed.get("session_date")
    entry = find_entry(vendor_symbol, session_date) if session_date else None
    record = {
        "tool": TOOL,
        "version": VERSION,
        "capture_id": uuid.uuid4().hex,
        "status": parsed["status"],
        "requested_symbol": str(symbol or ""),
        "vendor_symbol": vendor_symbol,
        "trade_date": str(trade_date or ""),
        "served_date": parsed.get("served_date") or "",
        "session_date": session_date or "",
        "price": parsed.get("price", 0.0),
        "vendor": VENDOR,
        "basis": BASIS,
        "price_vendor_chains": _vendor_chains(),
        "list_version": active_list().version if entry else None,
        "issue_id": entry.issue_id if entry else None,
        "acquired_at": format_time(acquired_at) if acquired_at else None,
        "acquisition": how,
        "captured_at": format_time(t_after),
    }
    return text, record


_upstream = upstream_tools.get_verified_market_snapshot

observed_market_snapshot = StructuredTool.from_function(
    func=capture,
    name=_upstream.name,
    description=_upstream.description,
    args_schema=_upstream.args_schema,
    response_format="content_and_artifact",
)


def observation_update(messages, result) -> dict:
    """``{"price_observation": ...}`` on the analyst's last turn, else ``{}``."""
    if getattr(result, "tool_calls", None):
        return {}
    records = []
    for message in messages or []:
        if isinstance(message, ToolMessage) and message.name == TOOL:
            artifact = message.artifact
            records.append(artifact if isinstance(artifact, dict) else {"status": "unparseable"})
    return {"price_observation": select_observation(records)}
