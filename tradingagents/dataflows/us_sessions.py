"""Regular XNYS sessions: closes, the last completed session, session counts.

The only module that imports ``exchange_calendars``. Every function returns
``None`` when the calendar cannot answer (a date outside its range, a broken
install); callers read ``None`` as "the calendar did not answer".

``utcnow`` is the one clock of the decision path. Tests and the offline sample
replace it with a fixed clock.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
# Data fetched earlier than this after a close can be a provisional bar.
CLOSE_FLOOR = timedelta(minutes=30)
CALENDAR_START = "2015-01-01"
CALENDAR_END = "2035-12-31"


def utcnow() -> datetime:
    """The current time, timezone-aware UTC."""
    return datetime.now(UTC)


@lru_cache(maxsize=1)
def _calendar():
    import exchange_calendars

    return exchange_calendars.get_calendar("XNYS", start=CALENDAR_START, end=CALENDAR_END)


def _day(value) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def _in_range(day: date) -> bool:
    return date.fromisoformat(CALENDAR_START) <= day <= date.fromisoformat(CALENDAR_END)


def is_session(day) -> bool | None:
    """Whether ``day`` is a regular XNYS session; ``None`` when the calendar cannot answer."""
    day = _day(day)
    if day is None or not _in_range(day):
        return None
    try:
        return bool(_calendar().is_session(day.isoformat()))
    except Exception as exc:  # noqa: BLE001 - no answer is a reported state
        logger.info("calendar: is_session(%s) failed (%s)", day, type(exc).__name__)
        return None


def session_close(day) -> datetime | None:
    """The close of session ``day`` in UTC (early closes included), else ``None``."""
    if not is_session(day):
        return None
    try:
        return _calendar().session_close(_day(day).isoformat()).to_pydatetime().astimezone(UTC)
    except Exception as exc:  # noqa: BLE001
        logger.info("calendar: session_close(%s) failed (%s)", day, type(exc).__name__)
        return None


def _sessions_between(first: date, last: date) -> list[date] | None:
    try:
        sessions = _calendar().sessions_in_range(first.isoformat(), last.isoformat())
    except Exception as exc:  # noqa: BLE001
        logger.info("calendar: sessions %s..%s failed (%s)", first, last, type(exc).__name__)
        return None
    return [s.date() for s in sessions]


def next_session(day) -> date | None:
    """The first session strictly after ``day`` (a session or not)."""
    return nth_session_after(day, 1)


# More sessions than the calendar holds: bounded before any date arithmetic.
MAX_SESSION_COUNT = 10_000


def nth_session_after(day, n: int) -> date | None:
    """The ``n``-th session strictly after ``day``; ``None`` past the calendar's end."""
    day = _day(day)
    if day is None or isinstance(n, bool) or not isinstance(n, int) or n < 1 or n > MAX_SESSION_COUNT:
        return None
    last = date.fromisoformat(CALENDAR_END)
    if not _in_range(day) or day >= last:          # checked before any date arithmetic
        return None
    end = min(day + timedelta(days=7 * n + 14), last)
    sessions = _sessions_between(day + timedelta(days=1), end)
    if sessions is None or len(sessions) < n:
        return None
    return sessions[n - 1]


def previous_or_same_session(day) -> date | None:
    """``day`` if it is a session, else the last session before it."""
    day = _day(day)
    if day is None or not _in_range(day):
        return None
    start = max(day - timedelta(days=14), date.fromisoformat(CALENDAR_START))
    sessions = _sessions_between(start, day)
    return sessions[-1] if sessions else None


def last_completed_session(moment: datetime) -> date | None:
    """The last session ``S`` with ``session_close(S) + 30 minutes <= moment``."""
    if not isinstance(moment, datetime) or moment.tzinfo is None:
        return None
    candidate = previous_or_same_session(moment.astimezone(NEW_YORK).date())
    for _ in range(3):
        if candidate is None:
            return None
        close = session_close(candidate)
        if close is None:
            return None
        if close + CLOSE_FLOOR <= moment:
            return candidate
        candidate = previous_or_same_session(candidate - timedelta(days=1))
    return None


def end_of_day_new_york(day) -> datetime | None:
    """23:59:59 America/New_York on ``day``, in UTC."""
    day = _day(day)
    if day is None:
        return None
    return datetime.combine(day, time(23, 59, 59), tzinfo=NEW_YORK).astimezone(UTC)


def new_york_date(moment: datetime) -> date:
    return moment.astimezone(NEW_YORK).date()
