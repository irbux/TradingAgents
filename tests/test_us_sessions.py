"""XNYS session helpers (trada-0002, test T23)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from tradingagents.dataflows import us_sessions as u


@pytest.mark.unit
@pytest.mark.parametrize("moment, expected", [
    (datetime(2026, 12, 12, 15, 0, tzinfo=UTC), date(2026, 12, 11)),     # Saturday
    (datetime(2026, 11, 26, 18, 0, tzinfo=UTC), date(2026, 11, 25)),     # Thanksgiving holiday
    (datetime(2026, 11, 27, 18, 29, tzinfo=UTC), date(2026, 11, 25)),    # early close 18:00Z, floor 18:30Z
    (datetime(2026, 11, 27, 18, 31, tzinfo=UTC), date(2026, 11, 27)),
    (datetime(2026, 12, 8, 21, 29, 59, tzinfo=UTC), date(2026, 12, 7)),
    (datetime(2026, 12, 8, 21, 30, tzinfo=UTC), date(2026, 12, 8)),      # the floor is inclusive
])
def test_last_completed_session(moment, expected):
    assert u.last_completed_session(moment) == expected


@pytest.mark.unit
def test_session_close_and_early_close():
    assert u.session_close("2026-12-08") == datetime(2026, 12, 8, 21, 0, tzinfo=UTC)
    assert u.session_close("2026-11-27") == datetime(2026, 11, 27, 18, 0, tzinfo=UTC)
    assert u.session_close("2026-11-26") is None
    assert u.is_session("2026-11-26") is False


@pytest.mark.unit
@pytest.mark.parametrize("day, n, expected", [
    ("2026-11-25", 10, date(2026, 12, 10)),      # across Thanksgiving
    ("2026-11-29", 1, date(2026, 11, 30)),       # from a Sunday
    ("2026-11-25", 1, date(2026, 11, 27)),
])
def test_nth_session_after(day, n, expected):
    assert u.nth_session_after(day, n) == expected


@pytest.mark.unit
@pytest.mark.parametrize("day, n", [("2100-01-04", 1), ("2035-12-30", 5), ("2026-12-08", 0), ("x", 1)])
def test_no_answer_past_the_calendar_or_for_bad_input(day, n):
    assert u.nth_session_after(day, n) is None


@pytest.mark.unit
def test_dates_outside_the_calendar_give_none():
    assert u.session_close("2100-01-04") is None
    assert u.last_completed_session(datetime(2100, 1, 5, tzinfo=UTC)) is None
    assert u.last_completed_session(datetime(2026, 12, 8)) is None    # naive time


@pytest.mark.unit
def test_end_of_day_new_york():
    assert u.end_of_day_new_york("2026-12-08") == datetime(2026, 12, 9, 4, 59, 59, tzinfo=UTC)
    assert u.end_of_day_new_york("2026-07-01") == datetime(2026, 7, 2, 3, 59, 59, tzinfo=UTC)
