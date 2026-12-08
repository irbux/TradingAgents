"""When the price rows that a load returned were fetched from the vendor.

A caller that must date the exact data it gets (the market analyst's observed
snapshot) listens around 1 call. ``load_ohlcv`` reports what served it:

- ``fresh_fetch``: this call downloaded the rows. The time taken just before
  the request is a lower bound for when the vendor produced them.
- ``cache``: this call read the cache file. The report carries the identity of
  the exact file generation that was read (device, inode, modification time in
  ns, size, from ``fstat`` of the open handle). Only a generation that this
  process wrote has a known fetch start. Any other generation (written by
  another process, replaced during the call, older than this process) is
  undated.

A file's modification time is never used as the fetch time. Nobody listening
means no change in behaviour.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime

from tradingagents.dataflows import us_sessions

_listener: ContextVar[list | None] = ContextVar("ohlcv_acquisition_listener", default=None)
_generations: OrderedDict[tuple, datetime] = OrderedDict()
_lock = threading.Lock()
_MAX_GENERATIONS = 4096


def _identity(stat: os.stat_result) -> tuple:
    return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)


def fetch_started() -> datetime:
    """The time just before a vendor request."""
    return us_sessions.utcnow()


def remember_written(path, started: datetime) -> None:
    """Record that the file generation now at ``path`` holds rows fetched from ``started``.

    Call it on the temporary file before it is moved into place: a rename keeps
    the device, inode, modification time and size.
    """
    identity = _identity(os.stat(path))
    with _lock:
        _generations[identity] = started
        _generations.move_to_end(identity)
        while len(_generations) > _MAX_GENERATIONS:
            _generations.popitem(last=False)


def _report(event: dict) -> None:
    events = _listener.get()
    if events is not None:
        events.append(event)


def report_fresh_fetch(started: datetime) -> None:
    _report({"kind": "fresh_fetch", "started_at": started})


def report_cache_read(stat: os.stat_result) -> None:
    with _lock:
        started = _generations.get(_identity(stat))
    _report({"kind": "cache", "started_at": started})


@contextmanager
def listen() -> Iterator[list]:
    """Collect the acquisition reports of the loads made inside the block."""
    events: list = []
    token = _listener.set(events)
    try:
        yield events
    finally:
        _listener.reset(token)
