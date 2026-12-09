"""When the price rows that a load returned were fetched from the vendor.

A caller that must date the exact data it gets (the market analyst's observed
snapshot) listens around 1 call. ``load_ohlcv`` reports what served it:

- ``fresh_fetch``: this call downloaded the rows. The time taken just before
  the request is a lower bound for when the vendor produced them.
- ``cache``: this call read the cache file. The report carries the identity of
  the exact file generation that was read (device, inode, modification time in
  ns, size, from ``fstat`` of the open handle) and the SHA-256 of the bytes
  read. Only bytes that a fetch of this process wrote, read from a handle
  whose generation did not change during the read, have a known fetch start.
  Any other read (written by another process, changed in place or replaced
  during the call, older than this process) is undated.

A file's modification time is never used as the fetch time. Nobody listening
means no change in behaviour.
"""

from __future__ import annotations

import hashlib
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


def _marker(stat: os.stat_result) -> tuple:
    """The identity plus the change time: an in-place write changes it."""
    return (*_identity(stat), stat.st_ctime_ns)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_started() -> datetime:
    """The time just before a vendor request."""
    return us_sessions.utcnow()


def remember_written(path, started: datetime) -> None:
    """Record that the file generation now at ``path`` holds rows fetched from ``started``.

    Call it on the temporary file before it is moved into place: a rename keeps
    the device, inode, modification time and size. The key also holds the
    SHA-256 of the bytes written, so only those exact bytes are dated.
    """
    with open(path, "rb") as handle:
        stat = os.fstat(handle.fileno())
        key = (*_identity(stat), digest(handle.read()))
    with _lock:
        _generations[key] = started
        _generations.move_to_end(key)
        while len(_generations) > _MAX_GENERATIONS:
            _generations.popitem(last=False)


def _report(event: dict) -> None:
    events = _listener.get()
    if events is not None:
        events.append(event)


def report_fresh_fetch(started: datetime) -> None:
    _report({"kind": "fresh_fetch", "started_at": started})


def read_cache(handle, path) -> tuple[bytes, os.stat_result, bool]:
    """Read an open cache file whole: ``(data, stat, stable)``.

    ``stable`` is False when the handle's generation changed during the read
    (size, modification time or change time differ before and after it, or
    fewer bytes came back), or when ``path`` no longer exists after the read.
    A file renamed over ``path`` after the read does not change what was read.
    """
    before = os.fstat(handle.fileno())
    data = handle.read()
    after = os.fstat(handle.fileno())
    stable = _marker(before) == _marker(after) and len(data) == before.st_size
    try:
        os.stat(path)
    except FileNotFoundError:
        stable = False
    return data, before, stable


def report_cache_read(stat: os.stat_result, data: bytes, stable: bool) -> None:
    """Report a cache hit. Only an unchanged read of bytes this process wrote is dated."""
    started = None
    if stable:
        with _lock:
            started = _generations.get((*_identity(stat), digest(data)))
    _report({"kind": "cache", "started_at": started, "changed": not stable})


@contextmanager
def listen() -> Iterator[list]:
    """Collect the acquisition reports of the loads made inside the block."""
    events: list = []
    token = _listener.set(events)
    try:
        yield events
    finally:
        _listener.reset(token)
