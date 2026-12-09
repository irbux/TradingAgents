"""Write a decision record as ``<TICKER>_<trade_date>.json``, atomically.

A complete record, and a record with a target, can be written only as a
``DecisionRecord`` that ``build_decision_record`` made. A plain dict is
accepted only with ``complete=false`` and no ``target_price``.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import tempfile
from pathlib import Path

from tradingagents.dataflows.price_observation import parse_day
from tradingagents.decision.record import (
    TICKER_PATTERN,
    DecisionContractError,
    DecisionRecord,
    check_producer_rules,
    validate_record,
)


def _accepted(record) -> dict:
    """A detached copy of the record to publish, checked after it is taken."""
    if type(record) is DecisionRecord:
        # The concrete builder-made type only; DecisionRecord.as_dict, not an override.
        return DecisionRecord.as_dict(record)
    if type(record) is dict:
        try:
            data = copy.deepcopy(record)
        except Exception as exc:  # noqa: BLE001 - a record that cannot be copied is not published
            raise DecisionContractError(f"the record cannot be copied: {type(exc).__name__}") from exc
        if data.get("complete") is not False or "target_price" in data:
            raise DecisionContractError(
                "a plain dict can be written only with complete=false and no target_price; "
                "use build_decision_record")
        return data
    raise DecisionContractError("write a DecisionRecord or an incomplete record without a target")


def decision_file_name(data: dict) -> str:
    """``<TICKER>_<trade_date>.json`` from the 2 checked values only."""
    trade_date = data.get("trade_date")
    day = parse_day(trade_date)
    if day is None:
        raise DecisionContractError("trade_date must be a canonical YYYY-MM-DD calendar date")
    ticker = data.get("ticker")
    if not isinstance(ticker, str) or not TICKER_PATTERN.match(ticker):
        raise DecisionContractError("ticker does not match the decision contract pattern")
    return f"{ticker}_{day.isoformat()}.json"


def write_decision_file(record, directory) -> Path:
    """Check the record, then write it; return the file's path.

    Every check runs before the directory is made and before a temporary file
    is opened, so a rejected record creates nothing and leaves an earlier
    file byte for byte as it was.
    """
    data = _accepted(record)
    validate_record(data)
    check_producer_rules(data)
    name = decision_file_name(data)
    text = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    return path
