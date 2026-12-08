"""Write a decision record as ``<TICKER>_<trade_date>.json``, atomically."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path

from tradingagents.decision.record import DecisionContractError, validate_record


def decision_file_name(record: dict) -> str:
    """``<TICKER>_<trade_date>.json``: one file for each symbol and date."""
    day = record.get("trade_date") or str(record.get("as_of", ""))[:10]
    if not day:
        raise DecisionContractError("a decision record needs a trade_date or an as_of to name its file")
    return f"{record['ticker']}_{day}.json"


def write_decision_file(record: dict, directory) -> Path:
    """Validate the record, then write it; return the file's path.

    An invalid record raises ``DecisionContractError`` and writes nothing. The
    file is written to a temporary file in the same directory and moved into
    place, so a reader never sees a partial file. A second write for the same
    symbol and date replaces the file.
    """
    validate_record(record)
    name = decision_file_name(record)
    text = json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + "\n"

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
