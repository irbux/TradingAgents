"""Run the graph for one symbol and date and write its decision file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tradingagents.decision.record import DecisionRecord, build_decision_record
from tradingagents.decision.writer import write_decision_file


def default_decisions_dir(graph: Any) -> Path:
    """``<results_dir>/decisions``."""
    return Path(graph.config["results_dir"]) / "decisions"


def run_and_write(
    graph: Any,
    ticker: str,
    trade_date: str,
    out_dir=None,
    *,
    asset_type: str = "stock",
    portfolio=None,
    run_id: str | None = None,
    risk_profile: str | None = None,
) -> tuple[dict, DecisionRecord, Path]:
    """Propagate, build the record and write it; return ``(final_state, record, path)``.

    A rejected record raises ``DecisionContractError``. An older file with the
    same name is never the result of this run: match the ``run_id``.
    """
    final_state, _ = graph.propagate(ticker, trade_date, asset_type=asset_type, portfolio=portfolio)
    # The run's settings, its analyst selection included, travel with the state,
    # so a rebuild from this state cannot drop a report the run required.
    final_state["run_settings"] = graph.run_settings()
    record = build_decision_record(final_state, run_id=run_id, risk_profile=risk_profile)
    path = write_decision_file(record, out_dir if out_dir is not None else default_decisions_dir(graph))
    return final_state, record, path
