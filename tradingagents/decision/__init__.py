"""Decision records with a numeric target, confidence and horizon.

Ported from BichengWang/TradingAgents#79 and adapted to v0.7.1. A decision
that cannot fill or check a required field is written with
``complete=false``; the run does not fail.

``complete=true`` is not an official-price check: every record has
``official_close_checked=false``. See ``tradingagents.decision.record``.
"""

# Load the agents package first: its Portfolio Manager imports this package, so
# importing this package first would otherwise meet a half-initialized module.
import tradingagents.agents  # noqa: F401, I001
from tradingagents.decision.fields import DecisionFields
from tradingagents.decision.record import (
    DecisionContractError,
    DecisionRecord,
    build_decision_record,
    validate_record,
)
from tradingagents.decision.run import run_and_write
from tradingagents.decision.writer import write_decision_file

__all__ = [
    "DecisionContractError",
    "DecisionFields",
    "DecisionRecord",
    "build_decision_record",
    "run_and_write",
    "validate_record",
    "write_decision_file",
]
