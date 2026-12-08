"""``python -m tradingagents.decision --ticker NVDA --date 2026-01-09 [--out DIR] [--analysts ...]``.

Runs the graph once with the configured models and writes the decision file.
Prints the run_id and, as the last line, the file's absolute path. A rejected\nrecord prints no path and exits with code 2.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Callable, Sequence
from typing import Any

ANALYSTS = ("market", "social", "news", "fundamentals")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m tradingagents.decision", description=__doc__)
    parser.add_argument("--ticker", required=True, help="Symbol, for example NVDA.")
    parser.add_argument("--date", required=True, help="Trade date, YYYY-MM-DD.")
    parser.add_argument("--out", default=None, help="Directory for the decision file "
                                                    "(default: <results_dir>/decisions).")
    parser.add_argument("--analysts", nargs="+", choices=ANALYSTS, default=list(ANALYSTS),
                        help="Analysts to run (default: all 4).")
    return parser.parse_args(argv)


def _default_graph(analysts: Sequence[str]) -> Any:
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    return TradingAgentsGraph(selected_analysts=tuple(analysts), config=copy.deepcopy(DEFAULT_CONFIG))


def main(argv: Sequence[str] | None = None, graph_factory: Callable[[Sequence[str]], Any] | None = None) -> int:
    import sys

    from tradingagents.decision.record import DecisionContractError
    from tradingagents.decision.run import run_and_write

    args = parse_args(argv)
    graph = (graph_factory or _default_graph)(args.analysts)
    try:
        _, record, path = run_and_write(graph, args.ticker, args.date, args.out)
    except DecisionContractError as exc:
        print(f"decision file not written: {exc}", file=sys.stderr)
        return 2
    print(f"action={record['action']} complete={record['complete']}")
    print(f"run_id={record['run_id']}")
    print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
