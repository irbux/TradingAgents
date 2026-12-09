"""Offline sample run: the real graph with a scripted fake LLM writes a decision file.

    python -m tests.decision_sample_run --out DIR [--scenario NAME]

Runs SPY on 2026-12-08 (or the scenario's ticker) with all 4 analysts through
``run_and_write`` and writes ``DIR/decisions/<TICKER>_2026-12-08.json``. It
prints the ``run_id`` and, as the last line, the file's absolute path.

The clock is fixed: it starts at the scenario's time and moves 1 second for
each read. Price rows come from a scripted Yahoo download through the real
``load_ohlcv``, so the snapshot tool fetches, caches and dates them as in a
real run. Every other vendor and the model are scripted. Sockets are refused
for the whole run: no network, no key, 0 USD.

Not collected by pytest (the file name does not start with ``test_``);
``tests/test_decision_sample_run.py`` runs it.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import socket
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

TICKER = "SPY"
TRADE_DATE = "2026-12-08"
CLOSE = 100.5
CLOCK_START = datetime(2026, 12, 8, 22, 0, 0, tzinfo=UTC)   # 17:00 New York, after close + 30 minutes
SNAPSHOT = "get_verified_market_snapshot"

ARGS = {"symbol": TICKER, "ticker": TICKER, "curr_date": TRADE_DATE, "start_date": "2026-11-02",
        "end_date": TRADE_DATE, "indicator": "rsi", "topic": "Fed rate cut", "freq": "quarterly"}

NARRATIVE = (
    "The market report shows steady demand, firm breadth and a constructive trend, while valuation "
    "stays reasonable against peers and the risk debate favours a gradual entry over the next quarter."
)


def block(target="120.0", confidence="0.7", horizon="90", time_horizon="3 months", current="100.5") -> str:
    return (f"### Decision Fields\nPrice Target: {target}\nConfidence: {confidence}\nHorizon Days: {horizon}\n"
            f"Time Horizon: {time_horizon}\nCurrent Price: {current}")


# Every free-text answer: narrative, the labelled rating, the trader's closing
# line, then the manager's field block.
FREE_TEXT = f"{NARRATIVE}\n\n**Rating**: Overweight\n\nFINAL TRANSACTION PROPOSAL: **BUY**\n\n{block()}"


@dataclass
class Scenario:
    ticker: str = TICKER
    rating: str = "Overweight"
    decision: dict = field(default_factory=dict)       # DecisionFields overrides
    structured: bool = True
    snapshot: bool = True                               # the market analyst calls the snapshot tool
    clock_start: datetime = CLOCK_START
    config: dict = field(default_factory=dict)


SCENARIOS = {
    "complete": Scenario(),
    "missing-target": Scenario(decision={"price_target": None}),
    "inconsistent-target": Scenario(decision={"price_target": 90.0}),
    "complete-buy": Scenario(rating="Buy"),
    "complete-sell": Scenario(rating="Underweight", decision={"price_target": 95.0}),
    "free-text": Scenario(structured=False),
    "no-observation": Scenario(snapshot=False, decision={"current_price": 90.0, "price_target": 100.0}),
    "provisional": Scenario(clock_start=datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)),
    "historical": Scenario(clock_start=datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)),
    "fallback-vendor": Scenario(config={"data_vendors": {"core_stock_apis": "yfinance,alpha_vantage"}}),
    "unsupported": Scenario(ticker="NVDA"),
    "unsupported-hold": Scenario(ticker="NVDA", rating="Hold"),
    "alias": Scenario(ticker="WTI"),
}


def structured_answers(scenario: Scenario) -> dict:
    from tradingagents.agents import schemas
    from tradingagents.decision.fields import DecisionFields

    decision = {"rating": scenario.rating,
                "executive_summary": "Build the position over 2 weeks with a standard allocation.",
                "investment_thesis": "Steady demand and reasonable valuation support a target of 120.",
                "current_price": CLOSE, "price_target": 120.0, "confidence": 0.7,
                "horizon_days": 90, "time_horizon": "3 months"}
    if scenario.rating == "Hold":
        decision.update(price_target=None)
    decision.update(scenario.decision)
    return {
        schemas.ResearchPlan: schemas.ResearchPlan(
            recommendation=schemas.PortfolioRating.OVERWEIGHT, rationale="r", strategic_actions="a"),
        schemas.TraderProposal: schemas.TraderProposal(action=schemas.TraderAction.BUY, reasoning="r"),
        schemas.SentimentReport: schemas.SentimentReport(
            overall_band=schemas.SentimentBand.NEUTRAL, overall_score=5.0, confidence="low", narrative="n"),
        DecisionFields: DecisionFields(**decision),
    }


class ScriptedModel(BaseChatModel):
    """Calls every bound tool once, then answers with FREE_TEXT; structured answers come from a table."""

    answers: dict = Field(default_factory=dict)   # schema -> instance; empty: no structured output
    snapshot: bool = True
    tools: tuple = ()
    calls: list = Field(default_factory=list)     # shared across bound copies
    # Test hooks. ``kind`` is the schema name of a structured call, ``analyst``
    # for a tool-bound call and ``text`` otherwise. ``fail_when(kind, messages)``
    # raises once when it returns True;
    # ``on_call(kind, messages)`` runs before each answer; a tool-bound model
    # whose tools include a name in ``empty_for`` writes an empty report; one
    # whose tools include a key of ``report_for`` writes that report;
    # ``text_for(messages)`` can give the answer of a call without tools.
    fail_when: Any = None
    on_call: Any = None
    empty_for: tuple = ()
    report_for: dict = Field(default_factory=dict)
    text_for: Any = None
    failed: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"tools": tuple(tools)})

    def _count(self, kind, messages) -> None:
        self.calls.append(kind)
        if self.fail_when is not None and not self.failed and self.fail_when(kind, messages):
            self.failed.append(len(self.calls))
            raise RuntimeError("provider unavailable")
        if self.on_call is not None:
            self.on_call(kind, messages)

    def with_structured_output(self, schema, **kwargs):
        if not self.answers:
            raise NotImplementedError("scripted model: no structured output")
        return RunnableLambda(lambda prompt: self._count(schema.__name__, prompt) or self.answers[schema])

    def tool_calls_for(self, messages) -> list:
        tools = [t for t in self.tools if self.snapshot or t.name != SNAPSHOT]
        return [{"name": t.name, "id": f"call_{i}",
                 "args": {k: v for k, v in ARGS.items()
                          if k in t.tool_call_schema.model_json_schema()["properties"]}}
                for i, t in enumerate(tools)]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self._count("analyst" if self.tools else "text", messages)
        calls = self.tool_calls_for(messages) if self.tools and not isinstance(messages[-1], ToolMessage) else []
        empty = any(t.name in self.empty_for for t in self.tools)
        report = next((self.report_for[t.name] for t in self.tools if t.name in self.report_for), FREE_TEXT)
        if not self.tools and self.text_for is not None:
            report = self.text_for(messages) or report
        message = AIMessage(content="", tool_calls=calls) if calls else AIMessage(content="" if empty else report)
        return ChatResult(generations=[ChatGeneration(message=message)])


class _Client:
    def __init__(self, model):
        self.model = model

    def get_llm(self):
        return self.model


class Clock:
    """A fixed clock that moves 1 second for each read."""

    def __init__(self, start: datetime):
        self.next = start
        self.lock = threading.Lock()

    def __call__(self) -> datetime:
        with self.lock:
            now, self.next = self.next, self.next + timedelta(seconds=1)
            return now


def price_rows(close: float = CLOSE, end: str = TRADE_DATE) -> pd.DataFrame:
    """What the scripted Yahoo download returns: 60 sessions ending on ``end``."""
    index = pd.DatetimeIndex(pd.bdate_range(end=end, periods=60), name="Date")
    return pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": close, "Volume": 1_000_000},
                        index=index)


class ScriptedYahoo:
    """Stands in for ``yfinance.Ticker``: a company name and a price history."""

    downloads: list = []
    rows = staticmethod(price_rows)

    def __init__(self, symbol):
        self.symbol = symbol
        self.info = {"longName": f"{symbol} scripted"}

    def history(self, **kwargs):
        ScriptedYahoo.downloads.append(self.symbol)
        return type(self).rows()


def _refuse(*args, **kwargs):
    raise OSError("decision_sample_run is offline: no network")


@contextlib.contextmanager
def offline(model, clock_start: datetime = CLOCK_START, yahoo=ScriptedYahoo):
    """Serve every vendor, price row, model call and clock read from this process."""
    from curl_cffi import requests as curl_requests

    from tradingagents.agents import context
    from tradingagents.agents.analysts import sentiment_analyst
    from tradingagents.dataflows import router, us_sessions
    from tradingagents.dataflows.vendors.yahoo import ohlcv
    from tradingagents.graph import trading_graph
    from tradingagents.memory import settlement

    with contextlib.ExitStack() as stack:
        enter = stack.enter_context
        enter(mock.patch.object(socket.socket, "connect", _refuse))
        enter(mock.patch.object(socket.socket, "connect_ex", _refuse))
        enter(mock.patch.object(socket, "getaddrinfo", _refuse))
        enter(mock.patch.object(curl_requests.Session, "request", _refuse))
        enter(mock.patch.object(curl_requests.AsyncSession, "request", _refuse))
        for method, vendors in router.VENDOR_METHODS.items():
            enter(mock.patch.dict(vendors, {v: (lambda *a, _m=method, **k: f"{_m} data") for v in vendors}))
        enter(mock.patch.object(ohlcv.yf, "Ticker", yahoo))
        enter(mock.patch.object(sentiment_analyst, "fetch_stocktwits_messages", lambda *a, **k: "no posts"))
        enter(mock.patch.object(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: "no posts"))
        enter(mock.patch.object(settlement, "get_closes", lambda *a, **k: pd.Series(dtype=float)))
        enter(mock.patch.object(trading_graph, "create_tier_client", lambda config, tier, **k: _Client(model)))
        enter(mock.patch.object(us_sessions, "utcnow", Clock(clock_start)))
        context._identity.cache_clear()
        try:
            yield
        finally:
            context._identity.cache_clear()


ALL_ANALYSTS = ("market", "social", "news", "fundamentals")


def make_graph(out: Path, analysts=ALL_ANALYSTS, **config_overrides):
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(llm_provider="openai", results_dir=str(out / "results"), data_cache_dir=str(out / "cache"),
                  memory_log_path=str(out / "memory" / "trading_memory.md"),
                  max_debate_rounds=1, max_risk_discuss_rounds=1, checkpoint_enabled=False)
    for key, value in config_overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    return TradingAgentsGraph(selected_analysts=tuple(analysts), config=config)


def model_for(scenario: Scenario) -> ScriptedModel:
    return ScriptedModel(answers=structured_answers(scenario) if scenario.structured else {},
                         snapshot=scenario.snapshot)


def run(out: Path, scenario: str = "complete", model: ScriptedModel | None = None, *, analysts=ALL_ANALYSTS,
        yahoo=ScriptedYahoo, clock_start: datetime | None = None, **config_overrides):
    """Run the scenario; return ``(final_state, record, path)``.

    Tests can pass their own ``model``, analysts, Yahoo double, clock start and
    config overrides (for example ``checkpoint_enabled=True``).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose one of {tuple(SCENARIOS)}")
    from tradingagents.decision.run import run_and_write

    spec = SCENARIOS[scenario]
    out = Path(out).resolve()
    model = model or model_for(spec)
    with offline(model, clock_start or spec.clock_start, yahoo):
        graph = make_graph(out, analysts, **{**spec.config, **config_overrides})
        return run_and_write(graph, spec.ticker, TRADE_DATE, out / "decisions")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.decision_sample_run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="Output directory (default: a new temporary directory).")
    parser.add_argument("--scenario", choices=tuple(SCENARIOS), default="complete")
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="trada-decision-sample-"))
    _, record, path = run(out, args.scenario)
    print(f"scenario={args.scenario} action={record['action']} complete={record['complete']} "
          f"reasons={record.get('incomplete_reasons', [])}")
    print(f"run_id={record['run_id']}")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
