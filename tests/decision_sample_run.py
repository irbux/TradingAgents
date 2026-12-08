"""Offline sample run: the real graph with a scripted fake LLM writes a decision file.

    python -m tests.decision_sample_run --out DIR [--scenario complete|missing-target|inconsistent-target|free-text]

Runs NVDA on 2026-01-09 with all 4 analysts through ``run_and_write`` and
writes ``DIR/decisions/NVDA_2026-01-09.json``. The last stdout line is the
file's absolute path. Every vendor, the price data and the model are scripted:
no network, no key, 0 USD. Sockets are refused for the whole run.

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
from pathlib import Path
from unittest import mock

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

TICKER = "NVDA"
TRADE_DATE = "2026-01-09"
REFERENCE_CLOSE = 100.5
SCENARIOS = ("complete", "missing-target", "inconsistent-target", "free-text")

ARGS = {"symbol": TICKER, "ticker": TICKER, "curr_date": TRADE_DATE, "start_date": "2026-01-02",
        "end_date": TRADE_DATE, "indicator": "rsi", "topic": "Fed rate cut", "freq": "quarterly"}

# Every free-text answer. The labelled lines serve the Portfolio Manager on the
# free-text path; the closing line serves the trader.
FREE_TEXT = (
    "Report.\n\n**Rating**: Overweight\n\n**Current Price**: 100.5\n\n**Price Target**: 120.0\n\n"
    "**Confidence**: 0.7\n\n**Horizon Days**: 90\n\nFINAL TRANSACTION PROPOSAL: **BUY**"
)


def _structured_answers(scenario: str) -> dict:
    from tradingagents.agents import schemas
    from tradingagents.decision.fields import DecisionFields

    decision = {"rating": schemas.PortfolioRating.OVERWEIGHT,
                "executive_summary": "Build the position over 2 weeks.",
                "investment_thesis": "Data-center demand supports a valuation of 120.",
                "current_price": REFERENCE_CLOSE, "price_target": 120.0, "confidence": 0.7,
                "horizon_days": 90, "time_horizon": "3 months"}
    if scenario == "missing-target":
        decision["price_target"] = None
    elif scenario == "inconsistent-target":
        decision["price_target"] = 90.0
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
    tools: tuple = ()
    calls: list = Field(default_factory=list)     # shared across bound copies

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"tools": tuple(tools)})

    def with_structured_output(self, schema, **kwargs):
        if not self.answers:
            raise NotImplementedError("scripted model: no structured output")
        return RunnableLambda(lambda _: self.calls.append(schema.__name__) or self.answers[schema])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append("text")
        if self.tools and not isinstance(messages[-1], ToolMessage):
            calls = [{"name": t.name, "id": f"call_{i}",
                      "args": {k: v for k, v in ARGS.items()
                               if k in t.tool_call_schema.model_json_schema()["properties"]}}
                     for i, t in enumerate(self.tools)]
            message = AIMessage(content="", tool_calls=calls)
        else:
            message = AIMessage(content=FREE_TEXT)
        return ChatResult(generations=[ChatGeneration(message=message)])


class _Client:
    def __init__(self, model):
        self.model = model

    def get_llm(self):
        return self.model


def _refuse(*args, **kwargs):
    raise OSError("decision_sample_run is offline: no network")


@contextlib.contextmanager
def offline(model: ScriptedModel):
    """Serve every vendor, price row and model call from this process."""
    from curl_cffi import requests as curl_requests

    from tradingagents.agents import context
    from tradingagents.agents.analysts import sentiment_analyst
    from tradingagents.dataflows import router
    from tradingagents.dataflows.vendors.yahoo import market as yahoo_market, snapshot
    from tradingagents.graph import trading_graph
    from tradingagents.memory import settlement

    prices = pd.DataFrame({
        "Date": pd.bdate_range(end=TRADE_DATE, periods=60),
        "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": REFERENCE_CLOSE, "Volume": 1_000_000,
    })
    with contextlib.ExitStack() as stack:
        enter = stack.enter_context
        enter(mock.patch.object(socket.socket, "connect", _refuse))
        enter(mock.patch.object(socket.socket, "connect_ex", _refuse))
        enter(mock.patch.object(socket, "getaddrinfo", _refuse))
        enter(mock.patch.object(curl_requests.Session, "request", _refuse))
        enter(mock.patch.object(curl_requests.AsyncSession, "request", _refuse))
        for method, vendors in router.VENDOR_METHODS.items():
            enter(mock.patch.dict(vendors, {v: (lambda *a, _m=method, **k: f"{_m} data") for v in vendors}))
        enter(mock.patch.object(snapshot, "load_ohlcv", lambda *a, **k: prices.copy()))
        enter(mock.patch.object(sentiment_analyst, "fetch_stocktwits_messages", lambda *a, **k: "no posts"))
        enter(mock.patch.object(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: "no posts"))
        enter(mock.patch.object(yahoo_market.yf, "Ticker",
                                lambda s: type("T", (), {"info": {"longName": "NVIDIA"}})()))
        enter(mock.patch.object(settlement, "get_closes", lambda *a, **k: pd.Series(dtype=float)))
        enter(mock.patch.object(trading_graph, "create_tier_client", lambda config, tier, **k: _Client(model)))
        context._identity.cache_clear()
        try:
            yield
        finally:
            context._identity.cache_clear()


def run(out: Path, scenario: str = "complete", model: ScriptedModel | None = None,
        **config_overrides) -> tuple[dict, dict, Path]:
    """Run the scenario; return ``(final_state, record, path)``.

    Tests can pass their own ``model`` and config overrides (for example
    ``checkpoint_enabled=True``).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose one of {SCENARIOS}")
    from tradingagents.decision.run import run_and_write
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    out = Path(out).resolve()
    if model is None:
        model = ScriptedModel(answers={} if scenario == "free-text" else _structured_answers(scenario))
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(llm_provider="openai", results_dir=str(out / "results"), data_cache_dir=str(out / "cache"),
                  memory_log_path=str(out / "memory" / "trading_memory.md"),
                  max_debate_rounds=1, max_risk_discuss_rounds=1, checkpoint_enabled=False)
    config.update(config_overrides)
    with offline(model):
        graph = TradingAgentsGraph(selected_analysts=("market", "social", "news", "fundamentals"),
                                   config=config)
        return run_and_write(graph, TICKER, TRADE_DATE, out / "decisions")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.decision_sample_run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="Output directory (default: a new temporary directory).")
    parser.add_argument("--scenario", choices=SCENARIOS, default="complete")
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="trada-decision-sample-"))
    _, record, path = run(out, args.scenario)
    print(f"scenario={args.scenario} action={record['action']} complete={record['complete']} "
          f"reasons={record.get('incomplete_reasons', [])}")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
