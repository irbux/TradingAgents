"""Valid decision states and observations for unit tests (SPY, 2026-12-08, after the close)."""

from __future__ import annotations

import copy
from datetime import UTC, datetime

from tradingagents.dataflows.price_observation import BASIS, TOOL, VENDOR, VERSION
from tradingagents.dataflows.supported_securities import LIST_VERSION
from tradingagents.decision.fields import DecisionFields, fields_from_decision, render_decision

TICKER = "SPY"
TRADE_DATE = "2026-12-08"
CLOSE = 100.5
SPY_FIGI = "BBG000BDTF76"
ACQUIRED = "2026-12-08T22:00:01Z"
CAPTURED = "2026-12-08T22:00:02Z"
DECIDED = "2026-12-08T22:00:03Z"
NOW = datetime(2026, 12, 8, 22, 0, 10, tzinfo=UTC)
CAPTURE_ID = "0e2c56d8d18c4fe4996f8fd138ffe21d"   # a uuid4 hex
OTHER_CAPTURE_ID = "5f1b0c3e9a2d4b7c8e6f0a1b2c3d4e5f"

NARRATIVE = ("The market report shows steady demand, firm breadth and a constructive trend, while valuation "
             "stays reasonable against peers and the risk debate favours a gradual entry next quarter.")
RESEARCH_PLAN = "**Recommendation**: Overweight\n\n**Rationale**: Bulls carried it.\n\n**Strategic Actions**: Scale in."
TRADER_PLAN = ("**Action**: Buy\n\n**Reasoning**: Momentum and valuation agree.\n\n**Entry Price**: not provided"
               "\n\nFINAL TRANSACTION PROPOSAL: **BUY**")


def observation(**changes) -> dict:
    obs = {
        "tool": TOOL, "version": VERSION, "capture_id": CAPTURE_ID, "status": "ok",
        "requested_symbol": TICKER, "vendor_symbol": TICKER, "trade_date": TRADE_DATE,
        "served_date": TRADE_DATE, "session_date": TRADE_DATE, "price": CLOSE, "vendor": VENDOR,
        "basis": BASIS, "price_vendor_chains": {"get_stock_data": "yfinance", "get_indicators": "yfinance"},
        "list_version": LIST_VERSION, "issue_id": SPY_FIGI, "acquired_at": ACQUIRED,
        "acquisition": "fresh_fetch", "captured_at": CAPTURED, "calls": 1,
    }
    obs.update(changes)
    return obs


def decision(rating="Overweight", **changes) -> DecisionFields:
    values = {"rating": rating, "executive_summary": "Build the position over 2 weeks.",
              "investment_thesis": "Steady demand and fair valuation support 120.",
              "price_target": 120.0, "confidence": 0.7, "horizon_days": 90, "time_horizon": "3 months",
              "current_price": CLOSE}
    if rating == "Hold":
        values["price_target"] = None
    values.update(changes)
    return DecisionFields(**values)


def state(rating="Overweight", *, ticker=TICKER, obs=None, decided=DECIDED, cutoff=None, capture_id=None,
          fields=None, text=None, **extra) -> dict:
    """A final state that builds a complete buy (Overweight) unless changed."""
    made = decision(rating, **(fields or {}))
    obs = observation() if obs is None else obs
    decision_fields = {
        **fields_from_decision(made), "source": "structured", "retried": False, "correction_error": None,
        "correction_error_type": None, "decided_at": decided, "evidence_cutoff": cutoff or decided,
        "observation_capture_id": capture_id if capture_id is not None else (
            obs.get("capture_id") if isinstance(obs, dict) else None),
        "observation_violations": [],
    }
    final = {
        "company_of_interest": ticker, "trade_date": TRADE_DATE, "asset_type": "stock",
        "market_report": NARRATIVE, "sentiment_report": "**Overall Sentiment:** **Neutral**\n**Confidence:** Low\n\nn",
        "news_report": NARRATIVE, "fundamentals_report": NARRATIVE, "investment_plan": RESEARCH_PLAN,
        "trader_investment_plan": TRADER_PLAN, "final_trade_decision": render_decision(made) if text is None else text,
        "final_rating": rating, "decision_fields": decision_fields, "price_observation": obs,
        "run_settings": {"analysts": ["market", "social", "news", "fundamentals"]},
    }
    final.update(extra)
    return copy.deepcopy(final)
