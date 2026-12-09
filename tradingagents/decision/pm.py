"""The Portfolio Manager's decision step: 1 call, at most 1 correction, no network.

Only the typed structured answer can give a complete buy or sell. The
free-text fallback is kept for the report and a Hold, and gets no correction.

``decide`` reads the decision and its fields, checks a buy or sell against the
market analyst's own price observation (``check_observation``), and makes 1
corrective call only when a new answer can make the decision complete. It
never asks a vendor for a price and never repairs the decision.

The correction wording keeps the rules of BichengWang/TradingAgents#79.
"""

from __future__ import annotations

import logging
from typing import Any

from tradingagents.agents.rating import RATING_REVIEW, RATINGS_5_TIER
from tradingagents.agents.structured import invoke_structured
from tradingagents.dataflows import us_sessions
from tradingagents.dataflows.price_observation import (
    check_observation,
    evidence_cutoff,
    format_time,
)
from tradingagents.dataflows.supported_securities import instrument_status
from tradingagents.decision.fields import (
    BLOCK_HEADING,
    fields_from_decision,
    fields_from_text,
    manager_rating,
    render_decision,
    resolve_horizon,
)
from tradingagents.decision.record import action_for, target_is_consistent

logger = logging.getLogger(__name__)

AGENT_NAME = "Portfolio Manager"
MAX_CALLS = 2
_NUMERIC = ("target_price", "confidence", "horizon_days")

OUTPUT_LINES = (
    "- **Current Price**: the latest close that the technical market report states, or not provided\n"
    "- **Price Target**: one number in US dollars, digits only, for example 123.45; no range and no "
    "alternatives; write not provided if the evidence does not support a target. Never substitute a "
    "current price, entry, or stop just to fill this field. A Buy or Overweight target lies above the "
    "latest close; an Underweight or Sell target lies below it.\n"
    "- **Confidence**: one number from 0 to 1 (below 0.4 weak or thin evidence, 0.4 to 0.7 mixed, "
    "above 0.7 strong and consistent)\n"
    "- **Horizon Days**: one whole number of calendar days, counted from the analysis date\n"
    "\n"
    f"End your answer with the line `{BLOCK_HEADING}` and these 5 lines, and write nothing after them:\n"
    "Price Target: <number or not provided>\n"
    "Confidence: <number from 0 to 1>\n"
    "Horizon Days: <whole number of calendar days>\n"
    "Time Horizon: <the holding period in words>\n"
    "Current Price: <number or not provided>\n"
    "Keep these labels and their numbers in English, exactly as written."
)

_DEFECT_TEXT = {
    "missing_target_price": "no valid Price Target (one number in US dollars)",
    "missing_confidence": "no valid Confidence (one number from 0 to 1)",
    "missing_horizon_days": "no valid Horizon Days (one whole number of calendar days)",
    "target_inconsistent_with_action": "a Price Target on the wrong side of the latest observed close "
                                       "for the rating",
}


def context_lines(state: dict) -> str:
    """The market and fundamentals report lines for the prompt's context list."""
    market_report = state.get("market_report") or "No technical market report supplied."
    fundamentals_report = state.get("fundamentals_report") or "No fundamentals report supplied."
    return (
        f"- Technical Market Report (source for the latest verified close):\n{market_report}\n"
        f"- Fundamentals Report (source for valuation evidence):\n{fundamentals_report}\n"
    )


def correction_prompt(prompt: str, defects: list[str], observation: dict | None) -> str:
    """The prompt for the 1 corrective call: names each defect and the observed close."""
    named = "; ".join(_DEFECT_TEXT.get(d, d) for d in defects)
    close = (f" The latest observed close is {observation['price']} for the session of "
             f"{observation['session_date']}." if observation else "")
    return (
        f"{prompt}\n\nCorrection required: the previous attempt had {named}.{close} "
        "Return the full decision. Give Price Target as one number in US dollars, Confidence as one "
        "number from 0 to 1, and Horizon Days as one whole number of calendar days, and explain the "
        "source or calculation of the target in the Investment Thesis. A Buy or Overweight target "
        "lies above the latest close; an Underweight or Sell target lies below it. Use only the "
        "supplied analyst evidence. Do not invent a target or copy the current, entry, or stop "
        "price to satisfy validation. If no target is supported, say so explicitly; the decision "
        f"will then remain incomplete. End the answer with the `{BLOCK_HEADING}` block and write "
        "nothing after it."
    )


def _text_answer(text: Any) -> tuple[str, str, dict]:
    """A free-text answer has no typed rating: its rating is ``REVIEW`` (owner decision
    2026-12-08). The rating the text states is kept as ``text_rating``, a diagnostic only."""
    text = text if isinstance(text, str) else ""
    return text, RATING_REVIEW, {**fields_from_text(text), "text_rating": manager_rating(text)}


def _structured_answer(decision: Any) -> tuple[str, str, dict]:
    return render_decision(decision), decision.rating.value, fields_from_decision(decision)


def _defects(action: str, fields: dict, observation: dict | None) -> list[str]:
    if action not in ("buy", "sell"):
        return []
    defects = [f"missing_{name}" for name in _NUMERIC if fields.get(name) is None]
    target = fields.get("target_price")
    if observation is not None and target is not None and not target_is_consistent(
            action, target, observation["price"]):
        defects.append("target_inconsistent_with_action")
    return defects


def decide(llm: Any, structured_llm: Any | None, prompt: str, state: dict) -> tuple[str, str, dict]:
    """Return ``(final_trade_decision, final_rating, decision_fields)``.

    ``decision_fields`` is a plain dict of JSON values, so it survives the
    checkpoint. ``decide`` makes no network request.
    """
    # 1. First answer. An error of the first free-text call is raised, as in v0.7.1.
    decision = invoke_structured(structured_llm, prompt, AGENT_NAME)
    calls = 0 if structured_llm is None else 1
    if decision is not None:
        source = "structured"
        text, rating, fields = _structured_answer(decision)
    else:
        source = "free_text"
        text, rating, fields = _text_answer(llm.invoke(prompt).content)
        calls += 1

    # 3. Times, horizon, observation.
    ticker = str(state.get("company_of_interest") or "").upper()
    trade_date = state.get("trade_date")
    decided = us_sessions.utcnow()
    cutoff = evidence_cutoff(trade_date, decided)
    fields = resolve_horizon(fields, trade_date)
    action = action_for(rating)
    status, _ = instrument_status(ticker, state.get("asset_type", "stock"), trade_date)
    observation = state.get("price_observation")
    violations: list[str] | None = None
    if action in ("buy", "sell"):
        violations = check_observation(observation, ticker=ticker, trade_date=trade_date,
                                       as_of=cutoff, decided_at=decided) if cutoff else ["cutoff_differs"]
    valid = violations == []
    checked = observation if valid else None

    # 4-7. At most 1 corrective call, only when it can make the decision complete.
    # A free-text answer never gives a complete buy or sell (owner decision
    # 2026-12-08), so it gets no correction: the call could not change the outcome.
    retried, error, error_type = False, None, None
    defects = _defects(action, fields, checked)
    if defects and source == "structured" and calls < MAX_CALLS and status == "listed" and valid:
        retried = True
        logger.warning("%s: incomplete decision (%s); asking once for a correction",
                       AGENT_NAME, ", ".join(defects))
        correction = correction_prompt(prompt, defects, checked)
        new = None
        corrected = invoke_structured(structured_llm, correction, AGENT_NAME)
        if corrected is None:
            error = "no_structured_answer"
        else:
            new = _structured_answer(corrected)
        if new is not None:
            if new[1] in RATINGS_5_TIER:
                text, rating, fields = new[0], new[1], resolve_horizon(new[2], trade_date)
            else:
                error = "unusable_answer"

    decision_fields = {
        **fields,
        "source": source,
        "retried": retried,
        "correction_error": error,
        "correction_error_type": error_type,
        "decided_at": format_time(decided),
        "evidence_cutoff": format_time(cutoff) if cutoff else None,
        "observation_capture_id": observation.get("capture_id") if valid and isinstance(observation, dict)
        else None,
        "observation_violations": violations,
    }
    return text, rating, decision_fields
