"""The Portfolio Manager's decision step: one call, at most one correction.

``decide`` asks for the decision with its numeric fields, checks a buy or sell
target against the latest verified close, and makes at most one corrective
call when a field is missing or the target is on the wrong side of the close.
It never repairs the decision itself: what the model said is what the record
reports, marked incomplete when it is.

The correction wording keeps the rules of BichengWang/TradingAgents#79.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from tradingagents.agents.rating import parse_rating
from tradingagents.agents.structured import invoke_structured
from tradingagents.dataflows.reference_price import latest_verified_close
from tradingagents.decision.fields import fields_from_decision, fields_from_text, render_decision
from tradingagents.decision.record import action_for, correctable_defects

logger = logging.getLogger(__name__)

AGENT_NAME = "Portfolio Manager"
MAX_CALLS = 2

# Output lines added to the Portfolio Manager prompt, after Investment Thesis.
OUTPUT_LINES = (
    "- **Current Price**: the latest verified close from the technical market report, or not provided\n"
    "- **Price Target**: one positive absolute target price supported by the supplied analyst "
    "evidence (valuation or technical objective). Never substitute a current price, entry, or stop "
    "just to fill this field. If the evidence cannot justify a target, write not provided; the "
    "decision then stays incomplete.\n"
    "- **Confidence**: a number from 0 to 1 (below 0.4 weak or thin evidence, 0.4 to 0.7 mixed, "
    "above 0.7 strong and consistent)\n"
    "- **Horizon Days**: the decision horizon as a whole number of calendar days\n"
    "Keep these labels and their numbers in English, exactly as written."
)

_DEFECT_TEXT = {
    "missing_target_price": "no valid Price Target (one positive absolute number)",
    "missing_confidence": "no valid Confidence (a number from 0 to 1)",
    "missing_horizon_days": "no valid Horizon Days (a whole number of calendar days, 1 or more)",
    "target_inconsistent_with_action": "a Price Target on the wrong side of the latest verified close "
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


def correction_prompt(prompt: str, defects: list[str], reference: tuple[float, str] | None) -> str:
    """The prompt for the one corrective call: names each defect and the reference close."""
    named = "; ".join(_DEFECT_TEXT.get(d, d) for d in defects)
    close = (f" The latest verified close is {reference[0]} on {reference[1]}."
             if reference else "")
    return (
        f"{prompt}\n\nCorrection required: the previous attempt had {named}.{close} "
        "Return the full decision with **Price Target**: one positive absolute number, "
        "**Confidence**: a number from 0 to 1, and **Horizon Days**: a whole number of calendar "
        "days, and explain the source or calculation of the target in the Investment Thesis. "
        "A Buy or Overweight target lies above the latest close; an Underweight or Sell target "
        "lies below it. Use only the supplied analyst evidence. Do not invent a target or copy "
        "the current, entry, or stop price to satisfy validation. If no target is supported, "
        "say so explicitly; the decision will then remain incomplete."
    )


def _answer(llm: Any, structured_llm: Any | None, prompt: Any) -> tuple[Any, int]:
    """One structured answer, or the free-text answer when that fails, and the calls it took."""
    decision = invoke_structured(structured_llm, prompt, AGENT_NAME)
    calls = 0 if structured_llm is None else 1
    if decision is not None:
        return ("structured", decision), calls
    return ("free_text", llm.invoke(prompt).content), calls + 1


def _read(answer: tuple[str, Any]) -> tuple[str, str, dict]:
    source, value = answer
    if source == "structured":
        return render_decision(value), value.rating.value, fields_from_decision(value)
    return value, parse_rating(value), fields_from_text(value)


def _safe_lookup(lookup: Callable, ticker: str | None, trade_date: str | None) -> tuple[float, str] | None:
    if not ticker or not trade_date:
        return None
    try:
        found = lookup(ticker, trade_date)
    except Exception as exc:  # noqa: BLE001 - a lookup must never fail the decision
        logger.info("%s: reference close lookup failed (%s)", AGENT_NAME, type(exc).__name__)
        return None
    return found if found else None


def decide(
    llm: Any,
    structured_llm: Any | None,
    prompt: str,
    state: dict,
    lookup: Callable[[str, str], tuple[float, str] | None] = latest_verified_close,
) -> tuple[str, str, dict]:
    """Return ``(final_trade_decision, final_rating, decision_fields)``.

    ``decision_fields`` is a plain dict, so it survives the checkpoint.
    """
    answer, calls = _answer(llm, structured_llm, prompt)
    text, rating, fields = _read(answer)
    source = answer[0]

    reference = None
    if action_for(rating) in ("buy", "sell"):
        reference = _safe_lookup(lookup, state.get("company_of_interest"), state.get("trade_date"))

    def defects_of(rating: str, fields: dict) -> list[str]:
        check = reference[0] if reference else fields.get("current_price")
        return correctable_defects(action_for(rating), fields, check)

    retried = False
    defects = defects_of(rating, fields)
    if defects and calls < MAX_CALLS:
        retried = True
        logger.warning("%s: incomplete decision (%s); asking once for a correction",
                       AGENT_NAME, ", ".join(defects))
        correction = correction_prompt(prompt, defects, reference)
        if source == "structured":
            corrected = invoke_structured(structured_llm, correction, AGENT_NAME)
            new = ("structured", corrected) if corrected is not None else None
        else:
            new = ("free_text", llm.invoke(correction).content)
        if new is not None:
            new_text, new_rating, new_fields = _read(new)
            # Take the corrected answer when it parses; otherwise keep the first.
            if source == "structured" or parse_rating(new_text) != "REVIEW":
                text, rating, fields = new_text, new_rating, new_fields
                if action_for(rating) in ("buy", "sell") and reference is None:
                    reference = _safe_lookup(lookup, state.get("company_of_interest"),
                                             state.get("trade_date"))

    decision_fields = {
        **fields,
        "reference_price": reference[0] if reference else None,
        "reference_price_date": reference[1] if reference else None,
        "source": source,
        "retried": retried,
    }
    return text, rating, decision_fields
