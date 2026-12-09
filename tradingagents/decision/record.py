"""The decision record: one finished run as the decision contract states it.

``complete=true`` in a buy or sell record means exactly: all required fields
are present; the ticker is a supported-list entry on the trade date and on the
observed session; this run's market analyst captured a price observation that
passed ``check_observation``; the target is on the correct side of that
observed price; and the bindings of ``check_producer_rules`` hold. It does not
certify the official close, the share basis, the broker's instrument or
freshness at use. Every record says so with ``official_close_checked=false``;
trada-trader does the official check.

``build_decision_record`` is pure (no network, no model call) and is the only
code that makes a ``DecisionRecord``.
"""

from __future__ import annotations

import copy
import math
import re
import types
import uuid
from datetime import UTC, datetime
from typing import Any

from tradingagents.agents.rating import RATING_REVIEW, RATINGS_5_TIER
from tradingagents.dataflows import us_sessions
from tradingagents.dataflows.price_observation import (
    check_observation,
    evidence_cutoff,
    format_time,
    is_capture_id,
    parse_day,
    parse_time,
    reasons_for,
)
from tradingagents.dataflows.supported_securities import instrument_object, instrument_status
from tradingagents.decision.fields import (
    fields_from_text,
    has_content,
    has_raw_html,
    manager_rating,
    normalize_fields,
    rendered_rating,
    resolve_horizon,
    review_date,
    visible_text,
)

SCHEMA_VERSION = "1.0"
ACTIONS = ("buy", "sell", "hold")
TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
MIN_NARRATIVE_WORDS = 20

ACTION_BY_RATING = {"Buy": "buy", "Overweight": "buy", "Hold": "hold", "Underweight": "sell", "Sell": "sell"}

EMPTY_REPORT_NAMES = ("market", "sentiment", "news", "fundamentals", "investment_plan",
                      "trader_investment_plan", "final_trade_decision")
REASON_ORDER = (
    "no_rating", "unstructured_manager_answer", "missing_typed_rating", "instrument_identity_unproven", "instrument_not_supported", "evidence_reference_mismatch",
    "price_basis_unproven", "missing_target_price", "missing_confidence", "missing_horizon_days",
    "target_inconsistent_with_action", *(f"empty_report:{n}" for n in EMPTY_REPORT_NAMES),
    *(f"raw_html_in_report:{n}" for n in EMPTY_REPORT_NAMES),
    "analyst_selection_unknown",
)
_NUMERIC = ("target_price", "confidence", "horizon_days")
_CORRECTION_ERRORS = ("no_structured_answer", "call_failed", "empty_response", "unusable_answer")

# Analyst keys -> (record name, state key).
ANALYST_REPORTS = {
    "market": ("market", "market_report"),
    "social": ("sentiment", "sentiment_report"),
    "news": ("news", "news_report"),
    "fundamentals": ("fundamentals", "fundamentals_report"),
}


class DecisionContractError(ValueError):
    """A decision record breaks the decision contract or a producer rule; no file is written."""


_BUILDER = object()


class DecisionRecord:
    """An immutable record that ``build_decision_record`` made from a final state.

    It cannot be made through its public interface. ``as_dict()`` gives a deep
    copy; changing the copy does not change the record.
    """

    __slots__ = ("_data",)

    def __init__(self, *args, **kwargs):
        raise TypeError("a DecisionRecord is made only by build_decision_record")

    @classmethod
    def _make(cls, data: dict, token) -> DecisionRecord:
        if token is not _BUILDER:
            raise TypeError("a DecisionRecord is made only by build_decision_record")
        record = object.__new__(cls)
        object.__setattr__(record, "_data", types.MappingProxyType(copy.deepcopy(data)))
        return record

    def __setattr__(self, name, value):
        raise AttributeError("a DecisionRecord cannot be changed")

    def __delattr__(self, name):
        raise AttributeError("a DecisionRecord cannot be changed")

    def as_dict(self) -> dict:
        return copy.deepcopy(dict(self._data))

    def __getitem__(self, key):
        return copy.deepcopy(self._data[key])

    def __contains__(self, key) -> bool:
        return key in self._data

    def get(self, key, default=None):
        return copy.deepcopy(self._data.get(key, default))

    def __repr__(self) -> str:
        return f"DecisionRecord(ticker={self._data.get('ticker')!r}, complete={self._data.get('complete')!r})"


def action_for(rating: Any) -> str:
    """The contract action for a 5-tier rating; anything else holds."""
    return ACTION_BY_RATING.get(rating, "hold") if isinstance(rating, str) else "hold"


def target_is_consistent(action: str, target: float, price: float) -> bool:
    """Strict: a buy target above the price, a sell target below it."""
    if action == "buy":
        return target > price
    if action == "sell":
        return target < price
    return True


# ---------------------------------------------------------------------------
# Settings allowlist (section 6.7 step 2)
# ---------------------------------------------------------------------------

ALLOWED_SETTINGS = ("version", "llm_provider", "deep_think_provider", "deep_think_llm", "quick_think_provider",
                    "quick_think_llm", "analysts", "max_debate_rounds", "max_risk_discuss_rounds",
                    "output_language", "data_vendors", "tool_vendors")
_VERSION = re.compile(r"^[0-9A-Za-z.+-]{1,32}$")
_PROVIDER = re.compile(r"^[a-z0-9_-]{1,32}$")
_LANGUAGE = re.compile(r"^[A-Za-z][A-Za-z ()-]{0,31}$")
_MODEL_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MODEL_LAST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$")


def _router():
    from tradingagents.dataflows import router

    return router


def known_vendors() -> set[str]:
    return {v for vendors in _router().VENDOR_METHODS.values() for v in vendors} | {"default"}


def known_categories() -> set[str]:
    return set(_router().TOOLS_CATEGORIES)


def known_methods() -> set[str]:
    return set(_router().VENDOR_METHODS)


def model_name_ok(value: Any) -> bool:
    if not isinstance(value, str) or not value or len(value) > 80 or "@" in value or ".." in value:
        return False
    if any(c.isspace() for c in value):
        return False
    parts = value.split("/")
    if len(parts) > 3:
        return False
    return all(_MODEL_PART.match(p) for p in parts[:-1]) and bool(_MODEL_LAST.match(parts[-1]))


def _int_ok(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 99


def _analysts_ok(value: Any) -> bool:
    return (isinstance(value, list) and all(isinstance(v, str) and v in ANALYST_REPORTS for v in value)
            and len(set(value)) == len(value))


def _vendor_value_ok(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    names = [v.strip() for v in value.split(",")]
    return bool(names) and all(names) and all(n in known_vendors() for n in names)


_SCALAR_GRAMMAR = {
    "version": lambda v: isinstance(v, str) and bool(_VERSION.match(v)),
    "llm_provider": lambda v: isinstance(v, str) and bool(_PROVIDER.match(v)),
    "deep_think_provider": lambda v: isinstance(v, str) and bool(_PROVIDER.match(v)),
    "quick_think_provider": lambda v: isinstance(v, str) and bool(_PROVIDER.match(v)),
    "deep_think_llm": model_name_ok,
    "quick_think_llm": model_name_ok,
    "analysts": _analysts_ok,
    "max_debate_rounds": _int_ok,
    "max_risk_discuss_rounds": _int_ok,
    "output_language": lambda v: isinstance(v, str) and bool(_LANGUAGE.match(v)),
}


def _clean_map(value: Any, keys: set[str], name: str, dropped: list[str]) -> dict | None:
    if not isinstance(value, dict):
        if value is not None:
            dropped.append(name)
        return None
    kept = {}
    for key, vendors in value.items():
        if isinstance(key, str) and key in keys and _vendor_value_ok(vendors):
            kept[key] = vendors
        else:
            dropped.append(f"{name}.{key}" if isinstance(key, str) and len(key) <= 64 else name)
    return kept


def allowlisted_settings(argument: Any, saved: Any) -> tuple[dict, list[str], list[str], bool]:
    """``(settings, dropped, required_analysts, selection_unknown)``.

    Each key comes from the argument when its value passes the grammar, else
    from the saved ``run_settings``. The required analysts are the union of
    both valid selections.
    """
    argument = argument if isinstance(argument, dict) else {}
    saved = saved if isinstance(saved, dict) else {}
    dropped: list[str] = []
    settings: dict = {}
    for key in ALLOWED_SETTINGS:
        if key in ("data_vendors", "tool_vendors"):
            keys = known_categories() if key == "data_vendors" else known_methods()
            for source in (argument, saved):
                if key in source:
                    cleaned = _clean_map(source[key], keys, key, dropped)
                    if cleaned is not None:
                        settings[key] = cleaned
                        break
            continue
        if key == "analysts":
            continue
        grammar = _SCALAR_GRAMMAR[key]
        for source in (argument, saved):
            if key in source and source[key] is not None:
                if grammar(source[key]):
                    settings[key] = source[key]
                    break
                dropped.append(key)
    selections = [s["analysts"] for s in (argument, saved) if "analysts" in s]
    valid = [s for s in selections if _analysts_ok(s)]
    unknown = not valid or len(valid) != len(selections)
    if len(valid) != len(selections):
        dropped.append("analysts")
    required = [k for k in ANALYST_REPORTS if any(k in s for s in valid)]
    if valid:
        settings["analysts"] = required
    return settings, sorted(set(dropped)), required, unknown


# ---------------------------------------------------------------------------
# Content checks (section 6.8)
# ---------------------------------------------------------------------------

_KNOWN_LABELS = ("Rating", "Executive Summary", "Investment Thesis", "Price Target", "Time Horizon",
                 "Current Price", "Confidence", "Horizon Days", "Recommendation", "Rationale",
                 "Strategic Actions", "Action", "Reasoning", "Entry Price", "Stop Loss", "Position Sizing")
_LABEL_START = re.compile(
    r"^[ \t]*(?:[-*+][ \t]+)?(?:\*\*)?(" + "|".join(re.escape(x) for x in _KNOWN_LABELS)
    + r")(?:\*\*)?[ \t]*:(?:\*\*)?", re.I | re.M)
_STOP = re.compile(r"^[ \t]*(?:#{1,6}\s*Decision Fields\s*$|FINAL TRANSACTION PROPOSAL)", re.I | re.M)
_MACHINE_LINE = re.compile(
    r"^[ \t]*(?:[-*+][ \t]+)?[*_]*(?:(?:final|our|overall|my)\s+)?(?:rating|price target|confidence|horizon days|"
    r"time horizon|current price)\b|^[ \t]*.*FINAL TRANSACTION PROPOSAL|^[ \t]*#|^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$",
    re.I)


def label_values(text: str) -> dict:
    """``{label: value}`` of the known labelled lines; a value ends at the next label or the field block."""
    if not isinstance(text, str):
        return {}
    stops = sorted([m.start() for m in _STOP.finditer(text)] + [len(text)])
    matches = list(_LABEL_START.finditer(text))
    values: dict = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        end = min([end] + [s for s in stops if s >= m.end()])
        label = next(x for x in _KNOWN_LABELS if x.lower() == m.group(1).lower())
        values.setdefault(label, text[m.end():end].strip())
    return values


def _words(text: str) -> int:
    return sum(1 for word in text.split() if any(c.isalpha() for c in word))


def narrative_words(text: Any) -> int:
    """Words with a letter in the field's visible text, less those of its machine lines.

    The field goes through ``visible_text`` as it is written. The words of each
    machine line (rating, field labels, headings, the field block, the trader's
    closing line) are counted on that line's own visible text and subtracted.
    """
    if not isinstance(text, str):
        return 0
    machine = sum(_words(visible_text(line)) for line in text.splitlines() if _MACHINE_LINE.match(line))
    return max(0, _words(visible_text(text)) - machine)


def _narrative_ok(text: Any) -> bool:
    return narrative_words(text) >= MIN_NARRATIVE_WORDS


def _plan_ok(text: Any, marker: str, required: tuple[str, ...]) -> bool:
    if not has_content(text):          # the one visibility rule, on the field as written
        return False
    if re.search(rf"^\*\*{marker}\*\*:", text, re.M):
        values = label_values(text)
        return all(has_content(values.get(label)) for label in required)
    return _narrative_ok(text)


def _sentiment_ok(text: Any) -> bool:
    if not has_content(text):
        return False
    body = [line for line in text.splitlines()
            if not re.match(r"^\s*\**(Overall Sentiment|Confidence):", line, re.I)]
    return has_content("\n".join(body))


def _decision_ok(text: Any, fields_source: str | None, empty_fields: list) -> bool:
    if not has_content(text):
        return False
    values = label_values(text)
    if fields_source == "structured":
        # The saved flags and the rendered narrative must both have content.
        return (not empty_fields and has_content(values.get("Executive Summary"))
                and has_content(values.get("Investment Thesis")))
    if "Executive Summary" in values or "Investment Thesis" in values:
        return has_content(values.get("Executive Summary")) and has_content(values.get("Investment Thesis"))
    return _narrative_ok(text)


PLAN_NAMES = ("investment_plan", "trader_investment_plan", "final_trade_decision")


def report_reasons(texts: dict, required_analysts: Any, *, market_gate: bool = False, ok: dict | None = None) -> list[str]:
    """The single reason of each required field: ``raw_html_in_report`` or ``empty_report``.

    The builder and the writer both use it. ``texts`` maps a record name
    (``market`` ... ``final_trade_decision``) to its text; a missing name has no
    text. The required fields are the selected analysts' reports, the 2 plans and
    the final decision. Reports and plans are plain Markdown: a field with raw
    HTML is broken. ``ok`` maps a name to its content check; without it, only raw
    HTML is checked. ``market_gate``: a buy or sell without market in the saved
    selection gets ``empty_report:market`` and no other market reason. An
    unselected report is never read.
    """
    required = required_analysts if isinstance(required_analysts, list) else []
    names = [name for key, (name, _) in ANALYST_REPORTS.items() if key in required] + list(PLAN_NAMES)
    reasons = ["empty_report:market"] if market_gate else []
    for name in names:
        if name == "market" and market_gate:
            continue
        text = texts.get(name)
        if has_raw_html(text):
            reasons.append(f"raw_html_in_report:{name}")
        elif ok is not None and not ok[name](text):
            reasons.append(f"empty_report:{name}")
    return reasons


def empty_reports(state: dict, required_analysts: list[str], fields_source, empty_fields,
                  market_gate: bool = False) -> list[str]:
    """The reasons of the required reports of a state (``report_reasons``)."""
    texts = {name: state.get(key) for name, key in ANALYST_REPORTS.values()}
    texts.update({name: state.get(name) for name in PLAN_NAMES})
    ok = {name: has_content for name, _ in ANALYST_REPORTS.values()}
    ok.update({
        "sentiment": _sentiment_ok,
        "investment_plan": lambda t: _plan_ok(t, "Rationale", ("Rationale", "Strategic Actions")),
        "trader_investment_plan": lambda t: _plan_ok(t, "Reasoning", ("Reasoning",)),
        "final_trade_decision": lambda t: _decision_ok(t, fields_source, empty_fields),
    })
    return report_reasons(texts, required_analysts, market_gate=market_gate, ok=ok)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def _drop_none(value: Any) -> Any:
    """Remove every missing value at every depth: ``None``, NaN and infinity."""
    if isinstance(value, dict):
        cleaned = {k: _drop_none(v) for k, v in value.items()}
        return {k: v for k, v in cleaned.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [v for v in (_drop_none(v) for v in value) if v is not None]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _ordered(reasons: list[str]) -> list[str]:
    unique = list(dict.fromkeys(reasons))
    return sorted(unique, key=lambda r: REASON_ORDER.index(r) if r in REASON_ORDER else len(REASON_ORDER))


def typed_rating(state: Any) -> str:
    """The run's rating: the stored, recognized typed rating of a structured answer, else ``REVIEW``.

    The one rating rule (owner decisions 2026-12-08 and 2026-12-09). The record
    builder uses it, and the graph applies it to every completed state, fresh or
    resumed, before it writes memory and returns the signal. A rating that a
    text states is never used; it is a diagnostic only.
    """
    if not isinstance(state, dict):
        return RATING_REVIEW
    stored = state.get("decision_fields")
    structured = isinstance(stored, dict) and bool(stored) and _stored_meta(stored)["source"] == "structured"
    rating = state.get("final_rating")
    return rating if structured and rating in RATINGS_5_TIER else RATING_REVIEW


def _stored_meta(stored: dict) -> dict:
    def text(key, allowed=None, limit=80):
        value = stored.get(key)
        if not isinstance(value, str) or (allowed and value not in allowed):
            return None
        return value[:limit]
    violations = stored.get("observation_violations")
    return {
        "source": text("source", ("structured", "free_text")),
        "retried": stored.get("retried") if isinstance(stored.get("retried"), bool) else None,
        "correction_error": text("correction_error", _CORRECTION_ERRORS),
        "correction_error_type": text("correction_error_type"),
        "decided_at": stored.get("decided_at") if parse_time(stored.get("decided_at")) else None,
        "evidence_cutoff": stored.get("evidence_cutoff") if parse_time(stored.get("evidence_cutoff")) else None,
        "observation_capture_id": text("observation_capture_id", limit=64),
        "observation_violations": [v for v in violations if isinstance(v, str)][:20]
        if isinstance(violations, list) else None,
    }


def build_decision_record(
    final_state: dict,
    *,
    run_id: str | None = None,
    settings: dict | None = None,
    risk_profile: str | None = None,
    now: datetime | None = None,
) -> DecisionRecord:
    """Map a finished run's state to a ``DecisionRecord``.

    Raises ``DecisionContractError`` only for a ticker outside the contract
    pattern or a trade date that is not a canonical calendar date. Every other
    defect gives ``complete=false``.
    """
    state = copy.deepcopy(final_state) if isinstance(final_state, dict) else {}
    now = (now or us_sessions.utcnow()).astimezone(UTC)
    ticker = str(state.get("company_of_interest") or "").strip().upper()
    if not TICKER_PATTERN.match(ticker):
        raise DecisionContractError(
            f"ticker {ticker!r} does not match the decision contract pattern {TICKER_PATTERN.pattern}")
    trade_date = state.get("trade_date")
    trade_day = parse_day(trade_date)
    if trade_day is None:
        raise DecisionContractError("trade_date must be a canonical YYYY-MM-DD calendar date")
    # A state without an asset type has no proven instrument identity.
    asset_type = state["asset_type"] if isinstance(state.get("asset_type"), str) else "unknown"
    text = state.get("final_trade_decision") if isinstance(state.get("final_trade_decision"), str) else ""

    # 2. Settings.
    clean_settings, dropped, required_analysts, selection_unknown = allowlisted_settings(
        settings, state.get("run_settings"))
    # The run's own selection travels with the state (run_settings). Without
    # it, an argument alone cannot say which reports the run required.
    saved = state.get("run_settings")
    if isinstance(saved, dict) and _analysts_ok(saved.get("analysts")):
        run_analysts = list(saved["analysts"])
    else:
        run_analysts, selection_unknown = [], True

    # 1 and 4. Fields: normalized. Only a typed structured answer can supply a
    # complete buy or sell; the decision text's block must state the same numbers.
    stored = state.get("decision_fields")
    if isinstance(stored, dict) and stored:
        fields, meta = normalize_fields(stored), _stored_meta(stored)
    else:
        fields = fields_from_text(text)
        meta = _stored_meta({})
        meta["source"] = "decision_text"
    structured = meta["source"] == "structured"

    # 3. Rating (owner decision 2026-12-08): only the stored, recognized typed rating of a
    # structured answer gives a direction. The text never does; its rating is a diagnostic.
    stored_rating = state.get("final_rating")
    rating = typed_rating(state)
    has_typed_rating = rating != RATING_REVIEW
    action = action_for(rating)
    # The structured rendering states the typed rating on its first line.
    text_rating = rendered_rating(text) if structured else RATING_REVIEW

    fields = resolve_horizon(fields, trade_day)
    typed = {name: fields[name] for name in _NUMERIC} if structured else dict.fromkeys(_NUMERIC)
    block = resolve_horizon(fields_from_text(text), trade_day)
    differs = [n for n in _NUMERIC if fields[n] != block[n]]
    for name in (*_NUMERIC, "horizon_days_source"):
        fields[name] = block[name]
    if meta["source"] != "structured":
        fields["fields_block"] = block["fields_block"]

    # 6. Cutoff.
    decided_at = parse_time(meta["decided_at"])
    stored_cutoff = parse_time(meta["evidence_cutoff"])
    expected = evidence_cutoff(trade_day, decided_at) if decided_at else None
    if expected is not None and stored_cutoff == expected and decided_at <= now:
        as_of, cutoff_source = stored_cutoff, "decision"
    else:
        as_of, cutoff_source = evidence_cutoff(trade_day, now), "derived"

    # 7. Instrument.
    instrument = instrument_object(ticker, asset_type, trade_day)
    status, _ = instrument_status(ticker, asset_type, trade_day)

    # 8. Observation.
    observation = state.get("price_observation")
    codes = check_observation(observation, ticker=ticker, trade_date=trade_date, as_of=as_of,
                              decided_at=decided_at, generated_at=now)
    if action in ("buy", "sell"):
        if not codes and not (is_capture_id(meta["observation_capture_id"])
                              and meta["observation_capture_id"] == observation.get("capture_id")):
            codes.append("capture_id_differs")
        if cutoff_source == "derived":
            codes.append("cutoff_derived")
        if differs:
            codes.append("fields_differ")
        if text_rating != rating:
            codes.append("rating_text_differs")
    valid = not codes

    # 9. Reasons and target.
    reasons: list[str] = []
    # Owner decision 2026-12-08: every answer that is not a typed structured one is
    # incomplete, a Hold included; a structured answer needs its typed rating.
    if not structured:
        reasons.append("unstructured_manager_answer")
    elif not has_typed_rating:
        reasons.append("missing_typed_rating")
    if rating not in RATINGS_5_TIER or (action == "hold" and text_rating != rating):
        reasons.append("no_rating")
    if status in ("alias_conflict", "asset_type_not_stock"):
        reasons.append("instrument_identity_unproven")
    target = fields["target_price"]
    if action in ("buy", "sell"):
        if status == "not_supported":
            reasons.append("instrument_not_supported")
        reasons += reasons_for(codes)
        reasons += [f"missing_{name}" for name in _NUMERIC
                    if fields[name] is None or (structured and typed[name] is None)]
        if valid and target is not None and not target_is_consistent(action, target, observation["price"]):
            reasons.append("target_inconsistent_with_action")
    # A buy or sell needs the market analyst in the run's own saved selection;
    # a caller's argument adds required reports but is no evidence of a run.
    market_gate = action in ("buy", "sell") and "market" not in run_analysts
    reasons += empty_reports(state, required_analysts, meta["source"], fields["empty_fields"], market_gate)
    if selection_unknown:
        reasons.append("analyst_selection_unknown")
    reasons = _ordered(reasons)

    # A top-level target only on a complete buy or sell; any other candidate goes to diagnostics.
    published = action in ("buy", "sell") and valid and target is not None and not reasons
    # The observation is a record property only when it passed and the cutoff is the decision's own.
    observed = valid and cutoff_source == "decision" and isinstance(observation, dict)
    # A report with raw HTML is kept, so the writer can check its reason.
    analyst_reports = {name: state[key] for name, key in ANALYST_REPORTS.values()
                       if isinstance(state.get(key), str) and (has_content(state[key]) or has_raw_html(state[key]))}

    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id or uuid.uuid4().hex,
        "as_of": format_time(as_of),
        "ticker": ticker,
        "action": action,
        "target_price": target if published else None,
        "confidence": fields["confidence"],
        "horizon_days": fields["horizon_days"],
        "complete": not reasons,
        "risk_profile": risk_profile if isinstance(risk_profile, str) else None,
        "analyst_reports": analyst_reports,
        "official_close_checked": False,
        "trade_date": trade_day.isoformat(),
        "evidence_cutoff": format_time(as_of),
        "evidence_cutoff_source": cutoff_source,
        "decided_at": format_time(decided_at) if decided_at else None,
        "generated_at": format_time(now),
        "rating": rating,
        "incomplete_reasons": reasons,
        "instrument": instrument,
        "price_observation": copy.deepcopy(observation) if observed else None,
        "time_horizon": fields["time_horizon"],
        "horizon_review_date": review_date(trade_day, fields["horizon_days"]),
        "decision_text": text,
        "settings": clean_settings,
        "diagnostics": {
            "source": meta["source"],
            "retried": meta["retried"],
            "correction_error": meta["correction_error"],
            "correction_error_type": meta["correction_error_type"],
            "price_observation": copy.deepcopy(observation) if isinstance(observation, dict) and not observed
            else None,
            "observation_violations": codes or None,
            "model_current_price": fields["current_price"],
            "unverified_target_price": None if published else target,
            "fields_block": fields["fields_block"],
            "confidence_raw": fields["confidence_raw"],
            "confidence_source": fields["confidence_source"],
            "horizon_raw": fields["horizon_raw"],
            "horizon_days_source": fields["horizon_days_source"],
            "stored_rating": str(stored_rating)[:40] if stored_rating is not None else None,
            "text_rating": manager_rating(text),
            "dropped_settings": dropped or None,
            # The valid saved selection, also when the caller's selection is unknown.
            "run_analysts": run_analysts or None,
        },
    }
    record = _drop_none(record)
    validate_record(record)
    check_producer_rules(record)
    return DecisionRecord._make(record, _BUILDER)


# ---------------------------------------------------------------------------
# Contract check and producer rules
# ---------------------------------------------------------------------------

_REQUIRED = ("schema_version", "run_id", "as_of", "ticker", "action", "complete")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _clean_values(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_clean_values(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_clean_values(v) for v in value)
    return True


def validate_record(record: Any) -> None:
    """Check the decision contract in pure Python; raise ``DecisionContractError`` on a defect."""
    if not isinstance(record, dict):
        raise DecisionContractError("a decision record must be an object")
    get = record.get
    defects = [f"missing required field {key!r}" for key in _REQUIRED if key not in record]
    if "schema_version" in record and get("schema_version") != SCHEMA_VERSION:
        defects.append(f"schema_version must be {SCHEMA_VERSION!r}")
    if "run_id" in record and not (isinstance(get("run_id"), str) and len(get("run_id")) >= 8):
        defects.append("run_id must be a string of 8 or more characters")
    if "as_of" in record and parse_time(get("as_of")) is None:
        defects.append("as_of must be an RFC 3339 date-time")
    if "ticker" in record and not (isinstance(get("ticker"), str) and TICKER_PATTERN.match(get("ticker"))):
        defects.append(f"ticker must match {TICKER_PATTERN.pattern}")
    if "action" in record and get("action") not in ACTIONS:
        defects.append(f"action must be one of {ACTIONS}")
    if "target_price" in record and not (_is_number(get("target_price")) and get("target_price") > 0):
        defects.append("target_price must be a number above 0")
    if "confidence" in record and not (_is_number(get("confidence")) and 0 <= get("confidence") <= 1):
        defects.append("confidence must be a number from 0 to 1")
    if "horizon_days" in record and not (isinstance(get("horizon_days"), int)
                                         and not isinstance(get("horizon_days"), bool)
                                         and get("horizon_days") >= 1):
        defects.append("horizon_days must be an integer of 1 or more")
    if "complete" in record and not isinstance(get("complete"), bool):
        defects.append("complete must be a boolean")
    if "risk_profile" in record and not isinstance(get("risk_profile"), str):
        defects.append("risk_profile must be a string")
    if "analyst_reports" in record and not isinstance(get("analyst_reports"), dict):
        defects.append("analyst_reports must be an object")
    if get("complete") is True and get("action") in ("buy", "sell"):
        defects += [f"a complete {get('action')} needs {key!r}" for key in _NUMERIC if key not in record]
    if "trade_date" in record and parse_day(get("trade_date")) is None:
        defects.append("trade_date must be a canonical YYYY-MM-DD date")
    if not _clean_values(record):
        defects.append("the record holds null, NaN or infinity")
    if defects:
        raise DecisionContractError("; ".join(defects))


def check_producer_rules(data: Any) -> None:
    """The producer's bindings, computed again; raise ``DecisionContractError`` when one fails."""
    if not isinstance(data, dict):
        raise DecisionContractError("a decision record must be an object")
    get = data.get
    defects: list[str] = []
    reasons = get("incomplete_reasons")
    action, rating, text = get("action"), get("rating"), get("decision_text", "")
    trade_day = parse_day(get("trade_date"))

    # 1. Reasons.
    if not isinstance(reasons, list) or any(r not in REASON_ORDER for r in reasons):
        defects.append("incomplete_reasons must list known reason names")
        reasons = reasons if isinstance(reasons, list) else []
    if get("complete") is not (not reasons):
        defects.append("complete must be true exactly when incomplete_reasons is empty")

    # 2. Instrument.
    instrument = get("instrument")
    if not isinstance(instrument, dict) or trade_day is None:
        defects.append("instrument and trade_date are required")
    elif instrument != instrument_object(get("ticker"), instrument.get("asset_type"), trade_day):
        defects.append("instrument differs from the supported list")

    # 3. Rating and action.
    if action != action_for(rating):
        defects.append("action is not the map value of rating")
    diagnostics = get("diagnostics") if isinstance(get("diagnostics"), dict) else {}
    structured = diagnostics.get("source") == "structured"
    # The direction comes only from the typed rating; the text never supplies it.
    # A directional rating or action, complete or not, needs the stored typed rating.
    directional = (rating in RATINGS_5_TIER and action_for(rating) != "hold") or action in ("buy", "sell")
    if directional and (not structured or diagnostics.get("stored_rating") != rating):
        defects.append("a directional rating or action needs a structured answer with its stored typed rating")
    if ("target_price" in data or get("complete") is True) and not structured:
        defects.append("a complete record or a target needs a structured manager answer")
    rendered = rendered_rating(text) if structured else RATING_REVIEW
    if get("complete") is True and (rating not in RATINGS_5_TIER or rendered != rating):
        defects.append("a complete record needs its rating in decision_text")
    if "target_price" in data and rendered != rating:
        defects.append("a record with a target needs its rating in decision_text")

    # 4. Manager fields, from the field block of decision_text.
    block = resolve_horizon(fields_from_text(text), trade_day) if trade_day else None
    if block is not None:
        if block["fields_block"] != "ok" and any(k in data for k in (*_NUMERIC, "horizon_review_date")):
            defects.append("a record without a valid field block cannot have the numeric fields")
        for key in ("confidence", "horizon_days"):
            if get(key) != block[key]:
                defects.append(f"{key} differs from the field block")
        if get("horizon_review_date") != review_date(trade_day, block["horizon_days"]):
            defects.append("horizon_review_date differs from the field block")
        if "target_price" in data and get("target_price") != block["target_price"]:
            defects.append("target_price differs from the field block")

    # 5. Observation.
    observation = get("price_observation")
    if observation is not None:
        codes = check_observation(observation, ticker=get("ticker"), trade_date=get("trade_date"),
                                  as_of=get("as_of"), decided_at=get("decided_at"),
                                  generated_at=get("generated_at"))
        if codes:
            defects.append(f"price_observation fails the observation rule ({', '.join(codes)})")
        if parse_time(get("evidence_cutoff")) is None or parse_time(get("evidence_cutoff")) != parse_time(
                get("as_of")) or get("evidence_cutoff_source") != "decision":
            defects.append("a record with an observation needs a verified cutoff equal to as_of")

    # 6. Target.
    if "target_price" in data:
        target = get("target_price")
        if action not in ("buy", "sell") or not isinstance(observation, dict):
            defects.append("a target needs a buy or sell and a price observation")
        elif not (_is_number(observation.get("price")) and _is_number(target)
                  and target_is_consistent(action, target, observation["price"])):
            defects.append("target_price is on the wrong side of the observed price")
        if reasons or get("complete") is not True:
            defects.append("a target is published only on a complete record")

    # 7. Complete buy or sell.
    if get("complete") is True and action in ("buy", "sell"):
        if any(k not in data for k in (*_NUMERIC, "price_observation")):
            defects.append("a complete buy or sell needs target, confidence, horizon and observation")
        if not isinstance(instrument, dict) or instrument.get("identity") != "listed":
            defects.append("a complete buy or sell needs a listed instrument")
        reports = get("analyst_reports")
        selected = (get("settings") or {}).get("analysts") if isinstance(get("settings"), dict) else None
        run_analysts = diagnostics.get("run_analysts")
        if not (isinstance(reports, dict) and has_content(reports.get("market"))
                and isinstance(selected, list) and "market" in selected
                and isinstance(run_analysts, list) and "market" in run_analysts):
            defects.append("a complete buy or sell needs the market analyst and its report")

    # 7a. Plain Markdown: the raw HTML reasons of the report fields the record holds must be
    # report_reasons for its recorded selection (the run's saved analysts plus a caller's valid ones).
    reports = get("analyst_reports") if isinstance(get("analyst_reports"), dict) else {}
    settings = get("settings") if isinstance(get("settings"), dict) else {}
    run_analysts = diagnostics.get("run_analysts") if isinstance(diagnostics.get("run_analysts"), list) else []
    added = settings.get("analysts") if isinstance(settings.get("analysts"), list) else []
    selected = [key for key in ANALYST_REPORTS if key in run_analysts or key in added]
    market_gate = action in ("buy", "sell") and "market" not in run_analysts
    expected = {r for r in report_reasons({**reports, "final_trade_decision": text}, selected,
                                          market_gate=market_gate) if r.startswith("raw_html_in_report:")}
    known = [r for r in reasons if isinstance(r, str)]
    checked = {name for name, _ in ANALYST_REPORTS.values()} | {"final_trade_decision"}
    recorded = {r for r in known if r.startswith("raw_html_in_report:") and r.split(":", 1)[1] in checked}
    if expected - recorded:
        missing = ", ".join(sorted(expected - recorded))
        defects.append(f"a required field holds raw HTML without its reason ({missing})")
    if recorded - expected:
        extra = ", ".join(sorted(recorded - expected))
        defects.append(f"a raw_html_in_report reason names a field that is not required or has no raw HTML ({extra})")
    seen = {r.split(":", 1)[1] for r in known if r.startswith("raw_html_in_report:")}
    if any(f"empty_report:{name}" in known for name in seen):
        defects.append("a field has both an empty_report and a raw_html_in_report reason")

    # 8. Hold.
    if action == "hold" and "target_price" in data:
        defects.append("a hold cannot have a target_price")

    # 9. Official close.
    if get("official_close_checked") is not False:
        defects.append("official_close_checked must be present and false")

    # 10. Settings: only allowlisted keys with values that pass their grammar.
    if "settings" in data:
        settings = get("settings")
        clean, dropped, _, _ = allowlisted_settings(settings if isinstance(settings, dict) else None, None)
        if not isinstance(settings, dict) or dropped or clean != settings:
            defects.append("settings hold a key or value outside the allowlist")

    if defects:
        raise DecisionContractError("; ".join(defects))
