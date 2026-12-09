"""The supported list: the only tickers that can have a complete buy or sell.

A versioned, frozen list. A change to an entry needs a new ``LIST_VERSION``;
``tests/test_supported_securities.py`` pins the SHA-256 of the entries for each
version. Every entry starts on its verification date and ends on the review
expiry. Code reads the list only through ``active_list()``; tests on older
dates swap in a synthetic list there.

``issue_id`` is the primary-listing, venue-level FIGI (OpenFIGI ``figi`` of the
listing venue, not the composite or share-class FIGI).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date

from tradingagents.dataflows.symbols import normalize_symbol

LIST_VERSION = "2026-12-08.1"
ISSUE_TYPES = ("etf", "commodity_trust")

_DIRECTORY = ("Nasdaq Trader symbol directory nasdaqtraded.txt, file created 2026-12-08 14:03, "
              "retrieved 2026-12-08T19:17Z: listing exchange {exchange}")
_OPENFIGI = ("OpenFIGI API v3 /mapping, retrieved 2026-12-08T19:17Z: TICKER {ticker} micCode {mic} -> "
             "figi {figi} (exchCode {exch}); reverse ID_BB_GLOBAL lookup gives ticker {ticker}, exchCode {exch}")
_ISSUER = "Issuer product page {url}, retrieved 2026-12-08"


@dataclass(frozen=True)
class SecurityEntry:
    ticker: str
    issue_name: str
    issue_type: str
    venue: str              # ISO 10383 operating MIC of the primary listing
    venue_name: str
    currency: str
    issue_id: str           # venue-level FIGI of the primary listing
    issue_id_type: str
    valid_from: str         # inclusive, YYYY-MM-DD
    valid_to: str           # inclusive, YYYY-MM-DD
    sources: tuple[str, ...]
    verified_on: str

    def valid_on(self, day: date) -> bool:
        return date.fromisoformat(self.valid_from) <= day <= date.fromisoformat(self.valid_to)


@dataclass(frozen=True)
class SecurityList:
    version: str
    entries: tuple[SecurityEntry, ...]


def _entry(ticker, name, issue_type, venue, venue_name, figi, exchange, mic, exch, url) -> SecurityEntry:
    return SecurityEntry(
        ticker=ticker, issue_name=name, issue_type=issue_type, venue=venue, venue_name=venue_name,
        currency="USD", issue_id=figi, issue_id_type="FIGI",
        valid_from="2026-12-08", valid_to="2027-12-31",
        sources=(
            _DIRECTORY.format(exchange=exchange),
            _ISSUER.format(url=url),
            _OPENFIGI.format(ticker=ticker, mic=mic, figi=figi, exch=exch),
        ),
        verified_on="2026-12-08",
    )


_ARCA = ("ARCX", "NYSE Arca", "P (NYSE Arca)", "ARCX", "UP")
_NASDAQ_GM = ("XNAS", "Nasdaq Global Market", "Q (Nasdaq), market category G (Global Market)", "XNMS", "UQ")


def _listed(ticker, name, issue_type, venue, figi, url) -> SecurityEntry:
    mic, venue_name, exchange, query_mic, exch = venue
    return _entry(ticker, name, issue_type, mic, venue_name, figi, exchange, query_mic, exch, url)


PRODUCTION_LIST = SecurityList(LIST_VERSION, (
    _listed("SPY", "State Street SPDR S&P 500 ETF Trust", "etf", _ARCA, "BBG000BDTF76",
            "https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy"),
    _listed("IJR", "iShares Core S&P Small-Cap ETF", "etf", _ARCA, "BBG000BWCST0",
            "https://www.ishares.com/us/products/239774/ishares-core-sp-smallcap-etf"),
    _listed("EFA", "iShares MSCI EAFE ETF", "etf", _ARCA, "BBG000D2LV99",
            "https://www.ishares.com/us/products/239623/ishares-msci-eafe-etf"),
    _listed("EEM", "iShares MSCI Emerging Markets ETF", "etf", _ARCA, "BBG000M0P9K5",
            "https://www.ishares.com/us/products/239637/ishares-msci-emerging-markets-etf"),
    _listed("IYR", "iShares U.S. Real Estate ETF", "etf", _ARCA, "BBG000BXW8C8",
            "https://www.ishares.com/us/products/239520/ishares-us-real-estate-etf"),
    _listed("IEF", "iShares 7-10 Year Treasury Bond ETF", "etf", _NASDAQ_GM, "BBG000BHR508",
            "https://www.ishares.com/us/products/239456/ishares-710-year-treasury-bond-etf"),
    _listed("TLT", "iShares 20+ Year Treasury Bond ETF", "etf", _NASDAQ_GM, "BBG000BJL314",
            "https://www.ishares.com/us/products/239454/ishares-20-year-treasury-bond-etf"),
    _listed("LQD", "iShares iBoxx $ Investment Grade Corporate Bond ETF", "etf", _ARCA, "BBG000BBVCY4",
            "https://www.ishares.com/us/products/239566/ishares-iboxx-investment-grade-corporate-bond-etf"),
    _listed("GLD", "SPDR Gold Shares", "commodity_trust", _ARCA, "BBG000CRGBW9",
            "https://www.ssga.com/us/en/intermediary/etfs/spdr-gold-shares-gld"),
))

# Tests replace this for 1 test through a fixture; production code never does.
_ACTIVE_LIST: SecurityList = PRODUCTION_LIST


def active_list() -> SecurityList:
    return _ACTIVE_LIST


def entries_digest(security_list: SecurityList) -> str:
    """SHA-256 of the entries, to pin each version's content."""
    payload = json.dumps([asdict(e) for e in security_list.entries], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _as_date(value) -> date | None:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def find_entry(ticker, on_date) -> SecurityEntry | None:
    """The entry for ``ticker`` whose range holds ``on_date``, else ``None``."""
    day = _as_date(on_date)
    if day is None or not isinstance(ticker, str):
        return None
    for entry in active_list().entries:
        if entry.ticker == ticker and entry.valid_on(day):
            return entry
    return None


def instrument_status(ticker, asset_type, on_date) -> tuple[str, SecurityEntry | None]:
    """``(status, entry)``: ``asset_type_not_stock``, ``alias_conflict``, ``not_supported`` or ``listed``."""
    if asset_type != "stock":
        return "asset_type_not_stock", None
    ticker = str(ticker or "").upper()
    try:
        canonical = normalize_symbol(ticker)
    except Exception:  # noqa: BLE001 - an unreadable symbol cannot be proven
        return "alias_conflict", None
    if canonical != ticker:
        return "alias_conflict", None
    entry = find_entry(ticker, on_date)
    return ("listed", entry) if entry is not None else ("not_supported", None)


_IDENTITY = {"listed": "listed", "not_supported": "not_supported",
             "alias_conflict": "unproven", "asset_type_not_stock": "unproven"}


def instrument_object(ticker, asset_type, on_date) -> dict:
    """The record's ``instrument`` object, computed from the active list."""
    status, entry = instrument_status(ticker, asset_type, on_date)
    instrument = {"identity": _IDENTITY[status], "list_version": active_list().version,
                  "asset_type": asset_type if isinstance(asset_type, str) else str(asset_type)}
    if entry is not None:
        instrument.update(ticker=entry.ticker, issue_name=entry.issue_name, issue_type=entry.issue_type,
                          issue_id=entry.issue_id, venue=entry.venue, currency=entry.currency)
    return instrument
