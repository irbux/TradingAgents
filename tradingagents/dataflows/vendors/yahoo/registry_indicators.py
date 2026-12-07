"""Registry-driven indicator window for the yfinance vendor.

Ported from BichengWang/TradingAgents commit 2dbd6d0e (PR #40), where this
logic replaced ``get_stock_stats_indicators_window`` in ``y_finance.py``. Here
it is an additive module: ``vendors/yahoo/market.py`` keeps its v0.7.1 code,
and the router sends ``get_indicators`` to :func:`get_indicator_window`.

For the indicators v0.7.1 already offered, with default config, the output is
byte-identical to ``market.get_stock_stats_indicators_window``;
``tests/test_indicator_legacy_parity.py`` checks this.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Annotated

from dateutil.relativedelta import relativedelta

from tradingagents.dataflows import indicator_custom
from tradingagents.dataflows.errors import NoMarketDataError, VendorError
from tradingagents.dataflows.indicator_registry import (
    IndicatorSpec,
    effective_params,
    get_spec,
    resolve_column,
)
from tradingagents.dataflows.vendors.yahoo import market as yahoo_market

logger = logging.getLogger(__name__)

_NOT_A_TRADING_DAY = "N/A: Not a trading day (weekend or holiday)"


def _scaled(value: str, scale: float) -> str:
    """Apply ``scale`` to a numeric reading; leave "N/A" and other text alone."""
    if scale == 1.0:
        return value
    try:
        return str(float(value) * scale)
    except (TypeError, ValueError):
        return value


def _render_window(values: dict[str, str], as_of_dt: datetime, before: datetime) -> str:
    """One line per calendar day from ``as_of_dt`` back to ``before``."""
    ind_string = ""
    current_dt = as_of_dt
    while current_dt >= before:
        date_str = current_dt.strftime("%Y-%m-%d")
        ind_string += f"{date_str}: {values.get(date_str, _NOT_A_TRADING_DAY)}\n"
        current_dt = current_dt - relativedelta(days=1)
    return ind_string


def _custom_block(symbol: str, spec: IndicatorSpec, params: dict, as_of_date: str) -> str:
    """The tiered block of a custom indicator that is not a daily window."""
    if spec.custom == "supertrend":
        snapshots = indicator_custom.supertrend_by_timeframe(
            yahoo_market.load_ohlcv(symbol, as_of_date), as_of_date, window=params["window"]
        )
        return (
            indicator_custom.format_supertrend_block(snapshots, window=params["window"])
            + "\n\n"
            + spec.description
        )
    raise ValueError(f"Indicator {spec.name} has no custom computation {spec.custom!r}")


def _obv_values(symbol: str, as_of_date: str) -> dict[str, str]:
    obv = indicator_custom.compute_obv(yahoo_market.load_ohlcv(symbol, as_of_date))
    return {date.strftime("%Y-%m-%d"): str(float(value)) for date, value in obv.items()}


def _stockstats_window(
    symbol: str,
    spec: IndicatorSpec,
    column: str,
    as_of_date: str,
    as_of_dt: datetime,
    before: datetime,
) -> str:
    """The v0.7.1 bulk read with its per-day fallback, for one stockstats column."""
    try:
        values = yahoo_market._get_stock_stats_bulk(symbol, column, as_of_date)
        values = {d: _scaled(v, spec.scale) for d, v in values.items()}
        return _render_window(values, as_of_dt, before)
    except VendorError:
        raise  # Unknown/delisted symbol — let the router emit the sentinel
    except Exception as e:
        logger.warning("Bulk stockstats fetch failed, falling back per-day: %s", e)
        ind_string = ""
        day = as_of_dt
        while day >= before:
            value = yahoo_market.get_stockstats_indicator(
                symbol, column, day.strftime("%Y-%m-%d")
            )
            ind_string += f"{day.strftime('%Y-%m-%d')}: {_scaled(value, spec.scale)}\n"
            day = day - relativedelta(days=1)
        return ind_string


def get_indicator_window(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    as_of_date: Annotated[str, "The current trading date you are trading on, YYYY-mm-dd"],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:
    """Report one registry indicator over the look-back window, from yfinance OHLCV.

    An unknown name raises ``ValueError`` (the tool turns it into text). A
    ``VendorError`` passes through to the router. Any other failure of a
    custom computation becomes ``NoMarketDataError``, so the run continues.
    """
    spec = get_spec(indicator)  # unknown names raise ValueError
    params = effective_params(indicator)  # spec defaults + config overrides

    if spec.custom is not None and spec.custom != "obv":
        try:
            return _custom_block(symbol, spec, params, as_of_date)
        except VendorError:
            raise
        except Exception as e:
            raise NoMarketDataError(
                symbol, symbol, f"{indicator} could not be computed for {as_of_date}: {e}"
            ) from e

    as_of_dt = datetime.strptime(as_of_date, "%Y-%m-%d")
    before = as_of_dt - relativedelta(days=look_back_days)

    if spec.custom == "obv":
        # OBV is computed from OHLCV (not a stockstats handler) but reads like
        # any daily series, so it renders through the same window.
        try:
            ind_string = _render_window(_obv_values(symbol, as_of_date), as_of_dt, before)
        except VendorError:
            raise
        except Exception as e:
            raise NoMarketDataError(
                symbol, symbol, f"{indicator} could not be computed for {as_of_date}: {e}"
            ) from e
    else:
        column = resolve_column(indicator, params)
        ind_string = _stockstats_window(symbol, spec, column, as_of_date, as_of_dt, before)

    # Show effective params in the header only when they differ from the
    # defaults, so unconfigured output stays byte-identical.
    label = indicator
    if params and params != spec.default_params:
        label += " (" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")"

    return (
        f"## {label} values from {before.strftime('%Y-%m-%d')} to {as_of_date}:\n\n"
        + ind_string
        + "\n\n"
        + spec.description
    )
