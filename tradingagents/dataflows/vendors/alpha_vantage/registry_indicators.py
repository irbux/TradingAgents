"""Registry-driven indicator window for the Alpha Vantage vendor.

Ported from BichengWang/TradingAgents commit 2dbd6d0e (PR #40), where this
logic replaced the body of ``alpha_vantage_indicator.get_indicator``. Here it
is an additive module: ``vendors/alpha_vantage/indicator.py`` keeps its v0.7.1
code, and the router sends ``get_indicators`` to :func:`get_indicator`.

The v0.7.1 error contract applies: a name this vendor does not serve raises
``NoMarketDataError``, so the router can try the next configured vendor.
"""

from __future__ import annotations

import logging
from datetime import datetime

from dateutil.relativedelta import relativedelta

from tradingagents.dataflows.errors import NoMarketDataError, VendorError
from tradingagents.dataflows.indicator_registry import INDICATORS, effective_params
from tradingagents.dataflows.vendors.alpha_vantage.common import _make_api_request

logger = logging.getLogger(__name__)

# v0.7.1 sent the close series for every price-based indicator, whatever the
# caller passed. A different series would silently turn close_50_sma into an
# average of opening prices, so the caller's series_type is not used.
_SERIES_TYPE = "close"


def served_names() -> list[str]:
    """The registry names that Alpha Vantage can serve."""
    return [name for name, spec in INDICATORS.items() if spec.av_function is not None]


def get_indicator(
    symbol: str,
    indicator: str,
    as_of_date: str,
    look_back_days: int,
    interval: str = "daily",
    time_period: int = 14,
    series_type: str = "close",
) -> str:
    """Return Alpha Vantage values of one registry indicator over a time window.

    Args:
        symbol: ticker symbol of the company
        indicator: registry name of the technical indicator
        as_of_date: The current trading date you are trading on, YYYY-mm-dd
        look_back_days: how many days to look back
        interval: Time interval (daily, weekly, monthly)
        time_period: Kept for signature parity with the v0.7.1 function. The
            window comes from the registry and the ``indicator_params`` config.
        series_type: Kept for signature parity with the v0.7.1 function and
            ignored: every price-based indicator reads the close series, as in
            v0.7.1.

    Returns:
        String containing indicator values and description
    """
    spec = INDICATORS.get(indicator)
    if spec is None or spec.av_function is None:
        # A vendor error, not a caller error: another vendor may compute it, and
        # the router decides. yfinance rejects a name nobody serves.
        raise NoMarketDataError(
            symbol, symbol,
            f"Alpha Vantage does not serve {indicator}; it serves {served_names()}",
        )

    as_of_dt = datetime.strptime(as_of_date, "%Y-%m-%d")
    before = as_of_dt - relativedelta(days=look_back_days)

    try:
        params = {
            "symbol": symbol,
            "interval": interval,
        }
        if spec.av_takes_window:
            params["time_period"] = str(effective_params(indicator)["window"])
        params.update(spec.av_fixed_params)
        if spec.av_series_type:
            if series_type != _SERIES_TYPE:
                logger.debug(
                    "Ignoring series_type=%r for %s; it always reads %r",
                    series_type, indicator, _SERIES_TYPE,
                )
            params["series_type"] = _SERIES_TYPE
        params["datatype"] = "csv"

        data = _make_api_request(spec.av_function, params)

        lines = data.strip().split("\n")
        if len(lines) < 2:
            return f"Error: No data returned for {indicator}"

        header = [col.strip() for col in lines[0].split(",")]
        try:
            date_col_idx = header.index("time")
        except ValueError:
            return f"Error: 'time' column not found in data for {indicator}. Available columns: {header}"

        if not spec.av_column:
            # Default to the second column if no specific mapping exists
            value_col_idx = 1
        else:
            try:
                value_col_idx = header.index(spec.av_column)
            except ValueError:
                return f"Error: Column '{spec.av_column}' not found for indicator '{indicator}'. Available columns: {header}"

        result_data = []
        for line in lines[1:]:
            if not line.strip():
                continue
            values = line.split(",")
            if len(values) > value_col_idx:
                try:
                    date_str = values[date_col_idx].strip()
                    date_dt = datetime.strptime(date_str, "%Y-%m-%d")

                    if before <= date_dt <= as_of_dt:
                        value = values[value_col_idx].strip()
                        result_data.append((date_dt, value))
                except (ValueError, IndexError):
                    continue

        result_data.sort(key=lambda x: x[0])

        ind_string = ""
        for date_dt, value in result_data:
            ind_string += f"{date_dt.strftime('%Y-%m-%d')}: {value}\n"

        if not ind_string:
            ind_string = "No data available for the specified date range.\n"

        return (
            f"## {indicator.upper()} values from {before.strftime('%Y-%m-%d')} to {as_of_date}:\n\n"
            + ind_string
            + "\n\n"
            + spec.description
        )

    except VendorError:
        # Unavailable vendor, throttle, or missing key. Let it propagate so the
        # router falls back to a vendor that can, instead of returning the
        # failure as a successful-looking string.
        raise
    except Exception as e:
        logger.warning("Alpha Vantage indicator %s failed: %s", indicator, e)
        raise NoMarketDataError(symbol, symbol, f"{indicator} unavailable: {e}") from e
