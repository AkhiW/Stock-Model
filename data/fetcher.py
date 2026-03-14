from __future__ import annotations

# data/fetcher.py — all yfinance and FRED data pulls.
#
# Two public functions:
#   fetch_prices(tickers)      — one bulk yf.download call for all 500 tickers.
#   fetch_fundamentals(ticker) — per-ticker pull of all fundamental data, with
#                                retry logic and inter-call jitter.
#
# This module only fetches. Caching to disk is cache.py's job.
# If a fetch fails after all retries, FetchError is raised — the caller decides
# whether to fall back to cached data.

import logging
import random
import time
from typing import Any

import pandas as pd
import yfinance as yf

from config import (
    FETCH_BACKOFF_BASE,
    FETCH_JITTER_MAX,
    FETCH_JITTER_MIN,
    FETCH_RETRIES,
    PRICE_DOWNLOAD_PERIOD,
)

logger = logging.getLogger(__name__)


class FetchError(Exception):
    """Raised when a ticker fetch fails after all retries."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_prices(tickers: list[str]) -> pd.DataFrame:
    """Bulk OHLC price download for all tickers in one call.

    Returns a DataFrame with MultiIndex columns: (metric, ticker) where
    metric is one of High, Low, Close.

    Args:
        tickers: List of normalized ticker symbols.

    Returns:
        DataFrame with DatetimeIndex rows and MultiIndex (metric, ticker) columns.

    Raises:
        FetchError: If the download returns an empty result.
    """
    logger.info("Downloading prices for %d tickers (period=%s).", len(tickers), PRICE_DOWNLOAD_PERIOD)
    raw = yf.download(
        tickers,
        period=PRICE_DOWNLOAD_PERIOD,
        auto_adjust=True,
        progress=False,
    )

    if raw.empty:
        raise FetchError("yf.download returned empty DataFrame.")

    if isinstance(raw.columns, pd.MultiIndex):
        # Keep only High, Low, Close (drop Open, Volume if present).
        available = raw.columns.get_level_values(0).unique()
        keep = [m for m in ["High", "Low", "Close"] if m in available]
        prices: pd.DataFrame = raw[keep]
    else:
        # Single ticker edge case — build MultiIndex manually.
        prices = pd.DataFrame()
        for col in ["High", "Low", "Close"]:
            if col in raw.columns:
                prices[(col, tickers[0])] = raw[col]
        prices.columns = pd.MultiIndex.from_tuples(prices.columns)

    logger.info("Price download complete: %d rows, %d tickers.", len(prices),
                len(prices.columns.get_level_values(1).unique()))
    return prices


def fetch_fundamentals(ticker_symbol: str) -> dict[str, Any]:
    """Fetch all fundamental data for one ticker with retry and jitter.

    Pulls every yfinance attribute needed by the scoring model. Sleeps
    between 1.0–2.5 seconds after each successful call to avoid throttling.

    Args:
        ticker_symbol: Normalized ticker symbol (e.g. "AAPL").

    Returns:
        Dict with the following keys:
            income_stmt          — annual income statement (DataFrame)
            quarterly_income_stmt — quarterly income statement (DataFrame)
            balance_sheet        — annual balance sheet (DataFrame)
            cash_flow            — annual cash flow statement (DataFrame)
            quarterly_cash_flow  — quarterly cash flow statement (DataFrame)
            info                 — ticker metadata dict (marketCap, EV, sector, etc.)
            eps_revisions        — analyst estimate revision counts (DataFrame)
            eps_trend            — estimate trend over 4/8 weeks (DataFrame)
            earnings_history     — last 4 quarters actual vs estimated EPS (DataFrame)
            insider_transactions — Form 4 data, unfiltered (DataFrame)

    Raises:
        FetchError: If all retries are exhausted.
    """
    last_exc: Exception | None = None

    for attempt in range(FETCH_RETRIES):
        try:
            data = _pull_ticker(ticker_symbol)
            _jitter()
            return data
        except Exception as exc:
            last_exc = exc
            if attempt < FETCH_RETRIES - 1:
                backoff = FETCH_BACKOFF_BASE * (attempt + 1)
                logger.warning(
                    "Fetch attempt %d/%d failed for %s: %s. Retrying in %.0fs.",
                    attempt + 1,
                    FETCH_RETRIES,
                    ticker_symbol,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
            else:
                logger.error(
                    "All %d fetch attempts failed for %s: %s",
                    FETCH_RETRIES,
                    ticker_symbol,
                    exc,
                )

    raise FetchError(f"Failed to fetch {ticker_symbol} after {FETCH_RETRIES} attempts.") from last_exc


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _pull_ticker(ticker_symbol: str) -> dict[str, Any]:
    """Execute the actual yfinance calls for one ticker.

    Called by fetch_fundamentals inside the retry loop. All yfinance
    attribute accesses happen here so any throttling exception is caught
    cleanly by the retry wrapper.

    Args:
        ticker_symbol: Normalized ticker symbol.

    Returns:
        Dict of raw yfinance data (see fetch_fundamentals for key list).
    """
    t = yf.Ticker(ticker_symbol)

    return {
        "income_stmt":            _safe_df(t.income_stmt),
        "quarterly_income_stmt":  _safe_df(t.quarterly_income_stmt),
        "balance_sheet":          _safe_df(t.balance_sheet),
        "cash_flow":              _safe_df(t.cash_flow),
        "quarterly_cash_flow":    _safe_df(t.quarterly_cash_flow),
        "info":                   _safe_info(t.info),
        "eps_revisions":          _normalize_eps_revisions(_safe_df(t.eps_revisions)),
        "eps_trend":              _safe_df(t.eps_trend),
        "earnings_history":       _safe_df(t.earnings_history),
        "insider_transactions":   _safe_df(t.insider_transactions),
    }


def _safe_df(obj: Any) -> pd.DataFrame:
    """Return obj as a DataFrame, or an empty DataFrame if None or invalid.

    yfinance sometimes returns None for attributes when data is unavailable.
    Returning an empty DataFrame lets downstream code do `df.empty` checks
    rather than None checks everywhere.

    Args:
        obj: Value returned by a yfinance attribute.

    Returns:
        DataFrame, possibly empty.
    """
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    # Occasionally yfinance returns a Series — wrap it.
    if isinstance(obj, pd.Series):
        return obj.to_frame()
    return pd.DataFrame()


def _safe_info(obj: Any) -> dict[str, Any]:
    """Return obj as a dict, or an empty dict if None or invalid.

    Args:
        obj: Value returned by ticker.info.

    Returns:
        Dict, possibly empty.
    """
    if isinstance(obj, dict):
        return obj
    return {}


def _normalize_eps_revisions(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize eps_revisions column names to consistent camelCase.

    yfinance returns 'downLast7Days' (capital D) but all other revision
    columns use lowercase 'd'. Rename so downstream code can use a single
    consistent key 'downLast7days'.

    Args:
        df: Raw eps_revisions DataFrame from yfinance.

    Returns:
        DataFrame with normalized column names.
    """
    if df.empty:
        return df
    return df.rename(columns={"downLast7Days": "downLast7days"})


def _jitter() -> None:
    """Sleep for a random duration between FETCH_JITTER_MIN and FETCH_JITTER_MAX.

    Called after every successful per-ticker fetch to stay within Yahoo
    Finance's soft rate limits.
    """
    duration = random.uniform(FETCH_JITTER_MIN, FETCH_JITTER_MAX)
    time.sleep(duration)
