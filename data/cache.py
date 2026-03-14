from __future__ import annotations

# data/cache.py — read and write per-ticker fundamental data to local storage.
#
# Layout under storage/raw_cache/:
#   <TICKER>/
#     income_stmt.parquet
#     quarterly_income_stmt.parquet
#     balance_sheet.parquet
#     cash_flow.parquet
#     quarterly_cash_flow.parquet
#     eps_revisions.parquet
#     eps_trend.parquet
#     earnings_history.parquet
#     insider_transactions.parquet
#     info.json
#     fetched_at.txt        ← ISO timestamp, used for staleness checks
#
# Prices are a single DataFrame covering all tickers — stored separately as
# storage/prices.parquet rather than per-ticker.

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import RAW_CACHE_DIR, STALENESS_DAYS, STORAGE_DIR

logger = logging.getLogger(__name__)

# Keys that are DataFrames (stored as parquet).
_DF_KEYS: list[str] = [
    "income_stmt",
    "quarterly_income_stmt",
    "balance_sheet",
    "cash_flow",
    "quarterly_cash_flow",
    "eps_revisions",
    "eps_trend",
    "earnings_history",
    "insider_transactions",
]

PRICES_PATH: Path = STORAGE_DIR / "prices.parquet"


# ---------------------------------------------------------------------------
# Per-ticker fundamental cache
# ---------------------------------------------------------------------------

def write_fundamentals(ticker: str, data: dict[str, Any]) -> None:
    """Persist a ticker's fundamental data dict to disk.

    Writes each DataFrame as a parquet file and info as JSON.
    Stamps fetched_at with the current UTC time.

    Args:
        ticker: Normalized ticker symbol (e.g. "AAPL").
        data:   Dict returned by fetcher.fetch_fundamentals().
    """
    ticker_dir = _ticker_dir(ticker)
    ticker_dir.mkdir(parents=True, exist_ok=True)

    for key in _DF_KEYS:
        df: pd.DataFrame = data.get(key, pd.DataFrame())
        path = ticker_dir / f"{key}.parquet"
        if not df.empty:
            df.to_parquet(path)
        elif path.exists():
            # Keep existing file rather than overwriting with empty data.
            logger.debug("Skipping empty %s for %s — keeping existing file.", key, ticker)

    info_path = ticker_dir / "info.json"
    info: dict[str, Any] = data.get("info", {})
    with info_path.open("w") as f:
        json.dump(info, f)

    ts_path = ticker_dir / "fetched_at.txt"
    ts_path.write_text(datetime.now(timezone.utc).isoformat())

    logger.debug("Cached fundamentals for %s.", ticker)


def read_fundamentals(ticker: str) -> tuple[dict[str, Any] | None, bool]:
    """Load a ticker's fundamental data from disk.

    Args:
        ticker: Normalized ticker symbol.

    Returns:
        Tuple of:
            data    — dict with same keys as fetcher output, or None if no cache.
            stale   — True if cached data is older than STALENESS_DAYS.
    """
    ticker_dir = _ticker_dir(ticker)
    ts_path = ticker_dir / "fetched_at.txt"

    if not ts_path.exists():
        return None, False  # No cache at all.

    stale = _is_stale(ts_path)
    if stale:
        logger.warning("Cached data for %s is stale (>%d days old).", ticker, STALENESS_DAYS)

    data: dict[str, Any] = {}

    for key in _DF_KEYS:
        path = ticker_dir / f"{key}.parquet"
        if path.exists():
            data[key] = pd.read_parquet(path)
        else:
            data[key] = pd.DataFrame()

    info_path = ticker_dir / "info.json"
    if info_path.exists():
        with info_path.open() as f:
            data["info"] = json.load(f)
    else:
        data["info"] = {}

    return data, stale


def has_cache(ticker: str) -> bool:
    """Return True if any cached data exists for this ticker.

    Args:
        ticker: Normalized ticker symbol.

    Returns:
        True if fetched_at.txt exists (data was written at least once).
    """
    return (_ticker_dir(ticker) / "fetched_at.txt").exists()


# ---------------------------------------------------------------------------
# Prices cache (single file for all tickers)
# ---------------------------------------------------------------------------

def write_prices(prices: pd.DataFrame) -> None:
    """Persist the bulk price DataFrame to disk.

    Handles both single-level (legacy Close-only) and MultiIndex (OHLC) formats.

    Args:
        prices: DataFrame with dates as index. Columns are either ticker symbols
                (legacy) or MultiIndex (metric, ticker) for OHLC.
    """
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(PRICES_PATH)
    n_tickers = (len(prices.columns.get_level_values(1).unique())
                 if isinstance(prices.columns, pd.MultiIndex)
                 else len(prices.columns))
    logger.info("Saved prices to %s (%d rows, %d tickers).", PRICES_PATH, len(prices), n_tickers)


def read_prices() -> pd.DataFrame | None:
    """Load the bulk price DataFrame from disk.

    Returns:
        DataFrame (possibly MultiIndex columns for OHLC), or None if no cache.
    """
    if not PRICES_PATH.exists():
        return None
    return pd.read_parquet(PRICES_PATH)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ticker_dir(ticker: str) -> Path:
    """Return the cache directory path for a given ticker.

    Args:
        ticker: Normalized ticker symbol.

    Returns:
        Path to the ticker's subdirectory under RAW_CACHE_DIR.
    """
    return RAW_CACHE_DIR / ticker


def _is_stale(ts_path: Path) -> bool:
    """Check whether a fetched_at timestamp is beyond the staleness threshold.

    Args:
        ts_path: Path to the fetched_at.txt file.

    Returns:
        True if older than STALENESS_DAYS.
    """
    raw = ts_path.read_text().strip()
    fetched_at = datetime.fromisoformat(raw)
    age = datetime.now(timezone.utc) - fetched_at
    return age.days >= STALENESS_DAYS
