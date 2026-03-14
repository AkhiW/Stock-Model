# data/sp500.py — fetch and manage the S&P 500 constituent list.
#
# Every Sunday run calls get_sp500_tickers(). It:
#   1. Loads the previously saved list from disk (if any).
#   2. Fetches the live list from Wikipedia.
#   3. Detects additions / removals.
#   4. Saves the new list to disk.
#   5. Returns the current tickers and the change summary.

import json
import logging
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from config import STORAGE_DIR, TICKER_NORMALIZE

logger = logging.getLogger(__name__)

WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Stored as a simple JSON list — no need for parquet for 500 strings.
_SP500_STORE: Path = STORAGE_DIR / "sp500_tickers.json"


def get_sp500_tickers() -> tuple[list[str], dict[str, list[str]]]:
    """Main entry point. Refresh the constituent list and persist it.

    Loads the previous list, fetches the live list from Wikipedia,
    diffs them, saves the new list, and returns both.

    Returns:
        Tuple of:
            - current: sorted list of normalized ticker symbols.
            - changes: dict with keys "added" and "removed".
    """
    previous = _load_stored()
    current = _fetch_from_wikipedia()
    changes = _detect_changes(previous, current)

    if changes["added"]:
        logger.info("S&P 500 additions: %s", changes["added"])
    if changes["removed"]:
        logger.info("S&P 500 removals: %s", changes["removed"])
    if not changes["added"] and not changes["removed"]:
        logger.info("S&P 500 constituent list unchanged.")

    _save(current)
    return current, changes


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fetch_from_wikipedia() -> list[str]:
    """Fetch the live S&P 500 list from Wikipedia and normalize tickers.

    Returns:
        Sorted list of normalized ticker symbols.
    """
    req = Request(WIKIPEDIA_URL, headers={"User-Agent": "StockScorer/1.0"})
    html = urlopen(req, timeout=30).read().decode("utf-8")
    tables = pd.read_html(StringIO(html))
    sp500_table = tables[0]  # first table is always the constituent list
    raw_tickers: list[str] = sp500_table["Symbol"].tolist()
    normalized = [_normalize(t) for t in raw_tickers]
    logger.info("Fetched %d S&P 500 tickers from Wikipedia.", len(normalized))
    return sorted(normalized)


def _load_stored() -> list[str]:
    """Load the previously saved ticker list from disk.

    Returns:
        Sorted list of tickers from last run, or empty list on first run.
    """
    if not _SP500_STORE.exists():
        logger.info("No stored S&P 500 list found — first run.")
        return []
    with _SP500_STORE.open() as f:
        tickers: list[str] = json.load(f)
    logger.info("Loaded %d tickers from stored list.", len(tickers))
    return tickers


def _save(tickers: list[str]) -> None:
    """Persist the current ticker list to disk, overwriting the previous one.

    Args:
        tickers: Sorted list of normalized ticker symbols.
    """
    _SP500_STORE.parent.mkdir(parents=True, exist_ok=True)
    with _SP500_STORE.open("w") as f:
        json.dump(tickers, f, indent=2)
    logger.info("Saved %d tickers to %s.", len(tickers), _SP500_STORE)


def _detect_changes(
    previous: list[str],
    current: list[str],
) -> dict[str, list[str]]:
    """Compare two constituent lists and return additions and removals.

    Args:
        previous: Ticker list from the prior run.
        current:  Ticker list just fetched from Wikipedia.

    Returns:
        Dict with keys "added" and "removed", each a sorted list of tickers.
    """
    prev_set = set(previous)
    curr_set = set(current)
    return {
        "added":   sorted(curr_set - prev_set),
        "removed": sorted(prev_set - curr_set),
    }


def _normalize(ticker: str) -> str:
    """Convert dot notation to dash notation for yfinance compatibility.

    Args:
        ticker: Raw ticker string (e.g. "BRK.B").

    Returns:
        Normalized ticker string (e.g. "BRK-B").
    """
    return TICKER_NORMALIZE.get(ticker, ticker)
