from __future__ import annotations

# run_weekly.py — main entry point for the Sunday weekly run.
#
# Orchestrates the full pipeline:
#   1.  Fetch S&P 500 constituent list (detect additions/removals)
#   2.  Pull macro data (FRED) → compute active cluster weights
#   3.  Bulk price download (all 500 tickers, one call)
#   4.  Per-ticker fundamental fetch (throttled, with cache fallback)
#   5.  Abort if > 20% of tickers fail data fetch
#   6.  Score all eligible tickers (two-pass: sector distributions → weighted scores)
#   7.  Select top 5
#   8.  Generate analyst memos via Claude API
#   9.  Send weekly email
#   10. Append scores to rolling scores.parquet
#   11. Update per-ticker EPS surprise history

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from config import (
    FETCH_FAILURE_ABORT_FRACTION,
    FINANCIAL_SECTORS,
    PAPER_DRY_RUN,
    PAPER_ORDER_WAIT_SEC,
    PORTFOLIO_EQUITY,
    QUALITATIVE_SHORTLIST_SIZE,
    SCORES_PATH,
    STALENESS_DAYS,
    STORAGE_DIR,
    SURPRISE_HISTORY_DIR,
    WATCHLIST_DROPOUT_RANK,
    WATCHLIST_DROPOUT_WEEKS,
    WATCHLIST_EXPIRY_WEEKS,
    WATCHLIST_PATH,
)
from data.cache import (
    has_cache,
    read_fundamentals,
    read_prices,
    write_fundamentals,
    write_prices,
)
from data.fetcher import FetchError, fetch_fundamentals, fetch_prices
from data.sp500 import get_sp500_tickers
from scoring.entry_signals import classify_entry, compute_price_target, compute_active_stop
from scoring.macro import get_macro_weights
from scoring.position_sizing import compute_position_sizes, should_add_to_position
from scoring.qualitative import apply_qualitative_modifiers
from scoring.scorer import build_sector_data, score_all_tickers, select_top_n

# Output modules — built next; imported here so failures surface clearly.
from output.memo import generate_memos
from output.email_sender import send_weekly_email, send_alert_email
from broker.paper_client import (
    get_equity as paper_get_equity,
    get_positions as paper_get_positions,
    place_order as paper_place_order,
    get_order as paper_get_order,
    PaperAPIError,
)

logger = logging.getLogger(__name__)

# Maximum EPS surprise observations to keep per ticker in surprise_history.
_SURPRISE_HISTORY_MAX = 20


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full weekly stock scoring pipeline."""
    load_dotenv()
    _setup_logging()
    run_start = datetime.now(timezone.utc)
    logger.info("=" * 60)
    logger.info("Weekly run starting at %s", run_start.isoformat())
    logger.info("=" * 60)

    try:
        _run_pipeline()
    except Exception as exc:
        logger.critical("Unhandled exception in pipeline: %s", exc, exc_info=True)
        try:
            send_alert_email(subject="Weekly run CRASHED", body=str(exc))
        except Exception:
            pass
        sys.exit(1)

    elapsed = (datetime.now(timezone.utc) - run_start).seconds // 60
    logger.info("Weekly run complete in ~%d minutes.", elapsed)


def _run_pipeline() -> None:
    """Inner pipeline — all steps in order."""

    # ------------------------------------------------------------------
    # Step 1 — S&P 500 constituent list
    # ------------------------------------------------------------------
    logger.info("Step 1: Fetching S&P 500 constituent list.")
    tickers, changes = get_sp500_tickers()
    if changes["added"] or changes["removed"]:
        logger.info("Index changes — added: %s  removed: %s",
                    changes["added"], changes["removed"])

    # ------------------------------------------------------------------
    # Step 2 — Macro overlay
    # ------------------------------------------------------------------
    logger.info("Step 2: Computing macro overlay weights.")
    weights, regime = get_macro_weights()
    logger.info("Active regime: %s", regime)

    # ------------------------------------------------------------------
    # Step 3 — Bulk price download
    # ------------------------------------------------------------------
    logger.info("Step 3: Bulk price download (%d tickers).", len(tickers))
    prices = _fetch_prices(tickers)

    # ------------------------------------------------------------------
    # Step 4 — Per-ticker fundamental fetch
    # ------------------------------------------------------------------
    logger.info("Step 4: Fetching fundamentals (throttled).")
    all_data, fetch_failures = _fetch_all_fundamentals(tickers)

    # ------------------------------------------------------------------
    # Step 5 — Abort check
    # ------------------------------------------------------------------
    failure_rate = len(fetch_failures) / len(tickers) if tickers else 0.0
    logger.info(
        "Fetch complete: %d ok, %d failed (%.1f%%).",
        len(all_data), len(fetch_failures), failure_rate * 100,
    )
    if failure_rate > FETCH_FAILURE_ABORT_FRACTION:
        msg = (
            f"Fetch failure rate {failure_rate:.1%} exceeds "
            f"{FETCH_FAILURE_ABORT_FRACTION:.0%} threshold. Aborting run."
        )
        logger.critical(msg)
        send_alert_email(subject="Weekly run ABORTED — high fetch failure rate", body=msg)
        return

    # ------------------------------------------------------------------
    # Step 6 — Score all tickers
    # ------------------------------------------------------------------
    logger.info("Step 6: Scoring all eligible tickers.")
    scores_df = score_all_tickers(tickers, all_data, prices, weights)

    if scores_df.empty:
        logger.critical("Scoring produced no results. Aborting.")
        send_alert_email(subject="Weekly run ABORTED — scoring returned empty",
                         body="score_all_tickers() returned an empty DataFrame.")
        return

    # ------------------------------------------------------------------
    # Step 7a — Top 25 shortlist
    # ------------------------------------------------------------------
    logger.info("Step 7a: Selecting top %d shortlist.", QUALITATIVE_SHORTLIST_SIZE)
    eligible = [t for t in tickers if t in all_data]
    sector_data = build_sector_data(eligible, all_data, prices)
    top25 = select_top_n(
        scores_df, all_data, sector_data, prices, weights, regime,
        n=QUALITATIVE_SHORTLIST_SIZE,
    )
    logger.info("Shortlisted tickers: %s", [s["ticker"] for s in top25])

    # ------------------------------------------------------------------
    # Step 7b — Qualitative modifier
    # ------------------------------------------------------------------
    logger.info("Step 7b: Running qualitative analysis on shortlist.")
    try:
        adjusted_stocks = apply_qualitative_modifiers(top25, all_data)
    except Exception as exc:
        logger.error(
            "Qualitative step failed entirely: %s. Using pure quant ranking.", exc
        )
        adjusted_stocks = top25  # Fall back to quant-only

    # Select final top 5 from adjusted rankings
    top5 = adjusted_stocks[:5]
    logger.info("Final top 5 tickers: %s", [s["ticker"] for s in top5])

    # Merge qualitative data back into scores_df for persistence
    qual_updates = {
        s["ticker"]: {
            "qual_modifier": s.get("qual_modifier", 0.0),
            "qual_confidence": s.get("qual_confidence", ""),
            "qual_rationale": s.get("qual_rationale", ""),
            "adjusted_score": s.get("adjusted_score", s.get("final_score")),
        }
        for s in adjusted_stocks
    }
    for col in ["qual_modifier", "qual_confidence", "qual_rationale", "adjusted_score"]:
        scores_df[col] = scores_df["ticker"].map(
            lambda t, c=col: qual_updates.get(t, {}).get(c)
        )

    # ------------------------------------------------------------------
    # Step 7c — Entry timing classification + price targets
    # ------------------------------------------------------------------
    logger.info("Step 7c: Entry timing classification and price targets.")
    sector_medians = _compute_sector_medians(all_data)

    for stock in top5:
        ticker = stock["ticker"]
        info = all_data.get(ticker, {}).get("info", {})
        sector = stock.get("sector", "Unknown")

        # Get per-ticker OHLC prices
        ticker_ohlc = _get_ticker_ohlc(ticker, prices)

        # Entry classification
        entry = classify_entry(ticker, ticker_ohlc)
        stock.update(entry)

        # Price target
        current_price = entry["indicators"].get("price", 0)
        is_financial = sector in FINANCIAL_SECTORS
        target = compute_price_target(
            info,
            sector_medians.get(sector, {}).get("pe", 20.0),
            stock.get("final_score", 7.0),
            current_price,
            sector_medians.get(sector, {}).get("ev_ebitda"),
            sector_medians.get(sector, {}).get("pb"),
            is_financial,
        )
        stock["price_target"] = target

    # ------------------------------------------------------------------
    # Step 7d — Position sizing (live equity from Paper API)
    # ------------------------------------------------------------------
    logger.info("Step 7d: Computing position sizes.")

    # Fetch live portfolio equity from Paper; fall back to config constant.
    try:
        portfolio_equity = paper_get_equity()
        existing_positions = paper_get_positions()
        held_tickers = {p.get("symbol") for p in existing_positions if p.get("symbol")}
        logger.info("Paper: $%.2f equity, %d existing positions.", portfolio_equity, len(existing_positions))
    except Exception as exc:
        logger.warning("Paper API unavailable (%s). Using config PORTFOLIO_EQUITY.", exc)
        portfolio_equity = PORTFOLIO_EQUITY
        held_tickers = set()

    top5_tickers = [s["ticker"] for s in top5]
    classifications = {s["ticker"]: s.get("classification", "Watch Zone") for s in top5}

    sizing_input = []
    for stock in top5:
        ticker = stock["ticker"]
        # Skip stocks we already hold — unless they still qualify for adding.
        if ticker in held_tickers:
            if not should_add_to_position(ticker, top5_tickers, classifications):
                logger.info("Skipping %s — already held, does not qualify for add.", ticker)
                continue
            logger.info("%s already held but qualifies for add (top 5 + Buy Now).", ticker)
        sizing_input.append({
            "ticker": ticker,
            "score": stock.get("final_score", 7.0),
            "classification": stock.get("classification", "Watch Zone"),
            "entry_price": stock.get("indicators", {}).get("price", 0),
            "initial_stop": stock.get("initial_stop", 0),
            "initial_stop_flag": stock.get("initial_stop_flag"),
            "sector": stock.get("sector", "Unknown"),
        })

    position_sizes = compute_position_sizes(sizing_input, portfolio_equity, regime)

    # Merge sizing back into stock dicts
    sizing_map = {s["ticker"]: s for s in position_sizes}
    for stock in top5:
        ps = sizing_map.get(stock["ticker"], {})
        stock["position_sizing"] = ps

    buy_now_count = sum(1 for s in position_sizes if s["shares"] > 0)
    logger.info("Position sizing complete. Buy Now: %d positions.", buy_now_count)

    # ------------------------------------------------------------------
    # Step 7d.2 — Submit Buy Now orders to Paper
    # ------------------------------------------------------------------
    if buy_now_count > 0:
        logger.info("Step 7d.2: Submitting %d Buy Now orders to Paper.", buy_now_count)
        _submit_paper_orders(position_sizes, top5)

    # ------------------------------------------------------------------
    # Step 7e — Update watchlist
    # ------------------------------------------------------------------
    logger.info("Step 7e: Updating watchlist.")
    _update_watchlist(top5, scores_df, prices, changes.get("removed", []))

    # ------------------------------------------------------------------
    # Step 8 — Analyst memos
    # ------------------------------------------------------------------
    logger.info("Step 8: Generating analyst memos via Claude API.")
    memos = generate_memos(top5)

    # ------------------------------------------------------------------
    # Step 9 — Email
    # ------------------------------------------------------------------
    logger.info("Step 9: Sending weekly email.")
    send_weekly_email(top5=top5, memos=memos, scores_df=scores_df, regime=regime)

    # ------------------------------------------------------------------
    # Step 10 — Persist scores
    # ------------------------------------------------------------------
    logger.info("Step 10: Appending scores to %s.", SCORES_PATH)
    _append_scores(scores_df)

    # ------------------------------------------------------------------
    # Step 11 — Update EPS surprise history
    # ------------------------------------------------------------------
    logger.info("Step 11: Updating EPS surprise history.")
    _update_surprise_histories(all_data)


# ---------------------------------------------------------------------------
# Step helpers
# ---------------------------------------------------------------------------

def _fetch_prices(tickers: list[str]) -> pd.DataFrame:
    """Fetch bulk prices, falling back to cache on failure.

    Args:
        tickers: Full list of S&P 500 tickers.

    Returns:
        Prices DataFrame, or empty DataFrame if both live fetch and cache fail.
    """
    try:
        prices = fetch_prices(tickers)
        write_prices(prices)
        return prices
    except Exception as exc:
        logger.error("Bulk price download failed: %s. Trying cache.", exc)
        cached = read_prices()
        if cached is not None:
            logger.warning("Using cached prices (may be stale).")
            return cached
        logger.critical("No cached prices available. Momentum scores will be None.")
        return pd.DataFrame()


def _fetch_all_fundamentals(
    tickers: list[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Fetch fundamentals for every ticker with cache fallback on failure.

    For each ticker:
      - Attempts live fetch; on success writes to cache.
      - On FetchError: falls back to cached data (marks _stale if > STALENESS_DAYS old).
      - If no cache exists either: ticker is excluded from all_data.

    Args:
        tickers: Full S&P 500 ticker list.

    Returns:
        Tuple of:
            all_data      — dict of ticker → data dict (only tickers with any data).
            fetch_failures — list of tickers where live fetch failed.
    """
    all_data: dict[str, dict[str, Any]] = {}
    fetch_failures: list[str] = []
    total = len(tickers)

    for i, ticker in enumerate(tickers, 1):
        if i % 50 == 0 or i == total:
            logger.info("  Fetching %d / %d ...", i, total)

        try:
            data = fetch_fundamentals(ticker)
            write_fundamentals(ticker, data)
            data["_stale"] = False
            all_data[ticker] = data

        except FetchError as exc:
            logger.error("Fetch failed for %s: %s", ticker, exc)
            fetch_failures.append(ticker)

            cached, stale = read_fundamentals(ticker)
            if cached is not None:
                if stale:
                    logger.warning(
                        "Using stale cache for %s (>%d days old).", ticker, STALENESS_DAYS
                    )
                else:
                    logger.info("Using cached data for %s.", ticker)
                cached["_stale"] = stale
                all_data[ticker] = cached
            else:
                logger.warning("No cache for %s — excluded from scoring.", ticker)

        except Exception as exc:
            # Unexpected error — treat as fetch failure.
            logger.error("Unexpected error fetching %s: %s", ticker, exc, exc_info=True)
            fetch_failures.append(ticker)

    return all_data, fetch_failures


def _append_scores(scores_df: pd.DataFrame) -> None:
    """Append this week's scores to the rolling scores.parquet file.

    Tags each row with today's run date. Creates the file on first run.

    Args:
        scores_df: Output DataFrame from score_all_tickers().
    """
    scored = scores_df.dropna(subset=["final_score"]).copy()
    if scored.empty:
        logger.warning("No scored tickers to append.")
        return

    scored["run_date"] = datetime.now(timezone.utc).date().isoformat()

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    if SCORES_PATH.exists():
        existing = pd.read_parquet(SCORES_PATH)
        combined = pd.concat([existing, scored], ignore_index=True)
    else:
        combined = scored

    combined.to_parquet(SCORES_PATH, index=False)
    logger.info("Scores appended. Rolling file now has %d rows.", len(combined))


def _update_surprise_histories(all_data: dict[str, dict[str, Any]]) -> None:
    """Append the latest EPS surprise for each ticker to its history file.

    Stores up to _SURPRISE_HISTORY_MAX observations per ticker.
    Used by score_sue() in subsequent weeks.

    Args:
        all_data: Dict of ticker → data dict.
    """
    SURPRISE_HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    for ticker, data in all_data.items():
        surprise = _extract_latest_surprise(data)
        if surprise is None:
            continue

        path = SURPRISE_HISTORY_DIR / f"{ticker}.json"
        history: list[float] = []

        if path.exists():
            try:
                with path.open() as f:
                    history = json.load(f)
            except Exception:
                history = []

        history.append(surprise)
        # Keep only the most recent observations.
        history = history[-_SURPRISE_HISTORY_MAX:]

        with path.open("w") as f:
            json.dump(history, f)


def _extract_latest_surprise(data: dict[str, Any]) -> float | None:
    """Pull the most recent raw EPS surprise (actual - estimated) from earnings_history.

    Args:
        data: Ticker data dict.

    Returns:
        Raw surprise float, or None if unavailable.
    """
    df: pd.DataFrame = data.get("earnings_history", pd.DataFrame())
    if df.empty:
        return None
    for col in ["epsDifference", "surprise"]:
        if col in df.columns:
            clean = df[col].sort_index(ascending=False).dropna()
            if not clean.empty:
                return float(clean.iloc[0])
    return None


# ---------------------------------------------------------------------------
# Paper API order submission
# ---------------------------------------------------------------------------

def _submit_paper_orders(
    position_sizes: list[dict[str, Any]],
    top5: list[dict[str, Any]],
) -> None:
    """Submit Buy Now orders to Paper (paperinvest.io).

    Only submits for stocks with shares > 0 (Buy Now with valid sizing).
    Uses LIMIT orders at last close price to avoid market-open slippage.
    Logs all results; never crashes the pipeline on order failure.

    Args:
        position_sizes: Output from compute_position_sizes().
        top5: Top 5 stock dicts (for merging order IDs back).
    """
    import time as _time

    top5_map = {s["ticker"]: s for s in top5}

    for ps in position_sizes:
        if ps["shares"] <= 0:
            continue

        ticker = ps["ticker"]
        shares = ps["shares"]
        entry_price = ps.get("entry_price", 0)

        if PAPER_DRY_RUN:
            logger.info(
                "[DRY RUN] Would submit: BUY %d %s @ LIMIT $%.2f",
                shares, ticker, entry_price,
            )
            continue

        try:
            order = paper_place_order(
                symbol=ticker,
                quantity=shares,
                side="BUY_TO_OPEN",
                order_type="LIMIT",
                limit_price=round(entry_price * 1.005, 2),  # 0.5% above close for fill
                time_in_force="DAY",
            )
            order_id = order.get("orderId", "unknown")
            status = order.get("status", "unknown")
            logger.info("Paper order submitted: BUY %d %s -> %s (id=%s)", shares, ticker, status, order_id)

            # Merge order info back into stock dict for memo/email.
            if ticker in top5_map:
                top5_map[ticker]["paper_order_id"] = order_id
                top5_map[ticker]["paper_order_status"] = status

            # Brief pause between orders.
            _time.sleep(1.0)

        except PaperAPIError as exc:
            logger.error("Paper order failed for %s: %s", ticker, exc)
        except Exception as exc:
            logger.error("Unexpected error submitting order for %s: %s", ticker, exc)


# ---------------------------------------------------------------------------
# Entry timing + watchlist helpers
# ---------------------------------------------------------------------------

def _get_ticker_ohlc(ticker: str, prices: pd.DataFrame) -> pd.DataFrame:
    """Extract per-ticker OHLC DataFrame from bulk MultiIndex prices.

    Args:
        ticker: Normalized ticker symbol.
        prices: Bulk price DataFrame with MultiIndex (metric, ticker) columns.

    Returns:
        DataFrame with High, Low, Close columns for this ticker.
    """
    if prices.empty:
        return pd.DataFrame(columns=["High", "Low", "Close"])

    if isinstance(prices.columns, pd.MultiIndex):
        cols = {}
        for metric in ["High", "Low", "Close"]:
            if (metric, ticker) in prices.columns:
                cols[metric] = prices[(metric, ticker)]
        if not cols:
            return pd.DataFrame(columns=["High", "Low", "Close"])
        return pd.DataFrame(cols).dropna()

    # Legacy single-level: only Close available
    if ticker in prices.columns:
        close = prices[ticker].dropna()
        return pd.DataFrame({
            "High": close, "Low": close, "Close": close,
        })
    return pd.DataFrame(columns=["High", "Low", "Close"])


def _compute_sector_medians(
    all_data: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compute sector median PE, EV/EBITDA, and P/B from all scored tickers.

    Returns:
        Dict of sector -> {"pe": median, "ev_ebitda": median, "pb": median}.
    """
    import statistics

    sector_vals: dict[str, dict[str, list[float]]] = {}

    for ticker, data in all_data.items():
        info = data.get("info", {})
        sector = info.get("sector", "Unknown")
        sector_vals.setdefault(sector, {"pe": [], "ev_ebitda": [], "pb": []})

        pe = info.get("trailingPE")
        if pe and pe > 0 and pe < 200:
            sector_vals[sector]["pe"].append(pe)

        ev_ebitda = info.get("enterpriseToEbitda")
        if ev_ebitda and ev_ebitda > 0 and ev_ebitda < 100:
            sector_vals[sector]["ev_ebitda"].append(ev_ebitda)

        pb = info.get("priceToBook")
        if pb and pb > 0 and pb < 50:
            sector_vals[sector]["pb"].append(pb)

    result: dict[str, dict[str, float]] = {}
    for sector, vals in sector_vals.items():
        result[sector] = {}
        for metric, arr in vals.items():
            result[sector][metric] = statistics.median(arr) if arr else None

    return result


def _update_watchlist(
    top5: list[dict[str, Any]],
    scores_df: pd.DataFrame,
    prices: pd.DataFrame,
    removed_tickers: list[str] | None = None,
) -> None:
    """Update the persistent watchlist with current week's data.

    Handles: new entries, Watch Zone -> Buy Now transitions, expiry,
    stop tracking for active positions, S&P 500 removal expiry.

    Args:
        top5: Top 5 stocks with entry timing and sizing merged in.
        scores_df: Full scored DataFrame for rank checks.
        prices: Bulk prices for highest_price tracking.
        removed_tickers: Tickers removed from S&P 500 this week (expire immediately).
    """
    from datetime import date

    today = date.today().isoformat()

    # Load existing watchlist
    if WATCHLIST_PATH.exists():
        wl = pd.read_parquet(WATCHLIST_PATH)
    else:
        wl = pd.DataFrame()

    # Get top 15 tickers for dropout tracking
    top15_tickers = set(
        scores_df.dropna(subset=["final_score"])
        .nsmallest(WATCHLIST_DROPOUT_RANK, "rank")["ticker"]
        .tolist()
    )

    # Process top 5
    for stock in top5:
        ticker = stock["ticker"]
        classification = stock.get("classification", "Watch Zone")

        if not wl.empty and ticker in wl["ticker"].values:
            # Update existing entry
            idx = wl[wl["ticker"] == ticker].index[0]
            wl.at[idx, "classification"] = classification
            wl.at[idx, "weeks_tracked"] = wl.at[idx, "weeks_tracked"] + 1

            if ticker in top15_tickers:
                wl.at[idx, "consecutive_dropout_weeks"] = 0
            else:
                wl.at[idx, "consecutive_dropout_weeks"] = (
                    wl.at[idx, "consecutive_dropout_weeks"] + 1)

            # Watch Zone -> Buy Now transition
            if classification == "Buy Now" and pd.isna(wl.at[idx, "entry_price"]):
                wl.at[idx, "entry_price"] = stock.get("indicators", {}).get("price")
                wl.at[idx, "initial_stop"] = stock.get("initial_stop")
                wl.at[idx, "active_stop"] = stock.get("initial_stop")
                wl.at[idx, "highest_price_since_entry"] = stock.get("indicators", {}).get("price")
                wl.at[idx, "trailing_active"] = False

        else:
            # New entry
            new_row = {
                "ticker": ticker,
                "classification": classification,
                "watch_reason": stock.get("watch_reason"),
                "target_price": stock.get("price_target", {}).get("target_price"),
                "target_method": stock.get("price_target", {}).get("method"),
                "initial_stop": stock.get("initial_stop"),
                "initial_stop_flag": stock.get("initial_stop_flag"),
                "entry_price": (stock.get("indicators", {}).get("price")
                               if classification == "Buy Now" else None),
                "highest_price_since_entry": (stock.get("indicators", {}).get("price")
                                             if classification == "Buy Now" else None),
                "active_stop": stock.get("initial_stop"),
                "trailing_active": False,
                "added_week": today,
                "weeks_tracked": 1,
                "consecutive_dropout_weeks": 0,
                "status": "active",
            }
            wl = pd.concat([wl, pd.DataFrame([new_row])], ignore_index=True)

    # Update active stops for Buy Now positions
    if not wl.empty:
        for idx, row in wl.iterrows():
            if pd.notna(row.get("entry_price")) and row.get("entry_price", 0) > 0:
                entry_p = float(row["entry_price"])
                highest = float(row.get("highest_price_since_entry", entry_p))

                # Update highest from recent prices
                ticker_ohlc = _get_ticker_ohlc(row["ticker"], prices)
                if not ticker_ohlc.empty:
                    recent_high = float(ticker_ohlc["High"].iloc[-5:].max())
                    highest = max(highest, recent_high)
                    wl.at[idx, "highest_price_since_entry"] = highest

                current = float(ticker_ohlc["Close"].iloc[-1]) if not ticker_ohlc.empty else entry_p
                active_stop, trailing = compute_active_stop(
                    entry_p, current, highest, float(row.get("initial_stop", 0)))
                wl.at[idx, "active_stop"] = active_stop
                wl.at[idx, "trailing_active"] = trailing

    # Expire tickers removed from S&P 500
    if not wl.empty and removed_tickers:
        sp500_mask = wl["ticker"].isin(removed_tickers)
        if sp500_mask.any():
            removed = wl[sp500_mask]["ticker"].tolist()
            logger.info("Expiring watchlist entries (S&P 500 removal): %s", removed)
            wl = wl[~sp500_mask].reset_index(drop=True)

    # Expire stale Watch Zone entries
    if not wl.empty:
        expire_mask = (
            (wl["classification"] == "Watch Zone") &
            wl["entry_price"].isna() &
            ((wl["weeks_tracked"] >= WATCHLIST_EXPIRY_WEEKS) |
             (wl["consecutive_dropout_weeks"] >= WATCHLIST_DROPOUT_WEEKS))
        )
        if expire_mask.any():
            expired = wl[expire_mask]["ticker"].tolist()
            logger.info("Expiring watchlist entries: %s", expired)
            wl = wl[~expire_mask].reset_index(drop=True)

    # Save
    WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    wl.to_parquet(WATCHLIST_PATH, index=False)
    logger.info("Watchlist updated: %d entries.", len(wl))


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging() -> None:
    """Configure root logger to write to both console and a dated log file."""
    log_dir = STORAGE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    date_str  = datetime.now().strftime("%Y-%m-%d")
    log_file  = log_dir / f"run_{date_str}.log"

    formatter = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    # File handler — full DEBUG output.
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)

    # Console handler — INFO and above.
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(fh)
    root.addHandler(ch)

    # Purge log files older than 8 weeks.
    _purge_old_logs(log_dir, max_age_days=56)

    logger.info("Logging to %s", log_file)


def _purge_old_logs(log_dir: Path, max_age_days: int = 56) -> None:
    """Delete log files older than *max_age_days*."""
    import time as _time
    cutoff = _time.time() - max_age_days * 86400
    for f in log_dir.glob("*.log"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
                logger.debug("Purged old log: %s", f.name)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
