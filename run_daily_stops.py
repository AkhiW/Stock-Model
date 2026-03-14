from __future__ import annotations

# run_daily_stops.py — daily stop loss monitor.
#
# Runs once per trading day (not just Sundays). Checks all open Paper
# positions against their stop levels in the watchlist. Sells positions
# that hit initial stops, trailing stops, or structural invalidation
# (2 consecutive closes below SMA200).
#
# Usage:
#   python3 run_daily_stops.py          # normal mode
#   python3 run_daily_stops.py --dry    # log actions without executing

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

from config import (
    STORAGE_DIR,
    STRUCTURAL_INVALIDATION_DAYS,
    TRAILING_ACTIVATION_PCT,
    TRAILING_STOP_PCT,
    WATCHLIST_PATH,
)
from broker.paper_client import (
    get_equity,
    get_positions,
    sell_position,
    PaperAPIError,
)
from scoring.entry_signals import compute_active_stop
from scoring.position_sizing import check_trim_triggers

logger = logging.getLogger(__name__)


def main() -> None:
    """Run daily stop check against Paper positions."""
    load_dotenv()
    _setup_logging()

    dry_run = "--dry" in sys.argv
    if dry_run:
        logger.info("DRY RUN mode — no orders will be submitted.")

    logger.info("=" * 60)
    logger.info("Daily stop check starting at %s", datetime.now(timezone.utc).isoformat())
    logger.info("=" * 60)

    try:
        _check_stops(dry_run)
    except Exception as exc:
        logger.critical("Stop check failed: %s", exc, exc_info=True)
        sys.exit(1)


def _check_stops(dry_run: bool) -> None:
    """Core stop check logic.

    1. Load Paper positions and watchlist.
    2. For each held position, fetch latest price.
    3. Check against initial stop, trailing stop, structural invalidation.
    4. Sell if any stop is triggered.
    5. Update watchlist with latest prices and stop levels.
    """
    # Load Paper positions
    try:
        positions = get_positions()
    except PaperAPIError as exc:
        logger.error("Cannot fetch Paper positions: %s", exc)
        return

    if not positions:
        logger.info("No open positions. Nothing to check.")
        return

    held = {p.get("symbol"): p for p in positions if p.get("symbol")}
    logger.info("Paper positions: %s", list(held.keys()))

    # Load watchlist
    if not WATCHLIST_PATH.exists():
        logger.warning("No watchlist found at %s.", WATCHLIST_PATH)
        return

    wl = pd.read_parquet(WATCHLIST_PATH)
    if wl.empty:
        logger.info("Watchlist is empty.")
        return

    # Fetch latest prices for held tickers
    tickers_to_check = list(held.keys())
    logger.info("Fetching latest prices for %d tickers.", len(tickers_to_check))

    try:
        price_data = yf.download(tickers_to_check, period="5d", progress=False)
    except Exception as exc:
        logger.error("Price download failed: %s", exc)
        return

    sells: list[dict[str, Any]] = []

    for ticker, pos in held.items():
        quantity = int(pos.get("quantity", 0))
        if quantity <= 0:
            continue

        # Find watchlist row for this ticker
        wl_rows = wl[wl["ticker"] == ticker]
        if wl_rows.empty:
            logger.warning("%s held in Paper but not in watchlist. Skipping.", ticker)
            continue

        wl_idx = wl_rows.index[0]
        row = wl.loc[wl_idx]

        entry_price = float(row.get("entry_price", 0))
        initial_stop = float(row.get("initial_stop", 0))
        if entry_price <= 0 or initial_stop <= 0:
            logger.warning("%s: missing entry_price or initial_stop. Skipping.", ticker)
            continue

        # Get latest close prices
        closes = _get_closes(ticker, price_data)
        if closes is None or len(closes) < 1:
            logger.warning("%s: no price data. Skipping.", ticker)
            continue

        current_price = float(closes.iloc[-1])
        highest = float(row.get("highest_price_since_entry", entry_price))
        highest = max(highest, float(closes.max()))

        # Update watchlist with latest highest price
        wl.at[wl_idx, "highest_price_since_entry"] = highest

        # Compute active stop
        active_stop, trailing_active = compute_active_stop(
            entry_price, current_price, highest, initial_stop,
        )
        wl.at[wl_idx, "active_stop"] = active_stop
        wl.at[wl_idx, "trailing_active"] = trailing_active

        sell_reason = None

        # Check 1: Stop hit
        if current_price <= active_stop:
            stop_type = "trailing" if trailing_active else "initial"
            sell_reason = f"{stop_type} stop hit (price ${current_price:.2f} <= stop ${active_stop:.2f})"

        # Check 2: Structural invalidation — 2 consecutive closes below SMA200
        if sell_reason is None and len(closes) >= STRUCTURAL_INVALIDATION_DAYS:
            sma200 = _get_sma200(ticker)
            if sma200 is not None:
                recent = closes.iloc[-STRUCTURAL_INVALIDATION_DAYS:]
                if all(c < sma200 for c in recent):
                    sell_reason = (
                        f"structural invalidation ({STRUCTURAL_INVALIDATION_DAYS} closes "
                        f"below SMA200 ${sma200:.2f})"
                    )

        if sell_reason:
            logger.info("SELL SIGNAL: %s — %s", ticker, sell_reason)
            sells.append({
                "ticker": ticker,
                "quantity": quantity,
                "reason": sell_reason,
                "current_price": current_price,
            })
        else:
            logger.info(
                "%s: OK (price=$%.2f, stop=$%.2f, trailing=%s)",
                ticker, current_price, active_stop, trailing_active,
            )

    # Execute sells
    for sell in sells:
        ticker = sell["ticker"]
        qty = sell["quantity"]

        if dry_run:
            logger.info("[DRY RUN] Would sell %d %s — %s", qty, ticker, sell["reason"])
            continue

        try:
            order = sell_position(symbol=ticker, quantity=qty)
            logger.info(
                "Sold %d %s -> order %s (%s)",
                qty, ticker, order.get("orderId"), order.get("status"),
            )

            # Mark position as sold in watchlist
            mask = wl["ticker"] == ticker
            wl.loc[mask, "status"] = f"sold: {sell['reason']}"

        except PaperAPIError as exc:
            logger.error("Failed to sell %s: %s", ticker, exc)
        except Exception as exc:
            logger.error("Unexpected error selling %s: %s", ticker, exc)

    # --- Trim check: sell down positions that drifted above 30% of portfolio ---
    _check_trims(held, price_data, dry_run)

    # Save updated watchlist
    wl.to_parquet(WATCHLIST_PATH, index=False)
    logger.info("Watchlist updated. %d sells executed.", len(sells) if not dry_run else 0)


def _check_trims(
    held: dict[str, dict],
    price_data: pd.DataFrame,
    dry_run: bool,
) -> None:
    """Check if any position has drifted above 30% of portfolio and trim."""
    try:
        portfolio_value = get_equity()
    except PaperAPIError as exc:
        logger.warning("Cannot fetch equity for trim check: %s", exc)
        return

    if portfolio_value <= 0:
        return

    # Build position list with current prices
    position_list = []
    for ticker, pos in held.items():
        quantity = int(pos.get("quantity", 0))
        if quantity <= 0:
            continue
        closes = _get_closes(ticker, price_data)
        if closes is None or len(closes) < 1:
            continue
        position_list.append({
            "ticker": ticker,
            "shares": quantity,
            "current_price": float(closes.iloc[-1]),
        })

    trims = check_trim_triggers(position_list, portfolio_value)

    for trim in trims:
        ticker = trim["ticker"]
        shares_to_sell = trim["shares_to_sell"]

        if dry_run:
            logger.info(
                "[DRY RUN] Would trim %d shares of %s (%.1f%% -> %.0f%%)",
                shares_to_sell, ticker,
                trim["current_pct"] * 100, trim["target_pct"] * 100,
            )
            continue

        try:
            order = sell_position(symbol=ticker, quantity=shares_to_sell)
            logger.info(
                "TRIMMED %d %s -> order %s (%s). %.1f%% -> %.0f%%.",
                shares_to_sell, ticker,
                order.get("orderId"), order.get("status"),
                trim["current_pct"] * 100, trim["target_pct"] * 100,
            )
        except PaperAPIError as exc:
            logger.error("Failed to trim %s: %s", ticker, exc)
        except Exception as exc:
            logger.error("Unexpected error trimming %s: %s", ticker, exc)


def _get_closes(ticker: str, price_data: pd.DataFrame) -> pd.Series | None:
    """Extract close prices for a ticker from bulk download data."""
    try:
        if isinstance(price_data.columns, pd.MultiIndex):
            if ("Close", ticker) in price_data.columns:
                return price_data[("Close", ticker)].dropna()
        elif "Close" in price_data.columns:
            return price_data["Close"].dropna()
    except Exception:
        pass
    return None


def _get_sma200(ticker: str) -> float | None:
    """Fetch SMA200 for a ticker using a quick yf download."""
    try:
        data = yf.download(ticker, period="1y", progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            close = data[("Close", ticker)].dropna()
        else:
            close = data["Close"].dropna()
        if len(close) >= 200:
            return float(close.iloc[-200:].mean())
    except Exception:
        pass
    return None


def _setup_logging() -> None:
    """Configure logging for daily stop check."""
    log_dir = STORAGE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    date_str = datetime.now().strftime("%Y-%m-%d")
    log_file = log_dir / f"stops_{date_str}.log"

    formatter = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)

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


if __name__ == "__main__":
    main()
