from __future__ import annotations

# scoring/position_sizing.py — Van Tharp percent-risk position sizing.
#
# Public function:
#   compute_position_sizes(stocks, portfolio_value, macro_regime) -> list[dict]
#
# Sizing flow:
#   1. For each Buy Now stock, compute risk_pct by score tier
#   2. Raw shares = (portfolio × risk_pct) / (entry - stop)
#   3. Apply 25% position cap
#   4. Apply 40% sector cap
#   5. Apply macro exposure cap (80% / 65% / 50%)
#   6. Scale proportionally if total > cap
#   7. Heat check: sum(size × stop_dist%) ≤ 10%
#   8. WIDE STOP: 65/35 split for stops > 12%

import logging
import math
from typing import Any

from config import (
    EXPOSURE_CAP_CREDIT_STRESS,
    EXPOSURE_CAP_NORMAL,
    EXPOSURE_CAP_PMI_FALLING,
    PORTFOLIO_HEAT_CAP,
    POSITION_MAX_PCT,
    POSITION_MIN_PCT,
    POSITION_TRIM_TARGET_PCT,
    POSITION_TRIM_TRIGGER_PCT,
    RISK_PCT_HIGH_SCORE,
    RISK_PCT_LOW_SCORE,
    RISK_PCT_MID_SCORE,
    SECTOR_MAX_PCT,
    WIDE_STOP_INITIAL_FRACTION,
    WIDE_STOP_THRESHOLD,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_position_sizes(
    stocks: list[dict[str, Any]],
    portfolio_value: float,
    macro_regime: str,
) -> list[dict[str, Any]]:
    """Compute position sizes for a list of scored stocks.

    Uses Van Tharp's percent-risk model: shares = (equity × risk%) / (entry - stop).
    Applies position caps, sector limits, macro exposure caps, and heat check.

    Args:
        stocks: List of stock dicts with keys: ticker, score, classification,
                entry_price, initial_stop, sector. Optional: initial_stop_flag.
        portfolio_value: Total portfolio value in dollars.
        macro_regime: One of "normal", "credit_stress", "pmi_falling".

    Returns:
        List of dicts with sizing details for each stock.
    """
    # Determine macro exposure cap
    exposure_cap = _get_exposure_cap(macro_regime)
    max_invested = portfolio_value * exposure_cap

    results: list[dict[str, Any]] = []

    for stock in stocks:
        classification = stock.get("classification", "Pass")

        if classification != "Buy Now":
            results.append({
                "ticker": stock["ticker"],
                "score": stock.get("score", 0),
                "classification": classification,
                "shares": 0,
                "position_dollars": 0,
                "position_pct": 0.0,
                "stop_distance_pct": 0.0,
                "dollar_at_risk": 0.0,
                "risk_pct_used": 0.0,
                "wide_stop_scaling": False,
            })
            continue

        entry_price = stock["entry_price"]
        stop_price = stock["initial_stop"]
        score = stock.get("score", 7.0)
        stop_dist_pct = (entry_price - stop_price) / entry_price

        risk_pct = _get_risk_pct(score)
        raw_shares = _compute_raw_shares(portfolio_value, risk_pct, entry_price, stop_price)

        # Position cap
        max_shares_cap = math.floor((POSITION_MAX_PCT * portfolio_value) / entry_price)
        shares = min(raw_shares, max_shares_cap)

        # WIDE STOP scaling
        is_wide = stop_dist_pct > WIDE_STOP_THRESHOLD or bool(stock.get("initial_stop_flag"))
        if is_wide:
            shares = math.floor(shares * WIDE_STOP_INITIAL_FRACTION)

        position_dollars = shares * entry_price
        position_pct = position_dollars / portfolio_value if portfolio_value > 0 else 0

        results.append({
            "ticker": stock["ticker"],
            "score": score,
            "classification": classification,
            "shares": shares,
            "entry_price": entry_price,
            "initial_stop": stop_price,
            "position_dollars": round(position_dollars, 2),
            "position_pct": round(position_pct, 4),
            "stop_distance_pct": round(stop_dist_pct, 4),
            "dollar_at_risk": round(shares * (entry_price - stop_price), 2),
            "risk_pct_used": risk_pct,
            "sector": stock.get("sector", "Unknown"),
            "wide_stop_scaling": is_wide,
        })

    # --- Apply sector cap ---
    results = _apply_sector_cap(results, portfolio_value)

    # --- Apply macro exposure cap ---
    buy_now = [r for r in results if r["shares"] > 0]
    total_invested = sum(r["position_dollars"] for r in buy_now)

    if total_invested > max_invested and total_invested > 0:
        scale = max_invested / total_invested
        for r in results:
            if r["shares"] > 0:
                r["shares"] = math.floor(r["shares"] * scale)
                r["position_dollars"] = round(r["shares"] * r["entry_price"], 2)
                r["position_pct"] = round(r["position_dollars"] / portfolio_value, 4)
                r["dollar_at_risk"] = round(
                    r["shares"] * (r["entry_price"] - r["initial_stop"]), 2)

    # --- Heat check ---
    results = _check_portfolio_heat(results, portfolio_value)

    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_risk_pct(score: float) -> float:
    """Return risk percentage based on score tier."""
    if score >= 8.0:
        return RISK_PCT_HIGH_SCORE
    elif score >= 7.0:
        return RISK_PCT_MID_SCORE
    return RISK_PCT_LOW_SCORE


def _compute_raw_shares(
    portfolio_equity: float,
    risk_pct: float,
    entry_price: float,
    stop_price: float,
) -> int:
    """Compute raw number of shares from percent-risk formula.

    shares = floor((equity × risk%) / per_share_risk)
    """
    per_share_risk = entry_price - stop_price
    if per_share_risk <= 0:
        return 0
    dollar_risk = portfolio_equity * risk_pct
    return math.floor(dollar_risk / per_share_risk)


def _get_exposure_cap(regime: str) -> float:
    """Return maximum equity exposure fraction for the current macro regime."""
    if regime == "credit_stress":
        return EXPOSURE_CAP_CREDIT_STRESS
    elif regime == "pmi_falling":
        return EXPOSURE_CAP_PMI_FALLING
    return EXPOSURE_CAP_NORMAL


def _apply_sector_cap(
    results: list[dict[str, Any]], portfolio_value: float,
) -> list[dict[str, Any]]:
    """Reduce positions so no sector exceeds SECTOR_MAX_PCT of portfolio."""
    sector_totals: dict[str, float] = {}
    for r in results:
        if r["shares"] > 0:
            sector = r.get("sector", "Unknown")
            sector_totals[sector] = sector_totals.get(sector, 0) + r["position_dollars"]

    max_sector_dollars = portfolio_value * SECTOR_MAX_PCT

    for sector, total in sector_totals.items():
        if total > max_sector_dollars and total > 0:
            scale = max_sector_dollars / total
            for r in results:
                if r.get("sector") == sector and r["shares"] > 0:
                    r["shares"] = math.floor(r["shares"] * scale)
                    r["position_dollars"] = round(r["shares"] * r["entry_price"], 2)
                    r["position_pct"] = round(r["position_dollars"] / portfolio_value, 4)
                    r["dollar_at_risk"] = round(
                        r["shares"] * (r["entry_price"] - r["initial_stop"]), 2)

    return results


def _check_portfolio_heat(
    results: list[dict[str, Any]], portfolio_value: float,
) -> list[dict[str, Any]]:
    """Scale down all positions if total heat exceeds PORTFOLIO_HEAT_CAP."""
    buy_now = [r for r in results if r["shares"] > 0]
    total_heat = sum(r["position_dollars"] * r["stop_distance_pct"] for r in buy_now)
    heat_pct = total_heat / portfolio_value if portfolio_value > 0 else 0

    if heat_pct > PORTFOLIO_HEAT_CAP and total_heat > 0:
        scale = (PORTFOLIO_HEAT_CAP * portfolio_value) / total_heat
        logger.info("Portfolio heat %.1f%% exceeds %.0f%% cap. Scaling by %.2f.",
                     heat_pct * 100, PORTFOLIO_HEAT_CAP * 100, scale)
        for r in results:
            if r["shares"] > 0:
                r["shares"] = math.floor(r["shares"] * scale)
                r["position_dollars"] = round(r["shares"] * r["entry_price"], 2)
                r["position_pct"] = round(r["position_dollars"] / portfolio_value, 4)
                r["dollar_at_risk"] = round(
                    r["shares"] * (r["entry_price"] - r["initial_stop"]), 2)

    return results


def check_trim_triggers(
    positions: list[dict[str, Any]], portfolio_value: float,
) -> list[dict[str, Any]]:
    """Identify existing positions that have drifted above the trim trigger.

    Returns a list of trim actions for positions exceeding POSITION_TRIM_TRIGGER_PCT
    of portfolio value. Each action dict includes the ticker, current shares,
    shares to sell, and the target allocation.

    Args:
        positions: List of dicts with keys: ticker, shares, current_price.
        portfolio_value: Current total portfolio value.

    Returns:
        List of trim action dicts (empty if no trims needed).
    """
    trims: list[dict[str, Any]] = []
    if portfolio_value <= 0:
        return trims

    for pos in positions:
        shares = pos.get("shares", 0)
        price = pos.get("current_price", 0)
        if shares <= 0 or price <= 0:
            continue

        position_value = shares * price
        position_pct = position_value / portfolio_value

        if position_pct > POSITION_TRIM_TRIGGER_PCT:
            target_value = portfolio_value * POSITION_TRIM_TARGET_PCT
            target_shares = math.floor(target_value / price)
            shares_to_sell = shares - target_shares

            if shares_to_sell > 0:
                logger.info(
                    "TRIM: %s at %.1f%% of portfolio (>%.0f%%). "
                    "Sell %d shares to bring to %.0f%%.",
                    pos["ticker"], position_pct * 100,
                    POSITION_TRIM_TRIGGER_PCT * 100,
                    shares_to_sell, POSITION_TRIM_TARGET_PCT * 100,
                )
                trims.append({
                    "ticker": pos["ticker"],
                    "current_shares": shares,
                    "shares_to_sell": shares_to_sell,
                    "target_shares": target_shares,
                    "current_pct": round(position_pct, 4),
                    "target_pct": POSITION_TRIM_TARGET_PCT,
                })

    return trims


def should_add_to_position(
    ticker: str,
    top_5_tickers: list[str],
    classifications: dict[str, str],
) -> bool:
    """Check if adding to an existing position is allowed.

    Only add to a position if the stock still scores in the top 5
    AND its entry timing classification is still Buy Now.

    Args:
        ticker: The ticker to check.
        top_5_tickers: Current week's top 5 tickers.
        classifications: Dict mapping ticker -> classification string.

    Returns:
        True if adding is allowed.
    """
    if ticker not in top_5_tickers:
        logger.info("ADD blocked: %s not in current top 5.", ticker)
        return False
    if classifications.get(ticker) != "Buy Now":
        logger.info("ADD blocked: %s classification is %s (need Buy Now).",
                     ticker, classifications.get(ticker, "unknown"))
        return False
    return True
