from __future__ import annotations

# scoring/indicators.py — one function per scoring indicator.
#
# Signature (all indicator functions):
#   def score_xyz(data: dict, sector_data: dict) -> float | None
#
# data        — dict from fetcher.fetch_fundamentals(), with one extra key:
#               data["prices"]          pd.Series of adjusted close prices for this ticker
#               data["surprise_history"] list[float] of prior raw EPS surprises (may be empty)
#               Both are added by scorer.py before calling indicators.
#
# sector_data — pre-computed universe distributions for every metric, keyed by
#               indicator name. scorer.py builds this from all sector stocks
#               before scoring begins. Each value is a list[float].
#
# Returns float in [1.0, 10.0], or None if data is insufficient.
# Never returns 0 — the cluster aggregator treats None differently from a low score.

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from config import (
    DISPERSION_PENALTY_MAX,
    INSIDER_LOOKBACK_DAYS,
    MA_SPIKE_THRESHOLD,
    MIN_ANALYST_COVERAGE,
    REVISION_MAGNITUDE_CAP,
    SCORE_MAX,
    SCORE_MIN,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _get_row(df: pd.DataFrame, *names: str) -> pd.Series:
    """Return the first matching row from a financial statement DataFrame.

    Tries each candidate name in order — yfinance row labels vary by version.
    Returns an empty Series if none match, so callers can use .empty checks.

    Args:
        df:    Financial statement (rows = metrics, columns = date periods).
        names: Candidate row labels to try in priority order.

    Returns:
        Matching row as a date-indexed Series, or empty Series.
    """
    if df.empty:
        return pd.Series(dtype=float)
    for name in names:
        if name in df.index:
            return df.loc[name].dropna()
    return pd.Series(dtype=float)


def _latest(series: pd.Series) -> float | None:
    """Return the most recent non-null value from a time-ordered Series.

    Args:
        series: Series with date index, most recent first (yfinance convention).

    Returns:
        Most recent float, or None if empty.
    """
    clean = series.dropna()
    if clean.empty:
        return None
    return float(clean.iloc[0])


def _percentile_score(
    value: float,
    universe: list[float],
    higher_is_better: bool = True,
) -> float:
    """Rank a value within a sector universe and map to a 1–10 score.

    Uses midpoint percentile ranking to handle ties fairly.

    Args:
        value:            Raw metric value for this stock.
        universe:         Raw metric values for all sector peers.
        higher_is_better: Set False for metrics where lower = better
                          (e.g. EV/EBITDA, accruals, asset growth).

    Returns:
        Score between SCORE_MIN and SCORE_MAX.
    """
    n = len(universe)
    if n == 0:
        return round((SCORE_MIN + SCORE_MAX) / 2.0, 2)

    below = sum(1 for v in universe if v < value)
    equal = sum(1 for v in universe if v == value)
    pct = (below + 0.5 * equal) / n  # 0.0 – 1.0

    if not higher_is_better:
        pct = 1.0 - pct

    return round(SCORE_MIN + pct * (SCORE_MAX - SCORE_MIN), 2)


def _clamp(score: float) -> float:
    """Clamp score to [SCORE_MIN, SCORE_MAX].

    Args:
        score: Raw computed score.

    Returns:
        Clamped score.
    """
    return max(SCORE_MIN, min(SCORE_MAX, score))


# ---------------------------------------------------------------------------
# Earnings quality
# ---------------------------------------------------------------------------

def score_revision_breadth(data: dict, sector_data: dict) -> float | None:
    """#12 Revision breadth — % of analysts raising estimates over past 30 days.

    Returns None when total revision count is below MIN_ANALYST_COVERAGE.
    Uses current-quarter ("0q") revision counts from eps_revisions.

    Args:
        data:        Uses data["eps_revisions"].
        sector_data: Expects sector_data["revision_breadth"] = list[float].

    Returns:
        Score 1–10, or None if coverage < MIN_ANALYST_COVERAGE.
    """
    df: pd.DataFrame = data.get("eps_revisions", pd.DataFrame())
    if df.empty:
        return None

    # Current quarter is "0q"; fall back to first row if label differs.
    if "0q" in df.index:
        row = df.loc["0q"]
    elif not df.empty:
        row = df.iloc[0]
    else:
        return None

    up   = float(row.get("upLast30days",   0) or 0)
    down = float(row.get("downLast30days", 0) or 0)
    total = up + down

    if total < MIN_ANALYST_COVERAGE:
        logger.debug("revision_breadth: only %.0f analysts for this ticker.", total)
        return None

    breadth = up / total  # 0.0 – 1.0

    universe = sector_data.get("revision_breadth", [])
    if not universe:
        return None

    return _percentile_score(breadth, universe, higher_is_better=True)


def score_revision_magnitude(data: dict, sector_data: dict) -> float | None:
    """#13 Revision magnitude — % change in consensus estimate over 4 weeks.

    Capped at ±REVISION_MAGNITUDE_CAP (±20%) to limit outlier distortion.

    Args:
        data:        Uses data["eps_trend"].
        sector_data: Expects sector_data["revision_magnitude"] = list[float].

    Returns:
        Score 1–10, or None if data unavailable.
    """
    df: pd.DataFrame = data.get("eps_trend", pd.DataFrame())
    if df.empty:
        return None

    row = df.loc["0q"] if "0q" in df.index else (df.iloc[0] if not df.empty else None)
    if row is None:
        return None

    current = row.get("current")
    ago_30  = row.get("30daysAgo")
    if current is None or ago_30 is None or float(ago_30) == 0:
        return None

    raw = (float(current) - float(ago_30)) / abs(float(ago_30))
    capped = max(-REVISION_MAGNITUDE_CAP, min(REVISION_MAGNITUDE_CAP, raw))

    universe = sector_data.get("revision_magnitude", [])
    if not universe:
        return None

    return _percentile_score(capped, universe, higher_is_better=True)


def score_accruals_ratio(data: dict, sector_data: dict) -> float | None:
    """#15 Accruals ratio — Sloan (1996): (Net Income - CFO) / avg total assets.

    Lower accruals = higher earnings quality. Inverted ranking.

    Args:
        data:        Uses income_stmt, cash_flow, balance_sheet.
        sector_data: Expects sector_data["accruals_ratio"] = list[float].

    Returns:
        Score 1–10, or None if data insufficient.
    """
    ni_row     = _get_row(data.get("income_stmt",   pd.DataFrame()), "Net Income")
    cfo_row    = _get_row(data.get("cash_flow",     pd.DataFrame()), "Operating Cash Flow")
    assets_row = _get_row(data.get("balance_sheet", pd.DataFrame()), "Total Assets")

    ni  = _latest(ni_row)
    cfo = _latest(cfo_row)
    if ni is None or cfo is None:
        return None

    assets = assets_row.dropna()
    if len(assets) < 2:
        return None

    avg_assets = (float(assets.iloc[0]) + float(assets.iloc[1])) / 2.0
    if avg_assets == 0:
        return None

    accruals = (ni - cfo) / avg_assets

    universe = sector_data.get("accruals_ratio", [])
    if not universe:
        return None

    return _percentile_score(accruals, universe, higher_is_better=False)


def score_sue(data: dict, sector_data: dict) -> float | None:
    """#16 SUE score — (actual EPS - estimated EPS) / std dev of surprises.

    Uses per-ticker surprise history when available (≥4 prior quarters).
    Falls back to cross-sectional std dev across the sector universe on first run.

    Args:
        data:        Uses data["earnings_history"] and data["surprise_history"].
        sector_data: Expects sector_data["sue_raw_surprises"] = list[float]
                     (raw surprises across sector, for fallback std dev)
                     and sector_data["sue_scores"] = list[float] (for ranking).

    Returns:
        Score 1–10, or None if data insufficient.
    """
    df: pd.DataFrame = data.get("earnings_history", pd.DataFrame())
    if df.empty:
        return None

    # Raw surprise = actual - estimated for most recent quarter.
    raw_surprise: float | None = None
    for col in ["epsDifference", "surprise"]:
        if col in df.columns:
            sorted_df = df.sort_index(ascending=False)
            raw_surprise = _latest(sorted_df[col])
            break

    if raw_surprise is None:
        return None

    # Std dev from per-ticker history if available, else cross-sectional.
    history: list[float] = data.get("surprise_history", [])
    if len(history) >= 4:
        std_dev = float(pd.Series(history).std())
    else:
        cross = sector_data.get("sue_raw_surprises", [])
        if len(cross) < 5:
            return None
        std_dev = float(pd.Series(cross).std())

    if std_dev == 0 or pd.isna(std_dev):
        return None

    sue = raw_surprise / std_dev

    universe = sector_data.get("sue_scores", [])
    if not universe:
        return None

    return _percentile_score(sue, universe, higher_is_better=True)


def compute_dispersion_penalty(data: dict, _sector_data: dict) -> float:
    """Dispersion modifier — penalty multiplier on the earnings quality cluster score.

    Not an indicator. Applied by clusters.py after cluster aggregation.
    Penalty triggers only when BOTH conditions hold:
      1. Estimate dispersion is rising (down-fraction increasing vs 7 days ago).
      2. Net revision direction is negative (more downs than ups over 30 days).

    Args:
        data:         Uses data["eps_revisions"].
        _sector_data: Unused — required only for signature uniformity.

    Returns:
        Float in [1 - DISPERSION_PENALTY_MAX, 1.0].
        1.0 = no penalty. (1 - DISPERSION_PENALTY_MAX) = full 10% cut.
    """
    df: pd.DataFrame = data.get("eps_revisions", pd.DataFrame())
    if df.empty:
        return 1.0

    try:
        row = df.loc["0q"] if "0q" in df.index else df.iloc[0]

        up_30   = float(row.get("upLast30days",   0) or 0)
        down_30 = float(row.get("downLast30days", 0) or 0)
        up_7    = float(row.get("upLast7days",    0) or 0)
        down_7  = float(row.get("downLast7days",  0) or 0)

        revision_negative = down_30 > up_30

        total_30 = up_30 + down_30
        total_7  = up_7 + down_7
        if total_30 > 0 and total_7 > 0:
            dispersion_rising = (down_7 / total_7) > (down_30 / total_30)
        else:
            dispersion_rising = False

    except Exception:
        return 1.0

    if revision_negative and dispersion_rising:
        return 1.0 - DISPERSION_PENALTY_MAX  # Full penalty.

    return 1.0


# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------

def score_momentum_12_1(data: dict, sector_data: dict) -> float | None:
    """#30 12-1 month momentum — cumulative return, skipping the last month.

    Sector-relative: ranked against all sector peers.
    Requires data["prices"] — a pd.Series of adjusted closes added by scorer.py.

    Args:
        data:        Requires data["prices"] (pd.Series, date-indexed).
        sector_data: Expects sector_data["momentum_12_1"] = list[float].

    Returns:
        Score 1–10, or None if fewer than ~240 trading days of price data.
    """
    prices: pd.Series = data.get("prices", pd.Series(dtype=float))
    if prices.empty or len(prices) < 240:
        return None

    prices = prices.sort_index().dropna()

    try:
        # ~21 trading days = 1 month; ~252 = 12 months.
        p_1m_ago  = float(prices.iloc[-21])            # Price 1 month ago.
        p_12m_ago = float(prices.iloc[-252]) if len(prices) >= 252 else float(prices.iloc[0])
        if p_12m_ago == 0:
            return None
        momentum = (p_1m_ago - p_12m_ago) / p_12m_ago
    except (IndexError, ZeroDivisionError):
        return None

    universe = sector_data.get("momentum_12_1", [])
    if not universe:
        return None

    return _percentile_score(momentum, universe, higher_is_better=True)


# ---------------------------------------------------------------------------
# Value
# ---------------------------------------------------------------------------

def score_fcf_yield(data: dict, sector_data: dict) -> float | None:
    """#5 FCF yield — (CFO - capex) / EV, averaged over up to 3 years.

    Args:
        data:        Uses cash_flow and info.
        sector_data: Expects sector_data["fcf_yield"] = list[float].

    Returns:
        Score 1–10, or None if EV or cash flow data unavailable.
    """
    info = data.get("info", {})
    ev   = info.get("enterpriseValue")
    if not ev or float(ev) <= 0:
        return None

    cf      = data.get("cash_flow", pd.DataFrame())
    cfo_row = _get_row(cf, "Operating Cash Flow")
    cap_row = _get_row(cf, "Capital Expenditure")

    if cfo_row.empty or cap_row.empty:
        return None

    common = cfo_row.index.intersection(cap_row.index)[:3]
    if common.empty:
        return None

    yields = []
    for date in common:
        cfo  = float(cfo_row[date])
        capx = float(cap_row[date])    # Negative in yfinance.
        fcf  = cfo + capx              # Subtracts capex (capx < 0).
        yields.append(fcf / float(ev))

    avg_yield = sum(yields) / len(yields)

    universe = sector_data.get("fcf_yield", [])
    if not universe:
        return None

    return _percentile_score(avg_yield, universe, higher_is_better=True)


def score_ev_ebitda(data: dict, sector_data: dict) -> float | None:
    """#8 EV/EBITDA — sector-relative. Lower is better.

    EBITDA = EBIT + D&A. Uses most recent annual figures.

    Args:
        data:        Uses income_stmt, cash_flow, and info.
        sector_data: Expects sector_data["ev_ebitda"] = list[float].

    Returns:
        Score 1–10, or None if key data unavailable.
    """
    info = data.get("info", {})
    ev   = info.get("enterpriseValue")
    if not ev or float(ev) <= 0:
        return None

    is_df = data.get("income_stmt", pd.DataFrame())
    cf_df = data.get("cash_flow",   pd.DataFrame())

    ebit_row = _get_row(is_df, "EBIT", "Operating Income", "Ebit")
    ebit     = _latest(ebit_row)
    if ebit is None:
        return None

    da_row = _get_row(cf_df,
                      "Depreciation And Amortization",
                      "Reconciled Depreciation",
                      "Depreciation Amortization Depletion")
    da = _latest(da_row) or 0.0

    ebitda = ebit + da
    if ebitda <= 0:
        return None

    ratio = float(ev) / ebitda

    universe = sector_data.get("ev_ebitda", [])
    if not universe:
        return None

    return _percentile_score(ratio, universe, higher_is_better=False)


def score_shareholder_yield(data: dict, sector_data: dict) -> float | None:
    """#22 Shareholder yield — (net buybacks + dividends) / market cap.

    Net buybacks = gross repurchases minus new share issuances.
    All cash flow values are sign-corrected per yfinance convention
    (repurchases negative, issuances positive, dividends negative).

    Args:
        data:        Uses cash_flow and info.
        sector_data: Expects sector_data["shareholder_yield"] = list[float].

    Returns:
        Score 1–10, or None if market cap unavailable.
    """
    info       = data.get("info", {})
    market_cap = info.get("marketCap")
    if not market_cap or float(market_cap) <= 0:
        return None

    cf = data.get("cash_flow", pd.DataFrame())

    repurchase_row = _get_row(cf, "Repurchase Of Capital Stock", "Common Stock Repurchased")
    issuance_row   = _get_row(cf, "Issuance Of Capital Stock",   "Common Stock Issued",
                              "Proceeds From Stock Option Exercised")
    dividends_row  = _get_row(cf, "Cash Dividends Paid", "Payment Of Dividends",
                              "Common Stock Dividend Paid")

    repurchase = abs(_latest(repurchase_row) or 0.0)  # Cash out → make positive.
    issuance   = abs(_latest(issuance_row)   or 0.0)  # Cash in  → make positive.
    dividends  = abs(_latest(dividends_row)  or 0.0)  # Cash out → make positive.

    net_buybacks = repurchase - issuance   # Negative means net issuance (dilutive).
    yield_val    = (net_buybacks + dividends) / float(market_cap)

    universe = sector_data.get("shareholder_yield", [])
    if not universe:
        return None

    return _percentile_score(yield_val, universe, higher_is_better=True)


# ---------------------------------------------------------------------------
# Profitability
# ---------------------------------------------------------------------------

def score_roic(data: dict, sector_data: dict) -> float | None:
    """#1 ROIC — NOPAT / invested capital. Trend weighted alongside level.

    NOPAT = EBIT × (1 − effective tax rate).
    Invested Capital uses the "Invested Capital" balance sheet row when present;
    falls back to Common Equity + Total Debt.
    Final score = 60% level score + 40% trend-adjusted score.

    Args:
        data:        Uses income_stmt and balance_sheet.
        sector_data: Expects sector_data["roic"] = list[float].

    Returns:
        Score 1–10, or None if insufficient data.
    """
    is_df = data.get("income_stmt",   pd.DataFrame())
    bs_df = data.get("balance_sheet", pd.DataFrame())

    ebit_row   = _get_row(is_df, "EBIT", "Operating Income", "Ebit")
    tax_row    = _get_row(is_df, "Tax Provision", "Income Tax Expense")
    pretax_row = _get_row(is_df, "Pretax Income",  "Income Before Tax")

    # Invested capital: direct row preferred.
    ic_row = _get_row(bs_df, "Invested Capital")
    if ic_row.empty:
        equity_row = _get_row(bs_df, "Common Stock Equity", "Stockholders Equity",
                              "Total Equity Gross Minority Interest")
        debt_row   = _get_row(bs_df, "Total Debt", "Long Term Debt And Capital Lease Obligation")
        common     = equity_row.index.intersection(debt_row.index)
        if common.empty:
            return None
        ic_row = (equity_row.reindex(common) + debt_row.reindex(common)).dropna()

    if ic_row.empty or ebit_row.empty:
        return None

    roic_series: list[float] = []
    for date in ebit_row.index[:4]:
        if date not in ic_row.index:
            continue
        ebit = float(ebit_row[date])
        ic   = float(ic_row[date])
        if ic == 0:
            continue

        # Effective tax rate — clamp to [0, 50%] to handle noise.
        tax_rate = 0.21
        if date in pretax_row.index and date in tax_row.index:
            pretax = float(pretax_row[date])
            tax    = float(tax_row[date])
            if pretax != 0:
                tax_rate = min(max(tax / pretax, 0.0), 0.50)

        nopat = ebit * (1.0 - tax_rate)
        roic_series.append(nopat / ic)

    if not roic_series:
        return None

    universe = sector_data.get("roic", [])
    if not universe:
        return None

    level_score = _percentile_score(roic_series[0], universe, higher_is_better=True)

    if len(roic_series) >= 2:
        # Trend: current vs prior year. ±1.5 point adjustment, then clamp.
        trend_bonus = 1.5 if roic_series[0] > roic_series[1] else -1.5
        return _clamp(level_score * 0.6 + (level_score + trend_bonus) * 0.4)

    return level_score


def score_gross_margin_trend(data: dict, sector_data: dict) -> float | None:
    """#2 Gross margin trend — direction over 3+ quarters, sector-relative.

    Operating leverage sub-component: if margins are rising AND operating income
    grows faster than gross profit, a small bonus (0.3 pts) is added.

    Args:
        data:        Uses quarterly_income_stmt.
        sector_data: Expects sector_data["gross_margin_trend"] = list[float].

    Returns:
        Score 1–10, or None if fewer than 3 quarters available.
    """
    df      = data.get("quarterly_income_stmt", pd.DataFrame())
    rev_row = _get_row(df, "Total Revenue", "Revenue")
    gp_row  = _get_row(df, "Gross Profit")

    common = rev_row.index.intersection(gp_row.index)
    if len(common) < 3:
        return None

    # Most recent quarter first; use up to 6 quarters.
    dates   = sorted(common, reverse=True)[:6]
    margins = []
    for date in dates:
        rev = float(rev_row[date])
        gp  = float(gp_row[date])
        if rev != 0:
            margins.append(gp / rev)

    if len(margins) < 3:
        return None

    # Trend = most recent margin vs average of prior quarters.
    trend = margins[0] - (sum(margins[1:]) / len(margins[1:]))

    # Operating leverage bonus.
    op_bonus = 0.0
    oi_row = _get_row(df, "Operating Income", "EBIT", "Ebit")
    common_oi = rev_row.index.intersection(oi_row.index)
    if len(common_oi) >= 2 and len(dates) >= 2:
        try:
            d0, d1 = sorted(common_oi, reverse=True)[0], sorted(common_oi, reverse=True)[1]
            gp_growth = float(gp_row[d0]) / float(gp_row[d1]) - 1
            oi_growth = float(oi_row[d0]) / float(oi_row[d1]) - 1
            if gp_growth > 0 and oi_growth > gp_growth:
                op_bonus = 0.3
        except (ZeroDivisionError, KeyError):
            pass

    universe = sector_data.get("gross_margin_trend", [])
    if not universe:
        return None

    return _clamp(_percentile_score(trend, universe, higher_is_better=True) + op_bonus)


# ---------------------------------------------------------------------------
# Growth
# ---------------------------------------------------------------------------

def score_revenue_acceleration(data: dict, sector_data: dict) -> float | None:
    """#17 Revenue acceleration — current Q YoY growth minus prior Q YoY growth.

    Requires ≥6 quarters of revenue data (2 quarters of YoY comparison).

    Args:
        data:        Uses quarterly_income_stmt.
        sector_data: Expects sector_data["revenue_acceleration"] = list[float].

    Returns:
        Score 1–10, or None if fewer than 6 quarters available.
    """
    df      = data.get("quarterly_income_stmt", pd.DataFrame())
    rev_row = _get_row(df, "Total Revenue", "Revenue")

    if rev_row.empty or len(rev_row) < 6:
        return None

    rev = rev_row.sort_index(ascending=True).dropna()
    if len(rev) < 6:
        return None

    try:
        q0    = float(rev.iloc[-1])   # Current quarter.
        q1    = float(rev.iloc[-2])   # Prior quarter.
        q0_ya = float(rev.iloc[-5])   # Current quarter, year ago.
        q1_ya = float(rev.iloc[-6])   # Prior quarter, year ago.
    except IndexError:
        return None

    if q0_ya == 0 or q1_ya == 0:
        return None

    yoy_q0       = (q0 - q0_ya) / abs(q0_ya)
    yoy_q1       = (q1 - q1_ya) / abs(q1_ya)
    acceleration = yoy_q0 - yoy_q1

    universe = sector_data.get("revenue_acceleration", [])
    if not universe:
        return None

    return _percentile_score(acceleration, universe, higher_is_better=True)


def score_gross_profit_dollar_growth(data: dict, sector_data: dict) -> float | None:
    """#18 Gross profit dollar growth — YoY growth in absolute gross profit.

    Measures dollars, not margin. Rewards companies actually growing profit mass.

    Args:
        data:        Uses quarterly_income_stmt.
        sector_data: Expects sector_data["gross_profit_dollar_growth"] = list[float].

    Returns:
        Score 1–10, or None if fewer than 5 quarters available.
    """
    df     = data.get("quarterly_income_stmt", pd.DataFrame())
    gp_row = _get_row(df, "Gross Profit")

    if gp_row.empty or len(gp_row) < 5:
        return None

    gp = gp_row.sort_index(ascending=True).dropna()
    if len(gp) < 5:
        return None

    try:
        gp_now = float(gp.iloc[-1])
        gp_ya  = float(gp.iloc[-5])   # 4 quarters back = year ago.
    except IndexError:
        return None

    if gp_ya == 0:
        return None

    growth = (gp_now - gp_ya) / abs(gp_ya)

    universe = sector_data.get("gross_profit_dollar_growth", [])
    if not universe:
        return None

    return _percentile_score(growth, universe, higher_is_better=True)


# ---------------------------------------------------------------------------
# Balance sheet
# ---------------------------------------------------------------------------

def score_asset_growth(data: dict, sector_data: dict) -> float | None:
    """#20 Asset growth rate — YoY total asset growth. Lower is better.

    Returns None (excluded from scoring) if M&A activity exceeds
    MA_SPIKE_THRESHOLD (15% of total assets) in investing cash flows.

    Args:
        data:        Uses balance_sheet and cash_flow.
        sector_data: Expects sector_data["asset_growth"] = list[float].

    Returns:
        Score 1–10, None if M&A spike detected or data insufficient.
    """
    bs_df = data.get("balance_sheet", pd.DataFrame())
    cf_df = data.get("cash_flow",     pd.DataFrame())

    assets_row = _get_row(bs_df, "Total Assets")
    if assets_row.empty or len(assets_row) < 2:
        return None

    assets        = assets_row.dropna()
    current_assets = float(assets.iloc[0])
    prior_assets   = float(assets.iloc[1])

    if prior_assets == 0:
        return None

    asset_growth = (current_assets - prior_assets) / abs(prior_assets)

    # M&A detection — exclude score rather than penalize.
    acquisitions_row = _get_row(cf_df, "Purchase Of Business", "Acquisitions Net",
                                "Business Acquisitions And Disposals")
    if not acquisitions_row.empty:
        acquisitions = abs(_latest(acquisitions_row) or 0.0)
        if current_assets > 0 and (acquisitions / current_assets) > MA_SPIKE_THRESHOLD:
            logger.debug(
                "asset_growth excluded: M&A spike (%.1f%% of assets).",
                acquisitions / current_assets * 100,
            )
            return None

    universe = sector_data.get("asset_growth", [])
    if not universe:
        return None

    return _percentile_score(asset_growth, universe, higher_is_better=False)


def score_net_share_issuance(data: dict, sector_data: dict) -> float | None:
    """#21 Net share issuance — YoY change in shares outstanding.

    Dilution is a negative signal. Lower net issuance (or net buyback) is better.

    Args:
        data:        Uses balance_sheet.
        sector_data: Expects sector_data["net_share_issuance"] = list[float].

    Returns:
        Score 1–10, or None if share count data unavailable.
    """
    bs_df      = data.get("balance_sheet", pd.DataFrame())
    shares_row = _get_row(bs_df, "Ordinary Shares Number", "Share Issued",
                          "Common Stock Shares Outstanding")

    if shares_row.empty or len(shares_row) < 2:
        return None

    shares         = shares_row.dropna()
    current_shares = float(shares.iloc[0])
    prior_shares   = float(shares.iloc[1])

    if prior_shares == 0:
        return None

    net_issuance = (current_shares - prior_shares) / abs(prior_shares)

    universe = sector_data.get("net_share_issuance", [])
    if not universe:
        return None

    return _percentile_score(net_issuance, universe, higher_is_better=False)


# ---------------------------------------------------------------------------
# Insider
# ---------------------------------------------------------------------------

def score_insider_purchases(data: dict, sector_data: dict) -> float | None:
    """#24 Insider net purchases — open market buys by officers/directors, 90 days.

    Filters for transaction type "Purchase" (Form 4 code P) only.
    Excludes option exercises, grants, and automatic 10b5-1 plan sales.

    Args:
        data:        Uses data["insider_transactions"].
        sector_data: Expects sector_data["insider_purchases"] = list[float].

    Returns:
        Score 1–10, or None if no insider transaction data.
    """
    df: pd.DataFrame = data.get("insider_transactions", pd.DataFrame())
    if df.empty:
        return None

    df = df.copy()
    df.columns = [str(c).lower().strip() for c in df.columns]

    # Locate required columns.
    date_col   = next((c for c in df.columns if "date"        in c or "start" in c), None)
    txn_col    = next((c for c in df.columns if "transaction" in c), None)
    shares_col = next((c for c in df.columns if c == "shares"), None)

    if not all([date_col, txn_col, shares_col]):
        return None

    # Filter to lookback window.
    cutoff = datetime.now(timezone.utc) - timedelta(days=INSIDER_LOOKBACK_DAYS)
    try:
        df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="coerce")
        df = df[df[date_col] >= cutoff].copy()
    except Exception:
        return None

    if df.empty:
        return None

    # Keep only open-market purchases.
    is_purchase = df[txn_col].astype(str).str.lower().str.contains("purchase")
    purchases   = df[is_purchase]

    if purchases.empty:
        return None

    try:
        net_shares = float(purchases[shares_col].fillna(0).sum())
    except Exception:
        return None

    universe = sector_data.get("insider_purchases", [])
    if not universe:
        return None

    return _percentile_score(net_shares, universe, higher_is_better=True)
