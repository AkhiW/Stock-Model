from __future__ import annotations

# scoring/scorer.py — final weighted score, ranking, and top 5 selection.
#
# Public functions:
#   score_all_tickers(tickers, all_data, prices, weights) -> pd.DataFrame
#   select_top_n(scores_df, all_data, sector_data_by_sector, prices, weights, regime, n) -> list[dict]
#
# Two-pass architecture:
#   Pass 1 — extract raw metric values for every ticker, group by sector,
#             build sector_data dicts (universe distributions for percentile ranking).
#   Pass 2 — call compute_cluster_scores() per ticker, apply weights, rank.
#
# Short interest filter is applied before Pass 1 so filtered tickers never
# enter the sector universe.

import logging
from typing import Any

import pandas as pd

from config import (
    BASE_WEIGHTS,
    FETCH_FAILURE_ABORT_FRACTION,
    INSIDER_LOOKBACK_DAYS,
    MA_SPIKE_THRESHOLD,
    MIN_ANALYST_COVERAGE,
    REVISION_MAGNITUDE_CAP,
    SHORT_INTEREST_FILTER_QUANTILE,
    SURPRISE_HISTORY_DIR,
)
from scoring.clusters import compute_cluster_scores

logger = logging.getLogger(__name__)

# Column names for the output DataFrame.
_CLUSTER_COLS = [
    "earnings_quality_score",
    "momentum_score",
    "value_score",
    "profitability_score",
    "growth_score",
    "balance_sheet_score",
    "insider_score",
]

# Maps cluster name to its output column name.
_CLUSTER_TO_COL = {c.replace("_score", ""): c for c in _CLUSTER_COLS}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def score_all_tickers(
    tickers: list[str],
    all_data: dict[str, dict[str, Any]],
    prices: pd.DataFrame,
    weights: dict[str, float],
) -> pd.DataFrame:
    """Score all tickers and return a ranked DataFrame.

    Args:
        tickers:  Full list of S&P 500 tickers (pre-normalized).
        all_data: Dict of ticker → fundamentals dict (from cache/fetcher).
                  Only tickers present in all_data are scored.
        prices:   Bulk price DataFrame (dates × tickers) from cache.
        weights:  Active cluster weights from macro.py.

    Returns:
        DataFrame with columns: ticker, sector, final_score, rank,
        [cluster]_score × 7, short_filtered, fetch_stale.
        Sorted by rank ascending (rank 1 = best score).
    """
    # --- Short interest filter ---
    eligible, filtered_out = _apply_short_interest_filter(all_data)
    logger.info(
        "Short interest filter: %d eligible, %d excluded.", len(eligible), len(filtered_out)
    )

    if not eligible:
        logger.error("No eligible tickers after short interest filter.")
        return pd.DataFrame()

    # --- Pass 1: extract raw metrics, build sector distributions ---
    logger.info("Pass 1: extracting raw metrics for sector universe construction.")
    raw_metrics_by_ticker: dict[str, dict[str, float | None]] = {}

    for ticker in eligible:
        data = all_data[ticker]
        price_series = _get_price_series(ticker, prices)
        data_with_prices = {**data, "prices": price_series,
                            "surprise_history": _load_surprise_history(ticker)}
        raw_metrics_by_ticker[ticker] = _extract_raw_metrics(data_with_prices)

    sector_map = _build_sector_map(eligible, all_data)
    sector_data_by_sector = _build_sector_data(raw_metrics_by_ticker, sector_map)

    # --- Pass 2: score each ticker ---
    logger.info("Pass 2: scoring %d tickers.", len(eligible))
    rows: list[dict[str, Any]] = []

    for ticker in eligible:
        data = all_data[ticker]
        sector = data.get("info", {}).get("sector", "Unknown")
        sector_data = sector_data_by_sector.get(sector, {})
        price_series = _get_price_series(ticker, prices)
        data_with_prices = {**data, "prices": price_series,
                            "surprise_history": _load_surprise_history(ticker)}

        cluster_scores = compute_cluster_scores(data_with_prices, sector_data)
        final_score    = _apply_weights(cluster_scores, weights)

        row: dict[str, Any] = {
            "ticker":         ticker,
            "sector":         sector,
            "final_score":    final_score,
            "short_filtered": False,
            "fetch_stale":    data.get("_stale", False),
        }
        for cluster_name, col in _CLUSTER_TO_COL.items():
            row[col] = cluster_scores.get(cluster_name)

        rows.append(row)

    # Mark filtered-out tickers with None scores for completeness.
    for ticker in filtered_out:
        data = all_data.get(ticker, {})
        row = {
            "ticker":         ticker,
            "sector":         data.get("info", {}).get("sector", "Unknown"),
            "final_score":    None,
            "short_filtered": True,
            "fetch_stale":    data.get("_stale", False),
        }
        for col in _CLUSTER_COLS:
            row[col] = None
        rows.append(row)

    df = pd.DataFrame(rows)

    # Rank eligible tickers only (higher score = better rank = lower number).
    scored = df[df["final_score"].notna()].copy()
    scored["rank"] = scored["final_score"].rank(ascending=False, method="min").astype(int)
    unscored = df[df["final_score"].isna()].copy()
    unscored["rank"] = None

    result = pd.concat([scored, unscored], ignore_index=True)
    result["rank"] = pd.to_numeric(result["rank"], errors="coerce")
    result = result.sort_values("rank", na_position="last").reset_index(drop=True)

    logger.info(
        "Scoring complete. %d tickers scored. Top score: %.2f",
        scored["final_score"].count(),
        scored["final_score"].max() if not scored.empty else 0,
    )
    return result


def select_top_n(
    scores_df: pd.DataFrame,
    all_data: dict[str, dict[str, Any]],
    sector_data_by_sector: dict[str, dict[str, list[float]]],
    prices: pd.DataFrame,
    weights: dict[str, float],
    regime: str,
    n: int = 5,
) -> list[dict[str, Any]]:
    """Return the top n scored tickers with full detail for memo generation.

    Each returned dict contains everything memo.py needs to write an analyst note.

    Args:
        scores_df:           Output of score_all_tickers().
        all_data:            Full fundamentals dict (ticker -> data).
        sector_data_by_sector: Sector universe distributions (built in Pass 1).
        prices:              Bulk price DataFrame.
        weights:             Active cluster weights.
        regime:              Macro regime label from macro.py.
        n:                   Number of top tickers to return (default 5).

    Returns:
        List of up to n dicts, one per top-ranked ticker, sorted rank 1 -> n.
    """
    top_df = (
        scores_df[scores_df["short_filtered"] == False]
        .dropna(subset=["final_score"])
        .nsmallest(n, "rank")
    )

    results: list[dict[str, Any]] = []

    for _, row in top_df.iterrows():
        ticker = row["ticker"]
        sector = row["sector"]
        data   = all_data.get(ticker, {})
        info   = data.get("info", {})

        cluster_scores = {
            cluster: row.get(col)
            for cluster, col in _CLUSTER_TO_COL.items()
        }

        results.append({
            "ticker":         ticker,
            "company_name":   info.get("longName", ticker),
            "sector":         sector,
            "final_score":    round(float(row["final_score"]), 2),
            "rank":           int(row["rank"]),
            "cluster_scores": {k: round(v, 2) if v is not None else None
                               for k, v in cluster_scores.items()},
            "cluster_weights": weights,
            "macro_regime":   regime,
            "raw_metrics":    _extract_raw_metrics(
                                  {**data,
                                   "prices": _get_price_series(ticker, prices),
                                   "surprise_history": _load_surprise_history(ticker)}
                              ),
        })

    return results


def build_sector_data(
    tickers: list[str],
    all_data: dict[str, dict[str, Any]],
    prices: pd.DataFrame,
) -> dict[str, dict[str, list[float]]]:
    """Build sector universe distributions for all eligible tickers.

    Exposed publicly so select_top5 can receive the same sector_data that
    was used during scoring (avoids recomputing it).

    Args:
        tickers:  Eligible (non-filtered) tickers.
        all_data: Fundamentals dict.
        prices:   Bulk price DataFrame.

    Returns:
        Dict of sector → sector_data dict (metric → list of raw values).
    """
    raw_metrics_by_ticker: dict[str, dict[str, float | None]] = {}
    for ticker in tickers:
        data = all_data[ticker]
        data_with_prices = {**data, "prices": _get_price_series(ticker, prices),
                            "surprise_history": _load_surprise_history(ticker)}
        raw_metrics_by_ticker[ticker] = _extract_raw_metrics(data_with_prices)

    sector_map = _build_sector_map(tickers, all_data)
    return _build_sector_data(raw_metrics_by_ticker, sector_map)


# ---------------------------------------------------------------------------
# Short interest filter
# ---------------------------------------------------------------------------

def _apply_short_interest_filter(
    all_data: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Exclude the top quintile of tickers by short interest.

    Uses shortPercentOfFloat from ticker.info. Tickers missing this field
    are treated as having zero short interest (not excluded).

    Args:
        all_data: Fundamentals dict for all tickers.

    Returns:
        Tuple of (eligible tickers, filtered-out tickers).
    """
    short_interest: dict[str, float] = {}
    for ticker, data in all_data.items():
        si = data.get("info", {}).get("shortPercentOfFloat")
        short_interest[ticker] = float(si) if si is not None else 0.0

    if not short_interest:
        return list(all_data.keys()), []

    si_series  = pd.Series(short_interest)
    cutoff     = float(si_series.quantile(SHORT_INTEREST_FILTER_QUANTILE))
    eligible   = sorted(t for t, v in short_interest.items() if v <= cutoff)
    excluded   = sorted(t for t, v in short_interest.items() if v > cutoff)

    logger.debug("Short interest cutoff: %.2f%%  excluded %d tickers.", cutoff * 100, len(excluded))
    return eligible, excluded


# ---------------------------------------------------------------------------
# Sector grouping and universe construction
# ---------------------------------------------------------------------------

def _build_sector_map(
    tickers: list[str],
    all_data: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Map each ticker to its sector string.

    Args:
        tickers:  List of eligible tickers.
        all_data: Fundamentals dict.

    Returns:
        Dict of ticker → sector string.
    """
    return {
        t: all_data[t].get("info", {}).get("sector", "Unknown")
        for t in tickers
    }


def _build_sector_data(
    raw_metrics_by_ticker: dict[str, dict[str, float | None]],
    sector_map: dict[str, str],
) -> dict[str, dict[str, list[float]]]:
    """Aggregate raw metric values into per-sector universe lists.

    For each sector, produces a dict of metric_name → list of non-None floats
    across all tickers in that sector. This is the sector_data passed to
    indicator functions for percentile ranking.

    Args:
        raw_metrics_by_ticker: ticker → raw_metrics dict.
        sector_map:            ticker → sector string.

    Returns:
        sector → sector_data dict.
    """
    # Group tickers by sector.
    sectors: dict[str, list[str]] = {}
    for ticker, sector in sector_map.items():
        sectors.setdefault(sector, []).append(ticker)

    sector_data_by_sector: dict[str, dict[str, list[float]]] = {}

    for sector, sector_tickers in sectors.items():
        aggregated: dict[str, list[float]] = {}
        for ticker in sector_tickers:
            for metric, value in raw_metrics_by_ticker.get(ticker, {}).items():
                if value is not None and not _is_bad(value):
                    aggregated.setdefault(metric, []).append(value)
        sector_data_by_sector[sector] = aggregated

    return sector_data_by_sector


def _is_bad(value: float) -> bool:
    """Return True if a float is NaN or infinite."""
    import math
    return math.isnan(value) or math.isinf(value)


# ---------------------------------------------------------------------------
# Weighted score calculation with reweighting for None clusters
# ---------------------------------------------------------------------------

def _apply_weights(
    cluster_scores: dict[str, float | None],
    weights: dict[str, float],
) -> float | None:
    """Compute final weighted score, reweighting proportionally around None clusters.

    When a cluster returns None (e.g. earnings_quality with low analyst coverage,
    or an indicator cluster with all-missing data), its weight is redistributed
    proportionally across the remaining scored clusters.

    Args:
        cluster_scores: Dict of cluster → score or None.
        weights:        Active weight dict (must match cluster_scores keys).

    Returns:
        Final weighted score, or None if no clusters produced a score.
    """
    valid = {k: v for k, v in cluster_scores.items() if v is not None}
    if not valid:
        return None

    valid_weights = {k: weights.get(k, 0.0) for k in valid}
    total_weight  = sum(valid_weights.values())

    if total_weight == 0:
        return None

    final = sum(valid[k] * valid_weights[k] / total_weight for k in valid)
    return round(final, 4)


# ---------------------------------------------------------------------------
# Raw metric extraction (Pass 1 — mirrors indicator logic without ranking)
# ---------------------------------------------------------------------------

def _extract_raw_metrics(data: dict[str, Any]) -> dict[str, float | None]:
    """Extract raw metric values for one ticker.

    These values populate the sector_data universe distributions used by
    indicator functions for percentile ranking. Logic mirrors indicators.py
    but stops before the _percentile_score() call.

    Args:
        data: Ticker data dict with prices and surprise_history injected.

    Returns:
        Dict of metric_name → raw float value (or None if unavailable).
    """
    return {
        "revision_breadth":           _raw_revision_breadth(data),
        "revision_magnitude":         _raw_revision_magnitude(data),
        "accruals_ratio":             _raw_accruals_ratio(data),
        "sue_raw_surprises":          _raw_eps_surprise(data),
        "sue_scores":                 _raw_sue(data),
        "momentum_12_1":              _raw_momentum(data),
        "fcf_yield":                  _raw_fcf_yield(data),
        "ev_ebitda":                  _raw_ev_ebitda(data),
        "shareholder_yield":          _raw_shareholder_yield(data),
        "roic":                       _raw_roic(data),
        "gross_margin_trend":         _raw_gross_margin_trend(data),
        "revenue_acceleration":       _raw_revenue_acceleration(data),
        "gross_profit_dollar_growth": _raw_gross_profit_dollar_growth(data),
        "asset_growth":               _raw_asset_growth(data),
        "net_share_issuance":         _raw_net_share_issuance(data),
        "insider_purchases":          _raw_insider_purchases(data),
    }


# -- Raw metric helpers -----------------------------------------------------
# Each mirrors the computation in indicators.py up to the point of returning
# the raw float. No percentile ranking here.

def _row(df: pd.DataFrame, *names: str) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    for n in names:
        if n in df.index:
            return df.loc[n].dropna()
    return pd.Series(dtype=float)


def _latest(s: pd.Series) -> float | None:
    clean = s.dropna()
    return float(clean.iloc[0]) if not clean.empty else None


def _raw_revision_breadth(data: dict) -> float | None:
    df = data.get("eps_revisions", pd.DataFrame())
    if df.empty:
        return None
    row = df.loc["0q"] if "0q" in df.index else (df.iloc[0] if not df.empty else None)
    if row is None:
        return None
    up, down = float(row.get("upLast30days", 0) or 0), float(row.get("downLast30days", 0) or 0)
    return up / (up + down) if (up + down) >= MIN_ANALYST_COVERAGE else None


def _raw_revision_magnitude(data: dict) -> float | None:
    df = data.get("eps_trend", pd.DataFrame())
    if df.empty:
        return None
    row = df.loc["0q"] if "0q" in df.index else (df.iloc[0] if not df.empty else None)
    if row is None:
        return None
    current, ago = row.get("current"), row.get("30daysAgo")
    if current is None or ago is None or float(ago) == 0:
        return None
    raw = (float(current) - float(ago)) / abs(float(ago))
    return max(-REVISION_MAGNITUDE_CAP, min(REVISION_MAGNITUDE_CAP, raw))


def _raw_accruals_ratio(data: dict) -> float | None:
    ni  = _latest(_row(data.get("income_stmt",   pd.DataFrame()), "Net Income"))
    cfo = _latest(_row(data.get("cash_flow",     pd.DataFrame()), "Operating Cash Flow"))
    assets = _row(data.get("balance_sheet", pd.DataFrame()), "Total Assets").dropna()
    if ni is None or cfo is None or len(assets) < 2:
        return None
    avg_assets = (float(assets.iloc[0]) + float(assets.iloc[1])) / 2.0
    return (ni - cfo) / avg_assets if avg_assets != 0 else None


def _raw_eps_surprise(data: dict) -> float | None:
    df = data.get("earnings_history", pd.DataFrame())
    if df.empty:
        return None
    for col in ["epsDifference", "surprise"]:
        if col in df.columns:
            return _latest(df[col].sort_index(ascending=False))
    return None


def _raw_sue(data: dict) -> float | None:
    raw = _raw_eps_surprise(data)
    if raw is None:
        return None
    history = data.get("surprise_history", [])
    if len(history) < 4:
        return None
    std_dev = float(pd.Series(history).std())
    return raw / std_dev if std_dev != 0 else None


def _raw_momentum(data: dict) -> float | None:
    prices = data.get("prices", pd.Series(dtype=float))
    if prices.empty or len(prices) < 240:
        return None
    p = prices.sort_index().dropna()
    try:
        p_1m  = float(p.iloc[-21])
        p_12m = float(p.iloc[-252]) if len(p) >= 252 else float(p.iloc[0])
        return (p_1m - p_12m) / p_12m if p_12m != 0 else None
    except (IndexError, ZeroDivisionError):
        return None


def _raw_fcf_yield(data: dict) -> float | None:
    ev = data.get("info", {}).get("enterpriseValue")
    if not ev or float(ev) <= 0:
        return None
    cfo_row = _row(data.get("cash_flow", pd.DataFrame()), "Operating Cash Flow")
    cap_row = _row(data.get("cash_flow", pd.DataFrame()), "Capital Expenditure")
    common  = cfo_row.index.intersection(cap_row.index)[:3]
    if common.empty:
        return None
    yields = [(float(cfo_row[d]) + float(cap_row[d])) / float(ev) for d in common]
    return sum(yields) / len(yields)


def _raw_ev_ebitda(data: dict) -> float | None:
    ev = data.get("info", {}).get("enterpriseValue")
    if not ev or float(ev) <= 0:
        return None
    ebit = _latest(_row(data.get("income_stmt", pd.DataFrame()),
                        "EBIT", "Operating Income", "Ebit"))
    da   = _latest(_row(data.get("cash_flow", pd.DataFrame()),
                        "Depreciation And Amortization", "Reconciled Depreciation",
                        "Depreciation Amortization Depletion")) or 0.0
    if ebit is None:
        return None
    ebitda = ebit + da
    return float(ev) / ebitda if ebitda > 0 else None


def _raw_shareholder_yield(data: dict) -> float | None:
    mc = data.get("info", {}).get("marketCap")
    if not mc or float(mc) <= 0:
        return None
    cf = data.get("cash_flow", pd.DataFrame())
    rep = abs(_latest(_row(cf, "Repurchase Of Capital Stock", "Common Stock Repurchased")) or 0.0)
    iss = abs(_latest(_row(cf, "Issuance Of Capital Stock", "Common Stock Issued",
                           "Proceeds From Stock Option Exercised")) or 0.0)
    div = abs(_latest(_row(cf, "Cash Dividends Paid", "Payment Of Dividends",
                           "Common Stock Dividend Paid")) or 0.0)
    return (rep - iss + div) / float(mc)


def _raw_roic(data: dict) -> float | None:
    is_df = data.get("income_stmt",   pd.DataFrame())
    bs_df = data.get("balance_sheet", pd.DataFrame())
    ebit_row = _row(is_df, "EBIT", "Operating Income", "Ebit")
    ic_row   = _row(bs_df, "Invested Capital")
    if ic_row.empty:
        eq   = _row(bs_df, "Common Stock Equity", "Stockholders Equity",
                    "Total Equity Gross Minority Interest")
        debt = _row(bs_df, "Total Debt", "Long Term Debt And Capital Lease Obligation")
        common = eq.index.intersection(debt.index)
        if common.empty:
            return None
        ic_row = (eq.reindex(common) + debt.reindex(common)).dropna()
    if ic_row.empty or ebit_row.empty:
        return None
    date = ebit_row.index[0]
    if date not in ic_row.index:
        return None
    ebit, ic = float(ebit_row[date]), float(ic_row[date])
    return (ebit * 0.79) / ic if ic != 0 else None  # Default 21% tax rate.


def _raw_gross_margin_trend(data: dict) -> float | None:
    df      = data.get("quarterly_income_stmt", pd.DataFrame())
    rev_row = _row(df, "Total Revenue", "Revenue")
    gp_row  = _row(df, "Gross Profit")
    common  = sorted(rev_row.index.intersection(gp_row.index), reverse=True)[:6]
    if len(common) < 3:
        return None
    margins = [float(gp_row[d]) / float(rev_row[d])
               for d in common if float(rev_row[d]) != 0]
    if len(margins) < 3:
        return None
    return margins[0] - (sum(margins[1:]) / len(margins[1:]))


def _raw_revenue_acceleration(data: dict) -> float | None:
    df      = data.get("quarterly_income_stmt", pd.DataFrame())
    rev_row = _row(df, "Total Revenue", "Revenue")
    if rev_row.empty or len(rev_row) < 6:
        return None
    rev = rev_row.sort_index(ascending=True).dropna()
    if len(rev) < 6:
        return None
    try:
        q0, q1     = float(rev.iloc[-1]), float(rev.iloc[-2])
        q0ya, q1ya = float(rev.iloc[-5]), float(rev.iloc[-6])
    except IndexError:
        return None
    if q0ya == 0 or q1ya == 0:
        return None
    return ((q0 - q0ya) / abs(q0ya)) - ((q1 - q1ya) / abs(q1ya))


def _raw_gross_profit_dollar_growth(data: dict) -> float | None:
    df     = data.get("quarterly_income_stmt", pd.DataFrame())
    gp_row = _row(df, "Gross Profit")
    if gp_row.empty or len(gp_row) < 5:
        return None
    gp = gp_row.sort_index(ascending=True).dropna()
    if len(gp) < 5:
        return None
    try:
        now, ya = float(gp.iloc[-1]), float(gp.iloc[-5])
    except IndexError:
        return None
    return (now - ya) / abs(ya) if ya != 0 else None


def _raw_asset_growth(data: dict) -> float | None:
    bs_df  = data.get("balance_sheet", pd.DataFrame())
    cf_df  = data.get("cash_flow",     pd.DataFrame())
    assets = _row(bs_df, "Total Assets").dropna()
    if len(assets) < 2:
        return None
    cur, prior = float(assets.iloc[0]), float(assets.iloc[1])
    if prior == 0:
        return None
    growth = (cur - prior) / abs(prior)
    # M&A exclusion.
    acq_row = _row(cf_df, "Purchase Of Business", "Acquisitions Net",
                   "Business Acquisitions And Disposals")
    if not acq_row.empty:
        acq = abs(_latest(acq_row) or 0.0)
        if cur > 0 and acq / cur > MA_SPIKE_THRESHOLD:
            return None
    return growth


def _raw_net_share_issuance(data: dict) -> float | None:
    shares = _row(data.get("balance_sheet", pd.DataFrame()),
                  "Ordinary Shares Number", "Share Issued",
                  "Common Stock Shares Outstanding").dropna()
    if len(shares) < 2:
        return None
    cur, prior = float(shares.iloc[0]), float(shares.iloc[1])
    return (cur - prior) / abs(prior) if prior != 0 else None


def _raw_insider_purchases(data: dict) -> float | None:
    from datetime import datetime, timedelta, timezone
    df = data.get("insider_transactions", pd.DataFrame())
    if df.empty:
        return None
    df = df.copy()
    df.columns = [str(c).lower().strip() for c in df.columns]
    date_col   = next((c for c in df.columns if "date" in c or "start" in c), None)
    txn_col    = next((c for c in df.columns if "transaction" in c), None)
    shares_col = next((c for c in df.columns if c == "shares"), None)
    if not all([date_col, txn_col, shares_col]):
        return None
    cutoff = datetime.now(timezone.utc) - timedelta(days=INSIDER_LOOKBACK_DAYS)
    try:
        df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="coerce")
        df = df[df[date_col] >= cutoff]
    except Exception:
        return None
    buys = df[df[txn_col].astype(str).str.lower().str.contains("purchase")]
    if buys.empty:
        return None
    try:
        return float(buys[shares_col].fillna(0).sum())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _get_price_series(ticker: str, prices: pd.DataFrame) -> pd.Series:
    """Extract one ticker's Close price Series from the bulk prices DataFrame.

    Handles both legacy single-level (ticker columns) and new MultiIndex
    (metric, ticker) OHLC formats.

    Args:
        ticker: Normalized ticker symbol.
        prices: Bulk price DataFrame.

    Returns:
        Close price Series for the ticker, or empty Series if not found.
    """
    if prices is None or prices.empty:
        return pd.Series(dtype=float)

    if isinstance(prices.columns, pd.MultiIndex):
        # OHLC format: columns are (metric, ticker).
        if ("Close", ticker) in prices.columns:
            return prices[("Close", ticker)].dropna()
        return pd.Series(dtype=float)

    # Legacy single-level format: columns are ticker symbols.
    if ticker not in prices.columns:
        return pd.Series(dtype=float)
    return prices[ticker].dropna()


def _load_surprise_history(ticker: str) -> list[float]:
    """Load per-ticker EPS surprise history from disk.

    Falls back to an empty list on first run or if the file is missing.
    The SUE indicator handles the empty-history case by using cross-sectional std dev.

    Args:
        ticker: Normalized ticker symbol.

    Returns:
        List of historical raw EPS surprises (float), oldest first.
    """
    import json
    path = SURPRISE_HISTORY_DIR / f"{ticker}.json"
    if not path.exists():
        return []
    try:
        with path.open() as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Could not load surprise history for %s: %s", ticker, exc)
        return []
