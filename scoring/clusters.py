from __future__ import annotations

# scoring/clusters.py — aggregates indicator scores into 7 cluster scores.
#
# Public function:
#   compute_cluster_scores(data, sector_data) -> dict[str, float | None]
#
# Returns a dict keyed by cluster name. A None value means the cluster is
# excluded from scoring (e.g. earnings_quality when analyst coverage is too low).
# scorer.py handles reweighting when clusters are None.

import logging
from typing import Any, Callable

import pandas as pd

from config import MIN_ANALYST_COVERAGE, SCORE_MIN, SCORE_MAX
from scoring.indicators import (
    compute_dispersion_penalty,
    score_accruals_ratio,
    score_asset_growth,
    score_ev_ebitda,
    score_fcf_yield,
    score_gross_margin_trend,
    score_gross_profit_dollar_growth,
    score_insider_purchases,
    score_momentum_12_1,
    score_net_share_issuance,
    score_revenue_acceleration,
    score_revision_breadth,
    score_revision_magnitude,
    score_roic,
    score_shareholder_yield,
    score_sue,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cluster membership — defines which indicators belong to each cluster.
# Order within each list does not affect scoring (equal-weighted average).
# ---------------------------------------------------------------------------

_CLUSTER_INDICATORS: dict[str, list[Callable]] = {
    "earnings_quality": [
        score_revision_breadth,
        score_revision_magnitude,
        score_accruals_ratio,
        score_sue,
    ],
    "momentum": [
        score_momentum_12_1,
    ],
    "value": [
        score_fcf_yield,
        score_ev_ebitda,
        score_shareholder_yield,
    ],
    "profitability": [
        score_roic,
        score_gross_margin_trend,
    ],
    "growth": [
        score_revenue_acceleration,
        score_gross_profit_dollar_growth,
    ],
    "balance_sheet": [
        score_asset_growth,
        score_net_share_issuance,
    ],
    "insider": [
        score_insider_purchases,
    ],
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_cluster_scores(
    data: dict[str, Any],
    sector_data: dict[str, Any],
) -> dict[str, float | None]:
    """Compute all 7 cluster scores for one ticker.

    Calls every indicator function, averages non-None scores within each
    cluster, and applies the dispersion modifier to earnings_quality.

    If analyst coverage is below MIN_ANALYST_COVERAGE the entire
    earnings_quality cluster is set to None. scorer.py is responsible for
    proportionally redistributing that cluster's weight to the others.

    Args:
        data:        Full data dict for one ticker (from fetcher + prices injected).
        sector_data: Pre-computed sector universe distributions for each metric.

    Returns:
        Dict mapping cluster name → cluster score (1–10) or None.
        Keys always match BASE_WEIGHTS in config.py.
    """
    scores: dict[str, float | None] = {}

    # --- Earnings quality: coverage check first ---
    if not _has_analyst_coverage(data):
        logger.info("earnings_quality zeroed: analyst coverage below threshold (%d).",
                    MIN_ANALYST_COVERAGE)
        scores["earnings_quality"] = None
    else:
        eq_score = _aggregate("earnings_quality", data, sector_data)
        if eq_score is not None:
            penalty = compute_dispersion_penalty(data, sector_data)
            if penalty < 1.0:
                logger.debug("Dispersion penalty %.0f%% applied to earnings_quality.",
                             (1.0 - penalty) * 100)
            eq_score = _clamp(eq_score * penalty)
        scores["earnings_quality"] = eq_score

    # --- All other clusters ---
    for cluster in ("momentum", "value", "profitability", "growth", "balance_sheet", "insider"):
        scores[cluster] = _aggregate(cluster, data, sector_data)

    _log_cluster_summary(scores)
    return scores


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _aggregate(
    cluster: str,
    data: dict[str, Any],
    sector_data: dict[str, Any],
) -> float | None:
    """Call all indicator functions for a cluster and equal-weight average the results.

    Indicators that return None (insufficient data) are dropped from the average.
    If all indicators return None, the cluster itself returns None.

    Args:
        cluster:     Cluster name key in _CLUSTER_INDICATORS.
        data:        Ticker data dict.
        sector_data: Sector universe distributions.

    Returns:
        Equal-weighted average of valid indicator scores, or None.
    """
    valid_scores: list[float] = []

    for fn in _CLUSTER_INDICATORS[cluster]:
        try:
            score = fn(data, sector_data)
        except Exception as exc:
            logger.warning("Indicator %s raised an exception: %s", fn.__name__, exc)
            score = None

        if score is not None:
            valid_scores.append(score)
        else:
            logger.debug("%s returned None for cluster %s.", fn.__name__, cluster)

    if not valid_scores:
        logger.debug("Cluster %s: all indicators returned None.", cluster)
        return None

    return round(sum(valid_scores) / len(valid_scores), 4)


def _has_analyst_coverage(data: dict[str, Any]) -> bool:
    """Check whether this ticker meets the minimum analyst coverage requirement.

    Reads upLast30days + downLast30days from eps_revisions for the current
    quarter row. Returns False if data is missing or total count is below
    MIN_ANALYST_COVERAGE.

    Args:
        data: Ticker data dict.

    Returns:
        True if coverage meets threshold.
    """
    df: pd.DataFrame = data.get("eps_revisions", pd.DataFrame())
    if df.empty:
        return False

    try:
        row = df.loc["0q"] if "0q" in df.index else df.iloc[0]
        up   = float(row.get("upLast30days",   0) or 0)
        down = float(row.get("downLast30days", 0) or 0)
        return (up + down) >= MIN_ANALYST_COVERAGE
    except Exception:
        return False


def _clamp(score: float) -> float:
    """Clamp a score to [SCORE_MIN, SCORE_MAX].

    Args:
        score: Raw score value.

    Returns:
        Clamped score.
    """
    return max(SCORE_MIN, min(SCORE_MAX, score))


def _log_cluster_summary(scores: dict[str, float | None]) -> None:
    """Log a one-line summary of all cluster scores at DEBUG level.

    Args:
        scores: Dict of cluster name → score.
    """
    parts = []
    for name, val in scores.items():
        parts.append(f"{name[:3]}={val:.2f}" if val is not None else f"{name[:3]}=None")
    logger.debug("Cluster scores: %s", "  ".join(parts))
