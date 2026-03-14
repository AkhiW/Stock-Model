from __future__ import annotations

# scoring/macro.py — fetch macro data from FRED and determine the active regime.
#
# Public function:
#   get_macro_weights() -> tuple[dict[str, float], str]
#
# Returns the appropriate cluster weight dict and a regime label string.
# Regime label is passed to memo.py so the analyst note can reference it.
#
# Precedence rule: if both credit stress AND a PMI rule trigger simultaneously,
# credit stress takes full precedence (per spec).

import logging
import os

import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

from config import (
    BASE_WEIGHTS,
    FRED_HY_SPREAD_SERIES,
    FRED_PMI_FALLBACK_SERIES,
    FRED_PMI_SERIES,
    HY_SPREAD_PERCENTILE_WINDOW_MONTHS,
    HY_SPREAD_STRESS_PERCENTILE,
    HY_SPREAD_STRESS_RISE_BPS,
    HY_SPREAD_STRESS_RISE_MONTHS,
    PMI_EXPANSION_THRESHOLD,
    PMI_TREND_MONTHS,
    WEIGHTS_CREDIT_STRESS,
    WEIGHTS_PMI_FALLING,
    WEIGHTS_PMI_RISING,
)

logger = logging.getLogger(__name__)

# Regime label constants — used by memo.py.
REGIME_NORMAL        = "normal"
REGIME_CREDIT_STRESS = "credit_stress"
REGIME_PMI_RISING    = "pmi_rising"
REGIME_PMI_FALLING   = "pmi_falling"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_macro_weights() -> tuple[dict[str, float], str]:
    """Fetch macro data from FRED and return the active cluster weights.

    Evaluates both macro rules and applies the correct weight set.
    Credit stress takes full precedence if both rules trigger simultaneously.

    Returns:
        Tuple of:
            weights — dict[str, float] matching BASE_WEIGHTS keys.
            regime  — one of REGIME_* string constants.
    """
    load_dotenv()
    try:
        fred = _build_fred_client()
    except RuntimeError as exc:
        logger.error("%s Defaulting to base weights.", exc)
        return BASE_WEIGHTS, REGIME_NORMAL

    hy_stress = _is_credit_stress(fred)
    pmi_regime = _get_pmi_regime(fred)

    if hy_stress:
        logger.info("Macro regime: CREDIT STRESS — applying stress weights.")
        return WEIGHTS_CREDIT_STRESS, REGIME_CREDIT_STRESS

    if pmi_regime == REGIME_PMI_RISING:
        logger.info("Macro regime: PMI RISING — applying PMI-rising weights.")
        return WEIGHTS_PMI_RISING, REGIME_PMI_RISING

    if pmi_regime == REGIME_PMI_FALLING:
        logger.info("Macro regime: PMI FALLING — applying PMI-falling weights.")
        return WEIGHTS_PMI_FALLING, REGIME_PMI_FALLING

    logger.info("Macro regime: NORMAL — using base weights.")
    return BASE_WEIGHTS, REGIME_NORMAL


# ---------------------------------------------------------------------------
# Credit stress detection (Rule 1)
# ---------------------------------------------------------------------------

def _is_credit_stress(fred: Fred) -> bool:
    """Determine whether HY credit spreads signal a stress regime.

    Triggers if EITHER condition holds:
      1. Current spread is above the 12-month rolling 80th percentile.
      2. Spread has risen more than HY_SPREAD_STRESS_RISE_BPS in 3 months.

    Args:
        fred: Authenticated fredapi Fred client.

    Returns:
        True if credit stress regime is active.
    """
    try:
        # Fetch enough history for a 12-month percentile window.
        # BAMLH0A0HYM2 is daily — fetch 14 months to ensure full window.
        spread: pd.Series = fred.get_series(FRED_HY_SPREAD_SERIES)
        spread = spread.dropna().sort_index()
    except Exception as exc:
        logger.error("Failed to fetch HY spread from FRED: %s. Defaulting to normal.", exc)
        return False

    if len(spread) < 30:
        logger.warning("HY spread series too short (%d obs). Defaulting to normal.", len(spread))
        return False

    current_spread = float(spread.iloc[-1])

    # --- Trigger 1: above 12-month rolling 80th percentile ---
    window_days = HY_SPREAD_PERCENTILE_WINDOW_MONTHS * 21   # ~252 trading days
    window_data = spread.iloc[-window_days:] if len(spread) >= window_days else spread
    pct_80      = float(window_data.quantile(HY_SPREAD_STRESS_PERCENTILE / 100.0))

    above_percentile = current_spread > pct_80
    logger.debug(
        "HY spread: current=%.2f  80th_pct=%.2f  above=%s",
        current_spread, pct_80, above_percentile,
    )

    # --- Trigger 2: risen > 100bps over 3 months ---
    lookback_days      = HY_SPREAD_STRESS_RISE_MONTHS * 21
    spread_3m_ago_data = spread.iloc[-lookback_days:] if len(spread) >= lookback_days else spread
    spread_3m_ago      = float(spread_3m_ago_data.iloc[0])
    rise_bps           = (current_spread - spread_3m_ago) * 100  # Series is in %; convert to bps.

    risen_sharply = rise_bps > HY_SPREAD_STRESS_RISE_BPS
    logger.debug(
        "HY spread 3m rise: %.1f bps (threshold=%.0f bps)  triggered=%s",
        rise_bps, HY_SPREAD_STRESS_RISE_BPS, risen_sharply,
    )

    return above_percentile or risen_sharply


# ---------------------------------------------------------------------------
# PMI trend detection (Rule 2)
# ---------------------------------------------------------------------------

def _fetch_pmi_series(fred: Fred) -> tuple[pd.Series | None, bool]:
    """Fetch the manufacturing trend series, with fallback to IPMAN.

    Tries FRED_PMI_SERIES (ISM/MAN_PMI) first. If that raises any exception,
    falls back to FRED_PMI_FALLBACK_SERIES (IPMAN).

    Args:
        fred: Authenticated fredapi Fred client.

    Returns:
        Tuple of (series or None, using_fallback flag).
    """
    try:
        series = fred.get_series(FRED_PMI_SERIES).dropna().sort_index()
        logger.info("PMI: using ISM/MAN_PMI (%d obs).", len(series))
        return series, False
    except Exception as exc:
        logger.warning("ISM/MAN_PMI unavailable (%s). Falling back to %s.",
                       exc, FRED_PMI_FALLBACK_SERIES)

    try:
        series = fred.get_series(FRED_PMI_FALLBACK_SERIES).dropna().sort_index()
        logger.info("PMI: using %s fallback (%d obs).", FRED_PMI_FALLBACK_SERIES, len(series))
        return series, True
    except Exception as exc:
        logger.error("Both PMI series failed: %s. Defaulting to normal.", exc)
        return None, False

def _get_pmi_regime(fred: Fred) -> str:
    """Determine the PMI sub-regime from the 3-month manufacturing trend.

    Tries FRED_PMI_SERIES (ISM/MAN_PMI) first. If that fails, falls back to
    FRED_PMI_FALLBACK_SERIES (IPMAN — Industrial Production: Manufacturing).

    For the ISM series (0–100 scale): expansion threshold = PMI_EXPANSION_THRESHOLD (50).
    For IPMAN (index scale): expansion threshold = series' own 12-month rolling average.

    PMI_RISING:  Each of the last 3 months higher than the prior month
                 AND current reading is in expansion territory.
    PMI_FALLING: Each of the last 3 months lower than the prior month.
    Otherwise:   REGIME_NORMAL.

    Args:
        fred: Authenticated fredapi Fred client.

    Returns:
        One of REGIME_PMI_RISING, REGIME_PMI_FALLING, or REGIME_NORMAL.
    """
    pmi, using_fallback = _fetch_pmi_series(fred)
    if pmi is None:
        return REGIME_NORMAL

    required = PMI_TREND_MONTHS + 1
    if len(pmi) < required:
        logger.warning("PMI series too short (%d obs). Defaulting to normal.", len(pmi))
        return REGIME_NORMAL

    recent      = pmi.iloc[-required:].values.tolist()
    current_val = recent[-1]

    rising  = all(recent[i] > recent[i - 1] for i in range(1, len(recent)))
    falling = all(recent[i] < recent[i - 1] for i in range(1, len(recent)))

    # Expansion threshold: absolute 50 for ISM, rolling mean for IPMAN.
    if using_fallback:
        window_mean    = float(pmi.iloc[-12:].mean()) if len(pmi) >= 12 else float(pmi.mean())
        in_expansion   = current_val > window_mean
        threshold_desc = f"12m avg={window_mean:.1f}"
    else:
        in_expansion   = current_val > PMI_EXPANSION_THRESHOLD
        threshold_desc = f"threshold={PMI_EXPANSION_THRESHOLD}"

    logger.debug(
        "PMI (%s) last %d months: %s  current=%.1f  %s  rising=%s  falling=%s",
        "IPMAN" if using_fallback else "ISM",
        required, [round(v, 1) for v in recent],
        current_val, threshold_desc, rising, falling,
    )

    if rising and in_expansion:
        return REGIME_PMI_RISING

    if falling:
        return REGIME_PMI_FALLING

    return REGIME_NORMAL


# ---------------------------------------------------------------------------
# FRED client
# ---------------------------------------------------------------------------

def _build_fred_client() -> Fred:
    """Construct a fredapi Fred client using the FRED_API_KEY env variable.

    A FRED API key is required. Get one free at:
    https://fred.stlouisfed.org/docs/api/api_key.html
    Add it to .env as FRED_API_KEY=your_key_here.

    Returns:
        Configured Fred instance.

    Raises:
        RuntimeError: If FRED_API_KEY is not set in the environment.
    """
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise RuntimeError(
            "FRED_API_KEY is not set. Get a free key at "
            "https://fred.stlouisfed.org/docs/api/api_key.html "
            "and add it to your .env file."
        )
    return Fred(api_key=api_key)
