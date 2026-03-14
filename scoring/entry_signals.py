from __future__ import annotations

# scoring/entry_signals.py — entry timing classifier, price targets, stop loss.
#
# Public functions:
#   classify_entry(ticker, prices_ohlc) -> dict
#   compute_price_target(ticker_info, sector_median_pe, score, ...) -> dict
#   compute_active_stop(entry_price, current_price, highest, initial_stop) -> tuple

import logging
from typing import Any

import numpy as np
import pandas as pd

from config import (
    ADX_MIN,
    ADX_TREND,
    ATR_STOP_MULT,
    FINANCIAL_SECTORS,
    HIGH_52W_MAX_DIST,
    HIGH_52W_PASS_DIST,
    INITIAL_STOP_HARD_CAP,
    MAD_HIGH,
    MAD_LOW,
    MAD_PASS,
    RSI_HIGH,
    RSI_LOW,
    RSI_OVERBOUGHT,
    SMA200_SLOPE_THRESH,
    SMA50_STOP_BUFFER,
    TARGET_CONSENSUS_DIVERGE,
    TARGET_PE_BLEND_OWN,
    TARGET_PE_BLEND_SECTOR,
    TARGET_PE_HARD_CAP,
    TARGET_SCORE_DISCOUNT,
    TARGET_SCORE_MID_THRESH,
    TARGET_SCORE_PREMIUM,
    TARGET_SCORE_TOP_THRESH,
    TARGET_UPSIDE_CAP,
    TRAILING_ACTIVATION_PCT,
    TRAILING_STOP_PCT,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Technical indicator calculations
# ---------------------------------------------------------------------------

def _compute_sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window=window, min_periods=window).mean()


def _compute_ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average."""
    return series.ewm(span=span, adjust=False).mean()


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _compute_atr(ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder's smoothing)."""
    high, low, close = ohlc["High"], ohlc["Low"], ohlc["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def _compute_adx(ohlc: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ADX with +DI and -DI (Wilder's method).

    Returns:
        Tuple of (adx, plus_di, minus_di) Series.
    """
    high, low, close = ohlc["High"], ohlc["Low"], ohlc["Close"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    plus_dm = (high - prev_high).clip(lower=0)
    minus_dm = (prev_low - low).clip(lower=0)
    # Zero out whichever is smaller
    plus_dm[plus_dm < minus_dm] = 0
    minus_dm[minus_dm < plus_dm] = 0

    atr = _compute_atr(ohlc, period)

    smooth_plus = plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    smooth_minus = minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    plus_di = 100 * smooth_plus / atr.replace(0, np.nan)
    minus_di = 100 * smooth_minus / atr.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    return adx, plus_di, minus_di


def _compute_mad(ema21: pd.Series, sma200: pd.Series) -> float:
    """Moving Average Distance: (EMA21 - SMA200) / SMA200."""
    e = ema21.iloc[-1]
    s = sma200.iloc[-1]
    if pd.isna(s) or s == 0:
        return np.nan
    return (e - s) / s


def _compute_sma_slope(sma: pd.Series, lookback: int = 20) -> float:
    """Percentage change of SMA over lookback days."""
    current = sma.iloc[-1]
    past = sma.iloc[-lookback] if len(sma) >= lookback else sma.iloc[0]
    if pd.isna(current) or pd.isna(past) or past == 0:
        return 0.0
    return (current - past) / past


# ---------------------------------------------------------------------------
# Entry classification
# ---------------------------------------------------------------------------

def classify_entry(ticker: str, prices_ohlc: pd.DataFrame) -> dict[str, Any]:
    """Classify a stock's entry timing based on price action indicators.

    Args:
        ticker: Stock symbol.
        prices_ohlc: DataFrame with columns High, Low, Close and DatetimeIndex.
                     Needs at least 200 trading days for full classification.

    Returns:
        Dict with classification, reasons, stop info, and raw indicators.
    """
    close = prices_ohlc["Close"].dropna()

    # Insufficient data fallback
    if len(close) < 200:
        current_price = float(close.iloc[-1]) if not close.empty else 0.0
        atr = _compute_atr(prices_ohlc, 14)
        atr_val = float(atr.iloc[-1]) if not atr.empty and not pd.isna(atr.iloc[-1]) else current_price * 0.02
        return {
            "classification": "Watch Zone",
            "watch_reason": "Insufficient price history (<200 days)",
            "pass_reason": None,
            "entry_range": None,
            "initial_stop": current_price * (1 - INITIAL_STOP_HARD_CAP),
            "initial_stop_flag": None,
            "trailing_activation_price": current_price * (1 + TRAILING_ACTIVATION_PCT),
            "trailing_stop_info": f"15% below running high, activates at {current_price * (1 + TRAILING_ACTIVATION_PCT):.2f}",
            "structural_invalidation": "2 consecutive closes below 200 SMA = thesis broken",
            "indicators": {"note": "insufficient data"},
        }

    # Compute all indicators
    sma200 = _compute_sma(close, 200)
    sma50 = _compute_sma(close, 50)
    ema21 = _compute_ema(close, 21)
    rsi = _compute_rsi(close, 14)
    atr = _compute_atr(prices_ohlc, 14)
    adx, plus_di, minus_di = _compute_adx(prices_ohlc, 14)

    current_price = float(close.iloc[-1])
    sma200_val = float(sma200.iloc[-1])
    sma50_val = float(sma50.iloc[-1])
    ema21_val = float(ema21.iloc[-1])
    rsi_val = float(rsi.iloc[-1])
    atr_val = float(atr.iloc[-1])
    adx_val = float(adx.iloc[-1])
    plus_di_val = float(plus_di.iloc[-1])
    minus_di_val = float(minus_di.iloc[-1])

    sma200_slope = _compute_sma_slope(sma200, 20)
    mad = _compute_mad(ema21, sma200)
    high_52w = float(close.iloc[-252:].max()) if len(close) >= 252 else float(close.max())
    high_52w_dist = (current_price - high_52w) / high_52w  # negative = below high

    # ADX rising check (today vs 5 days ago)
    adx_rising = (len(adx) >= 6 and
                  not pd.isna(adx.iloc[-1]) and not pd.isna(adx.iloc[-6]) and
                  float(adx.iloc[-1]) > float(adx.iloc[-6]))

    indicators = {
        "price": current_price,
        "sma200": round(sma200_val, 2),
        "sma50": round(sma50_val, 2),
        "ema21": round(ema21_val, 2),
        "sma200_slope": round(sma200_slope, 6),
        "mad": round(mad, 4),
        "rsi": round(rsi_val, 2),
        "adx": round(adx_val, 2),
        "plus_di": round(plus_di_val, 2),
        "minus_di": round(minus_di_val, 2),
        "adx_rising": adx_rising,
        "atr14": round(atr_val, 2),
        "high_52w": round(high_52w, 2),
        "high_52w_dist": round(high_52w_dist, 4),
    }

    # Compute initial stop
    atr_stop = current_price - (ATR_STOP_MULT * atr_val)
    sma50_stop = sma50_val * SMA50_STOP_BUFFER
    # Only use SMA50 floor if it's below current price (avoids nonsensical
    # stop-above-price in downtrends where SMA50 > current price).
    if sma50_stop < current_price:
        initial_stop = max(atr_stop, sma50_stop)
    else:
        initial_stop = atr_stop
    stop_floor = current_price * (1 - INITIAL_STOP_HARD_CAP)
    stop_flag = None
    if initial_stop < stop_floor:
        initial_stop = stop_floor
        stop_flag = "WIDE STOP — reduce position size"

    trailing_activation = current_price * (1 + TRAILING_ACTIVATION_PCT)

    base_result = {
        "initial_stop": round(initial_stop, 2),
        "initial_stop_flag": stop_flag,
        "trailing_activation_price": round(trailing_activation, 2),
        "trailing_stop_info": f"15% below running high, activates at ${trailing_activation:.2f}",
        "structural_invalidation": "2 consecutive closes below 200 SMA = thesis broken",
        "indicators": indicators,
    }

    # --- PASS checks (any one disqualifies) ---
    pass_reasons = []
    if current_price < sma200_val:
        pass_reasons.append("Below SMA(200)")
    if sma200_slope < -SMA200_SLOPE_THRESH:
        pass_reasons.append("SMA(200) slope falling")
    if mad < MAD_PASS:
        pass_reasons.append(f"MAD = {mad:.1%} (deeply below trend)")
    if adx_val > 25 and minus_di_val > plus_di_val:
        pass_reasons.append("Confirmed downtrend (ADX>25, -DI dominant)")
    if high_52w_dist < -HIGH_52W_PASS_DIST:
        pass_reasons.append(f">{HIGH_52W_PASS_DIST:.0%} below 52-week high")

    if pass_reasons:
        return {
            "classification": "Pass",
            "watch_reason": None,
            "pass_reason": "; ".join(pass_reasons),
            "entry_range": None,
            **base_result,
        }

    # --- BUY NOW checks (all must be true) ---
    above_sma200 = current_price > sma200_val
    slope_positive = sma200_slope > SMA200_SLOPE_THRESH
    mad_in_range = MAD_LOW <= mad <= MAD_HIGH
    rsi_in_range = RSI_LOW <= rsi_val <= RSI_HIGH
    adx_above_min = adx_val > ADX_MIN
    near_high = high_52w_dist >= -HIGH_52W_MAX_DIST

    # ADX override: RSI > 70 with ADX > 30 and ADX rising does NOT disqualify
    adx_override = rsi_val > RSI_OVERBOUGHT and adx_val > ADX_TREND and adx_rising
    if adx_override:
        rsi_in_range = True  # Override RSI check

    buy_now = all([above_sma200, slope_positive, mad_in_range, rsi_in_range,
                   adx_above_min, near_high])

    if buy_now:
        return {
            "classification": "Buy Now",
            "watch_reason": None,
            "pass_reason": None,
            "entry_range": None,
            **base_result,
        }

    # --- WATCH ZONE (everything else) ---
    watch_reasons = []
    if mad > MAD_HIGH:
        watch_reasons.append(f"Extended: MAD = {mad:.1%}")
    if adx_val < ADX_MIN:
        watch_reasons.append(f"Weak trend: ADX = {adx_val:.1f}")
    if abs(sma200_slope) <= SMA200_SLOPE_THRESH:
        watch_reasons.append("SMA(200) slope flat")
    if rsi_val > RSI_HIGH and adx_val < ADX_TREND:
        watch_reasons.append(f"Overbought without trend: RSI={rsi_val:.1f}, ADX={adx_val:.1f}")
    if not near_high:
        watch_reasons.append(f"Far from 52w high: {high_52w_dist:.1%}")
    if not watch_reasons:
        watch_reasons.append("Borderline conditions")

    # Compute entry range for Watch Zone
    lower = min(sma200_val, ema21_val)
    upper = current_price
    if mad > MAD_HIGH:
        upper = current_price * (1 - (mad - MAD_HIGH) * 0.5)
    if adx_val < ADX_MIN:
        upper = min(upper, current_price * 0.98)
    if rsi_val > RSI_HIGH and adx_val < ADX_TREND:
        upper = min(upper, current_price * 0.97)
    # Clamp so lower never exceeds upper
    if lower > upper:
        lower = upper
    entry_range = (round(lower, 2), round(upper, 2))

    return {
        "classification": "Watch Zone",
        "watch_reason": "; ".join(watch_reasons),
        "pass_reason": None,
        "entry_range": entry_range,
        **base_result,
    }


# ---------------------------------------------------------------------------
# Price target
# ---------------------------------------------------------------------------

def compute_price_target(
    ticker_info: dict[str, Any],
    sector_median_pe: float,
    score: float,
    current_price: float,
    sector_median_ev_ebitda: float | None = None,
    sector_median_pb: float | None = None,
    is_financial: bool = False,
) -> dict[str, Any]:
    """Compute multiples-based price target.

    Args:
        ticker_info: Dict from yfinance ticker.info.
        sector_median_pe: Median trailing PE for the stock's sector.
        score: Final composite score (1-10).
        current_price: Current stock price.
        sector_median_ev_ebitda: Sector median EV/EBITDA (fallback method).
        sector_median_pb: Sector median P/B (financials fallback).
        is_financial: True if stock is in a financial sector.

    Returns:
        Dict with target_price, upside_pct, method, and supporting details.
    """
    # Route financials to P/B
    if is_financial and sector_median_pb:
        raw_target, warn = _compute_pb_target(ticker_info, sector_median_pb)
        method = "P/B"
        target_pe = None
    else:
        forward_eps = ticker_info.get("forwardEps")
        if not forward_eps or forward_eps <= 0:
            if sector_median_ev_ebitda:
                raw_target, warn = _compute_ev_ebitda_target(
                    ticker_info, sector_median_ev_ebitda)
                method = "EV/EBITDA"
                target_pe = None
            else:
                return {"target_price": None, "warning": "No valid EPS or EV/EBITDA data"}
        else:
            tier = ("top" if score >= TARGET_SCORE_TOP_THRESH
                    else "second" if score >= TARGET_SCORE_MID_THRESH
                    else "below")
            target_pe = _compute_target_pe(ticker_info, sector_median_pe, tier)
            raw_target = forward_eps * target_pe
            warn = None
            method = "PE"

    if raw_target is None:
        return {"target_price": None, "warning": warn}

    if raw_target <= current_price:
        return {"target_price": None, "warning": "Target below current price"}

    max_target = current_price * (1 + TARGET_UPSIDE_CAP)
    cap_applied = raw_target > max_target
    target = min(raw_target, max_target)
    upside_pct = (target - current_price) / current_price * 100

    consensus = ticker_info.get("targetMeanPrice")
    consensus_flag = None
    if consensus and target > consensus * (1 + TARGET_CONSENSUS_DIVERGE):
        consensus_flag = "DIVERGENCE: Internal target exceeds consensus by >20%"

    return {
        "target_price": round(target, 2),
        "upside_pct": round(upside_pct, 1),
        "method": method,
        "target_pe_used": round(target_pe, 2) if target_pe else None,
        "consensus_target": consensus,
        "consensus_flag": consensus_flag,
        "cap_applied": cap_applied,
        "uncapped_target": round(raw_target, 2) if cap_applied else None,
        "warning": warn,
    }


def _compute_target_pe(
    ticker_info: dict[str, Any], sector_median_pe: float, tier: str,
) -> float:
    """Compute blended target PE with score tier adjustment."""
    raw_pe = ticker_info.get("trailingPE")
    historical_pe = raw_pe if (raw_pe and raw_pe > 0) else sector_median_pe
    blended = (TARGET_PE_BLEND_OWN * historical_pe) + (TARGET_PE_BLEND_SECTOR * sector_median_pe)

    if tier == "top":
        blended *= (1 + TARGET_SCORE_PREMIUM)
    elif tier == "below":
        blended *= (1 - TARGET_SCORE_DISCOUNT)

    return min(blended, TARGET_PE_HARD_CAP)


def _compute_ev_ebitda_target(
    ticker_info: dict[str, Any], sector_median_ev_ebitda: float,
) -> tuple[float | None, str | None]:
    """EV/EBITDA fallback price target."""
    ebitda = ticker_info.get("ebitda")
    total_debt = ticker_info.get("totalDebt", 0) or 0
    cash = ticker_info.get("totalCash", 0) or 0
    shares = ticker_info.get("sharesOutstanding")

    if not all([ebitda, shares]):
        return None, "Insufficient data for EV/EBITDA target"

    target_ev = sector_median_ev_ebitda * ebitda
    target_equity = target_ev - total_debt + cash
    return target_equity / shares, None


def _compute_pb_target(
    ticker_info: dict[str, Any], sector_median_pb: float,
) -> tuple[float | None, str | None]:
    """Price-to-Book fallback for financials."""
    book = ticker_info.get("bookValue")
    if not book:
        return None, "No book value available"
    return book * sector_median_pb, None


# ---------------------------------------------------------------------------
# Active stop computation
# ---------------------------------------------------------------------------

def compute_active_stop(
    entry_price: float,
    current_price: float,
    highest_price_since_entry: float,
    initial_stop: float,
) -> tuple[float, bool]:
    """Compute the current active stop for an open position.

    Trailing stop activates after 10% gain from entry.
    Trailing stop = 15% below running high.
    Never falls below initial stop.

    Args:
        entry_price: Original entry price.
        current_price: Current price (for reference, not used in calc).
        highest_price_since_entry: Running high since entry.
        initial_stop: Initial stop price set at entry.

    Returns:
        Tuple of (active_stop_price, trailing_is_active).
    """
    if highest_price_since_entry < entry_price * (1 + TRAILING_ACTIVATION_PCT):
        return initial_stop, False

    trailing_stop = highest_price_since_entry * (1 - TRAILING_STOP_PCT)
    return max(trailing_stop, initial_stop), True
