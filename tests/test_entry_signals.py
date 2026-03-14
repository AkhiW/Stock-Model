from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from scoring.entry_signals import (
    _compute_sma, _compute_ema, _compute_rsi, _compute_atr,
    _compute_adx, _compute_mad, _compute_sma_slope,
    classify_entry, compute_price_target, compute_active_stop,
)


def _make_ohlc(n: int = 250, base: float = 100.0, trend: float = 0.001) -> pd.DataFrame:
    """Generate synthetic OHLC data with a slight uptrend."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = base * np.cumprod(1 + trend + np.random.randn(n) * 0.015)
    high = close * (1 + np.abs(np.random.randn(n) * 0.005))
    low = close * (1 - np.abs(np.random.randn(n) * 0.005))
    return pd.DataFrame({"High": high, "Low": low, "Close": close}, index=dates)


# ---------------------------------------------------------------------------
# Indicator unit tests
# ---------------------------------------------------------------------------

def test_sma_length():
    df = _make_ohlc()
    sma = _compute_sma(df["Close"], 200)
    assert len(sma.dropna()) == len(df) - 199


def test_ema_responds_to_trend():
    df = _make_ohlc()
    ema = _compute_ema(df["Close"], 21)
    sma = _compute_sma(df["Close"], 21)
    # EMA should be close to SMA
    assert ema.iloc[-1] > sma.iloc[-1] - 1


def test_rsi_range():
    df = _make_ohlc()
    rsi = _compute_rsi(df["Close"], 14)
    valid = rsi.dropna()
    assert valid.min() >= 0
    assert valid.max() <= 100


def test_atr_positive():
    df = _make_ohlc()
    atr = _compute_atr(df, 14)
    assert (atr.dropna() > 0).all()


def test_adx_range():
    df = _make_ohlc()
    adx, plus_di, minus_di = _compute_adx(df, 14)
    valid = adx.dropna()
    assert valid.min() >= 0
    assert valid.max() <= 100


def test_mad_calculation():
    df = _make_ohlc()
    ema21 = _compute_ema(df["Close"], 21)
    sma200 = _compute_sma(df["Close"], 200)
    mad = _compute_mad(ema21, sma200)
    assert abs(mad) < 0.5


def test_sma_slope_positive_in_uptrend():
    df = _make_ohlc(trend=0.002)
    sma200 = _compute_sma(df["Close"], 200)
    slope = _compute_sma_slope(sma200, 20)
    assert slope > 0


# ---------------------------------------------------------------------------
# Classification tests
# ---------------------------------------------------------------------------

def test_classify_entry_returns_valid_classification():
    """Strong uptrend stock should return a valid classification."""
    df = _make_ohlc(n=260, base=100.0, trend=0.001)
    result = classify_entry("TEST", df)
    assert result["classification"] in ("Buy Now", "Watch Zone", "Pass")
    assert "indicators" in result
    assert result["initial_stop"] > 0


def test_classify_entry_pass_below_sma200():
    """Stock below SMA200 should classify as Pass."""
    np.random.seed(42)
    n = 260
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = np.concatenate([
        100 * np.cumprod(1 + 0.001 + np.random.randn(200) * 0.01),
        100 * np.cumprod(1 - 0.005 + np.random.randn(60) * 0.01) * 0.8,
    ])
    high = close * 1.005
    low = close * 0.995
    df = pd.DataFrame({"High": high, "Low": low, "Close": close}, index=dates)
    result = classify_entry("TEST", df)
    assert result["classification"] == "Pass"
    assert result["pass_reason"] is not None


def test_classify_entry_insufficient_data():
    """<200 days of data should return Watch Zone with insufficient data reason."""
    df = _make_ohlc(n=100)
    result = classify_entry("TEST", df)
    assert result["classification"] == "Watch Zone"
    assert "insufficient" in result["watch_reason"].lower()


# ---------------------------------------------------------------------------
# Price target tests
# ---------------------------------------------------------------------------

def test_price_target_pe_method():
    """PE-based price target with normal inputs."""
    info = {"forwardEps": 6.0, "trailingPE": 25.0, "targetMeanPrice": 180.0}
    result = compute_price_target(info, sector_median_pe=22.0, score=8.5,
                                  current_price=150.0)
    assert result["target_price"] is not None
    assert result["method"] == "PE"
    assert result["upside_pct"] > 0


def test_price_target_50pct_cap():
    """Price target should cap at 50% upside."""
    info = {"forwardEps": 10.0, "trailingPE": 30.0, "targetMeanPrice": 400.0}
    result = compute_price_target(info, sector_median_pe=28.0, score=9.0,
                                  current_price=100.0)
    if result["target_price"] is not None:
        assert result["upside_pct"] <= 50.1


def test_price_target_financial_pb():
    """Financial stocks should use P/B method."""
    info = {"bookValue": 50.0}
    result = compute_price_target(info, sector_median_pe=15.0, score=7.5,
                                  current_price=55.0, sector_median_pb=1.5,
                                  is_financial=True)
    assert result["method"] == "P/B"


# ---------------------------------------------------------------------------
# Stop loss tests
# ---------------------------------------------------------------------------

def test_compute_active_stop_initial():
    """Before 10% gain, active stop should be initial stop."""
    stop, trailing = compute_active_stop(100.0, 105.0, 105.0, 85.0)
    assert stop == 85.0
    assert trailing is False


def test_compute_active_stop_trailing():
    """After 10% gain, trailing stop should activate."""
    stop, trailing = compute_active_stop(100.0, 115.0, 120.0, 85.0)
    assert trailing is True
    assert stop == 120.0 * (1 - 0.15)  # 102.0


def test_compute_active_stop_never_below_initial():
    """Trailing stop should never go below initial stop."""
    stop, trailing = compute_active_stop(100.0, 111.0, 111.0, 100.0)
    assert trailing is True
    assert stop >= 100.0
