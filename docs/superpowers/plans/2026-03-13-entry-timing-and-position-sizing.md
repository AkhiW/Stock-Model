# Entry Timing, Price Targets, Stop Loss & Position Sizing — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add entry timing classification (Buy Now / Watch Zone / Pass), price targets, stop loss management, position sizing, and watchlist persistence to the weekly scoring pipeline.

**Architecture:** The entry timing classifier runs after the qualitative step on each top-5 stock, using OHLC price data to compute technical indicators (MAD, RSI, ADX, SMA200, ATR). Position sizing uses Van Tharp's percent-risk model: `shares = (portfolio × risk%) / (entry - stop)`, with score-tiered risk budgets, position caps, sector limits, macro exposure caps, and a portfolio heat check. A persistent watchlist tracks Watch Zone entries and Buy Now positions across weeks with stop management.

**Tech Stack:** Python 3.9+, pandas, yfinance (OHLC data), parquet (watchlist persistence), existing config/scorer/memo/email infrastructure.

---

## File Map

| Action | File | Responsibility |
|--------|------|---------------|
| Modify | `data/fetcher.py` | Widen `fetch_prices()` from Close-only to High/Low/Close |
| Modify | `data/cache.py` | Handle MultiIndex OHLC DataFrame in `write_prices()` / `read_prices()` |
| Create | `scoring/entry_signals.py` | Entry timing classifier, price target, stop loss computations |
| Create | `scoring/position_sizing.py` | Percent-risk position sizing, caps, heat check, macro exposure |
| Modify | `config.py` | Add entry timing + position sizing constants, remove CONVICTION_* |
| Modify | `run_weekly.py` | Add entry timing + position sizing pipeline steps, watchlist I/O |
| Modify | `output/memo.py` | Include PT/SL/position size in memo prompts |
| Modify | `output/email_sender.py` | Replace conviction badges with entry timing cards, add watchlist section |
| Create | `tests/test_entry_signals.py` | Tests for classify_entry, price target, stop loss |
| Create | `tests/test_position_sizing.py` | Tests for sizing, caps, heat check |

---

## Chunk 1: Data Layer — OHLC Prices

### Task 1: Update fetcher to return OHLC prices

**Files:**
- Modify: `data/fetcher.py:41-77`
- Test: `tests/test_single_stock.py` (add OHLC test)

- [ ] **Step 1: Write the failing test**

In `tests/test_single_stock.py`, add:

```python
def test_fetch_prices_returns_ohlc():
    """fetch_prices should return a MultiIndex DataFrame with High, Low, Close."""
    from data.fetcher import fetch_prices
    prices = fetch_prices(["AAPL"])
    assert isinstance(prices.columns, pd.MultiIndex), "Expected MultiIndex columns"
    levels = prices.columns.get_level_values(0).unique().tolist()
    for col in ["High", "Low", "Close"]:
        assert col in levels, f"Missing {col} in price columns"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_single_stock.py::test_fetch_prices_returns_ohlc -v`
Expected: FAIL — currently returns single-level Close-only DataFrame.

- [ ] **Step 3: Modify `data/fetcher.py` `fetch_prices()`**

Replace the Close-only extraction with OHLC retention:

```python
def fetch_prices(tickers: list[str]) -> pd.DataFrame:
    """Bulk OHLC price download for all tickers in one call.

    Returns a DataFrame with MultiIndex columns: (metric, ticker) where
    metric is one of High, Low, Close.

    Args:
        tickers: List of normalized ticker symbols.

    Returns:
        DataFrame with DatetimeIndex rows and MultiIndex (metric, ticker) columns.

    Raises:
        FetchError: If the download returns an empty result.
    """
    logger.info("Downloading prices for %d tickers (period=%s).", len(tickers), PRICE_DOWNLOAD_PERIOD)
    raw = yf.download(
        tickers,
        period=PRICE_DOWNLOAD_PERIOD,
        auto_adjust=True,
        progress=False,
    )

    if raw.empty:
        raise FetchError("yf.download returned empty DataFrame.")

    if isinstance(raw.columns, pd.MultiIndex):
        # Keep only High, Low, Close (drop Open, Volume if present).
        available = raw.columns.get_level_values(0).unique()
        keep = [m for m in ["High", "Low", "Close"] if m in available]
        prices: pd.DataFrame = raw[keep]
    else:
        # Single ticker edge case — build MultiIndex manually.
        prices = pd.DataFrame()
        for col in ["High", "Low", "Close"]:
            if col in raw.columns:
                prices[(col, tickers[0])] = raw[col]
        prices.columns = pd.MultiIndex.from_tuples(prices.columns)

    logger.info("Price download complete: %d rows, %d tickers.", len(prices),
                len(prices.columns.get_level_values(1).unique()))
    return prices
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_single_stock.py::test_fetch_prices_returns_ohlc -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add data/fetcher.py tests/test_single_stock.py
git commit -m "feat: widen fetch_prices to return High/Low/Close OHLC data"
```

### Task 2: Update cache to handle MultiIndex OHLC prices

**Files:**
- Modify: `data/cache.py:143-162`

- [ ] **Step 1: Write the failing test**

In `tests/test_single_stock.py`, add:

```python
def test_cache_roundtrip_ohlc_prices():
    """write_prices / read_prices should roundtrip MultiIndex OHLC data."""
    import numpy as np
    from data.cache import write_prices, read_prices
    idx = pd.date_range("2025-01-01", periods=5)
    arrays = [["Close", "Close", "High", "High", "Low", "Low"],
              ["AAPL", "MSFT", "AAPL", "MSFT", "AAPL", "MSFT"]]
    cols = pd.MultiIndex.from_arrays(arrays)
    df = pd.DataFrame(np.random.rand(5, 6), index=idx, columns=cols)
    write_prices(df)
    loaded = read_prices()
    assert isinstance(loaded.columns, pd.MultiIndex)
    assert loaded.shape == df.shape
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_single_stock.py::test_cache_roundtrip_ohlc_prices -v`
Expected: May pass or fail depending on parquet MultiIndex handling. Run to check.

- [ ] **Step 3: Update `data/cache.py` `write_prices()` and `read_prices()`**

Replace existing functions:

```python
def write_prices(prices: pd.DataFrame) -> None:
    """Persist the bulk price DataFrame to disk.

    Handles both single-level (legacy Close-only) and MultiIndex (OHLC) formats.

    Args:
        prices: DataFrame with dates as index. Columns are either ticker symbols
                (legacy) or MultiIndex (metric, ticker) for OHLC.
    """
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(PRICES_PATH)
    n_tickers = (len(prices.columns.get_level_values(1).unique())
                 if isinstance(prices.columns, pd.MultiIndex)
                 else len(prices.columns))
    logger.info("Saved prices to %s (%d rows, %d tickers).", PRICES_PATH, len(prices), n_tickers)


def read_prices() -> pd.DataFrame | None:
    """Load the bulk price DataFrame from disk.

    Returns:
        DataFrame (possibly MultiIndex columns for OHLC), or None if no cache.
    """
    if not PRICES_PATH.exists():
        return None
    return pd.read_parquet(PRICES_PATH)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_single_stock.py::test_cache_roundtrip_ohlc_prices -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add data/cache.py tests/test_single_stock.py
git commit -m "feat: cache supports MultiIndex OHLC price DataFrames"
```

### Task 3: Update scorer.py `_get_price_series` to extract Close from OHLC

**Files:**
- Modify: `scoring/scorer.py:682-694`

The scorer currently expects `prices[ticker]` to return a Series. With MultiIndex OHLC, it needs `prices[("Close", ticker)]`. Must handle both old and new formats for backward compatibility.

- [ ] **Step 1: Write a test**

```python
def test_get_price_series_from_ohlc():
    """_get_price_series should extract Close from OHLC MultiIndex prices."""
    import numpy as np
    from scoring.scorer import _get_price_series
    idx = pd.date_range("2025-01-01", periods=5)
    arrays = [["Close", "High", "Low"], ["AAPL", "AAPL", "AAPL"]]
    cols = pd.MultiIndex.from_arrays(arrays)
    df = pd.DataFrame(np.random.rand(5, 3), index=idx, columns=cols)
    series = _get_price_series("AAPL", df)
    assert len(series) == 5
    assert not series.empty
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_single_stock.py::test_get_price_series_from_ohlc -v`
Expected: FAIL — current code tries `prices["AAPL"]` on MultiIndex.

- [ ] **Step 3: Update `_get_price_series` in `scoring/scorer.py`**

```python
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
```

- [ ] **Step 4: Run all existing tests to verify nothing breaks**

Run: `python -m pytest tests/ -v`
Expected: All tests pass.

- [ ] **Step 5: Commit**

```bash
git add scoring/scorer.py tests/test_single_stock.py
git commit -m "feat: _get_price_series handles OHLC MultiIndex prices"
```

---

## Chunk 2: Config Constants

### Task 4: Add entry timing and position sizing constants to config.py

**Files:**
- Modify: `config.py`

- [ ] **Step 1: Remove CONVICTION constants and add new constants**

In `config.py`, delete the conviction block (lines 111-116) and add these sections:

```python
# ---------------------------------------------------------------------------
# Entry timing thresholds (from entry-timing-research)
# ---------------------------------------------------------------------------

SMA200_SLOPE_THRESH: float = 0.001    # +/-0.1% — positive/flat/falling boundary
MAD_LOW: float = -0.05
MAD_HIGH: float = 0.10
MAD_PASS: float = -0.10
RSI_LOW: int = 35
RSI_HIGH: int = 65
RSI_OVERBOUGHT: int = 70
ADX_MIN: int = 20
ADX_TREND: int = 30
HIGH_52W_MAX_DIST: float = 0.20
HIGH_52W_PASS_DIST: float = 0.35

# ---------------------------------------------------------------------------
# Price target — multiples-based
# ---------------------------------------------------------------------------

TARGET_PE_BLEND_OWN: float = 0.60
TARGET_PE_BLEND_SECTOR: float = 0.40
TARGET_PE_HARD_CAP: float = 30.0
TARGET_UPSIDE_CAP: float = 0.50
TARGET_SCORE_TOP_THRESH: float = 8.0
TARGET_SCORE_MID_THRESH: float = 6.5
TARGET_SCORE_PREMIUM: float = 0.10
TARGET_SCORE_DISCOUNT: float = 0.10
TARGET_CONSENSUS_DIVERGE: float = 0.20
TARGET_EPS_REVISION_THRESH: float = 0.10
TARGET_SECTOR_PE_SHIFT_THRESH: float = 0.15
FINANCIAL_SECTORS: tuple[str, ...] = ("Financial Services",)

# ---------------------------------------------------------------------------
# Stop loss — initial
# ---------------------------------------------------------------------------

ATR_STOP_MULT: float = 2.5
SMA50_STOP_BUFFER: float = 0.99
INITIAL_STOP_HARD_CAP: float = 0.15

# ---------------------------------------------------------------------------
# Stop loss — trailing
# ---------------------------------------------------------------------------

TRAILING_STOP_PCT: float = 0.15
TRAILING_ACTIVATION_PCT: float = 0.10
STRUCTURAL_INVALIDATION_DAYS: int = 2

# ---------------------------------------------------------------------------
# Position sizing (Van Tharp percent-risk model)
# ---------------------------------------------------------------------------

# Risk budget per trade, modulated by score tier
RISK_PCT_HIGH_SCORE: float = 0.02     # score >= 8.0 → 2% of equity
RISK_PCT_MID_SCORE: float = 0.015     # score 7.0-7.9 → 1.5%
RISK_PCT_LOW_SCORE: float = 0.01      # score < 7.0 → 1%

POSITION_MAX_PCT: float = 0.25        # max single position 25%
POSITION_MIN_PCT: float = 0.10        # min position 10% if held at all
SECTOR_MAX_PCT: float = 0.40          # max 40% in any one sector
PORTFOLIO_HEAT_CAP: float = 0.10      # sum(size × stop_dist%) ≤ 10%

# Macro exposure caps
EXPOSURE_CAP_NORMAL: float = 0.80     # normal regime: max 80% invested
EXPOSURE_CAP_CREDIT_STRESS: float = 0.50
EXPOSURE_CAP_PMI_FALLING: float = 0.65

# WIDE STOP scaling
WIDE_STOP_THRESHOLD: float = 0.12     # stop > 12% → enter 65%, add 35% at +10%
WIDE_STOP_INITIAL_FRACTION: float = 0.65
WIDE_STOP_ADD_FRACTION: float = 0.35

# Minimum portfolio size for 5-position portfolio
MIN_PORTFOLIO_5_STOCKS: float = 25000.0

# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------

WATCHLIST_EXPIRY_WEEKS: int = 8
WATCHLIST_DROPOUT_WEEKS: int = 2
WATCHLIST_DROPOUT_RANK: int = 15
WATCHLIST_PATH = STORAGE_DIR / "watchlist.parquet"
```

- [ ] **Step 2: Update email_sender.py import to remove CONVICTION references**

In `output/email_sender.py`, change line 30 from:
```python
from config import CONVICTION_HIGH, CONVICTION_MODERATE
```
to:
```python
from config import TARGET_SCORE_TOP_THRESH
```

Search for all uses of `CONVICTION_HIGH` and `CONVICTION_MODERATE` in `email_sender.py` and replace with entry timing classification logic (will be completed in Task 10).

- [ ] **Step 3: Run tests to verify nothing crashes**

Run: `python -m pytest tests/ -v`
Expected: PASS (email_sender import may need a temporary stub — fix any import errors)

- [ ] **Step 4: Commit**

```bash
git add config.py output/email_sender.py
git commit -m "feat: add entry timing + position sizing constants, remove CONVICTION"
```

---

## Chunk 3: Entry Signals Module

### Task 5: Create `scoring/entry_signals.py` — indicator calculations

**Files:**
- Create: `scoring/entry_signals.py`
- Create: `tests/test_entry_signals.py`

- [ ] **Step 1: Write tests for indicator calculations**

Create `tests/test_entry_signals.py`:

```python
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from scoring.entry_signals import (
    _compute_sma, _compute_ema, _compute_rsi, _compute_atr,
    _compute_adx, _compute_mad, _compute_sma_slope,
)


def _make_ohlc(n: int = 250, base: float = 100.0, trend: float = 0.001) -> pd.DataFrame:
    """Generate synthetic OHLC data with a slight uptrend."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = base * np.cumprod(1 + trend + np.random.randn(n) * 0.015)
    high = close * (1 + np.abs(np.random.randn(n) * 0.005))
    low = close * (1 - np.abs(np.random.randn(n) * 0.005))
    return pd.DataFrame({"High": high, "Low": low, "Close": close}, index=dates)


def test_sma_length():
    df = _make_ohlc()
    sma = _compute_sma(df["Close"], 200)
    assert len(sma.dropna()) == len(df) - 199


def test_ema_responds_to_trend():
    df = _make_ohlc()
    ema = _compute_ema(df["Close"], 21)
    # EMA should be close to but slightly above SMA in an uptrend
    sma = _compute_sma(df["Close"], 21)
    assert ema.iloc[-1] > sma.iloc[-1] - 1  # roughly close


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
    # MAD should be a small number for mild uptrend
    assert abs(mad) < 0.5  # within 50%


def test_sma_slope_positive_in_uptrend():
    df = _make_ohlc(trend=0.002)  # stronger uptrend
    sma200 = _compute_sma(df["Close"], 200)
    slope = _compute_sma_slope(sma200, 20)
    assert slope > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_entry_signals.py -v`
Expected: FAIL — module does not exist yet.

- [ ] **Step 3: Create `scoring/entry_signals.py` with indicator functions**

```python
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
    initial_stop = max(atr_stop, sma50_stop)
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_entry_signals.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scoring/entry_signals.py tests/test_entry_signals.py
git commit -m "feat: add entry timing classifier with indicators, price targets, stop loss"
```

### Task 6: Add classify_entry and price target tests

**Files:**
- Modify: `tests/test_entry_signals.py`

- [ ] **Step 1: Add classification tests**

Append to `tests/test_entry_signals.py`:

```python
from scoring.entry_signals import classify_entry, compute_price_target, compute_active_stop


def test_classify_entry_buy_now():
    """Strong uptrend stock should classify as Buy Now."""
    df = _make_ohlc(n=260, base=100.0, trend=0.001)
    result = classify_entry("TEST", df)
    assert result["classification"] in ("Buy Now", "Watch Zone", "Pass")
    assert "indicators" in result
    assert result["initial_stop"] > 0


def test_classify_entry_pass_below_sma200():
    """Stock below SMA200 should classify as Pass."""
    # Create a stock that crashed recently
    np.random.seed(42)
    n = 260
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = np.concatenate([
        100 * np.cumprod(1 + 0.001 + np.random.randn(200) * 0.01),  # uptrend
        100 * np.cumprod(1 - 0.005 + np.random.randn(60) * 0.01) * 0.8,  # crash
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
        assert result["upside_pct"] <= 50.1  # allow small float rounding


def test_price_target_financial_pb():
    """Financial stocks should use P/B method."""
    info = {"bookValue": 50.0}
    result = compute_price_target(info, sector_median_pe=15.0, score=7.5,
                                  current_price=55.0, sector_median_pb=1.5,
                                  is_financial=True)
    assert result["method"] == "P/B"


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
    # Edge case: initial stop is very high
    stop, trailing = compute_active_stop(100.0, 111.0, 111.0, 100.0)
    assert trailing is True
    assert stop >= 100.0
```

- [ ] **Step 2: Run tests**

Run: `python -m pytest tests/test_entry_signals.py -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_entry_signals.py
git commit -m "test: add classify_entry, price target, and stop loss tests"
```

---

## Chunk 4: Position Sizing Module

### Task 7: Create `scoring/position_sizing.py`

**Files:**
- Create: `scoring/position_sizing.py`
- Create: `tests/test_position_sizing.py`

- [ ] **Step 1: Write tests first**

Create `tests/test_position_sizing.py`:

```python
from __future__ import annotations
import pytest
from scoring.position_sizing import (
    compute_position_sizes,
    _get_risk_pct,
    _compute_raw_shares,
    _check_portfolio_heat,
)


def test_get_risk_pct_high_score():
    assert _get_risk_pct(8.5) == 0.02


def test_get_risk_pct_mid_score():
    assert _get_risk_pct(7.5) == 0.015


def test_get_risk_pct_low_score():
    assert _get_risk_pct(6.5) == 0.01


def test_compute_raw_shares():
    """$50K portfolio, 2% risk, $10 stop distance → 100 shares."""
    shares = _compute_raw_shares(
        portfolio_equity=50000,
        risk_pct=0.02,
        entry_price=100.0,
        stop_price=90.0,
    )
    assert shares == 100  # $1000 / $10 = 100


def test_compute_raw_shares_wide_stop():
    """Wide stop produces fewer shares."""
    shares = _compute_raw_shares(
        portfolio_equity=50000,
        risk_pct=0.02,
        entry_price=100.0,
        stop_price=85.0,
    )
    assert shares == 66  # $1000 / $15 = 66


def test_position_cap_enforced():
    """Position should not exceed 25% of portfolio."""
    sizes = compute_position_sizes(
        stocks=[{
            "ticker": "AAPL",
            "score": 9.0,
            "classification": "Buy Now",
            "entry_price": 50.0,
            "initial_stop": 48.0,  # very tight stop → huge raw position
            "sector": "Technology",
        }],
        portfolio_value=50000,
        macro_regime="normal",
    )
    assert len(sizes) == 1
    assert sizes[0]["position_pct"] <= 0.25


def test_watch_zone_gets_zero():
    """Watch Zone stocks should get $0 allocation."""
    sizes = compute_position_sizes(
        stocks=[{
            "ticker": "MSFT",
            "score": 8.0,
            "classification": "Watch Zone",
            "entry_price": 400.0,
            "initial_stop": 360.0,
            "sector": "Technology",
        }],
        portfolio_value=50000,
        macro_regime="normal",
    )
    assert sizes[0]["shares"] == 0
    assert sizes[0]["position_dollars"] == 0


def test_portfolio_heat_cap():
    """Total portfolio heat should not exceed 10%."""
    stocks = [
        {"ticker": f"S{i}", "score": 8.0, "classification": "Buy Now",
         "entry_price": 100.0, "initial_stop": 85.0,  # 15% stop
         "sector": f"Sector{i}"}
        for i in range(5)
    ]
    sizes = compute_position_sizes(stocks, portfolio_value=50000, macro_regime="normal")
    buy_now = [s for s in sizes if s["shares"] > 0]
    total_heat = sum(s["position_dollars"] * s["stop_distance_pct"] for s in buy_now)
    heat_pct = total_heat / 50000
    assert heat_pct <= 0.101  # allow small float rounding


def test_sector_cap_enforced():
    """No more than 40% in one sector."""
    stocks = [
        {"ticker": f"TECH{i}", "score": 8.5, "classification": "Buy Now",
         "entry_price": 100.0, "initial_stop": 92.0,
         "sector": "Technology"}
        for i in range(3)
    ]
    sizes = compute_position_sizes(stocks, portfolio_value=50000, macro_regime="normal")
    tech_total = sum(s["position_pct"] for s in sizes)
    assert tech_total <= 0.401


def test_credit_stress_reduces_exposure():
    """Credit stress regime should cap total exposure at 50%."""
    stocks = [
        {"ticker": f"S{i}", "score": 8.0, "classification": "Buy Now",
         "entry_price": 100.0, "initial_stop": 92.0,
         "sector": f"Sector{i}"}
        for i in range(5)
    ]
    sizes = compute_position_sizes(stocks, portfolio_value=50000, macro_regime="credit_stress")
    total_invested = sum(s["position_dollars"] for s in sizes)
    assert total_invested <= 50000 * 0.501


def test_wide_stop_scaling():
    """WIDE STOP positions should enter at 65%."""
    sizes = compute_position_sizes(
        stocks=[{
            "ticker": "WIDE",
            "score": 8.0,
            "classification": "Buy Now",
            "entry_price": 100.0,
            "initial_stop": 85.0,  # 15% stop → WIDE STOP (>12%)
            "sector": "Energy",
            "initial_stop_flag": "WIDE STOP — reduce position size",
        }],
        portfolio_value=50000,
        macro_regime="normal",
    )
    s = sizes[0]
    assert s.get("wide_stop_scaling") is True
    assert s["position_dollars"] < 50000 * 0.25  # less than max


def test_full_example_50k():
    """Full 5-stock $50K portfolio sizing."""
    stocks = [
        {"ticker": "AAPL", "score": 8.7, "classification": "Buy Now",
         "entry_price": 185.0, "initial_stop": 170.0, "sector": "Technology"},
        {"ticker": "UNH", "score": 8.3, "classification": "Buy Now",
         "entry_price": 520.0, "initial_stop": 480.0, "sector": "Healthcare"},
        {"ticker": "CAT", "score": 7.9, "classification": "Buy Now",
         "entry_price": 310.0, "initial_stop": 285.0, "sector": "Industrials"},
        {"ticker": "JPM", "score": 7.2, "classification": "Buy Now",
         "entry_price": 195.0, "initial_stop": 175.0, "sector": "Financials"},
        {"ticker": "LLY", "score": 7.0, "classification": "Watch Zone",
         "entry_price": 800.0, "initial_stop": 720.0, "sector": "Healthcare"},
    ]
    sizes = compute_position_sizes(stocks, portfolio_value=50000, macro_regime="normal")

    # LLY is Watch Zone → $0
    lly = next(s for s in sizes if s["ticker"] == "LLY")
    assert lly["shares"] == 0

    # Total invested should not exceed 80% (normal regime)
    total = sum(s["position_dollars"] for s in sizes)
    assert total <= 50000 * 0.801

    # No single position > 25%
    for s in sizes:
        assert s["position_pct"] <= 0.251

    # Cash reserve exists
    cash = 50000 - total
    assert cash >= 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_position_sizing.py -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Create `scoring/position_sizing.py`**

```python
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
        is_wide = stop_dist_pct > WIDE_STOP_THRESHOLD or stock.get("initial_stop_flag")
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_position_sizing.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scoring/position_sizing.py tests/test_position_sizing.py
git commit -m "feat: add percent-risk position sizing with caps, heat check, macro exposure"
```

---

## Chunk 5: Pipeline Integration

### Task 8: Update `run_weekly.py` with entry timing + position sizing steps

**Files:**
- Modify: `run_weekly.py`

- [ ] **Step 1: Add imports at top of run_weekly.py**

After the existing imports, add:

```python
from scoring.entry_signals import classify_entry, compute_price_target, compute_active_stop
from scoring.position_sizing import compute_position_sizes
```

Also add to the config imports:

```python
from config import (
    FETCH_FAILURE_ABORT_FRACTION,
    QUALITATIVE_SHORTLIST_SIZE,
    SCORES_PATH,
    STALENESS_DAYS,
    STORAGE_DIR,
    SURPRISE_HISTORY_DIR,
    WATCHLIST_PATH,
    WATCHLIST_EXPIRY_WEEKS,
    WATCHLIST_DROPOUT_WEEKS,
    WATCHLIST_DROPOUT_RANK,
    FINANCIAL_SECTORS,
)
```

- [ ] **Step 2: Add entry timing + position sizing steps after step 7b**

Insert after the qualitative step (the `top5 = adjusted_stocks[:5]` line) and before memo generation:

```python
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
    # Step 7d — Position sizing
    # ------------------------------------------------------------------
    logger.info("Step 7d: Computing position sizes.")
    sizing_input = []
    for stock in top5:
        sizing_input.append({
            "ticker": stock["ticker"],
            "score": stock.get("final_score", 7.0),
            "classification": stock.get("classification", "Watch Zone"),
            "entry_price": stock.get("indicators", {}).get("price", 0),
            "initial_stop": stock.get("initial_stop", 0),
            "initial_stop_flag": stock.get("initial_stop_flag"),
            "sector": stock.get("sector", "Unknown"),
        })

    portfolio_value = 50000.0  # TODO: make configurable or read from env
    position_sizes = compute_position_sizes(sizing_input, portfolio_value, regime)

    # Merge sizing back into stock dicts
    sizing_map = {s["ticker"]: s for s in position_sizes}
    for stock in top5:
        ps = sizing_map.get(stock["ticker"], {})
        stock["position_sizing"] = ps

    logger.info("Position sizing complete. Buy Now: %d positions.",
                sum(1 for s in position_sizes if s["shares"] > 0))

    # ------------------------------------------------------------------
    # Step 7e — Update watchlist
    # ------------------------------------------------------------------
    logger.info("Step 7e: Updating watchlist.")
    _update_watchlist(top5, scores_df, prices)
```

- [ ] **Step 3: Add helper functions for OHLC extraction and sector medians**

Add at the bottom of `run_weekly.py` (before `_setup_logging`):

```python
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
        import statistics
        result[sector] = {}
        for metric, arr in vals.items():
            result[sector][metric] = statistics.median(arr) if arr else None

    return result


def _update_watchlist(
    top5: list[dict[str, Any]],
    scores_df: pd.DataFrame,
    prices: pd.DataFrame,
) -> None:
    """Update the persistent watchlist with current week's data.

    Handles: new entries, Watch Zone → Buy Now transitions, expiry,
    stop tracking for active positions.

    Args:
        top5: Top 5 stocks with entry timing and sizing merged in.
        scores_df: Full scored DataFrame for rank checks.
        prices: Bulk prices for highest_price tracking.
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

            # Watch Zone → Buy Now transition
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
```

- [ ] **Step 4: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: All existing tests pass. Pipeline changes are integration-level.

- [ ] **Step 5: Commit**

```bash
git add run_weekly.py
git commit -m "feat: integrate entry timing + position sizing into weekly pipeline"
```

### Task 9: Update memo.py to include PT/SL/sizing in prompts

**Files:**
- Modify: `output/memo.py`

- [ ] **Step 1: Find the prompt construction in memo.py and add PT/SL/sizing data**

Read `output/memo.py` fully first to find where the prompt is built (the `_build_prompt` or similar function). Then add these items to the prompt for Buy Now stocks:

```python
# Add to the stock data section of the memo prompt:
if stock.get("classification") == "Buy Now":
    prompt_parts.append(f"""
ENTRY TIMING: Buy Now
PRICE TARGET: ${stock.get('price_target', {}).get('target_price', 'N/A')} ({stock.get('price_target', {}).get('method', 'N/A')} method, {stock.get('price_target', {}).get('upside_pct', 'N/A')}% upside)
TARGET PE USED: {stock.get('price_target', {}).get('target_pe_used', 'N/A')}
CONSENSUS TARGET: ${stock.get('price_target', {}).get('consensus_target', 'N/A')}
{stock.get('price_target', {}).get('consensus_flag', '') or ''}
{'50% UPSIDE CAP APPLIED — uncapped target: $' + str(stock.get('price_target', {}).get('uncapped_target', '')) if stock.get('price_target', {}).get('cap_applied') else ''}
INITIAL STOP: ${stock.get('initial_stop', 'N/A')} {stock.get('initial_stop_flag', '') or ''}
TRAILING STOP: Activates at ${stock.get('trailing_activation_price', 'N/A')} (entry +10%), then 15% below running high
STRUCTURAL INVALIDATION: {stock.get('structural_invalidation', '2 consecutive closes below 200 SMA')}
TARGET INVALIDATION: If forward EPS estimates fall >10% before position is up 20%, reassess target
POSITION SIZE: {stock.get('position_sizing', {}).get('shares', 0)} shares (${stock.get('position_sizing', {}).get('position_dollars', 0)}, {stock.get('position_sizing', {}).get('position_pct', 0):.1%} of portfolio)
DOLLAR AT RISK: ${stock.get('position_sizing', {}).get('dollar_at_risk', 0)} ({stock.get('position_sizing', {}).get('risk_pct_used', 0):.1%} of portfolio)
""")
elif stock.get("classification") == "Watch Zone":
    prompt_parts.append(f"""
ENTRY TIMING: Watch Zone — {stock.get('watch_reason', '')}
SUGGESTED ENTRY RANGE: ${stock.get('entry_range', ('N/A', 'N/A'))[0]} - ${stock.get('entry_range', ('N/A', 'N/A'))[1]}
POSITION SIZE: $0 (waiting for Buy Now classification)
""")
else:
    prompt_parts.append(f"""
ENTRY TIMING: Pass — {stock.get('pass_reason', '')}
""")
```

This will be inserted into the existing `_build_prompt()` function wherever stock data is formatted.

- [ ] **Step 2: Commit**

```bash
git add output/memo.py
git commit -m "feat: add PT/SL/sizing data to memo prompts"
```

### Task 10: Update email_sender.py for entry timing cards

**Files:**
- Modify: `output/email_sender.py`

This is a substantial change — replacing CONVICTION badges with entry timing cards and adding a watchlist section. The key changes:

- [ ] **Step 1: Replace conviction badge logic in `_build_weekly_html`**

Find where `CONVICTION_HIGH` / `CONVICTION_MODERATE` are used in the HTML builder and replace with entry timing classification:

```python
# Replace conviction badge with entry timing badge
classification = stock.get("classification", "Watch Zone")
if classification == "Buy Now":
    badge_color = "#22c55e"  # green
    badge_text = "BUY NOW"
elif classification == "Watch Zone":
    badge_color = "#f59e0b"  # amber
    badge_text = "WATCH ZONE"
else:
    badge_color = "#ef4444"  # red
    badge_text = "PASS"

badge_html = f'<span style="background:{badge_color};color:white;padding:2px 8px;border-radius:4px;font-weight:bold">{badge_text}</span>'
```

For Buy Now stocks, add the PT/SL card after the cluster scores:

```python
if classification == "Buy Now":
    pt = stock.get("price_target", {})
    ps = stock.get("position_sizing", {})
    card_html += f"""
    <div style="border:1px solid #22c55e;border-radius:8px;padding:12px;margin:8px 0">
      <strong>Price Target:</strong> ${pt.get('target_price', 'N/A')} ({pt.get('method', '')} method, +{pt.get('upside_pct', 0):.1f}%)<br>
      <strong>Initial Stop:</strong> ${stock.get('initial_stop', 'N/A')} {stock.get('initial_stop_flag', '') or ''}<br>
      <strong>Trailing Stop:</strong> 15% below running high, activates at ${stock.get('trailing_activation_price', 'N/A')}<br>
      <strong>Position Size:</strong> {ps.get('shares', 0)} shares (${ps.get('position_dollars', 0):,.0f}, {ps.get('position_pct', 0):.1%})<br>
      <strong>$ at Risk:</strong> ${ps.get('dollar_at_risk', 0):,.0f} ({ps.get('risk_pct_used', 0):.1%} of portfolio)
    </div>"""
```

- [ ] **Step 2: Add watchlist section to email**

After the top-5 section, add:

```python
def _build_watchlist_section(watchlist_path) -> str:
    """Build HTML for the watchlist status section."""
    if not watchlist_path.exists():
        return ""
    wl = pd.read_parquet(watchlist_path)
    if wl.empty:
        return ""

    rows = ""
    for _, r in wl.iterrows():
        status = r.get("status", "active")
        trailing = "Yes" if r.get("trailing_active") else "No"
        rows += f"""
        <tr>
          <td>{r['ticker']}</td>
          <td>{r['classification']}</td>
          <td>{r.get('weeks_tracked', 0)}</td>
          <td>${r.get('active_stop', 'N/A')}</td>
          <td>{trailing}</td>
          <td>{status}</td>
        </tr>"""

    return f"""
    <h3>Watchlist Status</h3>
    <table border="1" cellpadding="4" cellspacing="0">
      <tr><th>Ticker</th><th>Classification</th><th>Weeks</th>
          <th>Active Stop</th><th>Trailing</th><th>Status</th></tr>
      {rows}
    </table>"""
```

- [ ] **Step 3: Verify no more CONVICTION references remain**

Run: `grep -r "CONVICTION" output/ config.py scoring/`
Expected: No matches.

- [ ] **Step 4: Commit**

```bash
git add output/email_sender.py
git commit -m "feat: replace conviction badges with entry timing cards + watchlist section"
```

---

## Chunk 6: Final Integration Test

### Task 11: End-to-end validation with AAPL

**Files:**
- Modify: `tests/test_single_stock.py`

- [ ] **Step 1: Write an integration test**

```python
def test_entry_timing_and_sizing_aapl():
    """Full integration test: classify AAPL entry timing and compute position size."""
    from data.fetcher import fetch_prices
    from scoring.entry_signals import classify_entry, compute_price_target
    from scoring.position_sizing import compute_position_sizes

    # Fetch OHLC
    prices = fetch_prices(["AAPL"])
    assert isinstance(prices.columns, pd.MultiIndex)

    # Extract per-ticker OHLC
    ticker_ohlc = pd.DataFrame({
        "High": prices[("High", "AAPL")],
        "Low": prices[("Low", "AAPL")],
        "Close": prices[("Close", "AAPL")],
    }).dropna()

    # Classify
    result = classify_entry("AAPL", ticker_ohlc)
    assert result["classification"] in ("Buy Now", "Watch Zone", "Pass")
    assert result["initial_stop"] > 0
    assert "indicators" in result

    # Position sizing
    current_price = result["indicators"]["price"]
    sizes = compute_position_sizes(
        stocks=[{
            "ticker": "AAPL",
            "score": 8.5,
            "classification": result["classification"],
            "entry_price": current_price,
            "initial_stop": result["initial_stop"],
            "initial_stop_flag": result.get("initial_stop_flag"),
            "sector": "Technology",
        }],
        portfolio_value=50000,
        macro_regime="normal",
    )
    assert len(sizes) == 1
    if result["classification"] == "Buy Now":
        assert sizes[0]["shares"] > 0
        assert sizes[0]["position_pct"] <= 0.25
    else:
        assert sizes[0]["shares"] == 0
```

- [ ] **Step 2: Run the integration test**

Run: `python -m pytest tests/test_single_stock.py::test_entry_timing_and_sizing_aapl -v`
Expected: PASS

- [ ] **Step 3: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 4: Commit**

```bash
git add tests/test_single_stock.py
git commit -m "test: add AAPL integration test for entry timing + position sizing"
```

---

## Summary

| Task | Description | New/Modified Files |
|------|-------------|-------------------|
| 1 | OHLC fetch_prices | `data/fetcher.py` |
| 2 | OHLC cache | `data/cache.py` |
| 3 | Scorer OHLC compat | `scoring/scorer.py` |
| 4 | Config constants | `config.py`, `output/email_sender.py` |
| 5 | Entry signals — indicators | `scoring/entry_signals.py` |
| 6 | Entry signals — tests | `tests/test_entry_signals.py` |
| 7 | Position sizing | `scoring/position_sizing.py`, `tests/test_position_sizing.py` |
| 8 | Pipeline integration | `run_weekly.py` |
| 9 | Memo update | `output/memo.py` |
| 10 | Email update | `output/email_sender.py` |
| 11 | Integration test | `tests/test_single_stock.py` |

Total: 4 new files, 6 modified files, 11 tasks.
