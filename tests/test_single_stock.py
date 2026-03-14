# tests/test_single_stock.py — proof-of-concept validation against AAPL.
#
# These are INTEGRATION tests. They make real network calls to Yahoo Finance.
# Run them before building the scoring pipeline to confirm the data layer works.
#
# Usage:
#   pytest tests/test_single_stock.py -v
#
# Expected runtime: ~15–30 seconds (fetcher jitter + network).

import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TEST_TICKER = "AAPL"

# Keys we expect in every fundamentals dict, even if some are empty DataFrames.
EXPECTED_DF_KEYS = [
    "income_stmt",
    "quarterly_income_stmt",
    "balance_sheet",
    "cash_flow",
    "quarterly_cash_flow",
    "eps_revisions",
    "eps_trend",
    "earnings_history",
    "insider_transactions",
]

# Fields we need in ticker.info for scoring to work.
REQUIRED_INFO_FIELDS = [
    "sector",
    "marketCap",
    "enterpriseValue",
]


# ---------------------------------------------------------------------------
# Fetcher tests (network — hits Yahoo Finance)
# ---------------------------------------------------------------------------

class TestFetchFundamentals:
    """Validate fetch_fundamentals() against AAPL."""

    def test_returns_all_expected_keys(self, fundamentals):
        for key in EXPECTED_DF_KEYS:
            assert key in fundamentals, f"Missing key: {key}"
        assert "info" in fundamentals

    def test_dataframe_types(self, fundamentals):
        for key in EXPECTED_DF_KEYS:
            assert isinstance(fundamentals[key], pd.DataFrame), (
                f"{key} should be a DataFrame, got {type(fundamentals[key])}"
            )

    def test_info_is_dict(self, fundamentals):
        assert isinstance(fundamentals["info"], dict)

    def test_core_financials_not_empty(self, fundamentals):
        """The big four financial statements should never be empty for AAPL."""
        for key in ["income_stmt", "balance_sheet", "cash_flow", "quarterly_income_stmt"]:
            df = fundamentals[key]
            assert not df.empty, f"{key} is empty — yfinance may be returning no data."

    def test_info_has_required_fields(self, fundamentals):
        info = fundamentals["info"]
        for field in REQUIRED_INFO_FIELDS:
            assert field in info, f"ticker.info missing field: {field}"
            assert info[field] is not None, f"ticker.info[{field!r}] is None"

    def test_sector_is_string(self, fundamentals):
        sector = fundamentals["info"].get("sector")
        assert isinstance(sector, str) and len(sector) > 0

    def test_market_cap_positive(self, fundamentals):
        mc = fundamentals["info"].get("marketCap", 0)
        assert mc > 0, f"marketCap is {mc}"

    def test_earnings_history_has_four_quarters(self, fundamentals):
        df = fundamentals["earnings_history"]
        if df.empty:
            pytest.skip("earnings_history returned empty — yfinance data gap.")
        assert len(df) >= 4, f"Expected >= 4 quarters, got {len(df)}"


class TestFetchPrices:
    """Validate fetch_prices() against a single ticker."""

    def test_returns_dataframe(self, prices):
        assert isinstance(prices, pd.DataFrame)

    def test_not_empty(self, prices):
        assert not prices.empty

    def test_returns_multiindex_ohlc(self, prices):
        """fetch_prices should return MultiIndex columns with High, Low, Close."""
        assert isinstance(prices.columns, pd.MultiIndex), "Expected MultiIndex columns"
        levels = prices.columns.get_level_values(0).unique().tolist()
        for col in ["High", "Low", "Close"]:
            assert col in levels, f"Missing {col} in price columns"

    def test_has_aapl_in_ohlc(self, prices):
        tickers = prices.columns.get_level_values(1).unique().tolist()
        assert TEST_TICKER in tickers, (
            f"Expected '{TEST_TICKER}' in ticker level, got: {tickers}"
        )

    def test_roughly_13_months_of_data(self, prices):
        # 13 months ~ 280 trading days. Allow a wide margin.
        assert len(prices) >= 240, f"Expected ~280 rows, got {len(prices)}"

    def test_no_all_nan_columns(self, prices):
        all_nan = prices.columns[prices.isna().all()].tolist()
        assert not all_nan, f"Columns with all NaN: {all_nan}"


# ---------------------------------------------------------------------------
# Cache round-trip tests (no network — uses temp directory)
# ---------------------------------------------------------------------------

class TestCacheRoundTrip:
    """Write then read fundamentals and confirm data integrity."""

    def test_write_and_read_back(self, fundamentals, tmp_cache_dir):
        from data import cache

        with patch("data.cache.RAW_CACHE_DIR", tmp_cache_dir):
            cache.write_fundamentals(TEST_TICKER, fundamentals)
            recovered, stale = cache.read_fundamentals(TEST_TICKER)

        assert recovered is not None, "read_fundamentals returned None after write."
        assert not stale, "Freshly written cache should not be stale."

    def test_dataframes_survive_round_trip(self, fundamentals, tmp_cache_dir):
        from data import cache

        with patch("data.cache.RAW_CACHE_DIR", tmp_cache_dir):
            cache.write_fundamentals(TEST_TICKER, fundamentals)
            recovered, _ = cache.read_fundamentals(TEST_TICKER)

        for key in EXPECTED_DF_KEYS:
            original = fundamentals[key]
            cached = recovered[key]
            # Shape must be preserved.
            assert original.shape == cached.shape, (
                f"{key}: shape mismatch — original {original.shape}, cached {cached.shape}"
            )

    def test_info_survives_round_trip(self, fundamentals, tmp_cache_dir):
        from data import cache

        with patch("data.cache.RAW_CACHE_DIR", tmp_cache_dir):
            cache.write_fundamentals(TEST_TICKER, fundamentals)
            recovered, _ = cache.read_fundamentals(TEST_TICKER)

        original_info = fundamentals["info"]
        cached_info = recovered["info"]
        for field in REQUIRED_INFO_FIELDS:
            assert cached_info.get(field) == original_info.get(field), (
                f"info[{field!r}] changed after round-trip."
            )

    def test_has_cache_true_after_write(self, fundamentals, tmp_cache_dir):
        from data import cache

        with patch("data.cache.RAW_CACHE_DIR", tmp_cache_dir):
            assert not cache.has_cache(TEST_TICKER)
            cache.write_fundamentals(TEST_TICKER, fundamentals)
            assert cache.has_cache(TEST_TICKER)

    def test_prices_round_trip(self, prices, tmp_cache_dir):
        from data import cache
        prices_path = tmp_cache_dir.parent / "prices.parquet"

        with patch("data.cache.PRICES_PATH", prices_path):
            cache.write_prices(prices)
            recovered = cache.read_prices()

        assert recovered is not None
        assert recovered.shape == prices.shape
        # MultiIndex columns should survive round-trip
        assert isinstance(recovered.columns, pd.MultiIndex)
        levels = recovered.columns.get_level_values(0).unique().tolist()
        for col in ["High", "Low", "Close"]:
            assert col in levels


class TestStaleness:
    """Confirm stale detection works."""

    def test_stale_after_backdating_timestamp(self, fundamentals, tmp_cache_dir):
        from data import cache
        from datetime import datetime, timedelta, timezone

        with patch("data.cache.RAW_CACHE_DIR", tmp_cache_dir):
            cache.write_fundamentals(TEST_TICKER, fundamentals)

            # Backdate the timestamp by 15 days (beyond the 14-day threshold).
            ts_path = tmp_cache_dir / TEST_TICKER / "fetched_at.txt"
            old_ts = datetime.now(timezone.utc) - timedelta(days=15)
            ts_path.write_text(old_ts.isoformat())

            _, stale = cache.read_fundamentals(TEST_TICKER)

        assert stale, "Data backdated 15 days should be flagged as stale."

    def test_not_stale_fresh_write(self, fundamentals, tmp_cache_dir):
        from data import cache

        with patch("data.cache.RAW_CACHE_DIR", tmp_cache_dir):
            cache.write_fundamentals(TEST_TICKER, fundamentals)
            _, stale = cache.read_fundamentals(TEST_TICKER)

        assert not stale

    def test_no_cache_returns_none(self, tmp_cache_dir):
        from data import cache

        with patch("data.cache.RAW_CACHE_DIR", tmp_cache_dir):
            result, stale = cache.read_fundamentals("ZZZZ")

        assert result is None
        assert not stale


# ---------------------------------------------------------------------------
# Scorer OHLC compatibility test
# ---------------------------------------------------------------------------

class TestScorerOHLCCompat:
    """Verify _get_price_series works with OHLC MultiIndex prices."""

    def test_get_price_series_from_ohlc(self, prices):
        import numpy as np
        from scoring.scorer import _get_price_series
        series = _get_price_series(TEST_TICKER, prices)
        assert len(series) > 0
        assert not series.empty


# ---------------------------------------------------------------------------
# Entry timing + position sizing integration test
# ---------------------------------------------------------------------------

def test_entry_timing_and_sizing_aapl(prices):
    """Full integration test: classify AAPL entry timing and compute position size."""
    from scoring.entry_signals import classify_entry, compute_price_target
    from scoring.position_sizing import compute_position_sizes

    assert isinstance(prices.columns, pd.MultiIndex)

    # Extract per-ticker OHLC
    ticker_ohlc = pd.DataFrame({
        "High": prices[("High", TEST_TICKER)],
        "Low": prices[("Low", TEST_TICKER)],
        "Close": prices[("Close", TEST_TICKER)],
    }).dropna()

    # Classify
    result = classify_entry(TEST_TICKER, ticker_ohlc)
    assert result["classification"] in ("Buy Now", "Watch Zone", "Pass")
    assert result["initial_stop"] > 0
    assert "indicators" in result

    # Position sizing
    current_price = result["indicators"]["price"]
    sizes = compute_position_sizes(
        stocks=[{
            "ticker": TEST_TICKER,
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fundamentals():
    """Fetch AAPL fundamentals once for the whole module — avoids repeat network calls."""
    from data.fetcher import fetch_fundamentals
    return fetch_fundamentals(TEST_TICKER)


@pytest.fixture(scope="module")
def prices():
    """Fetch AAPL price history once for the whole module."""
    from data.fetcher import fetch_prices
    return fetch_prices([TEST_TICKER])


@pytest.fixture
def tmp_cache_dir(tmp_path):
    """Provide a fresh temporary directory as the cache root for each test."""
    cache_root = tmp_path / "raw_cache"
    cache_root.mkdir()
    return cache_root
