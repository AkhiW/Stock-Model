from __future__ import annotations
import pytest
from scoring.position_sizing import (
    compute_position_sizes,
    check_trim_triggers,
    should_add_to_position,
    _get_risk_pct,
    _compute_raw_shares,
    _check_portfolio_heat,
)


def test_get_risk_pct_high_score():
    assert _get_risk_pct(8.5) == 0.015


def test_get_risk_pct_mid_score():
    assert _get_risk_pct(7.5) == 0.01


def test_get_risk_pct_low_score():
    assert _get_risk_pct(6.5) == 0.0075


def test_compute_raw_shares():
    """$50K portfolio, 1.5% risk, $10 stop distance -> 75 shares."""
    shares = _compute_raw_shares(
        portfolio_equity=50000,
        risk_pct=0.015,
        entry_price=100.0,
        stop_price=90.0,
    )
    assert shares == 75


def test_compute_raw_shares_wide_stop():
    """Wide stop produces fewer shares."""
    shares = _compute_raw_shares(
        portfolio_equity=50000,
        risk_pct=0.015,
        entry_price=100.0,
        stop_price=85.0,
    )
    assert shares == 50


def test_position_cap_enforced():
    """Position should not exceed 25% of portfolio."""
    sizes = compute_position_sizes(
        stocks=[{
            "ticker": "AAPL",
            "score": 9.0,
            "classification": "Buy Now",
            "entry_price": 50.0,
            "initial_stop": 48.0,  # very tight stop -> huge raw position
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
         "entry_price": 100.0, "initial_stop": 85.0,
         "sector": f"Sector{i}"}
        for i in range(5)
    ]
    sizes = compute_position_sizes(stocks, portfolio_value=50000, macro_regime="normal")
    buy_now = [s for s in sizes if s["shares"] > 0]
    total_heat = sum(s["position_dollars"] * s["stop_distance_pct"] for s in buy_now)
    heat_pct = total_heat / 50000
    assert heat_pct <= 0.101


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
    """Credit stress regime should cap total exposure at 55%."""
    stocks = [
        {"ticker": f"S{i}", "score": 8.0, "classification": "Buy Now",
         "entry_price": 100.0, "initial_stop": 92.0,
         "sector": f"Sector{i}"}
        for i in range(5)
    ]
    sizes = compute_position_sizes(stocks, portfolio_value=50000, macro_regime="credit_stress")
    total_invested = sum(s["position_dollars"] for s in sizes)
    assert total_invested <= 50000 * 0.551


def test_wide_stop_scaling():
    """WIDE STOP positions should enter at 65%."""
    sizes = compute_position_sizes(
        stocks=[{
            "ticker": "WIDE",
            "score": 8.0,
            "classification": "Buy Now",
            "entry_price": 100.0,
            "initial_stop": 85.0,  # 15% stop -> WIDE STOP (>12%)
            "sector": "Energy",
            "initial_stop_flag": "WIDE STOP — reduce position size",
        }],
        portfolio_value=50000,
        macro_regime="normal",
    )
    s = sizes[0]
    assert s.get("wide_stop_scaling") is True
    assert s["position_dollars"] < 50000 * 0.25


def test_trim_trigger_fires():
    """Position above 30% of portfolio should produce a trim action."""
    positions = [
        {"ticker": "AAPL", "shares": 100, "current_price": 200.0},  # $20K = 40% of $50K
    ]
    trims = check_trim_triggers(positions, portfolio_value=50000)
    assert len(trims) == 1
    assert trims[0]["ticker"] == "AAPL"
    assert trims[0]["shares_to_sell"] > 0
    # Target shares should bring it to ~25%
    target_value = trims[0]["target_shares"] * 200.0
    assert target_value <= 50000 * 0.26


def test_trim_trigger_no_action():
    """Position below 30% should not trigger a trim."""
    positions = [
        {"ticker": "AAPL", "shares": 50, "current_price": 200.0},  # $10K = 20% of $50K
    ]
    trims = check_trim_triggers(positions, portfolio_value=50000)
    assert len(trims) == 0


def test_should_add_to_position_allowed():
    """Adding to a top-5 Buy Now position is allowed."""
    assert should_add_to_position(
        "AAPL",
        top_5_tickers=["AAPL", "MSFT", "UNH", "CAT", "JPM"],
        classifications={"AAPL": "Buy Now"},
    ) is True


def test_should_add_to_position_not_top5():
    """Adding to a position not in top 5 is blocked."""
    assert should_add_to_position(
        "TSLA",
        top_5_tickers=["AAPL", "MSFT", "UNH", "CAT", "JPM"],
        classifications={"TSLA": "Buy Now"},
    ) is False


def test_should_add_to_position_not_buy_now():
    """Adding to a Watch Zone position is blocked."""
    assert should_add_to_position(
        "AAPL",
        top_5_tickers=["AAPL", "MSFT", "UNH", "CAT", "JPM"],
        classifications={"AAPL": "Watch Zone"},
    ) is False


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

    # LLY is Watch Zone -> $0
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
