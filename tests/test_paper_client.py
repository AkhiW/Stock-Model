from __future__ import annotations

"""Tests for broker/paper_client.py.

These are live integration tests against the Paper sandbox API.
They require PAPER_API_KEY, PAPER_ACCOUNT_ID, and PAPER_PORTFOLIO_ID
to be set in .env.

Run with: pytest tests/test_paper_client.py -v
"""

import os
import pytest
from dotenv import load_dotenv

load_dotenv()

# Skip entire module if Paper credentials are missing.
pytestmark = pytest.mark.skipif(
    not os.environ.get("PAPER_API_KEY"),
    reason="PAPER_API_KEY not set — skipping Paper integration tests.",
)

from broker.paper_client import (
    PaperAPIError,
    _get_token,
    get_equity,
    get_portfolio,
    get_positions,
    place_order,
    get_order,
    cancel_order,
)


class TestAuthentication:
    def test_get_token_returns_jwt(self):
        token = _get_token()
        assert token is not None
        assert len(token) > 50
        assert token.startswith("eyJ")  # JWT header

    def test_get_token_caches(self):
        t1 = _get_token()
        t2 = _get_token()
        assert t1 == t2  # should return cached token


class TestPortfolio:
    def test_get_portfolio_returns_dict(self):
        p = get_portfolio()
        assert isinstance(p, dict)
        assert "totalEquity" in p
        assert "settledCash" in p
        assert "portfolioId" in p

    def test_get_equity_returns_float(self):
        equity = get_equity()
        assert isinstance(equity, float)
        assert equity > 0

    def test_get_positions_returns_list(self):
        positions = get_positions()
        assert isinstance(positions, list)


class TestOrders:
    def test_place_and_cancel_limit_order(self):
        """Place a limit order far below market, then cancel it."""
        # Place a limit buy at $1 — will never fill.
        # Paper rejects orders outside trading hours, so handle that.
        try:
            order = place_order(
                symbol="AAPL",
                quantity=1,
                side="BUY_TO_OPEN",
                order_type="LIMIT",
                limit_price=1.00,
                time_in_force="DAY",
            )
        except PaperAPIError as exc:
            if "closed" in str(exc).lower() or "trading hours" in str(exc).lower():
                pytest.skip("Market closed — cannot test order placement.")
            raise

        assert "orderId" in order
        order_id = order["orderId"]

        # Check order exists.
        details = get_order(order_id)
        assert details["orderId"] == order_id
        assert details["symbol"] == "AAPL"

        # Cancel it.
        try:
            cancel_order(order_id)
        except PaperAPIError:
            pass  # May already be rejected/cancelled.

    def test_place_order_invalid_symbol(self):
        """Placing an order for a nonsense symbol should fail."""
        with pytest.raises(PaperAPIError):
            place_order(
                symbol="ZZZZZZZ999",
                quantity=1,
                side="BUY_TO_OPEN",
                order_type="MARKET",
            )
