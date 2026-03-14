from __future__ import annotations

# broker/paper_client.py — thin wrapper around the Paper (paperinvest.io) API.
#
# Public functions:
#   get_portfolio()    -> dict with totalEquity, settledCash, positions
#   place_order(...)   -> dict with orderId, status
#   get_order(id)      -> dict with order details + fill info
#   cancel_order(id)   -> dict confirmation
#   get_positions()    -> list of position dicts
#   sell_position(...)  -> dict with orderId for a sell order

import json
import logging
import os
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (from environment)
# ---------------------------------------------------------------------------

_BASE_URL = "https://api.paperinvest.io"
_USER_AGENT = "StockScorer/1.0"

# JWT token cache — tokens last ~24 hours, refresh as needed.
_jwt_token: str | None = None
_jwt_expires: float = 0.0


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

def _get_token() -> str:
    """Get a valid JWT token, refreshing if expired.

    Returns:
        JWT token string.
    """
    global _jwt_token, _jwt_expires

    if _jwt_token and time.time() < _jwt_expires:
        return _jwt_token

    api_key = os.environ.get("PAPER_API_KEY")
    if not api_key:
        raise RuntimeError("PAPER_API_KEY not set in environment.")

    data = _post("/v1/auth/token", {"apiKey": api_key}, auth=False)
    _jwt_token = data["token"]
    # Tokens expire in ~24h; refresh 1h early to be safe.
    _jwt_expires = time.time() + 23 * 3600
    logger.info("Paper API: authenticated successfully.")
    return _jwt_token


def _get_account_id() -> str:
    """Read PAPER_ACCOUNT_ID from environment."""
    acct = os.environ.get("PAPER_ACCOUNT_ID")
    if not acct:
        raise RuntimeError("PAPER_ACCOUNT_ID not set in environment.")
    return acct


def _get_portfolio_id() -> str:
    """Read PAPER_PORTFOLIO_ID from environment."""
    pid = os.environ.get("PAPER_PORTFOLIO_ID")
    if not pid:
        raise RuntimeError("PAPER_PORTFOLIO_ID not set in environment.")
    return pid


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _request(
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    auth: bool = True,
) -> dict[str, Any]:
    """Make an HTTP request to the Paper API.

    Args:
        method: HTTP method (GET, POST, PUT, DELETE).
        path: API path (e.g. /v1/orders).
        body: JSON body for POST/PUT requests.
        auth: Whether to include the JWT Authorization header.

    Returns:
        Parsed JSON response dict.
    """
    url = f"{_BASE_URL}{path}"
    req = Request(url, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", _USER_AGENT)

    if auth:
        token = _get_token()
        req.add_header("Authorization", f"Bearer {token}")

    if body is not None:
        req.data = json.dumps(body).encode("utf-8")

    try:
        resp = urlopen(req, timeout=30)
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}
    except HTTPError as e:
        error_body = ""
        try:
            error_body = e.read().decode("utf-8")
        except Exception:
            pass
        logger.error("Paper API %s %s -> %d", method, path, e.code)
        logger.debug("Paper API error body: %s", error_body)
        raise PaperAPIError(e.code, error_body) from e


def _get(path: str) -> Any:
    """GET request."""
    return _request("GET", path)


def _post(path: str, body: dict[str, Any], auth: bool = True) -> Any:
    """POST request."""
    return _request("POST", path, body=body, auth=auth)


def _put(path: str, body: dict[str, Any]) -> Any:
    """PUT request."""
    return _request("PUT", path, body=body)


def _delete(path: str) -> Any:
    """DELETE request."""
    return _request("DELETE", path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_portfolio() -> dict[str, Any]:
    """Fetch portfolio summary including equity, cash, and positions.

    Returns:
        Dict with keys: totalEquity, settledCash, longMarketValue,
        equities (list of position dicts), and more.
    """
    acct = _get_account_id()
    portfolios = _get(f"/v1/accounts/{acct}/portfolios")

    pid = _get_portfolio_id()
    for p in portfolios:
        if p.get("portfolioId") == pid:
            return p

    # If only one portfolio, use it regardless of ID match.
    if len(portfolios) == 1:
        return portfolios[0]

    raise PaperAPIError(404, f"Portfolio {pid} not found in account {acct}.")


def get_equity() -> float:
    """Get current total portfolio equity.

    Returns:
        Total equity in dollars.
    """
    portfolio = get_portfolio()
    equity = float(portfolio.get("totalEquity", 0))
    logger.info("Paper portfolio equity: $%.2f", equity)
    return equity


def get_positions() -> list[dict[str, Any]]:
    """Get all open equity positions.

    Returns:
        List of position dicts with symbol, quantity, marketValue, etc.
    """
    portfolio = get_portfolio()
    return portfolio.get("equities", [])


def place_order(
    symbol: str,
    quantity: int,
    side: str = "BUY_TO_OPEN",
    order_type: str = "MARKET",
    limit_price: float | None = None,
    stop_price: float | None = None,
    time_in_force: str = "DAY",
) -> dict[str, Any]:
    """Place an equity order on Paper.

    Args:
        symbol: Ticker symbol (e.g. "AAPL").
        quantity: Number of shares.
        side: BUY_TO_OPEN, BUY_TO_CLOSE, SELL_TO_OPEN, SELL_TO_CLOSE.
        order_type: MARKET, LIMIT, STOP, STOP_LIMIT.
        limit_price: Required for LIMIT and STOP_LIMIT orders.
        stop_price: Required for STOP and STOP_LIMIT orders.
        time_in_force: DAY, GTC, IOC, FOK.

    Returns:
        Order response dict with orderId, status, etc.
    """
    body: dict[str, Any] = {
        "portfolioId": _get_portfolio_id(),
        "accountId": _get_account_id(),
        "symbol": symbol,
        "quantity": quantity,
        "side": side,
        "type": order_type,
        "timeInForce": time_in_force,
        "assetClass": "EQUITY",
    }

    if limit_price is not None:
        body["limitPrice"] = limit_price
    if stop_price is not None:
        body["stopPrice"] = stop_price

    result = _post("/v1/orders", body)
    logger.info(
        "Paper order placed: %s %d %s @ %s -> %s (id=%s)",
        side, quantity, symbol, order_type,
        result.get("status"), result.get("orderId"),
    )
    return result


def get_order(order_id: str) -> dict[str, Any]:
    """Get order details by ID.

    Args:
        order_id: UUID of the order.

    Returns:
        Order dict with status, fills, etc.
    """
    return _get(f"/v1/orders/{order_id}")


def cancel_order(order_id: str) -> dict[str, Any]:
    """Cancel a pending order.

    Args:
        order_id: UUID of the order to cancel.

    Returns:
        Cancellation confirmation dict.
    """
    result = _delete(f"/v1/orders/{order_id}")
    logger.info("Paper order cancelled: %s", order_id)
    return result


def sell_position(
    symbol: str,
    quantity: int,
    order_type: str = "MARKET",
    stop_price: float | None = None,
) -> dict[str, Any]:
    """Sell an existing position (convenience wrapper around place_order).

    Args:
        symbol: Ticker to sell.
        quantity: Shares to sell.
        order_type: MARKET or STOP.
        stop_price: Required if order_type is STOP.

    Returns:
        Order response dict.
    """
    return place_order(
        symbol=symbol,
        quantity=quantity,
        side="SELL_TO_CLOSE",
        order_type=order_type,
        stop_price=stop_price,
    )


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PaperAPIError(Exception):
    """Raised when the Paper API returns an error response."""

    def __init__(self, status_code: int, body: str) -> None:
        self.status_code = status_code
        self.body = body
        super().__init__(f"Paper API error {status_code}: {body}")
