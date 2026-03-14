"""Run the full weekly pipeline against 10 stocks instead of 500.

Includes memos (Claude API) and email send — the real deal.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch

TEST_TICKERS = ["AAPL", "MSFT", "JPM", "UNH", "CAT", "XOM", "LLY", "NVDA", "PG", "META"]

def mock_get_sp500_tickers():
    return TEST_TICKERS, {"added": [], "removed": []}

if __name__ == "__main__":
    with patch("run_weekly.get_sp500_tickers", mock_get_sp500_tickers):
        from run_weekly import main
        main()
