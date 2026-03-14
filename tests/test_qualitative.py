from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

import pandas as pd

from scoring.qualitative import (
    apply_qualitative_modifiers,
    fetch_news,
    fetch_sec_filings,
    run_qualitative_analysis,
)


# ---------------------------------------------------------------------------
# fetch_news tests
# ---------------------------------------------------------------------------

def test_fetch_news_returns_headlines():
    """fetch_news should return a list of dicts with title, body, date keys."""
    mock_results = [
        {"title": "AAPL hits new high", "body": "Apple stock surged...", "date": "2026-03-10"},
        {"title": "iPhone sales strong", "body": "Quarterly results...", "date": "2026-03-09"},
    ]
    with patch("scoring.qualitative.DDGS") as MockDDGS:
        MockDDGS.return_value.news.return_value = mock_results
        result = fetch_news("AAPL", "Apple Inc.")

    assert len(result) == 2
    assert result[0]["title"] == "AAPL hits new high"


def test_fetch_news_returns_empty_on_error():
    """fetch_news should return an empty list if search fails."""
    with patch("scoring.qualitative.DDGS") as MockDDGS:
        MockDDGS.return_value.news.side_effect = Exception("Network error")
        result = fetch_news("AAPL", "Apple Inc.")

    assert result == []


# ---------------------------------------------------------------------------
# fetch_sec_filings tests
# ---------------------------------------------------------------------------

def test_fetch_sec_filings_returns_filings():
    """fetch_sec_filings should return a list of filing summary dicts."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "hits": {
            "hits": [
                {
                    "_source": {
                        "file_description": "Current report",
                        "form_type": "8-K",
                        "file_date": "2026-03-01",
                        "display_names": ["Apple Inc."],
                    }
                }
            ]
        }
    }

    with patch("scoring.qualitative.requests.get", return_value=mock_response):
        result = fetch_sec_filings("AAPL")

    assert len(result) >= 1
    assert any(f["form_type"] == "8-K" for f in result)


def test_fetch_sec_filings_returns_empty_on_error():
    """fetch_sec_filings should return empty list on network error."""
    with patch("scoring.qualitative.requests.get", side_effect=Exception("Timeout")):
        result = fetch_sec_filings("AAPL")

    assert result == []


# ---------------------------------------------------------------------------
# run_qualitative_analysis tests
# ---------------------------------------------------------------------------

def test_run_qualitative_analysis_parses_response():
    """run_qualitative_analysis should parse Claude's JSON into modifier + rationale."""
    mock_claude_response = json.dumps({
        "catalyst": {"score": 0.15, "justification": "New contract win."},
        "risk": {"score": 0.0, "justification": "No flags."},
        "narrative": {"score": 0.05, "justification": "Positive coverage shift."},
        "sentiment": {"score": 0.10, "justification": "Uniformly positive headlines."},
        "contradiction": {"score": 0.0, "justification": "No contradictions."},
        "modifier": 0.30,
        "confidence": "medium",
        "rationale": "Strong catalyst from contract win. Positive news sentiment."
    })

    mock_response = MagicMock()
    mock_response.content = [MagicMock(text=mock_claude_response)]
    mock_response.usage = MagicMock(input_tokens=500, output_tokens=200)

    with patch("scoring.qualitative.Anthropic") as MockClient:
        MockClient.return_value.messages.create.return_value = mock_response
        with patch("scoring.qualitative._load_usage", return_value={}):
            with patch("scoring.qualitative._monthly_spend", return_value=0.0):
                with patch("scoring.qualitative._record_usage"):
                    with patch("scoring.qualitative._save_usage"):
                        result = run_qualitative_analysis(
                            stock_data={"ticker": "AAPL", "company_name": "Apple Inc.",
                                        "sector": "Technology", "final_score": 8.5,
                                        "cluster_scores": {"earnings_quality": 9.0},
                                        "macro_regime": "normal"},
                            news=[{"title": "Apple wins DoD contract", "body": "...", "date": "2026-03-10"}],
                            filings=[],
                            analyst_data={"eps_revisions": {}, "eps_trend": {}},
                        )

    assert result["modifier"] == 0.30
    assert result["confidence"] == "medium"
    assert result["scaled_modifier"] == 0.15  # 0.30 * 0.5 (medium)
    assert "contract win" in result["rationale"].lower()


def test_run_qualitative_analysis_returns_zero_on_parse_error():
    """If Claude returns unparseable JSON, modifier should be 0.0."""
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="This is not valid JSON at all")]
    mock_response.usage = MagicMock(input_tokens=500, output_tokens=50)

    with patch("scoring.qualitative.Anthropic") as MockClient:
        MockClient.return_value.messages.create.return_value = mock_response
        with patch("scoring.qualitative._load_usage", return_value={}):
            with patch("scoring.qualitative._monthly_spend", return_value=0.0):
                with patch("scoring.qualitative._record_usage"):
                    with patch("scoring.qualitative._save_usage"):
                        result = run_qualitative_analysis(
                            stock_data={"ticker": "AAPL", "company_name": "Apple Inc.",
                                        "sector": "Technology", "final_score": 8.5,
                                        "cluster_scores": {}, "macro_regime": "normal"},
                            news=[], filings=[], analyst_data={},
                        )

    assert result["modifier"] == 0.0
    assert result["scaled_modifier"] == 0.0
    assert result["confidence"] == "low"


# ---------------------------------------------------------------------------
# apply_qualitative_modifiers tests
# ---------------------------------------------------------------------------

def test_apply_qualitative_modifiers_adjusts_scores():
    """Orchestrator should fetch data, run analysis, and return adjusted stocks."""
    top_stocks = [
        {"ticker": "AAPL", "company_name": "Apple Inc.", "sector": "Technology",
         "final_score": 8.5, "rank": 1, "cluster_scores": {},
         "cluster_weights": {}, "macro_regime": "normal", "raw_metrics": {}},
        {"ticker": "MSFT", "company_name": "Microsoft Corp.", "sector": "Technology",
         "final_score": 8.0, "rank": 2, "cluster_scores": {},
         "cluster_weights": {}, "macro_regime": "normal", "raw_metrics": {}},
    ]
    all_data = {
        "AAPL": {"eps_revisions": pd.DataFrame(), "eps_trend": pd.DataFrame()},
        "MSFT": {"eps_revisions": pd.DataFrame(), "eps_trend": pd.DataFrame()},
    }

    mock_qual_result = {
        "modifier": 0.20, "confidence": "high", "scaled_modifier": 0.20,
        "rationale": "Test rationale.", "criteria": {},
        "cost_usd": 0.001, "input_tokens": 100, "output_tokens": 50,
    }

    with patch("scoring.qualitative.fetch_news", return_value=[]):
        with patch("scoring.qualitative.fetch_sec_filings", return_value=[]):
            with patch("scoring.qualitative.run_qualitative_analysis",
                       return_value=mock_qual_result):
                result = apply_qualitative_modifiers(top_stocks, all_data)

    assert len(result) == 2
    assert result[0]["adjusted_score"] == 8.7  # 8.5 + 0.20
    assert result[0]["qual_modifier"] == 0.20
    assert result[0]["qual_rationale"] == "Test rationale."


def test_apply_qualitative_modifiers_clamps_score():
    """Adjusted score should be clamped to [1.0, 10.0]."""
    top_stocks = [
        {"ticker": "AAPL", "company_name": "Apple Inc.", "sector": "Technology",
         "final_score": 9.8, "rank": 1, "cluster_scores": {},
         "cluster_weights": {}, "macro_regime": "normal", "raw_metrics": {}},
    ]
    all_data = {
        "AAPL": {"eps_revisions": pd.DataFrame(), "eps_trend": pd.DataFrame()},
    }

    mock_qual_result = {
        "modifier": 0.50, "confidence": "high", "scaled_modifier": 0.50,
        "rationale": "Test.", "criteria": {},
        "cost_usd": 0.001, "input_tokens": 100, "output_tokens": 50,
    }

    with patch("scoring.qualitative.fetch_news", return_value=[]):
        with patch("scoring.qualitative.fetch_sec_filings", return_value=[]):
            with patch("scoring.qualitative.run_qualitative_analysis",
                       return_value=mock_qual_result):
                result = apply_qualitative_modifiers(top_stocks, all_data)

    assert result[0]["adjusted_score"] == 10.0  # Clamped
