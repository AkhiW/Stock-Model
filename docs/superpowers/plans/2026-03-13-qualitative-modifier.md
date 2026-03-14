# Qualitative Modifier Layer — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a qualitative analysis layer that uses Claude to evaluate news, SEC filings, and analyst signals for the top 25 stocks, producing a score modifier that adjusts the final ranking before top 5 selection.

**Architecture:** After quant scoring ranks all stocks, the top 25 are shortlisted. For each, we fetch recent news (DuckDuckGo), SEC filings (EDGAR), and reuse existing analyst data. One Claude call per stock scores 5 rubric criteria, producing a -1.0 to +1.0 modifier (confidence-scaled) that adjusts the quant score. The top 5 are then selected from the adjusted rankings.

**Tech Stack:** Python 3.9+, duckduckgo-search, requests (EDGAR), anthropic SDK (Claude rubric calls), concurrent.futures (parallelism)

**Spec:** `docs/superpowers/specs/2026-03-13-qualitative-modifier-design.md`

---

## Chunk 1: Config, Dependencies, and Scorer Refactor

### Task 1: Add qualitative constants to config.py

**Files:**
- Modify: `config.py:148-162`

- [ ] **Step 1: Write the new constants**

Add these constants at the end of the Claude API section in `config.py` (after line 162):

```python
# ---------------------------------------------------------------------------
# Qualitative modifier
# ---------------------------------------------------------------------------

QUALITATIVE_SHORTLIST_SIZE: int = 25
QUALIFIER_MODIFIER_MIN: float = -1.0
QUALIFIER_MODIFIER_MAX: float = 1.0
CONFIDENCE_SCALING: dict[str, float] = {"high": 1.0, "medium": 0.5, "low": 0.25}
NEWS_LOOKBACK_DAYS: int = 7
SEC_8K_LOOKBACK_DAYS: int = 30
SEC_10K10Q_LOOKBACK_DAYS: int = 14
QUALITATIVE_MAX_CONCURRENT_CLAUDE: int = 5
QUALITATIVE_MAX_TOKENS: int = 600          # max_tokens for qualitative Claude calls

import os
EDGAR_USER_AGENT: str = os.getenv("EDGAR_USER_AGENT", "StockScorer user@example.com")
```

Also update the existing budget constant:

```python
# Change line 155:
CLAUDE_MONTHLY_BUDGET_USD: float = 10.00   # Increased from 5.00 to cover qualitative calls.
```

And update the warn threshold proportionally:

```python
# Change line 156:
CLAUDE_WARN_BUDGET_USD: float = 8.00       # Increased from 4.00.
```

- [ ] **Step 2: Verify config loads without errors**

Run: `python -c "import config; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add config.py
git commit -m "feat: add qualitative modifier constants and increase API budget"
```

---

### Task 2: Add duckduckgo-search to requirements.txt

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add the dependency**

Append to `requirements.txt`:

```
# Qualitative modifier — news search
duckduckgo-search>=7.0.0
```

- [ ] **Step 2: Install the new dependency**

Run: `pip install duckduckgo-search>=7.0.0`
Expected: Successfully installed duckduckgo-search

- [ ] **Step 3: Verify import works**

Run: `python -c "from duckduckgo_search import DDGS; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add requirements.txt
git commit -m "feat: add duckduckgo-search dependency for qualitative news fetching"
```

---

### Task 3: Add EDGAR_USER_AGENT to .env

**Files:**
- Modify: `.env`
- Modify: `.env.example`

- [ ] **Step 1: Add EDGAR_USER_AGENT to .env**

Append to `.env`:

```
# EDGAR SEC filings (qualitative modifier)
EDGAR_USER_AGENT=StockScorer user@example.com
```

- [ ] **Step 2: Add to .env.example too**

Append to `.env.example`:

```
EDGAR_USER_AGENT=StockScorer your-email@example.com
```

- [ ] **Step 3: Commit**

```bash
git add .env.example
git commit -m "feat: add EDGAR_USER_AGENT to env example"
```

Note: Do NOT commit `.env` — it is gitignored.

---

### Task 4: Refactor select_top5 to select_top_n in scorer.py

**Files:**
- Modify: `scoring/scorer.py:160-219`
- Modify: `run_weekly.py:45,150`

- [ ] **Step 1: Write a test for select_top_n**

Create file `tests/test_scorer_top_n.py`:

```python
from __future__ import annotations

import pandas as pd
from scoring.scorer import select_top_n


def _make_scores_df(n: int = 30) -> pd.DataFrame:
    """Create a minimal scores DataFrame with n tickers."""
    rows = []
    for i in range(n):
        rows.append({
            "ticker": f"T{i:03d}",
            "sector": "Technology",
            "final_score": 10.0 - (i * 0.1),
            "rank": i + 1,
            "short_filtered": False,
            "fetch_stale": False,
            "earnings_quality_score": 5.0,
            "momentum_score": 5.0,
            "value_score": 5.0,
            "profitability_score": 5.0,
            "growth_score": 5.0,
            "balance_sheet_score": 5.0,
            "insider_score": 5.0,
        })
    return pd.DataFrame(rows)


def _make_all_data(n: int = 30) -> dict:
    """Create minimal all_data for n tickers."""
    return {
        f"T{i:03d}": {
            "info": {"longName": f"Test Corp {i}", "sector": "Technology"},
            "income_stmt": pd.DataFrame(),
            "cash_flow": pd.DataFrame(),
            "balance_sheet": pd.DataFrame(),
            "eps_revisions": pd.DataFrame(),
            "eps_trend": pd.DataFrame(),
            "earnings_history": pd.DataFrame(),
        }
        for i in range(n)
    }


def test_select_top_n_returns_5():
    scores_df = _make_scores_df()
    all_data = _make_all_data()
    weights = {"earnings_quality": 0.25, "momentum": 0.20, "value": 0.20,
               "profitability": 0.15, "growth": 0.10, "balance_sheet": 0.05,
               "insider": 0.05}
    result = select_top_n(
        scores_df, all_data, {}, pd.DataFrame(), weights, "normal", n=5
    )
    assert len(result) == 5
    assert result[0]["ticker"] == "T000"
    assert result[4]["ticker"] == "T004"


def test_select_top_n_returns_25():
    scores_df = _make_scores_df()
    all_data = _make_all_data()
    weights = {"earnings_quality": 0.25, "momentum": 0.20, "value": 0.20,
               "profitability": 0.15, "growth": 0.10, "balance_sheet": 0.05,
               "insider": 0.05}
    result = select_top_n(
        scores_df, all_data, {}, pd.DataFrame(), weights, "normal", n=25
    )
    assert len(result) == 25
    assert result[0]["ticker"] == "T000"
    assert result[24]["ticker"] == "T024"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_scorer_top_n.py -v`
Expected: FAIL — `select_top_n` does not exist yet

- [ ] **Step 3: Rename select_top5 to select_top_n in scorer.py**

In `scoring/scorer.py`, replace the `select_top5` function (lines 160-219) with:

```python
def select_top_n(
    scores_df: pd.DataFrame,
    all_data: dict[str, dict[str, Any]],
    sector_data_by_sector: dict[str, dict[str, list[float]]],
    prices: pd.DataFrame,
    weights: dict[str, float],
    regime: str,
    n: int = 5,
) -> list[dict[str, Any]]:
    """Return the top n scored tickers with full detail for memo generation.

    Each returned dict contains everything memo.py needs to write an analyst note.

    Args:
        scores_df:           Output of score_all_tickers().
        all_data:            Full fundamentals dict (ticker -> data).
        sector_data_by_sector: Sector universe distributions (built in Pass 1).
        prices:              Bulk price DataFrame.
        weights:             Active cluster weights.
        regime:              Macro regime label from macro.py.
        n:                   Number of top tickers to return (default 5).

    Returns:
        List of up to n dicts, one per top-ranked ticker, sorted rank 1 -> n.
    """
    top_df = (
        scores_df[scores_df["short_filtered"] == False]
        .dropna(subset=["final_score"])
        .nsmallest(n, "rank")
    )

    results: list[dict[str, Any]] = []

    for _, row in top_df.iterrows():
        ticker = row["ticker"]
        sector = row["sector"]
        data   = all_data.get(ticker, {})
        info   = data.get("info", {})

        cluster_scores = {
            cluster: row.get(col)
            for cluster, col in _CLUSTER_TO_COL.items()
        }

        results.append({
            "ticker":         ticker,
            "company_name":   info.get("longName", ticker),
            "sector":         sector,
            "final_score":    round(float(row["final_score"]), 2),
            "rank":           int(row["rank"]),
            "cluster_scores": {k: round(v, 2) if v is not None else None
                               for k, v in cluster_scores.items()},
            "cluster_weights": weights,
            "macro_regime":   regime,
            "raw_metrics":    _extract_raw_metrics(
                                  {**data,
                                   "prices": _get_price_series(ticker, prices),
                                   "surprise_history": _load_surprise_history(ticker)}
                              ),
        })

    return results
```

- [ ] **Step 4: Update the import in run_weekly.py**

In `run_weekly.py` line 45, change:
```python
from scoring.scorer import build_sector_data, score_all_tickers, select_top5
```
to:
```python
from scoring.scorer import build_sector_data, score_all_tickers, select_top_n
```

In `run_weekly.py` line 150, change:
```python
    top5 = select_top5(scores_df, all_data, sector_data, prices, weights, regime)
```
to:
```python
    top5 = select_top_n(scores_df, all_data, sector_data, prices, weights, regime, n=5)
```

- [ ] **Step 4b: Update test_run.py**

In `test_run.py` line 31, change:
```python
from scoring.scorer import build_sector_data, score_all_tickers, select_top5
```
to:
```python
from scoring.scorer import build_sector_data, score_all_tickers, select_top_n
```

In `test_run.py` line 147, change:
```python
    top5 = select_top5(scores_df, all_data, sector_data, prices, weights, regime)
```
to:
```python
    top5 = select_top_n(scores_df, all_data, sector_data, prices, weights, regime, n=5)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_scorer_top_n.py -v`
Expected: PASS — both tests green

- [ ] **Step 6: Run existing tests to check no regressions**

Run: `python -m pytest tests/ -v`
Expected: All existing tests still pass

- [ ] **Step 7: Commit**

```bash
git add scoring/scorer.py run_weekly.py test_run.py tests/test_scorer_top_n.py
git commit -m "refactor: rename select_top5 to select_top_n with configurable n parameter"
```

---

## Chunk 2: News and SEC Filing Fetchers

### Task 5: Implement fetch_news

**Files:**
- Create: `scoring/qualitative.py`
- Create: `tests/test_qualitative.py`

- [ ] **Step 1: Write the failing test for fetch_news**

Create `tests/test_qualitative.py`:

```python
from __future__ import annotations

from unittest.mock import patch, MagicMock
from scoring.qualitative import fetch_news


def test_fetch_news_returns_headlines():
    """fetch_news should return a list of dicts with title, body, date keys."""
    mock_results = [
        {"title": "AAPL hits new high", "body": "Apple stock surged...", "date": "2026-03-10"},
        {"title": "iPhone sales strong", "body": "Quarterly results...", "date": "2026-03-09"},
    ]
    with patch("scoring.qualitative.DDGS") as MockDDGS:
        instance = MockDDGS.return_value.__enter__ = MagicMock(return_value=MockDDGS.return_value)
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_qualitative.py::test_fetch_news_returns_headlines -v`
Expected: FAIL — module `scoring.qualitative` does not exist

- [ ] **Step 3: Implement fetch_news in scoring/qualitative.py**

Create `scoring/qualitative.py`:

```python
from __future__ import annotations

# scoring/qualitative.py — qualitative modifier layer.
#
# Fetches external data (news, SEC filings) for shortlisted stocks,
# runs a Claude rubric analysis, and returns score modifiers.
#
# Public function:
#   apply_qualitative_modifiers(top_n_stocks, all_data) -> list[dict]

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from anthropic import Anthropic
from duckduckgo_search import DDGS

from config import (
    CLAUDE_MODEL,
    CLAUDE_MONTHLY_BUDGET_USD,
    CONFIDENCE_SCALING,
    EDGAR_USER_AGENT,
    NEWS_LOOKBACK_DAYS,
    QUALITATIVE_MAX_CONCURRENT_CLAUDE,
    QUALITATIVE_MAX_TOKENS,
    QUALIFIER_MODIFIER_MAX,
    QUALIFIER_MODIFIER_MIN,
    SCORE_MAX,
    SCORE_MIN,
    SEC_8K_LOOKBACK_DAYS,
    SEC_10K10Q_LOOKBACK_DAYS,
)
from output.memo import _estimate_cost, _load_usage, _monthly_spend, _record_usage, _save_usage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# News fetching
# ---------------------------------------------------------------------------

def fetch_news(ticker: str, company_name: str) -> list[dict[str, str]]:
    """Fetch recent news headlines for a stock via DuckDuckGo.

    Args:
        ticker:       Stock ticker symbol.
        company_name: Full company name for better search results.

    Returns:
        List of dicts with keys: title, body, date. Empty list on failure.
    """
    query = f'"{company_name}" stock'
    try:
        ddgs = DDGS()
        results = ddgs.news(query, max_results=8, timelimit="w")
        return [
            {
                "title": r.get("title", ""),
                "body": r.get("body", ""),
                "date": r.get("date", ""),
            }
            for r in results
        ]
    except Exception as exc:
        logger.warning("News fetch failed for %s: %s", ticker, exc)
        return []
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_qualitative.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scoring/qualitative.py tests/test_qualitative.py
git commit -m "feat: add fetch_news function for qualitative news search"
```

---

### Task 6: Implement fetch_sec_filings

**Files:**
- Modify: `scoring/qualitative.py`
- Modify: `tests/test_qualitative.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_qualitative.py`:

```python
from unittest.mock import patch, MagicMock
from scoring.qualitative import fetch_sec_filings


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

    assert len(result) == 1
    assert result[0]["form_type"] == "8-K"


def test_fetch_sec_filings_returns_empty_on_error():
    """fetch_sec_filings should return empty list on network error."""
    with patch("scoring.qualitative.requests.get", side_effect=Exception("Timeout")):
        result = fetch_sec_filings("AAPL")

    assert result == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_qualitative.py::test_fetch_sec_filings_returns_filings -v`
Expected: FAIL — `fetch_sec_filings` not yet defined

- [ ] **Step 3: Implement fetch_sec_filings**

Add to `scoring/qualitative.py` after the `fetch_news` function:

```python
# ---------------------------------------------------------------------------
# SEC filing fetching
# ---------------------------------------------------------------------------

def fetch_sec_filings(ticker: str) -> list[dict[str, str]]:
    """Fetch recent SEC filings for a stock via EDGAR EFTS API.

    Fetches 8-K filings from the last 30 days and 10-K/10-Q filings
    from the last 14 days.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        List of dicts with keys: form_type, file_date, description.
        Empty list on failure.
    """
    filings: list[dict[str, str]] = []
    today = datetime.now(timezone.utc).date()

    # 8-K filings — last 30 days
    filings.extend(
        _query_edgar(ticker, forms="8-K",
                     start_date=today - timedelta(days=SEC_8K_LOOKBACK_DAYS),
                     end_date=today)
    )

    # 10-K / 10-Q filings — last 14 days only
    filings.extend(
        _query_edgar(ticker, forms="10-K,10-Q",
                     start_date=today - timedelta(days=SEC_10K10Q_LOOKBACK_DAYS),
                     end_date=today)
    )

    return filings


def _query_edgar(
    ticker: str,
    forms: str,
    start_date: Any,
    end_date: Any,
) -> list[dict[str, str]]:
    """Query the EDGAR EFTS search API for filings.

    Args:
        ticker:     Stock ticker to search.
        forms:      Comma-separated form types (e.g. "8-K" or "10-K,10-Q").
        start_date: Start of date range.
        end_date:   End of date range.

    Returns:
        List of filing summary dicts.
    """
    url = "https://efts.sec.gov/LATEST/search-index"
    params = {
        "q": ticker,
        "forms": forms,
        "dateRange": "custom",
        "startdt": str(start_date),
        "enddt": str(end_date),
    }
    headers = {"User-Agent": EDGAR_USER_AGENT}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        hits = data.get("hits", {}).get("hits", [])
        return [
            {
                "form_type": hit.get("_source", {}).get("form_type", ""),
                "file_date": hit.get("_source", {}).get("file_date", ""),
                "description": hit.get("_source", {}).get("file_description", ""),
            }
            for hit in hits
        ]
    except Exception as exc:
        logger.warning("EDGAR fetch failed for %s (%s): %s", ticker, forms, exc)
        return []
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_qualitative.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scoring/qualitative.py tests/test_qualitative.py
git commit -m "feat: add fetch_sec_filings function for EDGAR API integration"
```

---

## Chunk 3: Claude Rubric Analysis

### Task 7: Implement run_qualitative_analysis (Claude rubric call)

**Files:**
- Modify: `scoring/qualitative.py`
- Modify: `tests/test_qualitative.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_qualitative.py`:

```python
from scoring.qualitative import run_qualitative_analysis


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
        result = run_qualitative_analysis(
            stock_data={"ticker": "AAPL", "company_name": "Apple Inc.",
                        "sector": "Technology", "final_score": 8.5,
                        "cluster_scores": {}, "macro_regime": "normal"},
            news=[], filings=[], analyst_data={},
        )

    assert result["modifier"] == 0.0
    assert result["scaled_modifier"] == 0.0
    assert result["confidence"] == "low"
```

Note: add `import json` at the top of the test file if not already present.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_qualitative.py::test_run_qualitative_analysis_parses_response -v`
Expected: FAIL — `run_qualitative_analysis` not yet defined

- [ ] **Step 3: Implement run_qualitative_analysis**

Add to `scoring/qualitative.py`:

```python
# ---------------------------------------------------------------------------
# Claude rubric analysis
# ---------------------------------------------------------------------------

def run_qualitative_analysis(
    stock_data: dict[str, Any],
    news: list[dict[str, str]],
    filings: list[dict[str, str]],
    analyst_data: dict[str, Any],
) -> dict[str, Any]:
    """Run the Claude rubric analysis for one stock.

    Sends a structured prompt with news, filings, and analyst data.
    Claude scores 5 criteria and returns a JSON modifier.

    Args:
        stock_data:   Dict with ticker, company_name, sector, final_score,
                      cluster_scores, macro_regime.
        news:         List of news headline dicts from fetch_news().
        filings:      List of filing dicts from fetch_sec_filings().
        analyst_data: Dict with eps_revisions and eps_trend data.

    Returns:
        Dict with keys: modifier, confidence, scaled_modifier, rationale,
        criteria (per-criterion scores), cost_usd, input_tokens, output_tokens.
    """
    # Budget check — shares tracking with memo.py
    usage = _load_usage()
    current_spend = _monthly_spend(usage)
    if current_spend >= CLAUDE_MONTHLY_BUDGET_USD:
        logger.warning("Budget cap reached ($%.2f). Skipping qualitative for %s.",
                        current_spend, stock_data.get("ticker", "?"))
        return _empty_qualitative_result()

    prompt = _build_rubric_prompt(stock_data, news, filings, analyst_data)
    client = Anthropic()

    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=QUALITATIVE_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.content[0].text
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        cost = _estimate_cost(input_tokens, output_tokens)

        # Record usage in shared tracker
        _record_usage(usage, input_tokens, output_tokens, cost)
        _save_usage(usage)

        parsed = _parse_rubric_response(raw_text)

        return {
            "modifier": parsed["modifier"],
            "confidence": parsed["confidence"],
            "scaled_modifier": parsed["scaled_modifier"],
            "rationale": parsed["rationale"],
            "criteria": parsed["criteria"],
            "cost_usd": cost,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    except Exception as exc:
        logger.error(
            "Qualitative analysis failed for %s: %s",
            stock_data.get("ticker", "?"), exc,
        )
        return _empty_qualitative_result()


def _build_rubric_prompt(
    stock_data: dict[str, Any],
    news: list[dict[str, str]],
    filings: list[dict[str, str]],
    analyst_data: dict[str, Any],
) -> str:
    """Build the qualitative rubric prompt for one stock.

    Args:
        stock_data:   Stock data dict.
        news:         News headlines.
        filings:      SEC filing summaries.
        analyst_data: Analyst revision data.

    Returns:
        Prompt string.
    """
    ticker = stock_data.get("ticker", "")
    company = stock_data.get("company_name", ticker)
    sector = stock_data.get("sector", "Unknown")
    score = stock_data.get("final_score", 0)
    clusters = stock_data.get("cluster_scores", {})
    regime = stock_data.get("macro_regime", "normal")

    # Format news
    if news:
        news_block = "\n".join(
            f"  - [{n.get('date', '')}] {n.get('title', '')} — {n.get('body', '')[:200]}"
            for n in news[:8]
        )
    else:
        news_block = "  (no recent news found)"

    # Format filings
    if filings:
        filings_block = "\n".join(
            f"  - [{f.get('file_date', '')}] {f.get('form_type', '')}: {f.get('description', '')}"
            for f in filings
        )
    else:
        filings_block = "  (no recent filings)"

    # Format clusters
    cluster_block = "\n".join(
        f"  {k}: {v:.2f}" if v is not None else f"  {k}: N/A"
        for k, v in clusters.items()
    )

    # Format analyst data
    eps_rev = analyst_data.get("eps_revisions", {})
    eps_trend = analyst_data.get("eps_trend", {})
    analyst_block = f"  EPS revisions: {json.dumps(eps_rev, default=str)[:300]}\n"
    analyst_block += f"  EPS trend: {json.dumps(eps_trend, default=str)[:300]}"

    return f"""You are a qualitative equity research analyst. Your job is to evaluate signals
that a quantitative scoring model cannot capture.

STOCK: {company} ({ticker})
SECTOR: {sector}
QUANT SCORE: {score:.2f} / 10.0
MACRO REGIME: {regime}

CLUSTER SCORES:
{cluster_block}

RECENT NEWS (last 7 days):
{news_block}

RECENT SEC FILINGS:
{filings_block}

ANALYST DATA:
{analyst_block}

SCORING RUBRIC
--------------
Score each criterion from -0.20 to +0.20. Default to 0.0 unless there is a clear, citable signal.

1. MATERIAL CATALYST: Contract wins, product launches, regulatory approvals, M&A not yet priced
   in, strategic new hires (CEO/CFO/CTO). Score negative for loss of key contracts/customers.
2. RISK FLAG: Litigation, regulatory action, governance issues, data breaches, sudden
   C-suite/board departures. Score 0.0 if no flags.
3. NARRATIVE SHIFT: Is the story around this company changing? New bull/bear thesis emerging
   in news or filings.
4. NEWS SENTIMENT: Overall positive/negative tone across headlines. Also flag abnormal news
   volume (sudden spike in article count = heightened attention, regardless of sentiment).
5. QUANT CONTRADICTION CHECK: Does qualitative evidence contradict the quant score? Strong
   quant scores but bad news = red flag. Weak quant scores but strong catalysts = potential upside.

DO NOT score on anything the quant model already captures: earnings beats/misses, EPS revision
trends, valuation multiples, price momentum. Those are already in the quant score.

Be conservative. When in doubt, score 0.0.

Also provide an overall confidence level: "low", "medium", or "high".
Low = vague or conflicting signals. Medium = some clear signals. High = strong, unambiguous signals.

Respond with ONLY valid JSON in this exact format:
{{
  "catalyst": {{"score": 0.0, "justification": "..."}},
  "risk": {{"score": 0.0, "justification": "..."}},
  "narrative": {{"score": 0.0, "justification": "..."}},
  "sentiment": {{"score": 0.0, "justification": "..."}},
  "contradiction": {{"score": 0.0, "justification": "..."}},
  "modifier": 0.0,
  "confidence": "low",
  "rationale": "2-3 sentence summary."
}}"""


def _parse_rubric_response(raw_text: str) -> dict[str, Any]:
    """Parse Claude's rubric response JSON.

    Args:
        raw_text: Raw text from Claude response.

    Returns:
        Parsed dict with modifier, confidence, scaled_modifier, rationale, criteria.
    """
    try:
        # Try to extract JSON from the response (Claude sometimes wraps in markdown)
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1]) if len(lines) > 2 else text

        data = json.loads(text)

        modifier = float(data.get("modifier", 0.0))
        modifier = max(QUALIFIER_MODIFIER_MIN, min(QUALIFIER_MODIFIER_MAX, modifier))

        confidence = data.get("confidence", "low")
        if confidence not in CONFIDENCE_SCALING:
            confidence = "low"

        scaled_modifier = modifier * CONFIDENCE_SCALING[confidence]

        criteria = {}
        for key in ["catalyst", "risk", "narrative", "sentiment", "contradiction"]:
            entry = data.get(key, {})
            criteria[key] = {
                "score": max(-0.20, min(0.20, float(entry.get("score", 0.0)))),
                "justification": str(entry.get("justification", "")),
            }

        return {
            "modifier": modifier,
            "confidence": confidence,
            "scaled_modifier": round(scaled_modifier, 4),
            "rationale": str(data.get("rationale", "")),
            "criteria": criteria,
        }

    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.error("Failed to parse qualitative rubric response: %s", exc)
        logger.debug("Raw response: %s", raw_text[:500])
        return {
            "modifier": 0.0,
            "confidence": "low",
            "scaled_modifier": 0.0,
            "rationale": "",
            "criteria": {},
        }


def _empty_qualitative_result() -> dict[str, Any]:
    """Return a zero-modifier result for when analysis fails.

    Returns:
        Default qualitative result dict.
    """
    return {
        "modifier": 0.0,
        "confidence": "low",
        "scaled_modifier": 0.0,
        "rationale": "",
        "criteria": {},
        "cost_usd": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
    }


```

Note: `_estimate_cost`, `_load_usage`, `_monthly_spend`, `_record_usage`, and `_save_usage` are imported from `output.memo` — no duplication.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_qualitative.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scoring/qualitative.py tests/test_qualitative.py
git commit -m "feat: add Claude rubric analysis with 5-criteria qualitative scoring"
```

---

## Chunk 4: Orchestrator and Pipeline Integration

### Task 8: Implement apply_qualitative_modifiers (orchestrator)

**Files:**
- Modify: `scoring/qualitative.py`
- Modify: `tests/test_qualitative.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_qualitative.py`:

```python
from scoring.qualitative import apply_qualitative_modifiers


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_qualitative.py::test_apply_qualitative_modifiers_adjusts_scores -v`
Expected: FAIL — `apply_qualitative_modifiers` not defined

- [ ] **Step 3: Implement apply_qualitative_modifiers**

Add to `scoring/qualitative.py`:

```python
# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def apply_qualitative_modifiers(
    top_n_stocks: list[dict[str, Any]],
    all_data: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run qualitative analysis on shortlisted stocks and adjust scores.

    For each stock:
      1. Fetch news and SEC filings in parallel
      2. Run Claude rubric analysis
      3. Apply scaled modifier to final_score

    Args:
        top_n_stocks: List of stock dicts from select_top_n().
        all_data:     Full fundamentals dict for analyst data lookup.

    Returns:
        Same list of stock dicts, each augmented with:
            adjusted_score, qual_modifier, qual_confidence, qual_rationale.
        Sorted by adjusted_score descending.
    """
    logger.info("Starting qualitative analysis for %d stocks.", len(top_n_stocks))

    # Phase 1: Fetch news and filings for all stocks in parallel
    fetched_data: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {}
        for stock in top_n_stocks:
            ticker = stock["ticker"]
            company = stock["company_name"]
            futures[executor.submit(_fetch_external_data, ticker, company)] = ticker

        for future in as_completed(futures):
            ticker = futures[future]
            try:
                fetched_data[ticker] = future.result()
            except Exception as exc:
                logger.error("External data fetch failed for %s: %s", ticker, exc)
                fetched_data[ticker] = {"news": [], "filings": []}

    # Phase 2: Run Claude analysis in batches
    results: list[dict[str, Any]] = []
    batch_size = QUALITATIVE_MAX_CONCURRENT_CLAUDE

    for i in range(0, len(top_n_stocks), batch_size):
        batch = top_n_stocks[i:i + batch_size]
        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            futures = {}
            for stock in batch:
                ticker = stock["ticker"]
                ext = fetched_data.get(ticker, {"news": [], "filings": []})
                ticker_data = all_data.get(ticker, {})
                analyst_data = {
                    "eps_revisions": _df_to_dict(ticker_data.get("eps_revisions", pd.DataFrame())),
                    "eps_trend": _df_to_dict(ticker_data.get("eps_trend", pd.DataFrame())),
                }
                futures[executor.submit(
                    run_qualitative_analysis, stock, ext["news"], ext["filings"], analyst_data
                )] = stock

            for future in as_completed(futures):
                stock = futures[future]
                try:
                    qual = future.result()
                except Exception as exc:
                    logger.error("Qualitative analysis failed for %s: %s",
                                 stock["ticker"], exc)
                    qual = _empty_qualitative_result()

                adjusted = stock["final_score"] + qual["scaled_modifier"]
                adjusted = max(SCORE_MIN, min(SCORE_MAX, round(adjusted, 4)))

                augmented = {**stock}
                augmented["adjusted_score"] = adjusted
                augmented["qual_modifier"] = qual["scaled_modifier"]
                augmented["qual_confidence"] = qual["confidence"]
                augmented["qual_rationale"] = qual["rationale"]
                results.append(augmented)

    # Sort by adjusted score descending (best first)
    results.sort(key=lambda s: s["adjusted_score"], reverse=True)

    total_cost = sum(
        fetched_data.get(s["ticker"], {}).get("cost", 0) for s in results
    )
    logger.info(
        "Qualitative analysis complete. Score adjustments range: [%.3f, %.3f].",
        min(s["qual_modifier"] for s in results) if results else 0,
        max(s["qual_modifier"] for s in results) if results else 0,
    )

    return results


def _fetch_external_data(ticker: str, company_name: str) -> dict[str, Any]:
    """Fetch news and SEC filings for one stock.

    Args:
        ticker:       Stock ticker.
        company_name: Company name.

    Returns:
        Dict with keys: news, filings.
    """
    news = fetch_news(ticker, company_name)
    filings = fetch_sec_filings(ticker)
    return {"news": news, "filings": filings}


def _df_to_dict(df: Any) -> dict:
    """Safely convert a DataFrame to a dict for JSON serialization.

    Args:
        df: A pandas DataFrame or other value.

    Returns:
        Dict representation, or empty dict on failure.
    """
    try:
        if hasattr(df, "to_dict"):
            return df.to_dict()
        return {}
    except Exception:
        return {}
```

Note: add `import pandas as pd` at the top of the file if not already there.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_qualitative.py -v`
Expected: All 8 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scoring/qualitative.py tests/test_qualitative.py
git commit -m "feat: add apply_qualitative_modifiers orchestrator with parallel fetching"
```

---

### Task 9: Integrate qualitative step into run_weekly.py

**Files:**
- Modify: `run_weekly.py:44-50,144-164`

- [ ] **Step 1: Add the import**

In `run_weekly.py`, after the existing scoring imports (around line 45), add:

```python
from scoring.qualitative import apply_qualitative_modifiers
```

Also add the config import:

```python
from config import (
    FETCH_FAILURE_ABORT_FRACTION,
    QUALITATIVE_SHORTLIST_SIZE,
    SCORES_PATH,
    STALENESS_DAYS,
    STORAGE_DIR,
    SURPRISE_HISTORY_DIR,
)
```

- [ ] **Step 2: Modify steps 7-8 in _run_pipeline**

Replace the existing Step 7 (lines ~144-164) with the following. The step numbers shift — what was Step 7 becomes Step 7a and 7b, Step 8 becomes Step 8:

```python
    # ------------------------------------------------------------------
    # Step 7a — Top 25 shortlist
    # ------------------------------------------------------------------
    logger.info("Step 7a: Selecting top %d shortlist.", QUALITATIVE_SHORTLIST_SIZE)
    eligible = [t for t in tickers if t in all_data]
    sector_data = build_sector_data(eligible, all_data, prices)
    top25 = select_top_n(
        scores_df, all_data, sector_data, prices, weights, regime,
        n=QUALITATIVE_SHORTLIST_SIZE,
    )
    logger.info("Shortlisted tickers: %s", [s["ticker"] for s in top25])

    # ------------------------------------------------------------------
    # Step 7b — Qualitative modifier
    # ------------------------------------------------------------------
    logger.info("Step 7b: Running qualitative analysis on shortlist.")
    try:
        adjusted_stocks = apply_qualitative_modifiers(top25, all_data)
    except Exception as exc:
        logger.error(
            "Qualitative step failed entirely: %s. Using pure quant ranking.", exc
        )
        adjusted_stocks = top25  # Fall back to quant-only

    # Select final top 5 from adjusted rankings
    top5 = adjusted_stocks[:5]
    logger.info("Final top 5 tickers: %s", [s["ticker"] for s in top5])

    # ------------------------------------------------------------------
    # Step 8 — Analyst memos
    # ------------------------------------------------------------------
    logger.info("Step 8: Generating analyst memos via Claude API.")
    memos = generate_memos(top5)
```

- [ ] **Step 3: Verify syntax is correct**

Run: `python -c "import run_weekly; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add run_weekly.py
git commit -m "feat: integrate qualitative modifier step into weekly pipeline"
```

---

### Task 10: Update memo.py to include qualitative rationale

**Files:**
- Modify: `output/memo.py:151-223`

- [ ] **Step 1: Add qualitative section to _build_prompt**

In `output/memo.py`, in the `_build_prompt` function, after the `metrics_block` construction (around line 186) and before the prompt string, add:

```python
    # Format qualitative rationale if present.
    qual_rationale = stock.get("qual_rationale", "")
    qual_modifier = stock.get("qual_modifier", 0.0)
    qual_block = ""
    if qual_rationale:
        qual_block = f"""

QUALITATIVE SIGNALS (from news, SEC filings, analyst data)
-----------------------------------------------------------
Modifier applied: {qual_modifier:+.3f}
Analysis: {qual_rationale}"""
```

Then in the prompt string, insert `{qual_block}` after the `KEY RAW METRICS` section:

```python
    prompt = f"""You are a quantitative equity analyst writing a weekly research note.

STOCK DATA
----------
Company:      {company} ({ticker})
Sector:       {sector}
Model rank:   #{rank} of S&P 500
Final score:  {final_score:.2f} / 10.0
Macro regime: {regime}

CLUSTER SCORES (equal-weighted within each cluster)
----------------------------------------------------
{cluster_block}

KEY RAW METRICS (pre-ranking values)
-------------------------------------
{metrics_block}
{qual_block}

INSTRUCTIONS
------------
Write a memo of exactly {MEMO_MAX_PARAGRAPHS} paragraphs. No bullet points. No headers.

Paragraph 1: What the model sees — which clusters are driving the score and why.
Paragraph 2: Why this stock is interesting right now, grounded in the data above.
             If qualitative signals are present, weave them into the narrative.
Paragraph 3: Risks and flags — any contradictions between clusters (e.g. strong momentum
             but weak accruals), anything the regime context changes, or data gaps to watch.
             Include any qualitative red flags if present.

Tone: concise, direct, like a sell-side analyst note. Do NOT be uniformly bullish just
because the score is high. Flag contradictions between clusters. If a cluster score is
N/A (excluded), say why briefly.

Do not reference the scoring model by name or explain how it works.
Do not add a date, salutation, or sign-off.
Maximum length: {MEMO_MAX_PARAGRAPHS} paragraphs."""
```

- [ ] **Step 2: Verify memo.py imports correctly**

Run: `python -c "from output.memo import generate_memos; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add output/memo.py
git commit -m "feat: include qualitative rationale in analyst memo prompts"
```

---

### Task 11: Update _append_scores for qualitative columns

**Files:**
- Modify: `run_weekly.py` (in `_append_scores` function)

- [ ] **Step 1: Modify _append_scores to include qualitative data**

The `_append_scores` function in `run_weekly.py` (line ~263) currently takes `scores_df` which is the raw quant output. We need to merge in qualitative data for the top stocks.

After the Step 7b section and before Step 8, add this code to inject qualitative columns back into scores_df:

```python
    # Merge qualitative data back into scores_df for persistence
    qual_updates = {
        s["ticker"]: {
            "qual_modifier": s.get("qual_modifier", 0.0),
            "qual_confidence": s.get("qual_confidence", ""),
            "qual_rationale": s.get("qual_rationale", ""),
            "adjusted_score": s.get("adjusted_score", s.get("final_score")),
        }
        for s in adjusted_stocks
    }
    for col in ["qual_modifier", "qual_confidence", "qual_rationale", "adjusted_score"]:
        scores_df[col] = scores_df["ticker"].map(
            lambda t, c=col: qual_updates.get(t, {}).get(c)
        )
```

- [ ] **Step 2: Verify run_weekly.py parses correctly**

Run: `python -c "import run_weekly; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add run_weekly.py
git commit -m "feat: persist qualitative modifier data in scores.parquet"
```

---

### Task 12: End-to-end smoke test

**Files:**
- Modify: `tests/test_qualitative.py`

- [ ] **Step 1: Run all tests**

Run: `python -m pytest tests/ -v`
Expected: All tests pass

- [ ] **Step 2: Run a quick import check of the full pipeline**

Run: `python -c "from run_weekly import main; print('Pipeline imports OK')"`
Expected: `Pipeline imports OK`

- [ ] **Step 3: Final commit and summary**

```bash
git add -A
git commit -m "feat: complete qualitative modifier layer integration"
```

---

## Summary

| Task | Description | Files |
|------|-------------|-------|
| 1 | Config constants + budget increase | config.py |
| 2 | Add duckduckgo-search dependency | requirements.txt |
| 3 | Add EDGAR_USER_AGENT to .env | .env, .env.example |
| 4 | Refactor select_top5 → select_top_n | scoring/scorer.py, run_weekly.py |
| 5 | Implement fetch_news | scoring/qualitative.py |
| 6 | Implement fetch_sec_filings | scoring/qualitative.py |
| 7 | Implement run_qualitative_analysis | scoring/qualitative.py |
| 8 | Implement apply_qualitative_modifiers | scoring/qualitative.py |
| 9 | Integrate into run_weekly.py | run_weekly.py |
| 10 | Update memo prompt with qual rationale | output/memo.py |
| 11 | Persist qualitative data in scores | run_weekly.py |
| 12 | End-to-end smoke test | tests/ |
