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

import pandas as pd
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
                augmented["qual_criteria"] = qual.get("criteria", {})
                results.append(augmented)

    # Sort by adjusted score descending (best first) and re-assign ranks
    results.sort(key=lambda s: s["adjusted_score"], reverse=True)
    for i, stock in enumerate(results, 1):
        stock["rank"] = i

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
