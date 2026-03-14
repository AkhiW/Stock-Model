# Qualitative Modifier Layer — Design Spec

## Overview

A qualitative analysis layer that runs after quantitative scoring, using Claude to evaluate external signals the quant model can't capture. It fetches recent news, SEC filings, and analyst context for the top 25 stocks by quant score, applies a structured rubric, and produces a bounded score modifier (-1.0 to +1.0) that adjusts the final ranking before the top 5 are selected.

---

## Pipeline Placement

```
1-8.  Existing pipeline (fetch, score all indicators, aggregate clusters, apply macro weights)
9.    Rank all stocks by quant score, select top 25 shortlist
10.   Qualitative modifier: fetch external data, run Claude rubric, adjust scores
11.   Re-rank the 25 by adjusted score, select final top 5
12.   Generate memos (include qualitative rationale)
13.   Email, save scores
```

---

## Data Sources (per stock, fetched in parallel)

### 1. Recent News — Web Search via `duckduckgo-search`
- Library: `duckduckgo-search` (Python, no API key required, add to `requirements.txt`)
- Query: `"{company name}" stock` over last 7 days using `DDGS().news()`
- Take top 5-8 headlines with snippets
- No full article scraping — headlines and summaries only

### 2. SEC Filings — EDGAR EFTS API
- Endpoint: `https://efts.sec.gov/LATEST/search-index?q={ticker}&forms=8-K&dateRange=custom&startdt={30_days_ago}&enddt={today}`
- For 10-K/10-Q: `&forms=10-K,10-Q` with `startdt={14_days_ago}`
- Auth: `User-Agent` header set to `"StockScorer user@example.com"` (no API key required)
- Ticker-based search via the `q` parameter — no CIK lookup needed
- Response is JSON; parse `hits` array for filing descriptions
- Extract filing description/summary, not full document
- Pull most recent 8-K (material events) from last 30 days, if any
- 10-K/10-Q only if filed in last 14 days (otherwise data is already in quant scores)

### 3. Analyst Consensus Shifts — Reused from Pipeline
- `eps_revisions` and `eps_trend` data already fetched in the quant pipeline
- Pass raw revision direction and magnitude as context to Claude prompt
- No additional fetching required

All three sources are fetched concurrently per stock using `concurrent.futures.ThreadPoolExecutor`. Stocks are processed in batches of 5 to respect Claude API rate limits (max 5 concurrent Claude calls). News and EDGAR fetches can run fully parallel across all 25 stocks since they have no rate limit concerns.

---

## Claude Rubric

One Claude call per stock. Model: `claude-sonnet-4-20250514`

### Input
- Company name, ticker, sector
- Current quant score and cluster-by-cluster breakdown
- Fetched news headlines with snippets
- SEC filing summaries (if any)
- Analyst revision data (from existing pipeline)

### Scoring Rubric

Claude scores each criterion on -0.20 to +0.20. They sum to the final modifier (-1.0 to +1.0 range).

| Criteria | What it catches | Range |
|---|---|---|
| **Material catalyst** | Contract wins, product launches, regulatory approvals, M&A not yet priced in, strategic new hires (CEO/CFO/CTO) | -0.20 to +0.20 |
| **Risk flag** | Litigation, regulatory action, governance issues, data breaches, sudden C-suite/board departures | -0.20 to +0.20 |
| **Narrative shift** | Is the story around this company changing? New bull/bear thesis emerging in news | -0.20 to +0.20 |
| **News sentiment** | Overall positive/negative tone across headlines. Also flag abnormal news volume (sudden spike in article count = heightened attention, regardless of sentiment) | -0.20 to +0.20 |
| **Quant contradiction check** | Does qualitative evidence contradict the quant score? Strong scores but bad news = red flag | -0.20 to +0.20 |

Each criterion requires:
- A sub-score (-0.20 to +0.20)
- A one-sentence justification citing the specific event or signal

### Output Format

Structured JSON response:
```json
{
  "catalyst": {"score": 0.25, "justification": "..."},
  "risk": {"score": 0.0, "justification": "..."},
  "narrative": {"score": -0.1, "justification": "..."},
  "contradiction": {"score": 0.0, "justification": "..."},
  "modifier": 0.15,
  "confidence": "medium",
  "rationale": "2-3 sentence summary for use in the memo"
}
```

### Confidence Scaling

The raw modifier is scaled by confidence level:
- **high** — modifier * 1.0
- **medium** — modifier * 0.5
- **low** — modifier * 0.25

This prevents low-conviction signals from materially affecting rankings.

### Score Adjustment Mechanics

- `adjusted_score = quant_score + scaled_modifier`
- Simple addition on the 1-10 scale (modifier is -1.0 to +1.0 after confidence scaling, so max ~10% swing)
- Clamped to [1.0, 10.0] after adjustment
- The top 25 are re-ranked by adjusted_score; final top 5 selected from this re-ranking

### Prompt Guardrails

- Default to 0.0 unless there is a clear, citable signal
- Negative modifiers (penalizing) are equally valid as positive
- Do not score on anything the quant model already captures: earnings beats/misses, revision trends, valuation metrics, price momentum
- Conservative bias — when in doubt, 0.0

---

## File Changes

### New File: `scoring/qualitative.py`

Responsibilities:
- `fetch_news(ticker, company_name)` — web search, return headlines + snippets
- `fetch_sec_filings(ticker)` — EDGAR API call, return recent filing summaries
- `run_qualitative_analysis(stock_data, news, filings, analyst_data)` — Claude rubric call, return modifier + rationale
- `apply_qualitative_modifiers(top_25_stocks)` — orchestrator: parallel fetch, parallel Claude calls, return adjusted scores

### Modified: `scoring/scorer.py`

- Rename `select_top5()` to `select_top_n(n: int)` to support both top-25 shortlist and final top-5 selection
- Existing callers updated accordingly

### Modified: `run_weekly.py`

- After quant scoring, call `select_top_n(25)` for shortlist
- Pass shortlist to `apply_qualitative_modifiers()`
- Call `select_top_n(5)` on the adjusted results for final selection
- Pass qualitative rationale to memo generation step

### Modified: `output/memo.py`

- `generate_memos(top5)` — each stock dict gains a `qual_rationale` key
- `_build_prompt()` appends a "Qualitative Signals" section to the memo prompt using the rationale text
- No signature change; the rationale is embedded in the stock data dict

### Modified: `config.py`

New constants:
- `QUALITATIVE_SHORTLIST_SIZE = 25`
- `MODIFIER_BOUNDS = (-1.0, 1.0)`
- `CONFIDENCE_SCALING = {"high": 1.0, "medium": 0.5, "low": 0.25}`
- `NEWS_LOOKBACK_DAYS = 7`
- `SEC_8K_LOOKBACK_DAYS = 30`
- `SEC_10K10Q_LOOKBACK_DAYS = 14`
- `EDGAR_USER_AGENT = "StockScorer user@example.com"` (read from .env)
- `QUALITATIVE_MAX_CONCURRENT_CLAUDE = 5`
- `CLAUDE_MONTHLY_BUDGET_USD` — increase from $5.00 to $10.00 to cover qualitative calls

### Modified: `.env`

Add:
```
EDGAR_USER_AGENT=StockScorer user@example.com
```

### Modified: `requirements.txt`

Add:
```
duckduckgo-search
```

### Modified: `storage/scores.parquet`

New columns appended to weekly score records:
- `qual_modifier` — final scaled modifier value
- `qual_confidence` — low / medium / high
- `qual_rationale` — summary text
- `adjusted_score` — quant score + qual modifier

---

## Error Handling

- **Single stock failure** (news fetch timeout, Claude call fails): stock keeps quant score unchanged (modifier = 0.0), log warning
- **Entire qualitative step failure** (API down, network issues): skip qualitative layer entirely, use pure quant ranking, log warning — do not block the pipeline
- **Malformed Claude response** (can't parse JSON): treat as modifier = 0.0, log the raw response for debugging

---

## Cost and Runtime Estimates

- **Claude API calls**: 25 calls per week (one per shortlisted stock), using Sonnet
- **Web searches**: 25 searches per week
- **EDGAR API**: 25 requests per week (lightweight, no rate limit concerns)
- **Expected additional runtime**: ~3-5 minutes on top of existing pipeline
- **Expected additional cost**: ~$0.10-0.30 per week depending on prompt/response sizes
