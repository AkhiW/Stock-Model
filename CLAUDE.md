# Stock Scoring System — Project Briefing

This file gives Claude Code full context on the project. Read it completely before writing any code.

---

## What this is

A weekly automated stock research system. Every Sunday it scans the full S&P 500, scores every stock using a multi-factor model, picks the top 5, writes analyst memos via the Claude API, and delivers them by email.

This is a personal system running on a MacBook (macOS, Python 3.9.6). Not commercial. Not deployed anywhere. Just needs to work reliably on Sunday mornings.

**Current status:** v1 is fully built and has completed a successful full 500-stock production run (March 13, 2026). All 20 build steps are done. The system scores 402 eligible tickers (after short interest filter), selects a top 5, generates Claude-powered memos, and emails results. First run produced 0 Buy Now signals (all top picks were extended — system working as designed).

---

## Scoring model — fully designed, do not redesign

The model is already specified. Do not suggest alternative factor frameworks, different cluster structures, or new indicators. The design is locked. Build what is described here.

### Cluster weights

| Cluster | Weight |
|---|---|
| Earnings quality | 25% |
| Momentum | 20% |
| Value | 20% |
| Profitability | 15% |
| Growth | 10% |
| Balance sheet | 5% |
| Insider | 5% |

### Indicators per cluster

**Earnings quality (25%)**
- #12 Revision breadth — % of analysts raising estimates, minimum 5 analyst coverage required
- #13 Revision magnitude — size of consensus estimate change over 4 weeks, capped above 20%
- #15 Accruals ratio — Sloan (1996): (net income - CFO) / avg total assets, lower is better
- #16 SUE score — standardized unexpected earnings: (actual EPS - estimated EPS) / historical std dev of surprises
- Dispersion modifier — not a standalone score, penalty modifier only: if estimate dispersion is rising AND revision direction is negative, cut cluster score up to 10%

**Momentum (20%)**
- #30 12-1 month momentum — cumulative return from 12 months ago to 1 month ago (skip last month), sector-relative

**Value (20%)**
- #5 FCF yield — (CFO - capex) / EV, normalized over 2-3 years
- #8 EV/EBITDA — compared to sector median, not absolute
- #22 Shareholder yield — (net buybacks + dividends) / market cap, use net buybacks not gross

**Profitability (15%)**
- #1 ROIC — with WACC spread sub-component where possible, trend matters as much as level
- #2 Gross margin trend — direction over 3+ quarters, sector-relative; operating leverage folded in as sub-component

**Growth (10%)**
- #17 Revenue acceleration — (current Q YoY growth) minus (prior Q YoY growth), minimum 2 quarters
- #18 Gross profit dollar growth — absolute gross profit dollars, not margin percentage

**Balance sheet (5%)**
- #20 Asset growth rate — YoY total asset growth, negative signal for high growth; flag M&A spikes using investing cash flows
- #21 Net share issuance — net shares outstanding change YoY, normalized; negative signal for dilution

**Insider (5%)**
- #24 Insider net purchases — open market purchases only by officers/directors, last 90 days; exclude option exercises, gifts, 10b5-1 plan sales

**Risk filter (not scored — pre-scoring screen)**
- #23 Short interest — exclude top quintile by shortPercentOfFloat before any scoring

### Scoring mechanics

- Each indicator scores 1-10 within its cluster
- Cluster score = equal-weighted average of its indicator scores
- Final score = weighted average of cluster scores using weights above
- All comparisons are sector-relative, never cross-sector
- Minimum 5 analysts required for earnings quality cluster; if below threshold, zero out that cluster and reweight remaining clusters proportionally

### Macro overlay (two rules, modifies cluster weights)

**Rule 1 — HY credit spread (FRED: BAMLH0A0HYM2)**
- Stress regime trigger: spread above 12-month rolling 80th percentile OR rising more than 100bps in 3 months
- In stress regime: Earnings quality weight goes to 32%, Balance sheet drops to 2.5%, Insider drops to 2.5%
- Normal regime: use base weights

**Rule 2 — ISM Manufacturing PMI (3-month trend, not level)**
- PMI rising 3 months + above 50: Growth goes to 12%, Profitability drops to 13%
- PMI falling 3 months: Earnings quality goes to 28%, Growth drops to 7%, Balance sheet drops to 3%
- Flat or mixed: use base weights

**Precedence**: If both rules trigger simultaneously, credit stress rule takes full precedence.

---

## Data sources — all free, no paid APIs

**Primary: yfinance (Python)**

This is the main data source for everything. No API key required.

Key attributes used per ticker:
- `ticker.income_stmt` — quarterly, used for revenue, gross profit, COGS, net income, EBIT
- `ticker.quarterly_income_stmt` — same but ensures quarterly granularity
- `ticker.balance_sheet` — for total assets, invested capital components, shares outstanding
- `ticker.cash_flow` — for CFO, capex, buybacks, dividends, share issuance
- `ticker.quarterly_cash_flow` — quarterly version
- `ticker.info` — for enterpriseValue, marketCap, beta, sector, industry, shortPercentOfFloat, shortRatio, forwardEps, trailingPE, targetMeanPrice, enterpriseToEbitda, totalDebt, totalCash, sharesOutstanding, bookValue, priceToBook
- `ticker.eps_revisions` — revision counts (up/down) for current Q, next Q, current year, next year
- `ticker.eps_trend` — current estimate vs 4 weeks ago vs 8 weeks ago
- `ticker.earnings_history` — actual vs estimated EPS, last 4 quarters
- `ticker.insider_transactions` — Form 4 data, requires filtering by transaction type
- `yf.download([tickers], period='13mo')` — bulk OHLC price download for all 500 tickers in one call (returns High, Low, Close — needed for ATR, ADX, entry timing)

**Macro data: fredapi (Python)**

```python
from fredapi import Fred
fred = Fred()
spread = fred.get_series('BAMLH0A0HYM2')
pmi = fred.get_series('ISM/MAN_PMI')
```

**S&P 500 constituent list**

Pull from Wikipedia at runtime (requires User-Agent header to avoid 403):
```python
from urllib.request import Request, urlopen
from io import StringIO
req = Request(url, headers={"User-Agent": "StockScorer/1.0"})
html = urlopen(req).read().decode("utf-8")
tables = pd.read_html(StringIO(html))
tickers = tables[0]['Symbol'].tolist()
```

---

## Architecture

### Directory structure

```
stock_scorer/
├── CLAUDE.md               # this file
├── requirements.txt
├── config.py               # constants, thresholds, weights, position sizing params
├── run_weekly.py           # main entry point — 11-step Sunday pipeline
├── run_daily_stops.py      # daily stop loss monitor — checks Paper positions against stops
├── .env                    # API keys: ANTHROPIC_API_KEY, FRED_API_KEY, PAPER_*, email creds (gitignored)
├── .env.example            # template for .env
│
├── broker/
│   └── paper_client.py     # Paper (paperinvest.io) API wrapper: auth, equity, orders, positions
│
├── data/
│   ├── sp500.py            # constituent list from Wikipedia, addition/removal detection
│   ├── fetcher.py          # all yfinance + FRED pulls, rate-limited with retry
│   └── cache.py            # read/write parquet/JSON cache for fundamentals + prices
│
├── scoring/
│   ├── indicators.py       # 13 indicator functions, each returns 1.0-10.0 or None
│   ├── clusters.py         # aggregates indicators into 7 cluster scores
│   ├── macro.py            # FRED fetch, HY spread + PMI regime detection, weight adjustment
│   ├── scorer.py           # two-pass scoring (sector universe → per-ticker), short filter, ranking
│   ├── qualitative.py      # Claude + DuckDuckGo + EDGAR: qualitative score modifier for top 25
│   ├── entry_signals.py    # entry timing classifier, SMA/EMA/RSI/ADX/ATR, price targets, stops
│   └── position_sizing.py  # Van Tharp percent-risk sizing, sector/exposure/heat caps
│
├── output/
│   ├── memo.py             # Claude API memo generation with budget tracking ($10/mo cap)
│   └── email_sender.py     # Gmail SMTP: weekly picks + alert emails, HTML + plaintext
│
├── storage/                # all generated data (gitignored)
│   ├── scores.parquet      # rolling weekly scores for all 500 stocks
│   ├── watchlist.parquet   # persistent watchlist: Watch Zone + Buy Now + stop tracking
│   ├── prices.parquet      # bulk OHLC prices (13 months, all tickers)
│   ├── sp500_tickers.json  # current S&P 500 constituent list
│   ├── api_usage.json      # Claude API spend tracking per month
│   ├── raw_cache/          # per-ticker fundamental cache (parquet + JSON)
│   ├── surprise_history/   # per-ticker EPS surprise history (JSON, rolling)
│   └── logs/               # timestamped run logs
│
└── tests/
    ├── test_single_stock.py     # AAPL validation: all 13 indicators
    ├── test_run_10.py           # 10-stock integration test
    ├── run_10_full.py           # helper: run full pipeline on 10 tickers
    ├── test_paper_client.py     # Paper API integration tests (live sandbox)
    ├── test_entry_signals.py    # entry timing, technical indicators, PT, stops
    ├── test_position_sizing.py  # position sizing, caps, heat check
    └── test_qualitative.py      # qualitative modifier, news/filing fetch
```

### Weekly run flow (11 steps, as implemented in run_weekly.py)

1. Fetch S&P 500 constituent list (check for additions/removals)
2. Compute macro overlay weights (FRED: HY spread + ISM PMI → regime detection)
3. Bulk OHLC price download (all 503 tickers, 13 months, one yf.download call)
4. Per-ticker fundamental fetch (throttled with jitter, retry on failure, cache fallback)
5. Abort check — if >20% of tickers fail, send alert email and exit
6. Two-pass scoring: Pass 1 builds sector universe distributions, Pass 2 scores all eligible tickers (short interest filter applied before scoring)
7a. Top 25 shortlist selection by final_score
7b. Qualitative modifier (Claude API + DuckDuckGo news + SEC EDGAR filings) on top 25, re-rank, select final top 5
7c. Entry timing classification + price targets + stop loss for top 5
7d. Position sizing (Van Tharp percent-risk, sector/exposure/heat caps)
7e. Update watchlist.parquet (new entries, Watch Zone→Buy Now transitions, expiry, S&P 500 removal)
8. Generate analyst memos via Claude API (one per top 5 stock, budget-tracked)
9. Send weekly email (HTML + plaintext, memos + entry cards + watchlist section)
10. Append this week's scores to scores.parquet (rolling history)
11. Update EPS surprise history for SUE std dev calculation

### Rate limiting strategy

Do not hammer Yahoo Finance. Use these patterns:

```python
import time
import random

def safe_fetch(ticker_symbol, retries=3):
    for attempt in range(retries):
        try:
            t = yf.Ticker(ticker_symbol)
            # fetch what you need
            time.sleep(random.uniform(1.0, 2.5))  # jitter between calls
            return data
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(5 * (attempt + 1))  # backoff
            else:
                raise
```

Bulk price download (`yf.download`) is one call for all 500 tickers — do that first, separately.

Cache everything to parquet after fetching. If a ticker fetch fails, use last week's cached data with a staleness flag rather than crashing the whole run.

---

## Claude API integration (analyst memos)

After scoring, top 5 stocks get passed to Claude for memo generation.

Model: `claude-sonnet-4-20250514`

Each memo call should include:
- Company name, ticker, sector
- Final score and rank
- Cluster-by-cluster score breakdown
- Key indicator values that drove the score (top 3 positive, any notable negatives)
- Current macro regime (normal / credit stress / PMI tilt)
- Entry timing classification (Buy Now / Watch Zone / Pass) with key indicators (MAD, RSI, ADX)

**Buy Now memos must also include:**
- Price target: exact dollar amount, methodology (PE / EV/EBITDA / P/B), implied upside %
- Target P/E used vs stock's own trailing P/E
- Consensus analyst target with divergence note if >20%
- Note if 50% upside cap was applied and what the uncapped math produced
- Target invalidation condition: "if forward EPS estimates fall >10% before position is up 20%, reassess"
- Initial stop: exact price and percentage from entry
- Trailing stop activation price (entry × 1.10) and level (15% below running high)
- Structural invalidation: "if price closes below 200 SMA on two consecutive days, thesis is broken"

**Watch Zone memos:** include suggested entry price range and the specific condition that would flip to Buy Now.

The memo should read like a concise analyst note — what the model sees, why it's interesting, any flags to watch. 2-3 paragraphs max. Do not make the memo overly bullish just because the stock scored well — flag any contradictions between clusters (e.g. strong momentum but weak accruals is a yellow flag worth noting).

Store the API key in a `.env` file, never hardcode it.

```python
from anthropic import Anthropic
client = Anthropic()  # reads ANTHROPIC_API_KEY from environment
```

---

## Implementation rules

**Language and libraries**
- Python 3.9.6 (macOS system Python — requires `from __future__ import annotations` in all files for union type hints)
- pandas for all data manipulation
- pyarrow / parquet for local storage
- yfinance for market data
- fredapi for macro data
- anthropic SDK for memo generation
- python-dotenv for environment variables
- duckduckgo-search for news fetching (qualitative module)

**Code style**
- Type hints on all functions
- Docstrings on all public functions — one line description, params, returns
- No global state outside config.py
- Every indicator function has the same signature: `def score_xyz(data: dict, sector_data: dict) -> float` returning a float 1.0-10.0
- Functions that can return None (e.g. insufficient data) should return `None`, not 0 — the scorer handles missing indicators differently from zero scores

**Error handling**
- Never let a single stock failure crash the whole run
- Log all failures with ticker and reason
- If more than 20% of tickers fail data fetch, abort the run and send an alert email rather than producing a garbage ranking
- Staleness threshold: if cached data is more than 14 days old, treat as missing

**Testing**
- Before building the full 500-stock pipeline, build and validate against a single stock (use AAPL as the test case)
- Each indicator function should have at least one unit test with known input/output
- The single-stock proof of concept lives in `tests/test_single_stock.py`

**What not to build yet**
- No backtesting framework (v2)
- No earnings event alerts (v2)
- No on-demand stock pitch generator (v2)
- No R&D intensity indicator (v2)
- No supply-chain concentration indicator (v2)
- No institutional ownership (13F) — dropped from v1, requires paid API

---

## Qualitative modifier — fully designed, do not redesign

Full spec: `docs/superpowers/specs/2026-03-13-qualitative-modifier-design.md`

Top 25 shortlist stocks are analyzed via Claude API with context from:
- DuckDuckGo news search (last 7 days)
- SEC EDGAR 8-K filings (last 30 days) and 10-K/10-Q (last 14 days)

Claude returns a modifier (-1.0 to +1.0) with confidence level (high/medium/low). Confidence scaling: high=1.0×, medium=0.5×, low=0.25×. Added to final_score before re-ranking to select top 5.

Budget: shares $10/month cap with memo generation. Tracked in `storage/api_usage.json`.

---

## Paper trading — paperinvest.io integration

File: `broker/paper_client.py`

The system uses Paper (paperinvest.io) for paper trading. No SSN required, just email signup.

**API details (confirmed working, docs had wrong field names):**
- Base URL: `https://api.paperinvest.io`
- Auth: `POST /v1/auth/token` with `{"apiKey": "..."}` → returns JWT token (~24h expiry)
- Portfolio: `GET /v1/accounts/{accountId}/portfolios` → returns equity, cash, positions
- Orders: `POST /v1/orders` with fields: `portfolioId`, `accountId`, `symbol`, `quantity`, `side`, `type`, `timeInForce`, `assetClass`
- Order status: `GET /v1/orders/{orderId}`
- **Corrected field names**: `side` (not `positionIntent`), `type` (not `orderType`), `accountId` is required

**Integration points:**
- `run_weekly.py` Step 7d: fetches live equity from Paper instead of `PORTFOLIO_EQUITY` config constant. Falls back to config if API unavailable. Skips stocks already held.
- `run_weekly.py` Step 7d.2: submits LIMIT orders for Buy Now picks (0.5% above close for fill).
- `run_daily_stops.py`: daily stop check — fetches Paper positions, checks against watchlist stops, sells if triggered. Run with `--dry` for dry run mode.

**Environment variables** (in `.env`):
- `PAPER_API_KEY` — API key from Paper dashboard
- `PAPER_ACCOUNT_ID` — account UUID
- `PAPER_PORTFOLIO_ID` — portfolio UUID

**Config constants:**
- `PAPER_DRY_RUN`: set `True` to log orders without submitting
- `PAPER_ORDER_WAIT_SEC`: seconds to wait for fill (currently unused, for future polling)

---

## Position sizing — Van Tharp percent-risk model

File: `scoring/position_sizing.py`

- Risk per trade: 1.5% of equity (score ≥8.0), 1% (7.0-7.9), 0.75% (<7.0) — reduced from 2/1.5/1% for concentrated 5-stock portfolio (research: `docs/research/2026-03-14-position-sizing-deep-research.md`)
- Position size = (equity × risk%) / stop distance
- Caps: 25% max single position, 10% min position, 40% max sector, 10% portfolio heat
- Macro exposure caps: 80% normal, 55% credit stress, 65% PMI falling
- Wide stop (>12%): split entry — 65% initial, 35% added at +10%
- Trim trigger: if any position drifts above 30% of portfolio due to appreciation, trim to 25%
- Add-to-position rule: only add to existing positions if stock still in top 5 AND classification is Buy Now
- `PORTFOLIO_EQUITY` in config.py — fallback if Paper API unavailable

---

## Known data quirks

- `ticker.earnings_history` only returns last 4 quarters. The SUE std dev denominator needs to be built up over time from `storage/surprise_history/`. On first run, use a cross-sectional z-score across the universe as a fallback.
- `ticker.eps_revisions` gives aggregate revision counts, not per-analyst data. Sufficient for breadth scoring but not the same as institutional-grade IBES data.
- Insider transaction filtering is manual. Raw Form 4 data includes option exercises, gifts, and automatic 10b5-1 plan transactions. Only count transaction type "P" (open market purchase) for scoring.
- Yahoo Finance soft-throttles aggressive scrapers. The Sunday run across 500 stocks should take 20-40 minutes at safe throttle rates. Do not aggressively parallelize per-ticker fundamental fetches.
- Short interest data from yfinance updates roughly twice monthly. Use as a filter only.
- M&A detection for asset growth (#20): if acquisitions in investing cash flows exceed 15% of total assets in that year, flag the asset growth score as unreliable and exclude from scoring rather than penalizing.
- Some tickers in the S&P 500 list use a dot notation on Wikipedia (e.g. BRK.B) but yfinance expects a dash (BRK-B). Normalize on load.
- `ticker.eps_revisions` has inconsistent column naming: `downLast7Days` (capital D) vs `downLast7days` (lowercase d). `fetcher.py` normalizes this on load.
- `ISM/MAN_PMI` FRED series requires ISM data license — returns 400. `macro.py` falls back to `IPMAN` (Industrial Production: Manufacturing) automatically. Same 3-month trend signal, different scale.
- Wikipedia blocks `pd.read_html()` direct URL calls with 403 Forbidden. Must use `urllib.request.Request` with User-Agent header.
- FOX ticker returns 404 from Yahoo Finance (no fundamentals for thin-float share class). Handled by cache fallback.

---

## Entry Timing Classification — fully designed, do not redesign

Full spec: `docs/superpowers/specs/2026-03-13-entry-timing-design.md`

The entry timing system is locked. Do not suggest alternative indicators, different thresholds, or new classification logic. Build what is described here.

### Philosophy: patient watchlist builder

This system is designed for a patient long-term investor who checks in once per week. Most weeks the output is "here's what to watch" not "here's what to buy." Weeks with zero Buy Now picks are normal. Never relax entry conditions to produce more signals.

### Classification rules

**Buy Now** — ALL must be true:
- Price > SMA(200)
- SMA(200) slope positive (>+0.1% over 20 days)
- MAD between -5% and +10% (MAD = (EMA21 - SMA200) / SMA200)
- RSI(14) between 35 and 65
- ADX(14) > 20
- Within 20% of 52-week high
- ADX override: RSI > 70 with ADX > 30 and ADX rising does NOT disqualify

**Watch Zone** — would be Buy Now except for: MAD > 10% (extended), ADX < 20 (weak trend), SMA200 slope flat, or RSI > 65 with ADX < 30 (overbought without trend)

**Pass** — any one disqualifies (checked first): below SMA200, SMA200 falling, MAD < -10%, ADX > 25 with -DI dominant, >35% below 52-week high

### Price target — multiples-based, not DCF

Primary: forward EPS × blended target P/E (60% stock's own trailing PE, 40% sector median). Score tier adjustment: top decile (≥8.0) gets +10% premium. Hard caps: 30x PE max, 50% upside max.

Fallbacks: EV/EBITDA for stocks without reliable forward EPS. Price-to-book for financials.

Consensus analyst target used as ceiling check only (flag if internal exceeds by >20%), never as direct input.

Target review triggers: forward EPS revised >10% or sector median PE shifts >15%.

### Stop loss — two-tier system

**Initial stop (set at entry, never moves down):**
- max(entry - 3.0×ATR(14), SMA50 × 0.99) — Wilder's original 3x recommendation; reduced whipsaw on weekly cadence
- Hard cap: cannot imply >15% loss from entry. If hit, flag "WIDE STOP — reduce position size"

**Trailing stop (activates after 10% gain from entry):**
- 15% below running high (percentage-based, not ATR — Marwood 2021 backtest evidence)
- Never falls below initial stop
- Once activated, stays activated

**Structural invalidation:** 2 consecutive closes below 200 SMA = thesis broken regardless of stop levels. Goes in memo as plain English.

### Watchlist persistence (storage/watchlist.parquet)

- Tracks Watch Zone entries with entry price ranges and Buy Now positions with stop tracking
- Watch Zone → Buy Now transition: auto-sets entry_price to most recent close
- Buy Now degradation: if stock reclassifies down, keep row for stop tracking, mark "degraded"
- Expiry: Watch Zone entries expire after 8 weeks or 2 consecutive weeks outside top 15
- S&P 500 removal: expire immediately

### Email integration

- Entry timing card per stock (green/amber/red badge) replaces old conviction badges
- Buy Now cards: PT, SL, trailing stop info, structural invalidation
- Watch Zone cards: entry range, PT at midpoint, re-check condition
- Watchlist status section after top-5 showing all tracked positions

---

## Build order (v1 COMPLETE)

All 20 steps built and validated. Full 500-stock production run completed March 13, 2026.

1. `config.py` ✅
2. `data/sp500.py` ✅
3. `data/fetcher.py` ✅
4. `data/cache.py` ✅
5. `tests/test_single_stock.py` ✅
6. `scoring/indicators.py` ✅
7. `scoring/clusters.py` ✅
8. `scoring/macro.py` ✅
9. `scoring/scorer.py` ✅
10. `run_weekly.py` ✅
11. `output/memo.py` ✅
12. `output/email_sender.py` ✅
13. `scoring/qualitative.py` ✅
14. `scoring/position_sizing.py` ✅
15. `scoring/entry_signals.py` ✅
16-20. All integration updates ✅
