# Stock Scoring System

A weekly automated stock research system that scans the S&P 500, scores every stock using a multi-factor quantitative model, picks the top 5, generates AI-powered analyst memos, and delivers them by email.

## What It Does

Every Sunday the pipeline:

1. Fetches the current S&P 500 constituent list
2. Pulls macro data (HY credit spreads, ISM PMI) to detect regime shifts
3. Downloads 13 months of price data for all ~500 tickers
4. Fetches fundamentals for each ticker (throttled, with cache fallback)
5. Scores all eligible stocks across 7 factor clusters (13 indicators total)
6. Applies a qualitative modifier (Claude API + news + SEC filings) to the top 25
7. Classifies entry timing (Buy Now / Watch Zone / Pass) with price targets and stop losses
8. Sizes positions using the Van Tharp percent-risk model
9. Generates analyst memos via Claude API
10. Sends a weekly email with picks, memos, and watchlist updates

## Scoring Model

Seven weighted clusters, all scored sector-relative:

| Cluster | Weight | Key Indicators |
|---|---|---|
| Earnings Quality | 25% | Revision breadth/magnitude, accruals ratio, SUE score |
| Momentum | 20% | 12-1 month price momentum |
| Value | 20% | FCF yield, EV/EBITDA, shareholder yield |
| Profitability | 15% | ROIC (with WACC spread), gross margin trend |
| Growth | 10% | Revenue acceleration, gross profit dollar growth |
| Balance Sheet | 5% | Asset growth rate, net share issuance |
| Insider | 5% | Net open-market purchases (officers/directors) |

Cluster weights shift dynamically based on macro regime (credit stress or PMI trend changes).

## Data Sources

All free, no paid APIs required:

- **yfinance** — price data, fundamentals, insider transactions, analyst estimates
- **FRED (fredapi)** — HY credit spreads, manufacturing PMI
- **Wikipedia** — S&P 500 constituent list
- **SEC EDGAR** — 8-K, 10-K, 10-Q filings (qualitative module)
- **DuckDuckGo** — recent news (qualitative module)
- **Claude API (Anthropic)** — memo generation + qualitative scoring ($10/month budget cap)

## Setup

### Requirements

- Python 3.9+
- macOS / Linux

### Install

```bash
pip install -r requirements.txt
```

### Environment Variables

Copy the template and fill in your keys:

```bash
cp .env.example .env
```

Required variables:

| Variable | Source | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | [Anthropic Console](https://console.anthropic.com/) | Memo generation + qualitative scoring |
| `FRED_API_KEY` | [FRED API](https://fred.stlouisfed.org/docs/api/api_key.html) | Macro data (HY spread, PMI) |
| `EMAIL_SENDER` | Gmail account | Send weekly results |
| `EMAIL_APP_PASSWORD` | [Gmail App Password](https://myaccount.google.com/apppasswords) | SMTP auth |
| `EMAIL_RECIPIENT` | Any email | Where to receive results |
| `EDGAR_USER_AGENT` | Your identity | SEC EDGAR requires a user-agent string |
| `PAPER_API_KEY` | [Paper](https://paperinvest.io) | Paper trading (optional) |
| `PAPER_ACCOUNT_ID` | Paper dashboard | Paper trading (optional) |
| `PAPER_PORTFOLIO_ID` | Paper dashboard | Paper trading (optional) |

### Run

**Weekly scan** (full pipeline):
```bash
python run_weekly.py
```

**Daily stop check** (monitors paper positions):
```bash
python run_daily_stops.py        # live mode
python run_daily_stops.py --dry  # dry run
```

## Project Structure

```
├── config.py                # All constants, thresholds, weights
├── run_weekly.py            # Main 11-step Sunday pipeline
├── run_daily_stops.py       # Daily stop loss monitor
├── .env.example             # Environment variable template
│
├── broker/
│   └── paper_client.py      # Paper (paperinvest.io) API wrapper
│
├── data/
│   ├── sp500.py             # S&P 500 constituent list
│   ├── fetcher.py           # yfinance + FRED data fetching
│   └── cache.py             # Parquet/JSON cache layer
│
├── scoring/
│   ├── indicators.py        # 13 indicator functions (1-10 scale)
│   ├── clusters.py          # 7 cluster aggregations
│   ├── macro.py             # FRED regime detection, weight adjustment
│   ├── scorer.py            # Two-pass scoring engine
│   ├── qualitative.py       # Claude + news + EDGAR modifier
│   ├── entry_signals.py     # Entry timing, price targets, stops
│   └── position_sizing.py   # Van Tharp percent-risk sizing
│
├── output/
│   ├── memo.py              # Claude API memo generation
│   └── email_sender.py      # Gmail SMTP delivery
│
├── storage/                 # Generated data (gitignored)
│
├── tests/
│   ├── test_single_stock.py # Single-stock validation (AAPL)
│   ├── test_run_10.py       # 10-stock integration test
│   ├── test_entry_signals.py
│   ├── test_position_sizing.py
│   ├── test_qualitative.py
│   └── test_paper_client.py
│
└── docs/                    # Design specs and research
```

## Entry Timing

Stocks are classified into three tiers:

- **Buy Now** — above 200 SMA, trend confirmed (ADX > 20), not extended (MAD -5% to +10%), RSI neutral. Full position sizing and stop loss calculated.
- **Watch Zone** — would qualify except for one condition (extended, weak trend, etc.). Tracked on watchlist with suggested entry range.
- **Pass** — below 200 SMA, falling trend, or deeply extended. Not actionable.

## Position Sizing

Van Tharp percent-risk model with caps:

- Risk per trade: 0.75%–1.5% of equity (based on score)
- Max single position: 25%
- Max sector exposure: 40%
- Portfolio heat cap: 10%
- Macro exposure caps: 55%–80% depending on regime
- Wide stops (>12%): split entry (65% initial, 35% at +10% gain)

## Paper Trading

Integrates with [Paper](https://paperinvest.io) for simulated order execution. Buy Now picks get LIMIT orders submitted automatically. Daily stop monitor checks positions against trailing stops.

## Tests

```bash
pytest tests/
```

## License

Personal project. Not investment advice.
