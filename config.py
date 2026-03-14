# config.py — all constants and thresholds for the stock scoring system.
# No logic, no imports of project modules, no side effects.
# Every other module imports from here.

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).parent
STORAGE_DIR = ROOT_DIR / "storage"
RAW_CACHE_DIR = STORAGE_DIR / "raw_cache"
SURPRISE_HISTORY_DIR = STORAGE_DIR / "surprise_history"
SCORES_PATH = STORAGE_DIR / "scores.parquet"

# ---------------------------------------------------------------------------
# Cluster base weights (normal macro regime)
# Must sum to 1.0
# ---------------------------------------------------------------------------

BASE_WEIGHTS: dict[str, float] = {
    "earnings_quality": 0.25,
    "momentum":         0.20,
    "value":            0.20,
    "profitability":    0.15,
    "growth":           0.10,
    "balance_sheet":    0.05,
    "insider":          0.05,
}

# ---------------------------------------------------------------------------
# Macro overlay weight sets
# Keys must match BASE_WEIGHTS exactly.
# Credit stress takes full precedence if both rules trigger simultaneously.
# ---------------------------------------------------------------------------

# Rule 1: HY credit spread in stress regime
# EQ +7%, BS -2.5%, Insider -2.5% → growth absorbs remaining -2% to sum to 1.0
WEIGHTS_CREDIT_STRESS: dict[str, float] = {
    "earnings_quality": 0.32,
    "momentum":         0.20,
    "value":            0.20,
    "profitability":    0.15,
    "growth":           0.08,
    "balance_sheet":    0.025,
    "insider":          0.025,
}

# Rule 2a: ISM PMI rising 3 months and above 50
WEIGHTS_PMI_RISING: dict[str, float] = {
    "earnings_quality": 0.25,
    "momentum":         0.20,
    "value":            0.20,
    "profitability":    0.13,
    "growth":           0.12,
    "balance_sheet":    0.05,
    "insider":          0.05,
}

# Rule 2b: ISM PMI falling 3 months
# EQ +3%, Growth -3%, BS -2% → momentum absorbs remaining +2% to sum to 1.0
WEIGHTS_PMI_FALLING: dict[str, float] = {
    "earnings_quality": 0.28,
    "momentum":         0.22,
    "value":            0.20,
    "profitability":    0.15,
    "growth":           0.07,
    "balance_sheet":    0.03,
    "insider":          0.05,
}

# ---------------------------------------------------------------------------
# Macro thresholds
# ---------------------------------------------------------------------------

# HY spread (FRED: BAMLH0A0HYM2)
HY_SPREAD_PERCENTILE_WINDOW_MONTHS: int = 12       # rolling window for 80th pct
HY_SPREAD_STRESS_PERCENTILE: float = 80.0          # trigger if above this percentile
HY_SPREAD_STRESS_RISE_BPS: float = 100.0           # OR if risen more than this in 3 months
HY_SPREAD_STRESS_RISE_MONTHS: int = 3

# ISM Manufacturing PMI (FRED: ISM/MAN_PMI)
PMI_TREND_MONTHS: int = 3                          # consecutive months to confirm trend
PMI_EXPANSION_THRESHOLD: float = 50.0             # above this = expansion

# ---------------------------------------------------------------------------
# FRED series IDs
# ---------------------------------------------------------------------------

FRED_HY_SPREAD_SERIES: str = "BAMLH0A0HYM2"

# ISM/MAN_PMI requires a FRED API key AND an ISM data license — may 404.
# IPMAN (Industrial Production: Manufacturing) is the free fallback; same
# 3-month trend signal, different scale (index not 0-100, so expansion
# threshold is relative to the series' own rolling average, not 50).
FRED_PMI_SERIES: str = "ISM/MAN_PMI"
FRED_PMI_FALLBACK_SERIES: str = "IPMAN"

# ---------------------------------------------------------------------------
# Scoring constants
# ---------------------------------------------------------------------------

SCORE_MIN: float = 1.0
SCORE_MAX: float = 10.0

MIN_ANALYST_COVERAGE: int = 5          # below this → zero out earnings_quality cluster
REVISION_MAGNITUDE_CAP: float = 0.20  # cap revision magnitude at 20%

SHORT_INTEREST_FILTER_QUANTILE: float = 0.80   # exclude top 20% by shortPercentOfFloat

DISPERSION_PENALTY_MAX: float = 0.10  # max 10% cut to earnings_quality cluster score

# ---------------------------------------------------------------------------
# Data quality / staleness
# ---------------------------------------------------------------------------

STALENESS_DAYS: int = 14              # cached data older than this is treated as missing
FETCH_FAILURE_ABORT_FRACTION: float = 0.20   # abort run if > 20% of tickers fail

# ---------------------------------------------------------------------------
# Asset growth / M&A detection
# ---------------------------------------------------------------------------

MA_SPIKE_THRESHOLD: float = 0.15     # acquisitions > 15% of total assets → exclude score

# ---------------------------------------------------------------------------
# Fetch / rate limiting
# ---------------------------------------------------------------------------

FETCH_JITTER_MIN: float = 1.0        # seconds — lower bound of random sleep between calls
FETCH_JITTER_MAX: float = 2.5        # seconds — upper bound
FETCH_RETRIES: int = 3
FETCH_BACKOFF_BASE: float = 5.0      # seconds — multiplied by (attempt + 1)

PRICE_DOWNLOAD_PERIOD: str = "13mo"  # yf.download period for bulk price pull

INSIDER_LOOKBACK_DAYS: int = 90      # open market purchases within this window only
INSIDER_TRANSACTION_TYPE: str = "P"  # Form 4 transaction type for open market purchases

# ---------------------------------------------------------------------------
# Claude API
# ---------------------------------------------------------------------------

CLAUDE_MODEL: str = "claude-sonnet-4-20250514"
MEMO_MAX_PARAGRAPHS: int = 3

# Hard budget guardrails — memo.py enforces these before every API call.
CLAUDE_MONTHLY_BUDGET_USD: float = 10.00   # Increased from 5.00 to cover qualitative calls.
CLAUDE_WARN_BUDGET_USD: float = 8.00       # Increased from 4.00.
CLAUDE_MAX_TOKENS_PER_MEMO: int = 600      # max_tokens cap per individual API call.

# Pricing constants for cost estimation (USD per million tokens).
# Update if Anthropic changes pricing.
CLAUDE_INPUT_PRICE_PER_M: float = 3.00
CLAUDE_OUTPUT_PRICE_PER_M: float = 15.00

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

# ---------------------------------------------------------------------------
# Entry timing thresholds
# ---------------------------------------------------------------------------

SMA200_SLOPE_THRESH: float = 0.001    # +/-0.1% — positive/flat/falling boundary
MAD_LOW: float = -0.05
MAD_HIGH: float = 0.10
MAD_PASS: float = -0.10
RSI_LOW: int = 35
RSI_HIGH: int = 65
RSI_OVERBOUGHT: int = 70
ADX_MIN: int = 20
ADX_TREND: int = 30
HIGH_52W_MAX_DIST: float = 0.20
HIGH_52W_PASS_DIST: float = 0.35

# ---------------------------------------------------------------------------
# Price target — multiples-based
# ---------------------------------------------------------------------------

TARGET_PE_BLEND_OWN: float = 0.60
TARGET_PE_BLEND_SECTOR: float = 0.40
TARGET_PE_HARD_CAP: float = 30.0
TARGET_UPSIDE_CAP: float = 0.50
TARGET_SCORE_TOP_THRESH: float = 8.0
TARGET_SCORE_MID_THRESH: float = 6.5
TARGET_SCORE_PREMIUM: float = 0.10
TARGET_SCORE_DISCOUNT: float = 0.10
TARGET_CONSENSUS_DIVERGE: float = 0.20
TARGET_EPS_REVISION_THRESH: float = 0.10
TARGET_SECTOR_PE_SHIFT_THRESH: float = 0.15
FINANCIAL_SECTORS: tuple[str, ...] = ("Financial Services",)

# ---------------------------------------------------------------------------
# Stop loss — initial
# ---------------------------------------------------------------------------

ATR_STOP_MULT: float = 3.0            # Wilder's original recommendation; reduced whipsaw on weekly cadence
SMA50_STOP_BUFFER: float = 0.99
INITIAL_STOP_HARD_CAP: float = 0.15

# ---------------------------------------------------------------------------
# Stop loss — trailing
# ---------------------------------------------------------------------------

TRAILING_STOP_PCT: float = 0.15
TRAILING_ACTIVATION_PCT: float = 0.10
STRUCTURAL_INVALIDATION_DAYS: int = 2

# ---------------------------------------------------------------------------
# Position sizing (Van Tharp percent-risk model)
# ---------------------------------------------------------------------------

# Fallback portfolio equity — used only if Paper API is unavailable.
# Live equity is fetched from Paper (paperinvest.io) at runtime.
PORTFOLIO_EQUITY: float = 25_000.0

# Paper API settings
PAPER_API_BASE_URL: str = "https://api.paperinvest.io"
PAPER_ORDER_WAIT_SEC: float = 5.0      # seconds to wait for order fill before moving on
PAPER_DRY_RUN: bool = False            # True = log orders without submitting

RISK_PCT_HIGH_SCORE: float = 0.015    # score >= 8.0 → 1.5% of equity (reduced from 2% for concentrated 5-stock portfolio)
RISK_PCT_MID_SCORE: float = 0.01      # score 7.0-7.9 → 1% (reduced from 1.5%)
RISK_PCT_LOW_SCORE: float = 0.0075    # score < 7.0 → 0.75% (reduced from 1%)

POSITION_MAX_PCT: float = 0.25        # max single position 25%
POSITION_MIN_PCT: float = 0.10        # min position 10% if held at all
SECTOR_MAX_PCT: float = 0.40          # max 40% in any one sector
PORTFOLIO_HEAT_CAP: float = 0.10      # sum(size × stop_dist%) ≤ 10%

EXPOSURE_CAP_NORMAL: float = 0.80     # normal regime: max 80% invested
EXPOSURE_CAP_CREDIT_STRESS: float = 0.55  # raised from 0.50 — 50% was too aggressive, can lock in losses
EXPOSURE_CAP_PMI_FALLING: float = 0.65

WIDE_STOP_THRESHOLD: float = 0.12     # stop > 12% → enter 65%, add 35% at +10%
WIDE_STOP_INITIAL_FRACTION: float = 0.65
WIDE_STOP_ADD_FRACTION: float = 0.35

# Position trim — sell down winners that grow beyond concentration limit
POSITION_TRIM_TRIGGER_PCT: float = 0.30   # trim if position drifts above 30% of portfolio
POSITION_TRIM_TARGET_PCT: float = 0.25    # trim back to 25%

MIN_PORTFOLIO_5_STOCKS: float = 25000.0

# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------

WATCHLIST_EXPIRY_WEEKS: int = 8
WATCHLIST_DROPOUT_WEEKS: int = 2
WATCHLIST_DROPOUT_RANK: int = 15
WATCHLIST_PATH = STORAGE_DIR / "watchlist.parquet"

# ---------------------------------------------------------------------------
# Ticker normalization (Wikipedia dot notation → yfinance dash notation)
# ---------------------------------------------------------------------------

TICKER_NORMALIZE: dict[str, str] = {
    "BRK.B": "BRK-B",
    "BF.B":  "BF-B",
}
