# Entry Timing Classifier & Watchlist System — Design Spec

**Date:** 2026-03-13
**Status:** Approved

---

## Goal

Add an entry timing layer on top of the existing scoring pipeline. Each top-5 stock gets classified as **Buy Now**, **Watch Zone**, or **Pass** based on price action indicators. Watch Zone picks are tracked in a persistent watchlist across weeks. Stop loss management includes both initial capital protection and trailing profit lock-in.

---

## Philosophy

The scoring model answers "what to buy." Entry timing answers "when to buy it." A stock can score #1 in the universe and still be a terrible entry if it's 40% above its 200-day moving average after a parabolic run. The entry classifier is a patience gate — it prevents chasing and identifies better entry windows.

This is not a day-trading signal. It runs once per week on Sunday alongside the scoring pipeline. It classifies based on weekly closing data and structural price indicators that change slowly.

---

## Research basis

- **MAD (Moving Average Distance):** Avramov, Cheng & Hameed (2021) — deviation from trend as a timing signal
- **52-week high proximity:** George & Hwang (2004) — anchor bias creates predictable patterns near 52-week highs
- **RSI / ADX:** Wilder (1978) — standard momentum and trend strength oscillators
- **Stop loss research:** Kaminski & Lo (2014), Han, Zhou & Zhu (2016), Snorrason & Yusupov (2009), Marwood (2021), StockDisciplines (20-year study)
- **Price target research:** Bradshaw (2002), Chinco et al. (2021), Erkilet et al. (2022), Bradshaw, Huang & Tan (2013), Da, Hong & Lee (2016)

---

## 1. Data layer changes

### fetch_prices() — widen to OHLC

Current `fetch_prices()` calls `yf.download(tickers, period="13mo")` and returns only Close prices. Entry timing needs High, Low, and Close for ATR and ADX calculations.

**Change:** Widen the bulk download to keep High, Low, Close columns instead of just Close. The yfinance `download()` call already returns OHLC by default — we just need to stop discarding the extra columns.

**Impact on cache:** `write_prices()` and `read_prices()` in `data/cache.py` currently handle a single-level DataFrame (ticker columns, date index). With OHLC, the DataFrame becomes multi-level (top level: High/Low/Close, second level: tickers). Update both functions to handle this shape. Backward compatible — on `read_prices()`, check if the loaded DataFrame's columns are a MultiIndex. If not (old single-level format), return it wrapped as Close-only data; the pipeline will still work but entry timing will trigger a refetch on the next run.

---

## 2. Entry signals module

### New file: `scoring/entry_signals.py`

**Public API:**

```python
def classify_entry(
    ticker: str,
    prices_ohlc: pd.DataFrame,   # columns: High, Low, Close for this ticker
) -> dict:
    """
    Classify a stock's entry timing based on price action indicators.

    Returns dict with keys:
        classification: "Buy Now" | "Watch Zone" | "Pass"
        watch_reason: str | None     — why it's Watch Zone (if applicable)
        pass_reason: str | None      — why it's Pass (if applicable)
        entry_range: tuple[float, float] | None  — suggested entry price range
        initial_stop: float
        initial_stop_flag: str | None  — "WIDE STOP" if hard cap was hit
        trailing_activation_price: float  — entry × 1.10
        trailing_stop_info: str       — description for memo
        structural_invalidation: str  — plain English condition
        indicators: dict              — raw indicator values for transparency
    """
```

```python
def compute_price_target(
    ticker_info: dict,
    sector_median_pe: float,
    score: float,
    current_price: float,
    sector_median_ev_ebitda: float | None = None,
    sector_median_pb: float | None = None,
    is_financial: bool = False,
) -> dict:
    """
    Compute price target using multiples-based approach.

    Returns dict with keys:
        target_price: float | None
        upside_pct: float | None
        method: str              — "PE", "EV/EBITDA", or "P/B"
        target_pe_used: float | None
        consensus_target: float | None
        consensus_flag: str | None  — divergence warning if applicable
        cap_applied: bool        — True if 50% upside cap was hit
        uncapped_target: float | None  — pre-cap value if cap applied
        warning: str | None
    """
```

```python
def compute_active_stop(
    entry_price: float,
    current_price: float,
    highest_price_since_entry: float,
    initial_stop: float,
) -> tuple[float, bool]:
    """
    Compute the current active stop for an open position.

    Returns (active_stop_price, trailing_is_active).
    Trailing activates after 10% gain from entry.
    Trailing stop = 15% below running high.
    Never moves below initial stop.
    """
```

### Indicator calculations

All computed inside `classify_entry()` from the OHLC price history:

| Indicator | Calculation |
|---|---|
| EMA(21) | 21-day exponential moving average of Close |
| SMA(200) | 200-day simple moving average of Close |
| SMA(50) | 50-day simple moving average of Close |
| SMA(200) slope | Percentage change: (SMA200_today - SMA200_20d_ago) / SMA200_20d_ago. Positive: > +0.1%. Flat: -0.1% to +0.1%. Falling: < -0.1%. |
| MAD | (EMA21 - SMA200) / SMA200 |
| RSI(14) | Wilder's 14-day RSI |
| ADX(14) | Wilder's 14-day ADX with +DI / -DI. "ADX rising" = ADX today > ADX 5 trading days ago. |
| ATR(14) | Wilder's 14-day Average True Range |
| 52-week high | Max Close over trailing 252 trading days |
| 52-week high distance | (current_price - 52w_high) / 52w_high |

### Classification logic

**Buy Now** — ALL must be true:
- Price > SMA(200)
- SMA(200) slope positive
- MAD between -5% and +10%
- RSI(14) between 35 and 65
- ADX(14) > 20
- Within 20% of 52-week high

**ADX override:** RSI > 70 with ADX > 30 and ADX rising does NOT disqualify. Strong trend takes precedence over overbought oscillator reading.

**Watch Zone** — would be Buy Now except for one or more:
- Extended: MAD > 10% (wait for pullback to trend)
- Weak trend: ADX < 20 (trend not confirmed yet)
- Structure borderline: SMA(200) slope flat (not clearly positive or negative)
- Overbought without trend confirmation: RSI > 65, ADX < 30

**Pass** — any one disqualifies (checked first, before Buy Now or Watch Zone):
- Price below SMA(200)
- SMA(200) slope falling
- MAD < -10% (deeply below trend)
- ADX > 25 with -DI dominant (confirmed downtrend) — note: the ADX override (RSI > 70, ADX > 30, ADX rising) does NOT exempt from this condition. -DI dominance is a structural downtrend signal that overrides everything.
- More than 35% below 52-week high

**Insufficient data fallback:** If price history has fewer than 200 trading days (e.g., recent S&P 500 addition), classify as Watch Zone with reason "insufficient price history" rather than erroring.

### Entry price range (Watch Zone only)

For Watch Zone picks, compute a target entry range:
- Lower bound: SMA(200) or EMA(21), whichever is closer to current price
- Upper bound depends on Watch Zone reason:
  - Extended (MAD > 10%): current_price × (1 - (MAD - MAD_HIGH) × 0.5) — half the overshoot
  - Weak trend (ADX < 20): current_price × 0.98 — modest 2% discount for trend uncertainty
  - Structure borderline / Overbought: current_price × 0.97 — 3% discount
  - Multiple reasons: use the most conservative (lowest) upper bound among applicable reasons

This gives the user a price zone to set limit orders or alerts.

### Price target

Price targets use a multiples-based approach (not DCF, not ATR). Research (Bradshaw 2002, Erkilet 2022) shows forward EPS × target P/E is the dominant real-world method and outperforms DCF on accuracy. Analyst consensus targets average 15% too optimistic (Bradshaw et al. 2013) — used as a ceiling check, not a direct input.

**Primary method: Forward EPS × Target P/E**

```python
def compute_target_pe(ticker_info: dict, sector_median_pe: float, scoring_tier: str) -> float:
    # Anchor: 60% stock's own trailing PE, 40% sector median
    # Note: trailingPE from yfinance is current TTM, not multi-year average.
    # This is a data limitation — treats current valuation as "own history."
    # Acceptable for v1; a future enhancement could store weekly PE snapshots.
    raw_pe = ticker_info.get('trailingPE')
    # Guard: treat negative or missing PE as missing — fall back to sector median
    historical_pe = raw_pe if (raw_pe and raw_pe > 0) else sector_median_pe
    blended_pe = (0.60 * historical_pe) + (0.40 * sector_median_pe)

    # Score tier adjustment (scores are on 1-10 scale)
    if scoring_tier == 'top':       # score >= 8.0
        target_pe = blended_pe * 1.10
    elif scoring_tier == 'second':  # score 6.5-8.0
        target_pe = blended_pe
    else:                           # score < 6.5
        target_pe = blended_pe * 0.90

    # Hard cap: 30x prevents anchoring to bubble-era valuations
    return min(target_pe, 30.0)

def compute_price_target(
    ticker_info: dict, sector_median_pe: float, score: float,
    current_price: float, sector_median_ev_ebitda: float | None = None,
    sector_median_pb: float | None = None, is_financial: bool = False,
) -> dict:
    """Returns dict matching the public API above."""

    # Route financials to P/B method
    if is_financial and sector_median_pb:
        raw_target, warn = compute_pb_target(ticker_info, sector_median_pb)
        method = "P/B"
    else:
        forward_eps = ticker_info.get('forwardEps')
        # Guard: treat negative trailingPE same as missing
        if not forward_eps or forward_eps <= 0:
            if sector_median_ev_ebitda:
                raw_target, warn = compute_ev_ebitda_target(ticker_info, sector_median_ev_ebitda)
                method = "EV/EBITDA"
            else:
                return {"target_price": None, "warning": "No valid EPS or EV/EBITDA data"}
        else:
            # Score thresholds on 1-10 scale (not 0-100)
            tier = 'top' if score >= 8.0 else ('second' if score >= 6.5 else 'below')
            target_pe = compute_target_pe(ticker_info, sector_median_pe, tier)
            raw_target = forward_eps * target_pe
            warn = None
            method = "PE"

    if raw_target is None:
        return {"target_price": None, "warning": warn}

    # If target is below current price, stock may be overvalued — flag it
    if raw_target <= current_price:
        return {"target_price": None, "warning": "Target below current price — potential overvaluation"}

    # Cap upside at 50% — applies to ALL methods
    max_target = current_price * (1 + TARGET_UPSIDE_CAP)
    cap_applied = raw_target > max_target
    target = min(raw_target, max_target)
    upside_pct = (target - current_price) / current_price * 100

    # Consensus ceiling check — applies to ALL methods
    consensus = ticker_info.get('targetMeanPrice')
    _, consensus_flag = apply_consensus_ceiling(target, consensus)

    return {
        "target_price": target,
        "upside_pct": upside_pct,
        "method": method,
        "target_pe_used": target_pe if method == "PE" else None,
        "consensus_target": consensus,
        "consensus_flag": consensus_flag,
        "cap_applied": cap_applied,
        "uncapped_target": raw_target if cap_applied else None,
        "warning": warn,
    }
```

**Why 60/40 blend:** Stock's own P/E history reflects persistent market premium/discount. Pure sector median ignores this. But own-history-only anchors to possibly extreme past valuations. 60/40 keeps stock identity while grounding in current sector conditions.

**Why 30x hard cap:** Corresponds to ~3.3% earnings yield. Historically coincides with stretched-but-not-bubble-tier valuations. Prevents runaway targets in high-growth sectors.

**Why 50% upside cap:** A target implying 60-80% upside is statistically unlikely to be hit within 12 months for large-cap S&P 500 names. Memo notes when uncapped math exceeds 50%.

**Fallback: EV/EBITDA (no reliable forward EPS)**

For stocks with negative/missing/volatile EPS. No scoring tier adjustment — EV/EBITDA is already less sensitive to capital structure and earnings quality, and the sector median multiple is used directly. The 50% upside cap and consensus ceiling check still apply (enforced in the main `compute_price_target` function after method dispatch).

```python
def compute_ev_ebitda_target(ticker_info: dict, sector_median_ev_ebitda: float) -> tuple:
    ebitda = ticker_info.get('ebitda')
    total_debt = ticker_info.get('totalDebt', 0)
    cash = ticker_info.get('totalCash', 0)
    shares = ticker_info.get('sharesOutstanding')

    if not all([ebitda, shares]):
        return None, "WARN: Insufficient data for EV/EBITDA target"

    target_ev = sector_median_ev_ebitda * ebitda
    target_equity_value = target_ev - total_debt + cash
    target_price = target_equity_value / shares
    return target_price, None
```

**Fallback: Price-to-Book (financials only)**

For banks, insurance, REITs — EV/EBITDA is not meaningful due to structural leverage:

```python
def compute_pb_target(ticker_info: dict, sector_median_pb: float) -> tuple:
    book_per_share = ticker_info.get('bookValue')
    if not book_per_share:
        return None, "WARN: No book value available"
    return book_per_share * sector_median_pb, None
```

**Consensus ceiling check:**

```python
def apply_consensus_ceiling(internal_target: float, consensus_target: float | None) -> tuple:
    if consensus_target and internal_target > consensus_target * 1.20:
        flag = f"DIVERGENCE: Internal target exceeds consensus by >20%"
        return internal_target, flag
    return internal_target, None
```

Consensus source: `ticker.info["targetMeanPrice"]` (mean used for ceiling check since it's the standard reference point). Internal target is never reduced to match consensus — divergence is flagged in the memo for human judgment.

**Target review triggers (applied to ALL watchlist entries every Sunday, not just current top 5):**
- Forward EPS revised >10% since last run → recompute target for that stock
- Sector median P/E shifts >15% since last run → recompute targets for all stocks in that sector
- Implementation: the weekly update logic (Section 3 step 2-3) recomputes `target_price` for every watchlist entry using current `forwardEps` and current sector medians. The triggers above determine whether to flag a "TARGET UPDATED" note in the email watchlist section.

**Data requirements for price target:**
- `ticker.info['forwardEps']` — primary input
- `ticker.info['trailingPE']` — stock's own historical valuation
- `ticker.info['targetMeanPrice']` — consensus ceiling check
- Sector median P/E — computed from all scored tickers in the same sector
- Sector median EV/EBITDA — computed from all scored tickers in the same sector (fallback)
- Sector median P/B — computed from all scored financials (fallback)

### Initial stop (entry protection)

```python
atr_stop = entry_price - (2.5 * atr_14)
sma50_floor = sma_50 * 0.99
initial_stop = max(atr_stop, sma50_floor)

# Hard cap: cannot imply more than 15% loss
max_stop = entry_price * (1 - INITIAL_STOP_HARD_CAP)
initial_stop = max(initial_stop, max_stop)
```

If the hard cap is hit, flag as "WIDE STOP: initial stop implies >15% loss — reduce position size."

**Why 2.5x ATR:** For a 6-12 month hold, sits outside ~2-3 standard deviations of daily moves. Triggers only on genuine directional breakdown, not routine pullbacks.

**Why the 50 SMA floor:** Entry requires stock above 200 SMA with positive trend. If 50 SMA is already broken at entry, setup is structurally weaker than modeled.

**Why the 15% hard cap:** StockDisciplines 20-year data — beyond 15% from a recent high, whipsaw rate drops sharply. That's where noise becomes structural breakdown. If math produces a wider stop, the fix is smaller position size, not a wider stop.

### Trailing stop (profit protection)

Activates once the position is up 10%+ from entry. Ratchets up, never moves down.

```python
def compute_active_stop(entry_price, current_price, highest_price_since_entry, initial_stop):
    # Activation uses highest_price, not current_price — once activated, stays activated
    if highest_price_since_entry < entry_price * (1 + TRAILING_ACTIVATION_PCT):
        return initial_stop, False

    trailing_stop = highest_price_since_entry * (1 - TRAILING_STOP_PCT)
    return max(trailing_stop, initial_stop), True
```

**Why 15%:** Snorrason & Yusupov — best cumulative return level. Marwood 30-year backtest confirmed 15-25% as optimal for long holds.

**Why not ATR for trailing:** Marwood showed ATR chandelier stops produced ~half the return-to-risk of percentage stops. ATR expands during volatile drawdowns (when you want tighter) and contracts during quiet runs (when you want more room). Moves in the wrong direction for trailing exits.

**Why activate at 10% gain:** Below 10%, position hasn't proven itself. Initial stop handles that phase — protecting against being wrong. Trailing stop protects a win.

### Structural invalidation

Independent of stop levels: "If price closes below the 200 SMA on two consecutive days, the trade thesis is broken regardless of where the stop sits."

This is judgment, not mechanical. Goes in the memo as plain English.

---

## 3. Watchlist persistence

### New file: `storage/watchlist.parquet`

Tracks open Watch Zone entries and active Buy Now positions across weeks.

**Buy Now entry assumption:** When a stock is classified as "Buy Now," the system assumes entry at the most recent trading day's closing price (typically Friday, but could be Thursday on holiday weeks). The user can manually override `entry_price` in the parquet file if they entered at a different price, but the default is automatic.

**Schema:**

| Column | Type | Description |
|---|---|---|
| ticker | str | Stock symbol |
| classification | str | "Watch Zone" or "Buy Now" |
| watch_reason | str | Why it's Watch Zone (null for Buy Now) |
| entry_range_low | float | Lower bound of entry range |
| entry_range_high | float | Upper bound of entry range |
| target_price | float | Computed price target |
| target_method | str | "PE", "EV/EBITDA", or "P/B" |
| target_pe_used | float | The P/E multiple used (null for non-PE methods) |
| target_warning | str | Divergence/cap warnings (null if clean) |
Note: `upside_pct` is NOT stored — it's recomputed each week from `target_price` and current price since it changes as the stock moves.
| initial_stop | float | Initial stop price |
| initial_stop_flag | str | "WIDE STOP" if hard cap hit, else null |
| entry_price | float | Actual entry price (null until entered) |
| highest_price_since_entry | float | Running high for trailing stop calc |
| active_stop | float | Current active stop (initial or trailing) |
| trailing_active | bool | Whether trailing stop has activated |
| added_week | str | ISO date when first added |
| weeks_tracked | int | How many weeks on the list |
| consecutive_dropout_weeks | int | Weeks outside top 15 (for expiry) |
| status | str | "active", "degraded" (Buy Now that reclassified), or null |

### Weekly update logic

Each Sunday run:
1. Classify entry for all top-5 stocks
2. For Watch Zone picks already on the watchlist: increment `weeks_tracked`, update indicators, recompute entry range
3. For Buy Now positions on the watchlist: update `highest_price_since_entry` = max(existing value, max of High prices since last run from OHLC data), then run `compute_active_stop()` to update `active_stop`
4. Add new Watch Zone picks not already tracked
5. Reset `consecutive_dropout_weeks` to 0 for any stock that IS in the current week's top 15
6. Increment `consecutive_dropout_weeks` for stocks NOT in the current week's top 15
7. **Watch Zone → Buy Now transition:** If a Watch Zone stock reclassifies as Buy Now this week, update `classification` to "Buy Now", set `entry_price` to most recent close, begin stop tracking
8. **Buy Now degradation:** If a stock with an active position (has `entry_price`) reclassifies as Watch Zone or Pass, keep the row — it still needs stop tracking. Add a `status` note ("degraded — monitor stops") but do NOT remove. Only remove when the active stop is hit or the user manually closes.
9. **S&P 500 removal:** If a stock on the watchlist is removed from the S&P 500 index, expire it immediately regardless of other conditions.
10. Expire Watch Zone entries (without `entry_price`) that hit either expiry condition:
   - `weeks_tracked >= 8`
   - `consecutive_dropout_weeks >= 2` (stock fell out of top 15 for 2 straight weeks)
11. Expired entries get removed from the active watchlist

### Reading/writing

Simple pandas `to_parquet` / `read_parquet` in the pipeline code (no separate module needed — handled in `run_weekly.py`).

---

## 4. Email integration

### Replace conviction badges

Remove `CONVICTION_HIGH` and `CONVICTION_MODERATE` from `config.py`. The entry timing label replaces them entirely:
- "Buy Now" = what "HIGH CONVICTION" used to mean
- "Watch Zone" = what "MODERATE CONVICTION" used to mean
- "Pass" = new (stock scored well but entry timing is poor)

**Files requiring conviction removal:** `config.py` (constant definitions), `output/email_sender.py` (imports and all references in HTML/plaintext builders), `scoring/scorer.py` (if conviction is assigned during scoring). Search for `CONVICTION` across the codebase to catch all references.

### Entry timing card in email

Each stock in the top-5 email section gets an entry timing card after the cluster scores:

**Buy Now card:**
- Classification badge (green)
- Price target: dollar amount, method (PE/EV-EBITDA/PB), implied upside %
- Target P/E used vs stock's trailing P/E
- Consensus target for context (with divergence note if >20%)
- Note if 50% upside cap was applied
- Initial stop price and percentage
- Trailing stop activation price (entry × 1.10)
- Trailing stop level description (15% below running high)
- Structural invalidation condition
- Key indicator values (MAD, RSI, ADX)

**Watch Zone card:**
- Classification badge (amber)
- Watch reason
- Suggested entry price range
- Price target (computed at entry range midpoint)
- Initial stop (computed at entry range midpoint)
- Re-check condition in plain English
- Key indicator values

**Pass card:**
- Classification badge (red)
- Pass reason
- "Scored well on fundamentals but entry timing is unfavorable"

### Watchlist section in email

After the top-5 section, add a "Watchlist Status" section showing all active Watch Zone entries:
- Ticker, weeks tracked, current price vs entry range, status change from last week
- For positions with trailing stops active: current stop level

---

## 5. Pipeline integration

### run_weekly.py / test_run.py

Insert entry timing step after qualitative modifiers (Step 5b), before memo generation (Step 6):

```
Step 5c — Entry timing classification + price targets
  # Compute sector medians for price targets (once, across all scored tickers)
  sector_median_pe = compute per-sector median of trailingPE from all_data
  sector_median_ev_ebitda = compute per-sector median of enterpriseToEbitda
  sector_median_pb = compute per-sector median of priceToBook (financials only)

  For each stock in top 5:
    # Slice per-ticker OHLC from the bulk multi-level DataFrame
    ticker_ohlc = prices[[("High", ticker), ("Low", ticker), ("Close", ticker)]]
    ticker_ohlc.columns = ["High", "Low", "Close"]

    # Entry classification (timing signals)
    entry = classify_entry(ticker, ticker_ohlc)

    # Price target (multiples-based, separate from entry timing)
    info = all_data[ticker].get("info", {})
    sector = info.get("sector", "")
    is_financial = sector in ("Financial Services",)
    target = compute_price_target(
        info, sector_median_pe[sector], score,
        current_price, sector_median_ev_ebitda.get(sector),
        sector_median_pb.get(sector), is_financial
    )

    # Merge entry + target into stock dict
  Update watchlist.parquet
  Merge classification + target data into stock dicts for email/memo
```

### Memo prompt update

Add to each Buy Now memo:

**Price target items:**
- Price target: exact dollar amount, methodology used (PE, EV/EBITDA, or P/B), and implied upside percentage
- The target P/E used and how it compares to the stock's own trailing P/E
- Consensus analyst target for context, with a one-line note if there's meaningful divergence (>20%)
- Explicit note if the 50% cap was applied and what the uncapped math produced
- Condition that would invalidate the target thesis: "if forward EPS estimates fall more than 10% before the position is up 20%, the target needs to be reassessed"

**Stop loss items:**
- Initial stop: exact price
- Trailing stop activation price (entry × 1.10)
- Trailing stop level once active (15% below running high)
- Structural invalidation condition in plain English

The target is "what does right look like?" The stop is "what does wrong look like?" Both belong in the memo before the position is opened.

---

## 6. Config constants

New constants in `config.py`:

```python
# Entry timing thresholds
SMA200_SLOPE_THRESH = 0.001   # +/-0.1% — positive/flat/falling boundary
MAD_LOW = -0.05
MAD_HIGH = 0.10
MAD_PASS = -0.10
RSI_LOW = 35
RSI_HIGH = 65
RSI_OVERBOUGHT = 70
ADX_MIN = 20
ADX_TREND = 30
HIGH_52W_MAX_DIST = 0.20
HIGH_52W_PASS_DIST = 0.35

# Price target — multiples-based
TARGET_PE_BLEND_OWN = 0.60      # weight on stock's own trailing PE
TARGET_PE_BLEND_SECTOR = 0.40   # weight on sector median PE
TARGET_PE_HARD_CAP = 30.0       # max target PE regardless of history
TARGET_UPSIDE_CAP = 0.50        # 50% max implied upside
TARGET_SCORE_TOP_THRESH = 8.0   # score >= 8.0 on 1-10 scale = top tier
TARGET_SCORE_MID_THRESH = 6.5   # score >= 6.5 = second tier
TARGET_SCORE_PREMIUM = 0.10     # +10% PE premium for top tier
TARGET_SCORE_DISCOUNT = 0.10    # -10% PE discount for below mid tier
TARGET_CONSENSUS_DIVERGE = 0.20 # flag if internal > consensus by this much
TARGET_EPS_REVISION_THRESH = 0.10   # recompute target if EPS revised >10%
TARGET_SECTOR_PE_SHIFT_THRESH = 0.15  # recompute if sector PE shifts >15%
FINANCIAL_SECTORS = ("Financial Services",)  # sectors using P/B method

# Stop loss — initial
ATR_STOP_MULT = 2.5
SMA50_STOP_BUFFER = 0.99
INITIAL_STOP_HARD_CAP = 0.15

# Stop loss — trailing
TRAILING_STOP_PCT = 0.15
TRAILING_ACTIVATION_PCT = 0.10
STRUCTURAL_INVALIDATION_DAYS = 2

# Watchlist
WATCHLIST_EXPIRY_WEEKS = 8
WATCHLIST_DROPOUT_WEEKS = 2
WATCHLIST_DROPOUT_RANK = 15
WATCHLIST_PATH = STORAGE_DIR / "watchlist.parquet"
```

**Remove:** `CONVICTION_HIGH` and `CONVICTION_MODERATE`.
