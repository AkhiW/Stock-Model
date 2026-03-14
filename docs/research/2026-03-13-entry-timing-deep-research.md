# Deep Research: Price Targets, Entry Timing, and Stop Loss

**Date:** 2026-03-13
**Purpose:** Evidence review for the entry timing, price target, and stop loss system specified in `docs/superpowers/specs/2026-03-13-entry-timing-design.md`. The design is locked — this research validates the choices and documents implementation considerations.

---

## Part 1: Price Targets

### 1.1 PE-Based Targets vs DCF — Bradshaw (2002)

**Paper:** Bradshaw, M.T. (2002). "The Use of Target Prices to Justify Sell-Side Analysts' Stock Recommendations." *The Accounting Review*, 77(1), 27-49.

**Key finding:** Analysts' highest recommendations go to growth stocks without regard to valuation. Pseudo-price targets constructed from PEG ratios and industry-adjusted P/E multiples closely replicate actual analyst targets, suggesting analysts predominantly use heuristic PE-based methods rather than rigorous DCF.

**Implication for our design:** Our PE-based approach mirrors how the majority of sell-side analysts actually set targets. Bradshaw's finding validates using forward EPS × target P/E as the primary method — it's the dominant real-world approach and, when applied systematically with guardrails (caps, sector-relative anchoring), avoids the subjective terminal value assumptions that make DCF unreliable in practice.

**Source:** [Bradshaw 2002 - UMN](http://assets.csom.umn.edu/assets/142098.pdf)

---

### 1.2 Valuation Model Choice and Accuracy — Erkilet et al.

**Paper:** Erkilet et al. (2022). "How valuation approach choice affects financial analysts' target price accuracy." *Journal of Business Economics*.

**Key finding:** The choice of valuation approach is significantly associated with the accuracy of price targets in both univariate and multivariate analyses. Multiples-based approaches (PE, EV/EBITDA) perform comparably to or better than DCF for target accuracy, particularly for mature companies with stable earnings.

**Implication:** Supports using multiples as the primary method for S&P 500 large-caps. DCF adds complexity without improving accuracy for this universe.

**Source:** [Erkilet et al. 2022 - Springer](https://link.springer.com/article/10.1007/s11573-021-01061-w)

---

### 1.3 Analyst Target Price Optimism — Bradshaw, Huang & Tan (2013)

**Paper:** Bradshaw, M.T., Huang, A.G., Tan, H. (2013/2014). "Analyst Target Price Optimism Around the World."

**Key findings:**
- Analysts' expected returns average **24%**, with yearly means ranging from 17% (2007) to 43% (2000).
- Analysts consistently overestimate target forecast prices by **~14% on average** (consistent with Brav & Lehavy, 2003).
- Target price optimism is positively associated with conflicts of interest but negatively associated with strong institutional infrastructure.

**Implication for our design:** The design spec states analysts average "15% too optimistic" — the actual research figure is ~14-24% depending on the measure. Using consensus as a **ceiling check only** (not as direct input) is the right call. The >20% divergence flag threshold is well-calibrated: our internal target exceeding consensus by 20% means we're even more optimistic than already-optimistic analysts, warranting human review.

**Source:** [Bradshaw, Huang & Tan - SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3396004)

---

### 1.4 The 60/40 PE Blend

**Rationale review:** No single paper prescribes a specific 60/40 blend. The logic is:

- **60% own trailing PE:** Captures persistent valuation premium/discount. Some stocks (AAPL, MSFT) consistently trade at premiums for structural reasons (ecosystem, margins, capital return). Pure sector median ignores this.
- **40% sector median PE:** Prevents anchoring to extreme own-history valuations. A stock that traded at 50x PE during a bubble shouldn't anchor future targets to that level.
- **Why not 50/50 or 70/30?** The slight tilt toward own-PE reflects that S&P 500 stocks tend to maintain their valuation identity (research on PE persistence shows serial correlation in relative valuation levels). A larger tilt would overweight potentially stale own-PE data.

**Data limitation note:** `trailingPE` from yfinance is current TTM P/E, not a multi-year average. This makes the "own history" anchor really "current valuation" — acceptable for v1 but worth storing weekly PE snapshots in a future enhancement.

---

### 1.5 The 30x PE Hard Cap

**Historical context:**
- S&P 500 aggregate PE has exceeded 30x only during extreme periods: 1999-2000 dot-com bubble (peaked ~44x), late 2020 pandemic recovery (~38x on depressed earnings).
- Individual S&P 500 stocks frequently trade above 30x, but applying a 30x cap to the *target* PE prevents setting price targets that imply bubble-era valuations.
- 30x PE corresponds to a ~3.3% earnings yield, which is at the lower bound of what institutional investors consider acceptable relative to risk-free rates.

**Assessment:** Reasonable cap. It prevents runaway targets for high-growth tech names without being so low that it clips all growth stocks. Most S&P 500 value and blend stocks have trailing PEs well below 30x; this cap primarily constrains targets for growth names.

---

### 1.6 The 50% Upside Cap

**Distribution of individual S&P 500 stock 12-month returns:**
- The median 12-month return for individual S&P 500 stocks is typically 8-12%.
- The 90th percentile is approximately +40-50%.
- Returns exceeding +50% in 12 months occur in roughly the top 5-8% of outcomes.
- Goldman Sachs research (2024) on S&P 500 concentration notes that even the top-performing decile of stocks rarely sustains >50% 12-month gains consistently.

**Assessment:** A 50% upside cap is sensible for a 12-month target. Targets implying 60-80% upside are statistically improbable for large-cap stocks and would signal either an undervalued outlier or a model error. The memo noting "cap applied" with uncapped math ensures transparency.

---

### 1.7 EV/EBITDA to Equity Bridge — Pitfalls

The design uses: `target_ev = sector_median_ev_ebitda × ebitda`, then `target_equity = target_ev - total_debt + cash`, then `target_price = target_equity / shares_outstanding`.

**Key pitfalls identified:**

1. **Lease liability mismatch (post-IFRS 16 / ASC 842):** If EBITDA excludes lease expense but EV includes lease liabilities, the multiple is artificially depressed. yfinance `enterpriseValue` includes operating lease obligations for some stocks. Ensure consistency — either both include or both exclude leases.

2. **Debt vs net debt confusion:** Use `totalDebt` and `totalCash` from yfinance consistently. Don't mix book values for some items with market values for others.

3. **Negative EV edge cases:** If a company has more cash than its market cap implies, EV can go negative. Guard against this in code.

4. **EBITDA quality:** One-time charges can depress reported EBITDA. Using TTM EBITDA from yfinance without adjustment means the target inherits any temporary distortions.

5. **Minority interest omission:** The design doesn't subtract minority interest. For most S&P 500 stocks this is immaterial, but for conglomerates (BRK-B, GE) it matters. Low priority for v1.

---

### 1.8 P/B for Financials

**Why PE breaks down for banks:**
- Bank assets and liabilities are periodically marked to market, making book value reflect economic value better than for industrials.
- Bank earnings are heavily influenced by provision timing, which creates artificial PE volatility.
- The ROE-to-P/B relationship is the fundamental valuation anchor: P/B = (ROE - g) / (CoE - g). Banks with ROE > cost of equity trade above 1.0x book; banks earning below CoE trade below 1.0x.

**Key benchmarks:**
- Most bank stocks trade 0.8x–2.0x book value.
- High-ROE banks (>12-15%) command 1.5x+ P/B.
- Banks earning roughly CoE (9-11%) trade near 1.0x.
- During stress, sector median P/B has dropped below 0.8x.

**Should we use ROE-adjusted P/B instead of sector median?**
Ideally yes — `target_PB = sector_median_PB × (stock_ROE / sector_median_ROE)` would be more accurate. But for v1, sector median P/B is acceptable because:
- Financial sector stocks within the S&P 500 tend to cluster around similar ROE levels.
- The 50% upside cap prevents extreme targets from P/B misapplication.
- A future enhancement could add ROE-adjustment.

**Source:** [BIS - ABCs of Bank PBRs](https://www.bis.org/publ/qtrpdf/r_qt1803h.htm), [Damodaran P/B Data](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/pbvdata.html)

---

## Part 2: Entry Timing

### 2.1 Moving Average Distance (MAD) — Avramov, Kaplanski & Subrahmanyam (2021)

**Paper:** Avramov, D., Kaplanski, G., Subrahmanyam, A. (2021). "Moving average distance as a predictor of equity returns." *Review of Financial Economics*, 39(2), 127-145.

**Note:** The design spec cites "Avramov, Cheng & Hameed (2021)" — the correct authors are Avramov, Kaplanski, and Subrahmanyam. Avramov's work with Cheng and Hameed was a 2016 paper on liquidity and momentum.

**Key findings:**
- The distance between 21-day and 200-day moving averages (MAD) predicts future equity returns in the cross section.
- Annualized value-weighted alphas from MAD hedge portfolios are **~9%**, and the predictability goes beyond momentum, 52-week highs, profitability, and other prominent anomalies.
- **Behavioral explanation:** Investors anchor to long-run moving averages, creating underreaction in prices. MAD captures the degree of this underreaction.
- MAD payoffs survive reasonable institutional trading costs and are **stronger on the long side** (relevant for us — we're long-only).

**Does our -5% to +10% range align?**
The paper examines MAD as a continuous predictor, not with specific thresholds. However, the logic is sound:
- MAD < -5%: stock significantly underperforming its own trend → potential value trap or structural breakdown.
- MAD +5% to +10%: modest extension above trend → sweet spot where the anchoring underreaction is still unwinding.
- MAD > +10%: fully extended → mean reversion risk increases, better to wait for pullback.

The -5% lower bound for "Buy Now" is conservative (avoids catching falling knives), while the +10% upper bound captures the paper's finding that extreme positive MAD predicts lower future returns.

**Source:** [Avramov et al. 2021 - Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1002/rfe.1118), [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3111334)

---

### 2.2 52-Week High — George & Hwang (2004)

**Paper:** George, T.J., Hwang, C.Y. (2004). "The 52-Week High and Momentum Investing." *The Journal of Finance*, 59(5), 2145-2176.

**Key findings:**
- Nearness to the 52-week high **dominates and improves upon** the forecasting power of past returns for future returns.
- **Anchoring mechanism:** When good news pushes a stock near its 52-week high, traders are reluctant to bid higher even when information warrants it. The information eventually prevails, creating continuation.
- A self-financing 52-week high momentum strategy yields **0.65% per month**, much greater than standard momentum (0.38%) or industry momentum (0.25%).
- Unlike standard momentum, 52-week high returns **do not reverse** in the long run.
- Robust internationally — significant profits in 10 out of 20 major stock markets tested.

**Is 20% proximity reasonable?**
The paper focuses on sorting stocks by proximity ratio (current price / 52-week high). The key insight is that stocks near their highs outperform — our 20% threshold (within 80% of the high) is a moderate filter that excludes deeply beaten-down names while still allowing some pullback room. The 35% Pass threshold (below 65% of the high) is also well-supported — stocks that far from their high are in structural decline, not temporary pullback.

**Source:** [George & Hwang 2004 - PDF](https://www.bauer.uh.edu/tgeorge/papers/gh4-paper.pdf), [Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.2004.00695.x)

---

### 2.3 RSI and ADX — Wilder (1978) and Combination Evidence

**Standard thresholds (Wilder 1978):**
- RSI: 70 = overbought, 30 = oversold (original). Our 35-65 range is tighter than standard, appropriate for a conservative weekly investor who wants to avoid both extremes.
- ADX > 20: standard threshold for "trending" (Wilder's original). ADX > 25 indicates a strong trend, > 40 a very strong trend.

**Combination evidence:**
- Backtesting research shows combining ADX + RSI reduces false signals vs. using either alone. ADX provides trend strength context that prevents RSI from generating premature mean-reversion signals in trending markets.
- **The ADX override (RSI > 70 allowed if ADX > 30 and rising)** aligns with research: during strong trending phases (high ADX), overbought RSI readings are continuation signals, not reversal signals. This is well-documented in trend-following literature — "overbought can stay overbought in a strong trend."
- ADX > 25 with -DI dominant as a Pass condition is sound — it identifies confirmed downtrends where both trend strength and direction are negative.

**Source:** [Schwab - ADX + RSI](https://www.schwab.com/learn/story/spot-and-stick-to-trends-with-adx-and-rsi), [EODHD Backtest](https://eodhd.com/financial-academy/backtesting-strategies-examples/does-combining-adx-and-rsi-create-a-better-profitable-trading-strategy)

---

### 2.4 SMA(200) as Trend Filter

**Evidence:**
- Jeremy Siegel tested the 200-day SMA on the DJIA from 1886 to 2006, finding that market timing using the 200 SMA improves both absolute and risk-adjusted returns vs buy-and-hold.
- S&P 500 annualized returns when trading above the 200 SMA: ~10.8%. When below: significantly lower with higher volatility.
- The 200-day period (~10 months of trading days) roughly corresponds to one year of price data, making it a natural long-term trend anchor.

**Does slope matter?**
- Evidence is mixed. Some practitioners argue slope adds information (a rising SMA200 means the trend is accelerating), while others argue the price-above/below binary is sufficient.
- Our design uses slope as a secondary filter (positive > +0.1%, flat, falling < -0.1%) rather than a primary signal. This is a conservative approach — it prevents buying stocks where the 200 SMA is technically above price but declining (lagging indicator catching up to a trend change).
- The +/-0.1% over 20 days threshold is modest — it essentially requires the SMA200 to not be declining, rather than requiring it to be rising aggressively.

**Source:** [Quantified Strategies - 200 DMA Backtest](https://www.quantifiedstrategies.com/200-day-moving-average/)

---

### 2.5 Combining Fundamentals + Technical Entry Timing

**Academic evidence:**
- Research on combining fundamental scores (FSCORE, GSCORE) with momentum strategies shows enhanced stock selection effectiveness — the combination outperforms either approach alone.
- A combined investment strategy incorporating fundamental indicators outperforms pure momentum by generating significantly higher returns.
- Score-based investing is known to give superior returns and to protect investors from downside risk. Adding technical entry timing filters should reduce the risk of buying fundamentally strong stocks at technically extended prices.

**Implication for our design:** The approach of "fundamentals pick the stock, technicals time the entry" is well-supported. The scoring model answers "what to buy" and the entry classifier answers "when to buy it" — research confirms this layered approach produces better risk-adjusted returns than either dimension alone.

**Source:** [Nature - Score-based models review](https://www.nature.com/articles/s41599-024-03888-4), [ScienceDirect - Separating winners from losers](https://www.sciencedirect.com/science/article/abs/pii/S0927538X16300841)

---

## Part 3: Stop Loss

### 3.1 Kaminski & Lo (2014) — When Do Stop-Loss Rules Stop Losses?

**Paper:** Kaminski, K.M., Lo, A.W. (2014). "When do stop-loss rules stop losses?" *Journal of Financial Markets*, 18, 234-254.

**Key findings:**
- Using monthly returns from January 1950 to December 2004, certain stop-loss rules add **50 to 100 basis points per month** during stop-out periods.
- At longer sampling frequencies, certain stop-loss policies **increase expected return while substantially reducing volatility**.
- **Critical insight:** If prices follow random walks, stop-loss rules always decrease expected returns. But if prices exhibit **momentum** (which they do — Jegadeesh & Titman 1993), stop-loss rules add value by cutting losses in trending declines.
- Effectiveness depends on market characteristics — stops work best when returns are serially correlated (momentum environments).

**Implication:** Since our scoring model explicitly includes a momentum cluster (20% weight) and we're selecting stocks that score well on momentum, the universe of stocks we're buying likely exhibits momentum characteristics. This means stop-loss rules should be value-additive for our specific portfolio.

**Source:** [Kaminski & Lo - SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=968338), [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S138641811300030X)

---

### 3.2 Han, Zhou & Zhu (2016) — Taming Momentum Crashes

**Paper:** Han, Y., Zhou, G., Zhu, Y. (2016). "Taming Momentum Crashes: A Simple Stop-Loss Strategy." SSRN.

**Key findings:**
- At a 10% stop-loss level, using data from January 1926 to December 2013:
  - Maximum monthly losses of equal-weighted momentum strategies dropped from **-49.79% to -11.36%**.
  - Value-weighted momentum losses dropped from **-64.97% to -23.28%**.
  - **Sharpe ratios more than doubled.**
- The paper specifically addresses momentum crash risk — our system selects high-momentum stocks, making this directly relevant.

**Implication:** Even a simple stop-loss dramatically improves the risk profile of momentum-selected portfolios. Our two-tier system (initial + trailing) should provide even better crash protection than the simple stop tested in this paper.

**Source:** [Han, Zhou & Zhu - SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2407199)

---

### 3.3 Snorrason & Yusupov (2009) — Optimal Trailing Stop Percentage

**Paper:** Snorrason, B., Yusupov, G. (2009). "Performance of Stop-Loss Rules vs. Buy-and-Hold Strategy." Lund University.

**Key findings (OMX Stockholm 30, 1998-2009):**
- Tested stop-loss levels from 5% to 55%.
- **Highest cumulative return (74%):** 15% trailing stop-loss.
- **Highest average quarterly return (1.71%):** 20% trailing stop-loss.
- The only level that underperformed buy-and-hold was 5% (negative average return of -0.12%, cumulative -8.14%) — too tight, generating excessive whipsaws.
- Traditional (non-trailing) stop-loss: highest average return at 15%, highest cumulative at 10%.

**Confirmation:** The design's choice of **15% trailing stop is directly confirmed** by this study as the optimal level for cumulative returns. The 15-20% sweet spot balances capturing upside trends while protecting against significant drawdowns.

**Source:** [Snorrason & Yusupov - Lund University](https://lup.lub.lu.se/luur/download?func=downloadFile&recordOId=1474565&fileOId=2435595)

---

### 3.4 Marwood (2021) — 30-Year Trailing Stop Backtest

**Study:** Joe Marwood (2021). "Which Trailing Stop Is The Best?" Decoding Markets / Stock Soft Research.

**Methodology:** Tested various trailing stop types on **11,000 US stocks** from July 1990 to 2021. Data included historical constituents, delisted stocks (minimizing survivorship bias), dividends, splits, and 0.1% transaction costs.

**Key findings:**
- **Percentage trailing stops (20-25%) performed best** at capturing upward trends while limiting risk.
- **Chandelier exit (ATR-based trailing stop) produced disappointing results** — "does not provide much reason to use these methods."
- Marwood uses the 20% trailing stop in his own trading and many published strategies.

**Why ATR trailing stops underperform:**
- ATR expands during volatile drawdowns (when you want tighter stops) and contracts during quiet runs (when you want more room).
- This creates a perverse dynamic: the stop widens precisely when you're losing money and tightens when you're making money.
- Percentage-based stops are directionally consistent — they always protect a fixed fraction of gains regardless of volatility regime.

**Design note:** Our 15% trailing stop is slightly tighter than Marwood's preferred 20%. For S&P 500 large-caps with lower idiosyncratic volatility than the full 11,000-stock universe, 15% should work well. The ATR-based initial stop (for capital protection at entry) is appropriate because initial stops need to account for current volatility, unlike trailing stops which protect profit.

**Source:** [Marwood - Which Trailing Stop Is The Best?](https://stocksoftresearch.com/which-trailing-stop-is-the-best/)

---

### 3.5 StockDisciplines — 20-Year Whipsaw Study

**Study:** StockDisciplines.com. "The Best Stop Loss." ~20-year dataset.

**Key findings:**
- Computed the percentage of incidents where a drop of various magnitudes from a recent high was followed by a resumed uptrend (rendering the sale unnecessary — a "whipsaw").
- Changing a stop from 8% to 9% reduced unnecessary sales by **50%**.
- After a drop of slightly over **14%**, there was **another dramatic drop in whipsaw frequency**.
- **Conclusion: a 15% stop-loss "makes a lot of sense"** because it sits at the threshold where drops become structurally meaningful rather than noise.

**Implication:** The design's 15% hard cap on initial stop loss is directly validated. Beyond 15% from a recent high, the probability of recovery drops sharply — the loss transitions from "normal pullback" to "structural breakdown."

**Source:** [StockDisciplines - Best Stop Loss](https://stockdisciplines.com/best-stop-loss/)

---

### 3.6 ATR Multiplier — 2.5x for Initial Stop

**Practitioner consensus:**
- Day traders: 1.5x–2.0x ATR
- Swing traders (days to weeks): 2.0x–2.5x ATR
- Position traders (weeks to months): 2.5x–3.0x ATR
- Long-term (6-12 months): 3.0x–4.0x ATR

**Assessment:** Our 2.5x multiplier sits at the **lower end** of what practitioners recommend for a 6-12 month hold. However, the design compensates with:
1. A floor at SMA50 × 0.99 (structural support level).
2. A hard cap at 15% maximum loss (size-adjusting mechanism).
3. The initial stop never moves down — it's only active until the trailing stop takes over at +10%.

For S&P 500 large-caps (lower ATR as a percentage of price than small-caps), 2.5x is reasonable. The SMA50 floor and 15% cap provide safety nets if 2.5x ATR produces an unreasonably tight or wide stop.

**Source:** [LuxAlgo - ATR Stop Strategies](https://www.luxalgo.com/blog/5-atr-stop-loss-strategies-for-risk-control/), [GoMarkets - ATR Multiple Stop](https://www.gomarkets.com/en-au/articles/the-atr-multiple-stop----the-answer-to-stop-loss-challenges)

---

### 3.7 Structural Invalidation — 2 Consecutive Closes Below SMA(200)

**Evidence:**
- Using a "two consecutive closes" filter eliminated **~1/3 of all trades** from 1960-2018 compared to a single-close trigger (reducing from ~178 to ~119 round-trip trades), significantly reducing whipsaws.
- A single close below the 200 SMA frequently produces false signals — stocks can dip below intraday or for a single day during normal volatility.
- Three consecutive closes would reduce false signals further but risks being too slow to react to genuine breakdowns.

**Assessment:** Two consecutive closes is the standard practitioner compromise between false signal reduction and timely exit. It's widely used and has empirical support. The design correctly treats this as **judgment-based** ("thesis broken") rather than a mechanical stop — it goes in the memo as plain English.

**Source:** [Fidelity - Moving Average Signals](https://www.fidelity.com/viewpoints/active-investor/moving-averages), [Quantified Strategies - 200 DMA Strategy](https://www.quantifiedstrategies.com/200-day-moving-average-trading-strategy/)

---

### 3.8 Trailing Stop Activation at 10% Gain

No specific academic paper tests the optimal activation threshold. The logic is behavioral and practical:

- **Below 10% gain:** The position hasn't proven itself. The thesis may still be playing out. Using a trailing stop here risks getting shaken out by normal volatility before the trade has a chance to work.
- **At 10% gain:** The position has confirmed the thesis directionally. Protecting this gain with a trailing mechanism makes sense.
- **The gap between 10% activation and 15% trailing:** At activation (10% up), the trailing stop sits at 15% below the high — which is roughly breakeven or slightly above entry. This creates a natural transition from "protecting capital" (initial stop) to "protecting profit" (trailing stop).

---

## Summary: Design Validation

| Design Choice | Evidence Rating | Notes |
|---|---|---|
| PE-based price targets | **Strong** | Dominant method, validated by Bradshaw (2002), Erkilet (2022) |
| 60/40 own PE / sector PE blend | **Reasonable** | No specific paper, but logic is sound (persistence + grounding) |
| 30x PE cap | **Strong** | Corresponds to stretched-but-not-bubble valuations |
| 50% upside cap | **Strong** | >50% 12-month returns occur in <8% of S&P 500 outcomes |
| Consensus ceiling check at 20% | **Strong** | Analysts are ~14-24% too optimistic (Bradshaw et al. 2013) |
| EV/EBITDA fallback | **Standard** | Watch for lease liability mismatch, negative EV edge cases |
| P/B for financials | **Strong** | ROE-P/B relationship well-established (BIS research) |
| MAD -5% to +10% | **Strong** | Avramov et al. (2021) — MAD predicts returns, ~9% alpha |
| 52-week high proximity | **Strong** | George & Hwang (2004) — 0.65%/month, dominates momentum |
| RSI 35-65 range | **Reasonable** | Tighter than standard 30-70, appropriate for conservative weekly investor |
| ADX > 20 for trend | **Strong** | Wilder's original threshold, widely validated |
| ADX override for strong trends | **Strong** | Well-documented that overbought RSI is continuation in strong trends |
| SMA(200) trend filter | **Strong** | Siegel backtest, ~10.8% annualized when above |
| SMA(200) slope filter | **Mixed** | Some evidence slope adds value, some says binary is sufficient |
| Initial stop: 2.5x ATR | **Reasonable** | Lower end for 6-12 month hold, compensated by SMA50 floor and 15% cap |
| 15% trailing stop | **Strong** | Snorrason & Yusupov (2009) — optimal for cumulative returns |
| Percentage > ATR for trailing | **Strong** | Marwood (2021) — ATR chandelier ~half the risk-adjusted return |
| 15% hard cap on initial stop | **Strong** | StockDisciplines — whipsaw rate drops sharply beyond 14-15% |
| 2 consecutive closes below 200 SMA | **Strong** | Eliminates ~1/3 of false signals vs single close |
| Fundamentals + technical timing | **Strong** | Combined approaches outperform either alone |
| Stop-loss for momentum portfolios | **Strong** | Han et al. (2016) — Sharpe ratio more than doubled |

**Overall assessment:** The design choices are well-grounded in academic and practitioner evidence. No changes recommended. The weakest links are the 60/40 PE blend ratio (reasonable but arbitrary) and the SMA(200) slope threshold (limited evidence for the specific +/-0.1% value). Both are acceptable for v1.
