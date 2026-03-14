# Position Sizing Deep Research — March 14, 2026

Research into optimal position sizing parameters for a concentrated 5-stock S&P 500 portfolio on a $25K paper trading account using Van Tharp's percent-risk model.

---

## Key Findings and Changes Made

### Parameters Changed

| Parameter | Before | After | Evidence |
|---|---|---|---|
| Risk per trade (score >= 8.0) | 2.0% | 1.5% | 2% is for diversified (20+) portfolios. With 5 stocks all hitting stops, old params = 10% loss (zero margin). Reduced to 7.5% max simultaneous loss. |
| Risk per trade (score 7.0-7.9) | 1.5% | 1.0% | Proportional reduction for concentrated portfolio. |
| Risk per trade (score < 7.0) | 1.0% | 0.75% | Proportional reduction. Practitioners recommend 0.5-1.0% for small concentrated accounts. |
| ATR multiplier (initial stop) | 2.5x | 3.0x | Wilder (1978) originally recommended 3x ATR(14). 2.5x slightly tight for weekly monitoring cadence (closer to position trading = 3-4x range). SMA50 floor + 15% hard cap prevent over-widening. |
| Credit stress exposure cap | 50% | 55% | Most tactical models reduce by 15-25 percentage points from normal (80% → 55-65%). 50% too aggressive — can lock in losses. Our dual trigger (80th pct + 100bps/3mo) reduces false positives. |

### Parameters Validated (Kept)

| Parameter | Value | Evidence |
|---|---|---|
| Trailing stop | 15% | Marwood (2021): tested 11,000 US stocks over 30 years, 15-25% percentage trailing stops outperformed ATR-based. OMX Stockholm study confirmed. |
| Max position | 25% | Matches IRS concentration ceiling. For 5 stocks, 20% = equal weight, 25% allows modest conviction overweight. |
| Min position | 10% | $2,500 minimum on $25K prevents sub-scale positions. Adequate for S&P 500 liquidity. |
| Sector cap | 40% | Effectively limits 2 stocks per sector. Lower would force passing on high-scoring stocks unnecessarily. |
| Portfolio heat cap | 10% | With reduced risk per trade (5 × 1.5% = 7.5% typical), now has headroom instead of being exactly full. |
| Normal exposure | 80% | Standard. 20% cash = dry powder. |
| PMI falling exposure | 65% | Reasonable middle ground. |
| Wide stop split | 65/35 | Bandy (2009) found scaling in lowers total returns, but psychological benefit of reduced initial risk is significant. Pragmatic compromise. |
| Min portfolio ($25K) | $25K | Adequate for S&P 500 stocks with zero-commission trading. |

### New Rules Added

1. **Trim trigger**: If any position exceeds 30% of portfolio due to appreciation, trim to 25%. Previously no upside concentration cap existed — trailing stop handled downside but nothing prevented a winner from becoming 40%+ of portfolio.

2. **Add-to-position rule**: Only add to an existing position if it still scores in the top 5 AND entry timing classification is still Buy Now. Prevents averaging into degrading positions.

---

## Research Details

### Van Tharp Percent-Risk Model Validation

The percent-risk model is the correct framework for this system. Key evidence:
- Brinson et al. (1991, Journal of Finance): position sizing accounts for 91% of variability in portfolio performance across 82 institutional managers.
- Vince (1990): fixed fractional methods provide more stable equity curves with lower volatility than Kelly betting.
- Kelly Criterion rejected: edge estimation is intractable for a weekly stock-scoring system. Half-Kelly captures ~75% of optimal growth with ~50% less drawdown, but requires accurate edge estimates.
- Equal-weight rejected: ignores conviction differences and volatility differences across stocks.

### Risk Per Trade (Concentrated Portfolio)

- The 1-2% rule originates from diversified portfolio literature (20+ positions).
- With 5 positions at 2% risk each, maximum simultaneous loss is 10% — equal to the entire portfolio heat cap. No margin for error.
- Practitioners recommend 0.5-1.5% risk per trade for concentrated portfolios (5 positions).
- For accounts under $50K, 0.5-1.0% risk per trade is frequently recommended.
- New values (1.5/1.0/0.75%) give max simultaneous loss of ~7.5%, providing breathing room.

### ATR Multiplier

- J. Welles Wilder (1978) originally recommended 3x ATR(14) as the standard stop distance.
- Research shows 2x ATR reduces max drawdowns ~32% vs static stops, but increases stop-out frequency.
- General guidance: 1.5-2x for day trading, 2-3x for swing trading, 3-4x for position trading.
- Weekly monitoring cadence is closer to position trading → 3x is more appropriate.
- The "Chandelier Exit" (Chuck LeBeau) uses 3x ATR from highest high.
- Our SMA50 floor and 15% hard cap provide adequate guardrails against over-widening.

### Trailing Stop (15%)

- Marwood (2021, Decoding Markets): tested various trailing stops on 11,000 US stocks from July 1990 using survivorship-bias-free Norgate data. Percentage-based trailing stops (15-25%) outperformed ATR-based.
- OMX Stockholm 30 study: 15% and 20% trailing stops significantly outperformed buy-and-hold over 11 years (dot-com crash + 2008 crisis).
- Kaminski and Lo (2008): 10% fixed stop-loss added 50-100bps/month during stop-out periods over 54 years.
- 15% is at the tighter end of the evidence-supported 15-25% range but appropriate for weekly monitoring.

### Credit Stress Exposure

- Most tactical asset allocation models reduce equity exposure by 15-25 percentage points during stress, not by half.
- Neuberger Berman: sharp HY spread increases precede recessions, cyclical sectors perform worst.
- J.P. Morgan (2020): contingent claims frameworks adjusting exposure based on macro regimes add value during stress.
- Our dual trigger (80th percentile + 100bps/3mo) has low false-positive rate, which mitigates the risk of whipsaw, supporting a slightly higher exposure than 50%.

### Position Management (New Rules)

- Band-based rebalancing (rebalance when allocation drifts >5-10% from target) outperforms calendar-based.
- Institutional practice: trim positions exceeding 12% of portfolio back to 8%. For our 25% cap, trimming at 30% back to 25% is proportionally equivalent.
- Never average down on losers in a systematic strategy — only add to winners that still score well.

---

## Sources

1. Wilder, J.W. (1978). New Concepts in Technical Trading Systems.
2. Marwood, J. (2021). "Which Trailing Stop Is Best?" Decoding Markets / stocksoftresearch.com.
3. Brinson, G.P. et al. (1991). "Determinants of Portfolio Performance II." Journal of Finance.
4. Vince, R. (1990). Portfolio Management Formulas.
5. Kaminski, K. & Lo, A. (2008). "When Do Stop-Loss Rules Stop Losses?" SSRN/Journal of Financial Markets.
6. Bandy, H. (2009). "Scaling In as Entry Technique." Active Trader Magazine.
7. Rotando, L. & Thorp, E. (1992). Kelly Criterion practical applications.
8. Van Tharp Institute. Position sizing strategies and risk management.
9. arXiv 2503.11499. Tactical Asset Allocation with Macro Regime Detection.
10. Neuberger Berman. Credit Spreads and Equity Positioning.
