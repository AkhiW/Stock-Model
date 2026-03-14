from __future__ import annotations

"""End-to-end test: run 10 stocks through the full pipeline.

Fetches live data, scores, classifies entry timing, computes price targets,
stop loss, and position sizing. Prints a summary table.
"""

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")
logger = logging.getLogger(__name__)

TEST_TICKERS = ["AAPL", "MSFT", "JPM", "UNH", "CAT", "XOM", "LLY", "NVDA", "PG", "META"]


def main():
    from data.fetcher import fetch_prices, fetch_fundamentals
    from scoring.scorer import build_sector_data, score_all_tickers, select_top_n
    from scoring.macro import get_macro_weights
    from scoring.entry_signals import classify_entry, compute_price_target
    from scoring.position_sizing import compute_position_sizes
    from config import BASE_WEIGHTS, FINANCIAL_SECTORS

    # ------------------------------------------------------------------
    # Step 1: Fetch OHLC prices
    # ------------------------------------------------------------------
    logger.info("Fetching OHLC prices for %d tickers...", len(TEST_TICKERS))
    prices = fetch_prices(TEST_TICKERS)
    logger.info("Prices: %d rows, MultiIndex=%s", len(prices), isinstance(prices.columns, pd.MultiIndex))

    # ------------------------------------------------------------------
    # Step 2: Fetch fundamentals
    # ------------------------------------------------------------------
    logger.info("Fetching fundamentals...")
    all_data = {}
    for ticker in TEST_TICKERS:
        try:
            data = fetch_fundamentals(ticker)
            all_data[ticker] = data
            logger.info("  %s OK", ticker)
        except Exception as e:
            logger.error("  %s FAILED: %s", ticker, e)

    # ------------------------------------------------------------------
    # Step 3: Macro overlay
    # ------------------------------------------------------------------
    logger.info("Computing macro overlay...")
    try:
        weights, regime = get_macro_weights()
    except Exception as e:
        logger.warning("Macro overlay failed: %s. Using base weights.", e)
        weights = BASE_WEIGHTS
        regime = "normal"
    logger.info("Regime: %s", regime)

    # ------------------------------------------------------------------
    # Step 4: Score all tickers via the real scorer
    # ------------------------------------------------------------------
    logger.info("Scoring all tickers...")
    scores_df = score_all_tickers(TEST_TICKERS, all_data, prices, weights)
    logger.info("Scored %d tickers.", len(scores_df.dropna(subset=["final_score"])))

    # ------------------------------------------------------------------
    # Step 5: Select top N and build stock dicts
    # ------------------------------------------------------------------
    sector_data = build_sector_data(list(all_data.keys()), all_data, prices)
    top_n = select_top_n(scores_df, all_data, sector_data, prices, weights, regime, n=10)

    # ------------------------------------------------------------------
    # Step 6: Entry timing + price targets
    # ------------------------------------------------------------------
    logger.info("Classifying entry timing and computing price targets...")

    # Compute sector medians
    sector_vals = {}
    for t, d in all_data.items():
        info = d.get("info", {})
        sector = info.get("sector", "Unknown")
        sector_vals.setdefault(sector, {"pe": [], "ev_ebitda": [], "pb": []})
        pe = info.get("trailingPE")
        if pe and 0 < pe < 200:
            sector_vals[sector]["pe"].append(pe)
        ev = info.get("enterpriseToEbitda")
        if ev and 0 < ev < 100:
            sector_vals[sector]["ev_ebitda"].append(ev)
        pb = info.get("priceToBook")
        if pb and 0 < pb < 50:
            sector_vals[sector]["pb"].append(pb)

    import statistics
    sector_medians = {}
    for sector, vals in sector_vals.items():
        sector_medians[sector] = {
            k: statistics.median(v) if v else None for k, v in vals.items()
        }

    for stock in top_n:
        ticker = stock["ticker"]
        info = all_data.get(ticker, {}).get("info", {})
        sector = stock.get("sector", "Unknown")

        # Extract OHLC
        ticker_ohlc = pd.DataFrame()
        if isinstance(prices.columns, pd.MultiIndex):
            cols = {}
            for metric in ["High", "Low", "Close"]:
                if (metric, ticker) in prices.columns:
                    cols[metric] = prices[(metric, ticker)]
            if cols:
                ticker_ohlc = pd.DataFrame(cols).dropna()

        # Entry classification
        entry = classify_entry(ticker, ticker_ohlc)
        stock.update(entry)

        # Price target
        current_price = entry["indicators"].get("price", 0) if isinstance(entry.get("indicators"), dict) else 0
        is_financial = sector in FINANCIAL_SECTORS
        sm = sector_medians.get(sector, {})
        pt = compute_price_target(
            info, sm.get("pe", 20.0), stock.get("final_score", 7.0),
            current_price, sm.get("ev_ebitda"), sm.get("pb"), is_financial,
        )
        stock["price_target"] = pt

    # ------------------------------------------------------------------
    # Step 7: Position sizing
    # ------------------------------------------------------------------
    logger.info("Computing position sizes...")
    sizing_input = [{
        "ticker": s["ticker"],
        "score": s.get("final_score", 7.0),
        "classification": s.get("classification", "Watch Zone"),
        "entry_price": s.get("indicators", {}).get("price", 0),
        "initial_stop": s.get("initial_stop", 0),
        "initial_stop_flag": s.get("initial_stop_flag"),
        "sector": s.get("sector", "Unknown"),
    } for s in top_n]

    position_sizes = compute_position_sizes(sizing_input, portfolio_value=50000, macro_regime=regime)
    sizing_map = {s["ticker"]: s for s in position_sizes}

    # ------------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print(f"FULL PIPELINE TEST — {len(top_n)} STOCKS | Regime: {regime}")
    print("=" * 100)

    for i, stock in enumerate(top_n, 1):
        ticker = stock["ticker"]
        ps = sizing_map.get(ticker, {})
        pt = stock.get("price_target", {})
        ind = stock.get("indicators", {})
        cls = stock.get("classification", "?")

        if cls == "Buy Now":
            cls_marker = "[BUY NOW]"
        elif cls == "Watch Zone":
            cls_marker = "[WATCH]  "
        else:
            cls_marker = "[PASS]   "

        print(f"\n{'─' * 100}")
        print(f"  #{i}  {ticker:<6} {stock.get('sector', '?'):<25} "
              f"Score: {stock.get('final_score', 0):.2f}  {cls_marker}")
        print(f"{'─' * 100}")

        # Cluster scores
        cs = stock.get("cluster_scores", {})
        parts = []
        for name, val in cs.items():
            parts.append(f"{name}={val:.1f}" if val is not None else f"{name}=N/A")
        print(f"  Clusters: {', '.join(parts)}")

        # Technical indicators
        if isinstance(ind, dict) and "price" in ind:
            print(f"  Price: ${ind['price']:.2f}  SMA200: ${ind.get('sma200', 0):.2f}  "
                  f"RSI: {ind.get('rsi', 0):.1f}  ADX: {ind.get('adx', 0):.1f}  "
                  f"MAD: {ind.get('mad', 0):.2%}  ATR: ${ind.get('atr14', 0):.2f}")

        # Reason
        if cls == "Watch Zone" and stock.get("watch_reason"):
            print(f"  Watch reason: {stock['watch_reason']}")
            if stock.get("entry_range"):
                print(f"  Entry range: ${stock['entry_range'][0]:.2f} - ${stock['entry_range'][1]:.2f}")
        elif cls == "Pass" and stock.get("pass_reason"):
            print(f"  Pass reason: {stock['pass_reason']}")

        # Price target
        if pt.get("target_price"):
            cap_note = " (50% CAP)" if pt.get("cap_applied") else ""
            print(f"  Price Target: ${pt['target_price']:.2f} (+{pt['upside_pct']:.1f}%) "
                  f"via {pt['method']}{cap_note}")
            if pt.get("target_pe_used"):
                print(f"  Target PE: {pt['target_pe_used']:.1f}x  "
                      f"Consensus: ${pt.get('consensus_target', 'N/A')}")
            if pt.get("consensus_flag"):
                print(f"  >> {pt['consensus_flag']}")
            if pt.get("cap_applied") and pt.get("uncapped_target"):
                print(f"  Uncapped target: ${pt['uncapped_target']:.2f}")
        elif pt.get("warning"):
            print(f"  Price Target: N/A — {pt['warning']}")

        # Stop loss
        if stock.get("initial_stop") and stock.get("initial_stop") > 0:
            current = ind.get("price", 0) if isinstance(ind, dict) else 0
            stop_dist = (current - stock["initial_stop"]) / current * 100 if current > 0 else 0
            flag = f"  >> {stock['initial_stop_flag']}" if stock.get("initial_stop_flag") else ""
            print(f"  Initial Stop: ${stock['initial_stop']:.2f} (-{stop_dist:.1f}%){flag}")
            print(f"  Trailing activates at: ${stock.get('trailing_activation_price', 0):.2f} (entry +10%)")

        # Position sizing
        if ps.get("shares", 0) > 0:
            print(f"  Position: {ps['shares']} shares = ${ps['position_dollars']:,.0f} "
                  f"({ps['position_pct']:.1%} of $50K)  "
                  f"Risk: ${ps['dollar_at_risk']:,.0f} ({ps['risk_pct_used']:.1%})")
            if ps.get("wide_stop_scaling"):
                print(f"  >> WIDE STOP scaling applied (65% initial entry)")
        elif cls == "Buy Now":
            print(f"  Position: $0 (capped by portfolio constraints)")
        else:
            print(f"  Position: $0 (not Buy Now)")

    # Summary
    buy_now = [s for s in top_n if s.get("classification") == "Buy Now"]
    watch = [s for s in top_n if s.get("classification") == "Watch Zone"]
    passes = [s for s in top_n if s.get("classification") == "Pass"]
    total_invested = sum(sizing_map.get(s["ticker"], {}).get("position_dollars", 0) for s in top_n)
    total_risk = sum(sizing_map.get(s["ticker"], {}).get("dollar_at_risk", 0) for s in top_n)

    print(f"\n{'=' * 100}")
    print(f"SUMMARY")
    print(f"{'=' * 100}")
    print(f"  Buy Now: {len(buy_now)}  |  Watch Zone: {len(watch)}  |  Pass: {len(passes)}")
    print(f"  Total invested: ${total_invested:,.0f} / $50,000 ({total_invested/50000:.1%})")
    print(f"  Total $ at risk: ${total_risk:,.0f} ({total_risk/50000:.1%} of portfolio)")
    print(f"  Cash reserve: ${50000 - total_invested:,.0f}")
    print(f"  Regime: {regime}")
    print(f"{'=' * 100}\n")


if __name__ == "__main__":
    main()
