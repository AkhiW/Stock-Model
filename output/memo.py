from __future__ import annotations

# output/memo.py — generate analyst memos for the top 5 stocks via Claude API.
#
# Public function:
#   generate_memos(top5: list[dict]) -> list[dict]
#
# Guardrails (enforced before every API call):
#   - Monthly spend tracked in storage/api_usage.json.
#   - Hard abort if cumulative monthly spend would exceed CLAUDE_MONTHLY_BUDGET_USD ($5).
#   - Warning logged when spend exceeds CLAUDE_WARN_BUDGET_USD ($4).
#   - Each call capped at CLAUDE_MAX_TOKENS_PER_MEMO (600) output tokens.
#   - Pricing constants in config.py — update if Anthropic changes rates.

import json
import logging
from datetime import datetime, timezone
from typing import Any

from anthropic import Anthropic

from config import (
    CLAUDE_INPUT_PRICE_PER_M,
    CLAUDE_MAX_TOKENS_PER_MEMO,
    CLAUDE_MODEL,
    CLAUDE_MONTHLY_BUDGET_USD,
    CLAUDE_OUTPUT_PRICE_PER_M,
    CLAUDE_WARN_BUDGET_USD,
    MEMO_MAX_PARAGRAPHS,
    STORAGE_DIR,
)

logger = logging.getLogger(__name__)

_USAGE_FILE = STORAGE_DIR / "api_usage.json"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_memos(top5: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate analyst memos for each of the top 5 scored stocks.

    Calls the Claude API once per stock. Skips remaining stocks if monthly
    budget is exhausted mid-run.

    Args:
        top5: List of dicts from scorer.select_top5(). Each must contain
              ticker, company_name, sector, final_score, rank,
              cluster_scores, cluster_weights, macro_regime, raw_metrics.

    Returns:
        List of dicts with keys:
            ticker     — stock symbol
            memo_text  — full memo string (or error message if call failed)
            input_tokens, output_tokens, cost_usd — for the record
    """
    client   = Anthropic()   # Reads ANTHROPIC_API_KEY from environment.
    usage    = _load_usage()
    results: list[dict[str, Any]] = []

    for stock in top5:
        ticker = stock["ticker"]

        # --- Pre-call budget check ---
        current_spend = _monthly_spend(usage)
        if current_spend >= CLAUDE_MONTHLY_BUDGET_USD:
            logger.error(
                "Monthly budget cap reached ($%.2f). Skipping memo for %s and all remaining.",
                current_spend, ticker,
            )
            results.append(_budget_exceeded_entry(ticker))
            continue

        if current_spend >= CLAUDE_WARN_BUDGET_USD:
            logger.warning(
                "API spend at $%.2f — approaching monthly budget of $%.2f.",
                current_spend, CLAUDE_MONTHLY_BUDGET_USD,
            )

        # --- Build prompt ---
        prompt = _build_prompt(stock)
        estimated_input_tokens = len(prompt) // 4   # Rough estimate: 4 chars ≈ 1 token.
        estimated_cost = _estimate_cost(estimated_input_tokens, CLAUDE_MAX_TOKENS_PER_MEMO)

        if current_spend + estimated_cost > CLAUDE_MONTHLY_BUDGET_USD:
            logger.warning(
                "Estimated call cost ($%.4f) would push monthly total over budget. Skipping %s.",
                estimated_cost, ticker,
            )
            results.append(_budget_exceeded_entry(ticker))
            continue

        # --- API call ---
        try:
            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=CLAUDE_MAX_TOKENS_PER_MEMO,
                messages=[{"role": "user", "content": prompt}],
            )
            memo_text    = response.content[0].text
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            call_cost    = _estimate_cost(input_tokens, output_tokens)

            logger.info(
                "Memo generated for %s: %d+%d tokens, $%.4f.",
                ticker, input_tokens, output_tokens, call_cost,
            )

            # Update usage tracker with actuals.
            _record_usage(usage, input_tokens, output_tokens, call_cost)
            _save_usage(usage)

            results.append({
                "ticker":        ticker,
                "memo_text":     memo_text,
                "input_tokens":  input_tokens,
                "output_tokens": output_tokens,
                "cost_usd":      round(call_cost, 6),
            })

        except Exception as exc:
            logger.error("API call failed for %s: %s", ticker, exc)
            results.append({
                "ticker":        ticker,
                "memo_text":     f"[Memo generation failed: {type(exc).__name__}]",
                "input_tokens":  0,
                "output_tokens": 0,
                "cost_usd":      0.0,
            })

    total_cost = sum(r["cost_usd"] for r in results)
    logger.info(
        "Memo generation complete. %d/%d memos generated. Run cost: $%.4f. "
        "Month-to-date: $%.2f / $%.2f budget.",
        sum(1 for r in results if not r["memo_text"].startswith("[Memo")),
        len(top5),
        total_cost,
        _monthly_spend(_load_usage()),
        CLAUDE_MONTHLY_BUDGET_USD,
    )
    return results


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_prompt(stock: dict[str, Any]) -> str:
    """Build the analyst memo prompt for one stock.

    Includes all data the model needs: scores, cluster breakdown, raw metrics,
    macro regime, and explicit instructions on tone and length.

    Args:
        stock: Dict from select_top5() for one ticker.

    Returns:
        Prompt string to send as the user message.
    """
    ticker       = stock["ticker"]
    company      = stock["company_name"]
    sector       = stock["sector"]
    final_score  = stock["final_score"]
    rank         = stock["rank"]
    regime       = stock["macro_regime"]
    clusters     = stock["cluster_scores"]
    weights      = stock["cluster_weights"]
    raw          = stock.get("raw_metrics", {})

    # Format cluster breakdown table.
    cluster_lines = []
    for cluster, score in clusters.items():
        weight_pct = weights.get(cluster, 0) * 100
        score_str  = f"{score:.2f}" if score is not None else "N/A (excluded)"
        cluster_lines.append(f"  {cluster:<20} score={score_str:<6}  weight={weight_pct:.1f}%")
    cluster_block = "\n".join(cluster_lines)

    # Format top raw metrics — show anything non-None.
    metric_lines = []
    for metric, value in raw.items():
        if value is not None:
            metric_lines.append(f"  {metric:<35} {value:+.4f}")
    metrics_block = "\n".join(metric_lines) if metric_lines else "  (no raw metrics available)"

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

    # Build entry timing block
    classification = stock.get("classification", "Watch Zone")
    entry_block = ""
    if classification == "Buy Now":
        pt = stock.get("price_target", {})
        ps = stock.get("position_sizing", {})
        cap_note = ""
        if pt.get("cap_applied"):
            cap_note = f"\n50% UPSIDE CAP APPLIED — uncapped target: ${pt.get('uncapped_target', '')}"
        consensus_note = pt.get("consensus_flag", "") or ""
        if consensus_note:
            consensus_note = f"\n{consensus_note}"
        entry_block = f"""

ENTRY TIMING: Buy Now
PRICE TARGET: ${pt.get('target_price', 'N/A')} ({pt.get('method', 'N/A')} method, {pt.get('upside_pct', 'N/A')}% upside)
TARGET PE USED: {pt.get('target_pe_used', 'N/A')}
CONSENSUS TARGET: ${pt.get('consensus_target', 'N/A')}{consensus_note}{cap_note}
INITIAL STOP: ${stock.get('initial_stop', 'N/A')} {stock.get('initial_stop_flag', '') or ''}
TRAILING STOP: Activates at ${stock.get('trailing_activation_price', 'N/A')} (entry +10%), then 15% below running high
STRUCTURAL INVALIDATION: {stock.get('structural_invalidation', '2 consecutive closes below 200 SMA')}
TARGET INVALIDATION: If forward EPS estimates fall >10% before position is up 20%, reassess target
POSITION SIZE: {ps.get('shares', 0)} shares (${ps.get('position_dollars', 0)}, {ps.get('position_pct', 0):.1%} of portfolio)
DOLLAR AT RISK: ${ps.get('dollar_at_risk', 0)} ({ps.get('risk_pct_used', 0):.1%} of portfolio)"""
    elif classification == "Watch Zone":
        entry_range = stock.get("entry_range", (None, None))
        entry_block = f"""

ENTRY TIMING: Watch Zone — {stock.get('watch_reason', '')}
SUGGESTED ENTRY RANGE: ${entry_range[0] if entry_range else 'N/A'} - ${entry_range[1] if entry_range else 'N/A'}
POSITION SIZE: $0 (waiting for Buy Now classification)"""
    else:
        entry_block = f"""

ENTRY TIMING: Pass — {stock.get('pass_reason', '')}"""

    # Build Buy Now memo instructions
    buy_now_instructions = ""
    if classification == "Buy Now":
        buy_now_instructions = """
Include in the memo:
- Price target with methodology and implied upside
- Initial stop level and trailing stop activation price
- Structural invalidation condition
- Target invalidation condition
- If the 50% upside cap was applied, note the uncapped math
- If consensus target diverges >20%, flag it"""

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
{entry_block}

INSTRUCTIONS
------------
Write a memo of exactly {MEMO_MAX_PARAGRAPHS} paragraphs. No bullet points. No headers.

Paragraph 1: What the model sees — which clusters are driving the score and why.
Paragraph 2: Why this stock is interesting right now, grounded in the data above.
             If qualitative signals are present, weave them into the narrative.
Paragraph 3: Risks and flags — any contradictions between clusters (e.g. strong momentum
             but weak accruals), anything the regime context changes, or data gaps to watch.
             Include any qualitative red flags if present.
{buy_now_instructions}
Tone: concise, direct, like a sell-side analyst note. Do NOT be uniformly bullish just
because the score is high. Flag contradictions between clusters. If a cluster score is
N/A (excluded), say why briefly.

Do not reference the scoring model by name or explain how it works.
Do not add a date, salutation, or sign-off.
Maximum length: {MEMO_MAX_PARAGRAPHS} paragraphs."""

    return prompt


# ---------------------------------------------------------------------------
# Budget tracking
# ---------------------------------------------------------------------------

def _load_usage() -> dict[str, Any]:
    """Load API usage history from disk.

    Returns:
        Dict keyed by "YYYY-MM" with sub-keys input_tokens, output_tokens, cost_usd.
    """
    if not _USAGE_FILE.exists():
        return {}
    try:
        with _USAGE_FILE.open() as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Could not load API usage file: %s. Starting fresh.", exc)
        return {}


def _save_usage(usage: dict[str, Any]) -> None:
    """Persist usage data to disk.

    Args:
        usage: Usage dict as returned by _load_usage().
    """
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    with _USAGE_FILE.open("w") as f:
        json.dump(usage, f, indent=2)


def _monthly_spend(usage: dict[str, Any]) -> float:
    """Return total USD spent in the current calendar month.

    Args:
        usage: Usage dict.

    Returns:
        Total spend this month in USD.
    """
    month_key = datetime.now(timezone.utc).strftime("%Y-%m")
    return usage.get(month_key, {}).get("cost_usd", 0.0)


def _record_usage(
    usage: dict[str, Any],
    input_tokens: int,
    output_tokens: int,
    cost: float,
) -> None:
    """Add one API call's usage to the in-memory usage dict.

    Mutates usage in place. Call _save_usage() afterwards to persist.

    Args:
        usage:         Usage dict (mutated in place).
        input_tokens:  Actual input tokens from the API response.
        output_tokens: Actual output tokens from the API response.
        cost:          Computed cost in USD.
    """
    month_key = datetime.now(timezone.utc).strftime("%Y-%m")
    if month_key not in usage:
        usage[month_key] = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

    usage[month_key]["input_tokens"]  += input_tokens
    usage[month_key]["output_tokens"] += output_tokens
    usage[month_key]["cost_usd"]      = round(usage[month_key]["cost_usd"] + cost, 6)


def _estimate_cost(input_tokens: int, output_tokens: int) -> float:
    """Estimate API call cost in USD from token counts.

    Uses pricing constants from config.py. Update those if Anthropic changes rates.

    Args:
        input_tokens:  Number of input tokens.
        output_tokens: Number of output tokens.

    Returns:
        Estimated cost in USD.
    """
    input_cost  = (input_tokens  / 1_000_000) * CLAUDE_INPUT_PRICE_PER_M
    output_cost = (output_tokens / 1_000_000) * CLAUDE_OUTPUT_PRICE_PER_M
    return input_cost + output_cost


def _budget_exceeded_entry(ticker: str) -> dict[str, Any]:
    """Return a placeholder memo entry for a skipped call due to budget.

    Args:
        ticker: Ticker that was skipped.

    Returns:
        Memo result dict with zero costs and an explanatory message.
    """
    return {
        "ticker":        ticker,
        "memo_text":     "[Memo skipped — monthly API budget cap reached.]",
        "input_tokens":  0,
        "output_tokens": 0,
        "cost_usd":      0.0,
    }
