from __future__ import annotations

# output/email_sender.py — send the weekly stock picks email and alert emails.
#
# Public functions:
#   send_weekly_email(top5, memos, scores_df, regime) -> None
#   send_alert_email(subject, body) -> None
#
# Transport: Gmail SMTP over TLS (port 587).
# Credentials read from .env:
#   EMAIL_SENDER       — Gmail address used to send
#   EMAIL_RECIPIENT    — destination address
#   EMAIL_APP_PASSWORD — Gmail App Password (not your account password)
#
# How to get a Gmail App Password:
#   Google Account → Security → 2-Step Verification → App passwords
#   Generate one for "Mail" on "Other (custom name)".

import html as html_mod
import logging
import math
import os
import smtplib
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

import pandas as pd

from config import TARGET_SCORE_TOP_THRESH, WATCHLIST_PATH

logger = logging.getLogger(__name__)

_SMTP_HOST = "smtp.gmail.com"
_SMTP_PORT = 587
_FALLBACK_RECIPIENT = os.getenv("EMAIL_RECIPIENT", "")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def send_weekly_email(
    top5: list[dict[str, Any]],
    memos: list[dict[str, Any]],
    scores_df: pd.DataFrame,
    regime: str,
) -> None:
    """Send the weekly picks email with analyst memos and a full score table.

    Args:
        top5:      List of top-5 stock dicts from select_top5().
        memos:     List of memo dicts from generate_memos().
        scores_df: Full scored DataFrame from score_all_tickers().
        regime:    Active macro regime label.
    """
    sender, recipient, password = _load_credentials()
    if not all([sender, password]):
        logger.error("EMAIL_SENDER or EMAIL_APP_PASSWORD not set. Cannot send email.")
        return

    run_date    = datetime.now(timezone.utc).strftime("%B %d, %Y")
    top_tickers = ", ".join(s["ticker"] for s in top5)
    subject     = f"Weekly Picks — {run_date} — {top_tickers}"

    html = _build_weekly_html(top5, memos, scores_df, regime, run_date)
    text = _build_weekly_plaintext(top5, memos, regime, run_date)

    _send(sender, recipient, password, subject, html, text)
    logger.info("Weekly email sent to %s.", recipient)


def send_alert_email(subject: str, body: str) -> None:
    """Send a plain-text alert email for critical failures.

    Args:
        subject: Email subject line.
        body:    Plain text body describing the failure.
    """
    sender, recipient, password = _load_credentials()
    if not all([sender, password]):
        logger.error("Cannot send alert — email credentials not configured.")
        return

    _send(sender, recipient, password,
          subject=f"[STOCK MODEL ALERT] {subject}",
          html=f"<pre>{body}</pre>",
          text=body)
    logger.info("Alert email sent: %s", subject)


# ---------------------------------------------------------------------------
# HTML builder
# ---------------------------------------------------------------------------

def _build_weekly_html(
    top5: list[dict[str, Any]],
    memos: list[dict[str, Any]],
    scores_df: pd.DataFrame,
    regime: str,
    run_date: str,
) -> str:
    """Build the full HTML email body.

    Structure:
      - Header: date, macro regime
      - For each top-5 stock: score card + cluster breakdown + memo text
      - Footer: full sortable score table (top 25 non-filtered)

    Args:
        top5:      Top-5 stock dicts.
        memos:     Memo dicts (matched by ticker).
        scores_df: Full scored DataFrame.
        regime:    Active macro regime.
        run_date:  Formatted date string for display.

    Returns:
        HTML string.
    """
    memo_by_ticker = {m["ticker"]: m for m in memos}
    regime_label   = regime.replace("_", " ").title()

    parts: list[str] = [f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  body       {{ font-family: -apple-system, Arial, sans-serif; font-size: 14px;
                color: #1a1a1a; max-width: 780px; margin: 0 auto; padding: 24px; }}
  h1         {{ font-size: 22px; margin-bottom: 4px; }}
  h2         {{ font-size: 17px; margin: 28px 0 8px; border-bottom: 2px solid #e0e0e0;
                padding-bottom: 6px; }}
  .regime    {{ display: inline-block; padding: 3px 10px; border-radius: 4px;
                font-size: 12px; font-weight: bold; background: #f0f4ff; color: #3355cc; }}
  .regime.credit_stress {{ background: #fff0f0; color: #cc2200; }}
  .regime.pmi_rising    {{ background: #f0fff0; color: #006622; }}
  .regime.pmi_falling   {{ background: #fff8f0; color: #884400; }}
  .scorecard {{ background: #f8f9fa; border-left: 4px solid #3355cc;
                padding: 14px 18px; margin: 16px 0 10px; border-radius: 0 6px 6px 0; }}
  .score-big {{ font-size: 28px; font-weight: bold; color: #3355cc; }}
  .rank      {{ font-size: 13px; color: #555; margin-left: 8px; }}
  table      {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 12px; }}
  th         {{ background: #f0f0f0; padding: 7px 10px; text-align: left;
                border-bottom: 2px solid #ccc; }}
  td         {{ padding: 6px 10px; border-bottom: 1px solid #eee; }}
  tr:hover td {{ background: #fafafa; }}
  .memo      {{ line-height: 1.65; color: #222; margin: 12px 0 20px; }}
  .clusters  {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; }}
  .cluster   {{ background: #fff; border: 1px solid #ddd; border-radius: 4px;
                padding: 5px 10px; font-size: 12px; min-width: 120px; }}
  .c-name    {{ color: #666; font-size: 11px; text-transform: uppercase; }}
  .c-val     {{ font-weight: bold; font-size: 14px; }}
  .na        {{ color: #999; font-style: italic; }}
  .qual-section {{ margin: 14px 0 10px; }}
  .qual-label {{ font-size: 12px; color: #666; font-weight: bold; text-transform: uppercase;
                 margin-bottom: 6px; }}
  .qual-grid {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .qual-item {{ background: #fff; border: 1px solid #ddd; border-radius: 4px;
                padding: 5px 10px; font-size: 12px; min-width: 140px; }}
  .q-name    {{ color: #666; font-size: 10px; text-transform: uppercase; }}
  .q-val     {{ font-weight: bold; font-size: 14px; }}
  .q-pos     {{ color: #065f46; }}
  .q-neg     {{ color: #b91c1c; }}
  .q-zero    {{ color: #666; }}
  .q-just    {{ font-size: 10px; color: #888; margin-top: 2px; line-height: 1.3; }}
  .footer    {{ margin-top: 36px; font-size: 12px; color: #888; border-top: 1px solid #eee;
                padding-top: 12px; }}
</style>
</head>
<body>
<h1>Weekly Stock Picks</h1>
<p style="color:#555; margin:4px 0 16px">
  {run_date} &nbsp;·&nbsp;
  <span class="regime {regime}">{regime_label} regime</span>
</p>
"""]

    # --- One section per top-5 stock ---
    for stock in top5:
        ticker  = stock["ticker"]
        company = stock["company_name"]
        sector  = stock["sector"]
        score   = stock["final_score"]
        rank    = stock["rank"]
        clusters = stock["cluster_scores"]
        memo_entry = memo_by_ticker.get(ticker, {})
        memo_text  = memo_entry.get("memo_text", "Memo unavailable.")
        cost_note  = ""
        if memo_entry.get("cost_usd", 0) == 0 and "skipped" in memo_text.lower():
            cost_note = ' <span style="color:#c00;font-size:11px">[budget cap]</span>'

        classification = stock.get("classification", "Watch Zone")
        if classification == "Buy Now":
            badge_color, badge_text = "#22c55e", "BUY NOW"
        elif classification == "Watch Zone":
            badge_color, badge_text = "#f59e0b", "WATCH ZONE"
        else:
            badge_color, badge_text = "#ef4444", "PASS"

        badge_html = f'<span style="background:{badge_color};color:white;padding:2px 8px;border-radius:4px;font-weight:bold;font-size:12px;margin-left:12px;vertical-align:middle">{badge_text}</span>'

        parts.append(f"""
<h2>#{rank} &nbsp; {html_mod.escape(company)} ({html_mod.escape(ticker)}) &nbsp; <span style="font-weight:normal;font-size:14px;color:#555">{html_mod.escape(sector)}</span></h2>
<div class="scorecard">
  <span class="score-big">{score:.2f}</span>
  <span class="rank">/ 10.0 &nbsp; Rank #{rank} of S&amp;P 500</span>
  {badge_html}
</div>
<div class="clusters">
""")

        for cluster_name, cluster_score in clusters.items():
            is_missing = cluster_score is None or (isinstance(cluster_score, float) and math.isnan(cluster_score))
            if is_missing:
                continue
            label = cluster_name.replace("_", " ").title()
            parts.append(f"""
  <div class="cluster">
    <div class="c-name">{label}</div>
    <div class="c-val">{cluster_score:.2f}</div>
  </div>""")

        parts.append("</div>")   # end .clusters

        # Qualitative criteria scores
        qual_criteria = stock.get("qual_criteria", {})
        qual_mod = stock.get("qual_modifier", 0.0)
        if qual_criteria:
            _QUAL_LABELS = {
                "catalyst": "Material Catalyst",
                "risk": "Risk Flag",
                "narrative": "Narrative Shift",
                "sentiment": "News Sentiment",
                "contradiction": "Quant Contradiction",
            }
            parts.append('<div class="qual-section">')
            mod_sign = f"{qual_mod:+.2f}" if qual_mod else "0.00"
            parts.append(f'<div class="qual-label">Qualitative Signals (modifier: {mod_sign})</div>')
            parts.append('<div class="qual-grid">')
            for key in ["catalyst", "risk", "narrative", "sentiment", "contradiction"]:
                entry = qual_criteria.get(key, {})
                qscore = entry.get("score", 0.0)
                just = entry.get("justification", "")
                label = _QUAL_LABELS.get(key, key.title())
                if qscore > 0:
                    val_class = "q-pos"
                    val_str = f"+{qscore:.2f}"
                elif qscore < 0:
                    val_class = "q-neg"
                    val_str = f"{qscore:.2f}"
                else:
                    val_class = "q-zero"
                    val_str = "0.00"
                # Truncate justification for display
                just_short = html_mod.escape(just[:80] + "..." if len(just) > 80 else just)
                parts.append(f"""
  <div class="qual-item">
    <div class="q-name">{label}</div>
    <div class="q-val {val_class}">{val_str}</div>
    <div class="q-just">{just_short}</div>
  </div>""")
            parts.append("</div></div>")  # end .qual-grid, .qual-section

        # Entry timing card (Buy Now: PT/SL details, Watch Zone: entry range)
        if classification == "Buy Now":
            pt = stock.get("price_target", {})
            ps = stock.get("position_sizing", {})
            parts.append(f"""
<div style="border:1px solid #22c55e;border-radius:8px;padding:12px;margin:8px 0">
  <strong>Price Target:</strong> ${pt.get('target_price', 'N/A')} ({pt.get('method', '')} method, +{pt.get('upside_pct', 0):.1f}%)<br>
  <strong>Initial Stop:</strong> ${stock.get('initial_stop', 'N/A')} {stock.get('initial_stop_flag', '') or ''}<br>
  <strong>Trailing Stop:</strong> 15% below running high, activates at ${stock.get('trailing_activation_price', 'N/A')}<br>
  <strong>Position Size:</strong> {ps.get('shares', 0)} shares (${ps.get('position_dollars', 0):,.0f}, {ps.get('position_pct', 0):.1%})<br>
  <strong>$ at Risk:</strong> ${ps.get('dollar_at_risk', 0):,.0f} ({ps.get('risk_pct_used', 0):.1%} of portfolio)
</div>""")
        elif classification == "Watch Zone":
            entry_range = stock.get("entry_range")
            watch_reason = html_mod.escape(stock.get("watch_reason", ""))
            parts.append(f"""
<div style="border:1px solid #f59e0b;border-radius:8px;padding:12px;margin:8px 0">
  <strong>Watch Zone</strong> — {watch_reason}<br>
  <strong>Suggested Entry Range:</strong> ${entry_range[0] if entry_range else 'N/A'} - ${entry_range[1] if entry_range else 'N/A'}<br>
  <strong>Position Size:</strong> $0 (waiting for Buy Now classification)
</div>""")
        else:
            pass_reason = html_mod.escape(stock.get("pass_reason", ""))
            parts.append(f"""
<div style="border:1px solid #ef4444;border-radius:8px;padding:12px;margin:8px 0">
  <strong>Pass</strong> — {pass_reason}
</div>""")

        # Memo paragraphs.
        memo_paragraphs = [p.strip() for p in memo_text.strip().split("\n\n") if p.strip()]
        memo_html = "\n".join(f"<p>{p}</p>" for p in memo_paragraphs)
        parts.append(f'<div class="memo">{cost_note}{memo_html}</div>')

    # --- Full score table (top 25 eligible) ---
    parts.append("<h2>Full Rankings (top 25)</h2>")
    parts.append(_build_scores_table_html(scores_df))

    # --- Watchlist status section ---
    parts.append(_build_watchlist_section())

    parts.append("""
<div class="footer">
  Generated by the weekly stock scoring system &nbsp;·&nbsp;
  Scores are model output only — not investment advice.
</div>
</body>
</html>""")

    return "".join(parts)


def _build_scores_table_html(scores_df: pd.DataFrame) -> str:
    """Render the top 25 scored (non-filtered) tickers as an HTML table.

    Args:
        scores_df: Full scored DataFrame.

    Returns:
        HTML table string.
    """
    eligible = scores_df[
        (scores_df["short_filtered"] == False) & scores_df["final_score"].notna()
    ].nsmallest(25, "rank")

    if eligible.empty:
        return "<p>No scored tickers available.</p>"

    rows_html = []
    for _, row in eligible.iterrows():
        stale_flag = " ⚠" if row.get("fetch_stale") else ""
        rows_html.append(f"""
  <tr>
    <td>{int(row['rank'])}</td>
    <td><strong>{row['ticker']}</strong>{stale_flag}</td>
    <td>{row.get('sector','')}</td>
    <td>{row['final_score']:.2f}</td>
  </tr>""")

    return f"""
<table>
  <thead>
    <tr><th>Rank</th><th>Ticker</th><th>Sector</th><th>Score</th></tr>
  </thead>
  <tbody>
    {"".join(rows_html)}
  </tbody>
</table>
<p style="font-size:11px;color:#aaa;margin-top:6px">⚠ = cached data may be stale</p>
"""


def _build_watchlist_section() -> str:
    """Build HTML for the watchlist status section.

    Returns:
        HTML string, or empty string if no watchlist exists.
    """
    if not WATCHLIST_PATH.exists():
        return ""
    wl = pd.read_parquet(WATCHLIST_PATH)
    if wl.empty:
        return ""

    rows = ""
    for _, r in wl.iterrows():
        status = r.get("status", "active")
        trailing = "Yes" if r.get("trailing_active") else "No"
        active_stop = r.get("active_stop")
        stop_str = f"${active_stop:.2f}" if pd.notna(active_stop) else "N/A"
        rows += f"""
        <tr>
          <td>{r['ticker']}</td>
          <td>{r['classification']}</td>
          <td>{r.get('weeks_tracked', 0)}</td>
          <td>{stop_str}</td>
          <td>{trailing}</td>
          <td>{status}</td>
        </tr>"""

    return f"""
<h2>Watchlist Status</h2>
<table>
  <thead>
    <tr><th>Ticker</th><th>Classification</th><th>Weeks</th>
        <th>Active Stop</th><th>Trailing</th><th>Status</th></tr>
  </thead>
  <tbody>
    {rows}
  </tbody>
</table>"""


# ---------------------------------------------------------------------------
# Plain-text fallback
# ---------------------------------------------------------------------------

def _build_weekly_plaintext(
    top5: list[dict[str, Any]],
    memos: list[dict[str, Any]],
    regime: str,
    run_date: str,
) -> str:
    """Build a plain-text version of the weekly email as fallback.

    Args:
        top5:     Top-5 stock dicts.
        memos:    Memo dicts.
        regime:   Macro regime label.
        run_date: Formatted date string.

    Returns:
        Plain text string.
    """
    memo_by_ticker = {m["ticker"]: m for m in memos}
    lines: list[str] = [
        f"WEEKLY STOCK PICKS — {run_date}",
        f"Macro regime: {regime}",
        "=" * 60,
    ]

    for stock in top5:
        ticker = stock["ticker"]
        lines += [
            "",
            f"#{stock['rank']}  {stock['company_name']} ({ticker})  —  {stock['sector']}",
            f"Score: {stock['final_score']:.2f} / 10.0",
            "",
            "Cluster scores:",
        ]
        for cluster, score in stock["cluster_scores"].items():
            is_missing = score is None or (isinstance(score, float) and math.isnan(score))
            val = "N/A" if is_missing else f"{score:.2f}"
            lines.append(f"  {cluster:<22} {val}")

        qual_criteria = stock.get("qual_criteria", {})
        qual_mod = stock.get("qual_modifier", 0.0)
        if qual_criteria:
            lines += ["", f"Qualitative signals (modifier: {qual_mod:+.2f}):"]
            _QUAL_LABELS_TXT = {
                "catalyst": "Material Catalyst",
                "risk": "Risk Flag",
                "narrative": "Narrative Shift",
                "sentiment": "News Sentiment",
                "contradiction": "Quant Contradiction",
            }
            for key in ["catalyst", "risk", "narrative", "sentiment", "contradiction"]:
                entry = qual_criteria.get(key, {})
                qscore = entry.get("score", 0.0)
                just = entry.get("justification", "")
                label = _QUAL_LABELS_TXT.get(key, key.title())
                lines.append(f"  {label:<22} {qscore:+.2f}  {just[:60]}")

        memo_text = memo_by_ticker.get(ticker, {}).get("memo_text", "Memo unavailable.")
        lines += ["", memo_text, "", "-" * 60]

    lines += [
        "",
        "This is model output only — not investment advice.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SMTP transport
# ---------------------------------------------------------------------------

def _send(
    sender: str,
    recipient: str,
    password: str,
    subject: str,
    html: str,
    text: str,
) -> None:
    """Send a multipart HTML/plain-text email via Gmail SMTP.

    Args:
        sender:    Gmail address (from .env EMAIL_SENDER).
        recipient: Destination address.
        password:  Gmail App Password (from .env EMAIL_APP_PASSWORD).
        subject:   Email subject.
        html:      HTML body.
        text:      Plain-text fallback body.

    Raises:
        Exception: Re-raised after logging if the SMTP call fails.
    """
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = sender
    msg["To"]      = recipient

    msg.attach(MIMEText(text, "plain", "utf-8"))
    msg.attach(MIMEText(html, "html",  "utf-8"))   # HTML part last = preferred by clients.

    try:
        with smtplib.SMTP(_SMTP_HOST, _SMTP_PORT) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(sender, password)
            server.sendmail(sender, [recipient], msg.as_string())
    except Exception as exc:
        logger.error("Failed to send email to %s: %s", recipient, exc)
        raise


def _load_credentials() -> tuple[str, str, str]:
    """Read email credentials from environment variables.

    Returns:
        Tuple of (sender, recipient, app_password).
        Any missing value is returned as an empty string.
    """
    sender    = os.getenv("EMAIL_SENDER",       "")
    recipient = os.getenv("EMAIL_RECIPIENT",    _FALLBACK_RECIPIENT)
    password  = os.getenv("EMAIL_APP_PASSWORD", "")
    return sender, recipient, password
