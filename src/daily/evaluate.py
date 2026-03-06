"""Stage 6 — Daily Evaluation and Recommendations.

Runs after market close (~4pm ET). Re-scores all sectors, compares vs
current portfolio, generates actionable recommendations with entry/target/stop,
saves state, sends Telegram alert, and generates social media card.

Usage:
    python -m src.daily.evaluate              # dry run (no Telegram)
    python -m src.daily.evaluate --telegram   # send Telegram alert
    python -m src.daily.evaluate --date 2024-01-15  # backfill specific date
"""

import argparse
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import pandas as pd

from src.utils.config import (
    DATA_PROCESSED, OUTPUT_ALERTS, SECTORS, BENCHMARK,
    DEFENSIVES, CASH_PROXY, MAX_POSITIONS,
    RSI_OVERBOUGHT, RSI_OVERSOLD, TRANSACTION_COST,
)
from src.utils.logging import get_logger
from src.utils.telegram import send_telegram

log = get_logger("daily.evaluate")

RISK_ON = "RISK_ON"
RISK_OFF = "RISK_OFF"
TRANSITION = "TRANSITION"

STATE_FILE = DATA_PROCESSED / "portfolio_state.json"


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

def load_portfolio_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"positions": {}, "last_eval_date": None}


def save_portfolio_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Conviction scoring
# ---------------------------------------------------------------------------

def score_conviction(sector: str, row: pd.Series, regime: str) -> str:
    """
    High/Medium/Low based on how many signals agree.
    Checks: momentum rank top-3, RSI not overbought, OBV positive, MACD accelerating.
    """
    signals_agree = 0
    total = 0

    rank_col = f"{sector}_rank"
    if rank_col in row.index and not pd.isna(row[rank_col]):
        total += 1
        if row[rank_col] <= 3:
            signals_agree += 1

    rsi_col = f"{sector}_rsi_ob"
    if rsi_col in row.index and not pd.isna(row[rsi_col]):
        total += 1
        if not row[rsi_col]:
            signals_agree += 1

    obv_col = f"{sector}_obv_adj"
    if obv_col in row.index and not pd.isna(row[obv_col]):
        total += 1
        if row[obv_col] >= 0:
            signals_agree += 1

    macd_col = f"{sector}_macd_mult"
    if macd_col in row.index and not pd.isna(row[macd_col]):
        total += 1
        if row[macd_col] > 1.0:
            signals_agree += 1

    if regime == RISK_ON:
        signals_agree += 1
        total += 1

    if total == 0:
        return "low"
    ratio = signals_agree / total
    if ratio >= 0.8:
        return "high"
    if ratio >= 0.5:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Expected hold period
# ---------------------------------------------------------------------------

def expected_hold_period(alloc_history: pd.DataFrame | None, sector: str) -> int:
    """Estimate average consecutive days a sector stays in top-3 based on history."""
    if alloc_history is None or sector not in alloc_history.columns:
        return 20  # default

    in_portfolio = (alloc_history[sector] > 0).astype(int)
    streaks = []
    current = 0
    for v in in_portfolio:
        if v == 1:
            current += 1
        else:
            if current > 0:
                streaks.append(current)
            current = 0
    if current > 0:
        streaks.append(current)
    return int(np.mean(streaks)) if streaks else 20


# ---------------------------------------------------------------------------
# Recommendation builder
# ---------------------------------------------------------------------------

def build_recommendation(
    sector: str,
    signals_row: pd.Series,
    levels_row: pd.Series | None,
    regime: str,
    alloc_history: pd.DataFrame | None,
    current_state: dict,
    eval_date: pd.Timestamp,
) -> dict:
    rec = {
        "sector": sector,
        "date": eval_date.date().isoformat(),
        "regime": regime,
        "conviction": score_conviction(sector, signals_row, regime),
        "action": "HOLD",
        "reason": "",
    }

    # Current position info
    position = current_state["positions"].get(sector)
    if position:
        rec["entry_date"] = position.get("entry_date")
        rec["entry_price"] = position.get("entry_price")
        rec["days_held"] = (eval_date.date() - date.fromisoformat(position["entry_date"])).days if position.get("entry_date") else 0

    # Levels
    if levels_row is not None and not levels_row.empty:
        rec["entry_price_rec"] = float(levels_row.get("close", np.nan))
        rec["stop_loss"] = float(levels_row.get("stop_loss", np.nan)) if not pd.isna(levels_row.get("stop_loss")) else None
        rec["target1"] = float(levels_row.get("target1", np.nan)) if not pd.isna(levels_row.get("target1")) else None
        rec["target2"] = float(levels_row.get("target2", np.nan)) if not pd.isna(levels_row.get("target2")) else None
        rec["atr"] = float(levels_row.get("atr", np.nan)) if not pd.isna(levels_row.get("atr")) else None
        rec["confluence_stop"] = bool(levels_row.get("confluence_stop", False))
        rec["confluence_target"] = bool(levels_row.get("confluence_target1", False))

        # Expected return
        if rec.get("entry_price_rec") and rec.get("target1"):
            ep = rec["entry_price_rec"]
            t1 = rec["target1"]
            if ep > 0:
                raw_ret = (t1 - ep) / ep
                hold_days = expected_hold_period(alloc_history, sector)
                rec["expected_return_pct"] = round(raw_ret * 100, 1)
                rec["expected_hold_days"] = hold_days
                if hold_days > 0:
                    rec["expected_annual_return_pct"] = round(raw_ret * (252 / hold_days) * 100, 1)

    # RSI timing filter
    rsi_col = f"{sector}_rsi_ob"
    rsi_val_col = f"{sector}_rsi"
    if rsi_col in signals_row.index and signals_row.get(rsi_col, False):
        rec["rsi_flag"] = "OVERBOUGHT — delay entry by 1 day"
        rec["rsi_value"] = round(float(signals_row.get(rsi_val_col, 0)), 1)

    return rec


# ---------------------------------------------------------------------------
# Daily evaluation
# ---------------------------------------------------------------------------

def evaluate(as_of: pd.Timestamp | None = None, send_alert: bool = False) -> dict:
    # Load data
    for name, path in [
        ("signals", DATA_PROCESSED / "signals.parquet"),
        ("regime", DATA_PROCESSED / "regime.parquet"),
        ("levels", DATA_PROCESSED / "levels.parquet"),
        ("closes", DATA_PROCESSED / "closes.parquet"),
    ]:
        if not path.exists():
            log.error(f"{name}.parquet not found — run earlier stages first")
            sys.exit(1)

    signals = pd.read_parquet(DATA_PROCESSED / "signals.parquet")
    regime_df = pd.read_parquet(DATA_PROCESSED / "regime.parquet")
    levels_df = pd.read_parquet(DATA_PROCESSED / "levels.parquet")
    closes = pd.read_parquet(DATA_PROCESSED / "closes.parquet")

    alloc_history = None
    alloc_path = DATA_PROCESSED / "allocation_history.parquet"
    if alloc_path.exists():
        alloc_history = pd.read_parquet(alloc_path)

    strategy_returns = None
    sr_path = DATA_PROCESSED / "strategy_returns.parquet"
    spy_path = DATA_PROCESSED / "spy_returns.parquet"
    if sr_path.exists() and spy_path.exists():
        strategy_returns = pd.read_parquet(sr_path)["strategy_return"]
        spy_returns = pd.read_parquet(spy_path)["spy_return"]

    # Determine evaluation date
    if as_of is None:
        eval_date = signals.index[-1]
    else:
        dates = signals.index[signals.index <= as_of]
        if dates.empty:
            log.error(f"No signals data on or before {as_of}")
            sys.exit(1)
        eval_date = dates[-1]

    log.info(f"Evaluating: {eval_date.date()}")

    signals_row = signals.loc[eval_date]
    regime_row = regime_df.loc[eval_date] if eval_date in regime_df.index else pd.Series()
    regime = regime_row.get("regime", RISK_ON) if not regime_row.empty else RISK_ON

    # Rank sectors
    rank_data = {}
    for sec in SECTORS:
        rank_col = f"{sec}_rank"
        score_col = f"{sec}_score"
        if rank_col in signals_row.index:
            rank_data[sec] = {
                "rank": signals_row.get(rank_col),
                "score": signals_row.get(score_col),
            }

    sorted_sectors = sorted(rank_data.items(), key=lambda x: x[1]["rank"] if not pd.isna(x[1]["rank"]) else 999)

    # Target allocation based on regime
    if regime == RISK_OFF:
        target_sectors = [s for s in DEFENSIVES if s in rank_data][:MAX_POSITIONS]
    elif regime == TRANSITION:
        top3 = [s for s, _ in sorted_sectors[:MAX_POSITIONS]]
        has_def = any(s in DEFENSIVES for s in top3)
        if not has_def:
            def_candidates = [(s, d) for s, d in sorted_sectors if s in DEFENSIVES and s not in top3]
            if def_candidates:
                top3 = top3[:2] + [def_candidates[0][0]]
        target_sectors = top3
    else:
        target_sectors = [s for s, _ in sorted_sectors[:MAX_POSITIONS]]

    # Load current state
    state = load_portfolio_state()
    current_sectors = set(state["positions"].keys())
    target_set = set(target_sectors)

    # Determine actions
    to_exit = current_sectors - target_set
    to_enter = target_set - current_sectors
    to_hold = current_sectors & target_set

    actions = []

    # RSI delay check
    delayed_entries = set()
    for sec in to_enter:
        rsi_ob_col = f"{sec}_rsi_ob"
        if signals_row.get(rsi_ob_col, False):
            delayed_entries.add(sec)
            actions.append({
                "sector": sec,
                "action": "DELAY_ENTRY",
                "reason": f"RSI overbought ({signals_row.get(f'{sec}_rsi', 0):.1f}) — wait 1 day and re-evaluate",
            })

    for sec in to_exit:
        actions.append({"sector": sec, "action": "EXIT", "reason": "Dropped out of top 3"})

    for sec in (to_enter - delayed_entries):
        lvl_row = levels_df.loc[sec] if sec in levels_df.index else pd.Series()
        rec = build_recommendation(sec, signals_row, lvl_row, regime, alloc_history, state, eval_date)
        rec["action"] = "ENTER"
        rec["reason"] = f"Ranked #{int(rank_data[sec]['rank'])} — entering position"
        actions.append(rec)

        # Update state
        state["positions"][sec] = {
            "entry_date": eval_date.date().isoformat(),
            "entry_price": float(lvl_row.get("close", 0)) if not lvl_row.empty else None,
            "stop_loss": rec.get("stop_loss"),
            "target1": rec.get("target1"),
        }

    for sec in to_hold:
        lvl_row = levels_df.loc[sec] if sec in levels_df.index else pd.Series()
        rec = build_recommendation(sec, signals_row, lvl_row, regime, alloc_history, state, eval_date)
        rec["action"] = "HOLD"
        rec["reason"] = f"Ranked #{int(rank_data[sec]['rank'])} — all signals aligned"

        # Check stop / target hit
        if rec.get("stop_loss") and rec.get("entry_price_rec"):
            curr_close = rec["entry_price_rec"]
            entry = state["positions"].get(sec, {}).get("entry_price")
            if entry and curr_close <= rec["stop_loss"]:
                rec["action"] = "EXIT_STOP"
                rec["reason"] = f"Stop loss hit (close={curr_close:.2f}, stop={rec['stop_loss']:.2f})"

        actions.append(rec)

    for sec in to_exit:
        state["positions"].pop(sec, None)

    state["last_eval_date"] = eval_date.date().isoformat()
    save_portfolio_state(state)

    # Build output summary
    result = {
        "eval_date": eval_date.date().isoformat(),
        "regime": regime,
        "regime_detail": {
            "spy_above_ma200": bool(regime_row.get("spy_above_ma200", False)),
            "vix": float(regime_row.get("vix", 0)),
            "hyg_iei_rising": bool(regime_row.get("hyg_iei_rising", False)),
        },
        "top_3_sectors": [s for s, _ in sorted_sectors[:3]],
        "full_ranking": [(s, int(d["rank"])) for s, d in sorted_sectors if not pd.isna(d["rank"])],
        "actions": actions,
        "current_positions": list(state["positions"].keys()),
    }

    # Performance metrics for alert
    if strategy_returns is not None:
        result["performance"] = _perf_summary(strategy_returns, spy_returns, eval_date)

    # Format and save alert
    alert_text = format_telegram_alert(result)
    alert_path = OUTPUT_ALERTS / f"{eval_date.date().isoformat()}_alert.txt"
    alert_path.write_text(alert_text)
    log.info(f"Alert saved → {alert_path}")

    if send_alert:
        ok = send_telegram(alert_text)
        log.info(f"Telegram: {'sent' if ok else 'FAILED'}")

    return result


def _perf_summary(strat_ret: pd.Series, spy_ret: pd.Series, as_of: pd.Timestamp) -> dict:
    def _window_ret(s, days):
        window = s.iloc[-days:] if len(s) >= days else s
        return float((1 + window).prod() - 1)

    ytd_start = pd.Timestamp(as_of.year, 1, 1)
    strat_ytd = strat_ret[strat_ret.index >= ytd_start]
    spy_ytd = spy_ret[spy_ret.index >= ytd_start]

    return {
        "strat_1w": _window_ret(strat_ret, 5),
        "strat_1m": _window_ret(strat_ret, 21),
        "strat_ytd": float((1 + strat_ytd).prod() - 1) if not strat_ytd.empty else 0,
        "spy_1w": _window_ret(spy_ret, 5),
        "spy_1m": _window_ret(spy_ret, 21),
        "spy_ytd": float((1 + spy_ytd).prod() - 1) if not spy_ytd.empty else 0,
    }


# ---------------------------------------------------------------------------
# Alert formatting
# ---------------------------------------------------------------------------

REGIME_EMOJI = {RISK_ON: "GREEN", RISK_OFF: "RED", TRANSITION: "YELLOW"}

def format_telegram_alert(result: dict) -> str:
    d = result["eval_date"]
    regime = result["regime"]
    actions = result["actions"]
    perf = result.get("performance", {})

    has_trades = any(a.get("action") in ("ENTER", "EXIT", "EXIT_STOP") for a in actions)

    lines = [
        f"*SECTOR ROTATION — {d}*",
        f"Regime: *{regime}*",
        "",
    ]

    # Regime detail
    rd = result.get("regime_detail", {})
    lines.append(f"SPY vs 200dma: {'above' if rd.get('spy_above_ma200') else 'below'} | VIX: {rd.get('vix', 0):.1f} | HYG/IEI: {'rising' if rd.get('hyg_iei_rising') else 'falling'}")
    lines.append("")

    if not has_trades:
        lines.append("*NO ACTION — all positions remain valid*")
        lines.append("")

    # Actions
    for a in actions:
        action = a.get("action", "HOLD")
        sec = a.get("sector", "")
        if action == "ENTER":
            entry = a.get("entry_price_rec")
            stop = a.get("stop_loss")
            t1 = a.get("target1")
            exp_ret = a.get("expected_return_pct")
            conviction = a.get("conviction", "low").upper()
            lines.append(f"*ENTER {sec}*")
            if entry:
                lines.append(f"  Entry: ${entry:.2f}")
            if stop:
                lines.append(f"  Stop: ${stop:.2f}" + (" [CONFLUENCE]" if a.get("confluence_stop") else ""))
            if t1:
                lines.append(f"  Target: ${t1:.2f}" + (" [CONFLUENCE]" if a.get("confluence_target") else ""))
            if exp_ret:
                lines.append(f"  Exp return: {exp_ret:+.1f}%")
            lines.append(f"  Conviction: {conviction}")
            if a.get("rsi_flag"):
                lines.append(f"  RSI note: {a['rsi_flag']}")
            lines.append("")
        elif action in ("EXIT", "EXIT_STOP"):
            lines.append(f"*{'EXIT (stop hit)' if action == 'EXIT_STOP' else 'EXIT'} {sec}*")
            lines.append(f"  Reason: {a.get('reason', '')}")
            lines.append("")
        elif action == "DELAY_ENTRY":
            lines.append(f"*DELAY {sec}*")
            lines.append(f"  {a.get('reason', '')}")
            lines.append("")

    # Current positions (hold)
    holds = [a for a in actions if a.get("action") == "HOLD"]
    if holds:
        lines.append("*Current positions:*")
        for h in holds:
            sec = h.get("sector", "")
            t1 = h.get("target1")
            stop = h.get("stop_loss")
            days = h.get("days_held", 0)
            rank = next((r for s, r in result.get("full_ranking", []) if s == sec), "?")
            t1_str = f" | T1: ${t1:.2f}" if t1 else ""
            stop_str = f" | Stop: ${stop:.2f}" if stop else ""
            lines.append(f"  {sec} — Rank #{rank}, {days}d held{t1_str}{stop_str}")
        lines.append("")

    # Full ranking
    lines.append("*Full ranking:*")
    for sec, rank in result.get("full_ranking", [])[:11]:
        marker = ">" if sec in result.get("current_positions", []) else " "
        lines.append(f"  {rank:2d}. {marker}{sec}")
    lines.append("")

    # Performance
    if perf:
        lines.append("*Performance vs SPY:*")
        lines.append(f"  1W:  {perf.get('strat_1w', 0):+.1%} vs {perf.get('spy_1w', 0):+.1%}")
        lines.append(f"  1M:  {perf.get('strat_1m', 0):+.1%} vs {perf.get('spy_1m', 0):+.1%}")
        lines.append(f"  YTD: {perf.get('strat_ytd', 0):+.1%} vs {perf.get('spy_ytd', 0):+.1%}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tweet text generator
# ---------------------------------------------------------------------------

def generate_tweet(result: dict) -> str:
    regime = result["regime"]
    top3 = result["top_3_sectors"][:3]
    perf = result.get("performance", {})

    regime_tag = {"RISK_ON": "Risk-On", "RISK_OFF": "Risk-Off", "TRANSITION": "Transition"}[regime]
    top3_str = " | ".join(top3)
    ytd_str = f"YTD: {perf.get('strat_ytd', 0):+.1%} vs SPY {perf.get('spy_ytd', 0):+.1%}" if perf else ""

    tweet = f"Sector Rotation Signal [{result['eval_date']}]\nRegime: {regime_tag}\nTop 3: {top3_str}\n{ytd_str}\n#SectorRotation #ETF #Quant"
    if len(tweet) > 280:
        tweet = tweet[:277] + "..."
    return tweet


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Daily sector rotation evaluation")
    parser.add_argument("--telegram", action="store_true", help="Send Telegram alert")
    parser.add_argument("--date", default=None, help="Evaluation date YYYY-MM-DD")
    args = parser.parse_args()

    as_of = pd.Timestamp(args.date) if args.date else None

    log.info("=== Stage 6: Daily Evaluation ===")
    result = evaluate(as_of=as_of, send_alert=args.telegram)

    tweet = generate_tweet(result)
    tweet_path = OUTPUT_ALERTS / f"{result['eval_date']}_tweet.txt"
    tweet_path.write_text(tweet)

    print("\n--- TELEGRAM ALERT ---")
    print((OUTPUT_ALERTS / f"{result['eval_date']}_alert.txt").read_text())
    print("\n--- TWEET ---")
    print(tweet)
    print(f"\n({len(tweet)} chars)")


if __name__ == "__main__":
    main()
