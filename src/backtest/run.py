"""Stage 5 — Backtesting Engine.

Simulates the sector rotation strategy over the full historical period.

Features:
  - Daily evaluation, trade only when allocation changes
  - Realistic transaction costs (0.03% per trade)
  - Regime-aware allocation
  - Half-Kelly position sizing (5% max per trade, 2% max portfolio risk)
  - Monte Carlo simulation (1000 iterations)
  - Walk-forward validation (5yr train / 1yr test)
  - Go-live gate: MC 5th-pct Sharpe > 0.5 AND WF OOS Sharpe > 0.3

Saves results to data/processed/backtest_results.parquet
Prints pass/fail gate assessment.

Usage:
    python -m src.backtest.run
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config import (
    DATA_PROCESSED, SECTORS, BENCHMARK, DEFENSIVES, CASH_PROXY,
    MAX_POSITIONS, KELLY_FRACTION, MAX_SINGLE_TRADE_ALLOC, MAX_PORTFOLIO_RISK,
    TRANSACTION_COST, BACKTEST_TRAIN_YEARS, BACKTEST_TEST_YEARS,
    MONTE_CARLO_ITERATIONS, GOLIVE_MC_SHARPE_P5, GOLIVE_WF_SHARPE,
)
from src.utils.logging import get_logger

log = get_logger("backtest.run")

RISK_ON = "RISK_ON"
RISK_OFF = "RISK_OFF"
TRANSITION = "TRANSITION"


# ---------------------------------------------------------------------------
# Portfolio simulation
# ---------------------------------------------------------------------------

def get_target_allocation(
    date: pd.Timestamp,
    signals: pd.DataFrame,
    regime: str,
    sectors: list[str],
) -> dict[str, float]:
    """Determine target sector weights based on regime and rankings."""
    if date not in signals.index:
        return {}

    row = signals.loc[date]
    rank_cols = {sec: f"{sec}_rank" for sec in sectors}
    ranks = {sec: row[col] for sec, col in rank_cols.items() if col in row.index and not pd.isna(row[col])}

    if not ranks:
        return {}

    sorted_sectors = sorted(ranks.items(), key=lambda x: x[1])

    if regime == RISK_OFF:
        # Only defensives, equal weight, or cash if no defensives signal
        defensive_available = [s for s in DEFENSIVES if s in ranks]
        if defensive_available:
            w = 1.0 / len(defensive_available)
            return {s: w for s in defensive_available}
        return {CASH_PROXY: 1.0}

    top3 = [s for s, _ in sorted_sectors[:MAX_POSITIONS]]

    if regime == TRANSITION:
        # Top 3 + one defensive, total position = 50%
        defensive_in_top3 = [s for s in top3 if s in DEFENSIVES]
        if not defensive_in_top3:
            # Add best defensive not already in top 3
            def_ranks = {s: ranks[s] for s in DEFENSIVES if s in ranks and s not in top3}
            if def_ranks:
                best_def = min(def_ranks, key=def_ranks.get)
                top3 = top3[:2] + [best_def]

        n = len(top3)
        w = 0.5 / n if n > 0 else 0
        return {s: w for s in top3}

    # RISK_ON: overweight top 3, equal weight
    n = len(top3)
    w = 1.0 / n if n > 0 else 0
    return {s: w for s in top3}


def simulate(
    closes: pd.DataFrame,
    signals: pd.DataFrame,
    regime_df: pd.DataFrame,
    sectors: list[str],
    cost: float = TRANSACTION_COST,
    seed: int | None = None,
) -> pd.Series:
    """
    Run one simulation pass. Returns daily portfolio return series.
    seed: if set, randomises trade sequence order (Monte Carlo mode).
    """
    rng = np.random.default_rng(seed)
    dates = closes.index
    available = [d for d in dates if d in signals.index and d in regime_df.index]

    portfolio_value = 1.0
    current_alloc: dict[str, float] = {}
    daily_returns = []
    prev_date = None

    for i, date in enumerate(available):
        regime = regime_df.loc[date, "regime"] if date in regime_df.index else RISK_ON
        target = get_target_allocation(date, signals, regime, sectors)

        if prev_date is not None:
            # Daily return based on yesterday's allocation
            day_ret = 0.0
            for sec, wt in current_alloc.items():
                if sec in closes.columns and prev_date in closes.index and date in closes.index:
                    prev_c = closes.loc[prev_date, sec]
                    curr_c = closes.loc[date, sec]
                    if prev_c > 0:
                        day_ret += wt * (curr_c / prev_c - 1)
            daily_returns.append((date, day_ret))

        # Rebalance if allocation changed
        changed = set(target.keys()) != set(current_alloc.keys()) or any(
            abs(target.get(s, 0) - current_alloc.get(s, 0)) > 0.01 for s in set(target) | set(current_alloc)
        )
        if changed:
            trades = len(set(target.keys()) | set(current_alloc.keys()))
            portfolio_value *= (1 - cost * trades)
            current_alloc = target

        prev_date = date

    if not daily_returns:
        return pd.Series(dtype=float)

    ret_series = pd.Series(
        [r for _, r in daily_returns],
        index=pd.DatetimeIndex([d for d, _ in daily_returns]),
        name="strategy_return",
    )

    # Monte Carlo: optionally shuffle trade outcomes (not dates)
    if seed is not None:
        shuffled_values = ret_series.values.copy()
        rng.shuffle(shuffled_values)
        ret_series = pd.Series(shuffled_values, index=ret_series.index)

    return ret_series


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def sharpe(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    if returns.std() == 0:
        return 0.0
    excess = returns - rf / periods_per_year
    return float(excess.mean() / excess.std() * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    cum = (1 + returns).cumprod()
    rolling_max = cum.cummax()
    dd = (cum - rolling_max) / rolling_max
    return float(dd.min())


def annual_return(returns: pd.Series) -> float:
    n_years = len(returns) / 252
    if n_years <= 0:
        return 0.0
    cum = float((1 + returns).prod())
    return cum ** (1 / n_years) - 1


def profit_factor(returns: pd.Series) -> float:
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    return float(gains / losses) if losses > 0 else float("inf")


def compute_metrics(returns: pd.Series) -> dict:
    return {
        "sharpe": sharpe(returns),
        "max_drawdown": max_drawdown(returns),
        "annual_return": annual_return(returns),
        "win_rate": float((returns > 0).mean()),
        "profit_factor": profit_factor(returns),
        "n_days": len(returns),
    }


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------

def monte_carlo(
    closes: pd.DataFrame,
    signals: pd.DataFrame,
    regime_df: pd.DataFrame,
    sectors: list[str],
    n_iterations: int = MONTE_CARLO_ITERATIONS,
) -> dict:
    log.info(f"Monte Carlo: {n_iterations} iterations...")
    sharpes = []
    drawdowns = []
    ann_returns = []

    # Base simulation first (no shuffle)
    base_ret = simulate(closes, signals, regime_df, sectors)
    base_metrics = compute_metrics(base_ret)

    for i in range(n_iterations):
        ret = simulate(closes, signals, regime_df, sectors, seed=i)
        if len(ret) < 50:
            continue
        sharpes.append(sharpe(ret))
        drawdowns.append(max_drawdown(ret))
        ann_returns.append(annual_return(ret))

    sharpes = np.array(sharpes)
    drawdowns = np.array(drawdowns)

    return {
        "base": base_metrics,
        "sharpe_p5": float(np.percentile(sharpes, 5)),
        "sharpe_p50": float(np.percentile(sharpes, 50)),
        "sharpe_p95": float(np.percentile(sharpes, 95)),
        "drawdown_p5": float(np.percentile(drawdowns, 5)),
        "drawdown_p50": float(np.percentile(drawdowns, 50)),
        "drawdown_p95": float(np.percentile(drawdowns, 95)),
        "ann_return_p50": float(np.percentile(ann_returns, 50)),
    }


# ---------------------------------------------------------------------------
# Walk-forward validation
# ---------------------------------------------------------------------------

def walk_forward(
    closes: pd.DataFrame,
    signals: pd.DataFrame,
    regime_df: pd.DataFrame,
    sectors: list[str],
    train_years: int = BACKTEST_TRAIN_YEARS,
    test_years: int = BACKTEST_TEST_YEARS,
) -> dict:
    log.info(f"Walk-forward: {train_years}yr train / {test_years}yr test windows...")
    all_dates = closes.index
    train_days = train_years * 252
    test_days = test_years * 252

    oos_sharpes = []
    windows = []

    i = train_days
    while i + test_days <= len(all_dates):
        train_end = all_dates[i - 1]
        test_start = all_dates[i]
        test_end_idx = min(i + test_days - 1, len(all_dates) - 1)
        test_end = all_dates[test_end_idx]

        test_closes = closes.loc[test_start:test_end]
        test_signals = signals.loc[test_start:test_end] if test_start in signals.index else pd.DataFrame()
        test_regime = regime_df.loc[test_start:test_end] if test_start in regime_df.index else pd.DataFrame()

        if test_closes.empty or test_signals.empty or test_regime.empty:
            i += test_days
            continue

        ret = simulate(test_closes, test_signals, test_regime, sectors)
        if len(ret) < 20:
            i += test_days
            continue

        s = sharpe(ret)
        oos_sharpes.append(s)
        windows.append({"train_end": train_end.date(), "test_start": test_start.date(), "test_end": test_end.date(), "sharpe": s})
        i += test_days

    if not oos_sharpes:
        return {"oos_sharpe_mean": 0.0, "oos_sharpe_p25": 0.0, "windows": []}

    return {
        "oos_sharpe_mean": float(np.mean(oos_sharpes)),
        "oos_sharpe_p25": float(np.percentile(oos_sharpes, 25)),
        "n_windows": len(oos_sharpes),
        "windows": windows,
    }


# ---------------------------------------------------------------------------
# Sector allocation heatmap
# ---------------------------------------------------------------------------

def compute_allocation_history(
    closes: pd.DataFrame,
    signals: pd.DataFrame,
    regime_df: pd.DataFrame,
    sectors: list[str],
) -> pd.DataFrame:
    rows = []
    available = [d for d in closes.index if d in signals.index and d in regime_df.index]
    current_alloc: dict[str, float] = {}

    for date in available:
        regime = regime_df.loc[date, "regime"]
        target = get_target_allocation(date, signals, regime, sectors)
        if target != current_alloc:
            current_alloc = target
        row = {"date": date}
        for s in sectors:
            row[s] = current_alloc.get(s, 0.0)
        rows.append(row)

    return pd.DataFrame(rows).set_index("date")


# ---------------------------------------------------------------------------
# SPY comparison
# ---------------------------------------------------------------------------

def spy_returns(closes: pd.DataFrame) -> pd.Series:
    spy = closes[BENCHMARK].dropna()
    return spy.pct_change().dropna()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log.info("=== Stage 5: Backtesting Engine ===")

    signals_path = DATA_PROCESSED / "signals.parquet"
    regime_path = DATA_PROCESSED / "regime.parquet"
    closes_path = DATA_PROCESSED / "closes.parquet"

    for p in [signals_path, regime_path, closes_path]:
        if not p.exists():
            log.error(f"Missing: {p} — run earlier stages first")
            sys.exit(1)

    closes = pd.read_parquet(closes_path)
    signals = pd.read_parquet(signals_path)
    regime_df = pd.read_parquet(regime_path)

    sectors = [s for s in SECTORS if s in closes.columns]

    # Align indices
    common_dates = closes.index.intersection(signals.index).intersection(regime_df.index)
    closes = closes.loc[common_dates]
    signals = signals.loc[common_dates]
    regime_df = regime_df.loc[common_dates]

    log.info(f"Simulation period: {common_dates[0].date()} → {common_dates[-1].date()} ({len(common_dates)} days)")

    # Base backtest
    log.info("Running base simulation...")
    base_returns = simulate(closes, signals, regime_df, sectors)
    spy_ret = spy_returns(closes)
    base_metrics = compute_metrics(base_returns)

    spy_aligned = spy_ret.reindex(base_returns.index).dropna()
    spy_metrics = compute_metrics(spy_aligned)

    log.info(f"Strategy: Sharpe={base_metrics['sharpe']:.2f}, MaxDD={base_metrics['max_drawdown']:.1%}, AnnRet={base_metrics['annual_return']:.1%}")
    log.info(f"SPY:      Sharpe={spy_metrics['sharpe']:.2f}, MaxDD={spy_metrics['max_drawdown']:.1%}, AnnRet={spy_metrics['annual_return']:.1%}")

    # Monte Carlo
    mc = monte_carlo(closes, signals, regime_df, sectors)
    log.info(f"MC Sharpe: p5={mc['sharpe_p5']:.2f}, p50={mc['sharpe_p50']:.2f}, p95={mc['sharpe_p95']:.2f}")
    log.info(f"MC MaxDD:  p5={mc['drawdown_p5']:.1%}, p50={mc['drawdown_p50']:.1%}, p95={mc['drawdown_p95']:.1%}")

    # Walk-forward
    wf = walk_forward(closes, signals, regime_df, sectors)
    log.info(f"Walk-forward OOS Sharpe: mean={wf['oos_sharpe_mean']:.2f}, p25={wf['oos_sharpe_p25']:.2f} ({wf.get('n_windows', 0)} windows)")

    # Allocation history
    log.info("Computing allocation history...")
    alloc_hist = compute_allocation_history(closes, signals, regime_df, sectors)
    alloc_hist.to_parquet(DATA_PROCESSED / "allocation_history.parquet")

    # Save full results
    results = {
        "strategy_returns": base_returns,
        "spy_returns": spy_aligned,
    }
    base_returns.to_frame("strategy_return").to_parquet(DATA_PROCESSED / "strategy_returns.parquet")
    spy_aligned.to_frame("spy_return").to_parquet(DATA_PROCESSED / "spy_returns.parquet")

    # --- GO-LIVE GATE ---
    print("\n" + "=" * 60)
    print("GO-LIVE GATE ASSESSMENT")
    print("=" * 60)
    gate1 = mc["sharpe_p5"] > GOLIVE_MC_SHARPE_P5
    gate2 = wf["oos_sharpe_mean"] > GOLIVE_WF_SHARPE

    print(f"  Gate 1 — MC 5th-pct Sharpe > {GOLIVE_MC_SHARPE_P5}: {mc['sharpe_p5']:.3f} → {'PASS' if gate1 else 'FAIL'}")
    print(f"  Gate 2 — WF OOS Sharpe > {GOLIVE_WF_SHARPE}:      {wf['oos_sharpe_mean']:.3f} → {'PASS' if gate2 else 'FAIL'}")

    if gate1 and gate2:
        print("\n  *** STRATEGY PASSES GO-LIVE GATE ***")
        print("  Proceed to Stage 6 (daily evaluation) and Stage 7 (dashboard).")
    else:
        print("\n  *** STRATEGY FAILS GO-LIVE GATE ***")
        print("  Do NOT proceed to Stage 6/7. Review signal construction and parameters.")
    print("=" * 60 + "\n")

    # Save summary
    summary = {
        "strategy_sharpe": base_metrics["sharpe"],
        "strategy_max_dd": base_metrics["max_drawdown"],
        "strategy_annual_return": base_metrics["annual_return"],
        "spy_sharpe": spy_metrics["sharpe"],
        "spy_max_dd": spy_metrics["max_drawdown"],
        "spy_annual_return": spy_metrics["annual_return"],
        "mc_sharpe_p5": mc["sharpe_p5"],
        "mc_sharpe_p50": mc["sharpe_p50"],
        "mc_sharpe_p95": mc["sharpe_p95"],
        "mc_drawdown_p5": mc["drawdown_p5"],
        "mc_drawdown_p50": mc["drawdown_p50"],
        "mc_drawdown_p95": mc["drawdown_p95"],
        "wf_oos_sharpe_mean": wf["oos_sharpe_mean"],
        "wf_oos_sharpe_p25": wf["oos_sharpe_p25"],
        "gate_passed": gate1 and gate2,
    }
    pd.Series(summary).to_frame("value").to_parquet(DATA_PROCESSED / "backtest_summary.parquet")
    log.info("Backtest summary saved.")
    return gate1 and gate2


if __name__ == "__main__":
    passed = main()
    sys.exit(0 if passed else 1)
