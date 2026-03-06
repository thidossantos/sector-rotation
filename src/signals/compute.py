"""Stage 2 — Signal Construction.

Computes for each sector on each date:
  - Vol-adjusted momentum composite score (primary driver)
  - RSI(14) timing filter flags
  - OBV divergence rank adjustment
  - MACD histogram slope penalty/boost
  - Final composite rank (1 = strongest)

Saves to data/processed/signals.parquet (MultiIndex: date x ticker).

Usage:
    python -m src.signals.compute
"""

import numpy as np
import pandas as pd

from src.utils.config import (
    DATA_PROCESSED, DATA_RAW, SECTORS, BENCHMARK,
    MOM_WINDOWS, MOM_WEIGHTS,
    RSI_PERIOD, RSI_OVERBOUGHT, RSI_OVERSOLD,
    OBV_DIVERGENCE_WINDOW,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    MACD_DECEL_WEEKS, MACD_DECEL_PENALTY, MACD_ACCEL_BOOST,
    ATR_PERIOD,
)
from src.utils.logging import get_logger

log = get_logger("signals.compute")


# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------

def vol_adj_momentum(close: pd.DataFrame) -> pd.DataFrame:
    """
    Compute vol-adjusted momentum for each sector.
    Returns DataFrame (date x sector) of composite momentum scores.
    """
    scores = pd.DataFrame(index=close.index)
    vol_3m = close.pct_change().rolling(MOM_WINDOWS["3m"], min_periods=40).std() * np.sqrt(252)

    for col in close.columns:
        if col == BENCHMARK:
            continue
        raw_mom = sum(
            close[col].pct_change(w) * weight
            for label, w in MOM_WINDOWS.items()
            if label in MOM_WEIGHTS
            for _, weight in [("", MOM_WEIGHTS.get(label, 0))]
            if label != "12m"
        )
        # Cleaner version:
        raw_mom = (
            close[col].pct_change(MOM_WINDOWS["1m"]) * MOM_WEIGHTS["1m"] +
            close[col].pct_change(MOM_WINDOWS["3m"]) * MOM_WEIGHTS["3m"] +
            close[col].pct_change(MOM_WINDOWS["6m"]) * MOM_WEIGHTS["6m"]
        )
        vol = vol_3m[col].replace(0, np.nan)
        scores[col] = raw_mom / vol

    return scores


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).rename("rsi")


def rsi_flags(close: pd.DataFrame) -> pd.DataFrame:
    """
    Returns DataFrame with columns: {ticker}_rsi, {ticker}_rsi_ob, {ticker}_rsi_os
    rsi_ob = True if RSI > RSI_OVERBOUGHT (delay entry signal)
    rsi_os = True if RSI < RSI_OVERSOLD  (don't underweight)
    """
    results = {}
    for col in close.columns:
        if col == BENCHMARK:
            continue
        rsi = compute_rsi(close[col])
        results[f"{col}_rsi"] = rsi
        results[f"{col}_rsi_ob"] = rsi > RSI_OVERBOUGHT
        results[f"{col}_rsi_os"] = rsi < RSI_OVERSOLD
    return pd.DataFrame(results, index=close.index)


# ---------------------------------------------------------------------------
# OBV divergence
# ---------------------------------------------------------------------------

def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = close.diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    return (direction * volume).cumsum().rename("obv")


def obv_divergence(close: pd.DataFrame, volumes: dict[str, pd.Series], window: int = OBV_DIVERGENCE_WINDOW) -> pd.DataFrame:
    """
    Returns DataFrame of OBV divergence rank adjustments:
      +1 = positive divergence (price down, OBV up → boost)
      -1 = negative divergence (price up, OBV down → reduce)
       0 = no divergence
    """
    results = {}
    for col in close.columns:
        if col == BENCHMARK or col not in volumes:
            continue
        obv = compute_obv(close[col], volumes[col])
        price_trend = close[col].rolling(window).apply(lambda x: 1 if x[-1] > x[0] else -1, raw=True)
        obv_trend = obv.rolling(window).apply(lambda x: 1 if x[-1] > x[0] else -1, raw=True)
        diverge = pd.Series(0, index=close.index)
        diverge[(price_trend > 0) & (obv_trend < 0)] = -1  # negative: price up, OBV down
        diverge[(price_trend < 0) & (obv_trend > 0)] = 1   # positive: price down, OBV up
        results[f"{col}_obv_adj"] = diverge
    return pd.DataFrame(results, index=close.index)


# ---------------------------------------------------------------------------
# MACD histogram slope
# ---------------------------------------------------------------------------

def compute_macd_hist(close: pd.Series) -> pd.Series:
    ema_fast = close.ewm(span=MACD_FAST, min_periods=MACD_FAST).mean()
    ema_slow = close.ewm(span=MACD_SLOW, min_periods=MACD_SLOW).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=MACD_SIGNAL, min_periods=MACD_SIGNAL).mean()
    return (macd_line - signal_line).rename("macd_hist")


def macd_score_adjustment(close: pd.DataFrame, weeks: int = MACD_DECEL_WEEKS) -> pd.DataFrame:
    """
    Returns multiplier per sector:
      (1 - MACD_DECEL_PENALTY) if histogram declining for >= weeks*5 consecutive days
      (1 + MACD_ACCEL_BOOST)   if histogram accelerating for >= weeks*5 consecutive days
      1.0 otherwise
    """
    min_days = weeks * 5
    results = {}
    for col in close.columns:
        if col == BENCHMARK:
            continue
        hist = compute_macd_hist(close[col])
        hist_diff = hist.diff()

        # Rolling check: all days in window are declining / accelerating
        def _consecutive_flag(series, min_days):
            rolling_min = series.rolling(min_days, min_periods=min_days).min()
            rolling_max = series.rolling(min_days, min_periods=min_days).max()
            declining = (rolling_max < 0).astype(int)
            accelerating = (rolling_min > 0).astype(int)
            return declining, accelerating

        declining, accelerating = _consecutive_flag(hist_diff, min_days)
        multiplier = pd.Series(1.0, index=close.index)
        multiplier[declining == 1] = 1.0 - MACD_DECEL_PENALTY
        multiplier[accelerating == 1] = 1.0 + MACD_ACCEL_BOOST
        results[f"{col}_macd_mult"] = multiplier
        results[f"{col}_macd_hist"] = hist
    return pd.DataFrame(results, index=close.index)


# ---------------------------------------------------------------------------
# Composite score and ranking
# ---------------------------------------------------------------------------

def composite_scores(
    mom_scores: pd.DataFrame,
    obv_adj: pd.DataFrame,
    macd_adj: pd.DataFrame,
    sectors: list[str],
) -> pd.DataFrame:
    """
    Combine momentum with OBV rank adjustment and MACD multiplier.
    OBV adj shifts rank by ±1 after ranking; MACD multiplier scales raw score.
    Returns: composite_score (raw) and rank (1=best) per sector.
    """
    result = {}

    # Step 1: apply MACD multiplier to momentum
    adjusted = pd.DataFrame(index=mom_scores.index)
    for sec in sectors:
        mult_col = f"{sec}_macd_mult"
        if mult_col in macd_adj.columns and sec in mom_scores.columns:
            adjusted[sec] = mom_scores[sec] * macd_adj[mult_col]
        elif sec in mom_scores.columns:
            adjusted[sec] = mom_scores[sec]

    # Step 2: rank (ascending=False → rank 1 = highest score)
    ranks = adjusted.rank(axis=1, ascending=False, method="min")

    # Step 3: apply OBV rank adjustment (±1 shift in rank space)
    for sec in sectors:
        adj_col = f"{sec}_obv_adj"
        if adj_col in obv_adj.columns:
            ranks[sec] = (ranks[sec] - obv_adj[adj_col]).clip(lower=1)

    # Re-normalise ranks after OBV adjustment (ensure no ties cause issues)
    ranks = ranks.rank(axis=1, ascending=True, method="min")

    for sec in sectors:
        result[f"{sec}_score"] = adjusted.get(sec)
        result[f"{sec}_rank"] = ranks.get(sec)

    return pd.DataFrame(result, index=mom_scores.index)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_closes() -> pd.DataFrame:
    p = DATA_PROCESSED / "closes.parquet"
    if not p.exists():
        raise FileNotFoundError(f"closes.parquet not found — run Stage 1 first: {p}")
    return pd.read_parquet(p)


def load_volumes() -> dict[str, pd.Series]:
    volumes = {}
    for sec in SECTORS:
        p = DATA_RAW / f"{sec}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            if "volume" in df.columns:
                volumes[sec] = df["volume"]
    return volumes


def compute_all() -> pd.DataFrame:
    log.info("=== Stage 2: Signal Construction ===")
    closes = load_closes()
    volumes = load_volumes()

    sector_closes = closes[[s for s in SECTORS if s in closes.columns]]

    log.info("Computing momentum scores...")
    mom = vol_adj_momentum(closes)

    log.info("Computing RSI flags...")
    rsi = rsi_flags(sector_closes)

    log.info("Computing OBV divergence...")
    obv = obv_divergence(sector_closes, volumes)

    log.info("Computing MACD adjustments...")
    macd = macd_score_adjustment(sector_closes)

    log.info("Computing composite ranks...")
    comp = composite_scores(mom, obv, macd, [s for s in SECTORS if s in sector_closes.columns])

    # Merge everything into one wide signals DataFrame
    signals = pd.concat([comp, rsi, obv, macd], axis=1)
    signals.index.name = "date"

    out = DATA_PROCESSED / "signals.parquet"
    signals.to_parquet(out)
    log.info(f"Signals saved → {out} ({len(signals)} rows, {len(signals.columns)} columns)")
    return signals


def main():
    compute_all()


if __name__ == "__main__":
    main()
