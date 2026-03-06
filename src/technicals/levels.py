"""Stage 4 — Technical Levels.

For a given ticker and date, calculates:
  - Fibonacci retracement/extension levels (from most recent significant swing)
  - Prior swing highs/lows (last 3 each, with min 3% move and 10+ days apart)
  - Anchored VWAP from: 52-week low, momentum trend start, most recent pivot
  - ATR(14) trailing stop (2x ATR below highest close since entry)
  - Confluence zones (multiple methods agree within 1%)
  - Stop loss (tighter of Fib 61.8% and 2x ATR trailing)
  - Target prices (Fib 127.2% and 161.8%, nearest prior swing high, AVWAP resistance)

Usage:
    python -m src.technicals.levels          # compute levels for all sectors on latest date
    python -m src.technicals.levels --date 2024-01-15  # specific date
"""

import argparse
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from src.utils.config import (
    DATA_RAW, DATA_PROCESSED, SECTORS,
    SWING_MIN_PCT, SWING_MIN_DAYS,
    FIB_STOP_LEVEL, FIB_TARGET1, FIB_TARGET2, FIB_ENTRY_PULLBACK,
    ATR_PERIOD, ATR_TRAIL_MULT,
    CONFLUENCE_ZONE_PCT,
)
from src.utils.logging import get_logger

log = get_logger("technicals.levels")


@dataclass
class SwingPoint:
    date: pd.Timestamp
    price: float
    kind: str  # 'high' or 'low'


@dataclass
class TechnicalLevels:
    ticker: str
    as_of: pd.Timestamp
    close: float
    atr: float
    # Fibonacci
    swing_low: float = None
    swing_high: float = None
    fib_382: float = None   # entry zone on pullback
    fib_618_stop: float = None  # primary stop
    fib_1272_target: float = None
    fib_1618_target: float = None
    # Swings
    prior_swing_lows: list[float] = field(default_factory=list)
    prior_swing_highs: list[float] = field(default_factory=list)
    swing_low_support: float = None   # nearest prior swing low below close
    swing_high_resistance: float = None  # nearest prior swing high above close
    # AVWAP
    avwap_52w_low: float = None
    avwap_momentum_start: float = None
    avwap_last_pivot: float = None
    # ATR trailing stop (requires entry price — computed at trade time)
    atr_trail_stop: float = None  # 2x ATR below close (as-of stop if no entry)
    # Confluence
    stop_loss: float = None
    target1: float = None
    target2: float = None
    confluence_stop: bool = False
    confluence_target1: bool = False
    conviction: str = "low"


# ---------------------------------------------------------------------------
# Swing detection
# ---------------------------------------------------------------------------

def find_swings(
    close: pd.Series,
    min_pct: float = SWING_MIN_PCT,
    min_days: int = SWING_MIN_DAYS,
    lookback: int = 252,
) -> list[SwingPoint]:
    """Identify significant swing highs and lows."""
    data = close.iloc[-lookback:] if len(close) > lookback else close
    swings: list[SwingPoint] = []
    last_swing_idx = -min_days - 1
    last_swing_price = data.iloc[0]
    direction = None

    for i in range(1, len(data)):
        if i - last_swing_idx < min_days:
            continue
        curr = data.iloc[i]
        move = (curr - last_swing_price) / last_swing_price

        if abs(move) < min_pct:
            continue

        if move > 0 and direction != "up":
            swings.append(SwingPoint(data.index[i], curr, "high"))
            last_swing_idx = i
            last_swing_price = curr
            direction = "up"
        elif move < 0 and direction != "down":
            swings.append(SwingPoint(data.index[i], curr, "low"))
            last_swing_idx = i
            last_swing_price = curr
            direction = "down"

    return swings


def most_recent_swing_range(swings: list[SwingPoint]) -> tuple[float | None, float | None]:
    """Return (swing_low, swing_high) of the most recent complete swing."""
    if len(swings) < 2:
        return None, None
    # Find most recent pair of low-high or high-low
    for i in range(len(swings) - 1, 0, -1):
        s1, s2 = swings[i - 1], swings[i]
        if s1.kind == "low" and s2.kind == "high":
            return s1.price, s2.price
        if s1.kind == "high" and s2.kind == "low":
            return s2.price, s1.price
    return None, None


# ---------------------------------------------------------------------------
# Fibonacci levels
# ---------------------------------------------------------------------------

def fib_levels(swing_low: float, swing_high: float) -> dict[str, float]:
    rng = swing_high - swing_low
    return {
        "fib_382": swing_high - 0.382 * rng,
        "fib_618": swing_high - 0.618 * rng,
        "fib_1272": swing_low + 1.272 * rng,
        "fib_1618": swing_low + 1.618 * rng,
    }


# ---------------------------------------------------------------------------
# Anchored VWAP
# ---------------------------------------------------------------------------

def anchored_vwap(df: pd.DataFrame, anchor_date: pd.Timestamp) -> float | None:
    """VWAP anchored from anchor_date to end of df."""
    sub = df[df.index >= anchor_date]
    if len(sub) < 2:
        return None
    typical = (sub["high"] + sub["low"] + sub["close"]) / 3
    cum_tvol = (typical * sub["volume"]).cumsum()
    cum_vol = sub["volume"].cumsum()
    avwap = cum_tvol / cum_vol.replace(0, np.nan)
    return float(avwap.iloc[-1]) if not avwap.empty else None


def find_52w_low_date(close: pd.Series) -> pd.Timestamp | None:
    window = close.iloc[-252:] if len(close) > 252 else close
    if window.empty:
        return None
    return window.idxmin()


def find_momentum_start(close: pd.Series, window: int = 63) -> pd.Timestamp | None:
    """Approximate momentum trend start: the lowest point in the past 3 months."""
    sub = close.iloc[-window:] if len(close) > window else close
    if sub.empty:
        return None
    return sub.idxmin()


def find_last_pivot(swings: list[SwingPoint]) -> pd.Timestamp | None:
    if not swings:
        return None
    return swings[-1].date


# ---------------------------------------------------------------------------
# ATR trailing stop
# ---------------------------------------------------------------------------

def atr_trailing_stop(df: pd.DataFrame, entry_price: float | None = None, multiplier: float = ATR_TRAIL_MULT) -> float:
    """
    If entry_price given: highest close since entry, then 2x ATR below.
    Otherwise: 2x ATR below current close (as-of stop).
    """
    atr_series = _calc_atr(df, ATR_PERIOD)
    current_atr = float(atr_series.iloc[-1])
    if entry_price is not None:
        # Find highest close since entry (approximate — use last 63 days)
        max_since_entry = df["close"].iloc[-63:].max()
    else:
        max_since_entry = float(df["close"].iloc[-1])
    return max_since_entry - multiplier * current_atr


def _calc_atr(df: pd.DataFrame, period: int) -> pd.Series:
    hi, lo, cl = df["high"], df["low"], df["close"]
    prev_cl = cl.shift(1)
    tr = pd.concat([hi - lo, (hi - prev_cl).abs(), (lo - prev_cl).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period).mean()


# ---------------------------------------------------------------------------
# Confluence scoring
# ---------------------------------------------------------------------------

def find_confluence(levels: list[float], zone_pct: float = CONFLUENCE_ZONE_PCT) -> list[float]:
    """Return levels that have at least one other level within zone_pct."""
    confluent = []
    for i, lvl in enumerate(levels):
        for j, other in enumerate(levels):
            if i != j and abs(lvl - other) / lvl < zone_pct:
                confluent.append(lvl)
                break
    return confluent


# ---------------------------------------------------------------------------
# Main level computation
# ---------------------------------------------------------------------------

def compute_levels(ticker: str, as_of: pd.Timestamp | None = None) -> TechnicalLevels | None:
    raw_path = DATA_RAW / f"{ticker}.parquet"
    if not raw_path.exists():
        log.warning(f"{ticker}: raw parquet not found")
        return None

    df = pd.read_parquet(raw_path)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    if as_of is not None:
        df = df[df.index <= as_of]

    if len(df) < 60:
        log.warning(f"{ticker}: insufficient data ({len(df)} rows)")
        return None

    close = df["close"]
    current_close = float(close.iloc[-1])
    current_date = close.index[-1]

    atr_series = _calc_atr(df, ATR_PERIOD)
    current_atr = float(atr_series.iloc[-1])

    lvl = TechnicalLevels(ticker=ticker, as_of=current_date, close=current_close, atr=current_atr)

    # --- Swings ---
    swings = find_swings(close)
    swing_lows = [s for s in swings if s.kind == "low"]
    swing_highs = [s for s in swings if s.kind == "high"]

    lvl.prior_swing_lows = sorted([s.price for s in swing_lows[-3:]])
    lvl.prior_swing_highs = sorted([s.price for s in swing_highs[-3:]])

    # Nearest swing low below current close
    lows_below = [p for p in lvl.prior_swing_lows if p < current_close]
    lvl.swing_low_support = max(lows_below) if lows_below else None

    # Nearest swing high above current close
    highs_above = [p for p in lvl.prior_swing_highs if p > current_close]
    lvl.swing_high_resistance = min(highs_above) if highs_above else None

    # --- Fibonacci ---
    swing_low_price, swing_high_price = most_recent_swing_range(swings)
    if swing_low_price and swing_high_price:
        lvl.swing_low = swing_low_price
        lvl.swing_high = swing_high_price
        fibs = fib_levels(swing_low_price, swing_high_price)
        lvl.fib_382 = fibs["fib_382"]
        lvl.fib_618_stop = fibs["fib_618"]
        lvl.fib_1272_target = fibs["fib_1272"]
        lvl.fib_1618_target = fibs["fib_1618"]

    # --- AVWAP ---
    anchor_52w = find_52w_low_date(close)
    anchor_mom = find_momentum_start(close)
    anchor_pivot = find_last_pivot(swings)

    if anchor_52w is not None:
        lvl.avwap_52w_low = anchored_vwap(df, anchor_52w)
    if anchor_mom is not None:
        lvl.avwap_momentum_start = anchored_vwap(df, anchor_mom)
    if anchor_pivot is not None:
        lvl.avwap_last_pivot = anchored_vwap(df, anchor_pivot)

    # --- ATR trailing stop ---
    lvl.atr_trail_stop = atr_trailing_stop(df, entry_price=None)

    # --- Final stop loss: tighter of Fib 61.8% and 2x ATR trail (must be below current close) ---
    stop_candidates = [x for x in [lvl.fib_618_stop, lvl.atr_trail_stop] if x is not None and x < current_close]
    if stop_candidates:
        lvl.stop_loss = max(stop_candidates)  # higher price = tighter stop = more capital protected

    # --- Targets (must be above current close) ---
    avwap_resistances = [
        x for x in [lvl.avwap_52w_low, lvl.avwap_momentum_start, lvl.avwap_last_pivot]
        if x is not None and x > current_close
    ]

    # Fib extensions are only valid if they're above current close
    fib_extensions = [
        x for x in [lvl.fib_1272_target, lvl.fib_1618_target]
        if x is not None and x > current_close
    ]

    all_targets = sorted([
        x for x in fib_extensions + ([lvl.swing_high_resistance] if lvl.swing_high_resistance else []) + avwap_resistances
        if x is not None and x > current_close
    ])

    # Fallback: if no structural levels found above close, use 2:1 risk/reward projection from stop
    if not all_targets and lvl.stop_loss is not None:
        risk = current_close - lvl.stop_loss
        all_targets = [current_close + 2.0 * risk, current_close + 3.0 * risk]

    if all_targets:
        lvl.target1 = all_targets[0]
        lvl.target2 = all_targets[1] if len(all_targets) > 1 else (
            current_close + 3.0 * (current_close - lvl.stop_loss) if lvl.stop_loss else None
        )

    # --- Confluence ---
    stop_zone = [x for x in [lvl.fib_618_stop, lvl.atr_trail_stop, lvl.swing_low_support] if x is not None]
    confluent_stops = find_confluence(stop_zone)
    lvl.confluence_stop = len(confluent_stops) >= 2

    t1_zone = [x for x in [lvl.fib_1272_target, lvl.swing_high_resistance] + avwap_resistances if x is not None]
    confluent_targets = find_confluence(t1_zone)
    lvl.confluence_target1 = len(confluent_targets) >= 2

    return lvl


def levels_to_dict(lvl: TechnicalLevels) -> dict:
    return {
        "ticker": lvl.ticker,
        "as_of": lvl.as_of,
        "close": lvl.close,
        "atr": lvl.atr,
        "stop_loss": lvl.stop_loss,
        "target1": lvl.target1,
        "target2": lvl.target2,
        "fib_382": lvl.fib_382,
        "fib_618_stop": lvl.fib_618_stop,
        "fib_1272_target": lvl.fib_1272_target,
        "fib_1618_target": lvl.fib_1618_target,
        "swing_low_support": lvl.swing_low_support,
        "swing_high_resistance": lvl.swing_high_resistance,
        "avwap_52w_low": lvl.avwap_52w_low,
        "avwap_momentum_start": lvl.avwap_momentum_start,
        "avwap_last_pivot": lvl.avwap_last_pivot,
        "atr_trail_stop": lvl.atr_trail_stop,
        "confluence_stop": lvl.confluence_stop,
        "confluence_target1": lvl.confluence_target1,
    }


def compute_all_levels(as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    log.info("=== Stage 4: Technical Levels ===")
    rows = []
    for ticker in SECTORS:
        lvl = compute_levels(ticker, as_of=as_of)
        if lvl is not None:
            rows.append(levels_to_dict(lvl))

    if not rows:
        log.error("No levels computed")
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("ticker")
    out = DATA_PROCESSED / "levels.parquet"
    df.to_parquet(out)
    log.info(f"Levels saved → {out} ({len(df)} sectors)")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="As-of date YYYY-MM-DD")
    args = parser.parse_args()
    as_of = pd.Timestamp(args.date) if args.date else None
    compute_all_levels(as_of=as_of)


if __name__ == "__main__":
    main()
