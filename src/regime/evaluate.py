"""Stage 3 — Regime Filter.

Classifies each trading day as RISK_ON, RISK_OFF, or TRANSITION.

Inputs (from data/processed/):
  - closes.parquet     (SPY close)
  - regime_raw.parquet (_VIX, TLT, HYG, IEI close)

Output:
  - data/processed/regime.parquet

Regime rules:
  RISK_ON   : SPY > 200dma  AND VIX < 28   AND HYG/IEI rising
  RISK_OFF  : SPY < 200dma  OR  VIX > 28   OR  HYG/IEI falls >2σ
  TRANSITION: mixed signals

Usage:
    python -m src.regime.evaluate
"""

import numpy as np
import pandas as pd

from src.utils.config import (
    DATA_PROCESSED, BENCHMARK,
    MA_LONG, VIX_THRESHOLD, HYG_IEI_STD_THRESHOLD,
)
from src.utils.logging import get_logger

log = get_logger("regime.evaluate")

RISK_ON = "RISK_ON"
RISK_OFF = "RISK_OFF"
TRANSITION = "TRANSITION"


def compute_regime(closes: pd.DataFrame, regime_raw: pd.DataFrame) -> pd.DataFrame:
    spy = closes[BENCHMARK].dropna()

    # --- SPY vs 200-day MA ---
    spy_ma200 = spy.rolling(MA_LONG, min_periods=MA_LONG).mean()
    spy_above_ma = (spy > spy_ma200).reindex(closes.index)

    # --- VIX ---
    vix = regime_raw["_VIX"].reindex(closes.index)
    vix_low = vix < VIX_THRESHOLD
    vix_high = vix >= VIX_THRESHOLD

    # --- HYG / IEI ratio ---
    hyg = regime_raw["HYG"].reindex(closes.index)
    iei = regime_raw["IEI"].reindex(closes.index)
    hyg_iei = (hyg / iei.replace(0, np.nan)).rename("hyg_iei")

    # Rising = 20-day return positive
    hyg_iei_ret = hyg_iei.pct_change(20)
    hyg_iei_rising = hyg_iei_ret > 0

    # "Falling sharply" = 5-day rolling z-score of daily changes < -2σ
    hyg_iei_daily = hyg_iei.pct_change()
    hyg_iei_mean = hyg_iei_daily.rolling(63, min_periods=20).mean()
    hyg_iei_std = hyg_iei_daily.rolling(63, min_periods=20).std()
    hyg_iei_zscore = (hyg_iei_daily - hyg_iei_mean) / hyg_iei_std.replace(0, np.nan)
    hyg_iei_crash = hyg_iei_zscore < -HYG_IEI_STD_THRESHOLD

    # --- Classify ---
    risk_on_condition = spy_above_ma & vix_low & hyg_iei_rising
    risk_off_condition = (~spy_above_ma) | vix_high | hyg_iei_crash

    regime = pd.Series(TRANSITION, index=closes.index, name="regime")
    regime[risk_on_condition.fillna(False)] = RISK_ON
    regime[risk_off_condition.fillna(False) & ~risk_on_condition.fillna(False)] = RISK_OFF

    # Build detailed output
    out = pd.DataFrame({
        "regime": regime,
        "spy_close": spy.reindex(closes.index),
        "spy_ma200": spy_ma200.reindex(closes.index),
        "spy_above_ma200": spy_above_ma,
        "vix": vix,
        "vix_low": vix_low,
        "hyg_iei": hyg_iei,
        "hyg_iei_rising": hyg_iei_rising,
        "hyg_iei_crash": hyg_iei_crash,
        "hyg_iei_zscore": hyg_iei_zscore,
    })
    out.index.name = "date"
    return out


def load_and_evaluate() -> pd.DataFrame:
    closes_path = DATA_PROCESSED / "closes.parquet"
    regime_path = DATA_PROCESSED / "regime_raw.parquet"

    if not closes_path.exists():
        raise FileNotFoundError(f"closes.parquet not found — run Stage 1 first: {closes_path}")
    if not regime_path.exists():
        raise FileNotFoundError(f"regime_raw.parquet not found — run Stage 1 first: {regime_path}")

    closes = pd.read_parquet(closes_path)
    regime_raw = pd.read_parquet(regime_path)

    regime = compute_regime(closes, regime_raw)

    out = DATA_PROCESSED / "regime.parquet"
    regime.to_parquet(out)

    counts = regime["regime"].value_counts()
    log.info(f"Regime classification complete → {out}")
    log.info(f"  RISK_ON: {counts.get(RISK_ON, 0)} days")
    log.info(f"  TRANSITION: {counts.get(TRANSITION, 0)} days")
    log.info(f"  RISK_OFF: {counts.get(RISK_OFF, 0)} days")
    log.info(f"  Latest: {regime['regime'].dropna().iloc[-1]} ({regime.index[-1].date()})")
    return regime


def main():
    log.info("=== Stage 3: Regime Filter ===")
    load_and_evaluate()


if __name__ == "__main__":
    main()
