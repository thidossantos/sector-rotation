"""Stage 1 — Data Pipeline.

Fetches daily OHLCV for all tickers from Yahoo Finance and stores as parquet.
Incremental: only pulls missing dates if the parquet already exists.

Also computes and stores per-sector:
  - Relative strength vs SPY over 1m/3m/6m/12m rolling windows
  - % trading days above 50-day MA (breadth proxy)
  - ATR(14)

Usage:
    python -m src.pipeline.fetch            # update all tickers
    python -m src.pipeline.fetch --full     # force full re-download
"""

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.utils.config import (
    ALL_TICKERS, DATA_RAW, DATA_PROCESSED, DATA_START,
    MOM_WINDOWS, ATR_PERIOD, MA_BREADTH, BENCHMARK,
)
from src.utils.logging import get_logger

log = get_logger("pipeline.fetch")


# ---------------------------------------------------------------------------
# Raw OHLCV
# ---------------------------------------------------------------------------

def raw_path(ticker: str) -> Path:
    return DATA_RAW / f"{ticker.replace('^', '_')}.parquet"


def load_existing(ticker: str) -> pd.DataFrame | None:
    p = raw_path(ticker)
    if p.exists():
        return pd.read_parquet(p)
    return None


def fetch_ticker(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    log.info(f"  Fetching {ticker} from {start}")
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        log.warning(f"  No data returned for {ticker}")
        return pd.DataFrame()
    # yfinance may return MultiIndex columns when downloading single ticker
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.to_datetime(raw.index).normalize()
    raw.index.name = "date"
    return raw[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)


def update_ticker(ticker: str, full: bool = False) -> pd.DataFrame:
    existing = None if full else load_existing(ticker)

    if existing is not None and not existing.empty:
        last = existing.index[-1].date()
        today = date.today()
        if last >= today - timedelta(days=1):
            log.info(f"  {ticker}: already current ({last})")
            return existing
        start = (last + timedelta(days=1)).isoformat()
    else:
        start = DATA_START

    new = fetch_ticker(ticker, start=start)
    if new.empty:
        return existing if existing is not None else pd.DataFrame()

    if existing is not None and not existing.empty:
        combined = pd.concat([existing, new])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    else:
        combined = new

    combined.to_parquet(raw_path(ticker))
    log.info(f"  {ticker}: saved {len(combined)} rows → {raw_path(ticker).name}")
    return combined


def fetch_all(full: bool = False) -> dict[str, pd.DataFrame]:
    data = {}
    for ticker in ALL_TICKERS:
        try:
            df = update_ticker(ticker, full=full)
            if not df.empty:
                data[ticker] = df
        except Exception as e:
            log.error(f"  Failed to fetch {ticker}: {e}")
    return data


# ---------------------------------------------------------------------------
# Derived features (stored in data/processed/)
# ---------------------------------------------------------------------------

def compute_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    hi, lo, cl = df["high"], df["low"], df["close"]
    prev_cl = cl.shift(1)
    tr = pd.concat([hi - lo, (hi - prev_cl).abs(), (lo - prev_cl).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period).mean().rename("atr")


def compute_relative_strength(sector_close: pd.Series, spy_close: pd.Series, windows: dict) -> pd.DataFrame:
    """Rolling return ratio: sector return / SPY return for each window."""
    results = {}
    for label, w in windows.items():
        sec_ret = sector_close.pct_change(w)
        spy_ret = spy_close.pct_change(w)
        # Avoid divide-by-zero
        rs = sec_ret / spy_ret.replace(0, np.nan)
        results[f"rs_{label}"] = rs
    return pd.DataFrame(results, index=sector_close.index)


def compute_breadth(df: pd.DataFrame, ma_period: int = MA_BREADTH, window: int = 252) -> pd.Series:
    """Rolling % of trading days where close > MA(50)."""
    above = (df["close"] > df["close"].rolling(ma_period, min_periods=ma_period).mean()).astype(float)
    return above.rolling(window, min_periods=20).mean().rename("breadth_pct")


def compute_and_store_features(data: dict[str, pd.DataFrame]) -> None:
    spy = data.get(BENCHMARK)
    if spy is None:
        log.error("SPY data missing — cannot compute relative strength")
        return

    spy_close = spy["close"]
    all_features = {}

    for ticker in list(data.keys()):
        df = data[ticker]
        if ticker == BENCHMARK or "^" in ticker:
            continue
        try:
            atr = compute_atr(df)
            rs = compute_relative_strength(df["close"], spy_close, MOM_WINDOWS)
            breadth = compute_breadth(df)
            features = pd.concat([df["close"], atr, rs, breadth], axis=1)
            features.index.name = "date"
            all_features[ticker] = features
        except Exception as e:
            log.error(f"  Feature compute failed for {ticker}: {e}")

    # Persist individual feature files
    for ticker, feat in all_features.items():
        out = DATA_PROCESSED / f"{ticker}_features.parquet"
        feat.to_parquet(out)
        log.info(f"  Features saved: {out.name}")

    # Combined close prices (all sectors + SPY) — used by signal computation
    closes = pd.DataFrame({t: data[t]["close"] for t in data if t in [BENCHMARK] + list(all_features.keys())})
    closes.to_parquet(DATA_PROCESSED / "closes.parquet")

    # Regime raw data: VIX, TLT, HYG, IEI
    regime_tickers = {"^VIX": "_VIX", "TLT": "TLT", "HYG": "HYG", "IEI": "IEI"}
    regime_data = {}
    for ticker, key in regime_tickers.items():
        if ticker in data:
            regime_data[key] = data[ticker]["close"]
    if regime_data:
        regime_df = pd.DataFrame(regime_data)
        regime_df.to_parquet(DATA_PROCESSED / "regime_raw.parquet")
        log.info("  Regime data saved")

    log.info(f"Stage 1 complete. {len(all_features)} sector feature files written.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fetch and store sector ETF data")
    parser.add_argument("--full", action="store_true", help="Force full re-download")
    args = parser.parse_args()

    log.info("=== Stage 1: Data Pipeline ===")
    log.info(f"Mode: {'full re-download' if args.full else 'incremental update'}")

    data = fetch_all(full=args.full)
    log.info(f"Downloaded {len(data)} tickers")

    compute_and_store_features(data)


if __name__ == "__main__":
    main()
