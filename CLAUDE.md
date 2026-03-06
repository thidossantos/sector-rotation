# Sector Rotation Quant System — CLAUDE.md

## Project Overview
Systematic daily-evaluated US sector ETF rotation system. Momentum-driven with regime filtering, technical level analysis, backtesting engine, daily Telegram alerts, and a public-facing Streamlit dashboard with automated social media output.

## Directory Structure
```
sector-rotation/
├── CLAUDE.md
├── pyproject.toml
├── .env.example
├── data/
│   ├── raw/          # parquet files per ticker (OHLCV from yfinance)
│   └── processed/    # computed signals, scores, regime state
├── src/
│   ├── pipeline/     # Stage 1: data ingestion and storage
│   ├── signals/      # Stage 2: momentum scores + supplementary signals
│   ├── regime/       # Stage 3: regime filter (SPY/VIX/HYG-IEI)
│   ├── technicals/   # Stage 4: Fib levels, swing highs/lows, AVWAP, ATR stops
│   ├── backtest/     # Stage 5: vectorbt backtest, Monte Carlo, walk-forward
│   ├── daily/        # Stage 6: daily evaluation, recommendations, Telegram
│   ├── dashboard/    # Stage 7: Streamlit app, plotly charts, social cards
│   └── utils/        # shared helpers (telegram, logging, config)
├── output/
│   ├── charts/       # exported PNG charts
│   ├── cards/        # daily social media cards (1200x675px)
│   └── alerts/       # saved daily alert text
├── tests/
└── scripts/          # cron/runner scripts
```

## Universe
- **Sectors (11):** XLK, XLF, XLV, XLY, XLC, XLI, XLP, XLE, XLU, XLRE, XLB
- **Benchmark:** SPY
- **Regime indicators:** ^VIX, TLT, HYG, IEI
- **Cash proxy:** SHV (used in risk-off regime)
- **Data start:** 2003-01-01 or ETF inception, whichever is later
- **Data source:** yfinance (daily OHLCV, adjusted close)

## Tech Stack
- **Python 3.11+**
- **Data:** pandas, numpy, yfinance, pyarrow (parquet)
- **Signals/Math:** scipy, ta-lib or pandas-ta
- **Backtest:** vectorbt
- **Viz:** plotly, matplotlib (for card generation)
- **Dashboard:** streamlit
- **Alerts:** Telegram Bot API (urllib, no extra deps — reuse pattern from Polymarket project)
- **Config:** python-dotenv, pydantic-settings

## Key Design Decisions
1. **Storage:** Parquet per ticker in `data/raw/`. Processed signals in `data/processed/`. Never re-download data that already exists and is current.
2. **Telegram pattern:** Use `urllib.request` only (no `requests` library) — matches the `send_telegram()` pattern in `~/.openclaw/workspace/scripts/morning_briefing.py`. Env vars: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.
3. **Build order is enforced:** Stage 1 → 2 → 3 → 4 → 5 (pass go-live gate) → 6 → 7.
4. **Go-live gate:** Monte Carlo 5th-percentile Sharpe > 0.5 AND walk-forward OOS Sharpe > 0.3. Stages 6 and 7 must not be run until this passes.
5. **Position sizing:** Half-Kelly, max 5% per rebalance trade, max 2% portfolio risk per trade.
6. **Signal hierarchy:** Momentum score is PRIMARY. RSI, OBV divergence, MACD histogram are SUPPLEMENTARY — they adjust rankings at the margin, never drive them.

## Momentum Score Weights
- 1-month return (20d): 25%
- 3-month return (63d): 40%
- 6-month return (126d): 35%
- Divide by 3-month realised vol (vol-adjusted)
- Final composite = vol-adj momentum + OBV rank adjustment + MACD penalty/boost

## Regime States
- **RISK_ON:** SPY > 200dma AND VIX < 28 AND HYG/IEI ratio rising → full momentum strategy, overweight top 3
- **RISK_OFF:** SPY < 200dma OR VIX > 28 OR HYG/IEI falls >2σ → defensives (XLP, XLU, XLV) or SHV/cash
- **TRANSITION:** mixed signals → 50% position size, top 3 + one defensive

## Stop Loss Logic
Final stop = TIGHTER of:
1. Fibonacci 61.8% retracement of most recent swing (min 20-day)
2. 2x ATR(14) trailing stop below highest close since entry

Confluence: when Fib 61.8% + prior swing low + AVWAP align within 1% → high-confidence level.

## Daily Pipeline Timing
- Run at 4pm ET (after close)
- Telegram alert at ~4:05pm ET / 7:05am AEDT next day
- Social media card generated and saved to `output/cards/`
- All state saved to `data/processed/`

## Environment Variables
```
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
```

## Running the System
```bash
# Stage 1: Pull/update all data
python -m src.pipeline.fetch

# Stage 2-4: Compute signals (run after fetch)
python -m src.signals.compute
python -m src.regime.evaluate
python -m src.technicals.levels

# Stage 5: Run backtest
python -m src.backtest.run

# Stage 6: Daily evaluation (run after market close)
python -m src.daily.evaluate --telegram

# Stage 7: Dashboard
streamlit run src/dashboard/app.py
```

## Code Style
- No type annotation bloat on trivial functions
- No docstrings on self-evident functions
- Prefer explicit over clever
- All monetary values in USD, all returns as decimals (0.05 = 5%)
- Date indices always timezone-naive (market dates only, no weekends)
- Log to stdout; errors to stderr
