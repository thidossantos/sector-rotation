"""Central configuration — all magic numbers live here."""

from pathlib import Path

ROOT = Path(__file__).parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUT_CHARTS = ROOT / "output" / "charts"
OUTPUT_CARDS = ROOT / "output" / "cards"
OUTPUT_ALERTS = ROOT / "output" / "alerts"

# Ensure dirs exist at import time
for _d in [DATA_RAW, DATA_PROCESSED, OUTPUT_CHARTS, OUTPUT_CARDS, OUTPUT_ALERTS]:
    _d.mkdir(parents=True, exist_ok=True)

# Universe
SECTORS = ["XLK", "XLF", "XLV", "XLY", "XLC", "XLI", "XLP", "XLE", "XLU", "XLRE", "XLB"]
BENCHMARK = "SPY"
REGIME_TICKERS = ["^VIX", "TLT", "HYG", "IEI"]
CASH_PROXY = "SHV"
ALL_TICKERS = SECTORS + [BENCHMARK] + REGIME_TICKERS + [CASH_PROXY]
DEFENSIVES = ["XLP", "XLU", "XLV"]
DATA_START = "2003-01-01"

# Momentum windows (trading days)
MOM_WINDOWS = {"1m": 20, "3m": 63, "6m": 126, "12m": 252}
MOM_WEIGHTS = {"1m": 0.25, "3m": 0.40, "6m": 0.35}

# Signal parameters
RSI_PERIOD = 14
RSI_OVERBOUGHT = 78
RSI_OVERSOLD = 25
OBV_DIVERGENCE_WINDOW = 20
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
MACD_DECEL_WEEKS = 3
MACD_DECEL_PENALTY = 0.15
MACD_ACCEL_BOOST = 0.10
ATR_PERIOD = 14
MA_LONG = 200
MA_BREADTH = 50

# Regime thresholds
VIX_THRESHOLD = 28
HYG_IEI_STD_THRESHOLD = 2.0

# Portfolio / risk
MAX_POSITIONS = 3
KELLY_FRACTION = 0.5
MAX_SINGLE_TRADE_ALLOC = 0.05   # 5% of portfolio per rebalance trade
MAX_PORTFOLIO_RISK = 0.02        # 2% of portfolio at risk per trade
TRANSACTION_COST = 0.0003        # 0.03% per trade

# Technical levels
SWING_MIN_PCT = 0.03             # 3% minimum swing magnitude
SWING_MIN_DAYS = 10              # 10 days minimum between swings
FIB_STOP_LEVEL = 0.618
FIB_TARGET1 = 1.272
FIB_TARGET2 = 1.618
FIB_ENTRY_PULLBACK = 0.382
ATR_TRAIL_MULT = 2.0
CONFLUENCE_ZONE_PCT = 0.01       # levels within 1% are "confluent"

# Backtest
BACKTEST_TRAIN_YEARS = 5
BACKTEST_TEST_YEARS = 1
MONTE_CARLO_ITERATIONS = 1000
GOLIVE_MC_SHARPE_P5 = 0.5
GOLIVE_WF_SHARPE = 0.3

# Chart / card export
CARD_WIDTH = 1200
CARD_HEIGHT = 675

# Colours (dark theme)
COLOUR_BG = "#0d1117"
COLOUR_SURFACE = "#161b22"
COLOUR_ACCENT = "#00d4aa"
COLOUR_RED = "#ff4d6d"
COLOUR_YELLOW = "#ffd60a"
COLOUR_TEXT = "#e6edf3"
COLOUR_MUTED = "#8b949e"
