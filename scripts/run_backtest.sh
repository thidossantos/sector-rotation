#!/usr/bin/env bash
# Run the full backtest pipeline (Stages 1-5) and check the go-live gate.
# Run this once before going live, and after any major signal changes.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "=== Full Backtest Pipeline ==="

echo "[1] Fetching data (full history)..."
python -m src.pipeline.fetch

echo "[2] Computing signals..."
python -m src.signals.compute

echo "[3] Evaluating regime..."
python -m src.regime.evaluate

echo "[4] Computing technical levels..."
python -m src.technicals.levels

echo "[5] Running backtest (Monte Carlo + Walk-forward)..."
python -m src.backtest.run
STATUS=$?

if [ $STATUS -eq 0 ]; then
    echo ""
    echo "BACKTEST PASSED GO-LIVE GATE."
    echo "You may now run the daily pipeline and launch the dashboard."
else
    echo ""
    echo "BACKTEST FAILED GO-LIVE GATE."
    echo "Review signal parameters before going live."
    exit 1
fi
