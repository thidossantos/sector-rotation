#!/usr/bin/env bash
# Daily pipeline runner — meant to be called via cron at ~4:05pm ET (7:05am AEDT next day)
# Cron example: 5 16 * * 1-5 /path/to/sector-rotation/scripts/run_daily.sh >> /tmp/sector-rotation.log 2>&1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Load env vars
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "=== Sector Rotation Daily Pipeline ==="
echo "Date: $(date)"
echo "Project: $PROJECT_DIR"
echo ""

# Stage 1: Update data
echo "[1/4] Fetching latest data..."
python -m src.pipeline.fetch

# Stage 2: Recompute signals
echo "[2/4] Computing signals..."
python -m src.signals.compute

# Stage 3: Regime evaluation
echo "[3/4] Evaluating regime..."
python -m src.regime.evaluate

# Stage 4: Technical levels
echo "[4/4] Computing technical levels..."
python -m src.technicals.levels

# Stage 6: Daily evaluation + Telegram alert
echo "[6] Running daily evaluation..."
python -m src.daily.evaluate --telegram

# Stage 7: Generate social card
echo "[7] Generating social media card..."
python -m src.dashboard.cards

echo ""
echo "=== Pipeline complete: $(date) ==="
