"""Social media card generator.

Produces 1200x675px PNG cards optimised for X/Twitter.
Called by the daily evaluation pipeline.

Usage:
    python -m src.dashboard.cards --date 2024-01-15
    python -m src.dashboard.cards  # uses latest eval
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.utils.config import (
    OUTPUT_CARDS, DATA_PROCESSED,
    CARD_WIDTH, CARD_HEIGHT,
    COLOUR_BG, COLOUR_SURFACE, COLOUR_ACCENT, COLOUR_RED,
    COLOUR_YELLOW, COLOUR_TEXT, COLOUR_MUTED,
    SECTORS,
)
from src.utils.logging import get_logger

log = get_logger("dashboard.cards")

# Hex to RGB
def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


REGIME_COLOURS = {
    "RISK_ON": COLOUR_ACCENT,
    "TRANSITION": COLOUR_YELLOW,
    "RISK_OFF": COLOUR_RED,
}

CONVICTION_COLOURS = {
    "high": COLOUR_ACCENT,
    "medium": COLOUR_YELLOW,
    "low": COLOUR_MUTED,
}


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a system font, fall back to PIL default."""
    font_paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in font_paths:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_daily_card(result: dict, output_path: Path | None = None) -> Path:
    """
    Generate a 1200x675 daily card image.
    result: dict from daily evaluate()
    """
    eval_date = result.get("eval_date", str(date.today()))
    regime = result.get("regime", "RISK_ON")
    top3 = result.get("top_3_sectors", [])[:3]
    actions = result.get("actions", [])
    perf = result.get("performance", {})
    regime_detail = result.get("regime_detail", {})

    W, H = CARD_WIDTH, CARD_HEIGHT
    img = Image.new("RGB", (W, H), color=_rgb(COLOUR_BG))
    draw = ImageDraw.Draw(img)

    # Fonts
    f_title = _load_font(36, bold=True)
    f_large = _load_font(28, bold=True)
    f_medium = _load_font(22)
    f_small = _load_font(16)
    f_tiny = _load_font(13)

    regime_color = _rgb(REGIME_COLOURS.get(regime, COLOUR_TEXT))
    accent = _rgb(COLOUR_ACCENT)
    muted = _rgb(COLOUR_MUTED)
    text_color = _rgb(COLOUR_TEXT)
    red = _rgb(COLOUR_RED)
    surface = _rgb(COLOUR_SURFACE)

    # --- Top bar ---
    draw.rectangle([(0, 0), (W, 64)], fill=surface)
    draw.text((24, 14), "SECTOR ROTATION", font=f_title, fill=accent)
    draw.text((W - 220, 18), eval_date, font=f_medium, fill=muted)

    # --- Regime badge ---
    regime_label = regime.replace("_", " ")
    badge_x, badge_y = 24, 88
    badge_w, badge_h = 260, 44
    draw.rounded_rectangle([(badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h)], radius=6,
                           outline=regime_color, width=2)
    draw.text((badge_x + 14, badge_y + 10), f"Regime: {regime_label}", font=f_medium, fill=regime_color)

    # Regime detail (VIX, SPY, HYG/IEI)
    detail_x = badge_x + badge_w + 20
    spy_txt = "SPY above 200dma" if regime_detail.get("spy_above_ma200") else "SPY BELOW 200dma"
    vix_val = regime_detail.get("vix", 0)
    hyg_txt = "HYG/IEI rising" if regime_detail.get("hyg_iei_rising") else "HYG/IEI falling"
    draw.text((detail_x, 96), f"{spy_txt}  |  VIX {vix_val:.1f}  |  {hyg_txt}", font=f_small, fill=muted)

    # --- Top 3 sectors ---
    y_start = 160
    draw.text((24, y_start - 26), "TOP 3 SECTORS", font=f_small, fill=muted)

    card_w = (W - 48 - 24) // 3
    for i, sec in enumerate(top3[:3]):
        cx = 24 + i * (card_w + 12)
        cy = y_start
        draw.rounded_rectangle([(cx, cy), (cx + card_w, cy + 130)], radius=8, fill=surface)

        # Find conviction and action for this sector
        action_info = next((a for a in actions if a.get("sector") == sec), {})
        conviction = action_info.get("conviction", "medium").lower()
        conv_color = _rgb(CONVICTION_COLOURS.get(conviction, COLOUR_MUTED))
        entry = action_info.get("entry_price_rec")
        stop = action_info.get("stop_loss")
        t1 = action_info.get("target1")
        exp_ret = action_info.get("expected_return_pct")
        action_type = action_info.get("action", "HOLD")

        action_colour = {
            "ENTER": accent, "HOLD": muted, "EXIT": red,
            "EXIT_STOP": red, "DELAY_ENTRY": _rgb(COLOUR_YELLOW),
        }.get(action_type, muted)

        draw.text((cx + 14, cy + 12), f"#{i+1} {sec}", font=f_large, fill=text_color)
        draw.text((cx + 14, cy + 48), f"{action_type}", font=f_small, fill=action_colour)
        draw.text((cx + 14, cy + 70), f"Conviction: {conviction.upper()}", font=f_small, fill=conv_color)

        if entry:
            draw.text((cx + 14, cy + 92), f"Entry ${entry:.2f}", font=f_small, fill=text_color)
        if stop:
            draw.text((cx + 14, cy + 108), f"Stop ${stop:.2f}", font=f_small, fill=red)

    # --- Trade actions ---
    trade_actions = [a for a in actions if a.get("action") in ("ENTER", "EXIT", "EXIT_STOP")]
    y_actions = y_start + 150
    if trade_actions:
        draw.text((24, y_actions), "TODAY'S ACTIONS", font=f_small, fill=muted)
        y_actions += 22
        for a in trade_actions[:4]:
            sec = a.get("sector", "")
            atype = a.get("action", "")
            reason = a.get("reason", "")[:60]
            col = accent if atype == "ENTER" else red
            draw.text((24, y_actions), f"  {atype} {sec} — {reason}", font=f_small, fill=col)
            y_actions += 20
    else:
        draw.text((24, y_actions), "NO ACTION — all positions remain valid", font=f_medium, fill=accent)
        y_actions += 30

    # --- Performance strip ---
    if perf:
        y_perf = H - 120
        draw.rectangle([(0, y_perf - 10), (W, y_perf - 10 + 1)], fill=surface)
        draw.text((24, y_perf), "PERFORMANCE vs SPY", font=f_small, fill=muted)
        y_perf += 22

        perf_items = [
            ("1W", perf.get("strat_1w", 0), perf.get("spy_1w", 0)),
            ("1M", perf.get("strat_1m", 0), perf.get("spy_1m", 0)),
            ("YTD", perf.get("strat_ytd", 0), perf.get("spy_ytd", 0)),
        ]
        x_perf = 24
        for label, strat_v, spy_v in perf_items:
            color = accent if strat_v >= spy_v else red
            draw.text((x_perf, y_perf), f"{label}", font=f_small, fill=muted)
            draw.text((x_perf, y_perf + 18), f"Strat: {strat_v:+.1%}", font=f_medium, fill=color)
            draw.text((x_perf, y_perf + 42), f"SPY: {spy_v:+.1%}", font=f_small, fill=muted)
            x_perf += 200

        # Cumulative watermark (YTD strategy return, prominent)
        ytd_strat = perf.get("strat_ytd", 0)
        watermark = f"Strategy YTD: {ytd_strat:+.1%}"
        draw.text((W - 280, y_perf + 10), watermark, font=f_medium,
                 fill=accent if ytd_strat >= 0 else red)

    # --- Bottom branding bar ---
    draw.rectangle([(0, H - 32), (W, H)], fill=surface)
    draw.text((24, H - 22), "github.com/thidossantos/sector-rotation", font=f_tiny, fill=muted)
    draw.text((W - 300, H - 22), "Not financial advice. Educational only.", font=f_tiny, fill=muted)

    # --- Border ---
    draw.rectangle([(0, 0), (W - 1, H - 1)], outline=_rgb(COLOUR_SURFACE), width=2)

    # Save
    if output_path is None:
        output_path = OUTPUT_CARDS / f"{eval_date}_card.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, "PNG", dpi=(144, 144))
    log.info(f"Card saved → {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None)
    args = parser.parse_args()

    # Load the latest daily result
    alerts_dir = DATA_PROCESSED.parent / "output" / "alerts"
    if args.date:
        alert_file = alerts_dir / f"{args.date}_alert.txt"
    else:
        alert_files = sorted(alerts_dir.glob("*_alert.txt"))
        alert_file = alert_files[-1] if alert_files else None

    # Fall back to loading from state
    from src.daily.evaluate import evaluate
    result = evaluate(as_of=pd.Timestamp(args.date) if args.date else None)
    path = generate_daily_card(result)
    print(f"Card: {path}")


if __name__ == "__main__":
    import pandas as pd
    main()
