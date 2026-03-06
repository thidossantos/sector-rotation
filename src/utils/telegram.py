"""Telegram alert sender — stdlib only, no requests dependency.

Pattern reused from ~/.openclaw/workspace/scripts/morning_briefing.py.
Requires env vars: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
"""

import json
import os
import sys
import urllib.parse
import urllib.request


def send_telegram(message: str, bot_token: str = None, chat_id: str = None) -> bool:
    bot_token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
    if not bot_token or not chat_id:
        print("ERROR: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID env vars required", file=sys.stderr)
        return False

    # Split at 4000 chars to respect Telegram's 4096-char limit
    chunks = _split_message(message, max_len=4000)
    success = True
    for chunk in chunks:
        if not _send_chunk(chunk, bot_token, chat_id):
            success = False
    return success


def send_photo_telegram(image_path: str, caption: str = "", bot_token: str = None, chat_id: str = None) -> bool:
    bot_token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
    if not bot_token or not chat_id:
        print("ERROR: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID env vars required", file=sys.stderr)
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
    with open(image_path, "rb") as f:
        photo_data = f.read()

    boundary = "----SectorRotBoundary"
    body = _build_multipart(boundary, chat_id, caption, photo_data, image_path)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}

    try:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"Telegram photo send failed: {e}", file=sys.stderr)
        return False


def _send_chunk(text: str, bot_token: str, chat_id: str) -> bool:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"Telegram send failed: {e}", file=sys.stderr)
        return False


def _split_message(message: str, max_len: int = 4000) -> list[str]:
    if len(message) <= max_len:
        return [message]
    chunks = []
    current = ""
    for line in message.split("\n"):
        if len(current) + len(line) + 1 > max_len:
            chunks.append(current.strip())
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _build_multipart(boundary: str, chat_id: str, caption: str, photo_data: bytes, filename: str) -> bytes:
    fn = os.path.basename(filename)
    parts = []
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{chat_id}".encode())
    if caption:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{caption}".encode())
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"{fn}\"\r\nContent-Type: image/png\r\n\r\n".encode()
        + photo_data
    )
    parts.append(f"--{boundary}--".encode())
    return b"\r\n".join(parts)
