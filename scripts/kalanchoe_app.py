"""Launcher script for the KalanchAI Optical Inspection & Flower Analysis Platform."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the KalanchAI Optical Inspection & Flower Analysis Platform.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000).")
    parser.add_argument("--open-browser", action="store_true", help="Automatically open the app in the default browser.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    print(f"\n  KalanchAI — Optical Inspection & Kalanchoe Flower Analysis Platform")
    print(f"  Running at: {url}\n")
    if args.open_browser:
        webbrowser.open(url)
    uvicorn.run("app.kalanchoe_ui.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
