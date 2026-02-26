"""
Streaming simulator: replays preprocessed WESAD windows through the API.

Two modes:
  1. HTTP mode  — POST /predict for each window (simple, works with curl too)
  2. WebSocket mode — streams windows over a persistent WS connection

Both modes print live results and track session timing.
"""

import argparse
import json
import time
import sys
import logging
from pathlib import Path

import pandas as pd
import requests
import websockets
import asyncio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.parquet"

META_COLS = {
    "subject", "label", "label_name", "purity", "window_idx",
    "start_sample", "end_sample", "start_sec", "end_sec",
}

STATE_COLORS = {
    "baseline": "\033[92m",   # green
    "stress": "\033[91m",     # red
    "amusement": "\033[93m",  # yellow
}
RESET = "\033[0m"
BOLD = "\033[1m"


def load_windows(
    subject: str = None,
    max_windows: int = None,
    shuffle: bool = False,
) -> list[dict]:
    """Load preprocessed feature windows from the parquet file."""
    df = pd.read_parquet(FEATURES_PATH)

    if subject:
        df = df[df["subject"] == subject]
        if df.empty:
            available = sorted(df["subject"].unique()) if not df.empty else []
            log.error(f"Subject {subject} not found. Available: {available}")
            sys.exit(1)

    if shuffle:
        df = df.sample(frac=1, random_state=42)
    else:
        df = df.sort_values(["subject", "window_idx"])

    if max_windows:
        df = df.head(max_windows)

    feature_cols = [c for c in df.columns if c not in META_COLS]
    windows = []
    for _, row in df.iterrows():
        windows.append({
            "features": {c: float(row[c]) for c in feature_cols},
            "meta": {c: row[c] for c in META_COLS if c in df.columns},
        })

    return windows


def print_prediction(idx: int, resp: dict, meta: dict, latency: float):
    """Pretty-print a single prediction result."""
    state = resp.get("predicted_state", "?")
    conf = resp.get("confidence", 0)
    esc = resp.get("escalation_risk", False)
    color = STATE_COLORS.get(state, "")
    ground_truth = meta.get("label_name", "?")

    correct = "✓" if state == ground_truth else "✗"

    print(f"\n{'─' * 70}")
    print(
        f"  Window {idx:>3d}  │  "
        f"Truth: {ground_truth:<10s}  │  "
        f"Pred: {color}{BOLD}{state:<10s}{RESET}  │  "
        f"Conf: {conf:.0%}  │  {correct}"
    )

    if esc:
        print(f"  {BOLD}\033[91m⚠  ESCALATION: {resp.get('escalation_reason', '')}{RESET}")

    explanation = resp.get("explanation", {})
    if isinstance(explanation, dict):
        summary = explanation.get("summary", "")
        if summary:
            # Wrap long lines
            words = summary.split()
            lines = []
            current_line = "  "
            for w in words:
                if len(current_line) + len(w) + 1 > 68:
                    lines.append(current_line)
                    current_line = "  " + w
                else:
                    current_line += " " + w if current_line.strip() else "  " + w
            lines.append(current_line)
            print("\n".join(lines))

    top_features = resp.get("top_features", [])
    if top_features:
        feat_str = ", ".join(f"{f['feature']}(z={f.get('z_score', 0):+.1f})" for f in top_features[:3])
        print(f"  Features: {feat_str}")

    print(f"  Latency: {latency:.0f}ms  │  Audit ID: {resp.get('audit_id', '?')}")


# ── HTTP Mode ──────────────────────────────────────────────────────────────

def run_http(
    windows: list[dict],
    base_url: str = "http://localhost:8000",
    delay: float = 1.0,
    session_id: str = None,
):
    """Send windows one-by-one via POST /predict."""
    consecutive_stress = 0
    session_id = session_id or f"sim-{int(time.time())}"

    print(f"\n{'═' * 70}")
    print(f"  STREAMING SIMULATOR — HTTP MODE")
    print(f"  Target: {base_url}/predict")
    print(f"  Windows: {len(windows)}  │  Delay: {delay}s  │  Session: {session_id}")
    print(f"{'═' * 70}")

    total_latency = 0
    results = {"baseline": 0, "stress": 0, "amusement": 0}

    for i, window in enumerate(windows):
        payload = {
            "features": window["features"],
            "consecutive_stress_count": consecutive_stress,
            "session_id": session_id,
        }

        t0 = time.time()
        try:
            resp = requests.post(f"{base_url}/predict", json=payload, timeout=30)
            resp.raise_for_status()
            result = resp.json()
        except requests.RequestException as e:
            log.error(f"Window {i}: request failed — {e}")
            continue

        latency = (time.time() - t0) * 1000
        total_latency += latency

        state = result.get("predicted_state", "?")
        results[state] = results.get(state, 0) + 1

        if state == "stress":
            consecutive_stress += 1
        else:
            consecutive_stress = 0

        print_prediction(i, result, window["meta"], latency)

        if delay > 0 and i < len(windows) - 1:
            time.sleep(delay)

    # Session summary
    print(f"\n{'═' * 70}")
    print(f"  SESSION COMPLETE")
    print(f"  Windows: {len(windows)}")
    print(f"  Avg latency: {total_latency / max(len(windows), 1):.0f}ms")
    print(f"  State distribution: {json.dumps(results)}")
    print(f"  Session ID: {session_id}")
    print(f"{'═' * 70}\n")


# ── WebSocket Mode ─────────────────────────────────────────────────────────

async def run_ws(
    windows: list[dict],
    ws_url: str = "ws://localhost:8000/ws/stream",
    delay: float = 1.0,
):
    """Stream windows over a WebSocket connection."""
    print(f"\n{'═' * 70}")
    print(f"  STREAMING SIMULATOR — WEBSOCKET MODE")
    print(f"  Target: {ws_url}")
    print(f"  Windows: {len(windows)}  │  Delay: {delay}s")
    print(f"{'═' * 70}")

    total_latency = 0
    results = {"baseline": 0, "stress": 0, "amusement": 0}

    async with websockets.connect(ws_url) as ws:
        # Read session start message
        msg = json.loads(await ws.recv())
        session_id = msg.get("session_id", "?")
        print(f"  Session: {session_id}")

        for i, window in enumerate(windows):
            payload = {
                "features": window["features"],
                "window_idx": i,
            }

            t0 = time.time()
            await ws.send(json.dumps(payload))
            response = json.loads(await ws.recv())
            latency = (time.time() - t0) * 1000
            total_latency += latency

            state = response.get("predicted_state", "?")
            results[state] = results.get(state, 0) + 1

            print_prediction(i, response, window["meta"], latency)

            if delay > 0 and i < len(windows) - 1:
                await asyncio.sleep(delay)

    print(f"\n{'═' * 70}")
    print(f"  SESSION COMPLETE")
    print(f"  Windows: {len(windows)}")
    print(f"  Avg latency: {total_latency / max(len(windows), 1):.0f}ms")
    print(f"  State distribution: {json.dumps(results)}")
    print(f"  Session ID: {session_id}")
    print(f"{'═' * 70}\n")


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stream WESAD windows to the Stress Triage API")
    parser.add_argument("--mode", choices=["http", "ws"], default="http", help="Transport mode")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--subject", default=None, help="Filter to one subject (e.g. S2)")
    parser.add_argument("--max-windows", type=int, default=10, help="Max windows to send")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between windows")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle windows (mix subjects/states)")

    args = parser.parse_args()
    windows = load_windows(
        subject=args.subject,
        max_windows=args.max_windows,
        shuffle=args.shuffle,
    )

    log.info(f"Loaded {len(windows)} windows from {FEATURES_PATH}")

    if args.mode == "http":
        run_http(windows, base_url=args.url, delay=args.delay)
    else:
        ws_url = args.url.replace("http://", "ws://").replace("https://", "wss://") + "/ws/stream"
        asyncio.run(run_ws(windows, ws_url=ws_url, delay=args.delay))


if __name__ == "__main__":
    main()
