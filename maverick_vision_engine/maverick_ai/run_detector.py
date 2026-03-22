"""
MAVERICK — Vision Engine Runner
================================
Entry point. Run this to start the AI traffic vision pipeline.

Usage:
    # On a video file (recommended for demo day):
    python run_detector.py --source traffic.mp4 --junction ITO

    # On webcam:
    python run_detector.py --source 0 --junction CONNAUGHT

    # With JSON output (for backend integration):
    python run_detector.py --source traffic.mp4 --output output.jsonl

    # Headless (no display window) — for server mode:
    python run_detector.py --source traffic.mp4 --no-display

Controls (when display is on):
    Q  — quit
    P  — pause / resume
"""

import argparse
import sys
import time
import logging
from pathlib import Path

# ── Import our detector ──
try:
    from detector import MaverickDetector, TrafficState
except ImportError:
    print("[ERROR] detector.py not found. Make sure you're in the maverick_ai/ folder.")
    sys.exit(1)

log = logging.getLogger("maverick.runner")


# ─────────────────────────────────────────────
# DEMO: Pre-recorded clip scenarios
# ─────────────────────────────────────────────

# For demo day: if the video file is missing, we print a
# helpful message rather than crashing silently.
DEMO_CLIPS = {
    "low":       "clips/low_traffic.mp4",
    "medium":    "clips/medium_traffic.mp4",
    "heavy":     "clips/heavy_traffic.mp4",
    "emergency": "clips/emergency_traffic.mp4",
}


# ─────────────────────────────────────────────
# OUTPUT CALLBACK  (plug in Django here)
# ─────────────────────────────────────────────

def on_state_update(state: TrafficState):
    """
    Called every time a new TrafficState is produced.

    Swap this stub out with your Django API call:

        import requests
        requests.post(
            "http://localhost:8000/api/junction/update/",
            json=state.to_json(),
            timeout=1
        )
    """
    # Print a clean one-liner to console
    emg_tag = "  🚨 EMERGENCY" if state.traffic_level == "EMERGENCY" else ""
    print(
        f"[{state.junction_id}] "
        f"Frame {state.frame_number:>5} | "
        f"{state.traffic_level:<10} | "
        f"Vehicles: {state.total_vehicles:>3} | "
        f"Green: {state.green_time_seconds:>2}s"
        f"{emg_tag}"
    )


# ─────────────────────────────────────────────
# ARG PARSER
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="MAVERICK AI — Traffic Vision Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--source", "-s",
        default="0",
        help="Video file path OR webcam index (default: 0 = webcam)",
    )
    p.add_argument(
        "--junction", "-j",
        default="J00",
        help="Junction ID tag for this camera (e.g. ITO, CONNAUGHT)",
    )
    p.add_argument(
        "--model", "-m",
        default="yolov8n.pt",
        help="YOLO model weights (yolov8n.pt / yolov8m.pt / yolov8l.pt)",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold 0–1 (default 0.35)",
    )
    p.add_argument(
        "--skip",
        type=int,
        default=3,
        help="Process every N-th frame (default 3 = fast)",
    )
    p.add_argument(
        "--output", "-o",
        default=None,
        help="Path to write JSON-lines output (optional)",
    )
    p.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV display window (headless mode)",
    )
    p.add_argument(
        "--demo",
        choices=list(DEMO_CLIPS.keys()),
        default=None,
        help="Quick-launch a named demo clip (low/medium/heavy/emergency)",
    )
    return p.parse_args()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Resolve source ──
    if args.demo:
        source_path = DEMO_CLIPS[args.demo]
        if not Path(source_path).exists():
            print(f"\n[DEMO] Clip not found: {source_path}")
            print("[DEMO] Place your .mp4 clips in the clips/ folder:")
            for k, v in DEMO_CLIPS.items():
                print(f"       {k:12} → {v}")
            print("\n[DEMO] Falling back to webcam (source=0)\n")
            source = 0
        else:
            source = source_path
            print(f"[DEMO] Loading: {source}")
    else:
        # Try to parse as int (webcam index), else treat as file path
        try:
            source = int(args.source)
            print(f"[SOURCE] Webcam #{source}")
        except ValueError:
            source = args.source
            if not Path(source).exists():
                print(f"[ERROR] File not found: {source}")
                print("[HINT]  Try: python run_detector.py --source 0  (webcam)")
                sys.exit(1)
            print(f"[SOURCE] Video file: {source}")

    # ── Init detector ──
    detector = MaverickDetector(
        junction_id     = args.junction,
        model_path      = args.model,
        conf_threshold  = args.conf,
        process_every_n = args.skip,
        display         = not args.no_display,
    )

    print("\n" + "─" * 60)
    print("  MAVERICK AI Traffic Vision Engine — RUNNING")
    print(f"  Junction : {args.junction}")
    print(f"  Source   : {source}")
    print(f"  Model    : {args.model}")
    print(f"  Output   : {args.output or 'console only'}")
    print("  Press Q to quit, P to pause")
    print("─" * 60 + "\n")

    # ── Stream loop ──
    try:
        for state in detector.stream(source, output_json_path=args.output):
            on_state_update(state)

    except RuntimeError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[STOPPED] Keyboard interrupt.")

    print("\n[DONE] Vision engine stopped.")


if __name__ == "__main__":
    main()
