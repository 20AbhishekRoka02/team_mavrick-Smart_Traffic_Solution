# MAVERICK — AI Vision Engine
### Day 1 Deliverable | India Innovates 2026

---

## What This Does

```
Video / Webcam
      │
      ▼
  YOLOv8 (object detection)
      │
      ├── filter: vehicles only (car, bus, truck, motorbike)
      │
      ├── Emergency Classifier (3-heuristic system)
      │       H1: Red/white dominant color → +1 score
      │       H2: Large bbox + bus/truck class → +1 score
      │       H3: Boxy aspect ratio (0.7–2.8) → +1 score
      │       Score ≥ 2  →  EMERGENCY  ✓
      │
      ▼
  Traffic Level Classifier
      │   0–5  vehicles  →  LOW      →  15s green
      │   6–15 vehicles  →  MEDIUM   →  30s green
      │   16+  vehicles  →  HEAVY    →  60s green
      │   emergency flag →  EMERGENCY→  60s + corridor
      │
      ▼
  TrafficState (JSON)
      │
      ├── Display (OpenCV annotated window)
      └── output.jsonl (for Django backend — Day 4)
```

---

## Setup (one-time, do before demo day)

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. First run auto-downloads yolov8n.pt (~6MB) — do this while on WiFi
python run_detector.py --source 0 --junction TEST
```

After first run, `yolov8n.pt` is cached locally — **no internet needed on demo day**.

---

## Running

### On a video file (recommended for demo day)
```bash
python run_detector.py --source traffic.mp4 --junction ITO
```

### On webcam
```bash
python run_detector.py --source 0 --junction CONNAUGHT
```

### Demo mode (named clips)
```bash
# Place clips in clips/ folder first
python run_detector.py --demo low
python run_detector.py --demo medium
python run_detector.py --demo heavy
python run_detector.py --demo emergency    # shows green corridor
```

### With JSON output (for backend)
```bash
python run_detector.py --source traffic.mp4 --output detections.jsonl
```

---

## Output Format (JSON per frame)

```json
{
  "junction_id": "ITO",
  "timestamp": 1711612800.0,
  "frame_number": 42,
  "total_vehicles": 18,
  "emergency_count": 1,
  "standard_count": 17,
  "traffic_level": "EMERGENCY",
  "green_time_seconds": 60,
  "detections": [
    {
      "class_id": 7,
      "class_name": "truck",
      "confidence": 0.82,
      "bbox": [120, 200, 380, 420],
      "is_emergency": true
    }
  ]
}
```

---

## Keyboard Shortcuts (display window)

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `P` | Pause / Resume |

---

## Demo Day Clips to Prepare

Record or download these 4 clips **before March 28** and put in `clips/`:

| Filename | What to show |
|----------|-------------|
| `low_traffic.mp4` | Empty road, 0–3 vehicles |
| `medium_traffic.mp4` | Normal traffic, 8–12 vehicles |
| `heavy_traffic.mp4` | Congested road, 20+ vehicles |
| `emergency_traffic.mp4` | Ambulance visible in frame |

**Tip:** Delhi CCTV footage clips are available on YouTube. Download with `yt-dlp`.

---

## Integration with Django (Day 4)

In `run_detector.py`, find `on_state_update()` and replace the stub:

```python
import requests

def on_state_update(state: TrafficState):
    try:
        requests.post(
            "http://localhost:8000/api/junction/update/",
            data=state.to_json(),
            headers={"Content-Type": "application/json"},
            timeout=0.5,        # don't block the vision loop
        )
    except Exception:
        pass  # non-blocking — vision continues even if backend is down
```

---

## Files

```
maverick_ai/
├── detector.py          ← Core engine (YOLO + classifier)
├── run_detector.py      ← Entry point / runner
├── requirements.txt     ← Dependencies
├── README.md            ← This file
└── clips/               ← Put your demo .mp4 files here
    ├── low_traffic.mp4
    ├── medium_traffic.mp4
    ├── heavy_traffic.mp4
    └── emergency_traffic.mp4
```
