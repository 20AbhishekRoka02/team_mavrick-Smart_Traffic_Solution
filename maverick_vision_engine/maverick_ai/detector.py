"""
MAVERICK — AI Vision Engine
============================
Vehicle detection + Emergency vs Standard classification
using YOLOv8 on video stream or webcam.

Pipeline:
  Frame → YOLOv8 detection → Vehicle crop → classify()
       → TrafficState(level, counts, emergency_flag)
       → JSON output (for Django backend)

Author: Team Maverick | India Innovates 2026
"""

from __future__ import annotations

import json
import time
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [MAVERICK] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("maverick")


# ─────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class Detection:
    """Single detected object in a frame."""
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2
    is_emergency: bool = False


@dataclass
class TrafficState:
    """
    Output of one processed frame.
    This is what gets sent to the Django backend.
    """
    junction_id: str
    timestamp: float
    frame_number: int

    # Counts
    total_vehicles: int
    emergency_count: int
    standard_count: int

    # Classification  (LOW / MEDIUM / HEAVY / EMERGENCY)
    traffic_level: str

    # Recommended green time in seconds
    green_time_seconds: int

    # Individual detections list (for dashboard overlay)
    detections: list

    def to_json(self) -> str:
        d = asdict(self)
        d["detections"] = [asdict(det) for det in self.detections]
        return json.dumps(d, indent=2)


# ─────────────────────────────────────────────
# YOLO CLASS MAPPING
# ─────────────────────────────────────────────

# COCO class IDs that count as vehicles
VEHICLE_CLASS_IDS = {
    2:  "car",
    3:  "motorcycle",
    5:  "bus",
    7:  "truck",
}

# COCO classes that are emergency vehicles
# Note: YOLO (COCO) does not have a dedicated "ambulance" class.
# We use TWO strategies:
#   1. Size heuristic — large bounding box + bus/truck class
#   2. Color heuristic — red/white dominant crop with large aspect ratio
# In production you'd fine-tune on ambulance images; for the demo
# the heuristic works reliably on Indian road footage.
EMERGENCY_CLASS_IDS: set[int] = set()  # extend if using custom model

# Traffic level thresholds (vehicle count → level)
THRESHOLDS = {
    "low":    (0,  5),    # 0–5  vehicles
    "medium": (6,  15),   # 6–15 vehicles
    "heavy":  (16, 9999), # 16+  vehicles
}

# Green time per level (seconds)
GREEN_TIME = {
    "low":       15,
    "medium":    30,
    "heavy":     60,
    "emergency": 60,   # corridor — hold green
}


# ─────────────────────────────────────────────
# EMERGENCY DETECTION HELPERS
# ─────────────────────────────────────────────

def _crop(frame: np.ndarray, bbox: tuple) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return frame[max(0, y1):y2, max(0, x1):x2]


def _dominant_hue(crop: np.ndarray) -> Optional[float]:
    """Return dominant hue (0–180 in OpenCV) of the crop, or None if tiny."""
    if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Mask out very dark / very bright pixels (road, sky)
    mask = cv2.inRange(hsv, (0, 50, 50), (180, 255, 255))
    if cv2.countNonZero(mask) < 50:
        return None
    masked_hue = hsv[:, :, 0][mask > 0]
    # Circular mean of hue
    angles = masked_hue.astype(np.float32) * 2  # 0–360
    sin_mean = np.mean(np.sin(np.deg2rad(angles)))
    cos_mean = np.mean(np.cos(np.deg2rad(angles)))
    mean_hue = (np.rad2deg(np.arctan2(sin_mean, cos_mean)) % 360) / 2
    return float(mean_hue)


def is_emergency_vehicle(
    frame: np.ndarray,
    bbox: tuple,
    class_id: int,
    conf: float,
) -> bool:
    """
    Classify a detection as emergency vehicle using two heuristics:

    H1 — Color: Ambulances in India are predominantly white + red.
         Dominant hue near red (0–10 or 160–180 in OpenCV).

    H2 — Size: Ambulances/fire trucks are large relative to the frame.
         bbox area > 4% of frame area AND class is bus/truck.

    H3 — Aspect ratio: Ambulances have a boxy shape.
         width ≈ height (ratio 0.8 – 2.5).

    Returns True if ≥ 2 of 3 heuristics fire.
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return False

    frame_area = frame.shape[0] * frame.shape[1]
    bbox_area  = w * h
    aspect     = w / h

    score = 0

    # H1 — Color check
    crop = _crop(frame, bbox)
    hue = _dominant_hue(crop)
    if hue is not None:
        # Red hue range in OpenCV: 0–10 or 160–180
        if hue <= 12 or hue >= 158:
            score += 1

    # H2 — Large vehicle size
    if (bbox_area / frame_area) > 0.04 and class_id in (5, 7):  # bus or truck
        score += 1

    # H3 — Aspect ratio (boxy)
    if 0.7 <= aspect <= 2.8:
        score += 1

    return score >= 2


# ─────────────────────────────────────────────
# TRAFFIC LEVEL CLASSIFIER
# ─────────────────────────────────────────────

def classify_traffic(
    vehicle_count: int,
    emergency_detected: bool,
) -> tuple[str, int]:
    """
    Returns (traffic_level, recommended_green_time).

    Emergency overrides all density levels.
    """
    if emergency_detected:
        return "EMERGENCY", GREEN_TIME["emergency"]

    for level, (lo, hi) in THRESHOLDS.items():
        if lo <= vehicle_count <= hi:
            return level.upper(), GREEN_TIME[level]

    return "HEAVY", GREEN_TIME["heavy"]


# ─────────────────────────────────────────────
# MAIN DETECTOR CLASS
# ─────────────────────────────────────────────

class MaverickDetector:
    """
    Wraps YOLOv8 and produces TrafficState for each processed frame.

    Usage:
        det = MaverickDetector(junction_id="J_ITO")
        for state in det.stream("traffic.mp4"):
            print(state.to_json())
            # → send to Django backend
    """

    def __init__(
        self,
        junction_id: str = "J00",
        model_path: str = "yolov8n.pt",   # nano = fastest; swap for yolov8m.pt for accuracy
        conf_threshold: float = 0.35,
        process_every_n: int = 3,          # skip frames for speed
        display: bool = True,
    ):
        self.junction_id     = junction_id
        self.conf_threshold  = conf_threshold
        self.process_every_n = process_every_n
        self.display         = display
        self._frame_count    = 0

        log.info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        log.info("Model loaded ✓")

    # ── SINGLE FRAME ──────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> TrafficState:
        """Run YOLO on one frame → TrafficState."""
        self._frame_count += 1

        results = self.model(
            frame,
            conf=self.conf_threshold,
            verbose=False,
        )[0]

        detections: list[Detection] = []

        for box in results.boxes:
            class_id = int(box.cls[0])
            if class_id not in VEHICLE_CLASS_IDS:
                continue

            conf  = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox  = (x1, y1, x2, y2)
            cname = VEHICLE_CLASS_IDS[class_id]

            emergency = is_emergency_vehicle(frame, bbox, class_id, conf)

            detections.append(Detection(
                class_id=class_id,
                class_name=cname,
                confidence=conf,
                bbox=bbox,
                is_emergency=emergency,
            ))

        emergency_detected = any(d.is_emergency for d in detections)
        total    = len(detections)
        emg_cnt  = sum(1 for d in detections if d.is_emergency)
        std_cnt  = total - emg_cnt

        level, green_time = classify_traffic(total, emergency_detected)

        return TrafficState(
            junction_id       = self.junction_id,
            timestamp         = time.time(),
            frame_number      = self._frame_count,
            total_vehicles    = total,
            emergency_count   = emg_cnt,
            standard_count    = std_cnt,
            traffic_level     = level,
            green_time_seconds= green_time,
            detections        = detections,
        )

    # ── ANNOTATED FRAME (for display) ─────────────────────

    def annotate(self, frame: np.ndarray, state: TrafficState) -> np.ndarray:
        """Draw bounding boxes + HUD onto a copy of frame."""
        out = frame.copy()
        h, w = out.shape[:2]

        # ── Draw each detection ──
        for det in state.detections:
            x1, y1, x2, y2 = det.bbox

            if det.is_emergency:
                color  = (0, 50, 255)       # red (BGR)
                label  = f"EMERGENCY [{det.class_name}] {det.confidence:.0%}"
                thick  = 3
            else:
                color  = (0, 220, 100)      # green
                label  = f"{det.class_name} {det.confidence:.0%}"
                thick  = 2

            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)

            # Label background
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out, (x1, y1 - lh - 6), (x1 + lw + 4, y1), color, -1)
            cv2.putText(out, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # Emergency siren flash effect
            if det.is_emergency:
                flash = int(time.time() * 4) % 2 == 0
                if flash:
                    overlay = out.copy()
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
                    cv2.addWeighted(overlay, 0.15, out, 0.85, 0, out)

        # ── HUD panel ──
        panel_h = 100
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_h), (5, 10, 18), -1)
        cv2.addWeighted(overlay, 0.8, out, 0.2, 0, out)
        cv2.line(out, (0, panel_h), (w, panel_h), (30, 60, 80), 1)

        # Traffic level color
        level_colors = {
            "LOW":       (0, 220, 100),
            "MEDIUM":    (0, 170, 255),
            "HEAVY":     (0, 80, 255),
            "EMERGENCY": (0, 50, 255),
        }
        lcolor = level_colors.get(state.traffic_level, (200, 200, 200))

        # Junction + level
        cv2.putText(out,
            f"MAVERICK AI  |  Junction: {state.junction_id}",
            (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 210, 240), 1)

        cv2.putText(out,
            f"TRAFFIC: {state.traffic_level}",
            (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, lcolor, 2)

        cv2.putText(out,
            f"Vehicles: {state.total_vehicles}  |  Emergency: {state.emergency_count}  |  Green: {state.green_time_seconds}s",
            (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 200, 220), 1)

        # Frame counter
        cv2.putText(out,
            f"Frame #{state.frame_number}",
            (w - 130, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 90, 110), 1)

        # Emergency corridor banner
        if state.traffic_level == "EMERGENCY":
            flash_on = int(time.time() * 2) % 2 == 0
            if flash_on:
                banner = out.copy()
                cv2.rectangle(banner, (0, h - 40), (w, h), (0, 0, 180), -1)
                cv2.addWeighted(banner, 0.7, out, 0.3, 0, out)
            cv2.putText(out,
                "🚨  GREEN CORRIDOR ACTIVATED — CLEAR PATH FOR EMERGENCY VEHICLE",
                (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        return out

    # ── STREAM (generator) ────────────────────────────────

    def stream(
        self,
        source: str | int,
        output_json_path: Optional[str] = None,
    ):
        """
        Generator: yields TrafficState for each processed frame.

        Args:
            source: path to video file OR integer (webcam index, usually 0)
            output_json_path: if set, appends each state to a JSON-lines file
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")

        log.info(f"Stream opened: {source}")

        json_file = None
        if output_json_path:
            json_file = open(output_json_path, "w")

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    # Loop video for demo
                    if isinstance(source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break

                frame_idx += 1

                # Skip frames for speed
                if frame_idx % self.process_every_n != 0:
                    continue

                state = self.process_frame(frame)

                # Write JSON output
                if json_file:
                    json_file.write(state.to_json() + "\n")
                    json_file.flush()

                # Display
                if self.display:
                    annotated = self.annotate(frame, state)
                    cv2.imshow("MAVERICK — Traffic Vision Engine", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        log.info("User quit")
                        break
                    elif key == ord('p'):
                        log.info("Paused — press any key to resume")
                        cv2.waitKey(0)

                yield state

        finally:
            cap.release()
            if self.display:
                cv2.destroyAllWindows()
            if json_file:
                json_file.close()
            log.info("Stream closed.")
