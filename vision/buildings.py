"""Finding loot buildings and air defenses on the scout screen with the Phase 4 YOLO detector."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "buildings_v3.pt"
FRAME_SIZE = (1080, 1920)  # (h, w)

IMGSZ = 1280
DEVICE = "mps"
CONF = 0.25
SINGLETONS = {"town_hall", "clan_castle", "dark_elixir_storage"}


@dataclass(frozen=True)
class Building:
    name: str
    x0: int
    y0: int
    x1: int
    y1: int
    conf: float


def load_detector() -> YOLO:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"no detector weights at {MODEL_PATH}; train them with tools/train.py")
    model = YOLO(MODEL_PATH)
    detect_buildings(np.zeros((*FRAME_SIZE, 3), np.uint8), model)
    return model


def detect_buildings(frame: np.ndarray, model: YOLO) -> list[Building]:
    """Every loot building on a BGR scout frame, most confident first."""

    if frame.shape[:2] != FRAME_SIZE:
        raise ValueError(
            f"expected a {FRAME_SIZE[1]}x{FRAME_SIZE[0]} frame, got {frame.shape[1]}x{frame.shape[0]}; "
            "the detector was trained on device pixels"
        )

    boxes = model.predict(frame, imgsz=IMGSZ, device=DEVICE, conf=CONF, verbose=False)[0].boxes
    found = sorted(zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()), key=lambda b: -b[1])
    buildings, seen = [], set()
    for cls, conf, (x0, y0, x1, y1) in found:
        name = model.names[int(cls)]
        if name in SINGLETONS:
            if name in seen:
                continue
            seen.add(name)
        buildings.append(Building(name, round(x0), round(y0), round(x1), round(y1), conf))
    return buildings



STANDING_CONF = 0.6  # in battle, rubble reads as gold_storage at 0.3-0.5 (live 2026-11-20); 95% of intact boxes clear it
STANDING_REACH = 100  # px between a battle box's centre and the scout box it matches: a pan moved the view
# 57-69 px in battles from 10-31 and 11-16, about one box height, so overlap alone would lose them


def still_standing(live: list[Building], scouted: list[Building]) -> list[Building]:
    """The detections on a battle frame that are buildings the scout frame found there: confident, and of
    the same class as a scout box nearby. Rubble is the detector's blind spot (it was never labelled): a
    destroyed storage or mine often reads as a low-confidence gold_storage."""

    def centre(b: Building) -> tuple[float, float]:
        return (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2

    def near(a: Building, b: Building) -> bool:
        (ax, ay), (bx, by) = centre(a), centre(b)
        return (ax - bx) ** 2 + (ay - by) ** 2 <= STANDING_REACH ** 2

    return [b for b in live if b.conf >= STANDING_CONF and any(s.name == b.name and near(s, b) for s in scouted)]
