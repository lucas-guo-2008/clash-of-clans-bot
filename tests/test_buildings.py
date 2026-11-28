"""The building detector, run over v3's test split: frames it never trained on, labeled by hand."""

from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from conftest import ROOT
from vision.buildings import MODEL_PATH, SINGLETONS, detect_buildings, load_detector

HELD_OUT = ROOT / "datasets" / "buildings_v3" / "test"
# v3's misses on its own test split (2026-11-28): the clan castle and one air defense on 132540, and on 132250 an
# elixir storage at 0.36 on a cannon plus two drills read in the deck area under the cards.
MISSED = {"scout_20261101_132540_202747", "scout_20261122_132250_765897"}
STEMS = [pytest.param(stem, marks=pytest.mark.xfail(strict=True, reason="known v3 miss")) if stem in MISSED else stem
         for stem in sorted(p.stem for p in (HELD_OUT / "images").glob("*.png"))]


@pytest.fixture(scope="session")
def detector():
    if not MODEL_PATH.exists():
        pytest.skip(f"{MODEL_PATH.name} is not on this machine")
    return load_detector()


def labeled_counts(stem: str, names: dict[int, str]) -> Counter:
    lines = (HELD_OUT / "labels" / f"{stem}.txt").read_text().splitlines()
    return Counter(names[int(line.split()[0])] for line in lines if line.strip())


def within_tolerance(true: Counter, pred: Counter) -> bool:
    """One frame's labeled vs detected count per class -> whether the detector passes.

    Singletons exact; any other class off by at most one; at most two off in all, so one
    misclassification (one class +1, another -1) passes and a second does not.
    """
    errors = {name: abs(pred[name] - true[name]) for name in true.keys() | pred.keys()}
    return (all(errors.get(name, 0) == 0 for name in SINGLETONS)
            and max(errors.values(), default=0) <= 1
            and sum(errors.values()) <= 2)


@pytest.mark.parametrize("stem", STEMS)
def test_counts_match_labels(detector, stem):
    frame = cv2.imread(str(HELD_OUT / "images" / f"{stem}.png"))
    pred = Counter(b.name for b in detect_buildings(frame, detector))
    true = labeled_counts(stem, detector.names)
    assert within_tolerance(true, pred), f"labeled {dict(true)}, detected {dict(pred)}"
    assert all(pred[name] <= 1 for name in SINGLETONS)


class FakeDetector:
    """Stands in for the YOLO model: predict returns the given boxes as Ultralytics does."""

    names = {0: "clan_castle", 1: "gold_mine"}

    def __init__(self, boxes):
        cls, conf, xyxy = zip(*boxes)
        self.boxes = SimpleNamespace(cls=np.array(cls), conf=np.array(conf), xyxy=np.array(xyxy))

    def predict(self, frame, **_):
        return [SimpleNamespace(boxes=self.boxes)]


def test_doubled_singleton_keeps_only_the_most_confident():
    model = FakeDetector([(0, 0.4, (0, 0, 9, 9)), (1, 0.8, (5, 5, 9, 9)), (0, 0.9, (10, 10, 20, 20)),
                          (1, 0.7, (30, 30, 40, 40))])
    found = detect_buildings(np.zeros((1080, 1920, 3), np.uint8), model)
    assert [(b.name, b.conf) for b in found] == [("clan_castle", 0.9), ("gold_mine", 0.8), ("gold_mine", 0.7)]


def test_resized_frame_is_refused():
    model = FakeDetector([(0, 0.9, (0, 0, 9, 9))])
    with pytest.raises(ValueError):
        detect_buildings(np.zeros((540, 960, 3), np.uint8), model)


def test_battle_boxes_keep_only_scouted_buildings_still_standing():
    from vision.buildings import Building, still_standing

    storage = Building("elixir_storage", 500, 400, 580, 480, 0.93)
    mine = Building("gold_mine", 900, 300, 960, 360, 0.91)
    panned = Building("elixir_storage", 500, 331, 580, 411, 0.92)  # the view moved 69 px (battle 20261116_231207)
    rubble = Building("gold_storage", 900, 300, 960, 360, 0.42)  # a destroyed mine, read as a weak gold_storage
    relabelled = Building("gold_storage", 505, 405, 585, 485, 0.71)  # rubble where the elixir storage stood
    assert still_standing([panned, rubble, relabelled], [storage, mine]) == [panned]
