"""Shared fixtures. Saved frames are gitignored and published as a release asset
(`python -m tools.frames fetch`); without them a test that needs one is skipped, except under CI, where
it fails."""

import os
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main  # noqa: E402
from policy import thresholds  # noqa: E402
from policy.navigator import BAR, STAR  # noqa: E402
from vision.buttons import load_button_templates  # noqa: E402
from vision.glyphs import load_digit_templates  # noqa: E402
from vision.result import load_result_templates  # noqa: E402

FRAMES = ROOT / "templates" / "initial_collection"
UNKNOWN = ROOT / "templates" / "unknown"


# What the saved frames were recorded with. main.py and policy/ hold whatever the last live run needed
# (a data run's zero thresholds, tonight's deck, a demo's full battles); the tests must not depend on it.
MIN_TOTAL, MAX_NEXTS, MAX_UNREADABLE = 800_000, 15, 3  # shown gold + elixir; frame 24, the base the loop tests attack, clears it
DECK = (("troop", 24), ("skip", 0), ("hero", 1), ("hero", 1), ("spell", 11))  # the five cards on frames 9-45
SIX_CARD_DECK = (("troop", 24), ("skip", 0), ("hero", 1), ("hero", 1), ("hero", 1), ("spell", 11))  # frame 46


@pytest.fixture(autouse=True)
def pinned_settings(monkeypatch):
    monkeypatch.setattr(thresholds, "MIN_TOTAL", MIN_TOTAL)
    monkeypatch.setattr(thresholds, "MAX_NEXTS", MAX_NEXTS)
    monkeypatch.setattr(thresholds, "MAX_UNREADABLE", MAX_UNREADABLE)
    monkeypatch.setattr(main, "DECK", DECK)
    monkeypatch.setattr(main, "ITERATIONS", 1)
    monkeypatch.setattr(main, "ARMS", (STAR,))
    monkeypatch.setattr(main, "SEARCHES", (BAR,))
    monkeypatch.setattr(main, "BOLTS_PER_TARGET", 4)
    monkeypatch.setattr(main, "HOME_SETTLE_SECONDS", 0.0)  # the sequences predate it; test_loop checks it on its own


def _load(path: Path):
    if not path.exists():
        if os.environ.get("CI"):  # GitHub Actions: the frames were fetched, so a missing one is an error
            raise FileNotFoundError(f"{path.name} is not in tests/frames.txt; see tools/frames.py")
        pytest.skip(f"{path.name} is not on this machine (python -m tools.frames fetch)")
    return cv2.imread(str(path))


@pytest.fixture
def frame():
    """frame(n) loads adb_frame_n.png."""
    return lambda n: _load(FRAMES / f"adb_frame_{n}.png")


@pytest.fixture
def unknown_frame():
    """unknown_frame(name) loads a frame main.py saved as unrecognized."""
    return lambda name: _load(UNKNOWN / name)


@pytest.fixture(scope="session")
def buttons():
    return load_button_templates()


@pytest.fixture(scope="session")
def digits():
    return load_digit_templates()


@pytest.fixture(scope="session")
def result_digits():
    return load_result_templates()
