"""The labels after a tap: every reading is exact, and what cannot be read for certain is refused.

`tap_labels.json` holds what the labels say, read by eye: {frame: [[x, y, name, value], ...]}. A fifth item,
"touched", marks a label with the timer, snow or another label over part of it; a null value could not be read
by eye either. b17-b21 were never used for the strips in templates/labels. The other four frames each gave a wrong
reading once."""

import json
from pathlib import Path

import cv2
import pytest

from tests.conftest import ROOT, _load
from vision import labels as lab
from vision.labels import load_label_templates, read_labels

WANT = json.loads((Path(__file__).parent / "tap_labels.json").read_text())

# In full view, and still refused: something lies over a digit, or 8 and 9 come too close. A new entry here means
# the reader got worse; one that starts to read can be removed.
REFUSED = {("b01_a_11.png", 701), ("b01_a_11.png", 1081), ("b04_a_00.png", 651), ("b10_a_28.png", 919),
           ("b17_a_15.png", 442), ("b21_a_00.png", 1375)}


@pytest.fixture(scope="module")
def templates():
    return load_label_templates()


def tapped(name):
    return _load(ROOT / "templates" / "tap_labels" / name)


def told(label):
    return label.name, label.level if label.loot is None else label.loot


def beside(label, x, y):
    return abs(label.x - x) < 25 and abs(label.y + 4 - y) < 12


@pytest.mark.parametrize("name", WANT)
def test_labels_read_exactly_or_not_at_all(templates, name):
    found = read_labels(tapped(name), templates)
    for label in found:
        if label.ok:
            assert any(beside(label, x, y) and told(label) == (what, value) for x, y, what, value, *_ in WANT[name]), label
        else:
            assert (label.name, label.level, label.loot) == (None, None, None) and label.reason
    for x, y, what, value, *touched in WANT[name]:
        if value is not None and not touched and (name, x) not in REFUSED:
            assert any(beside(label, x, y) and label.ok for label in found), (x, y, what, value)


def test_a_snowflake_over_a_digit_is_refused(templates, monkeypatch):
    frame = tapped("b01_a_11.png")  # 92 868 with a flake over the first 8, which leaves a 3
    covered = [label for label in read_labels(frame, templates) if beside(label, 701, 538)]
    assert [label.ok for label in covered] == [False]
    monkeypatch.setattr(lab, "FOREIGN_MAX", 1e9)  # the guard is what stops it
    assert [told(label) for label in read_labels(frame, templates) if beside(label, 701, 538)] == [("Gold Storage", 92_368)]


def test_an_untapped_base_has_no_labels(templates):
    assert not [label for label in read_labels(tapped("b18_untapped.png"), templates) if label.ok]


@pytest.mark.parametrize("n", [1, 3, 8, 24, 38])  # home, army, result, scout, battle
def test_other_screens_have_no_labels(frame, templates, n):
    assert not [label for label in read_labels(frame(n), templates) if label.ok]


def test_resized_frame_is_refused(templates):
    with pytest.raises(ValueError):
        read_labels(cv2.resize(tapped("b18_untapped.png"), (960, 540)), templates)
