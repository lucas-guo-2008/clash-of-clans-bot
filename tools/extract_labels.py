"""Grow the label strips in templates/labels from tapped frames whose labels were read by eye.

    python -m tools.extract_labels b01 b02 b03

Each base is a folder in data/tap_labels holding frames and `labels.json`: {"a_00.png": [[x, y, name, value], ...]},
with (x, y) the middle of the green line. A null value means it could not be read by eye either; a fifth item,
"touched", marks a label with something over part of it. Neither is cut.

The digits of a known number are cut with the strips there are now, each looked for only as its true value, so
the set can grow but not start from nothing (the first one was cut by hand on 2026-12-21). Strips that are nearly
the same are averaged; what stays apart is the same glyph at another sub-pixel position. Keep some bases out:
strips score well on the frames they came from, so those say nothing about how well the reader works.
"""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from vision import labels as lab
from vision.labels import CASTLE, CREAM, DIGIT_ROWS, GREEN, MAP_BOTTOM, NAME_ROWS, PREFIX_ROWS, Strips, window

DATA = Path(__file__).resolve().parent.parent / "data" / "tap_labels"
MAX_WIDTH = 7  # px of ink in the widest digit
HALF = 110  # half the width a name is cut at before trimming
SAME_DIGIT, SAME_PREFIX, SAME_NAME = 0.20, 0.25, 0.20  # distance below which two strips are averaged
KEEP_PREFIXES, KEEP_NAMES = 10, 8  # most strips kept of one prefix or name


def merge(strips: list[np.ndarray], same: float) -> list[np.ndarray]:
    """Average strips closer than `same` to each other, biggest group first."""

    stack = np.stack(strips).astype(np.float32)
    energy = (stack**2).sum((1, 2))
    left = np.arange(len(stack))
    groups = []
    while len(left):
        near = [left[np.sqrt(((stack[left] - stack[i]) ** 2).sum((1, 2)) / energy[i]) < same] for i in left[:60]]
        group = max(near, key=len)
        groups.append((len(group), stack[group].mean(0)))
        left = np.setdiff1d(left, group)
    return [strip for _, strip in sorted(groups, key=lambda g: -g[0])]


def drop_misfits(digits: list[tuple[str, int, np.ndarray]]) -> dict[int, list[np.ndarray]]:
    """Drop every cut digit whose closest match on another base is a different digit: cut a pixel off, or
    with something lying over it. One bad strip is enough for a wrong reading."""

    bases = np.array([base for base, _, _ in digits])
    values = np.array([value for _, value, _ in digits])
    flat = np.stack([strip.ravel() for _, _, strip in digits]).astype(np.float32)
    energy = (flat**2).sum(1)
    apart = energy[:, None] + energy[None] - 2 * flat @ flat.T
    apart[bases[:, None] == bases[None]] = np.inf
    same = values[:, None] == values[None]
    good = np.where(same, apart, np.inf).min(1) < 0.7 * np.where(same, np.inf, apart).min(1)
    kept = defaultdict(list)
    for (_, value, strip), fits in zip(digits, good):
        if fits:
            kept[value].append(strip)
    print(f"{(~good).sum()} of {len(good)} digits dropped as misfits")
    return kept


def drop_strays(strips: list[np.ndarray], ink: float = 0.45) -> tuple[np.ndarray, list[np.ndarray]]:
    """Blank everything but the text the strips share, and drop those with something lying over it."""

    middle = np.median(strips, 0)
    keep = cv2.dilate((middle > ink).astype(np.uint8), np.ones((3, 3), np.uint8))
    middle = middle * keep
    clean = [s * keep for s in strips if np.sqrt(((s * keep - middle) ** 2).sum() / (middle**2).sum()) < 0.5]
    return middle, clean


def own_ink(strip: np.ndarray, digit: int) -> np.ndarray | None:
    """Blank whatever is not the digit itself, such as a sliver of the next one; None if that is not one digit."""

    count, marks, stats, _ = cv2.connectedComponentsWithStats((strip > 0.45).astype(np.uint8), connectivity=4)
    if count < 2:
        return None
    big = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    _, _, w, h, _ = stats[big]
    if w > (MAX_WIDTH if digit != 1 else 4) or not 7 <= h <= 9:
        return None
    return strip * ((marks == 0) | (marks == big)) * cv2.dilate((marks == big).astype(np.uint8), np.ones((3, 3), np.uint8))


def cut_digits(line: np.ndarray, end: int, top: int, kind: str, text: str, digits: Strips):
    """The strip of each digit of a known number, and the column it ends at; None if it does not fit."""

    paths = [(0.0, end, [])]
    for char in text:
        longer = []
        for residual, stop, cuts in paths:
            allowed = lab.DIGIT_GAP if cuts else lab.FIRST_GAP[kind]
            longer += [(residual + extra, x + int(digits.right[i]), cuts + [(int(char), i, x, y)])
                       for _, extra, i, x, y in lab.next_digits(line, stop, allowed, top, digits)
                       if digits.values[i] == int(char)]
        paths = sorted(longer)[:4]
    if not paths:
        return None
    _, stop, cuts = paths[0]
    strips = [(digit, own_ink(window(line, x, y, digits.images.shape[2], DIGIT_ROWS) * digits.masks[i], digit))
              for digit, i, x, y in cuts]
    return [(digit, strip) for digit, strip in strips if strip is not None], stop


def cut_frame(path: Path, wanted: list, templates: lab.LabelTemplates) -> list:
    """(kind, prefix strip, digit strips, name, name strip) of every listed label on one frame."""

    frame = cv2.imread(str(path))[:MAP_BOTTOM]
    green, cream = lab.coverage(frame, GREEN), lab.coverage(frame, CREAM)
    found = lab.find_prefixes(green, templates.prefixes)
    out = []
    for x, y, name, value, *touched in wanted:
        if value is None or touched:
            continue
        near = [f for f in found if abs(f[3] + 4 - y) < 8 and f[1] < x < f[1] + 90]
        if not near:
            print(f"{path.parent.name}/{path.name} ({x}, {y}): no prefix")
            continue
        kind, left, end, top, ink = min(near, key=lambda f: x - f[1])
        line = np.clip(window(green, left - 4, top - 3, end - left + 90, 16) / ink, 0, 1.05)
        cut = cut_digits(line, end - left + 4, 3, kind, str(value), templates.digits)
        if cut is None:
            print(f"{path.parent.name}/{path.name} ({x}, {y}): could not cut {value}")
            continue
        centre = (left + left - 4 + cut[1]) / 2
        name_strip = window(cream, int(round(centre)) - HALF, top - NAME_ROWS, 2 * HALF, NAME_ROWS) / ink
        out.append((kind, window(green, left - 1, top - 1, end - left + 2, PREFIX_ROWS) / ink, cut[0],
                    name if top >= NAME_ROWS else None, np.clip(name_strip, 0, 1.05)))
    return out


def trim_name(name: str, strips: list[np.ndarray]) -> list[np.ndarray]:
    """Cut a name's strips to its letters, still centred, and average the ones that agree."""

    middle = np.median(strips, 0)
    # only the rows every letter fills: the Hero Hall's smoke sits just below and left of its name
    columns = np.nonzero((middle[3:10] > 0.55).sum(0) >= 2)[0]
    left = right = columns[np.abs(columns - HALF).argmin()]
    for x in columns[columns <= left][::-1]:
        left = x if left - x <= 8 else left  # words are at most 7 px apart
    for x in columns[columns >= right]:
        right = x if x - right <= 8 else right
    half = max(HALF - left, right + 1 - HALF) + 1
    clipped = [s.copy() for s in strips]
    for s in clipped:
        s[:, : left - 1] = 0
        s[:, right + 2 :] = 0
        if name == CASTLE:
            s[:, HALF + 40 :] = 0  # the capacity differs between levels
    # copies from one base share a background, which reaches about 0.7 when it is bright
    _, clean = drop_strays(clipped, 0.75)
    return [s[:, HALF - half : HALF + half] for s in merge(clean, SAME_NAME)[:KEEP_NAMES]]


def save(path: Path, strips: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (np.clip(np.concatenate(strips), 0, 1) * 255).round().astype(np.uint8))


def main(bases: list[str]) -> None:
    templates = lab.load_label_templates()
    jobs = [(DATA / base / frame, wanted) for base in bases
            for frame, wanted in json.loads((DATA / base / "labels.json").read_text()).items()]
    with ThreadPoolExecutor(6) as pool:
        cuts = [(job[0].parent.name, *c) for job, part in zip(jobs, pool.map(lambda job: cut_frame(*job, templates), jobs))
                for c in part]

    prefixes, digits, names = defaultdict(list), [], defaultdict(list)
    for base, kind, prefix, numbers, name, name_strip in cuts:
        prefixes[kind].append(np.clip(prefix, 0, 1.05))
        digits += [(base, digit, strip) for digit, strip in numbers]
        if name:
            names[name].append(name_strip)

    for kind, strips in prefixes.items():
        width = int(np.median([s.shape[1] for s in strips]))
        middle, clean = drop_strays([s for s in strips if s.shape[1] == width])
        save(lab.LABELS_DIR / "prefixes" / f"{kind}.png", [middle, *merge(clean, SAME_PREFIX)[:KEEP_PREFIXES]])
    for digit, strips in drop_misfits(digits).items():
        save(lab.LABELS_DIR / "digits" / f"{digit}.png", merge(strips, SAME_DIGIT))
    for name, strips in names.items():
        save(lab.LABELS_DIR / "names" / f"{name}.png", trim_name(name, strips))
    print(f"{len(cuts)} labels, {len(digits)} digits, {len(names)} names")


if __name__ == "__main__":
    main(sys.argv[1:])
