"""Reads the labels the game draws over buildings after a tap: a name in cream, and under it a level or loot
in green ("Archer Tower / Level 13", "Gold Mine / Gold: 12 832").

Both lines are flat colours inside a black outline, so a text pixel always lies on the line from black to the
text colour, whatever is behind it. `coverage` measures that, and turns the frame into clean text on black.
Everything after it works on coverage, so walls, snow and grass do not matter.

A label is found by its green prefix ("Level", "Gold:", ...). The digits after it, then the name above it, are
compared with saved strips, over the strip's own ink and outline only. Text lands on fractions of a pixel and is
only 8 px tall, so every glyph is saved at several sub-pixel positions.

It refuses rather than guesses. Every guard below stops a wrong reading seen on a real frame: the font's spacing
(an edge taken for a 1), whiteness inside a digit (a snowflake turning 8 into 3), a close runner-up, and the
centre, which both lines share: a level with a digit hidden behind the timer is off centre.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.loot import FRAME_SIZE

LABELS_DIR = Path(__file__).resolve().parent.parent / "templates" / "labels"

# Fill colours as BGR fractions of the green channel; the shade at the top of the screen scales all three.
GREEN = (0.357, 1.0, 0.792)
CREAM = (0.757, 1.0, 0.984)
HUE_TOL = 0.13

MAP_BOTTOM = 905  # the deck starts here
PREFIX_GATE = 0.27  # filter response (about the label's brightness on a real one) worth a closer look
PREFIX_MAX = 0.50  # distances below: 0 is a perfect match, 1 is an empty strip
DIGIT_MAX = 0.45
NUMBER_MAX = 0.36  # and the same over a whole number
NUMBER_MARGIN = 0.07  # how much more ink the runner-up must leave unexplained, as a share of one digit
INK_LEFT = 0.75  # coverage between two digits that counts as ink nobody explained
BEAM = 8  # numbers kept while reading
NAME_MAX = 0.50
NAME_MARGIN = 0.08
# The font's spacing in blank px, from 3,103 digits read by eye on nine bases. Tight on purpose: a missed digit
# leaves a wider gap than any of these, and an edge mistaken for a 1 a narrower one.
FIRST_GAP = {"Level": (2, 4), "Gold": (2, 4), "Elixir": (3, 5), "Dark Elixir": (3, 5)}  # after the prefix
FIRST_ONE_GAP = 3  # least gap before a leading 1
DIGIT_GAP = (-1, 5)  # between two digits; a wide 4 can reach a pixel into the next one
IN_GROUP_GAP, GROUP_GAP = 2, 2  # most within a group of three, least between groups
FOREIGN_MAX = 3.5  # whiteness inside a digit, summed over its pixels: a snowflake lies over it
CENTRE_TOL = 1.3  # px between the middles of the two lines; a lost 1 moves the lower one by 2
CENTRE_BIAS = 0.25  # names sit this much left of the line below them (451 labels, all within 1 px)
NAME_ROWS = 16  # height of a name strip, which ends where the green line starts
DIGIT_ROWS, PREFIX_ROWS = 13, 12
MAX_LEVEL = 25
CASTLE = "Clan Castle"  # "Clan Castle (0/35)": the strip stops after "(0/", since the capacity varies
INK_MIN = 0.45  # a label's own brightness: below this it is too dim to trust

# What the second line says for each kind of building; everything else shows a level.
LOOT_KIND = {"Gold Mine": "Gold", "Gold Storage": "Gold", "Elixir Collector": "Elixir", "Elixir Storage": "Elixir",
             "Dark Elixir Drill": "Dark Elixir", "Dark Elixir Storage": "Dark Elixir"}


@dataclass(frozen=True)
class Label:
    """One label. `reason` is None when it read cleanly; otherwise name, level and loot are all None."""

    x: float  # middle of the label
    y: int  # top of the green line
    name: str | None
    level: int | None
    loot: int | None
    reason: str | None = None
    fit: float = 0.0  # how far the number is from its saved digits, 0 to 1

    @property
    def ok(self) -> bool:
        return self.reason is None


class Strips:
    """Saved coverage strips of one size, each with a value, compared over their own ink and outline."""

    def __init__(self, images: np.ndarray, values: list) -> None:
        self.images = images.astype(np.float32)  # (N, h, w), 0-1
        self.values = np.array(values)
        near = [cv2.dilate((image > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)) for image in self.images]
        self.masks = np.stack(near).astype(np.float32)
        self.images *= self.masks
        self.energy = (self.images**2).sum((1, 2))
        ink = (self.images > 0.5).any(1)
        self.left = ink.argmax(1)  # first and one past the last inked column
        self.right = ink.shape[1] - ink[:, ::-1].argmax(1)

    def distances(self, patch: np.ndarray) -> np.ndarray:
        return np.sqrt((self.masks * (self.images - patch) ** 2).sum((1, 2)) / self.energy)

    def nearest(self, line: np.ndarray, xs: range, ys: range) -> list[tuple[float, int, int, int]]:
        """Best (distance, strip, x, y) for every value, nearest first, with the strip's corner at each (x, y)."""

        _, h, w = self.images.shape
        found: dict = {}
        for y in ys:
            for x in xs:
                patch = window(line, x, y, w, h)
                far = self.distances(patch)
                for i in np.argsort(far)[:12]:
                    value = self.values[i]
                    if value not in found or far[i] < found[value][0]:
                        found[value] = (float(far[i]), int(i), x, y)
        return sorted(found.values())


@dataclass(frozen=True)
class LabelTemplates:
    prefixes: dict[str, Strips]  # "Level", "Gold", "Elixir", "Dark Elixir"
    digits: Strips
    names: dict[str, Strips]


def coverage(image: np.ndarray, colour: tuple[float, float, float]) -> np.ndarray:
    """How much of a text colour each pixel holds, 0-1. Zero for any other hue."""

    pixels = image.astype(np.float32) / 255
    amount = pixels[..., 1]
    off = np.maximum(np.abs(pixels[..., 0] - amount * colour[0]), np.abs(pixels[..., 2] - amount * colour[2]))
    return amount * np.clip(1.6 - off / HUE_TOL, 0, 1)


def window(line: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """The w x h piece of `line` at (x, y); parts outside it are empty."""

    if x >= 0 and y >= 0 and y + h <= line.shape[0] and x + w <= line.shape[1]:
        return line[y : y + h, x : x + w]
    out = np.zeros((h, w), line.dtype)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, line.shape[1]), min(y + h, line.shape[0])
    if x1 > x0 and y1 > y0:
        out[y0 - y : y1 - y, x0 - x : x1 - x] = line[y0:y1, x0:x1]
    return out


def foreign(image: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """Whiteness that green text does not explain, 0-1: snow and health bars drift over labels."""

    return np.clip(image.min(axis=2).astype(np.float32) / 255 - cover * min(GREEN), 0, 1)


def next_digits(line: np.ndarray, end: int, allowed: tuple[int, int], top: int,
                digits: Strips) -> list[tuple[float, float, int, int, int]]:
    """Every digit that could come next after column `end`: (distance, squared residual, strip, x, y)."""

    line = line.copy()
    line[:, :end] = 0  # already read, so it must not count against the outline of the next one
    rows = range(top - 2, top + 1)  # a strip's ink starts at row 1, column 1
    columns = [digits.nearest(line, range(x, x + 1), rows) for x in range(end + allowed[0] - 1, end + allowed[1])]
    fits = []
    for k, column in enumerate(columns):
        others = columns[max(k - 1, 0) : k] + columns[k + 1 : k + 2]
        beside = [{digits.values[i]: d for d, i, _, _ in other} for other in others]
        for distance, i, x, y in column:
            value = digits.values[i]
            gap = x + int(digits.left[i]) - end
            if gap < (0 if value == 1 else allowed[0]):  # the edge of the digit before looks like a 1
                continue
            if distance <= DIGIT_MAX and all(distance <= other.get(value, 9) for other in beside):
                fits.append((distance, distance**2 * float(digits.energy[i]), i, x, y))
    return fits


def spaced_like_a_number(gaps: list[int]) -> bool:
    """Digits sit close together, with a space before every third one from the right."""

    count = len(gaps)
    return all(gaps[k] >= GROUP_GAP if (count - k) % 3 == 0 else gaps[k] <= IN_GROUP_GAP for k in range(1, count))


def read_number(line: np.ndarray, cover: np.ndarray, end: int, top: int, kind: str,
                digits: Strips) -> tuple[str, int, float, str | None]:
    """Read the number after a prefix that ends at column `end` of a scaled coverage strip: (digits, new end,
    distance from the saved digits, None or why not to trust them). `cover` is `foreign` over the same strip.

    A digit cut a pixel too narrow leaves an edge that looks like a 1, so no digit is settled on its own: the
    whole numbers that fit are compared, and the one that leaves the least ink unexplained wins."""

    unfinished: list = [(0.0, "", end, [], [], 0.0)]  # residual, text, end, gaps, boxes, energy
    finished: list = []
    following: dict[int, list] = {}
    while unfinished:
        grown: dict = {}
        for residual, text, stop, gaps, boxes, energy in unfinished:
            if stop not in following:
                fits = next_digits(line, stop, DIGIT_GAP if text else FIRST_GAP[kind], top, digits)
                following[stop] = [f for f in fits if text or digits.values[f[2]] != 1
                                   or f[3] + int(digits.left[f[2]]) - stop >= FIRST_ONE_GAP]
            fits = following[stop] if len(text) < 8 else []
            if not fits:
                finished.append((residual, text, stop, gaps, boxes, energy))
            for _, extra, i, x, y in fits:
                left, right = x + int(digits.left[i]), x + int(digits.right[i])
                skipped = line[top : top + 8, stop + 1 : max(left - 1, stop + 1)]
                missed = float((skipped[skipped > INK_LEFT] ** 2).sum())
                longer = (residual + extra + missed, text + str(digits.values[i]), right, gaps + [left - stop],
                          boxes + [(left, right, y)], energy + float(digits.energy[i]))
                key = (longer[1], right)
                if key not in grown or longer[0] < grown[key][0]:
                    grown[key] = longer
        unfinished = sorted(grown.values())[:BEAM]

    reach = max(f[2] for f in finished)
    whole = sorted(f for f in finished if f[1] and f[2] >= reach - 2)
    fitting = [f for f in whole if spaced_like_a_number(f[3])]
    if not fitting:
        return "", end, 1.0, "no number after the prefix"
    if fitting[0] is not whole[0] and whole[0][1] != fitting[0][1]:
        return fitting[0][1], fitting[0][2], 1.0, f"{whole[0][1]} fits better but is not spaced like a number"
    residual, text, stop, _, boxes, energy = fitting[0]
    fit = float(np.sqrt(residual / energy))
    if fit > NUMBER_MAX:
        return text, stop, fit, f"{text} fits badly ({fit:.2f})"
    rival = next((f for f in fitting if f[1] != text), None)
    if rival and rival[0] - residual < NUMBER_MARGIN * float(digits.energy.mean()):
        return text, stop, fit, f"could be {text} or {rival[1]}"
    for k, (left, right, y) in enumerate(boxes, 1):
        if float(cover[y + 2 : y + 8, left:right].sum()) > FOREIGN_MAX:
            return text, stop, fit, f"something lies over digit {k} of {text}"
    return text, stop, fit, None


def find_prefixes(green: np.ndarray, prefixes: dict[str, Strips]) -> list[tuple[str, int, int, int, float]]:
    """Every green prefix on the frame: (kind, left, end, top, brightness of its ink)."""

    hits = []
    for kind, strips in prefixes.items():
        image, mask = strips.images[0], strips.masks[0]
        h, w = image.shape
        # ink counts for a spot and outline against it; an even background cancels out
        kernel = (image - image.sum() / mask.sum()) * mask
        scores = cv2.filter2D(green, cv2.CV_32F, kernel / (kernel * image).sum(), anchor=(0, 0),
                              borderType=cv2.BORDER_CONSTANT)
        peaks = (scores >= PREFIX_GATE) & (scores == cv2.dilate(scores, np.ones((7, 15), np.uint8)))
        for y, x in zip(*np.nonzero(peaks)):
            ink = float(np.median(window(green, x, y, w, h)[image > 0.9]))
            if ink < INK_MIN:  # most false peaks stop here
                continue
            distance, i, px, py = strips.nearest(np.clip(window(green, x - 2, y - 2, w + 4, h + 4) / ink, 0, 1.05),
                                                 range(1, 4), range(1, 4))[0]
            if distance <= PREFIX_MAX:
                left = x - 2 + px
                hits.append((w, -distance, kind, left + int(strips.left[i]), left + int(strips.right[i]), y - 2 + py, ink))
    kept: list = []
    for hit in sorted(hits, reverse=True):  # "Dark Elixir:" before the "Elixir:" inside it
        if all(abs(hit[5] - k[5]) > 6 or hit[4] < k[3] or k[4] < hit[3] for k in kept):
            kept.append(hit)
    return [(kind, left, end, y + 1, ink) for _, _, kind, left, end, y, ink in kept]


def middles_of(name: str, strips: Strips) -> np.ndarray:
    """The column each strip's text is centred on. The castle's strip stops before its capacity does."""

    if name == CASTLE:
        return np.full(len(strips.values), strips.images.shape[2] / 2)
    return (strips.left + strips.right) / 2


def read_name(cream: np.ndarray, centre: float, top: int, ink: float, kind: str,
              names: dict[str, Strips]) -> tuple[str | None, str | None]:
    """The name centred over a green line: (name, None) or (None, why not)."""

    half = 110
    x0, y0 = int(round(centre)) - half, top - NAME_ROWS - 1
    if y0 < 0:
        return None, "name off the top of the screen"
    line = np.clip(window(cream, x0, y0, 2 * half, NAME_ROWS + 2) / ink, 0, 1.05)
    found = []
    for name, strips in names.items():
        middles = middles_of(name, strips)
        x = centre - x0 - middles[0]
        distance, i, at, _ = strips.nearest(line, range(int(round(x)) - 3, int(round(x)) + 4), range(3))[0]
        found.append((distance, abs(at + middles[i] - (centre - x0) + CENTRE_BIAS), name))
    found.sort()
    distance, off, name = found[0]
    if distance > NAME_MAX:
        return None, f"unknown name ({name} at {distance:.2f})"
    if found[1][0] - distance < NAME_MARGIN:
        return None, f"name could be {name} or {found[1][2]}"
    if name != CASTLE and off > CENTRE_TOL:
        return None, f"lines not centred on each other ({off:.1f} px)"
    if LOOT_KIND.get(name, "Level") != kind:
        return None, f"{name} does not show {kind}"
    return name, None


def read_labels(frame: np.ndarray, templates: LabelTemplates) -> list[Label]:
    """Every label on a frame, top to bottom. A label that cannot be read for certain is still listed, with
    the reason and no values."""

    if frame.shape[:2] != FRAME_SIZE:
        raise ValueError(f"expected a {FRAME_SIZE[1]}x{FRAME_SIZE[0]} frame, got {frame.shape[1]}x{frame.shape[0]}")

    green, cream = coverage(frame[:MAP_BOTTOM], GREEN), coverage(frame[:MAP_BOTTOM], CREAM)
    other = foreign(frame[:MAP_BOTTOM], green)
    labels = []
    for kind, left, end, top, ink in find_prefixes(green, templates.prefixes):
        x0, y0 = left - 4, top - 3
        line = np.clip(window(green, x0, y0, end - left + 90, 16) / ink, 0, 1.05)
        cover = window(other, x0, y0, end - left + 90, 16)
        text, stop, fit, reason = read_number(line, cover, end - x0, top - y0, kind, templates.digits)
        centre = (left + x0 + stop) / 2
        name = None
        if reason is None:
            name, reason = read_name(cream, centre, top, ink, kind, templates.names)
        if reason is None and kind == "Level" and not 1 <= int(text) <= MAX_LEVEL:
            name, reason = None, f"level {text} does not exist"
        value = int(text) if reason is None else None
        labels.append(Label(centre, top, name, value if kind == "Level" else None,
                            None if kind == "Level" else value, reason, fit))
    return sorted(labels, key=lambda label: (label.y, label.x))


def load_label_templates(directory: Path = LABELS_DIR) -> LabelTemplates:
    """Each PNG holds one value's strips, stacked top to bottom, and is named after the value."""

    def strips(path: Path, height: int, value) -> tuple[np.ndarray, list]:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape[0] % height:
            raise ValueError(f"could not read label strips from {path}")
        cut = image.reshape(-1, height, image.shape[1]) / 255
        return cut, [value] * len(cut)

    prefixes = {p.stem: Strips(*strips(p, PREFIX_ROWS, p.stem)) for p in sorted((directory / "prefixes").glob("*.png"))}
    names = {p.stem: Strips(*strips(p, NAME_ROWS, p.stem)) for p in sorted((directory / "names").glob("*.png"))}
    cut = [strips(directory / "digits" / f"{d}.png", DIGIT_ROWS, d) for d in range(10)]
    if not prefixes or not names:
        raise FileNotFoundError(f"no label strips in {directory}; run tools/extract_labels.py")
    digits = Strips(np.concatenate([c[0] for c in cut]), [v for c in cut for v in c[1]])
    return LabelTemplates(prefixes, digits, names)
