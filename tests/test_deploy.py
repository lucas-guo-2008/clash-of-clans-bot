"""Deploy points and the first card are found on scout frames and nowhere else."""

import math

import cv2
import numpy as np
import pytest

from vision.deploy import MAX_POINTS, UI_RECTS, card_spent, deck_slots, deploy_points

WITH_OUTLINE = [5, 6, 9, *range(10, 18), 41, 42, 47]
NO_OUTLINE = [0, 1, 2, 3, 4, 7, 8, 43]  # 4 and 43 are scout frames with no outline drawn; 43 has red walls


@pytest.mark.parametrize("n", WITH_OUTLINE)
def test_outline_frame_gives_full_set_of_points(frame, n):
    points = deploy_points(frame(n))
    assert len(points) == MAX_POINTS
    for p in points:
        assert not any(x0 <= p.x < x1 and y0 <= p.y < y1 for x0, y0, x1, y1 in UI_RECTS)


# Frames whose outline gives well over MAX_POINTS candidates in runs: every n-th ray kept points 19-33 px
# apart on each; the farthest-apart pick leaves none closer than 44.
@pytest.mark.parametrize("n", [5, 6, 10, 11, 13, 14, 26, 47])
def test_points_are_spread_out_and_in_ray_order(frame, n):
    points = deploy_points(frame(n))
    xy = np.array([(p.x, p.y) for p in points], float)
    apart = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    np.fill_diagonal(apart, np.inf)
    angles = [math.atan2(p.y - 540, p.x - 960) % (2 * math.pi) for p in points]
    assert apart.min() >= 40
    assert angles == sorted(angles)  # the redeploy takes points from the opposite half of the list


# Points the old finder put just past a wall, where the outline was hidden under the deck or not
# drawn; the drops were refused live (41: 4 dragons left on the card, 42: 7).
REFUSED = {
    41: [(1141, 756), (1125, 768), (925, 864), (905, 851)],
    42: [(1317, 714), (1231, 784), (1141, 853), (911, 817)],
}


@pytest.mark.parametrize("n", REFUSED)
def test_no_point_past_a_wall(frame, n):
    for p in deploy_points(frame(n)):
        assert all(abs(p.x - x) + abs(p.y - y) > 60 for x, y in REFUSED[n]), (p.x, p.y)


def test_outline_cut_by_obstacles_still_counts(frame):
    # Frame 47: obstacles split the north-west and top outline into 125-147 px pieces, under
    # MIN_SPAN; dropping them left the whole upper-left side without a point.
    upper_left = [p for p in deploy_points(frame(47)) if p.x < 960 and p.y < 250]
    assert len(upper_left) >= 2


@pytest.mark.parametrize("n", NO_OUTLINE)
def test_no_outline_gives_no_points(frame, n):
    assert deploy_points(frame(n)) == []


# Left edge of every deck card. Hero cards (current deck, slots 3-4) have dark art and the
# spell's is white, so these come from card outlines, not art.
CURRENT_DECK = [140, 302, 463, 608, 769]
DECK_LEFTS = {
    4: [148, 294, 453, 615],  # older 4-card deck, shifted 9 px
    5: [140, 285, 447, 607, 769],
    6: [140, 285, 447, 609, 771],
    7: [134, 299, 463, 606, 769],  # battle: the selected card is raised and wider
    **{n: CURRENT_DECK for n in [9, *range(10, 18)]},
    46: [140, 302, 463, 608, 753, 914],  # six cards: a third hero (Town Hall 11, 2026-11-16)
}


@pytest.mark.parametrize("n, lefts", DECK_LEFTS.items())
def test_every_deck_card_is_found(frame, n, lefts):
    assert [s.x for s in deck_slots(frame(n))] == lefts


@pytest.mark.parametrize("n", [0, 1, 2, 3, 8, *range(18, 24), 25])  # no deck; 1, 23, 25 have card-width edges elsewhere
def test_no_deck_gives_no_slots(frame, n):
    assert deck_slots(frame(n)) == []


def test_resized_frame_is_refused(frame):
    with pytest.raises(ValueError):
        deploy_points(cv2.resize(frame(5), (960, 540)))

@pytest.mark.parametrize("n, spent", [(44, [True, False, False, False, False]),
                                      (45, [False, False, False, False, False]),
                                      (41, [False, False, False, False, False])])  # scout: nothing dropped yet
def test_spent_card_is_greyed(frame, n, spent):
    f = frame(n)
    assert [card_spent(f, s) for s in deck_slots(f)] == spent
