"""spell_targets is pure: which detected air defenses the lightning goes to."""

from policy.spells import spell_targets
from vision.buildings import Building


def ad(x, y, conf):
    return Building("air_defense", x - 30, y - 30, x + 30, y + 30, conf)


def test_strikes_as_many_air_defenses_as_the_bolts_destroy_most_confident_first():
    weak, strong, middle = ad(600, 400, 0.4), ad(900, 300, 0.95), ad(1200, 500, 0.8)
    storage = Building("gold_storage", 700, 600, 760, 660, 0.99)
    assert spell_targets([weak, storage, strong, middle], spells=11, per_target=4) == [strong, middle]
    assert spell_targets([weak, storage, strong, middle], spells=11, per_target=3) == [strong, middle, weak]
    assert spell_targets([weak, strong], spells=3, per_target=4) == []


def test_air_defense_under_the_cards_is_not_tapped():
    under_deck = ad(1000, 950, 0.99)
    assert spell_targets([under_deck, ad(900, 300, 0.9)], spells=11, per_target=4) == [ad(900, 300, 0.9)]
