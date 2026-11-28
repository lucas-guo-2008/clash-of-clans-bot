"""Where the lightning goes: the air defenses, the one defense built to shoot down an air army."""

from vision.buildings import Building
from vision.deploy import UI_RECTS

TARGET = "air_defense"

# Lightning bolts that destroy one air defense (Lucas, 2026-11-28: 3 at lightning level 7 on the air defenses met at
# Town Hall 11). Re-check after a spell or opponent level change: bolt damage at the spell's level
# against the hit points of the air defenses the bot meets. Bolts that cannot finish another one are not cast.
BOLTS_PER_TARGET = 3


def spell_targets(buildings: list[Building], spells: int, per_target: int = BOLTS_PER_TARGET) -> list[Building]:
    """The air defenses to strike, most confident detection first, as many as `spells` bolts destroy outright.
    One whose centre is under the screen's buttons or cards cannot be tapped and is left alone."""

    def tappable(b: Building) -> bool:
        x, y = (b.x0 + b.x1) // 2, (b.y0 + b.y1) // 2
        return not any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in UI_RECTS)

    found = sorted((b for b in buildings if b.name == TARGET and tappable(b)), key=lambda b: -b.conf)
    return found[: spells // per_target]
