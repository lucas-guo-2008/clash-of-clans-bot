# Clash of Clans Attack Bot

A computer-vision bot that farms loot in Clash of Clans by itself. It watches the game through
screenshots, decides what to do, and taps the screen. There is no game API and no injected code:
pixels in, touches out, against the real game running in an Android emulator on macOS.


https://github.com/user-attachments/assets/d5f756aa-da3f-40ea-96d4-405bb6b93b02

*One full cycle, sped up where nothing happens: the bot leaves home, skips 12 bases until one clears the loot bar, strikes three air defenses with lightning, drops the army along the edge it found, ends the battle at the first star with 83% of the loot taken, and goes home. Search 5×, battle 2×, the rest real time.*

![What the bot sees on a base it is about to attack](assets/what-the-bot-sees.jpg)

*One frame as the bot sees it: the screen it recognised and its decision (top), the loot it read,
the loot buildings it detected (yellow), where it will drop troops (cyan), and the army cards it
found (green).*

## What it does

1. **Finds its way around.** It recognises each screen from its buttons and walks from the home
   village to a battle and back, opening the reward crates on the way.
2. **Reads the loot.** It reads an opponent's gold, elixir and dark elixir off the screen, digit by
   digit, and skips bases that hold too little.
3. **Attacks.** It strikes the air defenses with lightning, finds the edge of the area where troops may be dropped, spreads the whole army around it, and fires the hero abilities.
4. **Knows when to leave.** It ends the battle at the first star instead of waiting out the clock.
5. **Keeps records.** Every base, battle and decision is logged, with frames, so a rule can be
   tested on past battles before it is tried live.

## Results

| | |
|---|---|
| **Ending at the first star** | **about +45% loot per hour** (41.9 vs 29.2 million per hour), measured live over 84 battles with each battle assigned its rule at random |
| Replay check | +42%, replaying the star rule on the same night's stall-arm battles (prediction fixed beforehand: +50–65%) |
| Lightning on air defenses | 28 of 28 battles won a star, against 33 of 40 with the same three heroes and no lightning (different days, not randomized); 48.7 million per hour over those 28, best run 57.8 over 10 |
| Loot threshold | a tie, measured live over 49 battles: 35.7 vs 34.7 million per hour against attacking the first readable base (replay had estimated about +20%) |
| Building detector | finds 98.7% of loot buildings on unseen bases (YOLO, trained on 276 hand-checked frames); retrained on 150 newer frames, it finds 97–98% of air defenses |
| Reading numbers | exact on every saved frame, with no OCR library |
| Speed | 3.6 decisions per second, end to end |
| Tests | 315, running the whole bot against saved frames with no emulator |

Two things the data ruled out, which mattered as much as what it confirmed: a learned
"is this base worth attacking" model could add only 3–8% over a single loot threshold even if it
were perfect, so it was not built; and the old habit of waiting for loot to stop arriving wasted
more than half of every battle.

## What's next: three-starring bases

The farming bot is finished. The next part is a model that looks at a base it has never seen and plans an
attack that destroys all of it, trained in a simulator that is checked against this bot's real battles. The
goal, method and to-do list are in **[PLAN.md](PLAN.md)**. The story so far, with the experiments behind it, is in
[WRITEUP.md](WRITEUP.md).

![Buildings marked on a held-out frame: white are classes the detector already knows, yellow are new](assets/claude-labels.jpg)

*The first step is reading the whole base, not just the loot. White labels are building types the detector
already knows; yellow are new ones, marked by Claude by eye.*

## Quick start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Start BlueStacks with Clash of Clans open at **1920×1080, landscape**, then:

```bash
adb connect 127.0.0.1:5555
```

```bash
.venv/bin/python main.py --dry-run    # name the screen it sees, tap nothing
```

```bash
.venv/bin/python main.py --show       # run, with a live window of what it sees and decides
```

Stop with Ctrl-C, or `q` in the window.

## Settings

All settings are constants in the code, not flags.

| Setting | Where | Meaning |
|---|---|---|
| `DECK` | `main.py` | Your army, card by card from the left. The bot stops if the deck on screen has a different number of cards. |
| `ITERATIONS` | `main.py` | Battles per run. |
| `MIN_TOTAL` | `policy/thresholds.py` | Gold + elixir a base must show to be attacked (1.5 million). |
| `ARMS` | `policy/navigator.py` | When to end a battle: `(STAR,)` at the first star, `(FULL,)` to watch whole battles. |

## Tests

```bash
.venv/bin/python -m pytest -q
```

About two minutes, no emulator needed. The saved frames are not in git; `.venv/bin/python -m tools.frames fetch`
downloads them (about 275 MB). Without them, the tests that need them are skipped.

## Layout

```
main.py     the loop and its settings
capture/    screenshots over ADB
vision/     image analysis: buttons, screens, numbers, deploy zone, cards, buildings
policy/     decisions: what to do on each screen, which bases to attack, when to end a battle
control/    taps
tools/      scripts for recording frames, cutting templates and training the detector
tests/      the test suite
templates/  button and digit templates
models/     the building detector
assets/     pictures used in these documents
```
