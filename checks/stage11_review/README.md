# Stage 11 unexplained activity check

Evaluates Stage 11 review items (`UnexplainedActivity` in `src/home_tower/review.py`) on 10 clips with ordinary movement, lights switched on or off, and a moving camera. None of them has movement that nothing explains, so every review item they raise is a false alert. Nine more clips, with things moving or lights flashing and nobody there, test what it should raise.

## How unexplained activity is read

Each observation compares the frame with one from a second earlier, on a 64×36 grid of brightness cells:

- **The room's typical change is taken off every cell**, so an exposure shift or a slowly dimming light cancels out. A cell is moving when what's left is at least 12 brightness levels.
- **Explained movement:** cells inside a person, cat, dog or TV box (each widened by 10%) are explained. This uses both the frame now and the frame it's compared with, because something that moved changes both where it is and where it was. A person explains their own movement whether or not anyone has said who they are, so an unassigned person never becomes a review item; that is Stage 3's job.
- **Unreadable** when:
  - the frame is dark;
  - the whole picture shifted by 2 pixels a second or more (at 640 wide), measured by phase correlation, which means the camera itself moved;
  - more than 40% of the cells change at once, as when a room light is switched.
- **Unexplained** when at least 1% of the cells move with nothing to explain them. Otherwise **quiet**.

Unexplained readings no more than 2 seconds apart form a run. A run that lasts **10 seconds** opens an incident, dated from its first reading. The incident stays open until **30 seconds** pass without an unexplained reading, then becomes one review item: the room, start and end, the reason, and the area that moved. Rooms are named in the preview (default "Room"). Items can be dismissed and restored, and nothing is recorded, so the household has to look at the room itself.

## The sample

Picked before any run: 5 medium and 5 hard.

| Clip | Difficulty | What happens |
|---|---|---|
| EnterExitCrossingPaths1front | medium | CAVIAR, fixed camera: people walking along a corridor and crossing |
| Rest_InChair | medium | CAVIAR, fixed camera: a person walking in, lying on the floor, resting in a chair |
| ZSJ2I | medium | Charades, handheld: a person closing a door |
| FKK5R | medium | Charades, handheld: a person turning on the light |
| 115MY | medium | Charades, handheld: a person opening a door and turning on the light |
| 8YZ8X | hard | Charades, on a stand: a person walking in front of the camera and turning off a lamp, TV on |
| W3I8W | hard | Charades, handheld: a person walking in and turning off the light |
| X2QWR | hard | Charades: a person turning off the light and leaving, TV on |
| 543 | hard | Mixkit: the camera dollies past a post with a dog behind it |
| 3097 | hard | Mixkit: a puppy at night, filmed by a moving camera |

Each frame is also read **blind**, with no boxes at all, as if the detector had missed everything. Then people moving become unexplained, which tests that a long stretch of movement gives one item, not one per burst.

## Results

| | Review items | Notes |
|---|---|---|
| Normal reading | **0 of 10 clips** | No false alerts |
| Blind reading | 2: Rest_InChair 1.0–40.5 s, 8YZ8X 20.2–41.6 s | One item each for 40 s and 21 s of people moving on and off |

What the numbers show:

- **The first run raised 2 false alerts, and this was the cause.** Rest_InChair was flagged for 40 s and 8YZ8X for 21 s. Comparing a frame with one from a second earlier marks where a walking person was as well as where they are, and only the current box explained it. Explaining both frames' boxes removed both alerts; `tests/test_review.py` has a test that fails without the fix.
- **One near-miss is a real miss by the detector.** In Rest_InChair, 6.6–15.3 s is still read unexplained: the person lying on the floor in this top-down fisheye view isn't detected in any frame checked, even at 10% confidence. That's 8.7 s, under the 10 s that opens an item. A person on the floor that nothing detects is exactly what this stage should flag, so this one should arguably have been flagged.
- **The blind items are one per incident.** In Rest_InChair the run broke at 15.3 s and resumed at 36.1 s, 21 s later. The 30-second rule kept it one item instead of two. The corridor clip's blind run lasted 8 s before the clip ended, so it correctly raised nothing.
- **A handheld camera is unreadable almost all the time.** The handheld Charades and moving Mixkit clips read unreadable 91–97% of the time, because the shake shifts the picture more than 2 pixels a second. So nothing is ever flagged, falsely or not. A home camera is fixed, so these clips test camera movement, not this stage's everyday accuracy.
- **A lamp switched off is local, not global.** In 8YZ8X, switching off the lamp changes only its corner of the picture, so the 40% rule doesn't catch it. It was explained here only because the person switching it off stood next to it.

## Movement with nobody there

The 10 clips above can only show false alerts. `UNATTENDED` in `review_check.py` lists 9 Mixkit clips (`videos/stage11-mixkit/`) with no person, pet or TV in them. Each was labeled with what it should raise before it was read, and `--unattended` runs them through the same pipeline.

| Clip | What happens | Should raise an item | Raised |
|---|---|---|---|
| 29445 | Laundry blowing on a line for 18 s | yes | **1** (1.0–18.3 s) |
| 45121 | A washing machine drum turning | yes | **1** (2.5–18.3 s) |
| 45203 | A washing machine drum spinning, then tumbling | yes | **1** (2.5–29.9 s) |
| 3977 | A curtain swaying by a window, 11 s | too short to say | 0; unexplained 74% of the time |
| 3978 | A curtain swaying at night, 11 s | too short to say | 0; unexplained 86% of the time |
| 20241 | Filmed inside a washing machine: the whole picture moves | no | 0; unreadable 95% |
| 12550 | Out-of-focus tree lights twinkling | no | 0; unreadable 64% |
| 29431 | A display of flashing lights at night | no | **1** (1.0–13.4 s) |
| 19550 | Lights flashing behind candles | no | **1** (1.1–22.6 s) |

- **Real movement that nothing explains is flagged, once: 3 of 3.** Each clip raised one item covering the whole movement, not one per burst. The two curtain clips end a second after the 10 seconds an item needs, and read unexplained for most of it.
- **Lights that keep flashing are flagged as if they moved: 2 of 3.** A brightness grid can't tell a light changing from a thing moving. The household can dismiss the item, but lights that flash every evening would raise one every evening.
- **A lamp switched once is not flagged.** Comparing each frame with one a second earlier, a switch is over within a second, far short of the 10 an item needs. `tests/test_review.py` shows it for a lamp nobody is near, and none of the five light-switching clips above raised an item.

## Limits

- **No household incident has been measured.** The unattended clips are stock footage, three of them filmed close up. The merge criteria need household recordings of something sustained that nobody explains: a curtain in a draught, a robot vacuum, a person the detector misses.
- **Flashing lights are flagged.** Decorative lights, a flickering lamp or a screen the TV box doesn't cover would each raise an item if they keep changing for 10 seconds. Sunlight moving across a wall changes too slowly to be flagged.
- **The thresholds are first guesses:** 1% of cells, 10 seconds, 30 seconds quiet and a 2-pixel-a-second camera shift. They come from these clips only.

## Reproduce

```bash
python checks/stage11_review/review_check.py --check   # replay the saved readings through the incident rule, no models or videos
python checks/stage11_review/review_check.py --run     # rerun the 10 clips (needs models; about 35 minutes on CPU)
python checks/stage11_review/review_check.py --check --unattended   # the same two, on the 9 unattended clips (about 10 minutes to run)
python checks/stage11_review/review_check.py --run --unattended
```

`--run` saves each frame's normal and blind readings to `frames.json.gz`. `--check` replays them and compares with `results.json` (`unattended_frames.json.gz` and `unattended_results.json` with `--unattended`).
