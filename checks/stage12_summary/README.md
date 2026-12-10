# Stage 12 daily summary check

Checks the day summary (`daily_summary` in `src/home_tower/summary.py`, served at `GET /summary?date=YYYY-MM-DD` and shown at the top of the preview page) against the events it is built from.

## How a day is summed up

A day runs from local midnight to the next, so a daylight-saving day lasts 23 or 25 hours. Every total is recomputed from the saved events on each request, using the current profile assignments, so correcting a segment moves its time and nothing is stored twice:

| Total | Belongs to the day by | Across midnight |
|---|---|---|
| Sitting, unclear posture, TV watching and uncertain TV, per member | Time clipped to the day | Split between the two days |
| Pet moving, resting and carried, per pet | Time clipped to the day | Split between the two days |
| Sleep episodes, people's and pets' | The day the episode ends, like "last night's sleep" | Counted once, on the morning's day |
| Meals and possible meals | The day the meal starts | Counted once |
| Feeding visits | The day the visit starts | Counted once |
| Review items, and those not yet looked at | The day the item starts | Counted once |
| Coverage: observed, missed, still to come | Time clipped to the day | Split |

- **Overlaps are kept.** Sitting and watching TV overlap, and both totals hold the shared time, so they aren't meant to be added up. The page says so.
- **Unassigned time is shown.** Time in segments nobody is assigned to is its own "Unassigned" row, so every second of a segment is in exactly one row. A crowded track holds no segment, so that time is in no row, as in the 24-hour lists.
- **Coverage after a crash.** Each presence state now records when it was last seen, refreshed every 5 seconds while frames arrive. Coverage ends 5 seconds after that at most, so the time between a crash and the next start counts as missed instead of observed. Histories from before this change have no last-seen time, and their states run until the next event, as before.

## Checks

**Without models** (`tests/test_summary.py`, 8 tests), each on hand-made events with known answers:

- A daylight-saving day is 23 or 25 hours.
- Sitting from 23:50 to 00:10 gives 10 minutes to each day, and TV watching while sitting is in both totals.
- Correcting a segment from one profile to another moves all its time; clearing it moves the time to Unassigned.
- A restart reusing track number 1 is a different person in a different run, and both are counted.
- A night from 23:00 to 07:00 counts once, on the day it ends, with the same total as the sleep list.
- Coverage counts a gap before the camera starts, a crash gap ending 5 seconds after the last heartbeat, a restart, and an old history without heartbeats. Today's remaining hours are "still to come", not missed.
- Pets split activity at midnight, count sleep on its waking day and a visit from before midnight on its first day.
- Reading the summary twice, or after reopening the history as a restart does, gives the same result.

**With models** (`summary_check.py`): the real preview server on a temporary history, fed a recording at 5 frames a second like the browser, with the longest stretch assigned to a profile through the API:

| Clip | Frames | Result |
|---|---|---|
| charades_0TKKR (one person eating in front of the TV) | 270 | Every total equal to its segments; coverage covers the whole day |
| charades_8YZ8X (two people on a couch) | 209 | Every total equal to its segments; most time is unclear and crowded, Stage 3's known limit for people pressed together |

The totals depend on the clock and the processing speed, so this check has no saved results; it prints the summary and exits 1 if anything doesn't reconcile.

**Replay.** Replaying a recording (`compare_video.py`) writes only its JSON report and video, never the household history, so replaying the same recording any number of times leaves every daily total unchanged.

## Limits

- **No household day has been checked.** The merge criteria need a real day with a known routine, a night crossing midnight and a restart.
- **Recordings can't be added to a day.** If the household wants a recording counted, it would need importing with its own start time and a key from the file's hash, so importing it twice replaces instead of adding. That is a design decision still to make.
- **Coverage is accurate to about 5 seconds** at the end of a session or after a crash, because of the heartbeat interval.

## Reproduce

```bash
python -m pytest tests/test_summary.py                                           # no models
python checks/stage12_summary/summary_check.py videos/stage5-charades/charades_0TKKR.mp4   # needs models; about 2 minutes on CPU
```
