# Stage 5 TV watch-time check

Evaluates Stage 5 (`src/home_tower/tv.py`) across 45 clips from the public Charades v1 dataset (22 watching or partial watching, 12 two-person scenes, 8 negative controls with a television present, and 3 negative controls without a television).

## How the screen is read

The screen is always compared with the room around it, never with fixed pixel levels, so camera exposure, gain, and a moving camera cancel out.

- **Brightness**: the screen's mean luma divided by the whole frame's.
- **Change**: how much the screen changed over the last 0.5 s, divided by how much the room changed (plus one luma level for compression noise). Both are measured on fixed grids (16×9 for the screen, 64×36 for the room), so resolution does not matter. Change is measured only while the TV box has moved less than one screen grid cell and no person overlaps the screen; otherwise there is no change reading.

| Reading | Screen |
|---|---|
| Brightness at least 1: brighter than the room | on |
| Change at least 2: the picture moves twice as much as the room | on |
| Change under 1 and brightness under 0.5: still and dark | off |
| Anything else, or no reading yet | uncertain |

Only `on` can count as watching. `off` and `uncertain` both add zero watch time; `uncertain` leaves the time for review instead of claiming the TV is off.

The off rule needs both conditions because brightness alone cannot tell a glossy panel that is off from a dim, still picture. Panels that are off and reflect the room read 0.52–0.74 of the room's brightness here (NGMK1, SAK7K, D6J8Q), and dim, still pictures read 0.57–0.85 (WT46G, 2DO31, DQTAY, MAUMO, QN7Y2, AC9NI). Panels that are clearly off read 0.03–0.35.

A person faces the TV when the nose, eyes, ears, and shoulders (COCO joints 0–6) point toward the screen centre, as before. A watch state must hold for 0.3 s before it counts.

In auto mode the TV is the largest box the detector labels `tv`. COCO's `tv` class includes computer monitors, so in a room with a monitor, set the TV box in the household settings; a configured box replaces detection.

## Results

Seconds summed over the clips in each category. "Before" is the earlier version, which compared the screen with fixed luma levels; "now" is this version.

| Category | Clips | Labeled watching | Watching inside labels | Watching outside labels | Uncertain |
|---|---|---|---|---|---|
| Watching or partial | 22 | 351.6 | 135.1 → 132.7 | 39.2 → 28.9 | 232.7 → 224.6 |
| Two people | 12 | 264.3 | 96.2 → 95.6 | 7.3 → 5.2 | 194.8 → 185.2 |
| Negative, TV present | 8 | 0 | 0 | 2.5 → 2.1 | 86.1 → 138.9 |
| Negative, no TV | 3 | 0 | 0 | 0 | 4.1 → 4.1 |

In two-person clips both viewers' time is summed, so watching inside the labels can exceed the labeled time (WLKEF). Uncertain time rose in the negatives because glossy panels that are off but at least half as bright as the room now read uncertain rather than off (D6J8Q, NGMK1).

Merge criteria:

- **TV off contributes zero.** Watching needs the screen read as `on`. After SAK7K's television is turned off at about 18 s, it reads uncertain except for two single frames near 25 s, when the camera tilts and the window reflected in the glossy panel shifts. A watch state must hold for 0.3 s, so those frames add nothing. VNMNF's television goes off at 21 s, and its watching ends there.
- **An empty room contributes zero.** Watch time is recorded only for tracked people. The three clips without a television, where the detector mistakes furniture for one, have no watching either.
- **Facing away contributes zero.** People facing away from the screen are `not watching`.
- **Each person's total against labels:** see the limits below.

### Watching outside the labels (36.2 s)

Every remaining case is a person facing a television that is on, outside the labeled time:

| Clip | Seconds | What happens |
|---|---|---|
| MAUMO | 13.2 | The person laughs at the TV until 29.8 s (labeled in `laugh_tv_intervals`), but watching is labeled only until 19.2 s. |
| URWX9 | 5.2 | The script has both people watching; the label covers 14.5–22.8 s, and most of the extra time is before it. |
| VNMNF | 4.7 | Faces the TV while handling the remote after the labeled interval, until the TV goes off at 21 s. |
| 2DO31 | 4.6 | Keeps facing the TV after the labeled interval while standing up and putting the chips down. |
| BLLCM | 3.8 | Glances at the TV after the labeled interval while playing with a tablet. |
| SAK7K | 2.1 | Faces the TV while walking over to turn it off. By the Stage 5 definition, facing a TV that is on, this counts. |
| LGPWK, QN7Y2 | 2.6 | Brief looks while standing up to leave (LGPWK) and while opening the TV cabinet (QN7Y2). |

Telling a glance from watching needs more than one frame's head direction; a minimum look duration costs more true watching than it saves (see below).

### Labeled watching that is not counted

Share of the labeled watching time in each category (overlapping labels counted once), by the first reason it is not counted:

| Reason | Watching or partial (352 s) | Two people (254 s) |
|---|---|---|
| Counted | 32% | 29% |
| No TV in view: the camera does not see a television | 25% | 19% |
| Screen uncertain: dim and still, not yet compared, or covered by a person | 19% | 29% |
| Head direction unclear: back to the camera, or face joints not confident | 13% | 14% |
| Screen read as off | 6% | 0% |
| Nobody tracked | 4% | 5% |
| Facing away | 1% | 4% |

Stage 5 undercounts rather than overcounts: time it cannot read is `uncertain`, not watching. Where the camera cannot see the television, no screen reading can help; place the camera so the television is in view.

## Alternatives measured and rejected

Each was scored by replaying `frames.json.gz` through `TvWatchTracker.update()` and comparing watching inside and outside the labeled intervals.

- **Keep the TV on until 2 s of frames vote otherwise.** On an early prototype of the screen reading, this added true watching in watching scenes (141 → 148 s) but more false watching in two-person scenes (12.9 → 20.3 s) and negatives (3.8 → 5.5 s), because it carries `on` past the moment a TV is switched off.
- **A stricter facing angle** (MIN_FACE_COS 0.25 → 0.4–0.7). Each step removed less false watching than true: at 0.7, watching scenes lost 12.7 s inside the labels and only 4.3 s outside, and two-person scenes lost 11.0 s inside and nothing outside.
- **A minimum look of 1–3 s before counting.** Removing the brief looks that make up most remaining false watching also removed 29–67% of true watching in watching scenes (132 → 94 s at 1 s, 43 s at 3 s).
- **Treat an arm reaching toward the TV as operating it, not watching.** An arm reaching toward the screen appears in 16–36% of truly watching frames, because people point the remote while they watch, so it cannot separate operating the TV from watching it.

## What this check cannot show

Charades labels whether someone in a clip is watching television (`c132`), not who. Two-person clips are scored against the clip's watching time, so they test that both viewers' time stays within the labeled intervals, but not each person's own total. Checking per-person totals, and one person leaving while the other keeps watching, needs a household recording labeled per person, like the Stage 3 rehearsal.

## Other local videos

The pipeline also ran over the 228 other local videos (about 42 minutes: the `v1`–`v10` test videos, the live test recording, and the Mixkit, Panoptic, EPFL, UR Fall, UP-Fall, GMDCSA-24, and Stage 3 Charades clips). Thirty ran in full at 10 fps, with the earlier off rule; the current rule only turns some `off` readings into `uncertain`, which cannot create watch time where there was none. The other 198 were first scanned with the detector at 5 fps, and the 7 with any `tv` detection ran in full. Watching must hold for 0.3 s, longer than the 0.2 s between scanned frames, so a video with no detection in the scan cannot gain watch time.

Watch time was 0 s in all 227 readable videos (`videos/stage3-15/epfl/epfl_4p_c0.mp4` is truncated and cannot be opened). Nine had a `tv` detection:

- `v2.mp4`: a real television, off, while a person walks out of the room. It reads off or uncertain.
- Panoptic office and UP-Fall lab: computer monitors, read off or uncertain.
- `mixkit_29328.mp4`: a screen that is on for the first 1.7 s while the camera pans; nobody's head direction is readable.
- A sofa edge (`mixkit_8722.mp4`), and brief detections in two Charades and two GMDCSA-24 clips: uncertain or off.

## Files

| File | Contents |
|---|---|
| `labels.json` | Clip paths, SHA-256 checksums, Charades scene/category metadata, scripts, and `c132` watching-television intervals. |
| `frames.json.gz` | Per frame: time, TV box, screen features (brightness and change), and each tracked person's box and head-and-shoulder joints, exactly as `TvWatchTracker.update()` received them; per clip: the pipeline's `tv_report`, `track_segments`, and presence events. |
| `tv_check.py` | Runs the full-FPS YOLO26s + ByteTrack + YOLO11n-pose pipeline (`--run`) or replays `frames.json.gz` through `TvWatchTracker.update()` without models (`--check`). |
| `results.json` | Scored totals across all 45 clips and per-clip breakdowns. `all_replays_match` confirms that the replay reproduces the pipeline's own report for every clip. |

## Reproduce the numbers

Without models or video files:

```bash
python stage5_checks/tv_check.py --check
```

To rerun on the local Charades clips in `videos/stage5-charades/` and `videos/stage3-20/charades/` (gitignored):

```bash
.venv/bin/python stage5_checks/tv_check.py --run --workers 4
```
