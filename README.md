# Home Tower

Home Tower uses a fixed camera to report whether anyone is visible in a room. It runs on the CPU, shows an annotated webcam preview in the browser, and records changes in room presence in SQLite. Saved videos can also be replayed through the same detector. Sitting-time measurement and household profiles are under evaluation.

## Set up

From the checkout on Linux, install FFmpeg with H.264 encoding support and set up the tested Python 3.10 environment with [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu ultralytics==8.4.216 scipy==1.15.3 lap==0.5.14 pytest
mkdir -p ../weights
for model in yolo26s yolo11n-pose; do
  curl --fail --location --output "../weights/$model.pt" \
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/$model.pt"
done
```

## Run

Start the local preview, open `http://localhost:8765` in your browser, and allow camera access. Room history is saved in `room-presence.sqlite3` at the checkout root.

```bash
python src/home_tower/camera_server.py
```

To process a recording, supply its path. The annotated MP4 and JSON report are written to `pipeline_results/`.

```bash
python src/home_tower/compare_video.py --pipeline videos/example.mp4
```

## Read sitting time

Sitting time is still under evaluation. It turns the posture label shown on each tracked person into time intervals. Errors in those labels pass straight into the totals.

A seated person counts only when the camera shows their lower legs. With the ankles hidden behind a table, under a blanket or out of frame, the label is `unclear`. Place the camera to show a seated person hips to feet, from about seated height. A camera looking steeply down from the ceiling can still mistake someone lying along a sofa for sitting. See Stage 2 in [PLAN.md](PLAN.md).

How intervals are counted:

- Time counts as sitting only while a track's displayed label is `sitting`. Each interval starts at the first frame with that label and ends at the first frame where the label changes or the track is missing.
- Time labeled `unclear` is reported separately and never counts as sitting. This includes the 0.3-second hold after any posture change.
- A gap of more than 3 seconds between frames ends every interval at the last frame before the gap. The gap itself adds no time.
- A track ID belongs to the tracker, not to a person. One person can receive a new ID after an occlusion, and two people tracked as one box share one ID. Don't add up totals across IDs to get a total for a person.

**Saved videos.** In `pipeline_results/NAME_scores.json`, `sitting_time_by_track_id` lists each track ID with `sitting_seconds`, `unclear_seconds`, and its `intervals`. Each interval has a `posture`, a `start_seconds`, and an `end_seconds`, measured from the recording's timestamps. Each total is the sum of that track's intervals. The last frame of the recording lasts one frame period. Track IDs match the `tracking` section of the same report, and the annotated video shows each track's running total as `sat M:SS`.

**Browser preview.** Each person's label shows the sitting total for that track, for example `ID 1 - sitting | sat 2:05`. The total includes an interval still in progress and uses elapsed time. Stopping the camera, starting a new browser session, or going more than 3 seconds without a processed frame ends coverage. Open intervals close at the last processed frame, and later frames start a new tracker run, so IDs and totals start again from zero. When the preview reuses an ID number for a new track, that track's total also starts at zero.

Each closed interval is saved in the `posture_intervals` table of `room-presence.sqlite3`, next to the room presence history. Track IDs are unique only within one `tracker_run`. This command prints the totals for each track:

```bash
python -c "import sqlite3; [print(*row) for row in sqlite3.connect('room-presence.sqlite3').execute(
  'SELECT tracker_run, track_id, posture, ROUND(SUM(seconds), 1), MIN(started_at_utc) FROM posture_intervals '
  'GROUP BY tracker_run, track_id, posture ORDER BY 5')]"
```

## Assign people

Household profiles are under evaluation. Add a profile for each person, with a name and a role (parent, grandparent or child), at the bottom of the preview page. Anyone using this laptop can add profiles and assign people, because the page is reachable only from here.

While the camera runs, **People in view** lists each ID with a picker. Choosing a profile assigns that person's time from the start of their current *segment*. A segment ends, and with it the assignment, in any of these cases:

- the ID is out of view for more than half a second, or for more than a tenth of a second if it vanishes right beside someone;
- its box and another person's box overlap by half or more of the area they cover together, because the tracker can then mix them up;
- someone appears right beside it, or disappears beside it for more than a tenth of a second, because a person hidden behind another can come back under the wrong ID. A shorter dropout is a detection flicker and ends nothing. At the preview's usual 4 to 5 processed frames per second, any missed frame is longer than that;
- its box holds a second body: the pose model finds another skeleton that no box of its own shows, lying inside the box and at least a third as tall as it. This happens when one box covers two people, or when someone the detector misses stands in front of or behind a person. A skeleton smaller than that (often found on an object) or a second outline of the same body does not count;
- the camera stops, a new browser session starts, or the server restarts.

The person then continues in a new, unassigned segment. An ID shown as too close to someone else can't be assigned until they move apart. People who stay put beside each other, such as a family on a sofa or a carer standing behind a chair, usually keep their segments.

**Sitting time in the last 24 hours** shows each profile's total and the segments behind it. Changing a segment's picker corrects it, and choosing Unassigned removes it from everyone's total. **Needs review** lists sitting time nobody was assigned to. No footage is kept, so assign it only if you know who it was. Time that falls outside an assigned segment, including moments when people overlap, counts toward nobody.

Segments are saved in the `track_segments` table of `room-presence.sqlite3`, and profiles in `profiles`. A person's sitting time is where their assigned segments overlap the `posture_intervals` of the same `tracker_run` and `track_id`. Saved-video reports list the same segments under `track_segments`, in seconds from the recording.

## Verify

```bash
python -m pytest -q
python stage2_checks/score.py --check
python stage3_checks/attribution_check.py --check
```

## Repository layout

- `src/home_tower/` contains the camera server, browser page, video pipeline, and posture and presence rules.
- `tests/` contains the automated regression tests.
- `tools/` contains the photo detection and COCO evaluation scripts.
- `stage2_checks/` contains the labeled evaluation data and scoring scripts. [Evaluation guide](stage2_checks/README.md)
- `stage3_checks/` contains the attribution check: labels for the development clips, saved frames and `attribution_check.py`.
- `PLAN.md` tracks accepted stages and open work. [Project plan](PLAN.md)
