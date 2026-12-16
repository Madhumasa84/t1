# Home Tower

Home Tower turns one fixed home camera into a private record of daily routines: who is in the room, how long each person sits, watches TV, sleeps and eats, what the household's pets are doing, and anything moving that nothing explains. It runs entirely on a local CPU. Frames are analysed in memory and never stored; only events and time intervals go into a local SQLite file.

**Status.** Every stage below is built and covered by tests and replayable checks on public, labelled video. None has yet been measured against recordings from the household itself; see [the project plan](PLAN.md) for what each stage still needs before it is accepted.

## What it measures

| Stage | Feature | How it is read | Check |
|---|---|---|---|
| 1 | Room presence | Occupied, empty or camera unavailable, from tracked people | — |
| 2 | Sitting time | Per-person posture from pose joints, held against flicker | [stage02_sitting](checks/stage02_sitting/README.md) |
| 3 | Household profiles | Track segments assigned to people by hand, or by a saved face code | [stage03_profiles](checks/stage03_profiles/) |
| 4 | Arrivals | A track entering through a configured doorway | — |
| 5 | TV watch time | Screen on (read against the room) and head facing it | [stage05_tv](checks/stage05_tv/README.md) |
| 6 | Sleep and wake | Movement in a configured bed area, scored in 30-second epochs | [stage06_sleep](checks/stage06_sleep/README.md) |
| 7 | Meals | Time at a configured table and hand-to-mouth gestures | [stage07_meals](checks/stage07_meals/README.md) |
| 8 | Pet activity | Cats and dogs read as moving, resting, still or carried | [stage08_pets](checks/stage08_pets/README.md) |
| 9 | Pet feeding | Visits to a configured bowl area | [stage09_feeding](checks/stage09_feeding/README.md) |
| 10 | Pet sleep | Still time scored in epochs, as for people | [stage10_pet_sleep](checks/stage10_pet_sleep/README.md) |
| 11 | Review items | Sustained movement that no person, pet or TV explains | [stage11_review](checks/stage11_review/README.md) |
| 12 | Daily summary | Every total for one day, reconciled with its events | [stage12_summary](checks/stage12_summary/README.md) |
| 13 | Action learning (optional, off by default) | Movements taught from a few demonstrations, recognized from pose sequences, with per-person movement characteristics | [stage13_actions](checks/stage13_actions/README.md) |

Each check's README describes how the feature is read, what was measured, what was tried and rejected, and the known limits.

## Architecture

### Overview

```mermaid
flowchart LR
    cam[Browser camera] -- JPEG frames --> server
    vid[Saved video] --> replay

    subgraph pipeline [Shared per-frame pipeline]
        direction TB
        detect[YOLO26s detection] --> track[ByteTrack people tracker]
        detect --> pets[Pet tracker and activity]
        track --> pose[YOLO11n-pose joints]
        pose --> posture[Posture]
        track --> features[Feature trackers]
        posture --> features
        pets --> features
    end

    server[camera_server.py] --> pipeline
    replay[compare_video.py] --> pipeline
    features --> db[(SQLite history)]
    db --> household[Household and summary]
    household --> page[Browser page]
    server -- transparent overlay PNG --> page
    replay --> report[Annotated MP4 and JSON report]
```

There are two entry points, and they run the same pipeline code:

- **Live preview** (`camera_server.py`). The browser page captures the webcam, sends each frame to the local server as a JPEG of at most 640 pixels, and draws the returned transparent overlay over its own video. The server is bound to `127.0.0.1` and rejects requests from other origins.
- **Saved-video replay** (`compare_video.py`). Runs a recording through the same steps and writes an annotated MP4 and a JSON report, which is how the checks measure each stage.

### Per-frame pipeline

For every frame, in order:

1. **Detect** people, cats, dogs, furniture and screens with YOLO26s. People shown on the TV screen are dropped.
2. **Track** people with ByteTrack, and split each track into **segments**: stretches that belong to one person, ended where two people crowd each other or the track is lost. A segment is the unit a household member is assigned to.
3. **Track pets** with their own ByteTrack instance, so pets never affect people's tracks or room presence. Each pet's activity comes from how far its box travels and how fast the picture inside it moves (dense optical flow, with the camera's own motion removed).
4. **Estimate pose** with YOLO11n-pose, only when people are present, and turn joints into a held posture: sitting, standing, lying down or unclear.
5. **Update the feature trackers**, each a small state machine fed with that frame's boxes, joints and postures: doorway arrivals, TV watching, bed epochs, table epochs, bowl visits and unexplained movement. When action learning is on, each segment's joints also go into its motion buffer, read against the taught actions every half second (live, on a background thread).
6. **Persist** state changes and closed intervals to SQLite, and name waiting segments whose face clearly matches a saved profile.

Configured areas (doorway, TV, bed, table, bowl) are normalized `[x1, y1, x2, y2]` boxes, set by drawing in the page or passed as flags on replay.

### Modules

All application code is in `src/home_tower/`.

| Module | Responsibility |
|---|---|
| `camera_server.py` | Local HTTP server: receives frames, runs the pipeline, serves the page and its JSON endpoints |
| `camera.html` | The single-page preview: camera capture, overlay, area drawing, assignments and the day summary |
| `compare_video.py` | Model loading, detection, tracking and drawing helpers, and the saved-video replay |
| `presence.py` | Room presence states and the SQLite history connection |
| `posture.py` | Posture from pose joints, posture hold, and per-track state intervals |
| `household.py` | Track segments, profiles, assignments, and every household table in SQLite |
| `faces.py` | Optional face detection and matching (OpenCV YuNet and SFace) |
| `arrivals.py` | Doorway arrivals |
| `tv.py` | Screen reading and viewing direction, giving watching, not watching or uncertain |
| `sleep.py` | Bed-area movement epochs and sleep and wake scoring |
| `meals.py` | Table-area epochs, hand-to-mouth gestures and meal scoring |
| `pets.py` | Pet tracking, activity readings and pet sleep |
| `feeding.py` | Bowl visits |
| `review.py` | Unexplained movement and review items |
| `summary.py` | One day's totals, from the stored intervals and events |
| `motion.py` | Motion buffers per segment, resampling across gaps, body-relative movement features and style statistics |
| `actions.py` | Action library, prototype matching (features, DTW), readings, action intervals, the tracker and its worker |
| `action_store.py` | Action tables (by numbered migration): actions, demonstrations, prototypes, intervals, review, style |
| `stgcn.py` | Optional ST-GCN++ encoder (pure PyTorch port of MMAction2's), checkpoint checks and preprocessing |
| `projection.py` | Optional action and style projection heads, trained offline for the evaluation |

### Design principles

- **Uncertain is a reading, not a guess.** When the camera can't establish something (the screen state, a face's direction, posture), the time is recorded as uncertain, never counted as the likelier answer.
- **Scoring happens after the fact.** Trackers store raw intervals and epochs; sleep, meals and the daily summary are computed from them when asked, so a corrected assignment changes every total that depends on it.
- **Time out of view counts as nothing.** Lost coverage ends intervals and is reported as a gap.
- **Privacy by construction.** No frame or picture is written to disk. A saved face is a 128-number code, deleted with **Forget face**. Taught actions keep derived joint positions (fractions of the frame), never pixels; they are still personal and can be deleted (see [action learning](docs/action-learning.md)).

### Data

The history file (`room-presence.sqlite3` by default) holds presence events, posture and TV intervals, track segments and assignments, arrivals, sleep and meal epochs, pet segments and intervals, feeding visits, review items, profiles, face codes and settings, and, once action learning is used, the action tables. It is local to the machine and excluded from Git.

## Repository layout

```text
src/home_tower/   application code (see Modules above)
tests/            pytest regression tests; no models, camera or videos needed
checks/           one folder per stage: labels, saved per-frame readings, scoring script, results and findings
docs/             sitting-time guide and the full evaluation history
training/         standalone ST-GCN++ fine-tuning pipeline for Kaggle; nothing in src/ imports it, nothing has been trained with it
tools/            early detector evaluations on photos and COCO
PLAN.md           stage plan, acceptance criteria and status
requirements.txt  pinned Python dependencies
```

Videos, model weights, generated outputs and the history database stay outside Git.

## Setup

Requires Linux, Python 3.10, FFmpeg with H.264 encoding, and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu -r requirements.txt
```

Download the models into `weights/` **beside** the checkout (not inside it):

```bash
mkdir -p ../weights
for model in yolo26s yolo11n-pose; do
  curl --fail --location --output "../weights/$model.pt" \
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/$model.pt"
done
```

Face naming is optional. Without these two files everyone is assigned by hand:

```bash
for model in face_detection_yunet/face_detection_yunet_2023mar face_recognition_sface/face_recognition_sface_2021dec; do
  curl --fail --location --output "../weights/$(basename $model).onnx" \
    "https://github.com/opencv/opencv_zoo/raw/main/models/$model.onnx"
done
```

Action learning compares movement with **ST-GCN++** embeddings when its checkpoint is present, and with simpler motion features otherwise (which reject unfamiliar movement poorly; see [the results](checks/stage13_actions/README.md)). The checkpoint is MMAction2's 2D NTU60 joint model, 5.9 MB:

```bash
mkdir -p ../weights/stgcnpp
curl --fail --location --output ../weights/stgcnpp/stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221228-86e1e77a.pth \
  "https://download.openmmlab.com/mmaction/v1.0/skeleton/stgcnpp/stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221228-86e1e77a.pth"
```

Only that file is loaded: its SHA-256 is checked, and a checkpoint for another skeleton (such as the 25-joint 3D NTU models) is refused.

## Usage

### Live preview

```bash
python src/home_tower/camera_server.py
```

Open `http://localhost:8765` on the same computer and allow camera access. Then:

1. Add household members and pets.
2. Draw the areas you want measured: doorway, TV (optional; detected automatically otherwise), bed, table and bowl.
3. Assign each new segment under **People in view**, or press **Save face** for a member, with their consent, to have their later segments named automatically.

Assignments from the last 24 hours can be corrected. Place the camera so it is fixed and sees the TV, and near seat height with hips, knees and feet in view for sitting time. [How sitting time and assignments work](docs/sitting-time.md)

Run `python src/home_tower/camera_server.py --help` for the port, detector, history file, area and action encoder flags.

**Action learning** is off until turned on in the page's **Action learning** card. Press **Record action** beside a person in view, perform the movement, press **Stop**, name it and press **Teach**; five to ten demonstrations work best. The card shows each recording's quality (frames seen, the camera's rate, how much of the body was visible, where the movement was found) before it teaches anything, and what is taught is cut to that movement. Recognized actions appear on the overlay and in the card, where they can be confirmed, corrected or deleted, together with unfamiliar movement to teach from or dismiss. A member's movement characteristics (how fast, how upright, compared with everyone else) appear only once turned on for that member. [How action learning works](docs/action-learning.md)

### Replay a recording

```bash
python src/home_tower/compare_video.py --pipeline path/to/video.mp4
```

The annotated MP4 and JSON report are written to `pipeline_results/`. The same area flags as the server apply, for example `--bed 0.1,0.4,0.6,0.9`. Add `--actions room-presence.sqlite3` to recognize the actions taught in a history file (opened read-only) and report them under `actions`.

## Verification

Run the tests, which need no models, camera or videos:

```bash
python -m pytest -q
```

Stages 2 to 11 each store the per-frame readings the real pipeline produced on labelled public clips (`frames.json.gz`). `--check` replays them through the current scoring code and fails if the result differs from the saved `results.json`; `--run` reprocesses the videos with the models, which needs the clips and takes minutes to an hour. Stages 8, 9 and 11 also have held-out clips (`--holdout` or `--unattended`), labelled before they were read, to test settings on footage that had no part in choosing them.

```bash
python checks/stage02_sitting/score.py --check
python checks/stage03_profiles/attribution_check.py --check
python checks/stage05_tv/tv_check.py --check
python checks/stage06_sleep/bed_check.py --check
python checks/stage07_meals/meal_check.py --check
python checks/stage08_pets/pet_check.py --check            # add --holdout for the held-out clips
python checks/stage09_feeding/feeding_check.py --check     # add --holdout
python checks/stage10_pet_sleep/pet_sleep_check.py --check
python checks/stage11_review/review_check.py --check       # add --unattended
python checks/stage12_summary/summary_check.py videos/stage5-charades/charades_0TKKR.mp4   # needs models
python checks/stage13_actions/action_eval.py --check       # needs the cached poses, labels and ST-GCN++ checkpoint
```

## Known limits

- **Nothing has been measured in a real household yet.** All results come from public clips, many of them short or filmed by hand.
- **Sleep for people has not been tested on a night**, and a standard webcam can't see in the dark.
- **Meals can't tell eating from drinking or touching the face.**
- **A pet lying awake without moving reads the same as one asleep.**
- **Lights that keep flashing raise a review item.**
- **The live preview runs at about 3 to 5 frames a second on CPU**, so boxes trail fast movement slightly.
- **Action learning has only been measured on public clips of fourteen people filmed for fall detection**, and recognizes actions from the skeleton alone: it can't tell drinking from eating, or which object is picked up. In a stream it finds about half of the actions of people it has not seen, and it accepts a third of their unfamiliar movement as a taught action ([results](checks/stage13_actions/README.md)): a recognized action is a suggestion to confirm.

Each check's README has the measured numbers behind these.

## Contributing

Work on a branch. In a pull request, describe what changed, which tests and checks you ran, and any remaining limits; for a tracking or posture change, name the clip and give the expected and observed result. Label expected events before running a model on a clip, and keep held-out clips out of any tuning. Keep household recordings, model weights, generated videos and the history database out of Git.

| Document | Contents |
|---|---|
| [PLAN.md](PLAN.md) | Stages, acceptance criteria and current status |
| [docs/sitting-time.md](docs/sitting-time.md) | How sitting time and assignments work |
| [docs/evaluation-history.md](docs/evaluation-history.md) | Original measurements, clip sources, experiments and decisions |
