# Home Tower

Home Tower runs on a local CPU and uses a fixed camera to detect people, track them through a room and estimate how long they sit. The browser preview shows each track and lets you assign its sitting time to a household profile. The preview saves events and time intervals in SQLite. Camera footage stays out of the history database.

**Current status.** Room presence and the per-track sitting timer have been tested. Household assignments are in development. The open check is whether one person’s timer stops when they stand and walk past someone who stays seated. [Project plan](PLAN.md)

## Set up on Linux

Install FFmpeg with H.264 encoding support and [uv](https://docs.astral.sh/uv/). From the repository root, create the tested Python 3.10 environment.

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu ultralytics==8.4.216 scipy==1.15.3 lap==0.5.14 pytest
```

## Run the preview

Download the two pretrained models into `weights/` **beside** the checkout. YOLO26s detects people, ByteTrack tracks them, and YOLO11n-pose estimates joint positions.

```bash
mkdir -p ../weights
for model in yolo26s yolo11n-pose; do
  curl --fail --location --output "../weights/$model.pt" \
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/$model.pt"
done
```

Optionally, add OpenCV's face models to name household members from their faces (`src/home_tower/faces.py`). Without them, everyone is assigned by hand. With them, assign a person under People in view and press **Save face** (with their consent); new stretches of their time are then named when their face clearly matches. Only a code of each face is stored, in the local history, never a picture, and **Forget face** deletes it.

```bash
for model in face_detection_yunet/face_detection_yunet_2023mar face_recognition_sface/face_recognition_sface_2021dec; do
  curl --fail --location --output "../weights/$(basename $model).onnx" \
    "https://github.com/opencv/opencv_zoo/raw/main/models/$model.onnx"
done
```

Start the server, open `http://localhost:8765` in a browser on the same computer, and allow camera access.

```bash
python src/home_tower/camera_server.py
```

For sitting time, place the camera near seat height with hips, knees and feet in view. Add a profile in the preview, then use **People in view** to assign a track segment. A crossing or loss of tracking can start a new, unassigned segment. You can correct an assignment in the last 24 hours of history. The default history file is `room-presence.sqlite3`. [How sitting time and assignments work](docs/sitting-time.md)

To replay a recording, replace the example path with a video on your machine. The annotated MP4 and JSON report go into `pipeline_results/`.

```bash
python src/home_tower/compare_video.py --pipeline videos/example.mp4
```

## Contribute

Start in `src/home_tower/` for the application and `tests/` for its regression tests. After setting up Python, you can run the tests and rescore the saved evaluation data without downloading videos or connecting a camera.

```bash
python -m pytest -q
python stage2_checks/score.py --check
python stage3_checks/attribution_check.py --check
python stage6_checks/bed_check.py --check
python stage7_checks/meal_check.py --check
python stage8_checks/pet_check.py --check
python stage9_checks/feeding_check.py --check
python stage10_checks/pet_sleep_check.py --check
python stage11_checks/review_check.py --check
python stage12_checks/summary_check.py videos/stage5-charades/charades_0TKKR.mp4  # needs models
```

Make your change on a branch. In your pull request, describe what changed, which checks you ran and any remaining limits. For a tracking or posture change, include the clip or dataset name, the expected result and the observed timing or attribution error. Keep raw household recordings, model weights, generated videos and local history out of Git.

| Where | What you’ll find |
| --- | --- |
| [Project plan](PLAN.md) | Completed work, the current two-person check and later stages |
| [Evaluation history](docs/evaluation-history.md) | Original measurements, clip sources, experiments and decisions |
| [Stage 2 checks](stage2_checks/README.md) | Sitting-time labels, scoring methods and reproduction instructions |
| [Stage 3 checks](stage3_checks/) | Attribution labels and scorer, plus a live rehearsal that requires local clips |
| [Stage 5 checks](stage5_checks/README.md) | TV watch-time labels from Charades, how the screen is read, results and reproduction instructions |
| [Stage 6 checks](stage6_checks/README.md) | How the bed is read, bed-reading results on GMDCSA24, limits and reproduction instructions |
| [Stage 7 checks](stage7_checks/README.md) | How a meal is read, table and gesture results on 10 Charades clips, limits and reproduction instructions |
| [Stage 8 checks](stage8_checks/README.md) | How a pet is read, pet activity results on 10 Mixkit clips and 13 held-out ones, limits and reproduction instructions |
| [Stage 9 checks](stage9_checks/README.md) | How a feeding visit is read, results on 5 bowl clips and 5 held-out ones, limits and reproduction instructions |
| [Stage 10 checks](stage10_checks/README.md) | How pet sleep is read, readings of sleeping and resting pets on 10 clips, limits and reproduction instructions |
| [Stage 11 checks](stage11_checks/README.md) | How unexplained activity is read, false alerts on 10 clips with lights and camera movement, items raised on 9 clips with nobody there, limits and reproduction instructions |
| [Stage 12 checks](stage12_checks/README.md) | How a day is summed up, reconciliation with the underlying events, limits and reproduction instructions |
| [Tools](tools/) | Photo detection and COCO evaluation scripts |
