"""Processing speed and memory of the real pipeline with and without action learning, one configuration per process.

    .venv/bin/python checks/stage13_actions/speed.py VIDEO --actions none|features|stgcnpp --mode replay|live
    .venv/bin/python checks/stage13_actions/speed.py VIDEO --actions features|stgcnpp --mode paired

replay runs compare_video's single-view pipeline over the whole video (decoding, both models, every stage, writing the
annotated video). live feeds the video's frames, as fast as they are processed, to the live server's CameraPreview,
which reads actions on its worker thread. With actions on, the library holds every action demonstration of GMDCSA24
development subjects 1-3, stored through the history file as the page would. paired is live with action learning
turned on and off in alternating blocks of frames within one process, for a machine whose speed changes from one
minute to the next: separate runs then differ by more than action learning costs. Prints one JSON line.
Run one at a time: the models use every core.
"""

import argparse
import json
from pathlib import Path
import resource
import statistics
import sys
import tempfile
import time
import uuid

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset  # noqa: E402
from home_tower import action_store, actions, camera_server, compare_video as video, presence  # noqa: E402
from home_tower.household import Household  # noqa: E402


def teach(path):
    segments, _, _ = dataset.load(labels=dataset.ACTIONS)
    history = presence.PresenceHistory(path)
    store = action_store.ActionStore(Household(history))
    names = {}
    for segment in segments:
        if segment.subject in dataset.DEV_SUBJECTS:
            if segment.label not in names:
                names[segment.label] = store.create_action(segment.label.replace("_", " "))
            store.add_demonstration(names[segment.label], segment.window, None, None, "evaluation", approved=True)
    history.db.close()
    return sum(1 for segment in segments if segment.subject in dataset.DEV_SUBJECTS)


def replay(source, folder, choice):
    library = None
    if choice != "none":
        encoder, note = actions.load_encoder(choice)
        if note:
            sys.exit(note)
        library, _ = action_store.read_only_library(folder / "history.sqlite3", encoder)
    models = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
    started = time.perf_counter()
    video.compare(source, folder, models, pipeline=True, action_library=library)
    elapsed = time.perf_counter() - started
    report = json.loads((folder / f"{source.stem}_scores.json").read_text())
    found = report.get("actions", {})
    return {"frames": report["frames"], "seconds": round(elapsed, 1), "fps": round(report["frames"] / elapsed, 2),
            "action_readings": found.get("readings"), "action_intervals": len(found.get("intervals", []))}


def live(source, folder, choice, limit):
    history = presence.PresenceHistory(folder / "history.sqlite3")
    preview = camera_server.CameraPreview(video.POSE_GATE_MODEL, history, presence.DEFAULT_GRACE,
                                          action_encoder=choice if choice != "none" else "features")
    session = str(uuid.uuid4())
    if choice != "none":
        preview.set_actions_enabled(True)
    capture = cv2.VideoCapture(str(source))
    frames, started = 0, None
    while frames < limit:
        ok, frame = capture.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        frame = cv2.resize(frame, (640, max(2, 2 * round(height * 640 / width / 2))), interpolation=cv2.INTER_AREA)
        if started is None:
            preview.annotate(session, frame)  # the first frame starts the session; timing starts after it
            started = time.perf_counter()
            continue
        preview.annotate(session, frame)
        frames += 1
    elapsed = time.perf_counter() - started
    tracker = preview.action_tracker
    result = {"frames": frames, "seconds": round(elapsed, 1), "fps": round(frames / elapsed, 2),
              "action_readings": tracker.evaluations if tracker is not None else None}
    preview.disconnect()
    if preview.action_worker is not None:
        preview.action_worker.stop()
    history.db.close()
    return result


def paired(source, folder, choice, limit, block=60, settle=5):
    """Live, with action learning on in every other block of frames. The video plays over and over at its own speed,
    as a camera would show it: each frame sent is the one due by the clock, so people move at their real speed
    however slowly the frames are processed. The first settle frames of a block (a new tracker, an empty buffer) are
    not timed, and neither is turning action learning on or off."""
    capture = cv2.VideoCapture(str(source))
    video_fps, frames = capture.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        frame = cv2.resize(frame, (640, max(2, 2 * round(height * 640 / width / 2))), interpolation=cv2.INTER_AREA)
        frames.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
    history = presence.PresenceHistory(folder / "history.sqlite3")
    preview = camera_server.CameraPreview(video.POSE_GATE_MODEL, history, presence.DEFAULT_GRACE,
                                          action_encoder=choice)
    session = str(uuid.uuid4())
    preview.annotate(session, cv2.imdecode(frames[0], cv2.IMREAD_COLOR))  # the first frame starts the session
    seconds, readings, on, clock = {True: [], False: []}, 0, True, time.perf_counter()
    for index in range(limit):
        if index % block == 0:
            if preview.action_tracker is not None:
                readings += preview.action_tracker.evaluations
            on = not on
            preview.set_actions_enabled(on)
        frame = cv2.imdecode(frames[int((time.perf_counter() - clock) * video_fps) % len(frames)], cv2.IMREAD_COLOR)
        started = time.perf_counter()
        preview.annotate(session, frame)
        if index % block >= settle:
            seconds[on].append(time.perf_counter() - started)
    if preview.action_tracker is not None:
        readings += preview.action_tracker.evaluations
    preview.disconnect()
    if preview.action_worker is not None:
        preview.action_worker.stop()
    history.db.close()
    rate = {state: len(times) / sum(times) for state, times in seconds.items()}
    return {"frames_with_actions": len(seconds[True]), "frames_without": len(seconds[False]),
            "fps_with_actions": round(rate[True], 2), "fps_without": round(rate[False], 2),
            "fps_change": round(rate[True] / rate[False] - 1, 3),
            "median_frame_ms_with_actions": round(1000 * statistics.median(seconds[True]), 1),
            "median_frame_ms_without": round(1000 * statistics.median(seconds[False]), 1),
            "action_readings": readings,
            "action_readings_per_second": round(readings / max(1e-9, sum(seconds[True])), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--actions", choices=("none", "features", "stgcnpp"), required=True)
    parser.add_argument("--mode", choices=("replay", "live", "paired"), required=True)
    parser.add_argument("--frames", type=int, default=300, help="frames to send in live and paired mode")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        demonstrations = teach(folder / "history.sqlite3") if args.actions != "none" else 0
        if args.mode == "paired" and args.actions == "none":
            parser.error("--mode paired compares action learning with none: choose features or stgcnpp")
        result = {"replay": lambda: replay(args.video, folder, args.actions),
                  "live": lambda: live(args.video, folder, args.actions, args.frames),
                  "paired": lambda: paired(args.video, folder, args.actions, args.frames)}[args.mode]()
    print(json.dumps({"video": args.video.name, "mode": args.mode, "actions": args.actions,
                      "demonstrations": demonstrations, **result,
                      "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}))


if __name__ == "__main__":
    main()
