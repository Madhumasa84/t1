"""Processing speed and memory of the real pipeline with and without action learning, one configuration per process.

    .venv/bin/python checks/stage13_actions/speed.py VIDEO --actions none|features|stgcnpp --mode replay|live

replay runs compare_video's single-view pipeline over the whole video (decoding, both models, every stage, writing the
annotated video). live feeds the video's frames, as fast as they are processed, to the live server's CameraPreview,
which reads actions on its worker thread. With actions on, the library holds every action demonstration of GMDCSA24
development subjects 1-3, stored through the history file as the page would. Prints one JSON line.
Run one at a time: the models use every core.
"""

import argparse
import json
from pathlib import Path
import resource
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--actions", choices=("none", "features", "stgcnpp"), required=True)
    parser.add_argument("--mode", choices=("replay", "live"), required=True)
    parser.add_argument("--frames", type=int, default=300, help="frames to time in live mode")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        demonstrations = teach(folder / "history.sqlite3") if args.actions != "none" else 0
        result = replay(args.video, folder, args.actions) if args.mode == "replay" else \
            live(args.video, folder, args.actions, args.frames)
    print(json.dumps({"video": args.video.name, "mode": args.mode, "actions": args.actions,
                      "demonstrations": demonstrations, **result,
                      "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}))


if __name__ == "__main__":
    main()
