"""Teach actions through the live server with the real models, then recognize them in other people's recordings.

    .venv/bin/python checks/stage13_actions/live_teach.py     about ten minutes on CPU; rewrites live_teach_results.json

What the household would do in the page, done over the same HTTP API: a server with a temporary history file is
started on port 8767 and action learning is turned on. GMDCSA24 clips are sent to it as the browser sends a webcam:
shrunk to 640 pixels, one JPEG at a time, always the frame the clip has reached by then, so the server sees real
time and its own processing rate. For each teaching clip, Record is pressed for the person in view when the clip
reaches 0.3 s before OmniFall's labelled start of the action, and Stop 0.3 s after its end; the recording is then
taught under the action's name, as an unassigned person's with the approval the page asks for. A warning that the
recording looks like another action is answered "teach it anyway", as someone sure of their label would.

Teaching uses five sit-downs and five stand-ups of development subjects 1 to 3 that last at least a second and start
at least a second into their clip, chosen two ways, each with its own server and history: the first five in clip
order ("clip_order", which draws them mostly from subject 1), and taking each subject in turn ("each_subject_in_turn",
as the page advises: by different people). The second was added after the first had been run and seen.

Recognition is then read on every clip of held-out subject 4 that has a labelled sit-down or stand-up, and on three of
its clips with neither (only walking, falling or other movement), from the intervals the server stored. A labelled
action counts as found when a recognized interval of that action overlaps it within half a second; a recognized
interval counts as wrong when it overlaps no labelled segment of its action.

The timing differs a little on every run, so there is no --check; the results file records one run.
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import shutil
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from uuid import uuid4

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset  # noqa: E402

ROOT = HERE.parents[1]
RESULTS = HERE / "live_teach_results.json"
PORT = 8767
BASE = f"http://localhost:{PORT}"
TAUGHT = ("sit_down", "stand_up")
SHOTS = 5
MARGIN = .3
NEITHER_CLIPS = 3


def call(path, body=None):
    request = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Origin": BASE})
    try:
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        return {"error": error.code, "message": error.read().decode(errors="replace")[:200]}


def send_frame(session, jpeg):
    request = urllib.request.Request(BASE + "/frame", data=jpeg, headers={
        "Content-Type": "image/jpeg", "X-Camera-Session": session, "Origin": BASE})
    with urllib.request.urlopen(request) as response:
        response.read()
        return json.loads(response.headers["X-People"])


def video_path(clip):
    subject, kind, number = clip.split("/")
    return ROOT / "videos" / "stage2-public" / "gmdcsa24" / subject.replace("_", " ") / kind / f"{number}.mp4"


def jpeg_frames(path):
    capture = cv2.VideoCapture(str(path))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, image = capture.read()
        if not ok:
            return frames, fps
        scale = 640 / max(image.shape[:2])
        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
        frames.append(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())


def play(clip, marks=()):
    """Send the clip in real time as a new camera session. marks are (clip second, action) pairs, action a callable
    given the people in view; returns the UTC time the clip started and the processing rate."""
    frames, fps = jpeg_frames(video_path(clip))
    duration = len(frames) / fps
    session = str(uuid4())
    send_frame(session, frames[0])  # the first frame starts coverage before the clip clock runs
    pending = sorted(marks, key=lambda mark: mark[0])
    started_utc = datetime.now(timezone.utc)
    clock, sent, people = time.monotonic(), 0, []
    while (now := time.monotonic() - clock) < duration:
        while pending and now >= pending[0][0]:
            pending.pop(0)[1](people)
        people = send_frame(session, frames[min(int(now * fps), len(frames) - 1)])
        sent += 1
    for _, action in pending:  # a mark after the last frame still runs
        action(people)
    return started_utc, sent / duration


def choose(segments, label, mixed):
    usable = [s for s in sorted(segments, key=lambda s: (s.clip, s.start))
              if s.subject in dataset.DEV_SUBJECTS and s.label == label and s.end - s.start >= 1.0
              and s.start >= 1.0]  # the person is tracked by the time Record is pressed
    if not mixed:
        return usable[:SHOTS]
    queues = [[s for s in usable if s.subject == subject] for subject in dataset.DEV_SUBJECTS]
    chosen = []
    while len(chosen) < SHOTS and any(queues):
        for queue in queues:
            if queue and len(chosen) < SHOTS:
                chosen.append(queue.pop(0))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS, help="where to write the results")
    parser.add_argument("--keep-history", type=Path, metavar="FOLDER",
                        help="copy each run's history file here (outside Git: it holds derived pose sequences), so "
                             "the demonstrations the server stored can be read again offline")
    args = parser.parse_args()
    segments, _, _ = dataset.load(labels=dataset.ACTIONS + dataset.STATIC + dataset.OTHER)
    args.results.write_text(json.dumps({mode: rehearse(segments, mode == "each_subject_in_turn", args.keep_history
                                                       and args.keep_history / f"live_history_{mode}.sqlite3")
                                        for mode in ("clip_order", "each_subject_in_turn")}, indent=1) + "\n")
    print(args.results.read_text())


def rehearse(segments, mixed, keep=None):
    teach = [segment for label in TAUGHT for segment in choose(segments, label, mixed)]
    test_clips = sorted({s.clip for s in segments if s.subject in dataset.TEST_SUBJECTS and s.label in TAUGHT})
    neither = sorted({s.clip for s in segments if s.subject in dataset.TEST_SUBJECTS} - set(test_clips))[:NEITHER_CLIPS]
    by_clip = {}
    for segment in segments:
        by_clip.setdefault(segment.clip, []).append(segment)

    results = {"taught": [], "test": {}}
    with tempfile.TemporaryDirectory() as folder:
        server = subprocess.Popen(
            [sys.executable, str(ROOT / "src/home_tower/camera_server.py"), "--port", str(PORT), "--history",
             str(Path(folder) / "history.sqlite3"), "--action-encoder", "stgcnpp"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try:
            if "ready" not in server.stdout.readline():
                raise SystemExit(f"The preview server did not start on port {PORT}")
            results["settings"] = call("/actions/settings", {"enabled": True})
            results["encoder"] = call("/actions")["encoder"]
            for segment in teach:
                outcome = {"label": segment.label, "subject": segment.subject,
                           "seconds": round(segment.end - segment.start, 2)}

                def record(people, outcome=outcome):
                    if len(people) != 1 or people[0]["segment"] is None:
                        outcome["record"] = f"{len(people)} people in view"
                        return
                    outcome["record"] = call("/actions/record", {"segment": people[0]["segment"]})

                def stop(people, outcome=outcome, segment=segment):
                    if not isinstance(outcome.get("record"), dict) or "error" in outcome["record"]:
                        return
                    summary = call("/actions/record/stop", {})
                    outcome["stop"] = summary
                    if "error" in summary or summary.get("problems"):
                        call("/actions/teach/discard", {})
                        return
                    name = segment.label.replace("_", " ")
                    taught = call("/actions/teach", {"name": name, "approved": True})
                    if "warning" in taught:
                        outcome["warning"] = taught["warning"]
                        taught = call("/actions/teach", {"name": name, "approved": True, "despite_warning": True})
                    outcome["taught"] = "demonstration" in taught

                _, rate = play(segment.clip, [(max(0.0, segment.start - MARGIN), record), (segment.end + MARGIN, stop)])
                outcome["frames_per_second"] = round(rate, 2)
                results["taught"].append(outcome)
                print(json.dumps(outcome), flush=True)
            known = {entry["name"]: len(entry["demonstrations"]) for entry in call("/actions")["actions"]}
            results["demonstrations_by_action"] = known
            starts, rates = {}, []
            for clip in test_clips + neither:
                starts[clip], rate = play(clip)
                rates.append(rate)
            send_frame(str(uuid4()), jpeg_frames(video_path(neither[0]))[0][0])  # a new session ends the last one
            time.sleep(1.0)
            since = (min(starts.values()) - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
            intervals = [entry for entry in call("/actions")["intervals"] if entry["ended_at_utc"] > since]
        finally:
            server.send_signal(signal.SIGINT)
            server.wait(30)
        if keep:
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(Path(folder) / "history.sqlite3", keep)

    def clip_seconds(entry, clip):
        start = datetime.fromisoformat(entry["started_at_utc"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(entry["ended_at_utc"].replace("Z", "+00:00"))
        return (start - starts[clip]).total_seconds(), (end - starts[clip]).total_seconds()

    found = {label: [0, 0] for label in TAUGHT}
    recognized = wrong = unknown_intervals = 0
    for clip in test_clips + neither:
        following = sorted(starts.values())
        upper = next((t for t in following if t > starts[clip]), datetime.max.replace(tzinfo=timezone.utc))
        mine = [entry for entry in intervals if starts[clip] <= datetime.fromisoformat(
            entry["started_at_utc"].replace("Z", "+00:00")) < upper]
        spans = [(entry, *clip_seconds(entry, clip)) for entry in mine]
        unknown_intervals += sum(entry["state"] == "unknown" for entry in mine)
        for segment in by_clip[clip]:
            if segment.label in TAUGHT:
                found[segment.label][1] += 1
                found[segment.label][0] += any(
                    entry["state"] == "recognized" and entry["name"] == segment.label.replace("_", " ")
                    and start < segment.end + .5 and end > segment.start - .5 for entry, start, end in spans)
        for entry, start, end in spans:
            if entry["state"] != "recognized":
                continue
            recognized += 1
            wrong += not any(s.label.replace("_", " ") == entry["name"] and s.start - .5 < end and s.end + .5 > start
                             for s in by_clip[clip])

    taught = results["taught"]
    summary = {
        "encoder": results["encoder"],
        "teaching_recordings": len(taught),
        "taught": sum(bool(item.get("taught")) for item in taught),
        "refused_as_unusable": sum(bool(isinstance(item.get("stop"), dict) and item["stop"].get("problems"))
                                   for item in taught),
        "not_recorded": sum(not isinstance(item.get("record"), dict) or "error" in item["record"] for item in taught),
        "warned_looks_like_another_action": sum("warning" in item for item in taught),
        "demonstrations_by_action": results["demonstrations_by_action"],
        "taught_from_subjects": sorted({item["subject"] for item in taught if item.get("taught")}),
        "teaching_frames_per_second": round(float(np.median([item["frames_per_second"] for item in taught])), 2),
        "held_out_clips": len(test_clips), "held_out_clips_with_neither_action": len(neither),
        "test_frames_per_second": round(float(np.median(rates)), 2),
        "labelled_actions_found": {label.replace("_", " "): f"{hit} of {total}"
                                   for label, (hit, total) in found.items()},
        "recognized_intervals": recognized, "recognized_intervals_wrong": wrong,
        "unfamiliar_movement_intervals": unknown_intervals,
        "problems_of_refused_recordings": sorted({problem for item in taught if isinstance(item.get("stop"), dict)
                                                  for problem in item["stop"].get("problems", [])}),
    }
    if keep:
        summary["history_kept"] = str(keep)
        summary["test_clips"] = test_clips + neither
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    main()
