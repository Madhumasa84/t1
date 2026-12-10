"""Stage 3 rehearsal of the final check on the live path: assignments across a leave, a return and a server restart,
then a correction, through camera_server.py with the real models.

    .venv/bin/python checks/stage03_profiles/live_rehearsal.py    about three minutes on CPU; rewrites live_rehearsal_results.json

The final check needs household clips from the installed camera. This rehearsal uses two public clips already on this
machine, to find faults in the live path first:

- pexels_4008311 (two women on a sofa; one gets up at 6.7 s, leaves at 7.5 s and returns at 9.8 s). Neither is ever
  counted as sitting, because the frame cuts through their laps (PLAN.md, Stage 2), so it rehearses segments only.
- vv1 (one man seated until 11.5 s, then standing), for a sitting total to restart and correct.

Each clip is sent to a server on port 8766 as the browser sends a webcam: shrunk to 640 pixels, one JPEG at a time,
always the frame the clip has reached by then. The server therefore sees elapsed time and its own processing rate.
The history file is temporary. About two seconds in, each person in view is assigned a profile in ID order. Partway
through the server is stopped with Ctrl-C and started again, the clip resumes where it stopped, and the people are
assigned again. At the end one assigned segment is moved to the other profile, to nobody, and back.

The first frame after each start is sent before the clip clock runs. The models can take more than 3 seconds over
it, longer than the gap that ends coverage, and its segments then end at once with no time in them. The timing
differs a little on every run, so there is no --check; the results file records one run.
"""

import json
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from uuid import uuid4

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "live_rehearsal_results.json"
PORT = 8766
BASE = f"http://localhost:{PORT}"
CLIPS = {  # name: (path, clip second of the restart)
    "pexels_4008311": ("videos/stage2-two-person/pexels_4008311.mp4", 14.0),
    "vv1": ("videos/stage2-two-person/vv1.mp4", 18.0),
}
ASSIGN_AFTER = 2.0
NAMES = ("First", "Second")


def start_server(history):
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "src/home_tower/camera_server.py"), "--port", str(PORT), "--history", str(history)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if "ready" not in server.stdout.readline():
        raise SystemExit(f"The preview server did not start on port {PORT}")
    return server


def stop(server):
    server.send_signal(signal.SIGINT)
    server.wait(30)


def call(path, body=None):
    request = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Origin": BASE})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def send_frame(session, jpeg):
    request = urllib.request.Request(BASE + "/frame", data=jpeg, headers={
        "Content-Type": "image/jpeg", "X-Camera-Session": session, "Origin": BASE})
    with urllib.request.urlopen(request) as response:
        response.read()
        return json.loads(response.headers["X-People"])


def segments():
    return {row["id"]: row for row in call("/household")["segments"]}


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


def rehearse(name, path, restart_at, history):
    frames, fps = jpeg_frames(ROOT / path)
    duration = len(frames) / fps
    at = lambda seconds: frames[min(int(seconds * fps), len(frames) - 1)]  # noqa: E731
    server, session = start_server(history), str(uuid4())
    send_frame(session, frames[0])
    profiles = {profile: call("/profiles", {"name": profile, "role": "parent"})["id"] for profile in NAMES}
    by_id = {number: profile for profile, number in profiles.items()}
    events, assigned, sent, shown = [], [], [], None
    assign_after, before = ASSIGN_AFTER, None
    clock = time.monotonic()
    while (now := time.monotonic() - clock) < duration:
        if before is None and now >= restart_at:
            before = segments()
            stop(server)
            server, session = start_server(history), str(uuid4())
            send_frame(session, at(now))
            clock = time.monotonic() - now  # the clip resumes where it stopped
            events.append([round(now, 2), "restart"])
            assign_after, shown = now + ASSIGN_AFTER, None
            continue
        people = send_frame(session, at(now))
        sent.append(now)
        view = [[person["id"], person["segment"], by_id.get(person["profile"])] for person in people]
        if view != shown:
            events.append([round(now, 2), view])
            shown = view
        if assign_after is not None and now >= assign_after and people and all(p["segment"] for p in people):
            for person, profile in zip(people, NAMES):
                call("/assign", {"segment": person["segment"], "profile": profiles[profile]})
                assigned.append({"seconds": round(now, 2), "profile": profile, "id": person["id"],
                                 "segment": person["segment"]})
            assign_after = None
    stop(server)  # a second restart, so every segment is closed and read back from the file
    server = start_server(history)
    final = segments()

    def totals():
        rows = segments().values()
        return {profile: round(sum(row["sitting_seconds"] for row in rows if row["profile"] == number), 3)
                for profile, number in profiles.items()}

    result_totals = totals()
    first = assigned[0]["segment"]
    moved = final[first]["sitting_seconds"]
    call("/assign", {"segment": first, "profile": profiles["Second"]})
    to_other = totals()
    call("/assign", {"segment": first, "profile": None})
    to_nobody, others = totals(), segments()
    call("/assign", {"segment": first, "profile": profiles["First"]})
    restored = segments() == final
    stop(server)

    gaps = sorted(later - earlier for earlier, later in zip(sent, sent[1:]))
    new_after_restart = [row for number, row in final.items() if number not in before]
    return {
        "clip_seconds": round(duration, 2), "frames_processed": len(sent),
        "processed_per_second": round(len(sent) / duration, 2),
        "seconds_between_frames": {"median": round(gaps[len(gaps) // 2], 3), "p95": round(gaps[int(len(gaps) * .95)], 3)},
        "in_view_changes": events, "assigned": assigned, "sitting_seconds_by_profile": result_totals,
        "restart": {
            "assignments_unchanged": all(final[number]["profile"] == row["profile"] for number, row in before.items()),
            "closed_segments_unchanged": all(final[number] == row for number, row in before.items() if row["ended_at_utc"]),
            "sitting_seconds_before": round(sum(row["sitting_seconds"] for row in before.values()), 3),
            "sitting_seconds_of_those_segments_after": round(sum(final[number]["sitting_seconds"] for number in before), 3),
            "new_segments": len(new_after_restart),
            "new_segments_assigned_only_by_this_script": sorted(
                row["id"] for row in new_after_restart if row["profile"]) == sorted(
                entry["segment"] for entry in assigned if entry["seconds"] > restart_at),
        },
        "correction": {
            "segment": first, "segment_sitting_seconds": moved, "to_second": to_other, "to_nobody": to_nobody,
            "other_segments_unchanged": all(others[number] == row for number, row in final.items() if number != first),
            "restored": restored,
        },
        "segments": [{"id": row["id"], "ended_by": row["ended_by"], "profile": by_id.get(row["profile"]),
                      "sitting_seconds": row["sitting_seconds"], "unclear_seconds": row["unclear_seconds"]}
                     for row in sorted(final.values(), key=lambda row: row["id"])],
    }


def main():
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        for name, (path, restart_at) in CLIPS.items():
            results[name] = rehearse(name, path, restart_at, Path(folder) / f"{name}.sqlite3")
            print(name, json.dumps({key: results[name][key] for key in (
                "processed_per_second", "seconds_between_frames", "sitting_seconds_by_profile", "restart", "correction")}))
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
