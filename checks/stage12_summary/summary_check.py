"""Stage 12 check: feed a recording through the real preview server and reconcile the day summary with its events.

    python checks/stage12_summary/summary_check.py videos/stage5-charades/charades_0TKKR.mp4

Starts the preview server (needs models) on a new, temporary history, sends the clip's frames as the browser would at
5 frames a second, assigns the longest stretch to a new profile, then checks that each member's sitting, unclear, TV
and uncertain TV seconds in /summary equal the sums over that member's segments in /household, and that observed,
missed and still-to-come time add up to the whole day. Exits 1 on any difference. The totals depend on the clock and
the processing speed, so there are no saved results to compare with.
"""

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
FIELDS = (("sitting_seconds", "sitting_seconds"), ("posture_unclear_seconds", "unclear_seconds"),
          ("watch_seconds", "watch_seconds"), ("watch_uncertain_seconds", "watch_uncertain_seconds"))


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", type=Path)
    args = parser.parse_args()
    port = free_port()
    base, origin = f"http://127.0.0.1:{port}", {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}

    def call(path, body=None, content="application/json", extra=()):
        data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
        request = urllib.request.Request(base + path, data=data,
                                         headers={**origin, "Content-Type": content, **dict(extra)})
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read()
            return raw if content == "image/jpeg" else json.loads(raw)

    with tempfile.TemporaryDirectory() as folder:
        server = subprocess.Popen([sys.executable, str(ROOT / "src/home_tower/camera_server.py"), "--port", str(port),
                                   "--history", str(Path(folder) / "history.sqlite3")],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(180):
                try:
                    call("/household")
                    break
                except OSError:
                    time.sleep(1)
            else:
                sys.exit("The preview server did not start")
            profile = call("/profiles", {"name": "Ana", "role": "parent"})["id"]
            session, capture = str(uuid.uuid4()), cv2.VideoCapture(str(args.clip))
            step = max(1, round((capture.get(cv2.CAP_PROP_FPS) or 25) / 5))
            index = posted = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % step == 0:
                    scale = 640 / max(frame.shape[:2])
                    small = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
                    call("/frame", cv2.imencode(".jpg", small)[1].tobytes(), "image/jpeg",
                         [("X-Camera-Session", session)])
                    posted += 1
                index += 1
            print(f"Sent {posted} frames")
            time.sleep(4)  # past the live gap: the server ends coverage and saves everything
            segments = call("/household")["segments"]
            if segments:
                longest = max(segments, key=lambda segment: sum(segment[field] for _, field in FIELDS))
                call("/assign", {"segment": longest["id"], "profile": profile})
            day, segments = call("/summary"), call("/household")["segments"]
        finally:
            server.terminate()
            server.wait()
    seen = day["coverage"]
    print(f"Day {day['date']}: camera saw {seen['observed_seconds']:.1f} s, review items {day['review_items']['items']}")
    differences = []
    for member in day["members"]:
        mine = [segment for segment in segments if segment["profile"] == member["profile"]]
        line = []
        for summary_field, segment_field in FIELDS:
            total = round(sum(segment[segment_field] for segment in mine), 3)
            line.append(f"{summary_field.replace('_seconds', '')} {member[summary_field]:.1f} s")
            if abs(total - member[summary_field]) > .002:
                differences.append(f"{member['name']} {summary_field}: summary {member[summary_field]}, segments {total}")
        print(f"  {member['name']}: " + ", ".join(line))
    whole = seen["observed_seconds"] + seen["unobserved_seconds"] + seen["not_yet_seconds"]
    if abs(whole - (time.mktime(time.strptime(day["end_utc"][:19], "%Y-%m-%dT%H:%M:%S"))
                    - time.mktime(time.strptime(day["start_utc"][:19], "%Y-%m-%dT%H:%M:%S")))) > .01:
        differences.append(f"coverage adds up to {whole} s, not the whole day")
    if differences:
        sys.exit("\n".join(differences))
    print("Every member's totals equal the sums over their segments, and coverage covers the whole day.")


if __name__ == "__main__":
    main()
