"""Rehearse household_eval.py end to end against the real camera server, before anyone in a home is asked to take
part. A public clip stands in for the camera and a scripted operator answers the prompts. This checks the tool:
- every step of the plan runs;
- the server answers what the tool expects;
- the restart, low-frame-rate and delete-all instructions work on this machine;
- the scorer reads the log.

**Its recognition numbers are not household results, and nothing here is reported as one.** It is one person on a
looped public clip, re-assigned between pretend members, with key presses that ignore what the person is doing.

    .venv/bin/python checks/stage13_actions/household_rehearsal.py [--clip "Subject 1/ADL/01.mp4"] [--cores 0]

The servers it starts use a temporary history file that is deleted at the end. Each server runs in its own
systemd scope with the usual memory ceiling. What the tool needed is written to household_rehearsal_results.json:
which steps ran and which tests passed, but no recognition figures.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from uuid import uuid4

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import household_eval as he  # noqa: E402

PORT = 8769
RESULTS = HERE / "household_rehearsal_results.json"
MEMBERS = ("Rehearsal A", "Rehearsal B")
CEILING = ["-p", "MemoryHigh=1900M", "-p", "MemoryMax=2600M"]


class Camera(threading.Thread):
    """Plays the clip in a loop, in real time, as the page would send it; a new camera session after each restart."""

    def __init__(self, base, path):
        super().__init__(daemon=True)
        self.base, self.frames, self.fps = base, *jpeg_frames(path)
        self.session, self.stopped, self.paused = str(uuid4()), threading.Event(), threading.Event()

    def run(self):
        clock = time.monotonic()
        while not self.stopped.is_set():
            if self.paused.is_set():
                time.sleep(.2)
                clock = time.monotonic()
                continue
            index = int((time.monotonic() - clock) * self.fps) % len(self.frames)
            request = urllib.request.Request(self.base + "/frame", data=self.frames[index], headers={
                "Content-Type": "image/jpeg", "X-Camera-Session": self.session, "Origin": self.base})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    response.read()
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(.5)

    def new_session(self):
        self.session = str(uuid4())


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


class Servers:
    """Starts and stops the camera server the way the protocol asks the operator to."""

    def __init__(self, history):
        self.history, self.process, self.log = history, None, []

    def start(self, cores=None):
        pin = ["taskset", "-c", cores] if cores else []
        command = ["systemd-run", "--user", "--scope", "-q", *CEILING, *pin, sys.executable,
                   str(ROOT / "src/home_tower/camera_server.py"), "--port", str(PORT), "--history", str(self.history),
                   "--action-encoder", "stgcnpp"]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        ready = self.process.stdout.readline()
        self.log.append({"at": he.now(), "started": "ready" in ready, "cores": cores})
        if "ready" not in ready:
            raise SystemExit(f"The camera server did not start: {ready!r}")

    def stop(self):
        if self.process:
            self.process.terminate()
            self.process.wait(timeout=60)
            self.process = None


class Operator:
    """Answers household_eval's prompts as a careful operator would, and records what each prompt asked for."""

    def __init__(self, server, servers, camera, profiles, cores):
        self.server, self.servers, self.camera, self.profiles, self.cores = server, servers, camera, profiles, cores
        self.prompts = []

    def wait_enter(self, prompt):
        time.sleep(3.0 if "finished" in prompt or "Recording" in prompt else 1.5)
        return he.now()

    def ask(self, prompt):
        self.prompts.append(prompt.splitlines()[0][:90])
        if prompt.startswith("Can't find exactly one"):
            return self.assign(None if "unassigned" in prompt else int(prompt.split("profile ")[1].split(" ")[0]))
        if prompt.startswith(("Teach this recording?", "Teach it anyway?")):
            return "y"
        if prompt.startswith("Restart test"):
            return self.restart(None)
        if prompt.startswith("Low frame-rate test"):
            self.restart(self.cores)
            return ""
        if prompt.startswith("Restart the server normally"):
            return self.restart(None)
        if prompt.startswith("Last step: delete ALL"):
            return he.FORGET  # the rehearsal's history is temporary
        return ""

    def assign(self, profile):
        """Put the one person in view under profile (None: unassigned), as the operator would on the page."""
        for _ in range(120):
            people = self.server.get("/actions").get("in_view", [])
            if people and people[0]["segment"] is not None:
                self.server.call("/assign", {"segment": people[0]["segment"], "profile": profile})
                return ""
            time.sleep(.5)
        raise SystemExit("Nobody came into view")

    def restart(self, cores):
        self.camera.paused.set()
        self.servers.stop()
        self.servers.start(cores)
        self.camera.new_session()
        self.camera.paused.clear()
        time.sleep(5)  # let the person be seen again
        return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", default="Subject 1/ADL/01.mp4", help="a GMDCSA24 clip, relative to its folder")
    parser.add_argument("--cores", default="0", help="the CPU cores of the low frame-rate step, as taskset takes them")
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    path = ROOT / "videos/stage2-public/gmdcsa24" / args.clip
    with tempfile.TemporaryDirectory() as temporary:
        folder, history = Path(temporary) / "session", Path(temporary) / "history.sqlite3"
        servers = Servers(history)
        servers.start()
        server = he.Server(PORT)
        camera = Camera(server.base, path)
        try:
            server.call("/actions/settings", {"enabled": True})
            profiles = {name: server.call("/profiles", {"name": name, "role": "parent"})[1]["id"] for name in MEMBERS}
            camera.start()
            operator = Operator(server, servers, camera, profiles, args.cores)
            he.ask, he.wait_enter = operator.ask, operator.wait_enter
            folder.mkdir()
            steps = he.plan(list(MEMBERS), ["sit down", "stand up"], 3, args.trials, ["stretch both arms up"])
            (folder / "plan.json").write_text(json.dumps(steps))
            log = he.Log(folder / "log.jsonl")
            started = time.time()
            failure = None
            try:
                he.run(folder, server, log, profiles, history)
            except (Exception, SystemExit) as error:  # noqa: BLE001 - a rehearsal reports whatever stopped it
                failure = f"{type(error).__name__}: {error}"
            entries = log.entries()
            results = he.score(entries)
        finally:
            camera.stopped.set()
            servers.stop()
        # What the server left next to its history file after a whole session, and whether any picture is inside it.
        kept = {item.name: item.stat().st_size for item in Path(temporary).iterdir() if item.name != "session"}
        data = b"".join(item.read_bytes() for item in Path(temporary).iterdir() if item.is_file())
        pictures = {"jpeg": data.count(b"\xff\xd8\xff\xe0") + data.count(b"\xff\xd8\xff\xdb"),
                    "png": data.count(b"\x89PNG\r\n\x1a\n")}
    done = [entry for entry in entries if "step" in entry]
    samples = [entry for entry in entries if entry.get("type") == "sample"]
    low = next((entry for entry in done if entry["type"] == "low fps"), None)
    out = {
        "what": "household_eval.py rehearsed against the real camera server on a public clip; NOT household results",
        "date": datetime.now(timezone.utc).date().isoformat(), "clip": args.clip, "failure": failure,
        "minutes": round((time.time() - started) / 60, 1),
        "steps": {"planned": len(steps), "completed": len(done),
                  "by_type": {kind: sum(entry["type"] == kind for entry in done)
                              for kind in dict.fromkeys(step["type"] for step in steps)}},
        "server_starts": servers.log,
        "files_beside_the_history": kept, "picture_signatures_in_them": pictures,
        "samples": {"count": len(samples), "with_rate": sum(entry.get("frame_rate") is not None for entry in samples),
                    "with_memory": sum(entry.get("memory_mb") is not None for entry in samples),
                    "with_cpu": sum(entry.get("cpu_percent_of_one_core") is not None for entry in samples)},
        "low_fps_recordings": [{"frame_rate": (item.get("quality") or {}).get("frame_rate"),
                                "problems": item.get("problems")} for item in (low or {}).get("recordings", [])],
        "tool_checks": {key: value for key, value in results["tests"].items()
                        if key in ("wrong label", "unassigned teach", "restart", "deletion", "forget all")},
        "judged_only_refused": results["judge_only_refused"],
        "passes": {**results["passes"],  # what a rehearsal cannot test, whatever the scorer says
                   "crossing": "not testable: one person on the clip",
                   "wrong label": f"tool ran ({results['passes']['wrong label']}); whether a warning is due "
                                  "is unknown here, the key presses ignore what the person was doing"},
        "prompts_answered": sorted(set(operator.prompts)),
    }
    RESULTS.write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())
