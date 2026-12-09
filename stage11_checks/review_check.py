"""Stage 11 check: review items from 10 clips with ordinary movement, lights switched and a moving camera.

    python stage11_checks/review_check.py --run     run the pipeline on the 10 clips (needs models; about 40 minutes)
    python stage11_checks/review_check.py --check   rescore the saved readings without models or videos

None of the clips has movement that nothing explains, so every review item is a false alert. Each frame is also read
blind, with no person, pet or TV boxes, as if the detector had missed everything: then each stretch of people moving is
sustained unexplained movement, and should give one item per incident, not one per burst. The saved readings are
replayed through the incident rule, so --check rescores without frames.
"""

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from home_tower import review  # noqa: E402

FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"
# Chosen before any run: 5 medium and 5 hard.
SAMPLE = {
    "EnterExitCrossingPaths1front": ("videos/caviar/EnterExitCrossingPaths1front.mpg",
                                     "medium: people walking along a corridor and crossing"),
    "Rest_InChair": ("videos/caviar/Rest_InChair.mpg", "medium: a person walking in and resting in a chair"),
    "ZSJ2I": ("videos/stage3-20/charades/charades_ZSJ2I.mp4", "medium: a person closing a door, handheld camera"),
    "FKK5R": ("videos/stage3-20/charades/charades_FKK5R.mp4", "medium: a person turning on the light, handheld camera"),
    "115MY": ("videos/stage3-20/charades/charades_115MY.mp4", "medium: a person opening a door and turning on the light"),
    "8YZ8X": ("videos/stage5-charades/charades_8YZ8X.mp4", "hard: a person turning off the light with the TV on"),
    "W3I8W": ("videos/stage5-charades/charades_W3I8W.mp4", "hard: a person walking in and turning off the light"),
    "X2QWR": ("videos/stage5-charades/charades_X2QWR.mp4", "hard: a person turning off the light and leaving the TV on"),
    "543": ("videos/stage8-mixkit/mixkit_543.mp4", "hard: the camera dollies past a post with a dog behind it"),
    "3097": ("videos/stage8-mixkit/mixkit_3097.mp4", "hard: a puppy at night filmed by a moving camera"),
}
CLOSE = "close"


def run():
    from home_tower import compare_video as video
    logs = {}
    original_read, original_observe, original_close = (review.UnexplainedActivity._read,
                                                       review.UnexplainedActivity.observe,
                                                       review.UnexplainedActivity.close)

    def _read(self, reading, now, share=0.0, area=None):
        logs.setdefault(id(self), []).append([round(now, 4), reading, round(share, 4),
                                              None if area is None else [round(value, 3) for value in area]])
        return original_read(self, reading, now, share, area)

    def observe(self, frame, explained, now):
        if not hasattr(self, "blind"):
            self.blind = review.UnexplainedActivity()
        original_observe(self.blind, frame, [], now)
        return original_observe(self, frame, explained, now)

    def close(self, end=None):
        for activity in (self, getattr(self, "blind", None)):
            if activity is not None:
                logs.setdefault(id(activity), []).append(CLOSE)
                original_close(activity, end)

    review.UnexplainedActivity._read, review.UnexplainedActivity.observe = _read, observe
    review.UnexplainedActivity.close = close
    models = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
    saved = {}
    with tempfile.TemporaryDirectory() as output:
        for name, (relative, _) in SAMPLE.items():
            path = ROOT / relative
            logs.clear()
            created = []
            init = review.UnexplainedActivity.__init__

            def remember(self):
                init(self)
                created.append(self)

            review.UnexplainedActivity.__init__ = remember
            video.compare(path, Path(output), models, pipeline=True)
            review.UnexplainedActivity.__init__ = init
            main = next(activity for activity in created if hasattr(activity, "blind"))
            saved[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "explained": logs.get(id(main), []), "blind": logs.get(id(main.blind), [])}
            print(f"{name}: {len(saved[name]['explained'])} readings", flush=True)
    with gzip.GzipFile(FRAMES, "wb", mtime=0) as target:
        target.write(json.dumps({"clips": saved}, separators=(",", ":")).encode())


def replay(rows):
    """Items and reading counts from saved readings, through the incident rule."""
    activity = review.UnexplainedActivity()
    readings = Counter()
    for row in rows:
        if row == CLOSE:
            activity.close()
            continue
        now, reading, share, area = row
        activity._read(reading, now, share, area)
        readings[reading] += 1
    activity.close()
    total = sum(readings.values()) or 1
    return {"items": [[item["start_seconds"], item["end_seconds"]] for item in activity.report()["items"]],
            **{reading: round(readings[reading] / total, 3)
               for reading in (review.QUIET, review.UNEXPLAINED, review.UNREADABLE)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.run:
        run()
    with gzip.open(FRAMES) as source:
        frames = json.load(source)["clips"]
    clips = {name: {"explained": replay(saved["explained"]), "blind": replay(saved["blind"])}
             for name, saved in frames.items()}
    results = {"clips": len(clips),
               "false_alert_items": sum(len(clip["explained"]["items"]) for clip in clips.values()),
               "blind_items": sum(len(clip["blind"]["items"]) for clip in clips.values()),
               "by_clip": clips}
    text = json.dumps(results, indent=1) + "\n"
    if args.check and RESULTS.exists() and RESULTS.read_text() != text:
        print(text)
        sys.exit(f"{RESULTS} differs from the replay")
    RESULTS.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
