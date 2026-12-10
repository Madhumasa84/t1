"""Stage 9 check: feeding visits at a hand-drawn bowl area in the 5 labeled Mixkit clips with a bowl.

    python checks/stage09_feeding/feeding_check.py --run     run the saved-video pipeline on the clips and save each frame's
                                                    pets (needs models)
    python checks/stage09_feeding/feeding_check.py --check   replay the saved pets through the bowl visits without models

Labels and clips are Stage 8's (checks/stage08_pets/labels.json). Every clip with a bowl is used: there are only 5. Each
bowl area was drawn by hand on frames from the start, middle and end of its clip, as a household would draw it. Two
clips show a water bowl, which looks the same as a food bowl, so drinking there is expected to count as a visit.
Scored per clip: the visits against the labeled feeding or drinking spans, and per labeled second whether some pet
was at the bowl.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from home_tower import feeding, pets  # noqa: E402

LABELS = ROOT / "checks/stage08_pets" / "labels.json"
FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"
AT_THE_BOWL = ("feeding", "drinking")
# Normalized [x1, y1, x2, y2] bowl areas, drawn by hand before any run.
BOWLS = {
    "50663": [0.34, 0.70, 0.69, 0.98],  # a food bowl the dog walks up to
    "50687": [0.43, 0.65, 0.86, 1.0],  # a food bowl, the dog eating throughout
    "50664": [0.37, 0.70, 0.63, 1.0],  # a water bowl
    "50677": [0.34, 0.69, 0.69, 1.0],  # a water bowl the dog walks up to
    "1547": [0.0, 0.65, 0.95, 0.95],  # a portrait close-up of two cats sharing a large bowl
}
# Five more bowl clips, fetched after the visit rule was settled on the five above, to test it on footage that had no
# part in choosing it. Their labels and bowl areas were also set by hand before any run.
HOLDOUT_LABELS = HERE / "holdout_labels.json"
HOLDOUT_FRAMES = HERE / "holdout_frames.json.gz"
HOLDOUT_RESULTS = HERE / "holdout_results.json"
HOLDOUT_BOWLS = {
    "22702": [0.53, 0.68, 0.82, 0.95],  # a metal bowl in front of a cat
    "33017": [0.30, 0.62, 0.68, 0.95],  # a bowl three puppies share
    "33160": [0.22, 0.40, 0.55, 0.80],  # a bowl one puppy eats from, joined by a second
    "48931": [0.21, 0.67, 0.80, 1.0],  # a close-up of a bowl at the bottom of the frame
    "48932": [0.13, 0.40, 0.68, 0.97],  # a full bowl a cat walks up to from behind
}


def run(clips, bowls=BOWLS, target_path=FRAMES):
    from home_tower import compare_video as video
    rows = []
    original = pets.PetActivity.observe

    def observe(self, frame, result, people_boxes, now, low_confidence):
        states = original(self, frame, result, people_boxes, now, low_confidence)
        rows.append([round(now, 4), [[track, [round(value, 1) for value in box], species, track in self.travelling,
                                      states.get(track)]
                                     for track, box, species in self.last_pets]])
        observe.size = [frame.shape[1], frame.shape[0]]
        return states

    pets.PetActivity.observe = observe
    models = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
    saved = {}
    with tempfile.TemporaryDirectory() as output:
        for name in bowls:
            clip = clips[name]
            path = ROOT / clip["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
                raise ValueError(f"{path} does not match labels.json")
            rows.clear()
            video.compare(path, Path(output), models, pipeline=True)
            report = json.loads((Path(output) / f"{path.stem}_scores.json").read_text())
            saved[name] = {"size": observe.size, "end": round(report["frames"] / report["fps"], 4),
                           "frames": list(rows)}
            print(f"{name}: {len(rows)} frames", flush=True)
    with gzip.GzipFile(target_path, "wb", mtime=0) as target:
        target.write(json.dumps({"clips": saved}, separators=(",", ":")).encode())


def replay(saved, bowl):
    """Visits, and [(start, until, whether any pet is at the bowl)] per frame."""
    visits = feeding.BowlVisits(bowl)
    rows, end = saved["frames"], saved["end"]
    readings = []
    for index, (now, seen) in enumerate(rows):
        here = visits.observe(tuple(saved["size"]), [(track, box, species) for track, box, species, *_ in seen],
                              {track for track, _, _, travelling, *_ in seen if travelling}, now)
        until = rows[index + 1][0] if index + 1 < len(rows) else end
        readings.append((now, until, bool(here)))
    visits.close(end)
    return visits.report()["visits"], readings


def score(clips, frames, bowls=BOWLS):
    seconds = Counter()  # (labeled at the bowl or not, read at the bowl or not) -> seconds
    per_clip = {}
    for name, saved in frames.items():
        labeled = [(start, end) for pet in clips[name]["pets"] for state, start, end in pet["states"]
                   if state in AT_THE_BOWL]
        visits, readings = replay(saved, bowls[name])
        for start, until, here in readings:
            at = any(a <= start < b for a, b in labeled)
            seconds[("labeled" if at else "not labeled", "at the bowl" if here else "not")] += until - start
        per_clip[name] = {"labeled_spans": [[round(a, 2), round(b, 2)] for a, b in labeled],
                          "labeled_pets_at_the_bowl": sum(any(state in AT_THE_BOWL for state, _, _ in pet["states"])
                                                          for pet in clips[name]["pets"]),
                          "visits": visits}
    return {
        "at_the_bowl": {label: {"seconds": round(seconds[(label, "at the bowl")] + seconds[(label, "not")], 2),
                                "read_at_the_bowl": round(seconds[(label, "at the bowl")]
                                                          / (seconds[(label, "at the bowl")] + seconds[(label, "not")]), 3)}
                        for label in ("labeled", "not labeled") if seconds[(label, "at the bowl")] + seconds[(label, "not")]},
        "clips": per_clip,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    labels, bowls, frames_path, results_path = ((HOLDOUT_LABELS, HOLDOUT_BOWLS, HOLDOUT_FRAMES, HOLDOUT_RESULTS)
                                                if args.holdout else (LABELS, BOWLS, FRAMES, RESULTS))
    clips = json.loads(labels.read_text())["clips"]
    if args.run:
        run(clips, bowls, frames_path)
    with gzip.open(frames_path) as source:
        frames = json.load(source)["clips"]
    results = {"clips": len(frames), **score(clips, frames, bowls)}
    text = json.dumps(results, indent=1) + "\n"
    if args.check and results_path.exists() and results_path.read_text() != text:
        print(text)
        sys.exit(f"{results_path} differs from the replay")
    results_path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
