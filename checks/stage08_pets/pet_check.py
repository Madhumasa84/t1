"""Stage 8 check: how pet activity reads 10 labeled Mixkit pet clips, and 13 more held out to test it.

    python checks/stage08_pets/pet_check.py --run     run the saved-video pipeline on the SAMPLE clips and save each frame's
                                                pet readings (needs models)
    python checks/stage08_pets/pet_check.py --check   rescore the saved readings without models or videos

With --holdout, both read the 13 clips in holdout_labels.json instead: clips fetched and labeled after the readings
were settled on the SAMPLE clips, so they test the readings on footage that had no part in choosing them.

Each frame's tracked pets are saved with their species, segment, activity reading and body speed. For clips with one
labeled pet, each labeled second is scored by what the pet was read as: moving, resting, still, carried, unread
(tracked, but its first second of motion history isn't there yet), or not tracked. Labeled feeding, drinking and sleeping are Stages 9 and 10,
so they are listed apart. For clips with two pets, which tracks and segments held each pet is listed for review: a
segment must end where the pets crowd each other, so neither pet's activity is attributed across a crossing.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from home_tower import pets  # noqa: E402

LABELS = HERE / "labels.json"
FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"
HOLDOUT_LABELS = HERE / "holdout_labels.json"
HOLDOUT_FRAMES = HERE / "holdout_frames.json.gz"
HOLDOUT_RESULTS = HERE / "holdout_results.json"
READINGS = (*pets.ACTIVITIES, "unread", "not tracked")
# The 10 clips --run reads, chosen from the labels before any run: 5 medium and 5 hard.
SAMPLE = {
    "1479": "medium: a dog resting alone on grass",
    "1541": "medium: a black cat resting in a cat house",
    "1779": "medium: a cat moving as it plays with a string",
    "1657": "medium: a person carrying a small dog",
    "50663": "medium: a dog lying down, then standing and walking to its bowl",
    "10359": "hard: two dogs, one on a lap behind the other resting in front",
    "100641": "hard: a second dog runs past in the foreground, hiding the first",
    "1212": "hard: a close-up dog chewing, then sinking out of the bottom of the frame",
    "3097": "hard: a puppy at night, filmed by a moving camera",
    "1537": "hard: a black cat on a white bed after a black fade-in",
}


def run(clips, names=SAMPLE, frames_path=FRAMES):
    """Run the pipeline on the named clips and save each frame's pet readings to frames_path."""
    from home_tower import compare_video as video
    saved_rows = []
    original = pets.PetActivity.observe

    def observe(self, frame, result, people_boxes, now, low_confidence):
        states = original(self, frame, result, people_boxes, now, low_confidence)
        saved_rows.append([round(now, 4), [[track, [round(value, 1) for value in box], species,
                                            self.last_segments.get(track), states.get(track),
                                            round(self.last_speeds[track], 4) if track in self.last_speeds else None]
                                           for track, box, species in self.last_pets],
                           len(people_boxes)])
        return states

    pets.PetActivity.observe = observe
    models = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
    saved = {}
    with tempfile.TemporaryDirectory() as output:
        for name in names:
            clip = clips[name]
            path = ROOT / clip["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
                raise ValueError(f"{path} does not match labels.json")
            saved_rows.clear()
            video.compare(path, Path(output), models, pipeline=True)
            report = json.loads((Path(output) / f"{path.stem}_scores.json").read_text())
            saved[name] = {"end": round(report["frames"] / report["fps"], 4), "frames": list(saved_rows)}
            print(f"{name}: {len(saved_rows)} frames", flush=True)
    with gzip.GzipFile(frames_path, "wb", mtime=0) as target:
        target.write(json.dumps({"clips": saved}, separators=(",", ":")).encode())


def label_at(states, moment):
    return next((state for state, start, end in states if start <= moment < end), None)


def score(clips, frames):
    activity = defaultdict(Counter)  # labeled state -> reading -> seconds
    species = Counter()  # "right" / "wrong" seconds of the tracked pet's species, single-pet clips
    per_clip = {}
    for name, saved in frames.items():
        clip = clips[name]
        rows, end = saved["frames"], saved["end"]
        tracks = defaultdict(lambda: {"species": None, "segments": set(), "seconds": 0.0, "first": None, "last": None})
        for index, (now, seen, _) in enumerate(rows):
            until = rows[index + 1][0] if index + 1 < len(rows) else end
            for track, _, kind, segment, *_ in seen:
                info = tracks[track]
                info["species"] = kind
                info["seconds"] += until - now
                info["first"] = now if info["first"] is None else info["first"]
                info["last"] = until
                if segment is not None:
                    info["segments"].add(segment)
            if len(clip["pets"]) != 1:
                continue
            pet = clip["pets"][0]
            labeled = label_at(pet["states"], now)
            if labeled is None:
                continue
            reading = "not tracked"
            if seen:
                # One labeled pet: the longest-tracked pet in view stands for it.
                best = max(seen, key=lambda row: tracks[row[0]]["seconds"])
                reading = best[4] or "unread"
                species["right" if best[2] == pet["species"] else "wrong"] += until - now
            activity[labeled][reading] += until - now
        per_clip[name] = {
            "labeled_pets": [pet["species"] for pet in clip["pets"]],
            "tracks": [{"track": track, "species": info["species"], "segments": sorted(info["segments"]),
                        "first_seconds": round(info["first"], 2), "last_seconds": round(info["last"], 2),
                        "seconds": round(info["seconds"], 2)}
                       for track, info in sorted(tracks.items())],
        }
    return {
        "activity_by_label": {state: {"seconds": round(sum(readings.values()), 2),
                                      **{reading: round(readings[reading] / sum(readings.values()), 3)
                                         for reading in READINGS if readings[reading]}}
                              for state, readings in sorted(activity.items())},
        "species_right_share": round(species["right"] / sum(species.values()), 3) if species else None,
        "clips": per_clip,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    labels, frames_path, results_path = ((HOLDOUT_LABELS, HOLDOUT_FRAMES, HOLDOUT_RESULTS) if args.holdout
                                         else (LABELS, FRAMES, RESULTS))
    clips = json.loads(labels.read_text())["clips"]
    if args.run:
        run(clips, clips if args.holdout else SAMPLE, frames_path)
    with gzip.open(frames_path) as source:
        frames = json.load(source)["clips"]
    results = {"clips": len(frames), **score(clips, frames)}
    text = json.dumps(results, indent=1) + "\n"
    if args.check and results_path.exists() and results_path.read_text() != text:
        print(text)
        sys.exit(f"{results_path} differs from the replay")
    results_path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
