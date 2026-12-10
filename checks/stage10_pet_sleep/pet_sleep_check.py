"""Stage 10 check: how pets labeled sleeping, resting awake and moving read, on 10 labeled Mixkit clips.

    python checks/stage10_pet_sleep/pet_sleep_check.py --run     run the pipeline on the 3 clips Stage 8 didn't (needs models)
    python checks/stage10_pet_sleep/pet_sleep_check.py --check   rescore the saved readings without models or videos

Mixkit clips last 10-25 seconds, far too short for the 5-minute sleep onset, so this checks what each labeled second
is read as, not sleep episodes; those are tested on hand-worked timelines in tests/test_pet_sleep.py. A still
reading is the only one that can become sleep, so the question is how much labeled sleep reads still, and how much
labeled quiet wakefulness reads still too. Seven clips reuse Stage 8's saved readings; this folder saves the other
three. Labels are Stage 8's. Stage 8's held-out clips (pet_check.py --holdout) test the same readings on new footage.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "checks/stage08_pets"))
import pet_check  # noqa: E402

FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"
# The 10 clips, chosen from the labels before any run: 5 medium and 5 hard.
SAMPLE = {
    "4102": "medium: a cat asleep, eyes closed throughout",
    "4130": "medium: a dog asleep, eyes closed throughout",
    "1541": "medium: a cat resting awake in a cat house",
    "1479": "medium: a dog resting awake on grass",
    "1779": "medium: a cat playing with a string",
    "50685": "hard: a dog lying awake and panting, which looks like sleep",
    "1537": "hard: a black cat resting awake on a white bed after a black fade-in",
    "50663": "hard: a dog lying down, then getting up and walking to its bowl",
    "1212": "hard: a dog sinking out of the bottom of the frame",
    "100641": "hard: a resting dog hidden by a second dog running past",
}
NEW = ("4102", "4130", "50685")
LABELED = ("sleeping", "resting", "moving")


def load():
    frames = {}
    for path, names in ((pet_check.FRAMES, set(SAMPLE) - set(NEW)), (FRAMES, NEW)):
        with gzip.open(path) as source:
            saved = json.load(source)["clips"]
        frames.update({name: saved[name] for name in names})
    return frames


def score(clips, frames):
    readings = defaultdict(Counter)  # labeled state -> reading -> seconds
    for name, saved in sorted(frames.items()):
        labels = clips[name]["pets"]
        rows, end = saved["frames"], saved["end"]
        tracked = Counter()  # track -> seconds in view over the whole clip
        for index, (now, seen, _) in enumerate(rows):
            until = rows[index + 1][0] if index + 1 < len(rows) else end
            for track, *_ in seen:
                tracked[track] += until - now
        for index, (now, seen, _) in enumerate(rows):
            until = rows[index + 1][0] if index + 1 < len(rows) else end
            # The pet the labels follow is the first one: in 100641 the second dog only runs past.
            labeled = pet_check.label_at(labels[0]["states"], now)
            if labeled not in LABELED:
                continue
            reading = "not tracked"
            if seen:
                # The pet tracked longest in the clip, not one crossing briefly in front.
                best = max(seen, key=lambda row: tracked[row[0]])
                reading = best[4] or "unread"
            readings[labeled][reading] += until - now
    return {state: {"seconds": round(sum(values.values()), 2),
                    **{reading: round(values[reading] / sum(values.values()), 3)
                       for reading in pet_check.READINGS if values[reading]}}
            for state, values in sorted(readings.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    clips = json.loads(pet_check.LABELS.read_text())["clips"]
    if args.run:
        pet_check.run(clips, NEW, FRAMES)
    frames = load()
    results = {"clips": len(frames), "by_label": score(clips, frames)}
    text = json.dumps(results, indent=1) + "\n"
    if args.check and RESULTS.exists() and RESULTS.read_text() != text:
        print(text)
        sys.exit(f"{RESULTS} differs from the replay")
    RESULTS.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
