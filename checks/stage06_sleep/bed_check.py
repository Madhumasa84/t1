"""Stage 6 check: what the bed timeline reads, frame by frame, during GMDCSA24's labeled states.

    python checks/stage06_sleep/bed_check.py --beds     propose a bed area for every clip with a bed in view (needs models)
    python checks/stage06_sleep/bed_check.py --run      run the saved-video pipeline with those areas (needs models)
    python checks/stage06_sleep/bed_check.py --check    rescore the saved readings without models or videos

GMDCSA24 clips last 5-30 seconds, far too short for a sleep onset, so this checks the two layers under the scoring:
whether a person lying on the bed is read as in bed and still, sitting on the bed as active, lying on the floor as out of
bed, and whether anyone walking or standing is ever read as still in bed.

The bed areas are configuration, not labels: --beds takes the largest bed the detector finds in the first two
seconds and extends it upward by BED_RAISE of its height, to cover someone lying on top. Clips without a detected bed,
and the proposals in NOT_THE_BED, are left out. The states come from checks/stage02_sitting/gmdcsa24_labels.json and count only
where both annotations agree, as in gmdcsa24_check.py.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from home_tower import compare_video as video  # noqa: E402
from home_tower import sleep  # noqa: E402

LABELS = ROOT / "checks/stage02_sitting" / "gmdcsa24_labels.json"
BEDS = HERE / "beds.json"
FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"
BED_RAISE = .8
# Where each labeled state needs both annotations to agree, as gmdcsa24_check.py counts them.
STATES = {
    "lying on the bed": ({"Sleeping"}, {"lying"}),
    "sitting": ({"Sitting"}, {"sitting", "other"}),
    "upright": ({"Walking", "Standing"}, {"walk", "standing"}),
}
# The clips end seconds after the person lies down, so much of the labeled lying is the lying down itself. Lying is
# also scored from this long into each labeled span, once the movement of getting into bed has left the motion window.
SETTLED_SECONDS = 2.0
SETTLED = f"lying on the bed, {SETTLED_SECONDS:g} s in"
# Clips whose labeled sleeping is on the floor, from the dataset's descriptions.
FLOOR = {"Subject_3/ADL/08", "Subject_3/ADL/09"}
# Proposals that are not the bed, found by drawing every proposal on its clip before any run: a sliver at the frame's
# right edge in Subject 1's views without a bed, the rug or floor in Subjects 2 and 3, and partial boxes in Subject 4.
NOT_THE_BED = ({f"Subject_1/ADL/{n:02}" for n in range(7, 17)} | {f"Subject_1/Fall/{n:02}" for n in range(1, 17)}
               | {"Subject_2/ADL/02", "Subject_4/ADL/05", "Subject_4/ADL/11", "Subject_4/ADL/14"}
               | {f"Subject_3/Fall/{n:02}" for n in (1, 6, 8, 10, 11, 12, 13)})


def spans(label, names):
    return [(start, end) for name, start, end in label if name in names]


def agreed(clip, state):
    own, omni = STATES[state]
    result = []
    for a0, a1 in spans(clip["own"], own):
        for b0, b1 in spans(clip["omnifall"], omni):
            if min(a1, b1) > max(a0, b0):
                result.append((max(a0, b0), min(a1, b1)))
    return result


def propose_beds(clips):
    import cv2
    (_, model, class_ids), = video.load_models((video.POSE_GATE_MODEL,))
    beds = {}
    for name, clip in clips.items():
        capture = cv2.VideoCapture(str(ROOT / clip["path"]))
        best = None
        for milliseconds in range(0, 2000, 250):
            capture.set(cv2.CAP_PROP_POS_MSEC, milliseconds)
            ok, frame = capture.read()
            if not ok:
                break
            frame = cv2.resize(frame, (640, max(2, 2 * round(frame.shape[0] * 640 / frame.shape[1] / 2))))
            result = video.predict_frame(model, frame, class_ids, video.DETECTION_CONFIDENCE)
            for box, cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
                area = (box[2] - box[0]) * (box[3] - box[1])
                if result.names[int(cls)] == "bed" and (best is None or area > best[0]):
                    best = (area, box, frame.shape[1], frame.shape[0])
        capture.release()
        if best is not None:
            _, (x1, y1, x2, y2), width, height = best
            y1 = max(0.0, y1 - BED_RAISE * (y2 - y1))
            if name not in NOT_THE_BED:
                beds[name] = [round(x1 / width, 3), round(y1 / height, 3), round(x2 / width, 3), round(y2 / height, 3)]
        print(f"{name}: {beds.get(name)}", flush=True)
    return beds


def run(clips, beds):
    readings = {}
    original = sleep.BedTimeline.observe

    def observe(self, frame, boxes, postures, now):
        kind = original(self, frame, boxes, postures, now)
        readings.setdefault("frames", []).append([round(now, 4), kind])
        return kind

    sleep.BedTimeline.observe = observe
    models = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
    saved = {}
    with tempfile.TemporaryDirectory() as output:
        for name, bed in beds.items():
            readings.clear()
            video.compare(ROOT / clips[name]["path"], Path(output), models, pipeline=True, bed=bed)
            saved[name] = readings["frames"]
            print(f"{name}: {len(saved[name])} frames", flush=True)
    with gzip.GzipFile(FRAMES, "wb", mtime=0) as target:
        target.write(json.dumps({"clips": saved}, separators=(",", ":")).encode())


def score(clips, frames):
    totals = defaultdict(Counter)
    for name, rows in frames.items():
        clip = clips[name]
        end_of_clip = clip["seconds"]
        timed = [(rows[i][0], rows[i + 1][0] if i + 1 < len(rows) else end_of_clip, rows[i][1]) for i in range(len(rows))]
        for state in STATES:
            key = "lying on the floor" if state == "lying on the bed" and name in FLOOR else state
            for s0, s1 in agreed(clip, state):
                for t0, t1, kind in timed:
                    overlap = min(t1, s1) - max(t0, s0)
                    if overlap > 0:
                        totals[key][kind] += overlap
                    settled = min(t1, s1) - max(t0, s0 + SETTLED_SECONDS)
                    if key == "lying on the bed" and settled > 0:
                        totals[SETTLED][kind] += settled
    return {state: {"seconds": round(sum(kinds.values()), 2),
                    "share_by_reading": {kind: round(seconds / sum(kinds.values()), 3)
                                         for kind, seconds in sorted(kinds.items())}}
            for state, kinds in sorted(totals.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--beds", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    clips = json.loads(LABELS.read_text())["clips"]
    if args.beds:
        BEDS.write_text(json.dumps(propose_beds(clips), indent=1) + "\n")
        return
    if args.run:
        run(clips, json.loads(BEDS.read_text()))
    frames = json.load(gzip.open(FRAMES))["clips"]
    results = {"clips": len(frames), "states": score(clips, frames)}
    print(json.dumps(results, indent=1))
    if args.run:
        RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    elif results != json.loads(RESULTS.read_text()):
        raise SystemExit("results.json differs")
    else:
        print("results.json matches")


if __name__ == "__main__":
    main()
