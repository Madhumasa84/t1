"""Stage 7 check: how the meal layers read Charades clips labeled with eating, drinking and sitting at a table.

    python checks/stage07_meals/meal_check.py --labels DIR   write labels.json from Charades_v1_{train,test}.csv in DIR
    python checks/stage07_meals/meal_check.py --tables       propose a table area for every clip with a table in view
    python checks/stage07_meals/meal_check.py --run          run the saved-video pipeline on the SAMPLE clips and save its
                                                      inputs (needs models)
    python checks/stage07_meals/meal_check.py --check        replay the saved inputs and score them without models or videos

Charades clips last about 30 seconds, far too short for a meal, so this checks the two layers under the scoring:
- Hand-to-mouth gestures, read with the whole frame as the table so the table area plays no part: gestures per
  readable minute while labeled eating, drinking, and doing neither.
- At the table, read with each proposed table area: the share of labeled "sitting at a table" time a tracked person
  is at the table, and the share of time without that label.

The table areas are configuration, not labels: --tables takes the largest box the detector labels "dining table" in
the first two seconds. The proposals in NOT_THE_TABLE were found wrong by drawing each on its clip before any run, and
DRAWN_TABLES adds tables the detector missed, drawn by hand as a household would.
"""

import argparse
import csv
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
from home_tower import meals  # noqa: E402

LABELS = HERE / "labels.json"
TABLES = HERE / "tables.json"
FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"
CLIP_FOLDERS = ("videos/stage5-charades", "videos/stage3-20/charades")
# Charades classes, from Charades_v1_classes.txt.
EATING = {"c156", "c065"}  # someone is eating something; eating a sandwich
DRINKING = {"c106"}  # drinking from a cup/glass/bottle
AT_TABLE = {"c011"}  # sitting at a table
COOKING = {"c147"}  # someone is cooking something
KEPT_JOINTS = (meals.NOSE, meals.LEFT_SHOULDER, meals.RIGHT_SHOULDER, meals.LEFT_WRIST, meals.RIGHT_WRIST)
WHOLE_FRAME = [0.0, 0.0, 1.0, 1.0]
# Proposals that are not a table, found by drawing every proposal on its clip before any run: a sofa or a shelf, and
# slivers of furniture at the frame's edge.
NOT_THE_TABLE = {"W3I8W", "WLKEF", "SAK7K", "MFGLZ"}
# Tables the detector missed in clips labeled "sitting at a table", drawn by hand on the clip as a household would.
DRAWN_TABLES = {"N39RU": [0.27, 0.48, 0.62, 0.75], "XDFPV": [0.52, 0.47, 0.97, 0.72]}
# The 10 clips --run reads, a mix of medium and hard cases, chosen from the labels and scripts before any run. A full
# 54-clip run takes about an hour on this machine.
SAMPLE = {
    # medium: one person eating in clear view
    "N39RU": "medium: two diners finish sandwiches and wine at a dining table, then leave",
    "ODD3K": "medium: eating groceries while walking in and sitting on a sofa",
    "0TKKR": "medium: eating a sandwich on a sofa, then pouring and drinking",
    "E6Q95": "medium: sits in front of the television and eats a sandwich",
    # hard: a second person, drinking or medicine that looks like eating, or clearing up at the table
    "2NXFV": "hard: eating from a bag in a chair beside someone lying on the sofa",
    "57J92": "hard: one person eats while another sweeps",
    "ZSJ2I": "hard: pouring and drinking at a dining table, with a second person at the door",
    "MAUMO": "hard: drinking from a glass on a sofa, no eating",
    "U6KQ7": "hard: eating briefly, then clearing food from the table",
    "DVBVZ": "hard: at a dining table taking medicine, which is a hand-to-mouth movement without a meal",
}


def write_labels(folder):
    rows = {}
    for split in ("train", "test"):
        with open(Path(folder) / f"Charades_v1_{split}.csv", newline="") as source:
            for row in csv.DictReader(source):
                rows[row["id"]] = (split, row)
    clips = {}
    for clip_folder in CLIP_FOLDERS:
        for path in sorted((ROOT / clip_folder).glob("charades_*.mp4")):
            video_id = path.stem.split("_", 1)[1]
            split, row = rows[video_id]
            actions = [action.split() for action in row["actions"].split(";") if action]

            def spans(classes):
                return [[float(start), float(end)] for name, start, end in actions if name in classes]

            clips[video_id] = {
                "path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source": f"Charades v1 ({split})", "scene": row["scene"], "length_seconds": float(row["length"]),
                "eating": spans(EATING), "drinking": spans(DRINKING), "at_table": spans(AT_TABLE),
                "cooking": spans(COOKING), "script": row["script"]}
    LABELS.write_text(json.dumps({"source": "https://prior.allenai.org/projects/charades (Charades v1 annotations)",
                                  "clips": clips}, indent=1) + "\n")
    print(f"{len(clips)} clips, {sum(bool(clip['eating']) for clip in clips.values())} with eating")


def propose_tables(clips):
    import cv2
    from home_tower import compare_video as video
    (_, model, class_ids), = video.load_models((video.POSE_GATE_MODEL,))
    tables = {}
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
                if result.names[int(cls)] == "dining table" and (best is None or area > best[0]):
                    best = (area, box, frame.shape[1], frame.shape[0])
        capture.release()
        if best is not None and name not in NOT_THE_TABLE:
            _, (x1, y1, x2, y2), width, height = best
            tables[name] = [round(x1 / width, 3), round(y1 / height, 3), round(x2 / width, 3), round(y2 / height, 3)]
        print(f"{name}: {tables.get(name)}", flush=True)
    return {**tables, **{name: table for name, table in DRAWN_TABLES.items() if name in clips}}


def run(clips):
    from home_tower import compare_video as video
    inputs = []
    original = meals.TableTimeline.observe

    def observe(self, frame_size, people_joints, postures, now):
        people = [[track, [round(float(value), 1) for value in box],
                   None if joints is None else [[round(x, 1), round(y, 1), round(c, 3)]
                                                for x, y, c in (joints[index] for index in KEPT_JOINTS)]]
                  for track, box, joints in people_joints]
        inputs.append([round(now, 4), list(frame_size), people, {str(track): label for track, label in postures.items()}])
        return original(self, frame_size, people_joints, postures, now)

    meals.TableTimeline.observe = observe
    models = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
    saved = {}
    with tempfile.TemporaryDirectory() as output:
        for name in SAMPLE:
            clip = clips[name]
            path = ROOT / clip["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
                raise ValueError(f"{path} does not match labels.json")
            inputs.clear()
            video.compare(path, Path(output), models, pipeline=True)
            saved[name] = list(inputs)
            print(f"{name}: {len(saved[name])} frames", flush=True)
    with gzip.GzipFile(FRAMES, "wb", mtime=0) as target:
        target.write(json.dumps({"joints": [*KEPT_JOINTS], "clips": saved}, separators=(",", ":")).encode())


def full_joints(kept):
    """Put the kept joints back at their COCO positions in a 17x3 list."""
    if kept is None:
        return None
    joints = [[0.0, 0.0, 0.0] for _ in range(17)]
    for index, joint in zip(KEPT_JOINTS, kept):
        joints[index] = joint
    return joints


def replay(rows, table, end):
    """Replay saved inputs through a TableTimeline: [(start, end, track, at_table, readable, gestures)] per frame."""
    timeline = meals.TableTimeline(table)
    readings = []
    for index, (now, size, people, postures) in enumerate(rows):
        before = dict(timeline.counts)
        timeline.observe(tuple(size), [(track, box, full_joints(joints)) for track, box, joints in people],
                         {int(track): label for track, label in postures.items()}, now)
        until = rows[index + 1][0] if index + 1 < len(rows) else end
        for track, (at_table, readable) in timeline.last[1].items():
            readings.append((now, until, track, at_table, readable, timeline.counts[track] - before.get(track, 0)))
    return readings


def inside(moment, spans):
    return any(a <= moment < b for a, b in spans)


def overlap(start, end, spans):
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in spans)


def score(clips, frames, tables):
    gestures = defaultdict(Counter)  # state -> readable seconds, gestures
    for name, rows in frames.items():
        clip = clips[name]
        end = clip["length_seconds"]
        for start, until, _, at_table, readable, count in replay(rows, WHOLE_FRAME, end):
            if at_table:
                # Frames last a fraction of a second, so each belongs to the label at its start.
                state = ("eating" if inside(start, clip["eating"]) else
                         "drinking" if inside(start, clip["drinking"]) else "neither")
                gestures[state]["seconds"] += until - start
                gestures[state]["readable_seconds"] += (until - start) * readable
                gestures[state]["gestures"] += count
    at_table = defaultdict(Counter)
    for name, table in tables.items():
        if name not in frames:
            continue
        clip = clips[name]
        seen = defaultdict(float)  # (start, until) -> whether any tracked person was at the table
        for start, until, _, at, _, _ in replay(frames[name], table, clip["length_seconds"]):
            seen[(start, until)] = max(seen[(start, until)], float(at))
        for (start, until), at in seen.items():
            labeled = overlap(start, until, clip["at_table"])
            for state, seconds in (("labeled at a table", labeled), ("not labeled", until - start - labeled)):
                at_table[state]["seconds"] += seconds
                at_table[state]["at_table_seconds"] += seconds * at
    return {
        "hand_to_mouth": {state: {"seconds": round(values["seconds"], 2),
                                  "readable_share": round(values["readable_seconds"] / values["seconds"], 3),
                                  "gestures": values["gestures"],
                                  "per_readable_minute": round(values["gestures"] / values["readable_seconds"] * 60, 2)
                                  if values["readable_seconds"] else None}
                          for state, values in sorted(gestures.items())},
        "at_table": {state: {"seconds": round(values["seconds"], 2),
                             "at_table_share": round(values["at_table_seconds"] / values["seconds"], 3)}
                     for state, values in sorted(at_table.items())},
    }


def per_clip(clips, frames):
    """Gestures and readable minutes per clip, with whether it has eating, for review."""
    rows = []
    for name, saved in sorted(frames.items()):
        clip = clips[name]
        readings = replay(saved, WHOLE_FRAME, clip["length_seconds"])
        readable = sum((until - start) * r for start, until, _, at, r, _ in readings if at)
        rows.append((name, "eating" if clip["eating"] else "drinking" if clip["drinking"] else "-",
                     sum(count for *_, count in readings), round(readable / 60, 2)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--labels", metavar="DIR")
    mode.add_argument("--tables", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--per-clip", action="store_true", help="with --check, also print each clip's gestures")
    args = parser.parse_args()
    if args.labels:
        write_labels(args.labels)
        return
    clips = json.loads(LABELS.read_text())["clips"]
    if args.tables:
        TABLES.write_text(json.dumps(propose_tables(clips), indent=1) + "\n")
        return
    if args.run:
        run(clips)
    with gzip.open(FRAMES) as source:
        frames = json.load(source)["clips"]
    tables = json.loads(TABLES.read_text())
    results = {"clips": len(frames), "tables": len(tables.keys() & frames.keys()), **score(clips, frames, tables)}
    text = json.dumps(results, indent=1) + "\n"
    if args.check and RESULTS.exists() and RESULTS.read_text() != text:
        print(text)
        sys.exit(f"{RESULTS} differs from the replay")
    RESULTS.write_text(text)
    print(text)
    if args.per_clip:
        for row in per_clip(clips, frames):
            print(*row)


if __name__ == "__main__":
    main()
