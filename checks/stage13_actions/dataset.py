"""Labelled movement segments of real pipeline poses, for the action-learning evaluation.

Poses are the YOLO11n-pose joints the saved-video pipeline matched to each tracked person, cached by
checks/stage02_sitting/pose_cache.py in pipeline_results/poses: on the 160 GMDCSA24 clips (4 people, each clip a
separate recording) and on the 100 CAUCAFall clips (10 other people in another home; fetch_caucafall.py). Labels are
OmniFall's temporal labels for both (CC BY-NC-SA 4.0), read from videos/stage2-public/omnifall/labels. None of it is
in Git; it stays on this machine.

GMDCSA24's subjects 1 to 3 are the development people: every setting is chosen on them alone. Subject 4 was the
held-out person of the first round of this work, so later rounds have seen its results; CAUCAFall was fetched for
the second round and no setting was chosen on it. MCFD (one actor, eight cameras; the 24 clips the Stage 2 check
cached) is the third round's held-out set: see round3_protocol.md.
"""

import csv
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from home_tower import motion  # noqa: E402

POSES = ROOT / "pipeline_results" / "poses"
LABELS = ROOT / "videos" / "stage2-public" / "omnifall" / "labels"
FRAMES = ROOT / "checks" / "stage02_sitting" / "gmdcsa24_frames.json.gz"
CAUCAFALL_CLIPS = HERE / "caucafall_clips.json"
MCFD_LABELS = ROOT / "checks" / "stage02_sitting" / "mcfd_labels.json"
GMDCSA24, CAUCAFALL, MCFD = "gmdcsa24", "caucafall", "mcfd"
LABEL_FILES = {GMDCSA24: "GMDCSA24.csv", CAUCAFALL: "caucafall.csv", MCFD: "mcfd.csv"}
MCFD_SIZE = (720, 480)  # every camera of the Multiple Cameras Fall Dataset
ACTIONS = ("walk", "sit_down", "stand_up", "lie_down", "fall")
STATIC = ("sitting", "standing", "lying", "fallen")
OTHER = ("other",)
DEV_SUBJECTS = ("1", "2", "3")
TEST_SUBJECTS = ("4",)
MIN_SECONDS = .5


@dataclass
class Segment:
    clip: str  # recording, e.g. Subject_2/ADL/07: the unit kept within one split
    subject: str
    label: str
    start: float
    end: float
    window: motion.Window


def frame_sizes(source):
    """{clip path: (width, height)} of a dataset's clips."""
    if source == GMDCSA24:
        return {path: (clip["frames"][0]["width"], clip["frames"][0]["height"])
                for path, clip in json.loads(gzip.open(FRAMES).read()).items()}
    if source == MCFD:
        return {path: MCFD_SIZE for path in json.loads(MCFD_LABELS.read_text())["clips"]}
    return {path: tuple(clip["size"]) for path, clip in json.loads(CAUCAFALL_CLIPS.read_text())["clips"].items()}


def recording_sessions():
    """{clip: session} for GMDCSA24, from the dataset's own tables: clips of one person recorded at the same time of
    day in the same clothes are taken as one occasion, and a change of either as another."""
    sessions = {}
    for table in sorted((ROOT / "videos" / "stage2-public" / "gmdcsa24").glob("Subject */*.csv")):
        person = table.parent.name.replace(" ", "_")
        for row in csv.DictReader(open(table, encoding="utf-8-sig")):
            attire = re.sub(r"[^a-z0-9]+", " ", row["Attire"].lower()).replace("paint", "pant")
            attire = " ".join(sorted(word.rstrip("s") for word in attire.split() if word != "and"))
            time = re.sub(r"[^a-z]+", " ", row["Time of Recording"].lower()).strip()
            sessions[f"{person}/{table.stem}/{Path(row['File Name']).stem}"] = f"{time} / {attire}"
    return sessions


def clip_window(path, frame_size, source=GMDCSA24):
    """Every observation of the clip's main track (the track with the most poses; both datasets show one person)."""
    clip = json.loads(gzip.open(POSES / source / f"{path}.json.gz").read())
    tracks = Counter(pose[0] for frame in clip["frames"] for pose in frame["poses"] if pose[0] is not None)
    if not tracks:
        return None
    track = tracks.most_common(1)[0][0]
    buffer = motion.MotionBuffer(frame_size, keep=float("inf"))
    for frame in clip["frames"]:
        pose = next((pose for pose in frame["poses"] if pose[0] == track), None)
        if pose is not None:
            buffer.add(frame["t"], pose[1], pose[2])
    return buffer.window()


def load(labels=ACTIONS + STATIC + OTHER, min_seconds=MIN_SECONDS, source=GMDCSA24):
    """Segments with these labels and at least min_seconds long, the whole-clip windows by clip, and the number of
    segments skipped as too short or unposed. Clips whose poses aren't cached yet are left out."""
    names = {row["id"]: row["label"] for row in csv.DictReader(open(LABELS / "label2id.csv"))}
    sizes = frame_sizes(source)
    windows, segments, skipped = {}, [], Counter()
    for row in csv.DictReader(open(LABELS / LABEL_FILES[source])):
        label = names[row["label"]]
        if label not in labels:
            continue
        path, start, end = row["path"], float(row["start"]), float(row["end"])
        if not (POSES / source / f"{path}.json.gz").exists():
            skipped["poses not cached"] += 1
            continue
        if path not in windows:
            windows[path] = clip_window(path, sizes[path], source)
        window = windows[path].between(start, end) if windows[path] is not None else None
        if end - start < min_seconds or window is None or len(window.times) < 3:
            skipped[label] += 1
            continue
        segments.append(Segment(path, row["subject"], label, start, end, window))
    return segments, windows, skipped
