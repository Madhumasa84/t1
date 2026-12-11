"""Labelled movement segments of real pipeline poses, for the action-learning evaluation.

Poses are the YOLO11n-pose joints the saved-video pipeline matched to each tracked person on the 160 GMDCSA24 clips
(4 people, each clip a separate recording), cached by checks/stage02_sitting/pose_cache.py in
pipeline_results/poses/gmdcsa24. Labels are OmniFall's temporal labels for GMDCSA24 (CC BY-NC-SA 4.0), read from
videos/stage2-public/omnifall/labels. Neither is in Git; both stay on this machine.
"""

import csv
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from home_tower import motion  # noqa: E402

POSES = ROOT / "pipeline_results" / "poses" / "gmdcsa24"
LABELS = ROOT / "videos" / "stage2-public" / "omnifall" / "labels"
FRAMES = ROOT / "checks" / "stage02_sitting" / "gmdcsa24_frames.json.gz"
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


def clip_window(path, frame_size):
    """Every observation of the clip's main track (the track with the most poses; GMDCSA24 shows one person)."""
    clip = json.loads(gzip.open(POSES / f"{path}.json.gz").read())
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


def load(labels=ACTIONS + STATIC + OTHER, min_seconds=MIN_SECONDS):
    """Segments with these labels and at least min_seconds long, and the number skipped as too short or unposed."""
    names = {row["id"]: row["label"] for row in csv.DictReader(open(LABELS / "label2id.csv"))}
    sizes = {path: (clip["frames"][0]["width"], clip["frames"][0]["height"])
             for path, clip in json.loads(gzip.open(FRAMES).read()).items()}
    windows, segments, skipped = {}, [], Counter()
    for row in csv.DictReader(open(LABELS / "GMDCSA24.csv")):
        label = names[row["label"]]
        if label not in labels:
            continue
        path, start, end = row["path"], float(row["start"]), float(row["end"])
        if path not in windows:
            windows[path] = clip_window(path, sizes[path])
        window = windows[path].between(start, end) if windows[path] is not None else None
        if end - start < min_seconds or window is None or len(window.times) < 3:
            skipped[label] += 1
            continue
        segments.append(Segment(path, row["subject"], label, start, end, window))
    return segments, windows, skipped
