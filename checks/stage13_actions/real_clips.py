"""Write the development data's labelled segments as clip sets the training pipeline reads (training/data.py).

    .venv/bin/python checks/stage13_actions/real_clips.py

One clip per labelled action or `other` segment of GMDCSA24 and CAUCAFall: the YOLO11n-pose joints the saved-video
pipeline produced (the same joints Home Tower reads), on the video's own frame grid, with confidence 0 where the person
had no pose. Subjects are "gmdcsa24:1" and "caucafall:7"; a GMDCSA24 session is a recording occasion (time of day and
clothing). The files go to pipeline_results/stage13_round3/, outside Git, like the poses they come from. MCFD is not
written: it is the third round's held-out set and is trained on by nothing.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "training")]
import dataset  # noqa: E402
import data  # noqa: E402  (training/data.py)

OUT = ROOT / "pipeline_results" / "stage13_round3"
LABELS = dataset.ACTIONS + dataset.OTHER


def on_grid(window, start, end, fps):
    """(F, 17, 2) pixels and (F, 17) confidences on the frame grid from start to end: the nearest observation within
    half a frame, else nothing (confidence 0)."""
    grid = np.arange(start, end + 1e-9, 1 / fps)
    keypoints, scores = np.zeros((len(grid), 17, 2), np.float32), np.zeros((len(grid), 17), np.float32)
    if len(window.times):
        nearest = np.abs(window.times[None, :] - grid[:, None]).argmin(axis=1)
        close = np.abs(window.times[nearest] - grid) <= .5 / fps
        joints = window.joints[nearest]
        posed = close & np.isfinite(joints[:, 0, 0])
        keypoints[posed] = joints[posed, :, :2]
        scores[posed] = joints[posed, :, 2]
    return keypoints, scores


def frame_rate(window):
    """The clip's frame rate from its own timestamps (GMDCSA24 has clips at about 15 and about 30)."""
    return float(1 / np.median(np.diff(window.times)))


def convert(source):
    segments, windows, _ = dataset.load(labels=LABELS, source=source)
    sessions = dataset.recording_sessions() if source == dataset.GMDCSA24 else {}
    keypoints, scores, labels, subjects, session_names, names, rates = [], [], [], [], [], [], []
    classes = [f"home:{label}" for label in LABELS]
    for segment in segments:
        fps = frame_rate(windows[segment.clip])
        k, s = on_grid(windows[segment.clip], segment.start, segment.end, fps)
        if (s > 0).any(axis=1).sum() < 3:
            continue
        keypoints.append(k)
        scores.append(s)
        labels.append(LABELS.index(segment.label))
        subjects.append(f"{source}:{segment.subject}")
        session_names.append(f"{source}:{segment.subject}:{sessions.get(segment.clip, 'one')}")
        names.append(f"{segment.clip}@{segment.start:.2f}")
        rates.append(fps)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{source}.npz"
    data.save(path, keypoints, scores, labels, classes, subjects, session_names, rates, names)
    print(f"{path}: {len(labels)} clips, {len(set(subjects))} people", flush=True)


if __name__ == "__main__":
    for source in (dataset.GMDCSA24, dataset.CAUCAFALL):
        convert(source)
