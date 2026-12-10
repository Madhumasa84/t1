"""Record every pose the saved-video pipeline passes to estimate_posture, so posture rules can be studied without models.

    .venv/bin/python checks/stage02_sitting/pose_cache.py gmdcsa24_labels.json                   every clip (resumes)
    .venv/bin/python checks/stage02_sitting/pose_cache.py gmdcsa24_labels.json Subject_2/ADL/09  only the named clips

LABELS is a file in this folder (or a path) holding a table of clips with path and sha256, either under "clips"
(mcfd_labels.json, gmdcsa24_labels.json) or as the whole file (clips.json, local_clips.json). Each clip runs through
the committed pipeline via timer_check.run, which already observes it; this script adds one more observer, of
estimate_posture's input. Every frame records each estimated pose's track ID (paired with the person box by best
overlap, as timer_check does), pose box, 17 COCO joints (x, y, confidence) and the label estimate_posture returned.
Files go to pipeline_results/poses/NAME/CLIP.json.gz, outside the repository; NAME defaults to the file's stem
without "_labels". When the clip's frames are saved beside LABELS (as *_frames.json.gz), the run must reproduce them
exactly, and the file says whether it did.
"""

import argparse
import gzip
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import timer_check  # noqa: E402

CACHE = HERE.parents[1] / "pipeline_results" / "poses"


def record(clip, videos_root):
    from home_tower import compare_video as video

    frames, calls = [], []
    real_estimate, real_view = video.estimate_posture, video.gated_pose_view

    def estimate(joints, box):
        label = real_estimate(joints, box)
        calls.append((list(box), joints, label))
        return label

    def view(image, people, pose, track_ids, *rest):
        calls.clear()
        result = real_view(image, people, pose, track_ids, *rest)
        boxes = people.boxes.xyxy.tolist()
        # timer_check estimates every pose twice: the pipeline's own call, then the visible-lower-leg variant with the
        # same box. Keep the first of each pair.
        assert len(calls) % 2 == 0 and all(calls[i][0] == calls[i + 1][0] for i in range(0, len(calls), 2))
        poses = []
        for box, joints, label in calls[::2]:
            index = max(range(len(boxes)), key=lambda i: timer_check.iou(boxes[i], box))
            poses.append([track_ids.get(index), [round(value, 2) for value in box],
                          [[round(x, 2), round(y, 2), round(c, 3)] for x, y, c in joints], label])
        frames.append({"t": round(rest[-1], 4), "poses": poses})
        return result

    video.estimate_posture, video.gated_pose_view = estimate, view
    try:
        with tempfile.TemporaryDirectory() as output:
            observed = timer_check.run({"clip": clip}, videos_root, Path(output))
    finally:
        video.estimate_posture, video.gated_pose_view = real_estimate, real_view
    return {"format": "per frame: t seconds; poses [[track id or null, pose box x1 y1 x2 y2, 17 COCO joints [x, y, "
                      "confidence], label from estimate_posture]]", "fps": observed["fps"], "frames": frames}, observed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", help="file with a table of clips, in checks/stage02_sitting or given as a path")
    parser.add_argument("clips", nargs="*")
    parser.add_argument("--name", help="cache folder name (default: the file's stem without _labels)")
    parser.add_argument("--videos-root", type=Path, default=HERE.parents[1])
    args = parser.parse_args()
    labels_path = HERE / args.labels
    table = json.loads(labels_path.read_text())
    labels = {name: clip for name, clip in table.get("clips", table).items() if isinstance(clip, dict) and "path" in clip}
    frames_path = labels_path.with_name(labels_path.name.replace("_labels.json", "_frames.json.gz"))
    saved = json.loads(gzip.open(frames_path, "rt").read()) \
        if labels_path.name.endswith("_labels.json") and frames_path.exists() else {}
    folder = CACHE / (args.name or labels_path.stem.replace("_labels", ""))
    for name in args.clips or labels:
        target = folder / f"{name}.json.gz"
        if target.exists() and not args.clips:
            continue
        poses, observed = record(labels[name], args.videos_root)
        if name in saved:
            poses["reproduces_saved_frames"] = observed["frames"] == saved[name]["frames"]
        target.parent.mkdir(parents=True, exist_ok=True)
        with gzip.GzipFile(target, "wb", mtime=0) as file:
            file.write(json.dumps(poses, separators=(",", ":")).encode())
        print(f"{name}: {sum(len(f['poses']) for f in poses['frames'])} poses; reproduces saved frames: "
              f"{poses.get('reproduces_saved_frames')}", flush=True)


if __name__ == "__main__":
    main()
