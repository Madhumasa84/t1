"""Stage 5 TV watch-time check across labeled Charades clips.

    python checks/stage05_tv/tv_check.py --run [--workers 3]   run the pipeline on labels.json, save frames.json.gz, then score
    python checks/stage05_tv/tv_check.py --check                 rescore saved frames.json.gz without models or videos
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import multiprocessing
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from home_tower.household import TrackSegments  # noqa: E402
from home_tower.presence import DEFAULT_GRACE, RoomPresence  # noqa: E402
from home_tower.tv import VIEWING_JOINTS, WATCHING, TvWatchTracker  # noqa: E402

LABELS = HERE / "labels.json"
FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"


def _viewer(track, box, joints):
    """Round a person to the precision frames.json.gz keeps, with only the joints the viewing direction reads."""
    joints = None if joints is None else [[round(x, 1), round(y, 1), round(conf, 3)]
                                          for x, y, conf in joints[:VIEWING_JOINTS]]
    return [track, [round(float(v), 1) for v in box], joints]


def _worker_process_clip(item):
    name, clip, threads = item
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    import cv2
    import numpy as np
    import torch
    torch.set_num_threads(threads)
    from home_tower import compare_video as video
    from home_tower.tv import filter_screen_people

    global _WORKER_MODELS
    if "_WORKER_MODELS" not in globals():
        _WORKER_MODELS = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
        # A model's first prediction resets torch to up to 8 threads. Warm both up, then restore this worker's
        # share, or parallel workers oversubscribe the CPU and spin.
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        for _, model, class_ids in _WORKER_MODELS:
            video.predict_frame(model, blank, class_ids, video.DETECTION_CONFIDENCE)
        torch.set_num_threads(threads)
    (_, det_model, obj_cls), (_, pose_model, pose_cls) = _WORKER_MODELS

    path = ROOT / clip["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
        raise ValueError(f"{path} sha256 does not match labels.json")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    tracker = video.new_tracker()
    tv_tracker = TvWatchTracker()
    segments = TrackSegments()
    presence = RoomPresence(DEFAULT_GRACE)
    presence_events = []

    frames = []
    frame_index = 0
    last_ts = -1.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, 4)
            if not (ts >= 0) or (frame_index and ts <= last_ts):
                ts = round(last_ts + 1.0 / fps, 4) if frame_index else 0.0
            last_ts = ts

            h, w = frame.shape[:2]
            rw, rh = 640, max(2, 2 * round(h * 640 / w / 2))
            resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)

            det = video.predict_frame(det_model, resized, obj_cls, tracker.args.track_low_thresh)
            active_tv = tv_tracker.active_tv_box(rw, rh)
            det = filter_screen_people(det, active_tv)
            strong = det[det.boxes.conf >= video.DETECTION_CONFIDENCE]
            tv_boxes = video.tv_boxes(strong)

            people, track_ids = video.track_people(resized, det, tracker)
            boxes = video.person_boxes(people, track_ids)
            segments.observe(boxes, ts)
            prev_presence = presence.state
            presence.observe(len(people), ts)
            if presence.state != prev_presence:
                presence_events.append({"seconds": round(ts, 3), "state": presence.state})

            if len(people):
                pose = video.predict_frame(pose_model, resized, pose_cls, video.DETECTION_CONFIDENCE)
                pj = video.matched_joints(people, pose, track_ids)
            else:
                pj = []
            # Rounded viewers feed both the tracker and frames.json.gz, so --check replays the same numbers.
            pj = [_viewer(track, box, joints) for track, box, joints in pj]

            tv_tracker.observe(resized, pj, tv_boxes, ts)
            tv_box = tv_tracker.last_tv_box
            frames.append({
                "t": ts,
                "tv_box": list(tv_box) if tv_box is not None else None,
                "screen": tv_tracker.last_screen_features,
                "people": pj,
            })
            frame_index += 1
    finally:
        cap.release()

    end_ts = last_ts + 1.0 / fps if frame_index else 0.0
    tv_tracker.close(end_ts)
    segments.close(end_ts)
    return name, {
        "sha256": clip["sha256"],
        "fps": fps,
        "frames": frames,
        "tv_report": tv_tracker.report(),
        "track_segments": segments.report(),
        "presence_events": presence_events,
    }


def _save_frames(labels, saved):
    ordered = {name: saved[name] for name in labels["clips"] if name in saved}
    tmp = FRAMES.with_suffix(".gz.tmp")
    with gzip.open(tmp, "wt") as file:
        json.dump({
            "format": "per clip: sha256, fps, frames [{t, tv_box, screen (screen_features or null), "
                      "people [[track_id, box, joints 0-6]]}], tv_report, track_segments, presence_events",
            "clips": ordered,
        }, file, separators=(",", ":"))
    tmp.replace(FRAMES)
    return ordered


def run(labels, workers=1, only=None, resume=False):
    saved = json.load(gzip.open(FRAMES))["clips"] if FRAMES.exists() and (only or resume) else {}
    items = []
    for name, clip in labels["clips"].items():
        if only is not None and name not in only:
            continue
        if resume and name in saved and saved[name].get("sha256") == clip["sha256"]:
            continue
        items.append((name, clip, max(1, (os.cpu_count() or 2) // workers)))
    items.sort(key=lambda item: item[1]["length_seconds"])
    print(f"Running {len(items)} clips with {workers} workers (cached={len(saved)})...", flush=True)
    if not items:
        return
    if workers == 1:
        for done_idx, item in enumerate(items, 1):
            name, data = _worker_process_clip(item)
            saved[name] = data
            rep = data["tv_report"]
            w_sec = round(sum(v["watching_seconds"] for v in rep["watch_time_by_track_id"].values()), 2)
            u_sec = round(sum(v["uncertain_seconds"] for v in rep["watch_time_by_track_id"].values()), 2)
            print(f"[{done_idx:2d}/{len(items)}] {name}: {len(data['frames'])} fr | "
                  f"scr={rep['screen_state_frames']} | watch={w_sec}s unc={u_sec}s", flush=True)
            if done_idx % 2 == 0:
                _save_frames(labels, saved)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = {pool.submit(_worker_process_clip, item): item[0] for item in items}
            for done_idx, future in enumerate(as_completed(futures), 1):
                name, data = future.result()
                saved[name] = data
                rep = data["tv_report"]
                w_sec = round(sum(v["watching_seconds"] for v in rep["watch_time_by_track_id"].values()), 2)
                u_sec = round(sum(v["uncertain_seconds"] for v in rep["watch_time_by_track_id"].values()), 2)
                print(f"[{done_idx:2d}/{len(items)}] {name}: {len(data['frames'])} fr | "
                      f"scr={rep['screen_state_frames']} | watch={w_sec}s unc={u_sec}s", flush=True)
                if done_idx % 5 == 0:
                    _save_frames(labels, saved)
    ordered = _save_frames(labels, saved)
    print(f"Saved {len(ordered)} clips to {FRAMES}", flush=True)


def replay_tv(clip):
    """Replay the tracker's screen reading, viewing direction, smoothing, and intervals from saved frames."""
    tracker = TvWatchTracker()
    for frame in clip["frames"]:
        tracker.update(frame["screen"], frame["tv_box"], frame["people"], frame["t"])
    tracker.close(clip["frames"][-1]["t"] + 1.0 / clip["fps"] if clip["frames"] else 0.0)
    return tracker.report()["watch_time_by_track_id"]


def _overlap_intervals(a_start, a_end, intervals):
    total = 0.0
    for b_start, b_end in intervals:
        s = max(a_start, b_start)
        e = min(a_end, b_end)
        if e > s:
            total += e - s
    return total


def score_clip(name, clip, label):
    replayed_tv = replay_tv(clip)
    # Verify replay parity with saved pipeline tv_report.
    expected_tv = {str(k): v for k, v in clip["tv_report"]["watch_time_by_track_id"].items()}
    got_tv = {str(k): v for k, v in replayed_tv.items()}
    replay_matches = (got_tv == expected_tv)

    # Replay TrackSegments and check attributed watch time inside valid segments.
    seg_rec = TrackSegments()
    for frame in clip["frames"]:
        seg_rec.observe([(p[0], p[1]) for p in frame["people"]], frame["t"])
    end_ts = clip["frames"][-1]["t"] + 1.0 / clip["fps"] if clip["frames"] else 0.0
    seg_rec.close(end_ts)

    gt_intervals = label["watch_intervals"]
    gt_seconds = round(sum(max(0.0, min(label["length_seconds"], e) - max(0.0, s)) for s, e in gt_intervals), 3)

    watching_seconds = 0.0
    uncertain_seconds = 0.0
    watching_in_gt = 0.0
    watching_outside_gt = 0.0
    for track_str, info in expected_tv.items():
        watching_seconds += info["watching_seconds"]
        uncertain_seconds += info["uncertain_seconds"]
        for iv in info["intervals"]:
            if iv["state"] == WATCHING:
                in_gt = _overlap_intervals(iv["start_seconds"], iv["end_seconds"], gt_intervals)
                watching_in_gt += in_gt
                watching_outside_gt += max(0.0, (iv["end_seconds"] - iv["start_seconds"]) - in_gt)

    # Check watch time covered by valid single-person segments.
    seg_watch_seconds = 0.0
    for _, seg_track, s_start, s_end, _ in seg_rec.segments:
        info = expected_tv.get(str(seg_track))
        if not info:
            continue
        for iv in info["intervals"]:
            if iv["state"] == WATCHING:
                s = max(s_start, iv["start_seconds"])
                e = min(s_end, iv["end_seconds"])
                if e > s:
                    seg_watch_seconds += e - s

    scr = clip["tv_report"]["screen_state_frames"]
    tv_visible = bool(scr.get("on") or scr.get("off") or scr.get("uncertain"))
    return {
        "category": label["category"],
        "scene": label["scene"],
        "length_seconds": label["length_seconds"],
        "tv_visible_frames": sum(scr.values()),
        "tv_visible": tv_visible,
        "screen_state_frames": scr,
        "gt_watch_seconds": gt_seconds,
        "watching_seconds": round(watching_seconds, 3),
        "uncertain_seconds": round(uncertain_seconds, 3),
        "watching_in_gt_seconds": round(watching_in_gt, 3),
        "watching_outside_gt_seconds": round(watching_outside_gt, 3),
        "segment_attributed_watch_seconds": round(seg_watch_seconds, 3),
        "replay_matches_pipeline": replay_matches,
    }


def score_all(labels, frames):
    per_clip = {}
    by_cat = defaultdict(lambda: {
        "clips": 0, "tv_visible_clips": 0, "gt_watch_seconds": 0.0,
        "watching_seconds": 0.0, "uncertain_seconds": 0.0,
        "watching_in_gt_seconds": 0.0, "watching_outside_gt_seconds": 0.0,
        "segment_attributed_watch_seconds": 0.0,
    })
    for name, label in labels["clips"].items():
        if name not in frames:
            continue
        res = score_clip(name, frames[name], label)
        per_clip[name] = res
        bucket = by_cat[label["category"]]
        bucket["clips"] += 1
        bucket["tv_visible_clips"] += int(res["tv_visible"])
        for k in ("gt_watch_seconds", "watching_seconds", "uncertain_seconds",
                  "watching_in_gt_seconds", "watching_outside_gt_seconds", "segment_attributed_watch_seconds"):
            bucket[k] = round(bucket[k] + res[k], 3)

    summary = {
        "total_clips": len(per_clip),
        "all_replays_match": all(c["replay_matches_pipeline"] for c in per_clip.values()),
        "by_category": dict(by_cat),
        "clips": per_clip,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clips", nargs="*", default=None)
    args = parser.parse_args()

    labels = json.loads(LABELS.read_text())
    if args.run:
        run(labels, workers=args.workers, only=set(args.clips) if args.clips else None, resume=args.resume)
    frames = json.load(gzip.open(FRAMES))["clips"]
    summary = score_all(labels, frames)
    if args.run:
        RESULTS.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2))
    if args.check:
        if not summary["all_replays_match"]:
            raise SystemExit("Replay mismatch detected")
        if RESULTS.exists():
            expected = json.loads(RESULTS.read_text())
            if summary != expected:
                raise SystemExit("results.json differs")
            print("results.json matches", flush=True)


if __name__ == "__main__":
    main()
