"""Stage 3 attribution check: do track segments ever hold two people, and how much of a person does one cover?

    python stage3_checks/attribution_check.py --run              run the pipeline on the labeled clips, then score
    python stage3_checks/attribution_check.py --run-gmdcsa24     run it on the 160 GMDCSA24 clips, then score
    python stage3_checks/attribution_check.py --check            rescore the saved frames (no models) and compare

--run passes each clip in labels.json through compare_video.compare with pipeline=True, as committed, and saves what
household.TrackSegments received at every frame (person boxes, track IDs, and the tracks whose box holds a second
body) with the report's track_segments in frames.json.gz. GMDCSA24 reuses the boxes saved by the Stage 2 check:
--run-gmdcsa24 reruns the pipeline on those clips, stops if any box or track ID differs from them, and keeps only the
frames that had a box holding a second body, in gmdcsa24_shared.json.gz. Scoring replays TrackSegments on the saved
observations, so it can also try other rules without models; it first checks that the replay reproduces the
pipeline's own segments where they were saved.

Purity: labels.json says, at each moment it can, which box belongs to whom. A segment whose boxes belong to two
people could give one person's time to the other, whatever an adult assigns. Coverage: of the time a person's box is
tracked inside an order interval, the share in their single largest segment, which is what one assignment covers.
GMDCSA24 shows one person per clip, so every box there is that person; it measures coverage only.
"""

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from home_tower.household import TrackSegments  # noqa: E402

FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"
GMDCSA24 = ROOT / "stage2_checks/gmdcsa24_frames.json.gz"
GMDCSA24_LABELS = ROOT / "stage2_checks/gmdcsa24_labels.json"
GMDCSA24_SHARED = HERE / "gmdcsa24_shared.json.gz"
MIN_TRACK_SECONDS = 5
MODELS = []  # loaded once per process


def observed(path):
    """Run the committed pipeline on one video. Returns its report and what TrackSegments received at every frame:
    [{t, people [[x1, y1, x2, y2, track id or null]], shared [track IDs]}], at full precision so that replaying the
    rule reproduces the pipeline's segments exactly."""
    from home_tower import compare_video as video

    frames = []

    class Recorded(TrackSegments):
        def observe(self, boxes, now, shared=()):
            frames.append({"t": now, "people": [list(box) + [track] for track, box in boxes], "shared": sorted(shared)})
            return super().observe(boxes, now, shared)

    if not MODELS:
        MODELS.extend(video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1])))
    real = video.TrackSegments
    video.TrackSegments = Recorded
    try:
        with tempfile.TemporaryDirectory() as output:
            video.compare(path, Path(output), MODELS, pipeline=True)
            report = json.loads((Path(output) / f"{path.stem}_scores.json").read_text())
    finally:
        video.TrackSegments = real
    return report, frames


def checked_path(clip):
    path = ROOT / clip["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
        raise SystemExit(f"{path} is not the labeled file (sha256 differs)")
    return path


def run(labels):
    saved = {}
    for name, clip in labels["clips"].items():
        report, frames = observed(checked_path(clip))
        saved[name] = {"fps": report["fps"], "frames": frames, "track_segments": report["track_segments"]}
        print(f"{name}: {len(frames)} frames, {len(report['track_segments'])} segments", flush=True)
    with gzip.open(FRAMES, "wt") as file:
        json.dump({"format": "per clip: fps; frames [{t seconds, people [[x1, y1, x2, y2, track id or null]], shared "
                             "[tracks whose box holds a second body]}]; track_segments as the pipeline reported them",
                   "clips": saved}, file)


def run_gmdcsa24():
    """One clip at a time, at ultralytics' default thread count, as the Stage 2 check ran: another thread count changes
    the models' arithmetic slightly, enough to move a box by 0.1 pixel, and parallel runs at the default count
    oversubscribe the cores many times over."""
    clips = json.loads(GMDCSA24_LABELS.read_text())["clips"]
    stage2 = json.load(gzip.open(GMDCSA24))
    shared = {}
    for done, (key, clip) in enumerate(clips.items(), 1):
        _, frames = observed(checked_path(clip))
        rounded = [(round(frame["t"], 4), [[round(value, 1) for value in row[:4]] + [row[4]] for row in frame["people"]])
                   for frame in frames]
        if rounded != [(frame["t"], [row[:5] for row in frame["people"]]) for frame in stage2[key]["frames"]]:
            raise SystemExit(f"The pipeline's boxes or track IDs differ from the Stage 2 frames in {key}; nothing saved")
        shared[key] = [[index, frame["shared"]] for index, frame in enumerate(frames) if frame["shared"]]
        print(f"{done}/{len(clips)} {key}: {len(shared[key])} frames with a second body", flush=True)
    with gzip.open(GMDCSA24_SHARED, "wt") as file:
        json.dump({"format": "per clip: [[frame index, [tracks whose box holds a second body]]] for the frames that had "
                             "any; the boxes are those of stage2_checks/gmdcsa24_frames.json.gz", "clips": shared}, file)


def load_frames():
    return json.load(gzip.open(FRAMES))["clips"] if FRAMES.exists() else {}


def load_gmdcsa24():
    clips = json.load(gzip.open(GMDCSA24))
    for key, frames in json.load(gzip.open(GMDCSA24_SHARED))["clips"].items():
        for index, tracks in frames:
            clips[key]["frames"][index]["shared"] = tracks
    return clips


def replay(clip):
    """Each frame's {track: segment} and the closed segments, from the saved observations. A frame belongs to a segment
    when its time lies inside the segment's final span, since a segment can be ended back-dated after the frame."""
    recorder = TrackSegments()
    for frame in clip["frames"]:
        recorder.observe([(row[4], row[:4]) for row in frame["people"]], frame["t"], frame.get("shared", ()))
    recorder.close(clip["frames"][-1]["t"] + 1 / clip["fps"])
    spans = defaultdict(list)
    for segment, track, start, end, _ in recorder.segments:
        spans[track].append((start, end, segment))
    per_frame = [{row[4]: segment for row in frame["people"] if row[4] is not None
                  for start, end, segment in spans[row[4]] if start <= frame["t"] < end}
                 for frame in clip["frames"]]
    return per_frame, recorder.report()


def durations(clip):
    times = [frame["t"] for frame in clip["frames"]]
    return [later - earlier for earlier, later in zip(times, times[1:])] + [1 / clip["fps"]]


def owners(frame, label):
    """{box index: person} where the identity rule applies, else {}."""
    for start, end, people in label["order"]:
        if start <= frame["t"] < end:
            if len(frame["people"]) != len(people):
                return {}
            key = (lambda row: (row[0] + row[2]) / 2) if label["order_by"] == "x" else (lambda row: row[1])
            ranked = sorted(range(len(people)), key=lambda index: key(frame["people"][index]))
            return dict(zip(ranked, people))
    return {}


def score_clip(clip, label):
    per_frame, segments = replay(clip)
    holders = defaultdict(dict)  # segment -> {person: seconds}
    tracked = defaultdict(float)  # person -> seconds with a tracked box
    in_segment = defaultdict(lambda: defaultdict(float))  # person -> segment -> seconds
    scored = 0.0
    for frame, current, seconds in zip(clip["frames"], per_frame, durations(clip)):
        given = owners(frame, label) if label else {}
        scored += seconds * bool(given)
        for index, person in given.items():
            track = frame["people"][index][4]
            if track is None:
                continue
            tracked[person] += seconds
            if track in current:
                segment = current[track]
                holders[segment][person] = holders[segment].get(person, 0) + seconds
                in_segment[person][segment] += seconds
    mixed = {segment: people for segment, people in holders.items() if len(people) > 1}
    result = {
        "segments": len(segments),
        "segments_ended_by": {reason: sum(s["ended_by"] == reason for s in segments)
                              for reason in ("crowded", "absent", "coverage")},
        "seconds_scored_for_identity": round(scored, 2),
        "frames_with_a_second_body": sum(bool(frame.get("shared")) for frame in clip["frames"]),
        "segments_holding_two_people": {str(segment): {person: round(seconds, 2) for person, seconds in people.items()}
                                        for segment, people in sorted(mixed.items())},
        "people": {person: {"tracked_seconds": round(tracked[person], 2),
                            "segments": len(in_segment[person]),
                            "largest_segment_seconds": round(max(in_segment[person].values(), default=0), 2)}
                   for person in sorted(tracked)},
    }
    if not label:
        # Unlabelled (the sofa): nobody moves seat, so each long-lived track is one person. Coverage per track.
        by_track, largest = defaultdict(float), defaultdict(lambda: defaultdict(float))
        for frame, current, seconds in zip(clip["frames"], per_frame, durations(clip)):
            for row in frame["people"]:
                if row[4] is not None:
                    by_track[row[4]] += seconds
                    if row[4] in current:
                        largest[row[4]][current[row[4]]] += seconds
        long_lived = [track for track in by_track if by_track[track] >= MIN_TRACK_SECONDS]
        result["tracks_over_5_seconds"] = {
            "tracks": len(long_lived), "tracked_seconds": round(sum(by_track[t] for t in long_lived), 2),
            "largest_segment_seconds": round(sum(max(largest[t].values(), default=0) for t in long_lived), 2)}
    return result, segments


def score_single_person(clip):
    """GMDCSA24: one person per clip, so each track is that person. Coverage of the largest segment."""
    per_frame, segments = replay(clip)
    tracked, in_segment = 0.0, defaultdict(float)
    for frame, current, seconds in zip(clip["frames"], per_frame, durations(clip)):
        if any(row[4] is not None for row in frame["people"]):
            tracked += seconds
            for segment in set(current.values()):
                in_segment[segment] += seconds
    return tracked, max(in_segment.values(), default=0.0), len(segments)


def score(labels):
    results = {"clips": {}}
    for name, clip in load_frames().items():
        label = labels["clips"][name]
        result, segments = score_clip(clip, label if label["order"] else None)
        if "track_segments" in clip:
            result["replay_matches_pipeline"] = segments == clip["track_segments"]
        results["clips"][name] = result
    totals = defaultdict(float)
    for clip_result in results["clips"].values():
        for person in clip_result["people"].values():
            totals["tracked"] += person["tracked_seconds"]
            totals["largest"] += person["largest_segment_seconds"]
    results["labeled_clips"] = {
        "segments_holding_two_people": sum(len(r["segments_holding_two_people"]) for r in results["clips"].values()),
        "tracked_seconds": round(totals["tracked"], 2),
        "largest_segment_seconds": round(totals["largest"], 2),
    }
    gmdcsa24 = load_gmdcsa24()
    summary = defaultdict(lambda: [0, 0.0, 0.0, 0, 0])
    for key, clip in gmdcsa24.items():
        tracked, largest, count = score_single_person(clip)
        group = summary["ADL" if "/ADL/" in key else "Fall"]
        group[0] += 1
        group[1] += tracked
        group[2] += largest
        group[3] += count
        group[4] += sum(bool(frame.get("shared")) for frame in clip["frames"])
    results["gmdcsa24"] = {group: {"clips": clips, "tracked_seconds": round(tracked, 2),
                                   "largest_segment_seconds": round(largest, 2), "segments": count,
                                   "frames_with_a_second_body": second}
                           for group, (clips, tracked, largest, count, second) in sorted(summary.items())}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true")
    action.add_argument("--run-gmdcsa24", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    labels = json.loads((HERE / "labels.json").read_text())
    if args.run or args.run_gmdcsa24:
        if args.run:
            run(labels)
        else:
            run_gmdcsa24()
        results = score(labels)
        RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    else:
        results = score(labels)
        if results != json.loads(RESULTS.read_text()):
            raise SystemExit("Scores differ from results.json")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
