"""Stage 3 attribution check: do track segments ever hold two people, and how much of a person does one cover?

    python checks/stage03_profiles/attribution_check.py --run      run the pipeline on the labeled Mixkit clips, then score
    python checks/stage03_profiles/attribution_check.py --check    rescore the saved frames (no models) and compare

--run passes each clip in labels.json through compare_video.compare with pipeline=True, as committed, and saves every
frame's person boxes and track IDs with the report's track_segments in frames.json.gz. The Pexels clip and the 160
GMDCSA24 clips reuse the frames saved by the Stage 2 checks. Scoring replays household.TrackSegments on the saved
boxes, so it can also try other rules without models; for the new clips it first checks that the replay reproduces
the pipeline's own segments.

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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from home_tower.household import TrackSegments  # noqa: E402

FRAMES = HERE / "frames.json.gz"
RESULTS = HERE / "results.json"
REUSED = {"pexels_4008311": ROOT / "checks/stage02_sitting/two_person_frames.json.gz"}
GMDCSA24 = ROOT / "checks/stage02_sitting/gmdcsa24_frames.json.gz"
MIN_TRACK_SECONDS = 5


def run(labels):
    from home_tower import compare_video as video

    saved = {}
    for name, clip in labels["clips"].items():
        if name in REUSED:
            continue
        path = ROOT / clip["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
            raise SystemExit(f"{path} is not the labeled file (sha256 differs)")
        frames, real_view = [], video.gated_pose_view

        def view(image, people, pose, track_ids, *rest):
            # Full precision, so that replaying the rule reproduces the pipeline's segments exactly.
            frames.append({"t": rest[-1], "people": [box + [track] for track, box in video.person_boxes(people, track_ids)]})
            return real_view(image, people, pose, track_ids, *rest)

        video.gated_pose_view = view
        try:
            with tempfile.TemporaryDirectory() as output:
                models = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
                video.compare(path, Path(output), models, pipeline=True)
                report = json.loads((Path(output) / f"{path.stem}_scores.json").read_text())
        finally:
            video.gated_pose_view = real_view
        saved[name] = {"fps": report["fps"], "frames": frames, "track_segments": report["track_segments"]}
        print(f"{name}: {len(frames)} frames, {len(report['track_segments'])} segments", flush=True)
    with gzip.open(FRAMES, "wt") as file:
        json.dump({"format": "per clip: fps; frames [{t seconds, people [[x1, y1, x2, y2, track id or null]]}]; "
                             "track_segments as the pipeline reported them", "clips": saved}, file)


def load_frames():
    clips = json.load(gzip.open(FRAMES))["clips"] if FRAMES.exists() else {}
    for name, path in REUSED.items():
        data = json.load(gzip.open(path))
        clips[name] = {"fps": data["fps"], "frames": [{"t": f["t"], "people": [row[:5] for row in f["people"]]}
                                                      for f in data["frames"]]}
    return clips


def replay(clip):
    """Each frame's {track: segment} and the closed segments, from the saved boxes. A frame belongs to a segment when
    its time lies inside the segment's final span, since a segment can be ended back-dated after the frame."""
    recorder = TrackSegments()
    for frame in clip["frames"]:
        recorder.observe([(row[4], row[:4]) for row in frame["people"]], frame["t"])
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
    gmdcsa24 = json.load(gzip.open(GMDCSA24))
    summary = defaultdict(lambda: [0, 0.0, 0.0, 0])
    for key, clip in gmdcsa24.items():
        tracked, largest, count = score_single_person(clip)
        group = summary["ADL" if "/ADL/" in key else "Fall"]
        group[0] += 1
        group[1] += tracked
        group[2] += largest
        group[3] += count
    results["gmdcsa24"] = {group: {"clips": clips, "tracked_seconds": round(tracked, 2),
                                   "largest_segment_seconds": round(largest, 2), "segments": count}
                           for group, (clips, tracked, largest, count) in sorted(summary.items())}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    labels = json.loads((HERE / "labels.json").read_text())
    if args.run:
        run(labels)
        results = score(labels)
        RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    else:
        results = score(labels)
        if results != json.loads(RESULTS.read_text()):
            raise SystemExit("Scores differ from results.json")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
