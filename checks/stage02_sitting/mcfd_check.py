"""Stage 2 check on public footage: sitting time seen from eight ceiling-height cameras (MCFD).

    python checks/stage02_sitting/mcfd_check.py --check                    rescore the saved frames (no models or videos)
    .venv/bin/python checks/stage02_sitting/mcfd_check.py --run            run every clip through the pipeline, then score
    .venv/bin/python checks/stage02_sitting/mcfd_check.py --run chute18/cam1   only the named clips

mcfd_labels.json lists 24 clips of the Multiple Cameras Fall Dataset: chute14 (lies on a sofa, gets up, falls),
chute18 and chute21 (sits down, stands up, falls), each filmed by the room's eight wide-angle cameras near the ceiling.
It holds two public annotations of every clip, copied before any model ran. They disagree by up to about 1.5 s, so a
state counts only where both agree, and a transition spans both:

- seated: OmniFall sitting and MCFD sitting
- lying on the sofa: OmniFall lying and MCFD lying on a sofa
- lying on the floor: OmniFall fallen and MCFD lying on the ground
- upright: OmniFall walk or standing and MCFD walking or standing
- sit-down and stand-up: each annotation's movement into and out of the seated period, joined

A frame counts as sitting when any track's final label is sitting, and lasts until the next frame. The sitting timer
of a clip is every sitting interval that overlaps its seated span. It should start within 1 s of the sit-down span
and stop within 1 s of the stand-up span.

Each clip runs once through the committed saved-video pipeline (timer_check.run, which also records each pose's raw
label under the visible-lower-leg rule). That rule is scored on the same model outputs by replaying posture.py's
0.3-second hold and interval recorder on its raw labels. Replayed on the pipeline's own raw labels, they must
reproduce its final labels and intervals exactly. Videos are read from --videos-root (default: this checkout).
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
from home_tower.posture import SITTING, UNCLEAR, PostureHold, PostureIntervals  # noqa: E402
from home_tower.presence import LIVE_GAP_SECONDS  # noqa: E402

LABELS, FRAMES, RESULTS = HERE / "mcfd_labels.json", HERE / "mcfd_frames.json.gz", HERE / "mcfd_results.json"
RULES = {"current": 5, "lower_leg": 9}  # frame row column holding each rule's raw label
PIPELINE = RULES["current"]  # the column the pipeline's own hold and intervals were built from
STATES = {  # OmniFall labels, MCFD labels
    "seated": ({"sitting"}, {"sitting"}),
    "lying_on_sofa": ({"lying"}, {"lying on a sofa"}),
    "lying_on_floor": ({"fallen"}, {"lying on the ground"}),
    "upright": ({"walk", "standing"}, {"walking or standing"}),
}
MOVES = {"omnifall": ({"sit_down"}, {"stand_up"}), "mcfd": ({"moving down"}, {"moving up"})}
# Saved frame times are rounded to 0.1 ms and interval times to 1 ms, so an interval replayed from the saved times can
# differ from the pipeline's by one 1 ms step; the extra nanosecond absorbs floating-point error.
ROUNDING = .001 + 1e-9


def spans(segments, names):
    return [(start, end) for name, start, end in segments if name in names]


def agreed(clip, state):
    omnifall, mcfd = STATES[state]
    return [(max(a, c), min(b, d)) for a, b in spans(clip["omnifall"], omnifall)
            for c, d in spans(clip["mcfd"], mcfd) if min(b, d) > max(a, c)]


def transitions(clip, seated):
    """Each annotation's sit-down before, and stand-up after, its seated period that holds the agreed span."""
    found = {"sit_down": [], "stand_up": []}
    for source, (down, up) in MOVES.items():
        for start, end in spans(clip[source], {"sitting"}):
            if start < seated[1] and end > seated[0]:
                found["sit_down"] += [s for s in spans(clip[source], down) if abs(s[1] - start) <= .2] or [(start, start)]
                found["stand_up"] += [s for s in spans(clip[source], up) if abs(s[0] - end) <= .2] or [(end, end)]
    return {kind: (min(a for a, _ in found[kind]), max(b for _, b in found[kind])) for kind in found}


def inside(t, intervals):
    return any(start <= t < end for start, end in intervals)


def outside_by(t, window):
    """Seconds before (negative) or after the window; 0 inside it."""
    if t is None:
        return None
    return round(t - window[0] if t < window[0] else t - window[1] if t > window[1] else 0.0, 3)


def replay(saved, column):
    """Every frame's final labels and every track's intervals, from one column of raw labels, through posture.py."""
    fps, last = saved["fps"], None
    hold, recorder, finals = PostureHold(fps), PostureIntervals(), []
    for index, frame in enumerate(saved["frames"]):
        if last is not None and frame["t"] - last > max(LIVE_GAP_SECONDS, 2 / fps):
            recorder.close()
        final = hold.update({row[4]: row[column] or UNCLEAR for row in frame["people"] if row[4] is not None}, index)
        recorder.observe(final, frame["t"])
        finals.append(final)
        last = frame["t"]
    recorder.close(last + 1 / fps)
    return finals, recorder.report()


def same_intervals(report, recorded):
    rows = {str(track): [(i["posture"], i["start_seconds"], i["end_seconds"]) for i in entry["intervals"]]
            for track, entry in report.items()}
    saved = {track: [(i["posture"], i["start_seconds"], i["end_seconds"]) for i in entry["intervals"]]
             for track, entry in recorded.items()}
    return rows.keys() == saved.keys() and all(
        len(rows[track]) == len(saved[track]) and all(
            a == b and abs(s - t) <= ROUNDING and abs(e - f) <= ROUNDING for (a, s, e), (b, t, f) in zip(rows[track], saved[track]))
        for track in rows)


def score_clip(clip, saved, rules=RULES):
    frames = saved["frames"]
    times = [frame["t"] for frame in frames]
    durations = [b - a for a, b in zip(times, times[1:])] + [1 / saved["fps"]]
    states = {state: agreed(clip, state) for state in STATES}
    seated = states["seated"][0] if states["seated"] else None
    windows = transitions(clip, seated) if seated else {}
    result = {"spans": {state: [[round(a, 3), round(b, 3)] for a, b in found] for state, found in states.items() if found},
              "transitions": {kind: [round(a, 3), round(b, 3)] for kind, (a, b) in windows.items()}}
    consistent = True
    for rule, column in rules.items():
        finals, report = replay(saved, column)
        if column == PIPELINE:
            consistent = same_intervals(report, saved["sitting_time_by_track_id"]) and all(
                final.get(row[4]) == row[6] for final, frame in zip(finals, frames) for row in frame["people"]
                if row[4] is not None)
        sitting = [SITTING in final.values() for final in finals]
        entry = {state: {"seconds": round(sum(d for t, d in zip(times, durations) if inside(t, found)), 3),
                         "sitting_seconds": round(sum(d for t, d, s in zip(times, durations, sitting)
                                                      if s and inside(t, found)), 3)}
                 for state, found in states.items() if found}
        if seated:
            timer = sorted((i["start_seconds"], i["end_seconds"]) for track in report.values() for i in track["intervals"]
                           if i["posture"] == SITTING and i["start_seconds"] < seated[1] and i["end_seconds"] > seated[0])
            start, stop = (timer[0][0], max(end for _, end in timer)) if timer else (None, None)
            entry["timer"] = {"intervals": len(timer), "starts": start, "start_outside_sit_down_by": outside_by(start, windows["sit_down"]),
                              "stops": stop, "stop_outside_stand_up_by": outside_by(stop, windows["stand_up"])}
            missed = {}
            for frame, final, t, duration in zip(frames, finals, times, durations):
                if not inside(t, [seated]):
                    continue
                rows = [row[:5] + [row[column] or UNCLEAR, final.get(row[4]), row[7]] for row in frame["people"]]
                step = min((timer_check.status(row) for row in rows), key=lambda value: value != SITTING) \
                    if rows else "detection: no person box"
                if step != SITTING:
                    missed[step] = missed.get(step, 0.0) + duration
            entry["missed_seated_seconds_by_first_failing_step"] = {step: round(value, 3) for step, value in sorted(missed.items())}
        result[rule] = entry
    return result, consistent


def passed(error):
    return error is not None and abs(error) <= timer_check.TOLERANCE


def summarize(clips, rules=RULES):
    """Totals by camera across the scenarios, and over every camera, for each rule."""
    groups = {}
    for name, result in clips.items():
        for key in (name.split("/")[1], "all"):
            for rule in rules:
                total = groups.setdefault(key, {}).setdefault(rule, {
                    "seated_seconds": 0.0, "sitting_seconds_while_seated": 0.0, "sit_downs": 0, "timer_starts_within_1s": 0,
                    "stand_ups": 0, "timer_stops_within_1s": 0, "lying_on_sofa_seconds": 0.0, "sitting_seconds_while_lying_on_sofa": 0.0,
                    "lying_on_floor_seconds": 0.0, "sitting_seconds_while_lying_on_floor": 0.0,
                    "upright_seconds": 0.0, "sitting_seconds_while_upright": 0.0})
                entry = result[rule]
                for state in STATES:
                    if state in entry:
                        total[f"{state}_seconds"] += entry[state]["seconds"]
                        total[f"sitting_seconds_while_{state}"] += entry[state]["sitting_seconds"]
                if "timer" in entry:
                    total["sit_downs"] += 1
                    total["stand_ups"] += 1
                    total["timer_starts_within_1s"] += passed(entry["timer"]["start_outside_sit_down_by"])
                    total["timer_stops_within_1s"] += passed(entry["timer"]["stop_outside_stand_up_by"])
    return {key: {rule: {name: round(value, 3) for name, value in total.items()} for rule, total in rules.items()}
            for key, rules in groups.items()}


def score(labels, saved, rules=RULES):
    clips, consistent, mismatches = {}, True, 0
    for name, clip in labels["clips"].items():
        if name in saved:
            clips[name], ok = score_clip(clip, saved[name], rules)
            consistent &= ok
            mismatches += saved[name]["pose_box_mismatches"]
    return {"replayed_hold_and_intervals_match_the_pipeline": consistent, "pose_box_mismatches": mismatches,
            "clips_scored": len(clips), "by_camera": summarize(clips, rules), "clips": clips}


def report(result):
    def share(part, whole):
        return f"{part:5.1f}/{whole:5.1f} s" if whole else "      -      "
    print(f"{result['clips_scored']} clips; replayed hold and intervals match the pipeline: "
          f"{result['replayed_hold_and_intervals_match_the_pipeline']}; pose/box pairing mismatches: {result['pose_box_mismatches']}")
    print("camera | rule      | sitting while seated | starts ok | stops ok | sitting while lying on sofa | on floor | while upright")
    for key in sorted(result["by_camera"], key=lambda k: (k == "all", k)):
        for rule, t in result["by_camera"][key].items():
            print(f"{key:6} | {rule:9} | {share(t['sitting_seconds_while_seated'], t['seated_seconds']):>20} | "
                  f"{t['timer_starts_within_1s']} of {t['sit_downs']:<4} | {t['timer_stops_within_1s']} of {t['stand_ups']:<3} | "
                  f"{share(t['sitting_seconds_while_lying_on_sofa'], t['lying_on_sofa_seconds']):>27} | "
                  f"{share(t['sitting_seconds_while_lying_on_floor'], t['lying_on_floor_seconds'])} | "
                  f"{share(t['sitting_seconds_while_upright'], t['upright_seconds'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("clips", nargs="*", help="with --run, only these clips (for example chute18/cam1)")
    parser.add_argument("--videos-root", type=Path, default=HERE.parents[1])
    parser.add_argument("--output", type=Path, help="with --run, keep the annotated videos and reports here")
    args = parser.parse_args()
    labels = json.loads(LABELS.read_text())
    saved = json.loads(gzip.open(FRAMES, "rt").read()) if FRAMES.exists() else {}
    if args.run:
        for name in args.clips or labels["clips"]:
            if name not in labels["clips"]:
                parser.error(f"{name} is not in {LABELS.name}")
            if name in saved and not args.clips:
                continue  # resume: an earlier run already saved this clip
            with tempfile.TemporaryDirectory() as temporary:
                output = args.output / name.replace("/", "_") if args.output else Path(temporary)
                output.mkdir(parents=True, exist_ok=True)
                saved[name] = timer_check.run({"clip": labels["clips"][name]}, args.videos_root, output)
            with gzip.GzipFile(FRAMES, "wb", mtime=0) as target:
                target.write(json.dumps(dict(sorted(saved.items())), separators=(",", ":")).encode())
            print(f"{name}: saved", flush=True)
    result = score(labels, saved)
    report(result)
    if args.run:
        RESULTS.write_text(json.dumps(result, indent=1) + "\n")
    else:
        same = result == json.loads(RESULTS.read_text())
        print(f"{RESULTS.name} {'matches' if same else 'DIFFERS'}")
        sys.exit(not same)


if __name__ == "__main__":
    main()
