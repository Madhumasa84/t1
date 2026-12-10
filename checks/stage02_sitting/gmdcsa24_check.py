"""Stage 2 check on public footage: sitting time in GMDCSA24's home recordings.

    python checks/stage02_sitting/gmdcsa24_check.py --check                           rescore the saved frames (no models or videos)
    .venv/bin/python checks/stage02_sitting/gmdcsa24_check.py --run                   run every clip through the pipeline, then score
    .venv/bin/python checks/stage02_sitting/gmdcsa24_check.py --run Subject_2/ADL/09  only the named clips

gmdcsa24_labels.json lists the 160 videos of GMDCSA24: four people at home, each recording filmed by one fixed camera,
sitting on a bed, chair or the floor, lying on a bed, walking, exercising and falling, by day and night. It holds two
public annotations of every clip, copied before any model ran: OmniFall's segments and the dataset's own free-text
periods. The own periods are rounder and may overlap (Reading and Sitting), so each state is the union of its periods
in each annotation, and a state counts only where both agree:

- seated: own Sitting and OmniFall sitting or other. OmniFall calls sitting while doing something, such as reading,
  writing or drinking, other (LABELS.md: "any other activity"), so other is accepted where the own labels say Sitting.
  The midpoint frame of every seated span was looked at before any model ran; a clip whose other span did not show the
  person seated says why in other_is_not_seated, and only OmniFall sitting counts there
- lying: OmniFall lying and own Sleeping (uncovered; on a bed in all clips but one, which is on the floor)
- on the floor after a fall: OmniFall fallen and own Falling (which runs from the fall to the clip's end)
- upright: OmniFall walk or standing and own Walking or Standing

A seated span's timer start is scored only where OmniFall labels a movement into it (sit_down, or stand_up from lying,
which OmniFall counts as standing up), and its stop only where OmniFall labels a movement out of it (stand_up, lie_down
or fall); someone already seated when the clip starts or still seated when it ends has none. The own periods have no
movement labels, so each window spans OmniFall's movement and the own period's start or end.

Otherwise it scores like mcfd_check.py and reuses its replay: a frame counts as sitting when any track's final label
is sitting; a seated span's timer is every sitting interval that overlaps it, and should start and stop within 1 s of
the transition windows; and the visible-lower-leg rule is scored on the same model outputs.
"""

import argparse
import gzip
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import mcfd_check as shared  # noqa: E402
import timer_check  # noqa: E402
from home_tower.posture import SITTING, UNCLEAR  # noqa: E402

LABELS, FRAMES, RESULTS = HERE / "gmdcsa24_labels.json", HERE / "gmdcsa24_frames.json.gz", HERE / "gmdcsa24_results.json"
STATES = {  # OmniFall labels, GMDCSA24's own labels
    "seated": ({"sitting", "other"}, {"Sitting"}),
    "lying": ({"lying"}, {"Sleeping"}),
    "on_floor_after_fall": ({"fallen"}, {"Falling (SW)", "Falling (FW)", "Falling (BW)", "Fall (FW)"}),
    "upright": ({"walk", "standing"}, {"Walking", "Standing"}),
}
MOVES = {"start": {"sit_down", "stand_up"}, "stop": {"stand_up", "lie_down", "fall"}}  # OmniFall, into and out of a seat
NEAR = .2  # seconds between a movement segment and the seated period it leads into or out of


def union(found):
    merged = []
    for start, end in sorted(found):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(span) for span in merged]


def labels_for(clip, state):
    omnifall, own = STATES[state]
    return (omnifall - {"other"} if state == "seated" and clip.get("other_is_not_seated") else omnifall), own


def agreed(clip, state):
    omnifall, own = (union(shared.spans(clip[source], names))
                     for source, names in zip(("omnifall", "own"), labels_for(clip, state)))
    return [(max(a, c), min(b, d)) for a, b in omnifall for c, d in own if min(b, d) > max(a, c)]


def overlapping(found, span):
    return [s for s in found if s[0] < span[1] and s[1] > span[0]]


def transitions(clip, seated):
    """The windows in which a seated span's timer should start and stop, or None where OmniFall labels no movement."""
    omnifall, own = (overlapping(union(shared.spans(clip[source], names)), seated)
                     for source, names in zip(("omnifall", "own"), labels_for(clip, "seated")))
    edges = {"start": (omnifall[0][0], own[0][0]), "stop": (omnifall[-1][1], own[-1][1])}
    windows = {}
    for kind, (edge, own_edge) in edges.items():
        moves = [s for s in shared.spans(clip["omnifall"], MOVES[kind]) if abs(s[1 if kind == "start" else 0] - edge) <= NEAR]
        windows[kind] = (min([own_edge] + [a for a, _ in moves]), max([own_edge] + [b for _, b in moves])) if moves else None
    return windows


def score_clip(clip, saved, rules=shared.RULES):
    frames = saved["frames"]
    times = [frame["t"] for frame in frames]
    durations = [b - a for a, b in zip(times, times[1:])] + [1 / saved["fps"]]
    states = {state: agreed(clip, state) for state in STATES}
    windows = [transitions(clip, seated) for seated in states["seated"]]
    result = {"spans": {state: [[round(a, 3), round(b, 3)] for a, b in found] for state, found in states.items() if found},
              "transitions": [{kind: window and [round(window[0], 3), round(window[1], 3)] for kind, window in found.items()}
                              for found in windows]}
    consistent = True
    for rule, column in rules.items():
        finals, report = shared.replay(saved, column)
        if column == shared.PIPELINE:
            consistent = shared.same_intervals(report, saved["sitting_time_by_track_id"]) and all(
                final.get(row[4]) == row[6] for final, frame in zip(finals, frames) for row in frame["people"]
                if row[4] is not None)
        sitting = [SITTING in final.values() for final in finals]
        entry = {state: {"seconds": round(sum(d for t, d in zip(times, durations) if shared.inside(t, found)), 3),
                         "sitting_seconds": round(sum(d for t, d, s in zip(times, durations, sitting)
                                                      if s and shared.inside(t, found)), 3)}
                 for state, found in states.items() if found}
        timers = []
        for seated, window in zip(states["seated"], windows):
            timer = sorted((i["start_seconds"], i["end_seconds"]) for track in report.values() for i in track["intervals"]
                           if i["posture"] == SITTING and i["start_seconds"] < seated[1] and i["end_seconds"] > seated[0])
            start, stop = (timer[0][0], max(end for _, end in timer)) if timer else (None, None)
            found = {"seated": [round(seated[0], 3), round(seated[1], 3)], "intervals": len(timer), "starts": start, "stops": stop}
            for kind, time in (("start", start), ("stop", stop)):
                if window[kind]:
                    found[f"{kind}_outside_window_by"] = shared.outside_by(time, window[kind])
            timers.append(found)
        if timers:
            entry["timers"] = timers
            missed = {}
            for frame, final, t, duration in zip(frames, finals, times, durations):
                if not shared.inside(t, states["seated"]):
                    continue
                rows = [row[:5] + [row[column] or UNCLEAR, final.get(row[4]), row[7]] for row in frame["people"]]
                step = min((timer_check.status(row) for row in rows), key=lambda value: value != SITTING) \
                    if rows else "detection: no person box"
                if step != SITTING:
                    missed[step] = missed.get(step, 0.0) + duration
            entry["missed_seated_seconds_by_first_failing_step"] = {step: round(value, 3) for step, value in sorted(missed.items())}
        result[rule] = entry
    return result, consistent


def summarize(clips, rules=shared.RULES):
    """Totals by subject, and over every subject, for each rule."""
    groups = {}
    for name, result in clips.items():
        for key in (name.split("/")[0], "all"):
            for rule in rules:
                total = groups.setdefault(key, {}).setdefault(rule, {
                    "seated_seconds": 0.0, "sitting_seconds_while_seated": 0.0, "timer_starts_scored": 0,
                    "timer_starts_within_1s": 0, "timer_stops_scored": 0, "timer_stops_within_1s": 0, **{f"{state}_seconds": 0.0 for state in list(STATES)[1:]},
                    **{f"sitting_seconds_while_{state}": 0.0 for state in list(STATES)[1:]}})
                entry = result[rule]
                for state in STATES:
                    if state in entry:
                        total[f"{state}_seconds"] += entry[state]["seconds"]
                        total[f"sitting_seconds_while_{state}"] += entry[state]["sitting_seconds"]
                for timer in entry.get("timers", []):
                    for kind in ("start", "stop"):
                        if f"{kind}_outside_window_by" in timer:
                            total[f"timer_{kind}s_scored"] += 1
                            total[f"timer_{kind}s_within_1s"] += shared.passed(timer[f"{kind}_outside_window_by"])
    return {key: {rule: {name: round(value, 3) for name, value in total.items()} for rule, total in rules.items()}
            for key, rules in groups.items()}


def score(labels, saved, rules=shared.RULES):
    clips, consistent, mismatches = {}, True, 0
    for name, clip in labels["clips"].items():
        if name in saved:
            clips[name], ok = score_clip(clip, saved[name], rules)
            consistent &= ok
            mismatches += saved[name]["pose_box_mismatches"]
    return {"replayed_hold_and_intervals_match_the_pipeline": consistent, "pose_box_mismatches": mismatches,
            "clips_scored": len(clips), "by_subject": summarize(clips, rules), "clips": clips}


def report(result):
    def share(part, whole):
        return f"{part:5.1f}/{whole:5.1f} s" if whole else "      -      "
    print(f"{result['clips_scored']} clips; replayed hold and intervals match the pipeline: "
          f"{result['replayed_hold_and_intervals_match_the_pipeline']}; pose/box pairing mismatches: {result['pose_box_mismatches']}")
    print("subject   | rule      | sitting while seated | starts ok | stops ok | sitting while lying | "
          "on floor after fall | while upright")
    for key in sorted(result["by_subject"], key=lambda k: (k == "all", k)):
        for rule, t in result["by_subject"][key].items():
            print(f"{key:9} | {rule:9} | {share(t['sitting_seconds_while_seated'], t['seated_seconds']):>20} | "
                  f"{t['timer_starts_within_1s']:>2} of {t['timer_starts_scored']:<3} | {t['timer_stops_within_1s']:>2} of {t['timer_stops_scored']:<2} | "
                  f"{share(t['sitting_seconds_while_lying'], t['lying_seconds']):>19} | "
                  f"{share(t['sitting_seconds_while_on_floor_after_fall'], t['on_floor_after_fall_seconds']):>19} | "
                  f"{share(t['sitting_seconds_while_upright'], t['upright_seconds'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("clips", nargs="*", help="with --run, only these clips (for example Subject_2/ADL/09)")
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
