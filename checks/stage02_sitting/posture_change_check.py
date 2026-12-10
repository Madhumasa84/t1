"""Stage 2: the November 2026 change to estimate_posture, scored before and after on every labeled clip set.

    python checks/stage02_sitting/posture_change_check.py                     score both versions; compare with the saved result
    .venv/bin/python checks/stage02_sitting/posture_change_check.py --derive  rebuild posture_change_labels.json.gz from the cache

The change: a leg counts only with a confident ankle below its knee; a thigh pointing almost straight at the camera
counts as shortened when its shin shows; and the shortened-thigh test starts where the flat-thigh test ends (a knee
dropping 0.60 of the thigh's length, not 0.75). See PLAN.md, Stage 2.

pose_cache.py recorded every pose the saved-video pipeline estimated, with the label estimate_posture gave before the
change (posture.py as of commit 512abd4), in five clip sets (pipeline_results/poses/, outside the repository). --derive adds the label the changed
estimate_posture gives and keeps both raw labels per frame and track in posture_change_labels.json.gz. Scoring replays
posture.py's hold and interval recorder on each version's raw labels, and scores each set the way its own check does:

- gmdcsa24, mcfd: gmdcsa24_check.py and mcfd_check.py, on their saved frames with the after label as an extra column
- phone: timer_check.py on the vv1, vv2, vv3 and two-person frames, with the after labels and their replayed final
  labels and intervals in place of the recorded ones
- unseen: the 18 clips of the pose-confidence test (labels.json), with score.py's measures
- dev: v4, v6 and v10, labeled in PLAN.md (Stage 2): v10 two people under a duvet throughout, v4 seated throughout with
  the legs out of frame, v6 visibly seated from 8.0 s to the end

The before labels are checked against what each set already committed: in gmdcsa24, mcfd and phone they must equal the
raw labels in the saved frames and reproduce the saved result; in unseen, replayed, they must give every track's final
label in frame_labels.json.gz; in dev, the totals PLAN.md reported. The script reports each check.
"""

import argparse
import copy
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import gmdcsa24_check  # noqa: E402
import mcfd_check  # noqa: E402
import score as pose_confidence  # noqa: E402
import timer_check  # noqa: E402
from home_tower.posture import SITTING, UNCLEAR, PostureHold, estimate_posture  # noqa: E402

CACHE = HERE.parents[1] / "pipeline_results" / "poses"
LABELS, RESULTS = HERE / "posture_change_labels.json.gz", HERE / "posture_change_results.json"
PHONE = ("one_person_vv1", "one_person_vv2", "one_person_vv3", "two_person")
DEV = {"v10": {"group": "lying", "lying": [[0.0, 20.56]]}, "v4": {"group": "seated", "seated": [[0.0, 7.64]]},
       "v6": {"group": "seated", "seated": [[8.0, 21.0]]}}
# The development clips' totals before the change, from the per-track interval table in PLAN.md (25 November 2026):
# false sitting in v10, and sitting kept in v4 and in v6 after 8.0 s.
DEV_REPORTED = {"v10": {"false_sitting_s": 6.48}, "v4": {"sitting_kept_s": 2.77}, "v6": {"sitting_kept_s": 11.72}}
VERSIONS = ("before", "after")


def saved_frames(name):
    return json.loads(gzip.open(HERE / f"{name}_frames.json.gz", "rt").read())


def clip_sets():
    """Each set's clip names, with the cache folder they were recorded into."""
    return {"gmdcsa24": ("gmdcsa24", list(json.loads((HERE / "gmdcsa24_labels.json").read_text())["clips"])),
            "mcfd": ("mcfd", list(json.loads((HERE / "mcfd_labels.json").read_text())["clips"])),
            "phone": ("local", list(PHONE)),
            "unseen": ("unseen", [k for k, v in json.loads((HERE / "labels.json").read_text()).items() if isinstance(v, dict)]),
            "dev": ("local", list(DEV))}


def derive():
    derived = {}
    for name, (folder, clips) in clip_sets().items():
        derived[name] = {}
        for clip in clips:
            data = json.loads(gzip.open(CACHE / folder / f"{clip}.json.gz", "rt").read())
            derived[name][clip] = {"fps": data["fps"], "frames": [
                [frame["t"], {str(track): [label, estimate_posture(joints, box)]
                              for track, box, joints, label in frame["poses"] if track is not None}]
                for frame in data["frames"]]}
    with gzip.GzipFile(LABELS, "wb", mtime=0) as target:
        target.write(json.dumps(derived, separators=(",", ":")).encode())


def matches_saved(frames, derived):
    """The derived frames line up with the saved ones, and their before labels are the saved raw labels."""
    return len(frames) == len(derived) and all(
        frame["t"] == t and all(labels[str(row[4])][0] == row[5] for row in frame["people"]
                                if row[4] is not None and row[7])
        for frame, (t, labels) in zip(frames, derived))


def with_after_column(saved, derived):
    trial = copy.deepcopy(saved)
    for name, entry in trial.items():
        for frame, (_, labels) in zip(entry["frames"], derived[name]["frames"]):
            for row in frame["people"]:
                found = labels.get(str(row[4])) if row[4] is not None and row[7] else None
                row.append(found[1] if found else None)
    return trial


def score_frames_set(module, labels_file, frames_name, derived, group_key):
    labels = json.loads((HERE / labels_file).read_text())
    saved = saved_frames(frames_name)
    lined_up = all(matches_saved(saved[name]["frames"], derived[name]["frames"]) for name in saved)
    result = module.score(labels, with_after_column(saved, derived), rules={"before": 5, "after": 10})
    committed = json.loads((HERE / f"{frames_name}_results.json").read_text())
    reproduces = result[group_key]["all"]["before"] == committed[group_key]["all"]["current"]
    seated = {name: {version: entry[version]["seated"]["sitting_seconds"] for version in VERSIONS}
              for name, entry in result["clips"].items() if "seated" in entry["before"]}
    return {"lined_up_with_saved_frames": lined_up, "replay_matches_pipeline": result[
                "replayed_hold_and_intervals_match_the_pipeline"], "before_reproduces_saved_result": reproduces,
            group_key: result[group_key], "sitting_seconds_while_seated_by_clip": seated}


def score_phone(derived):
    clips = {}
    for name in PHONE:
        labels = json.loads((HERE / f"{name}_labels.json").read_text())
        saved = saved_frames(name)
        entry = {"lined_up_with_saved_frames": matches_saved(saved["frames"], derived[name]["frames"]),
                 "before_reproduces_saved_result": timer_check.score(saved, labels) == json.loads(
                     (HERE / f"{name}_results.json").read_text())}
        trial = copy.deepcopy(saved)
        for frame, (_, found) in zip(trial["frames"], derived[name]["frames"]):
            for row in frame["people"]:
                if row[4] is not None and row[7]:
                    row[5] = found[str(row[4])][1]
        finals, report = mcfd_check.replay(trial, 5)
        for frame, final in zip(trial["frames"], finals):
            for row in frame["people"]:
                if row[4] is not None:
                    row[6] = final.get(row[4])
        trial["sitting_time_by_track_id"] = {str(track): value for track, value in report.items()}
        for version, frames in (("before", saved), ("after", trial)):
            result = timer_check.score(frames, labels)
            entry[version] = {"people": {person: {key: value for key, value in found.items() if key in (
                "expected_sitting_seconds", "sitting_seconds_counted_on_this_person", "sitting_seconds_while_not_seated")}
                for person, found in result["people"].items()}, "interval_recording_matches_frame_labels": result[
                "interval_recording_matches_frame_labels"], "transitions": result["transitions"],
                "other_timers": result["other_timers"]}
        clips[name] = entry
    return clips


def score_spans(derived, table):
    """score.py's measures for clips labeled by time spans, from each version's replayed final labels."""
    clips, totals = {}, {version: {"lying_s": 0.0, "false_sitting_s": 0.0, "seated_s": 0.0, "sitting_kept_s": 0.0,
                                   "standing_s": 0.0, "sitting_while_standing_s": 0.0} for version in VERSIONS}
    for name, label in table.items():
        data = derived[name]
        times = [t for t, _ in data["frames"]]
        times.append(times[-1] + 1 / data["fps"])
        every = [True] * len(data["frames"])
        entry = {}
        for index, version in enumerate(VERSIONS):
            hold, sitting = PostureHold(data["fps"]), []
            for frame_index, (_, found) in enumerate(data["frames"]):
                final = hold.update({track: labels[index] or UNCLEAR for track, labels in found.items()}, frame_index)
                sitting.append(SITTING in final.values())
            scored = {}
            for kind, measure in (("lying", "false_sitting_s"), ("seated", "sitting_kept_s"),
                                  ("standing", "sitting_while_standing_s")):
                if kind in label:
                    scored[measure] = round(pose_confidence.seconds_inside(times, sitting, label[kind]), 2)
                    totals[version][f"{kind}_s"] += pose_confidence.seconds_inside(times, every, label[kind])
                    totals[version][measure] += scored[measure]
            if "sit_down" in label:
                start, end = next(span for span in label["seated"] if span[0] == label["sit_down"])
                reached = [run for run in pose_confidence.sitting_runs(times, sitting) if run[1] > start - 1 and run[0] < end]
                scored["sit_down_error_s"] = round(reached[0][0] - start, 2) if reached else None
            entry[version] = scored
        clips[name] = entry
    return {"clips": clips, "totals": {version: {k: round(v, 2) for k, v in total.items()} for version, total in totals.items()}}


def unseen_before_reproduces(derived):
    """Replayed, the before labels give every track's final label saved by the pose-confidence test (frame_labels.json.gz)."""
    saved = json.loads(gzip.open(HERE / "frame_labels.json.gz", "rt").read())["clips"]
    for name, data in derived.items():
        frames = saved[name]["frames"]
        if len(frames) != len(data["frames"]):
            return False
        hold = PostureHold(data["fps"])
        for index, ((t, found), frame) in enumerate(zip(data["frames"], frames)):
            final = hold.update({track: labels[0] or UNCLEAR for track, labels in found.items()}, index)
            if abs(t - frame["t"]) > 1e-3 or set(final) - set(frame["tracks"]) or any(
                    final.get(track, UNCLEAR) != row[4] for track, row in frame["tracks"].items()):
                return False
    return True


def score_all():
    derived = json.loads(gzip.open(LABELS, "rt").read())
    unseen = {k: v for k, v in json.loads((HERE / "labels.json").read_text()).items() if isinstance(v, dict)}
    result = {"gmdcsa24": score_frames_set(gmdcsa24_check, "gmdcsa24_labels.json", "gmdcsa24", derived["gmdcsa24"], "by_subject"),
              "mcfd": score_frames_set(mcfd_check, "mcfd_labels.json", "mcfd", derived["mcfd"], "by_camera"),
              "phone": score_phone(derived["phone"]),
              "unseen": {"before_reproduces_saved_frames": unseen_before_reproduces(derived["unseen"]),
                         **score_spans(derived["unseen"], unseen)},
              "dev": score_spans(derived["dev"], DEV)}
    result["dev"]["before_reproduces_plan"] = all(result["dev"]["clips"][name]["before"] == reported
                                                  for name, reported in DEV_REPORTED.items())
    return result


def report(result):
    for name, key in (("gmdcsa24", "by_subject"), ("mcfd", "by_camera")):
        entry = result[name]
        print(f"{name}: frames line up {entry['lined_up_with_saved_frames']}; replay matches pipeline "
              f"{entry['replay_matches_pipeline']}; before reproduces saved result {entry['before_reproduces_saved_result']}")
        for version in VERSIONS:
            t = entry[key]["all"][version]
            others = ", ".join(f"{state} {t[f'sitting_seconds_while_{state}']:.1f}/{t[f'{state}_seconds']:.1f} s"
                               for state in sorted(k[len('sitting_seconds_while_'):] for k in t
                                                   if k.startswith("sitting_seconds_while_") and k != "sitting_seconds_while_seated"))
            starts = t.get("timer_starts_within_1s"), t.get("timer_starts_scored", t.get("sit_downs"))
            stops = t.get("timer_stops_within_1s"), t.get("timer_stops_scored", t.get("stand_ups"))
            print(f"  {version:6} seated {t['sitting_seconds_while_seated']:6.1f}/{t['seated_seconds']:.1f} s; starts "
                  f"{starts[0]} of {starts[1]}; stops {stops[0]} of {stops[1]}; false sitting: {others}")
    for name, entry in result["phone"].items():
        people = {version: {p: f"{v['sitting_seconds_counted_on_this_person']:.2f}/{v['expected_sitting_seconds']:.2f}"
                            for p, v in entry[version]["people"].items()} for version in VERSIONS}
        print(f"{name}: lines up {entry['lined_up_with_saved_frames']}; before reproduces "
              f"{entry['before_reproduces_saved_result']}; seated before {people['before']} after {people['after']}")
    print(f"unseen: before reproduces saved frames {result['unseen']['before_reproduces_saved_frames']}; "
          f"dev: before reproduces PLAN.md {result['dev']['before_reproduces_plan']}")
    for name in ("unseen", "dev"):
        for version in VERSIONS:
            t = result[name]["totals"][version]
            print(f"{name:6} {version:6} false sitting lying {t['false_sitting_s']:.2f}/{t['lying_s']:.2f} s; seated kept "
                  f"{t['sitting_kept_s']:.2f}/{t['seated_s']:.2f} s; sitting while standing "
                  f"{t['sitting_while_standing_s']:.2f}/{t['standing_s']:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--derive", action="store_true", help="rebuild the labels from the pose cache, then score")
    args = parser.parse_args()
    if args.derive:
        derive()
    result = score_all()
    report(result)
    if args.derive:
        RESULTS.write_text(json.dumps(result, indent=1) + "\n")
    else:
        same = result == json.loads(RESULTS.read_text())
        print(f"{RESULTS.name} {'matches' if same else 'DIFFERS'}")
        sys.exit(not same)


if __name__ == "__main__":
    main()
