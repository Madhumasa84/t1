"""Stage 13.3, task 2: what makes a demonstration teach well. Development data only (G and C).

    .venv/bin/python checks/stage13_actions/enrollment.py               all three parts, about half an hour on CPU
    .venv/bin/python checks/stage13_actions/enrollment.py --part trim   one part: trim, diversity or completeness

The plan is in stage13_3_protocol.md, written before this ran; results go to enrollment_results.json.

- trim: recordings with reaction time, untrimmed, trimmed as round 3 did (the longest movement found in the recording
  alone) and trimmed as the page now does (motion.recorded_movement, which also sees the ONSET_CONTEXT seconds before
  Record that the motion buffer holds). Within-G streams at the live 4 Hz, each person held out.
- diversity: 2 or 4 label-cut demonstrations of each action, all from one other person, one from each other person in
  turn, or at random; five draws each, within-G streams at 4 Hz, each person held out.
- completeness: whether motion.recorded_movement flags recordings that really cut the movement short (Record pressed
  0.4 s after the labelled start, or Stop 0.4 s before its end) and leaves whole ones (0.3 s margins) alone.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import action_eval as ev  # noqa: E402
import dataset  # noqa: E402
import round3  # noqa: E402
from home_tower import motion  # noqa: E402

RESULTS = HERE / "enrollment_results.json"
SEED = 133
MARGIN = round3.PAGE_MARGIN
DRAWS = 5


def write(section, value):
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results[section] = value
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")


def page_recording(whole, segment, reaction, rng, live=True):
    """(window with ONSET_CONTEXT before Record, start, stop) as the page records a labelled segment: Record pressed
    reaction + MARGIN before the labelled start, Stop MARGIN after its end, at the live rate."""
    start = max(whole.times[0], segment.start - MARGIN - reaction)
    stop = min(whole.times[-1], segment.end + MARGIN)
    window = whole.between(start - motion.ONSET_CONTEXT, stop)
    if live and len(window.times) > 3:
        window = ev.live_rate(window, rng)
    return window, float(start), float(stop)


def context_trimmed(whole, segment, reaction, rng):
    """The page's demonstration: the recording cut to the movement found with context, within Record and Stop."""
    window, start, stop = page_recording(whole, segment, reaction, rng)
    return motion.trimmed(window, motion.recorded_movement(window, start, stop), start, stop), None, None


def trim():
    encoder = ev.Remembered(round3.get_encoder())
    g = round3.Domain("G")
    truth = ev.truth_of(g.segments, {s.clip for s in g.segments})
    person = {s.clip: subject for s, subject in zip(g.segments, g.subjects)}
    known = [(s, subject) for s, subject in zip(g.segments, g.subjects) if s.label in dataset.ACTIONS]
    out = {}
    kinds = ["label-cut", "recorded +1 s", "recorded +1 s, trimmed", "recorded +1 s, trimmed with context",
             "recorded +2 s", "recorded +2 s, trimmed", "recorded +2 s, trimmed with context"]
    for kind in kinds:
        started = time.time()
        rng = np.random.default_rng(SEED)
        items = []
        for s, subject in known:
            if kind.endswith("with context"):
                reaction = float(kind.split("+")[1].split(" ")[0])
                item = context_trimmed(g.windows[s.clip], s, reaction, rng)
            else:
                item = round3.demo_item(g.windows[s.clip], s, kind, rng)
            items.append((s.label, subject, item))
        libraries = {held: round3.teach(encoder, [(label, item) for label, subject, item in items if subject != held])
                     for held in sorted(set(g.subjects))}
        result = round3.streams(lambda clip: libraries[person[clip]], truth, g.windows, True, SEED)
        lengths = [item[0].duration if item[1] is None else item[2] - item[1] for _, _, item in items]
        result["median_demonstration_seconds"] = round(float(np.median(lengths)), 2)
        out[kind] = result
        print(kind, json.dumps({k: result[k] for k in ("sit_stand_found", "event_recall", "event_f1",
                                                       "wrong_per_minute")}), f"{time.time() - started:.0f} s",
              flush=True)
    write("trim", out)


def diversity():
    encoder = ev.Remembered(round3.get_encoder())
    g = round3.Domain("G")
    truth = ev.truth_of(g.segments, {s.clip for s in g.segments})
    person = {s.clip: subject for s, subject in zip(g.segments, g.subjects)}
    known = [(s, subject) for s, subject in zip(g.segments, g.subjects) if s.label in dataset.ACTIONS]
    subjects = sorted(set(g.subjects))
    out = {}
    for shots in (2, 4):
        for strategy in ("one other person", "different people in turn", "random"):
            started = time.time()
            draws, people = [], []
            for draw in range(DRAWS):
                rng = np.random.default_rng(SEED + draw)
                libraries = {}
                for held in subjects:
                    others = [subject for subject in subjects if subject != held]
                    chosen = []
                    for action in dataset.ACTIONS:
                        pool = [(s, subject) for s, subject in known if subject != held and s.label == action]
                        chosen += pick(pool, others, shots, strategy, rng)
                    people.append(np.mean([len({subject for s, subject in chosen if s.label == action})
                                           for action in dataset.ACTIONS
                                           if any(s.label == action for s, _ in chosen)]))
                    libraries[held] = round3.teach(encoder, [(s.label, round3.demo_item(
                        g.windows[s.clip], s, "label-cut at ~4 fps", rng)) for s, _ in chosen])
                draws.append(round3.streams(lambda clip: libraries[person[clip]], truth, g.windows, True,
                                            SEED + draw))
            found = [int(result["sit_stand_found"].split("/")[0]) for result in draws]
            out[f"{shots} per action, {strategy}"] = {
                "sit_stand_found_mean": round(float(np.mean(found)), 2),
                "sit_stand_found_range": [min(found), max(found)],
                "of": draws[0]["sit_stand_found"].split("/")[1],
                "event_recall_mean": round(float(np.mean([result["event_recall"] for result in draws])), 3),
                "event_f1_mean": round(float(np.mean([result["event_f1"] for result in draws])), 3),
                "wrong_per_minute_mean": round(float(np.mean([result["wrong_per_minute"] for result in draws])), 2),
                "people_per_action_mean": round(float(np.mean(people)), 2)}
            print(f"{shots}, {strategy}", json.dumps(out[f"{shots} per action, {strategy}"]),
                  f"{time.time() - started:.0f} s", flush=True)
    write("diversity", out)


def pick(pool, others, shots, strategy, rng):
    """shots demonstrations from pool [(segment, subject)]: all from one other person (the one with the most, so
    that there are enough), one from each other person in turn, or at random."""
    if not pool:
        return []
    if strategy == "random":
        return [pool[i] for i in rng.permutation(len(pool))[:shots]]
    by_person = {subject: [item for item in pool if item[1] == subject] for subject in others}
    if strategy == "one other person":
        most = max(len(items) for items in by_person.values())
        candidates = [subject for subject, items in by_person.items() if len(items) == most]
        items = by_person[candidates[rng.integers(len(candidates))]]
        return [items[i] for i in rng.permutation(len(items))[:shots]]
    queues = {subject: [items[i] for i in rng.permutation(len(items))] for subject, items in by_person.items()}
    order = [subject for subject in rng.permutation(others) if queues[subject]]
    chosen = []
    while len(chosen) < shots and any(queues[subject] for subject in order):
        for subject in order:
            if queues[subject] and len(chosen) < shots:
                chosen.append(queues[subject].pop())
    return chosen


def completeness():
    """Where motion.recorded_movement finds the movement, relative to Record and Stop, for whole and cut recordings of
    the posture changes (sit down, stand up, lie down, fall): whether an incomplete recording can be told apart."""
    out = {}
    offsets = {}
    for key, source in (("G", dataset.GMDCSA24), ("C", dataset.CAUCAFALL)):
        segments, windows, _ = dataset.load(source=source)
        rng = np.random.default_rng(SEED)
        for segment in segments:
            if segment.label not in ("sit_down", "stand_up", "lie_down", "fall") or segment.end - segment.start < 1.2:
                continue
            whole = windows[segment.clip]
            cases = {"whole (0.3 s margins)": (segment.start - MARGIN, segment.end + MARGIN),
                     "Record 0.4 s late": (segment.start + .4, segment.end + MARGIN),
                     "Stop 0.4 s early": (segment.start - MARGIN, segment.end - .4)}
            for case, (start, stop) in cases.items():
                start, stop = max(whole.times[0], start), min(whole.times[-1], stop)
                if start - whole.times[0] < motion.ONSET_CONTEXT:
                    continue  # no context before Record in this clip: not what the live buffer would hold
                for rate in ("full rate", "4 Hz"):
                    window = whole.between(start - motion.ONSET_CONTEXT, stop)
                    if rate == "4 Hz":
                        window = ev.live_rate(window, rng)
                    found = motion.recorded_movement(window, start, stop)
                    offsets.setdefault((case, rate), []).append(
                        (np.nan, np.nan, 0) if found.movement is None else
                        (start - found.movement.start, stop - found.movement.end, found.count))
    for (case, rate), rows in sorted(offsets.items()):
        rows = np.array(rows, dtype=float)
        onset, end, count = rows[:, 0], rows[:, 1], rows[:, 2]
        out[f"{case}, {rate}"] = {
            "recordings": len(rows), "no movement found": int(np.isnan(onset).sum()),
            "movement began before Record, s (10/25/50/75/90th percentile)":
                np.round(np.nanpercentile(onset, [10, 25, 50, 75, 90]), 2).tolist(),
            "movement ended before Stop, s (same)": np.round(np.nanpercentile(end, [10, 25, 50, 75, 90]), 2).tolist(),
            "began over 0.3 s before Record": int(np.nansum(onset > .3)),
            "ended within 0.3 s of Stop": int(np.nansum(end < .3)),
            "more than one movement": int((count > 1).sum())}
        print(case, rate, json.dumps(out[f"{case}, {rate}"]), flush=True)
    write("completeness", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("trim", "diversity", "completeness"))
    args = parser.parse_args()
    for part in (args.part,) if args.part else ("completeness", "trim", "diversity"):
        {"trim": trim, "diversity": diversity, "completeness": completeness}[part]()


if __name__ == "__main__":
    main()
