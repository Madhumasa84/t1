"""Stage 13 action-learning evaluation on real pipeline poses: GMDCSA24 (4 people, 160 separate recordings) and
CAUCAFall (10 other people, 100 recordings).

    .venv/bin/python checks/stage13_actions/action_eval.py --calibrate   choose thresholds on subjects 1-3 only
    .venv/bin/python checks/stage13_actions/action_eval.py --ablate      one setting at a time, subjects 1-3 only;
                                                                         writes ablation_results.json
    .venv/bin/python checks/stage13_actions/action_eval.py --run         every protocol; writes results.json
    .venv/bin/python checks/stage13_actions/action_eval.py --check       rerun and compare with results.json
    .venv/bin/python checks/stage13_actions/action_eval.py --timing      measure the timing keys again, alone
    .venv/bin/python checks/stage13_actions/action_eval.py --fresh       CAUCAFall, settings frozen; writes
                                                                         fresh_results.json

Timings depend on what else the machine runs: --timing remeasures them (nothing else changes) and writes them into
results.json. Run it with nothing else busy.

GMDCSA24's subjects 1-3 are development data: every threshold and setting was chosen on them, by --calibrate and
--ablate. Subject 4 was the held-out person of the first round; the second round's settings were chosen after its
first-round results were known, so its numbers are a comparison with that round, not a clean test. CAUCAFall is the
clean test of the second round: no setting was chosen on it (--fresh needs fetch_caucafall.py and its pose cache).
A recording (clip) is never split across training and test. Approach C needs the ST-GCN++ checkpoint (see
stgcn.py); without it, C and the protocols built on it are skipped.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import resource
import sys
import tempfile
import time
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset  # noqa: E402
from home_tower import actions, motion  # noqa: E402
from home_tower.household import TrackSegments  # noqa: E402

RESULTS = HERE / "results.json"
ABLATIONS = HERE / "ablation_results.json"
FRESH = HERE / "fresh_results.json"
FAR_TARGET = .05
FEW_SHOT = (1, 5, 10)
EPISODES = 20
SEED = 13
LIVE_HZ = 4.0
FEW_SHOT_KEYS = ("closed_set_accuracy", "open_set_macro_f1", "known_recognized_correctly", "false_acceptance_other",
                 "false_acceptance_static")
PERTURBED_KEYS = ("known_recognized_correctly", "known_read_insufficient", "closed_set_accuracy",
                  "false_acceptance_other", "false_acceptance_static", "unknown_auroc_other")
TWO_PERSON = dataset.ROOT / "pipeline_results" / "poses" / "local" / "two_person.json.gz"


def encoders():
    """{approach: encoder} for every approach that can run here, and why any could not."""
    found = {"A": actions.FeatureEncoder(), "B": actions.DTWEncoder()}
    missing = {}
    try:
        import torch
        torch.set_num_threads(1)  # deterministic sums, and as fast as more threads for this network
        from home_tower import stgcn
        encoder, why = stgcn.load_encoder()
        if encoder is None:
            missing["C"] = why
        else:
            found["C"] = encoder
    except ImportError as error:
        missing["C"] = str(error)
    return found, missing


class Cached:
    """An encoder whose distances are remembered, so threshold sweeps don't recompute them."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.memo = {}
        for name in ("name", "threshold", "gate", "spread", "rounding", "key", "nearest"):
            setattr(self, name, getattr(encoder, name))

    def encode_many(self, items):
        return self.encoder.encode_many(items)

    def distance(self, a, b):
        key = (id(a), id(b))
        if key not in self.memo:
            # Holding a and b keeps their ids from being reused by later encodings while this cache lives.
            self.memo[key] = (a, b, self.encoder.distance(a, b))
        return self.memo[key][2]


def encode(encoder, windows):
    return encoder.encode_many([(window, None, None) for window in windows])


def examples(encoder_codes, items):
    """Prototypes for (index, label) items from precomputed encodings."""
    return [actions.Example(dataset.ACTIONS.index(label), encoder_codes[index].embedding,
                            float(encoder_codes[index].steps.grid[-1] - encoder_codes[index].steps.grid[0])
                            if encoder_codes[index].steps is not None else 0.0, index,
                            motion.energy(encoder_codes[index].steps)
                            if encoder_codes[index].steps is not None else 0.0)
            for index, label in items]


def library(encoder, codes, items):
    return actions.ActionLibrary(encoder, dict(enumerate(dataset.ACTIONS)), examples(codes, items))


def nearest_relative(lib, code):
    relative = lib.distances({actions.WHOLE: code})
    return min(relative.values()) if relative else math.inf


def auroc(known, unknown):
    known, unknown = np.array(known, float)[:, None], np.array(unknown, float)[None, :]
    if not known.size or not unknown.size:
        return None
    return round(float(np.mean((known < unknown) + .5 * (known == unknown))), 3)


def score(segments, readings, nearest, closed):
    """Open-set and closed-set measures for test segments with their readings, nearest relative distances and
    closed-set nearest actions."""
    known = [i for i, segment in enumerate(segments) if segment.label in dataset.ACTIONS]
    other = [i for i, segment in enumerate(segments) if segment.label in dataset.OTHER]
    static = [i for i, segment in enumerate(segments) if segment.label in dataset.STATIC]
    predicted = [reading.name if reading.state == actions.RECOGNIZED else None for reading in readings]
    f1s, closed_f1s = [], []
    for label in dataset.ACTIONS:
        tp = sum(predicted[i] == label and segments[i].label == label for i in range(len(segments)))
        fp = sum(predicted[i] == label and segments[i].label != label for i in range(len(segments)))
        fn = sum(predicted[i] != label and segments[i].label == label for i in known)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None)
        ctp = sum(closed[i] == label and segments[i].label == label for i in known)
        cfp = sum(closed[i] == label and segments[i].label != label for i in known)
        cfn = sum(closed[i] != label and segments[i].label == label for i in known)
        closed_f1s.append(2 * ctp / (2 * ctp + cfp + cfn) if ctp + cfp + cfn else None)
    present = [label for label in dataset.ACTIONS if any(segments[i].label == label for i in known)]
    f1_present = [f1 for f1, label in zip(f1s, dataset.ACTIONS) if label in present and f1 is not None]
    closed_present = [f1 for f1, label in zip(closed_f1s, dataset.ACTIONS) if label in present and f1 is not None]
    states = Counter(reading.state for reading in readings)
    return {
        "known_segments": len(known), "other_segments": len(other), "static_segments": len(static),
        "closed_set_accuracy": _round(np.mean([closed[i] == segments[i].label for i in known])) if known else None,
        "closed_set_macro_f1": _round(np.mean(closed_present)) if closed_present else None,
        "open_set_macro_f1": _round(np.mean(f1_present)) if f1_present else None,
        "known_recognized_correctly": _round(np.mean([predicted[i] == segments[i].label for i in known])),
        "known_recognized_wrongly": _round(np.mean([predicted[i] not in (None, segments[i].label) for i in known])),
        "known_read_insufficient": _round(np.mean([readings[i].state == actions.INSUFFICIENT for i in known])),
        "unknown_auroc_other": auroc([nearest[i] for i in known], [nearest[i] for i in other]),
        "unknown_auroc_static": auroc([nearest[i] for i in known], [nearest[i] for i in static]),
        "false_acceptance_other": _round(np.mean([predicted[i] is not None for i in other])) if other else None,
        "false_acceptance_static": _round(np.mean([predicted[i] is not None for i in static])) if static else None,
        "readings": dict(sorted(states.items())),
        "per_action_recall": {label: _round(np.mean([predicted[i] == label for i in known
                                                     if segments[i].label == label]))
                              for label in present},
    }


def _round(value, digits=3):
    return None if value is None or not math.isfinite(value) else round(float(value), digits)


def evaluate(encoder, codes, train, test, segments):
    """Readings of the test segment indices with a library of the train (index, label) items."""
    return evaluate_with(library(encoder, codes, train), codes, test, segments)


def evaluate_with(lib, codes, test, segments):
    """Readings of the test segment indices, encoded as codes, with a library taught from anywhere."""
    test_segments = [segments[i] for i in test]
    readings, nearest, closed = [], [], []
    for i in test:
        code = codes[i]
        readings.append(lib.classify(code))
        relative = lib.distances({actions.WHOLE: code})
        nearest.append(min(relative.values()) if relative else math.inf)
        raw = {action: lib.distance(code.embedding, items)
               for action, items in lib.examples.items()} if code.embedding is not None else {}
        closed.append(dataset.ACTIONS[min(raw, key=raw.get)] if raw else None)
    return score(test_segments, readings, nearest, closed)


def actions_of(segments, indices):
    return [(i, segments[i].label) for i in indices if segments[i].label in dataset.ACTIONS]


# ---------------------------------------------------------------------------------------------------- calibration
def calibrate(segments, found):
    """Choose each encoder's base threshold, gate and spread rule on subjects 1-3, leaving one person out."""
    dev = [i for i, segment in enumerate(segments) if segment.subject in dataset.DEV_SUBJECTS]
    report = {}
    for approach, encoder in found.items():
        codes = encode(encoder, [segments[i].window for i in range(len(segments))])
        cached = Cached(encoder)
        options = []
        for gate in (0.0, .5, .7):
            for spread in (True, False):
                cached.gate, cached.spread = gate, spread
                folds = []
                for held in dataset.DEV_SUBJECTS:
                    train = actions_of(segments, [i for i in dev if segments[i].subject != held])
                    test = [i for i in dev if segments[i].subject == held]
                    lib = library(cached, codes, train)
                    raw = [(i, {a: lib.distance(codes[i].embedding, items)
                                if codes[i].embedding is not None else math.inf for a, items in lib.examples.items()})
                           for i in test]
                    folds.append((lib, test, raw))
                base = encoder.threshold
                grid = np.quantile([d for _, _, raws in folds for _, raw in raws for d in raw.values()
                                    if math.isfinite(d)], np.linspace(.002, .6, 120))
                best = None
                for tau in grid:
                    cached.threshold = float(tau)
                    accepted = other = known = 0
                    other_accepted = static = static_accepted = 0
                    for lib, test, _ in folds:
                        lib.encoder.threshold = float(tau)
                        lib.thresholds = {a: lib._threshold(items) for a, items in lib.examples.items()}
                        for i in test:
                            reading = lib.classify(codes[i])
                            label = segments[i].label
                            hit = reading.state == actions.RECOGNIZED
                            if label in dataset.ACTIONS:
                                known += 1
                                accepted += hit and reading.name == label
                            elif label in dataset.OTHER:
                                other += 1
                                other_accepted += hit
                            else:
                                static += 1
                                static_accepted += hit
                    if other_accepted / other <= FAR_TARGET:
                        best = (float(tau), accepted / known, other_accepted / other, static_accepted / static)
                cached.threshold = base
                if best is not None:
                    options.append({"gate": gate, "spread_rule": spread, "threshold": round(best[0], 4),
                                    "known_recognized_correctly": round(best[1], 3),
                                    "false_acceptance_other": round(best[2], 3),
                                    "false_acceptance_static": round(best[3], 3)})
        options.sort(key=lambda option: (-option["known_recognized_correctly"], option["false_acceptance_static"]))
        report[approach] = {"encoder": encoder.key, "chosen": options[0] if options else None, "options": options}
        print(json.dumps({approach: report[approach]["chosen"]}), flush=True)
    return report


# ---------------------------------------------------------------------------------------------------- perturbations
def live_rate(window, rng, hz=LIVE_HZ, jitter=.3):
    """Keep the observation nearest each tick of a jittered hz schedule, as the live preview samples."""
    ticks = window.times[0] + np.cumsum(np.r_[0, (1 + rng.uniform(-jitter, jitter, 1000)) / hz])
    ticks = ticks[ticks <= window.times[-1]]
    keep = sorted(set(np.abs(window.times[None, :] - ticks[:, None]).argmin(axis=1).tolist()))
    return motion.Window(window.times[keep], window.boxes[keep], window.joints[keep], window.frame_size)


def occlude_lower(window, rng=None):
    joints = window.joints.copy()
    joints[:, 11:, 2] = 0.0
    return motion.Window(window.times, window.boxes, joints, window.frame_size)


def drop_joints(window, rng, share=.3):
    joints = window.joints.copy()
    joints[..., 2] = np.where(rng.random(joints.shape[:2]) < share, 0.0, joints[..., 2])
    return motion.Window(window.times, window.boxes, joints, window.frame_size)


def drop_frames(window, rng, share=.5):
    keep = np.r_[True, rng.random(len(window.times) - 2) >= share, True]
    return motion.Window(window.times[keep], window.boxes[keep], window.joints[keep], window.frame_size)


def faster(factor):
    def change(window, rng=None):
        return motion.Window(window.times[0] + (window.times - window.times[0]) / factor, window.boxes,
                             window.joints, window.frame_size)
    return change


PERTURBATIONS = {"live_4hz": live_rate, "lower_body_hidden": occlude_lower, "joints_dropped_30pct": drop_joints,
                 "frames_dropped_50pct": drop_frames, "twice_as_fast": faster(2.0), "half_speed": faster(.5)}


# ---------------------------------------------------------------------------------------------------- streaming
SHORT_ACTION = 2.0  # seconds: labelled actions shorter than this are the short ones


def stream(lib, window, movements=True, step=actions.EVAL_STEP):
    """Run one clip's observations through TrackSegments and ActionTracker as the pipeline does."""
    segments = TrackSegments()
    tracker = actions.ActionTracker(segments, lib, step=step, movements=movements)
    for t, box, joints in zip(window.times, window.boxes, window.joints):
        ids = segments.observe([(1, box.tolist())], float(t))
        tracker.observe([(1, box.tolist(), None if np.isnan(joints).all() else joints)], ids, float(t),
                        window.frame_size)
    segments.close(float(window.times[-1]))
    tracker.close()
    return tracker


def streaming(lib, truth, windows, live, rng, movements=True, step=actions.EVAL_STEP):
    """Event measures of a library (or of the library a function gives for each clip) on whole clips. truth is
    {clip: [Segment]}. A labelled action is found when a recognized interval of its name overlaps it within half a
    second; a recognized interval is right when it overlaps a labelled action of its name."""
    found = missed = correct = wrong = short = short_found = 0
    wrong_by_truth, by_action = Counter(), {label: [0, 0] for label in dataset.ACTIONS}
    seconds, evaluations, encoded = 0.0, 0, 0
    for clip in sorted(truth):
        window = live_rate(windows[clip], rng) if live else windows[clip]
        tracker = stream(lib(clip) if callable(lib) else lib, window, movements, step)
        seconds += window.duration
        evaluations += tracker.evaluations
        encoded += tracker.encoded
        recognized = [item for item in tracker.intervals.closed if item.state == actions.RECOGNIZED]
        for segment in truth[clip]:
            if segment.label not in dataset.ACTIONS:
                continue
            hit = any(item.name == segment.label and item.start < segment.end + .5 and item.end > segment.start - .5
                      for item in recognized)
            found += hit
            missed += not hit
            by_action[segment.label][0] += hit
            by_action[segment.label][1] += 1
            if segment.end - segment.start < SHORT_ACTION:
                short += 1
                short_found += hit
        for item in recognized:
            overlapping = [s for s in truth[clip] if s.start < item.end and s.end > item.start]
            if any(s.label == item.name for s in overlapping):
                correct += 1
            else:
                wrong += 1
                wrong_by_truth[max(overlapping, key=lambda s: min(s.end, item.end) - max(s.start, item.start)).label
                               if overlapping else "unlabelled"] += 1
    recall, precision = found / max(1, found + missed), correct / max(1, correct + wrong)
    return {"labelled_actions": found + missed, "event_recall": _round(recall),
            "recognized_intervals": correct + wrong, "interval_precision": _round(precision),
            "event_f1": _round(2 * recall * precision / max(1e-9, recall + precision)),
            "short_actions": short, "short_action_recall": _round(short_found / max(1, short)),
            "recall_by_action": {label: f"{hit}/{total}" for label, (hit, total) in by_action.items() if total},
            "wrong_intervals_by_true_label": dict(sorted(wrong_by_truth.items())),
            "wrong_intervals_per_minute": _round(wrong / seconds * 60), "seconds": round(seconds, 1),
            "readings": evaluations, "windows_encoded_per_minute": _round(encoded / seconds * 60, 1)}


def truth_of(segments, clips):
    truth = defaultdict(list)
    for segment in segments:
        if segment.clip in clips:
            truth[segment.clip].append(segment)
    return truth


def streaming_both(lib, truth, windows, rng):
    """Whole clips at the videos' own rate and at the live preview's, read on movements and on fixed windows. Both
    ways of reading see the same frames at the live rate."""
    start = rng.bit_generator.state
    again = np.random.default_rng()
    again.bit_generator.state = start
    return {"full_rate": {"movements": streaming(lib, truth, windows, False, rng, True),
                          "fixed_windows": streaming(lib, truth, windows, False, rng, False)},
            "live_4hz": {"movements": streaming(lib, truth, windows, True, rng, True),
                         "fixed_windows": streaming(lib, truth, windows, True, again, False)}}


# ---------------------------------------------------------------------------------------------------- ablations
class Remembered:
    """An encoder that remembers every window it encoded, so settings that read the same windows don't encode them
    again. For the ablations only: what is varied there never changes a window's embedding."""

    def __init__(self, encoder):
        self.encoder, self.memo = encoder, {}
        for name in ("name", "threshold", "gate", "spread", "rounding", "key", "nearest", "distance"):
            setattr(self, name, getattr(encoder, name))

    def encode_many(self, items):
        keys = []
        for window, start, end in items:
            first = window.times[0] if start is None else start
            last = window.times[-1] if end is None else end
            seen = window.between(first - motion.MAX_FILL_GAP - .05, last + motion.MAX_FILL_GAP + .05)
            keys.append((round(float(first), 4), round(float(last), 4), seen.times.tobytes(), seen.joints.tobytes()))
        fresh = [index for index, key in enumerate(keys) if key not in self.memo]
        for index, encoding in zip(fresh, self.encoder.encode_many([items[index] for index in fresh])):
            self.memo[keys[index]] = encoding
        return [self.memo[key] for key in keys]


class changed:
    """with changed(module, NAME=value): the module's constant has another value inside the block."""

    def __init__(self, module, **values):
        self.module, self.values = module, values

    def __enter__(self):
        self.saved = {name: getattr(self.module, name) for name in self.values}
        for name, value in self.values.items():
            setattr(self.module, name, value)

    def __exit__(self, *error):
        for name, value in self.saved.items():
            setattr(self.module, name, value)


def ablate(segments, windows, encoder):
    """One setting changed at a time, on the development people only, each held out in turn while the other two
    teach. Every row is the same clips, scored the same way, at the videos' rate and at the live preview's."""
    dev = [i for i, segment in enumerate(segments) if segment.subject in dataset.DEV_SUBJECTS]
    remembered = Remembered(encoder)
    codes = encode(remembered, [segment.window for segment in segments])
    truth = truth_of(segments, {segments[i].clip for i in dev})
    person = {segment.clip: segment.subject for segment in segments}
    base = encoder.threshold

    def measure(movements=True, step=actions.EVAL_STEP, threshold=1.0, nearest=None, length=None):
        remembered.threshold = base * threshold
        remembered.nearest = encoder.nearest if nearest is None else nearest
        libraries = {}
        for held in dataset.DEV_SUBJECTS:
            lib = library(remembered, codes, actions_of(segments, [i for i in dev if segments[i].subject != held]))
            if length is not None:
                lib.durations = {action: length for action in lib.durations}
            libraries[held] = lib
        row = {}
        for rate in ("full_rate", "live_4hz"):
            result = streaming(lambda clip: libraries[person[clip]], truth, windows, rate == "live_4hz",
                               np.random.default_rng(SEED), movements, step)
            row[rate] = {key: result[key] for key in (
                "event_f1", "event_recall", "interval_precision", "short_action_recall", "recall_by_action",
                "wrong_intervals_per_minute", "windows_encoded_per_minute")}
        remembered.threshold, remembered.nearest = base, encoder.nearest
        return row

    rows = {}

    def add(name, **settings):
        rows[name] = measure(**settings)
        print(json.dumps({name: {rate: (r["event_f1"], r["short_action_recall"]) for rate, r in rows[name].items()}}),
              flush=True)

    add("movements")
    add("fixed_windows", movements=False)
    for threshold in (.8, 1.2):
        add(f"movements, threshold x{threshold:g}", threshold=threshold)
        add(f"fixed_windows, threshold x{threshold:g}", movements=False, threshold=threshold)
    for agreeing in (1, 3):
        with changed(actions, AGREEING_READINGS=agreeing):
            add(f"fixed_windows, {agreeing} agreeing", movements=False)
            add(f"movements, {agreeing} agreeing while it goes on")
    for step in (.25, 1.0):
        add(f"fixed_windows, a reading every {step:g} s", movements=False, step=step)
    for length in (1.0, 1.5, 2.0, 3.0):
        add(f"fixed_windows, every window {length:g} s", movements=False, length=length)
    for nearest, name in ((1, "the nearest demonstration"), (10 ** 6, "all demonstrations")):
        add(f"movements, distance to {name}", nearest=nearest)
    with changed(actions, ONGOING_STEP=actions.EVAL_STEP):
        add(f"movements, read every {actions.EVAL_STEP:g} s while it goes on")
    with changed(motion, MIN_MOVEMENT=1.5):
        add("movements, none shorter than 1.5 s")
    with changed(motion, MAX_MOVEMENT=2.0):
        add("movements, none longer than 2 s")
    return {"encoder": encoder.key, "threshold": base, "subjects": dataset.DEV_SUBJECTS,
            "labelled_actions": sum(segment.label in dataset.ACTIONS for clip in truth.values() for segment in clip),
            "rows": rows}


# ---------------------------------------------------------------------------------------------------- style
def style_vectors(segments, indices):
    vectors = {}
    for i in indices:
        steps = motion.read_steps(segments[i].window)
        if steps is not None and steps.readable_share >= motion.MIN_READABLE_SHARE:
            values = motion.style_statistics(steps, segments[i].window.duration)
            vectors[i] = np.array([np.nan if values[key] is None else values[key] for key in motion.STYLE_FIELDS])
    return vectors


def leave_one_clip_out(vectors, segments, target, group):
    """Nearest-centroid accuracy of predicting target (subject or label) from z-scored vectors, holding out each
    recording in turn and comparing only within the same group (an action, or everything)."""
    hits = trials = 0
    for i, vector in vectors.items():
        pool = [j for j in vectors if segments[j].clip != segments[i].clip and group(j) == group(i)]
        classes = sorted({target(j) for j in pool})
        if target(i) not in classes or len(classes) < 2:
            continue
        matrix = np.array([vectors[j] for j in pool])
        mean, spread = np.nanmean(matrix, axis=0), np.nanstd(matrix, axis=0) + 1e-6
        centroids = {c: np.nanmean([(vectors[j] - mean) / spread for j in pool if target(j) == c], axis=0)
                     for c in classes}
        z = (vector - mean) / spread
        distances = {c: np.sqrt(np.nanmean((z - centroid) ** 2)) for c, centroid in centroids.items()}
        hits += min(distances, key=distances.get) == target(i)
        trials += 1
    return _round(hits / trials) if trials else None, trials


def style_protocol(segments, codes_c):
    known = [i for i, segment in enumerate(segments) if segment.label in dataset.ACTIONS]
    styles = style_vectors(segments, known)
    subject, label = (lambda j: segments[j].subject), (lambda j: segments[j].label)
    out = {"segments": len(styles), "chance_subject": .25, "chance_action": _round(1 / len(dataset.ACTIONS))}
    out["style_subject_within_action"] = leave_one_clip_out(styles, segments, subject, label)[0]
    out["style_action"] = leave_one_clip_out(styles, segments, label, lambda j: 0)[0]
    if codes_c is not None:
        embeddings = {i: codes_c[i].embedding for i in known if codes_c[i].embedding is not None}
        out["action_embedding_subject_within_action"] = leave_one_clip_out(embeddings, segments, subject, label)[0]
        out["action_embedding_action"] = leave_one_clip_out(embeddings, segments, label, lambda j: 0)[0]
    profiles = {}
    for action in ("sit_down", "stand_up", "fall", "walk"):
        rows = defaultdict(list)
        for i, vector in styles.items():
            if segments[i].label == action:
                rows[segments[i].subject].append(vector)
        profiles[action] = {person: {key: _round(float(np.nanmedian([row[k] for row in values])), 2)
                                     for k, key in enumerate(motion.STYLE_FIELDS)
                                     if key in ("duration_seconds", "mean_speed", "forward_lean_degrees", "smoothness")}
                            | {"n": len(values)} for person, values in sorted(rows.items())}
    out["median_style_by_subject"] = profiles
    out["across_occasions"] = style_sessions(segments, styles)
    return out


def style_sessions(segments, styles):
    """Whether a person does an action the same way on another occasion. Style vectors are z-scored within each
    action; the distance of two performances is the root mean square difference over the fields both have. Pairs of
    performances of one action are sorted into: the same person on the same occasion (in another clip), the same
    person on another occasion, and two different people. Reports each kind's count and median distance, the
    chance that a same-person pair from different occasions is closer than a different-person pair (.5: style says
    nothing about who it was), and the same chance for each field alone."""
    sessions = dataset.recording_sessions()
    pairs = {"same_person_same_occasion": [], "same_person_other_occasion": [], "different_people": []}
    by_field = {key: {"same": [], "different": []} for key in motion.STYLE_FIELDS}
    for action in dataset.ACTIONS:
        members = [i for i in styles if segments[i].label == action]
        if len(members) < 3:
            continue
        matrix = np.array([styles[i] for i in members])
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            z = (matrix - np.nanmean(matrix, axis=0)) / (np.nanstd(matrix, axis=0) + 1e-6)
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                first, second = segments[members[a]], segments[members[b]]
                if first.clip == second.clip:
                    continue
                difference = z[a] - z[b]
                if not np.isfinite(difference).any():
                    continue
                distance = float(np.sqrt(np.nanmean(difference ** 2)))
                if first.subject != second.subject:
                    kind = "different_people"
                elif sessions[first.clip] == sessions[second.clip]:
                    kind = "same_person_same_occasion"
                else:
                    kind = "same_person_other_occasion"
                pairs[kind].append(distance)
                if kind != "same_person_same_occasion":
                    side = "same" if kind == "same_person_other_occasion" else "different"
                    for k, key in enumerate(motion.STYLE_FIELDS):
                        if np.isfinite(difference[k]):
                            by_field[key][side].append(abs(float(difference[k])))
    occasions = {person: len({sessions[segment.clip] for segment in segments if segment.subject == person})
                 for person in sorted({segment.subject for segment in segments})}
    return {"occasions_by_subject": occasions,
            "pairs": {kind: {"n": len(values), "median_distance": _round(float(np.median(values))) if values else None}
                      for kind, values in pairs.items()},
            "same_person_other_occasion_closer_than_different_people":
                auroc(pairs["same_person_other_occasion"], pairs["different_people"]),
            "same_occasion_closer_than_other_occasion":
                auroc(pairs["same_person_same_occasion"], pairs["same_person_other_occasion"]),
            "by_field": {key: auroc(values["same"], values["different"]) for key, values in by_field.items()}}


# ---------------------------------------------------------------------------------------------------- other checks
def mislabel_protocol(encoder, codes, segments, dev, test, rng):
    """5-shot episodes with one demonstration given another action's label."""
    clean, dirty, flagged, false_flags, checks = [], [], 0, 0, 0
    by_label = defaultdict(list)
    for i in dev:
        if segments[i].label in dataset.ACTIONS and codes[i].embedding is not None:
            by_label[segments[i].label].append(i)
    known_test = [i for i in test if segments[i].label in dataset.ACTIONS]
    for _ in range(EPISODES):
        chosen = {label: list(rng.choice(items, min(5, len(items)), replace=False))
                  for label, items in by_label.items()}
        items = [(i, label) for label, picks in chosen.items() for i in picks]
        wrong_label = rng.choice([label for label in dataset.ACTIONS if label != dataset.ACTIONS[0]])
        victim = chosen[dataset.ACTIONS[0]][0]  # a walk demonstration labelled as something else
        dirty_items = [(i, wrong_label if i == victim else label) for i, label in items]
        for name, pool in (("clean", items), ("dirty", dirty_items)):
            lib = library(encoder, codes, pool)
            correct = np.mean([lib.classify(codes[i]).name == segments[i].label for i in known_test])
            (clean if name == "clean" else dirty).append(correct)
        # Enrol the mislabelled one last: does the check notice?
        before = library(encoder, codes, [(i, label) for i, label in dirty_items if i != victim])
        flagged += before.suspicious(dataset.ACTIONS.index(wrong_label), codes[victim].embedding) is not None
        for i, label in items[:5]:
            rest = library(encoder, codes, [(j, other) for j, other in items if j != i])
            false_flags += rest.suspicious(dataset.ACTIONS.index(label), codes[i].embedding) is not None
            checks += 1
    return {"episodes": EPISODES, "accuracy_clean": _round(np.mean(clean)),
            "accuracy_one_mislabelled": _round(np.mean(dirty)), "mislabelled_flagged": _round(flagged / EPISODES),
            "clean_demonstrations_flagged": _round(false_flags / checks)}


def restart_protocol(encoder, segments, dev, test):
    """Enrol through the SQLite store, close it, reopen it in a new connection, and compare every reading."""
    from home_tower import action_store, household, presence
    known = [i for i in dev if segments[i].label in dataset.ACTIONS][::3]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "history.sqlite3"
        history = presence.PresenceHistory(path)
        store = action_store.ActionStore(household.Household(history))
        names = {}
        for i in known:
            label = segments[i].label
            if label not in names:
                names[label] = store.create_action(label.replace("_", " "))
            store.add_demonstration(names[label], segments[i].window, profile=None, segment=None, source="evaluation",
                                    approved=True)
        first = store.library(encoder)
        codes = [encoder.encode(segments[i].window) for i in test]
        before = [first.classify(code) for code in codes]
        exact = actions.build_library(encoder, {action: name for name, action in names.items()},
                                      [(names[segments[i].label], segments[i].window, i) for i in known])
        unquantized = [exact.classify(code) for code in codes]
        history.db.close()
        history = presence.PresenceHistory(path)
        second = action_store.ActionStore(household.Household(history)).library(encoder)
        after = [second.classify(code) for code in codes]
        history.db.close()
        size = path.stat().st_size
    same = all((a.state, a.name, a.score) == (b.state, b.name, b.score) for a, b in zip(before, after))
    agree = np.mean([(a.state, a.name) == (b.state, b.name) for a, b in zip(before, unquantized)])
    return {"demonstrations": len(known), "test_segments": len(test), "identical_readings_after_restart": same,
            "readings_same_as_unstored_float64": _round(agree), "database_bytes": size}


def crossing_protocol(lib):
    """Real two-person poses through segments and buffers: no reading may mix two people."""
    import gzip
    if not TWO_PERSON.exists():
        return {"skipped": f"{TWO_PERSON} not found"}
    clip = json.loads(gzip.open(TWO_PERSON).read())
    segments = TrackSegments()
    tracker = actions.ActionTracker(segments, lib)
    spans, mixed = {}, 0
    for frame in clip["frames"]:
        tracked = [pose for pose in frame["poses"] if pose[0] is not None]
        ids = segments.observe([(pose[0], pose[1]) for pose in tracked], frame["t"])
        for track, segment in ids.items():
            spans.setdefault(segment, track)
            mixed += spans[segment] != track
        tracker.observe([(pose[0], pose[1], pose[2]) for pose in tracked], ids, frame["t"], (640, 360))
    end = clip["frames"][-1]["t"]
    segments.close(end)
    tracker.close()
    bounds = {segment: (start, stop) for segment, _, start, stop, _ in segments.segments}
    outside = sum(not (bounds[item.segment][0] - 1e-6 <= item.start and item.end <= bounds[item.segment][1] + 1e-6)
                  for item in tracker.intervals.closed)
    return {"frames": len(clip["frames"]), "segments": len(bounds),
            "segments_ended_by": dict(Counter(ended for *_, ended in segments.segments)),
            "segment_with_two_tracks": mixed, "intervals": len(tracker.intervals.closed),
            "intervals_outside_their_segment": outside}


def latency(encoder, lib, segments, test, repeats=3):
    """Milliseconds per window to encode one window at a time and to match it, the best of repeats: other work on the
    machine only ever adds time."""
    windows = [segments[i].window for i in test[:60]]
    encode_best = match_best = math.inf
    for _ in range(repeats):
        started = time.perf_counter()
        codes = [encoder.encode(window) for window in windows]
        encoded = time.perf_counter()
        for code in codes:
            lib.classify(code)
        matched = time.perf_counter()
        encode_best, match_best = min(encode_best, encoded - started), min(match_best, matched - encoded)
    return {"encode_ms_per_window": round(encode_best / len(windows) * 1000, 2),
            "match_ms_per_window": round(match_best / len(windows) * 1000, 2)}


# ---------------------------------------------------------------------------------------------------- run
def run(segments, windows, found, missing):
    rng = np.random.default_rng(SEED)
    dev = [i for i, segment in enumerate(segments) if segment.subject in dataset.DEV_SUBJECTS]
    test = [i for i, segment in enumerate(segments) if segment.subject in dataset.TEST_SUBJECTS]
    out = {"data": {"segments_by_label": dict(sorted(Counter(segment.label for segment in segments).items())),
                    "dev_subjects": dataset.DEV_SUBJECTS, "test_subjects": dataset.TEST_SUBJECTS,
                    "test_segments_by_label": dict(sorted(Counter(segments[i].label for i in test).items()))},
           "skipped_approaches": missing, "approaches": {}}
    codes_by = {}
    for approach, encoder in found.items():
        started = time.perf_counter()
        codes = encode(encoder, [segment.window for segment in segments])
        codes_by[approach] = codes
        cached = Cached(encoder)
        result = {"encoder": encoder.key, "threshold": encoder.threshold, "gate": encoder.gate,
                  "spread": encoder.spread, "encode_seconds_all_segments": round(time.perf_counter() - started, 1)}
        result["held_out_person"] = evaluate(cached, codes, actions_of(segments, dev), test, segments)
        result["dev_leave_one_person_out"] = {
            held: evaluate(cached, codes, actions_of(segments, [i for i in dev if segments[i].subject != held]),
                           [i for i in dev if segments[i].subject == held], segments)
            for held in dataset.DEV_SUBJECTS}
        few = {}
        pool = defaultdict(list)
        for i, label in actions_of(segments, dev):
            if codes[i].embedding is not None:
                pool[label].append(i)
        for shots in FEW_SHOT:
            runs = []
            for _ in range(EPISODES):
                train = [(i, label) for label, items in pool.items()
                         for i in rng.choice(items, min(shots, len(items)), replace=False)]
                runs.append(evaluate(cached, codes, train, test, segments))
            few[f"{shots}_shot"] = {key: {"mean": _round(np.mean([r[key] for r in runs if r[key] is not None])),
                                          "std": _round(np.std([r[key] for r in runs if r[key] is not None]))}
                                    for key in FEW_SHOT_KEYS}
        result["few_shot_held_out_person"] = few
        # The same person in later recordings: enrol from one person's other clips, test on each clip in turn.
        same = []
        for person in dataset.DEV_SUBJECTS + dataset.TEST_SUBJECTS:
            mine = [i for i, segment in enumerate(segments) if segment.subject == person]
            for clip in sorted({segments[i].clip for i in mine}):
                held = [i for i in mine if segments[i].clip == clip and segments[i].label in dataset.ACTIONS]
                if not held:
                    continue
                train = actions_of(segments, [i for i in mine if segments[i].clip != clip])
                lib = library(cached, codes, train)
                same += [lib.classify(codes[i]).name == segments[i].label for i in held]
        result["same_person_other_recordings"] = {"segments": len(same), "recognized_correctly": _round(np.mean(same))}
        perturbed = {}
        for name, change in PERTURBATIONS.items():
            changed = [change(segments[i].window, rng) for i in test]
            pcodes = list(codes)
            for i, code in zip(test, encode(encoder, changed)):
                pcodes[i] = code
            perturbed[name] = {key: value for key, value in evaluate(cached, pcodes, actions_of(segments, dev), test,
                                                                       segments).items()
                               if key in PERTURBED_KEYS}
        result["held_out_person_perturbed"] = perturbed
        result["streaming_held_out_person"] = streaming_both(
            library(cached, codes, actions_of(segments, dev)),
            truth_of(segments, {segments[i].clip for i in test}), windows, rng)
        result["mislabelled_demonstrations"] = mislabel_protocol(cached, codes, segments, dev, test, rng)
        lib = library(cached, codes, actions_of(segments, dev))
        result["latency"] = latency(encoder, lib, segments, test)
        result["restart"] = restart_protocol(encoder, segments, dev, test)
        out["approaches"][approach] = result
        print(json.dumps({approach: result["held_out_person"]}), flush=True)
    best = "C" if "C" in found else "A"
    out["crossing_two_person_clip"] = crossing_protocol(library(Cached(found[best]), codes_by[best],
                                                                actions_of(segments, dev)))
    out["style"] = style_protocol(segments, codes_by.get("C"))
    if "C" in found:
        from home_tower import projection
        out["projection_heads"] = projection.evaluate(segments, codes_by["C"], dataset, SEED)
    out["memory_max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return out


# ---------------------------------------------------------------------------------------------------- fresh people
def fresh(found):
    """Every setting as chosen on GMDCSA24's development people, on CAUCAFall: ten other people in another home,
    whose results chose nothing. Two questions, both fixed before any CAUCAFall result was seen. cross_dataset: taught
    by the three development people, does it recognize these ten? within_dataset: taught by CAUCAFall's people 1 to
    5 (their own labelled actions), does it recognize people 6 to 10?"""
    home, _, _ = dataset.load()
    segments, windows, skipped = dataset.load(source=dataset.CAUCAFALL)
    if skipped.get("poses not cached"):
        raise SystemExit("CAUCAFall's poses are not all cached yet: this test is run once, on all of it")
    dev = [i for i, segment in enumerate(home) if segment.subject in dataset.DEV_SUBJECTS]
    teachers = [i for i, segment in enumerate(segments) if int(segment.subject) <= 5]
    learners = [i for i, segment in enumerate(segments) if int(segment.subject) > 5]
    everyone = list(range(len(segments)))
    out = {"data": {"clips": len(windows), "subjects": sorted({segment.subject for segment in segments}, key=int),
                    "segments_by_label": dict(sorted(Counter(segment.label for segment in segments).items())),
                    "skipped": dict(sorted(skipped.items()))}, "approaches": {}}
    for approach, encoder in found.items():
        cached = Cached(encoder)
        home_codes = encode(encoder, [segment.window for segment in home])
        codes = encode(encoder, [segment.window for segment in segments])
        result = {"encoder": encoder.key, "threshold": encoder.threshold}
        for name, lib, test in (
                ("cross_dataset", library(cached, home_codes, actions_of(home, dev)), everyone),
                ("within_dataset", library(cached, codes, actions_of(segments, teachers)), learners)):
            result[name] = {
                "demonstrations_by_action": {dataset.ACTIONS[action]: len(items)
                                             for action, items in sorted(lib.examples.items())},
                "segments": evaluate_with(lib, codes, test, segments),
                "streaming": streaming_both(lib, truth_of(segments, {segments[i].clip for i in test}), windows,
                                            np.random.default_rng(SEED))}
        out["approaches"][approach] = result
        print(json.dumps({approach: {name: result[name]["streaming"]["full_rate"]["movements"]
                                     for name in ("cross_dataset", "within_dataset")}}), flush=True)
    return out


TIMING_KEYS = {"encode_seconds_all_segments", "latency", "memory_max_rss_mb"}


def timing(segments, found):
    """The per-approach timing keys, measured as run() measures them."""
    dev = [i for i, segment in enumerate(segments) if segment.subject in dataset.DEV_SUBJECTS]
    test = [i for i, segment in enumerate(segments) if segment.subject in dataset.TEST_SUBJECTS]
    measured = {}
    for approach, encoder in found.items():
        started = time.perf_counter()
        codes = encode(encoder, [segment.window for segment in segments])
        seconds = round(time.perf_counter() - started, 1)
        lib = library(Cached(encoder), codes, actions_of(segments, dev))
        measured[approach] = {"encode_seconds_all_segments": seconds, "latency": latency(encoder, lib, segments, test)}
        print(json.dumps({approach: measured[approach]}), flush=True)
    return measured


def comparable(value):
    if isinstance(value, dict):
        return {key: comparable(item) for key, item in value.items() if key not in TIMING_KEYS}
    if isinstance(value, (list, tuple)):
        return [comparable(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--timing", action="store_true")
    mode.add_argument("--ablate", action="store_true")
    mode.add_argument("--fresh", action="store_true")
    parser.add_argument("--only", choices=("A", "B", "C"), help="with --calibrate: this approach alone")
    args = parser.parse_args()
    segments, windows, skipped = dataset.load()
    found, missing = encoders()
    if args.ablate:
        dev_only = [segment for segment in segments if segment.subject in dataset.DEV_SUBJECTS]
        best = found.get("C", found["A"])
        ABLATIONS.write_text(json.dumps(ablate(dev_only, windows, best), indent=2) + "\n")
        return
    if args.fresh:
        FRESH.write_text(json.dumps(fresh(found), indent=2) + "\n")
        return
    if args.calibrate:
        dev_only = [segment for segment in segments if segment.subject in dataset.DEV_SUBJECTS]
        chosen = {args.only: found[args.only]} if args.only else found
        print(json.dumps(calibrate(dev_only, chosen), indent=2))
        return
    if args.timing:
        saved = json.loads(RESULTS.read_text())
        for approach, values in timing(segments, found).items():
            saved["approaches"][approach].update(values)
        RESULTS.write_text(json.dumps(saved, indent=2) + "\n")
        return
    result = run(segments, windows, found, missing)
    result["data"]["skipped_short_or_unposed"] = dict(sorted(skipped.items()))
    text = json.dumps(result, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
    if args.run:
        RESULTS.write_text(text + "\n")
        print(text)
        return
    saved = json.loads(RESULTS.read_text())
    if comparable(json.loads(text)) != comparable(saved):
        print(text)
        sys.exit("results differ from results.json")
    print("results.json matches")


if __name__ == "__main__":
    main()
