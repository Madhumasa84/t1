"""Stage 13.3, task 1: teaching recordings when the camera is processed at only a few frames a second.

    .venv/bin/python checks/stage13_actions/low_fps.py             the sweep and the recognition guard, cached poses
    .venv/bin/python checks/stage13_actions/low_fps.py --sweep     the sweep alone (a minute or two, no encoder)
    .venv/bin/python checks/stage13_actions/low_fps.py --fidelity  embeddings at each rate against the full rate
    .venv/bin/python checks/stage13_actions/low_fps.py --guard     recognition at each rate: round-3 check, product
    .venv/bin/python checks/stage13_actions/low_fps.py --live-path real detection, tracking and pose on the clips
                                                                   live_teach.py teaches from, at each rate

The plan, the configurations and the selection rule are in stage13_3_protocol.md, written before this ran. Results go
to low_fps_results.json, one section per mode.

A camera at a given rate is simulated on the cached full-rate poses: a schedule of processing times at that rate,
each interval jittered by up to 25%, optionally with stalls (one or two frames not processed), and at each processing
time the cached observation nearest to it (within 0.1 s; none means the person was not detected). The observation
keeps the processing time, as the server's monotonic clock stamps it. Rates and draws use fixed seeds.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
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
from home_tower import actions, motion  # noqa: E402

RESULTS = HERE / "low_fps_results.json"
RATES = (2, 3, 4, 5)
STALLS = (0.0, .1)
JITTER = .25
NEAREST = .1  # seconds: a cached observation farther than this from a processing time was not seen then
PAGE_MARGIN = .3
SEED = 133
HIDDEN = (7, 9, 11, 12, 13, 14, 15, 16)  # left elbow and wrist, hips, knees, ankles: 4 of the 12 body joints remain
INSUFFICIENT = ("out of view 1.5 s", "out of view 2.5 s", "left before Stop", "pose lost in 70% of frames",
                "hips, legs and one arm hidden", "only 0.3 s", "standing still")
# Each configuration: (multiple of the median interval bridged, cap in seconds, minimum posed frames, judged from
# Record to Stop). The round-3 check is a bridge of 0 intervals (so the fixed MAX_FILL_GAP), no minimum, no span.
CONFIGS = {"round-3 check": (0.0, motion.MAX_FILL_GAP, 0, False),
           "span only": (0.0, motion.MAX_FILL_GAP, motion.MIN_POSES, True)}
CONFIGS.update({f"bridge {k:g} x, cap {cap:g} s": (k, cap, motion.MIN_POSES, True)
                for k in (2.0, 2.5, 3.0) for cap in (1.0, 1.25, 1.5)})
# What the product now ships (motion.py's constants), for the recognition guard and the live path.
CONFIGS["product"] = (motion.BRIDGE_INTERVALS, motion.MAX_BRIDGE_GAP, motion.MIN_POSES, True)


def write(section, value):
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results[section] = value
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")


@contextmanager
def configured(name):
    bridge, cap, poses, _ = CONFIGS[name]
    with ev.changed(motion, BRIDGE_INTERVALS=bridge, MAX_BRIDGE_GAP=cap, MIN_POSES=poses):
        yield


def judge(name, recording):
    """The problems a configuration finds in a (window, start, stop) recording."""
    window, start, stop = recording
    if not len(window.times):
        return ["nothing was observed"]
    span = CONFIGS[name][3]
    return motion.quality(window, start if span else None, stop if span else None).problems()


def schedule(start, stop, fps, rng, stall):
    """Processing times from start to stop for a camera at fps."""
    times, t = [], start + rng.uniform(0, 1 / fps)
    while t <= stop:
        times.append(t)
        step = (1 + rng.uniform(-JITTER, JITTER)) / fps
        if stall and rng.random() < stall:
            step += rng.integers(1, 3) / fps
        t += step
    return np.array(times)


def camera(window, start, stop, fps, rng, stall):
    """The observations a camera at fps makes of window between start and stop, stamped with its processing times."""
    ticks = schedule(start, stop, fps, rng, stall)
    if not len(window.times) or not len(ticks):
        return motion.Window(np.zeros(0), np.zeros((0, 4)), np.zeros((0, 17, 3)), window.frame_size)
    nearest = np.abs(window.times[None, :] - ticks[:, None]).argmin(axis=1)
    seen = np.abs(window.times[nearest] - ticks) <= NEAREST
    rows = nearest[seen]
    return motion.Window(ticks[seen], window.boxes[rows], window.joints[rows].copy(), window.frame_size)


def recordings():
    """Valid page recordings (window at full rate, start, stop, label, subject, clip) and the labelled still segments
    (sitting, standing, lying) at least 2 s long, of both development homes."""
    valid, still = [], []
    for key, source in (("G", dataset.GMDCSA24), ("C", dataset.CAUCAFALL)):
        segments, windows, _ = dataset.load(source=source)
        for segment in segments:
            whole = windows[segment.clip]
            if segment.label in dataset.ACTIONS:
                start = max(whole.times[0], segment.start - PAGE_MARGIN)
                stop = min(whole.times[-1], segment.end + PAGE_MARGIN)
                window = whole.between(start, stop)
                if len(window.times) > 1:
                    with configured("round-3 check"):
                        usable = not judge("round-3 check", (window, start, stop))
                    if usable:
                        valid.append((key, window, float(start), float(stop), segment))
            elif segment.label in ("sitting", "standing", "lying") and segment.end - segment.start >= 2.0:
                start, stop = segment.start + PAGE_MARGIN, segment.end - PAGE_MARGIN
                still.append((key, whole.between(start, stop), float(start), float(stop), segment))
    return valid, still


def degrade(kind, window, start, stop, rng):
    """A genuinely insufficient version of a valid full-rate recording, before the camera samples it, or None when
    the kind is applied after sampling."""
    middle = (start + stop) / 2
    if kind.startswith("out of view"):
        gone = float(kind.split()[3])
        keep = np.abs(window.times - middle) > gone / 2
        return motion.Window(window.times[keep], window.boxes[keep], window.joints[keep], window.frame_size), start, stop
    if kind == "left before Stop":
        keep = window.times <= start + .4 * (stop - start)
        return motion.Window(window.times[keep], window.boxes[keep], window.joints[keep], window.frame_size), start, stop
    if kind == "hips, legs and one arm hidden":
        joints = window.joints.copy()
        joints[:, HIDDEN, 2] = 0.0
        return motion.Window(window.times, window.boxes, joints, window.frame_size), start, stop
    if kind == "only 0.3 s":
        return window.between(start, start + .3), start, start + .3
    return window, start, stop


def lose_poses(window, rng, share=.7):
    joints = window.joints.copy()
    joints[rng.random(len(joints)) < share] = np.nan
    return motion.Window(window.times, window.boxes, joints, window.frame_size)


def sample(item, fps, rng, stall, kind=None):
    """One recording as the camera at fps makes it (fps None: the cached full rate), optionally made insufficient."""
    _, window, start, stop, _ = item
    if kind is not None and kind != "standing still":
        window, start, stop = degrade(kind, window, start, stop, rng)
    if fps is not None:
        window = camera(window, start, stop, fps, rng, stall)
    if kind == "pose lost in 70% of frames":
        window = lose_poses(window, rng)
    return window, start, stop


def sweep():
    started = time.time()
    valid, still = recordings()
    print(f"{len(valid)} valid recordings, {len(still)} still segments", flush=True)
    # Still segments count only where the round-3 check already refuses them at full rate (some labelled sitting or
    # standing has the person gesturing, which is movement): the question is whether a low rate lets them through.
    with configured("round-3 check"):
        still = [item for item in still if judge("round-3 check", sample(item, None, None, 0))]
    out = {"valid": dict(Counter(item[0] for item in valid)), "still_refused_at_full_rate": len(still), "configs": {}}
    for name in CONFIGS:
        row = {}
        with configured(name):
            for stall in STALLS:
                for fps in (None, *RATES):
                    rate = "full rate" if fps is None else f"{fps} fps"
                    cell = {}
                    for home in ("G", "C"):
                        rng = np.random.default_rng(SEED)
                        items = [item for item in valid if item[0] == home]
                        problems = [judge(name, sample(item, fps, rng, stall)) for item in items]
                        cell[f"valid refused {home}"] = round(float(np.mean([bool(p) for p in problems])), 3)
                        reasons = Counter(p.split(";")[0].split(" s ")[0].split(" only ")[0][:40]
                                          for found in problems for p in found)
                        cell[f"reasons {home}"] = dict(reasons.most_common(4))
                    for kind in INSUFFICIENT:
                        rng = np.random.default_rng(SEED)
                        pool = still if kind == "standing still" else valid
                        refused = [bool(judge(name, sample(item, fps, rng, stall, kind))) for item in pool]
                        cell[kind] = round(float(np.mean(refused)), 3)
                    row[f"{rate}, stalls {stall:g}"] = cell
        out["configs"][name] = row
        print(name, json.dumps({k: (v["valid refused G"], v["valid refused C"],
                                    min(v[kind] for kind in INSUFFICIENT)) for k, v in row.items()}), flush=True)
    eligible = {name: row for name, row in out["configs"].items()
                if all(cell[kind] >= .95 for cell in row.values() for kind in INSUFFICIENT)}
    score = {name: (row["2 fps, stalls 0.1"]["valid refused G"] + row["2 fps, stalls 0.1"]["valid refused C"]) / 2
             for name, row in eligible.items()}
    best = min(score.values()) if score else None
    tied = [name for name in score if score[name] <= best + .01]
    chosen = min(tied, key=lambda name: (CONFIGS[name][1], CONFIGS[name][0])) if tied else None
    out["eligible"] = sorted(eligible)
    out["valid refused at 2 fps with stalls, eligible"] = {name: round(v, 3) for name, v in score.items()}
    out["chosen"] = chosen
    out["seconds"] = round(time.time() - started)
    print("chosen:", chosen, flush=True)
    write("sweep", out)
    return chosen


FAITHFUL = .069  # half the acceptance threshold: a low-rate recording this close to its full-rate self is faithful
BRIDGES = [(0.0, motion.MAX_FILL_GAP)] + [(k, cap) for k in (2.0, 2.5, 3.0) for cap in (1.0, 1.25, 1.5)]
LEAST_POSES = (2, 3, 4, 5)


def fidelity():
    """How close each valid recording's embedding at a low rate stays to the same recording's at the full rate,
    for every bridge and minimum number of posed frames: which refusals are of genuinely insufficient recordings."""
    started = time.time()
    encoder = round3.get_encoder()
    valid, still = recordings()
    with configured("round-3 check"):
        still = [item for item in still if judge("round-3 check", sample(item, None, None, 0))]
        full = embeddings(encoder, [(window, None, None) for _, window, _, _, _ in valid])
    settings = [(fps, stall) for stall in STALLS for fps in RATES]
    sampled, broken = {}, {}
    for fps, stall in settings:
        rng = np.random.default_rng(SEED)
        sampled[fps, stall] = [sample(item, fps, rng, stall) for item in valid]
        for kind in INSUFFICIENT:
            rng = np.random.default_rng(SEED)
            pool = still if kind == "standing still" else valid
            broken[fps, stall, kind] = [sample(item, fps, rng, stall, kind) for item in pool]
    out = {"faithful_within": FAITHFUL, "configs": {}}
    for bridge, cap in BRIDGES:
        with ev.changed(motion, BRIDGE_INTERVALS=bridge, MAX_BRIDGE_GAP=cap):
            span = bridge > 0
            quality = {key: [measure(item, span) for item in items] for key, items in {**sampled, **broken}.items()}
            distance = {}
            for key, items in sampled.items():
                low = embeddings(encoder, [(window, None, None) for window, _, _ in items])
                distance[key] = 1 - np.einsum("nd,nd->n", np.nan_to_num(low, nan=0.0), full)
                distance[key][~np.isfinite(low[:, 0]) | ~np.isfinite(full[:, 0])] = np.inf
            for least in ((0,) if bridge == 0 else LEAST_POSES):
                with ev.changed(motion, MIN_POSES=least):
                    name = "round-3 check" if bridge == 0 else f"bridge {bridge:g} x, cap {cap:g} s, {least} poses"
                    row = {"by_rate": {}}
                    faithful = {}
                    for fps, stall in settings:
                        accepted = np.array([q is not None and not q.problems() for q in quality[fps, stall]])
                        homes = np.array([item[0] for item in valid])
                        close = distance[fps, stall] <= FAITHFUL
                        faithful[fps, stall] = (accepted, close)
                        row["by_rate"][f"{fps} fps, stalls {stall:g}"] = {
                            "valid accepted G": round(float(accepted[homes == "G"].mean()), 3),
                            "valid accepted C": round(float(accepted[homes == "C"].mean()), 3),
                            "faithful of accepted": round(float(close[accepted].mean()), 3) if accepted.any() else None,
                            "faithful of refused": round(float(close[~accepted].mean()), 3)
                            if (~accepted).any() else None,
                            **{kind: round(float(np.mean([q is None or bool(q.problems())
                                                          for q in quality[fps, stall, kind]])), 3)
                               for kind in INSUFFICIENT}}
                    low_rates = [faithful[key] for key in faithful if key[0] in (2, 3)]
                    accepted = np.concatenate([a for a, _ in low_rates])
                    close = np.concatenate([c for _, c in low_rates])
                    row["faithful of accepted at 2-3 fps"] = round(float(close[accepted].mean()), 3)
                    high = [faithful[key] for key in faithful if key[0] in (4, 5)]
                    accepted = np.concatenate([a for a, _ in high])
                    close = np.concatenate([c for _, c in high])
                    row["faithful of accepted at 4-5 fps"] = round(float(close[accepted].mean()), 3)
                    row["least insufficient refused"] = min(cell[kind] for cell in row["by_rate"].values()
                                                            for kind in INSUFFICIENT)
                    two = row["by_rate"]["2 fps, stalls 0.1"]
                    row["valid accepted at 2 fps with stalls"] = round((two["valid accepted G"]
                                                                        + two["valid accepted C"]) / 2, 3)
                    out["configs"][name] = row
                    print(name, {k: v for k, v in row.items() if k != "by_rate"}, flush=True)
    reference = out["configs"]["round-3 check"]["faithful of accepted at 4-5 fps"]
    eligible = {name: row for name, row in out["configs"].items() if name != "round-3 check"
                and row["least insufficient refused"] >= .95
                and row["faithful of accepted at 2-3 fps"] >= reference - .05}
    best = max((row["valid accepted at 2 fps with stalls"] for row in eligible.values()), default=None)
    tied = [name for name, row in eligible.items() if row["valid accepted at 2 fps with stalls"] >= best - .01]

    def preference(name):
        bridge, cap, least = (float(part.split()[-2 if i < 2 else 0].rstrip("x")) for i, part in
                              enumerate(name.removeprefix("bridge ").split(", ")))
        return -least, cap, bridge

    out["reference faithful (round-3 check, 4-5 fps)"] = reference
    out["eligible"] = sorted(eligible)
    out["chosen"] = min(tied, key=preference) if tied else None
    out["seconds"] = round(time.time() - started)
    print("chosen:", out["chosen"], flush=True)
    write("fidelity", out)
    return out["chosen"]


def measure(recording, span):
    window, start, stop = recording
    if not len(window.times):
        return None
    return motion.quality(window, start if span else None, stop if span else None)


def embeddings(encoder, items):
    """(N, D) unit embeddings, NaN rows where a window is unreadable."""
    vectors, _ = round3.embed(encoder, items)
    return vectors


def guard(chosen):
    """Within-G streams with each person held out, the camera at each rate with stalls, taught only with the
    demonstrations each check accepts, recorded at that rate."""
    encoder = round3.get_encoder()
    g = round3.Domain("G")
    truth = ev.truth_of(g.segments, {s.clip for s in g.segments})
    person = {s.clip: subject for s, subject in zip(g.segments, g.subjects)}
    known = [(s, subject) for s, subject in zip(g.segments, g.subjects) if s.label in dataset.ACTIONS]
    out = {}
    for name in ("round-3 check", chosen):
        row = {}
        with configured(name):
            remembered = ev.Remembered(encoder)  # embeddings depend on the bridge: one memory per configuration
            for fps in RATES:
                started = time.time()
                rng = np.random.default_rng(SEED + fps)
                demos, refused = [], 0
                for s, subject in known:
                    whole = g.windows[s.clip]
                    start = max(whole.times[0], s.start - PAGE_MARGIN)
                    stop = min(whole.times[-1], s.end + PAGE_MARGIN)
                    recording = camera(whole.between(start, stop), start, stop, fps, rng, STALLS[1])
                    if len(recording.times) < 2 or judge(name, (recording, start, stop)):
                        refused += 1
                        continue
                    demos.append((s.label, subject, (recording, None, None)))
                libraries = {held: round3.teach(remembered, [(label, item) for label, subject, item in demos
                                                             if subject != held])
                             for held in sorted(set(g.subjects))}
                result = streams(lambda clip: libraries[person[clip]], truth, g.windows, fps, SEED + fps)
                result["demonstrations refused"] = f"{refused}/{len(known)}"
                row[f"{fps} fps"] = result
                print(name, fps, json.dumps(result), f"{time.time() - started:.0f} s", flush=True)
        out[name] = row
    write("guard", out)


def streams(lib_for, truth, windows, fps, seed):
    """round3.streams with the camera at fps with stalls, and the share of readings that were insufficient."""
    rng = np.random.default_rng(seed)
    events, wrong, correct, seconds, states = [], 0, 0, 0.0, Counter()
    for clip in sorted(truth):
        whole = windows[clip]
        window = camera(whole, whole.times[0], whole.times[-1], fps, rng, STALLS[1])
        if len(window.times) < 2:
            continue
        lib = round3.Logged(lib_for(clip))
        tracker = ev.stream(lib, window)
        seconds += window.duration
        states.update(reading.state for _, _, reading in lib.log)
        recognized = [i for i in tracker.intervals.closed if i.state == actions.RECOGNIZED]
        for segment in truth[clip]:
            if segment.label in dataset.ACTIONS:
                events.append((segment.label, round3.attribute(segment, lib.log, recognized)))
        for item in recognized:
            overlapping = [s for s in truth[clip] if s.start < item.end and s.end > item.start]
            if any(s.label == item.name.replace(" ", "_") for s in overlapping):
                correct += 1
            else:
                wrong += 1
    short = [e for e in events if e[0] in round3.SHORT_LABELS]
    return {"sit_stand_found": f"{sum(e[1] == 'found' for e in short)}/{len(short)}",
            "event_recall": round(sum(e[1] == "found" for e in events) / max(1, len(events)), 3),
            "interval_precision": round(correct / max(1, correct + wrong), 3),
            "wrong_per_minute": round(wrong / max(seconds, 1e-9) * 60, 2),
            "readings_insufficient": round(states[actions.INSUFFICIENT] / max(1, sum(states.values())), 3),
            "sit_stand_outcomes": dict(Counter(e[1] for e in short).most_common())}


def live_path():
    """The teaching events live_teach.py uses (both of its choices, 20 recordings of sit-downs and stand-ups) through
    the live server's people path in this process: frames shrunk to 640 pixels as JPEG, processed at each rate with
    stalls (each processing time takes the frame the clip has reached), real detection, ByteTrack, TrackSegments,
    pose and matched_joints, into an ActionTracker's motion buffers. Record and Stop are pressed as live_teach.py
    presses them, at the first processed frame 0.3 s before the labelled start and after its end; each recording is
    then judged by the round-3 check and the chosen configuration."""
    import live_teach
    from home_tower import compare_video as video
    from home_tower.household import TrackSegments
    chosen = "bridge 2.5 x, cap 1.25 s"  # the registered choice of the first sweep
    g = round3.Domain("G")
    events = {}
    for mixed in (False, True):
        for label in live_teach.TAUGHT:
            for segment in live_teach.choose(g.segments, label, mixed):
                events[(segment.clip, segment.start)] = segment
    by_clip = {}
    for segment in events.values():
        by_clip.setdefault(segment.clip, []).append(segment)
    detection, pose = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
    _, detector, object_classes = detection
    _, pose_model, pose_classes = pose
    out = {"recordings": len(events), "configurations": ["round-3 check", chosen]}
    for stall in STALLS:
        for fps in RATES:
            rng = np.random.default_rng(SEED + fps)
            judged = {name: Counter() for name in out["configurations"]}
            reasons = {name: Counter() for name in judged}
            rates = []
            started = time.time()
            for clip, segments in sorted(by_clip.items()):
                frames = decoded(live_teach.video_path(clip))
                ticks = schedule(frames[0][0], frames[-1][0], fps, rng, stall)
                tracker, people_segments = video.new_tracker(), TrackSegments()
                action_tracker = actions.ActionTracker(people_segments)
                pending = sorted(segments, key=lambda segment: segment.start)
                recording = None
                times = [t for t, _ in frames]
                for t in ticks:
                    frame = frames[max(0, int(np.searchsorted(times, t, side="right")) - 1)][1]
                    result = video.predict_frame(detector, frame, object_classes, tracker.args.track_low_thresh)
                    people, track_ids = video.track_people(frame, result, tracker)
                    ids = people_segments.observe(video.person_boxes(people, track_ids), t)
                    joints = []
                    if len(people):
                        found = video.predict_frame(pose_model, frame, pose_classes, video.DETECTION_CONFIDENCE)
                        joints = video.matched_joints(people, found, track_ids)
                    action_tracker.observe(joints, ids, t, (frame.shape[1], frame.shape[0]))
                    if recording is None and pending and t >= pending[0].start - PAGE_MARGIN and ids:
                        recording = (pending.pop(0), t)
                        action_tracker.start_recording(next(iter(ids.values())), t)
                    elif recording is not None and t >= recording[0].end + PAGE_MARGIN:
                        problems = judge_recording(action_tracker, recording[1], t, judged, reasons)
                        rates.append(problems)
                        recording = None
                if recording is not None:  # the clip ended before Stop: stop at its last processed frame
                    rates.append(judge_recording(action_tracker, recording[1], ticks[-1], judged, reasons))
                for segment in pending:  # nobody in view to record
                    for name in judged:
                        judged[name]["not recorded"] += 1
            key = f"{fps} fps, stalls {stall:g}"
            out[key] = {name: {**judged[name], "reasons": dict(reasons[name].most_common())} for name in judged}
            measured = [rate for rate in rates if rate is not None]
            out[key]["median frame rate while recording"] = round(float(np.median(measured)), 2) if measured else None
            out[key]["seconds"] = round(time.time() - started)
            print(key, json.dumps(out[key]), flush=True)
            write("live_path", out)


def decoded(path):
    """(time, frame) of every frame of a clip as live_teach.py sends it: shrunk to 640 pixels, JPEG quality 85."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        scale = 640 / max(image.shape[:2])
        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
        image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], cv2.IMREAD_COLOR)
        frames.append((len(frames) / fps, image))
    return frames


def judge_recording(action_tracker, start, stop, judged, reasons):
    """Stop a recording and judge it by each configuration; returns its frame rate."""
    try:
        context = action_tracker.stop_recording(stop, context=motion.ONSET_CONTEXT)
    except ValueError:
        for name in judged:
            judged[name]["refused"] += 1
            reasons[name]["the person left view or their track was lost"] += 1
        return None
    window = context.between(start, stop)
    for name in judged:
        with configured(name):
            found = judge(name, (window, start, stop))
        judged[name]["refused" if found else "accepted"] += 1
        reasons[name].update(problem.split(";")[0].split(" during")[0].split(" only")[0][:48] for problem in found)
    return motion.quality(window).frame_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--live-path", action="store_true")
    parser.add_argument("--fidelity", action="store_true")
    parser.add_argument("--guard", action="store_true", help="the recognition guard: round-3 check against product")
    args = parser.parse_args()
    if args.guard:
        return guard("product")
    if args.live_path:
        return live_path()
    if args.fidelity:
        return fidelity()
    chosen = sweep()
    if not args.sweep and chosen is not None:
        guard(chosen)


if __name__ == "__main__":
    main()
