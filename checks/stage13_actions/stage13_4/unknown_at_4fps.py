"""Task 3: which unfamiliar movement does the bridge newly accept at ~4 fps, and by how much? action_eval's own run,
with its seed, captures C's live_4hz windows of the held-out person; their nearest distances (relative to the
threshold, 1 = at the threshold) are then computed with the fixed 0.6 s gap and with the bridge."""
import sys
import numpy as np
sys.path[:0] = ["checks/stage13_actions", "src"]  # run from the repository root
import action_eval as ae, dataset
from home_tower import motion

segments, windows, _ = dataset.load()
found, missing = ae.encoders()
captured = {}
original = ae.PERTURBATIONS["live_4hz"]
calls = []
def recording(window, rng):
    changed = original(window, rng)
    calls.append(changed)
    return changed
ae.PERTURBATIONS["live_4hz"] = recording
found = {"A": found["A"], "B": found["B"], "C": found["C"]}
ae.run(segments, windows, found, missing)  # same draws as --check
test = [i for i, s in enumerate(segments) if s.subject in dataset.TEST_SUBJECTS]
dev = [i for i, s in enumerate(segments) if s.subject in dataset.DEV_SUBJECTS]
n = len(test)
print("captured", len(calls), "expected", 3 * n)
c_windows = calls[2 * n: 3 * n]  # A, B, then C
encoder = found["C"]
cached = ae.Cached(encoder)
codes = ae.encode(encoder, [s.window for s in segments])
lib = ae.library(cached, codes, ae.actions_of(segments, dev))
out = []
for rule in ("fixed 0.6 s", "bridge"):
    if rule == "fixed 0.6 s":
        saved = motion.fill_gap
        motion.fill_gap = lambda times: motion.MAX_FILL_GAP
    pcodes = ae.encode(encoder, c_windows)
    if rule == "fixed 0.6 s":
        motion.fill_gap = saved
    rows = {}
    for i, code in zip(test, pcodes):
        if segments[i].label in dataset.OTHER:
            reading = lib.classify(code)
            rows[i] = (segments[i].label, segments[i].clip, round(float(ae.nearest_relative(lib, code)), 3),
                       reading.state, reading.name,
                       round(float(np.median(np.diff(c_windows[test.index(i)].times))), 3))
    out.append(rows)
for i in out[0]:
    a, b = out[0][i], out[1][i]
    print(a[0], a[1], "| fixed:", a[2], a[3], a[4], "| bridge:", b[2], b[3], b[4], "| median interval", a[5])
