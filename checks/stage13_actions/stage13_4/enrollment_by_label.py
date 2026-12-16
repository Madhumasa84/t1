"""Task 3: how often are fall and lie-down recordings refused, by which check, and why? Every labelled action of both
development homes, recorded from 0.3 s before the label to 0.3 s after (clipped to the clip), judged at full rate and
at 2-5 fps (10% stalls), by the round-3 check and the product. No encoder is used."""
import json, sys
from collections import Counter
import numpy as np
sys.path[:0] = ["checks/stage13_actions", "src"]  # run from the repository root
import low_fps as lf, dataset

out = {}
for key, source in (("G", dataset.GMDCSA24), ("C", dataset.CAUCAFALL)):
    segments, windows, _ = dataset.load(source=source)
    items = []
    for segment in segments:
        if segment.label not in dataset.ACTIONS:
            continue
        whole = windows[segment.clip]
        start = max(whole.times[0], segment.start - lf.PAGE_MARGIN)
        stop = min(whole.times[-1], segment.end + lf.PAGE_MARGIN)
        window = whole.between(start, stop)
        if len(window.times) > 1:
            items.append((key, window, float(start), float(stop), segment))
    for fps in (None, 4, 3, 2):
        for name in ("round-3 check", "product"):
            rng = np.random.default_rng(lf.SEED)
            refused, total, reasons, last_seen = Counter(), Counter(), Counter(), []
            with lf.configured(name):
                for item in items:
                    recording = lf.sample(item, fps, rng, .1) if fps else (item[1], item[2], item[3])
                    problems = lf.judge(name, recording)
                    label = item[4].label
                    total[label] += 1
                    if problems:
                        refused[label] += 1
                        if label in ("fall", "lie_down"):
                            reasons.update(p.split(" during")[0].split(";")[0][:40] for p in problems)
                    if label in ("fall", "lie_down") and fps is None and name == "product":
                        w = recording[0]
                        seen = w.times[np.isfinite(w.joints[:, 0, 0]) & (w.joints[:, :, 2].max(1) > 0)] \
                            if w.joints.shape[-1] > 2 else w.times
                        last_seen.append(round(float(recording[2] - seen[-1]), 2) if len(seen) else None)
            row = {label: f"{refused[label]}/{total[label]}" for label in sorted(total)}
            row["fall+lie reasons"] = dict(reasons.most_common(4))
            if last_seen:
                gaps = [g for g in last_seen if g is not None]
                row["fall+lie: unseen before Stop >0.6 s"] = f"{sum(g > .6 for g in gaps)}/{len(gaps)}"
            out[f"{key} {fps or 'full'} fps {name}"] = row
            print(f"{key} {fps or 'full'} {name}", json.dumps(row), flush=True)
json.dump(out, open("checks/stage13_actions/stage13_4/enrollment_by_label.json", "w"), indent=1)
