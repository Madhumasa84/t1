"""Stage 13, third round: why new people fail, which rejection rule transfers, why short actions are missed.

    .venv/bin/python checks/stage13_actions/round3.py --diagnose   workstream 1, development data only
    .venv/bin/python checks/stage13_actions/round3.py --reject     workstream 2, development data only
    .venv/bin/python checks/stage13_actions/round3.py --short      workstream 3, development data only
    .venv/bin/python checks/stage13_actions/round3.py --heldout    MCFD, once, after every setting is frozen

What is chosen on what is fixed in round3_protocol.md, written before any of this ran. Each mode writes its own
section of round3_results.json. Development data are GMDCSA24 (G, four people) and CAUCAFall (C, ten people);
subjects are named with their dataset's letter (G1, C7) so that no two people share a name.
"""

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import action_eval as ev  # noqa: E402
import dataset  # noqa: E402
from home_tower import actions, motion  # noqa: E402

RESULTS = HERE / "round3_results.json"
DOMAINS = {"G": dataset.GMDCSA24, "C": dataset.CAUCAFALL, "M": dataset.MCFD}
ACTIONS = dataset.ACTIONS
FAR = .05  # the operating point: at most this share of the teaching home's `other` accepted
GATE = .7  # the product encoder's gate
MARGIN = actions.MARGIN
SEED = 13
MIRROR = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)


def write(section, value):
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results[section] = value
    RESULTS.write_text(json.dumps(results, indent=1, sort_keys=False) + "\n")


def r(value, digits=3):
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


# ---------------------------------------------------------------------------------------------------- data
class Domain:
    """One dataset's labelled segments and whole-clip windows."""

    def __init__(self, key):
        self.key = key
        self.segments, self.windows, self.skipped = dataset.load(source=DOMAINS[key])
        self.subjects = np.array([f"{key}{segment.subject}" for segment in self.segments])
        self.labels = np.array([segment.label for segment in self.segments])
        self.known = np.isin(self.labels, ACTIONS)
        self.other = np.isin(self.labels, dataset.OTHER)
        self.static = np.isin(self.labels, dataset.STATIC)

    def __len__(self):
        return len(self.segments)


def embed(encoder, items):
    """(N, D) unit embeddings, NaN where a window can't be read, and each window's movement energy. items are
    windows or (window, start, end)."""
    items = [item if isinstance(item, tuple) else (item, None, None) for item in items]
    codes = encoder.encode_many(items)
    size = next((len(code.embedding) for code in codes if code.embedding is not None), 256)
    vectors, energy = np.full((len(codes), size), np.nan), np.zeros(len(codes))
    for i, code in enumerate(codes):
        if code.embedding is not None:
            vectors[i] = code.embedding / np.linalg.norm(code.embedding)
        energy[i] = motion.energy(code.steps) if code.steps is not None else 0.0
    return vectors, energy


class Encoded:
    """A domain's segments encoded once: vectors (N, D) and energy (N,)."""

    def __init__(self, domain, vectors, energy):
        self.domain, self.vectors, self.energy = domain, vectors, energy

    def rows(self, mask):
        return np.flatnonzero(mask)


# ---------------------------------------------------------------------------------------------------- libraries
class Lib:
    """Teaching examples (the known-action rows of some segments) for the numpy rejection rules."""

    def __init__(self, vectors, labels, energy, subjects):
        keep = np.isfinite(vectors[:, 0]) & np.isin(labels, ACTIONS)
        self.vectors, self.energy, self.subjects = vectors[keep], energy[keep], subjects[keep]
        self.y = np.array([ACTIONS.index(label) for label in labels[keep]], dtype=int)
        self.present = sorted(set(self.y.tolist()))
        self.min_energy = {a: float(self.energy[self.y == a].min()) for a in self.present}

    def gate(self, distances, energy):
        """The product's gate: an action is not compared with a window far slower than its slowest example."""
        distances = distances.copy()
        for a in self.present:
            distances[energy < GATE * self.min_energy[a], a] = np.inf
        return distances


def knn(vectors, lib, k):
    """(N, actions) mean cosine distance to each action's k nearest examples; inf where absent or unreadable."""
    out = np.full((len(vectors), len(ACTIONS)), np.inf)
    ok = np.isfinite(vectors[:, 0])
    if not ok.any():
        return out
    distance = 1 - vectors[ok] @ lib.vectors.T
    for a in lib.present:
        nearest = np.sort(distance[:, lib.y == a], axis=1)[:, :k]
        out[ok, a] = nearest.mean(axis=1)
    return out


def decide(distances, scale=None):
    """The product's decision on a distance matrix: the nearest action, its (scaled) distance, and whether the next
    is at least MARGIN times farther."""
    relative = distances / scale[None, :] if scale is not None else distances
    order = np.argsort(relative, axis=1)
    rows = np.arange(len(relative))
    best, second = relative[rows, order[:, 0]], relative[rows, order[:, 1]]
    with np.errstate(invalid="ignore"):
        margin = ~np.isfinite(second) | (second >= MARGIN * best)
    return order[:, 0], best, margin


def class_scale(lib, k=3, quantile=.5):
    """Each action's typical distance: the quantile of its examples' kNN distance to the same action's examples
    by other people (1 where it can't be measured)."""
    scale = np.ones(len(ACTIONS))
    distance = 1 - lib.vectors @ lib.vectors.T
    for a in lib.present:
        rows = np.flatnonzero(lib.y == a)
        values = []
        for i in rows:
            others = rows[lib.subjects[rows] != lib.subjects[i]]
            if len(others):
                values.append(np.sort(distance[i, others])[:k].mean())
        if values:
            scale[a] = float(np.quantile(values, quantile))
    return scale


def spherical_kmeans(vectors, k, seed=SEED, rounds=30):
    rng = np.random.default_rng(seed)
    k = min(k, len(vectors))
    centres = [vectors[rng.integers(len(vectors))]]
    while len(centres) < k:  # k-means++
        d = np.min(1 - vectors @ np.array(centres).T, axis=1).clip(0)
        centres.append(vectors[rng.choice(len(vectors), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(vectors))])
    centres = np.array(centres)
    for _ in range(rounds):
        assign = np.argmax(vectors @ centres.T, axis=1)
        new = np.array([vectors[assign == j].sum(0) if (assign == j).any() else centres[j] for j in range(k)])
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        if np.allclose(new, centres):
            break
        centres = new
    return centres


def logistic_fit(features, target, l2=1e-2, rounds=50):
    """Logistic regression by Newton's method on standardized features: (mean, scale, weights)."""
    mean, scale = features.mean(0), features.std(0) + 1e-9
    x = np.c_[np.ones(len(features)), (features - mean) / scale]
    w = np.zeros(x.shape[1])
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-x @ w))
        gradient = x.T @ (p - target) + l2 * np.r_[0, w[1:]]
        hessian = (x.T * (p * (1 - p))) @ x + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(hessian + 1e-9 * np.eye(len(w)), gradient)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return mean, scale, w


def logistic_predict(model, features):
    mean, scale, w = model
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(features)), (features - mean) / scale] @ w)))


# ---------------------------------------------------------------------------------------------------- rules
# Each rule maps (lib, params, vectors, energy) to (predicted action, score, margin ok): lower scores accept first.
def rule_knn(lib, p, vectors, energy):
    return decide(lib.gate(knn(vectors, lib, p["k"]), energy))


def rule_prototypes(lib, p, vectors, energy):
    out = np.full((len(vectors), len(ACTIONS)), np.inf)
    ok = np.isfinite(vectors[:, 0])
    for a in lib.present:
        centres = spherical_kmeans(lib.vectors[lib.y == a], p["k"])
        if ok.any():
            out[ok, a] = np.min(1 - vectors[ok] @ centres.T, axis=1)
    return decide(lib.gate(out, energy))


def rule_class_thresholds(lib, p, vectors, energy):
    return decide(lib.gate(knn(vectors, lib, 3), energy), class_scale(lib, 3, p["q"]))


def rule_mahalanobis(lib, p, vectors, energy):
    mean = lib.vectors.mean(0)
    _, _, axes = np.linalg.svd(lib.vectors - mean, full_matrices=False)
    axes = axes[:p["dims"]]
    z = (lib.vectors - mean) @ axes.T
    means = {a: z[lib.y == a].mean(0) for a in lib.present}
    within = np.concatenate([z[lib.y == a] - means[a] for a in lib.present])
    cov = within.T @ within / max(1, len(within) - len(lib.present))
    cov = (1 - p["shrink"]) * cov + p["shrink"] * np.trace(cov) / len(cov) * np.eye(len(cov))
    inverse = np.linalg.inv(cov)
    out = np.full((len(vectors), len(ACTIONS)), np.inf)
    ok = np.isfinite(vectors[:, 0])
    if ok.any():
        zt = (vectors[ok] - mean) @ axes.T
        for a in lib.present:
            diff = zt - means[a]
            out[ok, a] = np.sqrt(np.einsum("ij,jk,ik->i", diff, inverse, diff))
    return decide(lib.gate(out, energy))


def rule_energy(lib, p, vectors, energy):
    distances = lib.gate(knn(vectors, lib, 3), energy)
    t = p["t"]
    with np.errstate(over="ignore", invalid="ignore"):
        finite = np.isfinite(distances)
        lowest = np.where(finite.any(1), np.min(np.where(finite, distances, np.inf), axis=1), np.inf)
        summed = np.sum(np.where(finite, np.exp(-(distances - lowest[:, None]) / t), 0.0), axis=1)
        score = np.where(np.isfinite(lowest), lowest - t * np.log(np.maximum(summed, 1e-300)), np.inf)
    return np.argmin(distances, axis=1), score, np.ones(len(vectors), bool)


def calibration_features(lib, vectors, energy):
    distances = lib.gate(knn(vectors, lib, 3), energy)
    pred, best, _ = decide(distances)
    rows = np.arange(len(vectors))
    second = np.sort(distances, axis=1)[:, 1]
    scale = class_scale(lib, 3, .5)
    nearest = lib.gate(knn(vectors, lib, 1), energy)[rows, pred]
    feats = np.c_[best, np.minimum(second, 2.0), np.minimum(second, 2.0) - best, best / scale[pred],
                  np.minimum(nearest, 2.0)]
    usable = np.isfinite(best) & np.isfinite(feats).all(1)
    return pred, np.where(usable[:, None], feats, 0.0), usable


RULES = {
    "knn3 (product)": (rule_knn, [{"k": 3}]),
    "nearest demonstration": (rule_knn, [{"k": 1}]),
    "k-means prototypes": (rule_prototypes, [{"k": 2}, {"k": 3}, {"k": 5}]),
    "class-specific thresholds": (rule_class_thresholds, [{"q": .5}, {"q": .75}, {"q": .9}]),
    "mahalanobis": (rule_mahalanobis, [{"dims": d, "shrink": s} for d in (16, 32, 64) for s in (.1, .3, .6)]),
    "energy": (rule_energy, [{"t": t} for t in (.01, .03, .1)]),
    "calibrated confidence": (None, [{}]),
}


# ---------------------------------------------------------------------------------------------------- scoring
def outcome(labels, pred, score, margin, tau):
    """Measures of one decision rule at threshold tau on segments with these labels."""
    known, other = np.isin(labels, ACTIONS), np.isin(labels, dataset.OTHER)
    static = np.isin(labels, dataset.STATIC)
    accept = np.isfinite(score) & (score <= tau) & margin
    truth = np.array([ACTIONS.index(label) if label in ACTIONS else -1 for label in labels])
    correct = accept & (pred == truth)
    out = {
        "known": int(known.sum()), "other": int(other.sum()), "static": int(static.sum()),
        "recall": r(correct[known].mean()) if known.any() else None,
        "wrong_action": r((accept & ~correct)[known].mean()) if known.any() else None,
        "false_rejection": r((~accept)[known].mean()) if known.any() else None,
        "precision": r(correct.sum() / accept.sum()) if accept.any() else None,
        "far_other": r(accept[other].mean()) if other.any() else None,
        "far_static": r(accept[static].mean()) if static.any() else None,
        "auroc_other": ev.auroc(score[known], score[other]) if known.any() and other.any() else None,
        "auroc_static": ev.auroc(score[known], score[static]) if known.any() and static.any() else None,
    }
    for label in ACTIONS:
        rows = labels == label
        if rows.any():
            out.setdefault("recall_by_action", {})[label] = f"{int(correct[rows].sum())}/{int(rows.sum())}"
    return out


def choose_tau(labels, pred, score, margin):
    """The largest threshold that accepts at most FAR of the `other` segments, and the recall it gives."""
    other = np.isin(labels, dataset.OTHER)
    truth = np.array([ACTIONS.index(label) if label in ACTIONS else -1 for label in labels])
    candidates = np.unique(score[np.isfinite(score)])
    if not len(candidates):
        return 0.0, 0.0
    lo, hi, best = 0, len(candidates) - 1, -1
    while lo <= hi:  # acceptance only grows with tau
        mid = (lo + hi) // 2
        accept = (score <= candidates[mid]) & margin
        if accept[other].mean() <= FAR + 1e-12:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    tau = float(candidates[best]) if best >= 0 else float(candidates[0]) - 1e-9
    known = truth >= 0
    recall = float(((score <= tau) & margin & (pred == truth))[known].mean())
    return tau, recall


def apply_rule(name, params, lib, vectors, energy, calibration=None):
    if name == "calibrated confidence":
        pred, feats, usable = calibration_features(lib, vectors, energy)
        p = logistic_predict(calibration, feats)
        return pred, np.where(usable, 1 - p, np.inf), np.ones(len(vectors), bool)
    function, _ = RULES[name]
    return function(lib, params, vectors, energy)


def inner(name, params, vectors, labels, energy, subjects, rows):
    """Leave one teaching person out within rows: pooled (labels, pred, score, margin), and the calibration model
    for the calibrated rule."""
    pooled = []
    people = sorted(set(subjects[rows]))
    raw = []
    for held in people:
        teach = rows[subjects[rows] != held]
        test = rows[subjects[rows] == held]
        lib = Lib(vectors[teach], labels[teach], energy[teach], subjects[teach])
        if name == "calibrated confidence":
            pred, feats, usable = calibration_features(lib, vectors[test], energy[test])
            raw.append((labels[test], pred, feats, usable))
        else:
            pooled.append((labels[test], *apply_rule(name, params, lib, vectors[test], energy[test])))
    if name == "calibrated confidence":
        lab = np.concatenate([x[0] for x in raw])
        pred = np.concatenate([x[1] for x in raw])
        feats = np.concatenate([x[2] for x in raw])
        usable = np.concatenate([x[3] for x in raw])
        truth = np.array([ACTIONS.index(label) if label in ACTIONS else -1 for label in lab])
        model = logistic_fit(feats[usable], (pred == truth)[usable].astype(float))
        p = logistic_predict(model, feats)
        return (lab, pred, np.where(usable, 1 - p, np.inf), np.ones(len(lab), bool)), model
    return tuple(np.concatenate([x[i] for x in pooled]) for i in range(4)), None


def fit_rule(name, vectors, labels, energy, subjects, rows):
    """Settings and threshold of a rule chosen on rows alone, by leaving each of their people out."""
    best = None
    for params in RULES[name][1]:
        (lab, pred, score, margin), model = inner(name, params, vectors, labels, energy, subjects, rows)
        tau, recall = choose_tau(lab, pred, score, margin)
        if best is None or recall > best[2] + 1e-12:
            best = (params, tau, recall, model)
    return best


def transfer(name, teach_rows, test_rows, vectors, labels, energy, subjects):
    """Choose on teach_rows (inner leave-one-person-out), teach with all of them, test on test_rows."""
    params, tau, inner_recall, model = fit_rule(name, vectors, labels, energy, subjects, teach_rows)
    lib = Lib(vectors[teach_rows], labels[teach_rows], energy[teach_rows], subjects[teach_rows])
    pred, score, margin = apply_rule(name, params, lib, vectors[test_rows], energy[test_rows], model)
    return {"params": params, "tau": r(tau, 4), "inner_recall": r(inner_recall)}, (labels[test_rows], pred, score,
                                                                                  margin, tau)


# ---------------------------------------------------------------------------------------------------- loading
def load_dev(encoder):
    g, c = Domain("G"), Domain("C")
    started = time.time()
    vg, eg = embed(encoder, [s.window for s in g.segments])
    vc, ec = embed(encoder, [s.window for s in c.segments])
    print(f"encoded {len(g) + len(c)} segments in {time.time() - started:.0f} s", flush=True)
    vectors, energy = np.r_[vg, vc], np.r_[eg, ec]
    labels, subjects = np.r_[g.labels, c.labels], np.r_[g.subjects, c.subjects]
    home = np.array(["G"] * len(g) + ["C"] * len(c))
    return g, c, vectors, energy, labels, subjects, home


def get_encoder(threads=4):
    found, missing = ev.encoders()
    if "C" not in found:
        raise SystemExit(f"ST-GCN++ is not available: {missing.get('C')}")
    import torch
    torch.set_num_threads(threads)
    return found["C"]


# ---------------------------------------------------------------------------------------------------- workstream 2
def reject():
    encoder = get_encoder()
    g, c, vectors, energy, labels, subjects, home = load_dev(encoder)
    # The numpy kNN rule must be the product's rule: same readings as ActionLibrary on one fold.
    check = sanity(encoder, g, vectors, energy, labels, subjects)
    out = {"check_against_product": check, "cross_home": {}, "within_home": {}}
    rows_g, rows_c = np.flatnonzero(home == "G"), np.flatnonzero(home == "C")
    for name in RULES:
        started = time.time()
        directions = {}
        for teach_name, teach, test in (("G to C", rows_g, rows_c), ("C to G", rows_c, rows_g)):
            chosen, (lab, pred, score, margin, tau) = transfer(name, teach, test, vectors, labels, energy, subjects)
            directions[teach_name] = {**chosen, **outcome(lab, pred, score, margin, tau)}
        out["cross_home"][name] = directions
        within = {key: within_home(name, rows, vectors, labels, energy, subjects)
                  for key, rows in (("G", rows_g), ("C", rows_c))}
        out["within_home"][name] = within
        print(json.dumps({name: {d: (v["recall"], v["far_other"], v["auroc_other"])
                                 for d, v in directions.items()}}), f"{time.time() - started:.0f} s", flush=True)
    out["selection"] = select(out["cross_home"])
    write("reject", out)


def within_home(name, rows, vectors, labels, energy, subjects):
    """Each person of rows held out in turn; the rule's settings and threshold chosen on the others by leaving each
    of them out. Decisions are pooled (each fold has its own threshold); AUROC uses scores relative to it."""
    pooled, picked = [], []
    for held in sorted(set(subjects[rows])):
        teach, test = rows[subjects[rows] != held], rows[subjects[rows] == held]
        chosen, result = transfer(name, teach, test, vectors, labels, energy, subjects)
        pooled.append(result)
        picked.append(chosen)
    lab = np.concatenate([p[0] for p in pooled])
    accepted = np.concatenate([np.where((p[2] <= p[4]) & p[3], 0.0, 1.0) for p in pooled])
    decision = outcome(lab, np.concatenate([p[1] for p in pooled]), accepted, np.ones(len(lab), bool), .5)
    rel = np.concatenate([np.where(np.isfinite(p[2]), p[2] - p[4], np.inf) for p in pooled])
    known, other = np.isin(lab, ACTIONS), np.isin(lab, dataset.OTHER)
    static = np.isin(lab, dataset.STATIC)
    decision["auroc_other"] = ev.auroc(rel[known], rel[other]) if other.any() else None
    decision["auroc_static"] = ev.auroc(rel[known], rel[static]) if static.any() else None
    return {**decision, "params_by_fold": [p["params"] for p in picked]}


def closed_set(rows, vectors, labels, subjects):
    """Share of a home's action segments whose nearest action (k=3, people held out) is the right one."""
    hits = []
    for held in sorted(set(subjects[rows])):
        teach, test = rows[subjects[rows] != held], rows[subjects[rows] == held]
        test = test[np.isin(labels[test], ACTIONS) & np.isfinite(vectors[test, 0])]
        lib = Lib(vectors[teach], labels[teach], np.zeros(len(teach)), subjects[teach])
        pred = np.argmin(knn(vectors[test], lib, 3), axis=1)
        hits += (pred == np.array([ACTIONS.index(l) for l in labels[test]])).tolist()
    return r(np.mean(hits))


def compare_encoder(path, tested):
    """The pretrained embedding against a fine-tuned checkpoint, on the home whose people the run never saw: that
    home's people held out one at a time, and the other home teaching it."""
    from home_tower import stgcn
    import torch
    encoders = {"pretrained": get_encoder()}
    model, digest = stgcn.load_model(Path(path), allow_unknown=True)
    torch.set_num_threads(4)
    encoders["fine-tuned"] = stgcn.NeuralEncoder(model, digest)
    g, c = Domain("G"), Domain("C")
    labels, subjects = np.r_[g.labels, c.labels], np.r_[g.subjects, c.subjects]
    home = np.array(["G"] * len(g) + ["C"] * len(c))
    rows_test, rows_other = np.flatnonzero(home == tested), np.flatnonzero(home != tested)
    out = {"checkpoint": str(path), "tested_home": tested}
    for name, encoder in encoders.items():
        vg, eg = embed(encoder, [s.window for s in g.segments])
        vc, ec = embed(encoder, [s.window for s in c.segments])
        vectors, energy = np.r_[vg, vc], np.r_[eg, ec]
        rule = "knn3 (product)"
        chosen, result = transfer(rule, rows_other, rows_test, vectors, labels, energy, subjects)
        out[name] = {"within_tested_home": within_home(rule, rows_test, vectors, labels, energy, subjects),
                     "other_home_teaching": {**chosen, **outcome(*result)},
                     "closed_set_within_tested_home": closed_set(rows_test, vectors, labels, subjects)}
        print(json.dumps({name: {k: (v["recall"], v["far_other"], v["auroc_other"]) if isinstance(v, dict) else v
                                 for k, v in out[name].items()}}), flush=True)
    results = json.loads(RESULTS.read_text()).get("training", {}) if RESULTS.exists() else {}
    results[f"tested on {tested}"] = out
    write("training", results)


def select(cross):
    """The protocol's rule: lowest mean unseen-home false acceptance of `other` among rules whose mean recall is
    within 5 points of the product's; ties within 1 point go to higher recall."""
    def mean(name, key):
        return float(np.mean([cross[name][d][key] for d in cross[name]]))
    base = mean("knn3 (product)", "recall")
    eligible = [name for name in cross if mean(name, "recall") >= base - .05]
    eligible.sort(key=lambda name: (mean(name, "far_other"), -mean(name, "recall")))
    lowest = mean(eligible[0], "far_other")
    tied = [name for name in eligible if mean(name, "far_other") <= lowest + .01]
    chosen = max(tied, key=lambda name: mean(name, "recall"))
    return {"chosen": chosen, "baseline_mean_recall": r(base),
            "mean_over_directions": {name: {"recall": r(mean(name, "recall")), "far_other": r(mean(name, "far_other")),
                                            "precision": r(mean(name, "precision")),
                                            "auroc_other": r(mean(name, "auroc_other"))} for name in cross},
            "eligible": eligible}


def sanity(encoder, g, vectors, energy, labels, subjects):
    """Readings of subject G1 taught by G2-G3 at the product threshold, by ActionLibrary and by the numpy rule."""
    dev = np.flatnonzero(np.isin(subjects, ["G1", "G2", "G3"]))
    teach, test = dev[subjects[dev] != "G1"], dev[subjects[dev] == "G1"]
    codes = ev.encode(encoder, [g.segments[i].window for i in range(len(g))])
    lib = ev.library(encoder, codes, ev.actions_of(g.segments, teach.tolist()))
    product = [lib.classify(codes[i]) for i in test]
    product = [(x.state == actions.RECOGNIZED, x.name) for x in product]
    mine_lib = Lib(vectors[teach], labels[teach], energy[teach], subjects[teach])
    pred, score, margin = rule_knn(mine_lib, {"k": 3}, vectors[test], energy[test])
    accept = (score <= encoder.threshold) & margin
    mine = [(bool(a), ACTIONS[p] if a else None) for a, p in zip(accept, pred)]
    agree = sum((pa == ma) and (not pa or pn == mn) for (pa, pn), (ma, mn) in zip(product, mine))
    return {"segments": len(test), "same_reading": agree}


# ---------------------------------------------------------------------------------------------------- workstream 1
def joints_of(window):
    return window.joints.copy(), window.boxes.copy()


def rebuild(window, joints=None, boxes=None, times=None):
    return motion.Window(window.times if times is None else times, window.boxes if boxes is None else boxes,
                         window.joints if joints is None else joints, window.frame_size)


def hip_centre(joints):
    mid = np.nanmedian(joints[:, [11, 12], :2].mean(axis=1), axis=0)
    return mid if np.isfinite(mid).all() else np.nanmedian(joints[..., :2].reshape(-1, 2), axis=0)


def scale_limbs(chains, factor):
    """Lengthen or shorten each chain of joints (parent, child, grandchild) by factor, keeping the parent."""
    def change(window, rng=None):
        joints, boxes = joints_of(window)
        bottom = np.nanmax(joints[:, :, 1], axis=1)
        for parent, child, end in chains:
            p, ch, e = joints[:, parent, :2], joints[:, child, :2], joints[:, end, :2]
            new_child = p + factor * (ch - p)
            joints[:, end, :2] = new_child + factor * (e - ch)
            joints[:, child, :2] = new_child
        shift = np.nanmax(joints[:, :, 1], axis=1) - bottom
        boxes[:, 3] += np.where(np.isfinite(shift), shift, 0.0)
        return rebuild(window, joints, boxes)
    return change


LEGS = ((11, 13, 15), (12, 14, 16))
ARMS = ((5, 7, 9), (6, 8, 10))


def squash(factor):
    """Vertical foreshortening about the window's hip line, as a camera higher or lower above the person gives."""
    def change(window, rng=None):
        joints, boxes = joints_of(window)
        cy = hip_centre(joints)[1]
        joints[..., 1] = cy + factor * (joints[..., 1] - cy)
        boxes[:, [1, 3]] = cy + factor * (boxes[:, [1, 3]] - cy)
        return rebuild(window, joints, boxes)
    return change


def rotate(degrees):
    def change(window, rng=None):
        joints, boxes = joints_of(window)
        centre = hip_centre(joints)
        a = math.radians(degrees)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        joints[..., :2] = (joints[..., :2] - centre) @ rot.T + centre
        corners = np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [0, 3]], boxes[:, [2, 3]]], axis=1)
        corners = (corners - centre) @ rot.T + centre
        boxes = np.c_[corners[..., 0].min(1), corners[..., 1].min(1), corners[..., 0].max(1), corners[..., 1].max(1)]
        return rebuild(window, joints, boxes)
    return change


def mirror(window, rng=None):
    joints, boxes = joints_of(window)
    width = window.frame_size[0]
    joints = joints[:, list(MIRROR)]
    joints[..., 0] = width - joints[..., 0]
    boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    return rebuild(window, joints, boxes)


def binary_confidence(window, rng=None):
    joints, _ = joints_of(window)
    joints[..., 2] = np.where(joints[..., 2] >= .3, 1.0, 0.0)
    return rebuild(window, joints)


def proportions(domain):
    """Per person, the median 2D length of each limb relative to the torso, from upright frames (walk, standing)."""
    pairs = {"shoulder_width": (5, 6), "hip_width": (11, 12), "upper_arm": ((5, 7), (6, 8)),
             "forearm": ((7, 9), (8, 10)), "thigh": ((11, 13), (12, 14)), "shank": ((13, 15), (14, 16))}
    by_subject = defaultdict(lambda: defaultdict(list))
    for segment, subject in zip(domain.segments, domain.subjects):
        if segment.label not in ("walk", "standing"):
            continue
        j = segment.window.joints
        seen = j[..., 2] >= .3
        xy = np.where(seen[..., None], j[..., :2], np.nan)
        torso = np.linalg.norm(xy[:, [5, 6]].mean(1) - xy[:, [11, 12]].mean(1), axis=1)
        for name, spec in pairs.items():
            if isinstance(spec[0], int):
                length = np.linalg.norm(xy[:, spec[0]] - xy[:, spec[1]], axis=1)
            else:
                length = np.nanmean(np.stack([np.linalg.norm(xy[:, a] - xy[:, b], axis=1) for a, b in spec]), 0)
            by_subject[subject][name] += (length / torso)[np.isfinite(length / torso)].tolist()
        box = segment.window.boxes
        by_subject[subject]["box_height_over_torso"] += (
            (box[:, 3] - box[:, 1]) / torso)[np.isfinite((box[:, 3] - box[:, 1]) / torso)].tolist()
    return {s: {k: r(np.median(v)) for k, v in d.items() if v} for s, d in sorted(by_subject.items())}


def visibility(domain):
    j = np.concatenate([s.window.joints for s in domain.segments])
    posed = np.isfinite(j[:, 0, 0])
    conf = j[posed][..., 2]
    groups = {"face": [0, 1, 2, 3, 4], "arms": [5, 6, 7, 8, 9, 10], "hips": [11, 12], "knees": [13, 14],
              "ankles": [15, 16]}
    return {"frames_with_pose": r(posed.mean()),
            "visible_share": {g: r((conf[:, idx] >= .3).mean()) for g, idx in groups.items()},
            "median_confidence": {g: r(np.median(conf[:, idx])) for g, idx in groups.items()}}


def loso_within(rows, vectors, labels, energy, subjects, tau, test_vectors=None, test_energy=None):
    """Product rule at a fixed threshold, each person of rows held out in turn; test vectors may be perturbed."""
    test_vectors = vectors if test_vectors is None else test_vectors
    test_energy = energy if test_energy is None else test_energy
    pooled = []
    for held in sorted(set(subjects[rows])):
        teach, test = rows[subjects[rows] != held], rows[subjects[rows] == held]
        lib = Lib(vectors[teach], labels[teach], energy[teach], subjects[teach])
        pooled.append((labels[test], *rule_knn(lib, {"k": 3}, test_vectors[test], test_energy[test])))
    lab, pred, score, margin = (np.concatenate([p[i] for p in pooled]) for i in range(4))
    return outcome(lab, pred, score, margin, tau)


def cross(teach, test, vectors, labels, energy, subjects, tau, test_vectors=None, test_energy=None):
    test_vectors = vectors if test_vectors is None else test_vectors
    test_energy = energy if test_energy is None else test_energy
    lib = Lib(vectors[teach], labels[teach], energy[teach], subjects[teach])
    return outcome(labels[test], *rule_knn(lib, {"k": 3}, test_vectors[test], test_energy[test]), tau)


def summary(result):
    return {k: result[k] for k in ("recall", "precision", "far_other", "far_static", "auroc_other", "auroc_static",
                                   "false_rejection")}


def diagnose():
    encoder = get_encoder()
    tau = encoder.threshold
    g, c, vectors, energy, labels, subjects, home = load_dev(encoder)
    rows_g, rows_c = np.flatnonzero(home == "G"), np.flatnonzero(home == "C")
    segments = g.segments + c.segments
    out = {"threshold": tau, "segments": {"G": Counter(g.labels.tolist()), "C": Counter(c.labels.tolist())}}
    base = {"within_G": summary(loso_within(rows_g, vectors, labels, energy, subjects, tau)),
            "within_C": summary(loso_within(rows_c, vectors, labels, energy, subjects, tau)),
            "G_to_C": summary(cross(rows_g, rows_c, vectors, labels, energy, subjects, tau)),
            "C_to_G": summary(cross(rows_c, rows_g, vectors, labels, energy, subjects, tau))}
    out["baseline"] = base
    print(json.dumps({"baseline": base}), flush=True)

    # 7. Prototype quality and where the shift is: distances to the nearest examples of the right action
    out["prototype_quality"] = prototype_quality(vectors, labels, energy, subjects, home, tau)
    print(json.dumps({"prototype_quality": out["prototype_quality"]["summary"]}), flush=True)

    # 1, 2, 5, 3. Perturbations of the test windows: does each factor move readings as much as the shift does?
    perturb = {"legs x0.85": scale_limbs(LEGS, .85), "legs x1.15": scale_limbs(LEGS, 1.15),
               "arms x0.85": scale_limbs(ARMS, .85), "vertical squash x0.8": squash(.8),
               "vertical squash x0.65": squash(.65), "rotated 15 degrees": rotate(15), "mirrored": mirror,
               "confidence binarized": binary_confidence}
    effects = {}
    for name, change in perturb.items():
        started = time.time()
        pv, pe = embed(encoder, [change(s.window) for s in segments])
        shift = np.nansum(vectors * pv, axis=1)
        effects[name] = {
            "median_embedding_shift": r(np.nanmedian(1 - shift), 4),
            "within_G": summary(loso_within(rows_g, vectors, labels, energy, subjects, tau, pv, pe)),
            "G_to_C, C changed": summary(cross(rows_g, rows_c, vectors, labels, energy, subjects, tau, pv, pe)),
        }
        print(json.dumps({name: effects[name]}), f"{time.time() - started:.0f} s", flush=True)
    # The same changes applied to teaching and test alike: does normalizing that factor away help across homes?
    for name, change in (("confidence binarized", binary_confidence),):
        pv, pe = embed(encoder, [change(s.window) for s in segments])
        effects[name]["both binarized: G_to_C"] = summary(cross(rows_g, rows_c, pv, labels, pe, subjects, tau))
        effects[name]["both binarized: C_to_G"] = summary(cross(rows_c, rows_g, pv, labels, pe, subjects, tau))
        effects[name]["both binarized: within_G"] = summary(loso_within(rows_g, pv, labels, pe, subjects, tau))
    out["perturbations"] = effects
    out["proportions"] = {"G": proportions(g), "C": proportions(c)}
    out["visibility"] = {"G": visibility(g), "C": visibility(c)}
    out["readable"] = {key: {"insufficient_share": r(np.mean(~np.isfinite(vectors[rows][:, 0]))),
                             "known_insufficient": r(np.mean(~np.isfinite(vectors[rows][np.isin(labels[rows], ACTIONS)][:, 0])))}
                       for key, rows in (("G", rows_g), ("C", rows_c))}

    # 3. Speed: durations by action, and C's test windows retimed to G's median duration
    durations = {key: {label: [round(s.end - s.start, 2) for s in d.segments if s.label == label] for label in ACTIONS}
                 for key, d in (("G", g), ("C", c))}
    out["durations"] = {key: {label: {"n": len(v), "median": r(np.median(v)) if v else None,
                                      "iqr": [r(np.quantile(v, .25)), r(np.quantile(v, .75))] if v else None}
                              for label, v in d.items()} for key, d in durations.items()}
    median_g = {label: np.median(v) for label, v in durations["G"].items() if v}
    retimed = [ev.faster((s.end - s.start) / median_g[s.label])(s.window) if s.label in median_g else s.window
               for s in segments]
    pv, pe = embed(encoder, retimed)
    out["speed"] = {"C retimed to G's median duration per action: G_to_C": summary(
        cross(rows_g, rows_c, vectors, labels, energy, subjects, tau, pv, pe))}
    print(json.dumps({"speed": out["speed"]}), flush=True)

    # 4. Temporal alignment: the test window moved or widened around the label
    def realign(shift=0.0, pad=0.0):
        return [s.window if s.clip not in windows_of else
                windows_of[s.clip].between(s.start + shift - pad, s.end + shift + pad) for s in segments]
    windows_of = {**{k: v for k, v in g.windows.items()}, **{k: v for k, v in c.windows.items()}}
    alignment = {}
    for name, (shift, pad) in {"0.3 s earlier": (-.3, 0), "0.3 s later": (.3, 0), "0.5 s more each side": (0, .5),
                               "1 s more each side": (0, 1.0)}.items():
        moved = realign(shift, pad)
        moved = [m if len(m.times) >= 3 else s.window for m, s in zip(moved, segments)]
        pv, pe = embed(encoder, moved)
        alignment[name] = {"median_embedding_shift": r(np.nanmedian(1 - np.nansum(vectors * pv, axis=1)), 4),
                           "within_G": summary(loso_within(rows_g, vectors, labels, energy, subjects, tau, pv, pe)),
                           "G_to_C": summary(cross(rows_g, rows_c, vectors, labels, energy, subjects, tau, pv, pe))}
        print(json.dumps({name: alignment[name]}), flush=True)
    out["alignment"] = alignment
    out["boundaries"] = boundaries(g, c)

    # 6. Demonstration and reading: the window a reading takes for each labelled action, against the label's
    out["demonstration_vs_reading"] = demo_vs_reading(encoder, g, c, vectors, labels, subjects, home)
    print(json.dumps({"demonstration_vs_reading": out["demonstration_vs_reading"]["summary"]}), flush=True)
    write("diagnose", out)


def prototype_quality(vectors, labels, energy, subjects, home, tau):
    """Where the cross-home shift sits: distance from each segment to its nearest examples (k=3) of the right
    action (known) or of any action (other), taught at home or in the other home."""
    out = {}
    distance = 1 - np.nan_to_num(vectors) @ np.nan_to_num(vectors).T
    ok = np.isfinite(vectors[:, 0])
    known = np.isin(labels, ACTIONS)
    rows = {key: np.flatnonzero(home == key) for key in ("G", "C")}

    def nearest_k(i, pool, k=3):
        pool = pool[ok[pool]]
        return float(np.sort(distance[i, pool])[:k].mean()) if len(pool) else np.nan

    table = {}
    for test_home in ("G", "C"):
        for teach_home in ("G", "C"):
            right, unknown, wrong = [], [], []
            for i in rows[test_home]:
                if not ok[i]:
                    continue
                pool = rows[teach_home][(subjects[rows[teach_home]] != subjects[i]) & known[rows[teach_home]]]
                if labels[i] in ACTIONS:
                    same = pool[labels[pool] == labels[i]]
                    right.append(nearest_k(i, same))
                    wrong.append(min(nearest_k(i, pool[labels[pool] == a]) for a in ACTIONS
                                     if a != labels[i] and (labels[pool] == a).any()))
                elif labels[i] in dataset.OTHER:
                    unknown.append(min(nearest_k(i, pool[labels[pool] == a]) for a in ACTIONS
                                       if (labels[pool] == a).any()))
            table[f"{test_home} tested, {teach_home} teaching"] = {
                "known_to_right_action_median": r(np.nanmedian(right), 4),
                "known_to_nearest_wrong_action_median": r(np.nanmedian(wrong), 4),
                "other_to_nearest_action_median": r(np.nanmedian(unknown), 4),
                "known_within_threshold": r(np.nanmean(np.array(right) <= tau)),
                "other_within_threshold": r(np.nanmean(np.array(unknown) <= tau)) if unknown else None}
    out["summary"] = table
    # Can a linear probe tell the home from an embedding, holding out each person? Per action and overall.
    probe = {}
    for label in (None,) + ACTIONS + dataset.OTHER:
        rows_l = np.flatnonzero(ok & ((labels == label) if label else np.ones(len(labels), bool)))
        if len(set(home[rows_l])) < 2 or len(rows_l) < 20:
            continue
        hits = []
        for held in sorted(set(subjects[rows_l])):
            train, test = rows_l[subjects[rows_l] != held], rows_l[subjects[rows_l] == held]
            if len(set(home[train])) < 2:
                continue
            mean = vectors[train].mean(0)
            _, _, axes = np.linalg.svd(vectors[train] - mean, full_matrices=False)
            z = lambda x: (x - mean) @ axes[:16].T  # noqa: E731
            model = logistic_fit(z(vectors[train]), (home[train] == "C").astype(float), l2=1.0)
            hits += ((logistic_predict(model, z(vectors[test])) > .5) == (home[test] == "C")).tolist()
        probe[label or "all"] = {"accuracy": r(np.mean(hits)), "segments": len(hits),
                                 "chance": r(max(np.mean(home[rows_l] == "C"), np.mean(home[rows_l] == "G")))}
    out["home_probe_leave_person_out"] = probe
    # Spread: within-action distance by people of one home, against distance between homes for the same action
    spread = {}
    for label in ACTIONS:
        for a_home, b_home in (("G", "G"), ("C", "C"), ("G", "C")):
            a = np.flatnonzero(ok & (labels == label) & (home == a_home))
            b = np.flatnonzero(ok & (labels == label) & (home == b_home))
            pairs = [distance[i, j] for i in a for j in b if subjects[i] != subjects[j]]
            if pairs:
                spread.setdefault(label, {})[f"{a_home}-{b_home} median pair distance"] = r(np.median(pairs), 4)
    out["pair_distance_by_action"] = spread
    return out


def boundaries(g, c):
    """How far the movements the reader finds start and end from the labelled action, per home."""
    out = {}
    for key, domain in (("G", g), ("C", c)):
        starts, ends, none, iou = [], [], 0, []
        for s in domain.segments:
            if s.label not in ACTIONS or domain.windows.get(s.clip) is None:
                continue
            region = domain.windows[s.clip].between(s.start - 3, s.end + 3)
            steps = motion.read_steps(region)
            found = motion.movements(steps) if steps is not None else []
            overlap = [(min(m.end, s.end) - max(m.start, s.start), m) for m in found]
            overlap = [(o, m) for o, m in overlap if o > 0]
            if not overlap:
                none += 1
                continue
            _, m = max(overlap, key=lambda x: x[0])
            starts.append(m.start - s.start)
            ends.append(m.end - s.end)
            iou.append((min(m.end, s.end) - max(m.start, s.start)) / (max(m.end, s.end) - min(m.start, s.start)))
        out[key] = {"actions": len(starts) + none, "no_movement_over_it": none,
                    "start_offset_median": r(np.median(starts)), "end_offset_median": r(np.median(ends)),
                    "abs_start_offset_median": r(np.median(np.abs(starts))),
                    "abs_end_offset_median": r(np.median(np.abs(ends))), "iou_median": r(np.median(iou))}
    return out


def demo_vs_reading(encoder, g, c, vectors, labels, subjects, home):
    """For each labelled action: the cosine distance between its label-cut window and (a) the movement the reader
    would take for it, (b) the window the page records for it (0.3 s more each side, plus time to press the buttons,
    at the preview's rate)."""
    rng = np.random.default_rng(SEED)
    items, kinds, index = [], [], []
    offset = 0
    for key, domain in (("G", g), ("C", c)):
        for k, s in enumerate(domain.segments):
            i = offset + k
            if s.label not in ACTIONS or not np.isfinite(vectors[i, 0]):
                continue
            whole = domain.windows[s.clip]
            region = whole.between(s.start - 3, s.end + 3)
            steps = motion.read_steps(region)
            found = motion.movements(steps) if steps is not None else []
            overlap = [(min(m.end, s.end) - max(m.start, s.start), m) for m in found]
            overlap = [(o, m) for o, m in overlap if o > 0]
            if overlap:
                m = max(overlap, key=lambda x: x[0])[1]
                end = m.end
                start = max(m.start, end - motion.MAX_MOVEMENT)
                items.append((whole.between(start - motion.MAX_FILL_GAP - .05, end + motion.MAX_FILL_GAP + .05),
                              start, end))
                kinds.append("movement read")
                index.append(i)
            for extra in (0.0, .5, 1.0, 2.0):
                recorded = whole.between(max(whole.times[0], s.start - .3 - extra), s.end + .3 + extra)
                if len(recorded.times) >= 3:
                    items.append((ev.live_rate(recorded, rng), None, None))
                    kinds.append(f"recorded, {extra:g} s to press")
                    index.append(i)
        offset += len(domain)
    pv, _ = embed(encoder, items)
    by_kind = defaultdict(list)
    for kind, i, v in zip(kinds, index, pv):
        if np.isfinite(v[0]):
            by_kind[kind].append((labels[i], float(1 - v @ vectors[i])))
    # The scale this is measured against: label-cut windows of one action by different people of one home
    reference = []
    known = np.flatnonzero(np.isin(labels, ACTIONS) & np.isfinite(vectors[:, 0]))
    for i in known:
        same = known[(labels[known] == labels[i]) & (home[known] == home[i]) & (subjects[known] != subjects[i])]
        if len(same):
            reference.append(float(np.sort(1 - vectors[same] @ vectors[i])[:3].mean()))
    summary_ = {"same action, other people, 3 nearest (reference)": r(np.median(reference), 4)}
    for kind, values in by_kind.items():
        summary_[kind] = {"median_distance_to_label_cut": r(np.median([v for _, v in values]), 4),
                          "n": len(values),
                          "by_action": {a: r(np.median([v for l, v in values if l == a]), 4)
                                        for a in ACTIONS if any(l == a for l, _ in values)}}
    return {"summary": summary_}


# ---------------------------------------------------------------------------------------------------- workstream 3
SHORT_LABELS = ("sit_down", "stand_up")
PAGE_MARGIN = .3  # live_teach.py presses Record this long before the labelled start and Stop this long after its end


class Logged:
    """A library that remembers every reading the tracker asks of it, with the span of the window read."""

    def __init__(self, lib):
        self.lib, self.log = lib, []

    def __getattr__(self, name):
        return getattr(self.lib, name)

    def read(self, encodings):
        reading = self.lib.read(encodings)
        grids = [e.steps.grid for e in encodings.values() if e is not None and e.steps is not None and len(e.steps.grid)]
        if grids:
            self.log.append((float(min(g[0] for g in grids)), float(max(g[-1] for g in grids)), reading))
        return reading


def demo_item(window, segment, kind, rng):
    """One demonstration of a labelled segment as (window, start, end): cut from the label, or as the page records
    it (PAGE_MARGIN each side plus time to press, at the preview's rate), optionally trimmed to its movement."""
    if kind == "label-cut":
        return segment.window, None, None
    if kind == "label-cut at ~4 fps":
        return ev.live_rate(segment.window, rng), None, None
    extra = float(kind.split("+")[1].split(" ")[0])
    recorded = window.between(max(window.times[0], segment.start - PAGE_MARGIN - extra),
                              segment.end + PAGE_MARGIN + extra)
    recorded = ev.live_rate(recorded, rng) if len(recorded.times) > 3 else recorded
    if "trimmed" not in kind and "still ends" not in kind:
        return recorded, None, None
    steps = motion.read_steps(recorded)
    found = motion.movements(steps) if steps is not None else []
    if not found:
        return recorded, None, None
    if "still ends" in kind:  # every movement kept, only the stillness before the first and after the last cut off
        return recorded, min(m.start for m in found), max(m.end for m in found)
    longest = max(found, key=lambda m: m.seconds)
    return recorded, longest.start, longest.end


def teach(encoder, demos, averaged=False):
    """An ActionLibrary from (label, (window, start, end)) demonstrations."""
    codes = encoder.encode_many([item for _, item in demos])
    examples = []
    for (label, (window, start, end)), code in zip(demos, codes):
        if code.embedding is None:
            continue
        first = window.times[0] if start is None else start
        last = window.times[-1] if end is None else end
        examples.append(actions.Example(ACTIONS.index(label), code.embedding, float(last - first), None,
                                        motion.energy(code.steps) if code.steps is not None else 0.0))
    if averaged:
        merged = []
        for a in sorted({e.action for e in examples}):
            items = [e for e in examples if e.action == a]
            mean = np.mean([e.embedding / np.linalg.norm(e.embedding) for e in items], axis=0)
            merged.append(actions.Example(a, mean, float(np.median([e.duration for e in items])), None,
                                          min(e.energy for e in items)))
        examples = merged
    return actions.ActionLibrary(encoder, dict(enumerate(ACTIONS)), examples)


def attribute(event, log, intervals):
    """Why a labelled action was or wasn't found: the reading that overlaps it most, and the intervals."""
    found = any(i.name.replace(" ", "_") == event.label and i.start < event.end + .5 and i.end > event.start - .5 for i in intervals)
    if found:
        return "found"
    near = [(min(b, event.end + .5) - max(a, event.start - .5), reading) for a, b, reading in log]
    near = [(o, reading) for o, reading in near if o > 0]
    if not near:
        return "no reading over it"
    if any(reading.state == actions.RECOGNIZED and reading.name.replace(" ", "_") == event.label for _, reading in near):
        return "recognized by a reading, no interval"
    reading = max(near, key=lambda x: x[0])[1]
    if reading.state == actions.RECOGNIZED:
        return f"read as {reading.name}"
    return f"read {reading.state}"


def streams(lib_for, truth, windows, live, seed, movements=True):
    """Every clip through TrackSegments and ActionTracker with a logged library. Returns event measures and each
    labelled action's outcome."""
    rng = np.random.default_rng(seed)
    events, wrong, correct, seconds = [], 0, 0, 0.0
    for clip in sorted(truth):
        window = ev.live_rate(windows[clip], rng) if live else windows[clip]
        lib = Logged(lib_for(clip))
        tracker = ev.stream(lib, window, movements)
        seconds += window.duration
        recognized = [i for i in tracker.intervals.closed if i.state == actions.RECOGNIZED]
        for segment in truth[clip]:
            if segment.label in ACTIONS:
                events.append((segment.label, segment.end - segment.start, attribute(segment, lib.log, recognized)))
        for item in recognized:
            overlapping = [s for s in truth[clip] if s.start < item.end and s.end > item.start]
            if any(s.label == item.name.replace(" ", "_") for s in overlapping):
                correct += 1
            else:
                wrong += 1
    found = [e for e in events if e[2] == "found"]
    recall = len(found) / max(1, len(events))
    precision = correct / max(1, correct + wrong)
    out = {"event_recall": r(recall), "interval_precision": r(precision),
           "event_f1": r(2 * recall * precision / max(1e-9, recall + precision)),
           "wrong_per_minute": r(wrong / seconds * 60),
           "short_recall": r(np.mean([e[2] == "found" for e in events if e[1] < ev.SHORT_ACTION])),
           "sit_stand_found": f"{sum(e[2] == 'found' for e in events if e[0] in SHORT_LABELS)}/"
                              f"{sum(e[0] in SHORT_LABELS for e in events)}",
           "recall_by_action": {a: f"{sum(e[2] == 'found' for e in events if e[0] == a)}/{sum(e[0] == a for e in events)}"
                                for a in ACTIONS if any(e[0] == a for e in events)},
           "sit_stand_outcomes": dict(Counter(e[2] for e in events if e[0] in SHORT_LABELS).most_common())}
    return out


def short(only=None):
    encoder = ev.Remembered(get_encoder())
    g, c = Domain("G"), Domain("C")
    windows = {**g.windows, **c.windows}
    person = {s.clip: subj for d in (g, c) for s, subj in zip(d.segments, d.subjects)}
    truth_g = ev.truth_of(g.segments, {s.clip for s in g.segments})
    truth_c = ev.truth_of(c.segments, {s.clip for s in c.segments})
    known_g = [(s, subj) for s, subj in zip(g.segments, g.subjects) if s.label in ACTIONS]
    out = {"demonstrations": {}, "oracle": {}, "demo_count": {}}
    if only:
        out = json.loads(RESULTS.read_text())["short"]

    def libraries(kind, averaged=False, rng_seed=SEED):
        rng = np.random.default_rng(rng_seed)
        items = [(s.label, subj, demo_item(windows[s.clip], s, kind, rng)) for s, subj in known_g]
        by_person = {held: teach(encoder, [(l, it) for l, subj, it in items if subj != held], averaged)
                     for held in sorted(set(g.subjects))}
        everyone = teach(encoder, [(l, it) for l, _, it in items], averaged)
        return by_person, everyone

    kinds = ["label-cut", "label-cut at ~4 fps", "recorded +0 s", "recorded +0.5 s", "recorded +1 s",
             "recorded +2 s", "recorded +1 s, trimmed", "recorded +2 s, trimmed"]
    for kind in only or kinds:
        started = time.time()
        by_person, everyone = libraries(kind)
        row = {}
        for rate in ("full_rate", "live_4hz"):
            row[f"within G, {rate}"] = streams(lambda clip: by_person[person[clip]], truth_g, windows,
                                               rate == "live_4hz", SEED)
            row[f"G to C, {rate}"] = streams(lambda clip: everyone, truth_c, windows, rate == "live_4hz", SEED)
        out["demonstrations"][kind] = row
        print(json.dumps({kind: {k: (v["event_f1"], v["sit_stand_found"], v["wrong_per_minute"])
                                 for k, v in row.items()}}), f"{time.time() - started:.0f} s", flush=True)
    if only:
        return write("short", out)
    by_person, everyone = libraries("label-cut", averaged=True)
    out["demonstrations"]["label-cut, one averaged prototype per action"] = {
        "within G, full_rate": streams(lambda clip: by_person[person[clip]], truth_g, windows, False, SEED),
        "G to C, full_rate": streams(lambda clip: everyone, truth_c, windows, False, SEED)}

    # The representation alone: each labelled sit-down and stand-up cut exactly, read as one window
    for name, domain, lib_for in (("within G", g, lambda subj: libraries("label-cut")[0][subj]),
                                  ("G to C", c, lambda subj: libraries("label-cut")[1])):
        cache = {}
        states = Counter()
        for s, subj in zip(domain.segments, domain.subjects):
            if s.label not in SHORT_LABELS:
                continue
            key = subj if name == "within G" else "all"
            if key not in cache:
                cache[key] = lib_for(subj)
            reading = cache[key].classify(encoder.encode_many([(s.window, None, None)])[0])
            states["recognized" if reading.state == actions.RECOGNIZED and reading.name == s.label else
                   f"read as {reading.name}" if reading.state == actions.RECOGNIZED else f"read {reading.state}"] += 1
        out["oracle"][name] = dict(states.most_common())
    print(json.dumps({"oracle": out["oracle"]}), flush=True)

    # How many demonstrations of each action: drawn at random from the other G people, 5 draws each
    for shots in (1, 3, 5, 10):
        for kind in ("label-cut", "recorded +1 s", "recorded +1 s, trimmed"):
            results = []
            for draw in range(5):
                rng = np.random.default_rng(SEED + draw)
                libs = {}
                for held in sorted(set(g.subjects)):
                    pool = [(s, subj) for s, subj in known_g if subj != held]
                    chosen = []
                    for a in ACTIONS:
                        of_a = [x for x in pool if x[0].label == a]
                        for k in rng.permutation(len(of_a))[:shots]:
                            chosen.append(of_a[k])
                    libs[held] = teach(encoder, [(s.label, demo_item(windows[s.clip], s, kind, rng))
                                                 for s, _ in chosen])
                results.append(streams(lambda clip: libs[person[clip]], truth_g, windows, True, SEED + draw))
            found = [sum(int(x.split("/")[0]) for x in [res["sit_stand_found"]]) for res in results]
            out["demo_count"][f"{shots} per action, {kind}"] = {
                "event_f1_mean": r(np.mean([res["event_f1"] for res in results])),
                "sit_stand_found_mean": r(np.mean(found), 2), "of": results[0]["sit_stand_found"].split("/")[1],
                "wrong_per_minute_mean": r(np.mean([res["wrong_per_minute"] for res in results]))}
            print(json.dumps({f"{shots}, {kind}": out["demo_count"][f"{shots} per action, {kind}"]}), flush=True)
    write("short", out)


def replay_live(folder):
    """The demonstrations the live server stored in live_teach.py --keep-history, read again offline: the same
    held-out clips through ActionTracker on the cached poses, taught by (a) those stored demonstrations and (b) the
    same events cut from the labels. Also how far each stored demonstration is from its label-cut event."""
    import sqlite3
    import live_teach
    from home_tower import action_store
    encoder = ev.Remembered(get_encoder())
    g = Domain("G")
    by_clip = ev.truth_of(g.segments, {s.clip for s in g.segments})
    server = json.loads((HERE / "live_teach_round3.json").read_text())
    out = {}
    for mode in ("clip_order", "each_subject_in_turn"):
        db = sqlite3.connect(f"{(Path(folder) / f'live_history_{mode}.sqlite3').resolve().as_uri()}?mode=ro", uri=True)
        names, stored, incompatible = action_store.stored_demonstrations(db)
        db.close()
        live_lib = actions.build_library(encoder.encoder, names, [(a, w, d) for d, a, w in stored])
        live_lib.encoder = encoder
        events = [x for label in live_teach.TAUGHT for x in live_teach.choose(g.segments, label,
                                                                               mode == "each_subject_in_turn")]
        cut_lib = teach(encoder, [(x.label, (x.window, None, None)) for x in events])
        clips = server[mode]["test_clips"]
        truth = {clip: by_clip[clip] for clip in clips}
        row = {"server": {k: server[mode][k] for k in ("taught", "demonstrations_by_action", "labelled_actions_found",
                                                       "recognized_intervals", "recognized_intervals_wrong",
                                                       "test_frames_per_second")},
               "stored_demonstrations": len(stored), "incompatible": incompatible,
               "stored_seconds": [round(w.duration, 2) for _, _, w in stored],
               "label_cut_seconds": [round(x.end - x.start, 2) for x in events]}
        for name, lib in (("stored demonstrations", live_lib), ("same events, cut from labels", cut_lib)):
            row[name] = {"full_rate": streams(lambda clip: lib, truth, g.windows, False, SEED)}
            for seed in range(3):
                row[name][f"live_4hz, draw {seed}"] = streams(lambda clip: lib, truth, g.windows, True, SEED + seed)
            row[name] = {k: {"sit_stand_found": v["sit_stand_found"], "outcomes": v["sit_stand_outcomes"],
                             "wrong_per_minute": v["wrong_per_minute"]} for k, v in row[name].items()}
        # Each stored demonstration's nearest label-cut event of its action, by embedding
        sv, _ = embed(encoder, [w for _, _, w in stored])
        cv, _ = embed(encoder, [x.window for x in events])
        action_of = {a: n.replace(" ", "_") for a, n in names.items()}
        nearest = []
        for (d, a, w), v in zip(stored, sv):
            same = [cv[i] for i, x in enumerate(events) if x.label == action_of[a] and np.isfinite(cv[i, 0])]
            if np.isfinite(v[0]) and same:
                nearest.append(float(np.min(1 - np.array(same) @ v)))
        row["stored_to_nearest_label_cut_event"] = {"median": r(np.median(nearest), 4), "values": [r(x, 4) for x in nearest]}
        out[mode] = row
        print(json.dumps({mode: {k: v for k, v in row.items() if k in ("stored demonstrations",
                                                                       "same events, cut from labels")}}), flush=True)
    write("live_replay", out)


def live_path(folder):
    """The live server's people path replayed in-process on a controlled clock: detection, ByteTrack, TrackSegments,
    pose and matched_joints as CameraPreview.annotate runs them, then ActionTracker. Two factors: the frames as
    decoded or as live_teach.py sends them (shrunk to 640 pixels, JPEG quality 85), and every frame or the frame the
    clip has reached every 0.25 s (4 Hz, about the rate the live server kept up with). Libraries: the demonstrations
    the live server stored, and the same events cut from the labels."""
    import sqlite3
    import cv2
    import live_teach
    from home_tower import action_store, compare_video as video
    from home_tower.household import TrackSegments
    plain = get_encoder()
    encoder = ev.Remembered(plain)
    g = Domain("G")
    by_clip = ev.truth_of(g.segments, {s.clip for s in g.segments})
    server = json.loads((HERE / "live_teach_round3.json").read_text())
    libraries = {}
    for mode in ("clip_order", "each_subject_in_turn"):
        db = sqlite3.connect(f"{(Path(folder) / f'live_history_{mode}.sqlite3').resolve().as_uri()}?mode=ro", uri=True)
        names, stored, _ = action_store.stored_demonstrations(db)
        db.close()
        lib = actions.build_library(plain, names, [(a, w, d) for d, a, w in stored])
        lib.encoder = encoder
        libraries[f"{mode}: stored"] = lib
        events = [x for label in live_teach.TAUGHT for x in live_teach.choose(g.segments, label,
                                                                               mode == "each_subject_in_turn")]
        libraries[f"{mode}: label-cut"] = teach(encoder, [(x.label, (x.window, None, None)) for x in events])
    clips = server["clip_order"]["test_clips"]
    detection, pose = video.load_models((video.POSE_GATE_MODEL, video.MODELS[-1]))
    _, detector, object_classes = detection
    _, pose_model, pose_classes = pose
    out = {}
    for shrunk in (True, False):
        for rate in (4, None):
            config = f"{'640 px JPEG' if shrunk else 'as decoded'}, {'4 Hz' if rate else 'every frame'}"
            logs = {name: [] for name in libraries}
            stats = {"frames": 0, "frames_with_person": 0, "frames_with_joints": 0, "segments": 0}
            started = time.time()
            for clip in clips:
                capture = cv2.VideoCapture(str(live_teach.video_path(clip)))
                fps, index, kept, frames = capture.get(cv2.CAP_PROP_FPS), 0, -1, []
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    t = index / fps
                    index += 1
                    if rate:
                        slot = int(t * rate)
                        if slot == kept:
                            continue
                        kept = slot
                    if shrunk:
                        scale = 640 / max(image.shape[:2])
                        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
                        image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1],
                                             cv2.IMREAD_COLOR)
                    frames.append((t, image))
                tracker = video.new_tracker()
                segments = TrackSegments()
                trackers = {name: actions.ActionTracker(segments, Logged(lib)) for name, lib in libraries.items()}
                seen = set()
                for t, frame in frames:
                    result = video.predict_frame(detector, frame, object_classes, tracker.args.track_low_thresh)
                    people, track_ids = video.track_people(frame, result, tracker)
                    ids = segments.observe(video.person_boxes(people, track_ids), t)
                    seen |= set(ids.values())
                    joints = []
                    if len(people):
                        found = video.predict_frame(pose_model, frame, pose_classes, video.DETECTION_CONFIDENCE)
                        joints = video.matched_joints(people, found, track_ids)
                    stats["frames"] += 1
                    stats["frames_with_person"] += bool(len(people))
                    stats["frames_with_joints"] += any(j is not None for _, _, j in joints)
                    for action_tracker in trackers.values():
                        action_tracker.observe(joints, ids, t, (frame.shape[1], frame.shape[0]),
                                               video.object_boxes(result))
                segments.close(frames[-1][0])
                stats["segments"] += len(seen)
                for name, action_tracker in trackers.items():
                    action_tracker.close()
                    recognized = [i for i in action_tracker.intervals.closed if i.state == actions.RECOGNIZED]
                    for segment in by_clip[clip]:
                        if segment.label in live_teach.TAUGHT:
                            logs[name].append(attribute(segment, action_tracker.library.log, recognized))
                    logs[name].append(("wrong", sum(not any(x.label == i.name.replace(" ", "_") and x.start - .5 < i.end
                                                            and x.end + .5 > i.start for x in by_clip[clip])
                                                    for i in recognized)))
            row = {"clips": len(clips), **stats, "seconds": round(time.time() - started)}
            for name, log in logs.items():
                outcomes = [x for x in log if not isinstance(x, tuple)]
                row[name] = {"found": f"{outcomes.count('found')}/{len(outcomes)}",
                             "outcomes": dict(Counter(outcomes).most_common()),
                             "recognized_wrong": sum(x[1] for x in log if isinstance(x, tuple))}
            out[config] = row
            print(json.dumps({config: row}), flush=True)
            write("live_path", out)


# ---------------------------------------------------------------------------------------------------- held out
def heldout():
    """MCFD, once: taught by every development action segment, with the product as it is and with the third round's
    frozen choices. Segment readings (it has no `other`: static false acceptance only) and streams, per camera."""
    encoder = get_encoder()
    g, c, vectors, energy, labels, subjects, home = load_dev(encoder)
    m = Domain("M")
    mv, me = embed(encoder, [s.window for s in m.segments])
    dev = np.arange(len(labels))
    cameras = np.array([s.clip.split("/")[1] for s in m.segments])
    out = {"segments": dict(Counter(m.labels.tolist())), "clips": len(m.windows), "configurations": {}}
    configurations = {"product as it is (knn3, threshold 0.138)": ("knn3 (product)", {"k": 3}, encoder.threshold,
                                                                    None)}
    for rule in ("knn3 (product)", json.loads(RESULTS.read_text())["reject"]["selection"]["chosen"]):
        params, tau, _, model = fit_rule(rule, vectors, labels, energy, subjects, dev)
        configurations[f"{rule}, threshold chosen on all 14 development people"] = (rule, params, tau, model)
    for name, (rule, params, tau, model) in configurations.items():
        lib = Lib(vectors, labels, energy, subjects)
        pred, score, margin = apply_rule(rule, params, lib, mv, me, model)
        result = {"params": params, "tau": r(tau, 4), **outcome(m.labels, pred, score, margin, tau)}
        result["by_camera"] = {cam: {k: outcome(m.labels[cameras == cam], pred[cameras == cam], score[cameras == cam],
                                                margin[cameras == cam], tau)[k]
                                     for k in ("recall", "far_static", "known", "static")}
                               for cam in sorted(set(cameras))}
        out["configurations"][name] = result
        print(json.dumps({name: {k: result[k] for k in ("recall", "precision", "far_static", "false_rejection")}}),
              flush=True)
    # Streams through the product's tracker, taught by every development action segment as cut from the labels
    remembered = ev.Remembered(encoder)
    library = ev.library(remembered, ev.encode(remembered, [s.window for s in g.segments + c.segments]),
                         [(i, s.label) for i, s in enumerate(g.segments + c.segments) if s.label in ACTIONS])
    truth = ev.truth_of(m.segments, set(m.windows))
    truth = {clip: items for clip, items in truth.items() if m.windows.get(clip) is not None}
    out["streams"] = {rate: streams(lambda clip: library, truth, m.windows, rate == "live_4hz", SEED)
                      for rate in ("full_rate", "live_4hz")}
    print(json.dumps({"streams": {k: (v["event_f1"], v["sit_stand_found"], v["wrong_per_minute"])
                                  for k, v in out["streams"].items()}}), flush=True)
    write("heldout", out)


# ---------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("diagnose", "reject", "short", "heldout"):
        mode.add_argument(f"--{name}", action="store_true")
    mode.add_argument("--replay-live", metavar="FOLDER", help="the histories live_teach.py --keep-history kept")
    mode.add_argument("--live-path", metavar="FOLDER", help="the live server's people path replayed in-process")
    mode.add_argument("--compare-encoder", metavar="CHECKPOINT", help="a fine-tuned checkpoint (export.py's .pth)")
    parser.add_argument("--kinds", nargs="+", help="with --short: only these demonstration kinds, added to the results")
    parser.add_argument("--tested", choices=("G", "C"), help="with --compare-encoder: the home the run never saw")
    args = parser.parse_args()
    if args.live_path:
        return live_path(args.live_path)
    if args.replay_live:
        return replay_live(args.replay_live)
    if args.compare_encoder:
        return compare_encoder(args.compare_encoder, args.tested)
    if args.diagnose:
        diagnose()
    elif args.reject:
        reject()
    elif args.short:
        short(args.kinds)
    elif args.heldout:
        heldout()
    else:
        raise SystemExit("not written yet")


if __name__ == "__main__":
    main()
