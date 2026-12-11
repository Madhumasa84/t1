"""Optional trainable projection heads: an action embedding and a style embedding from one shared representation.

A small trunk on top of a motion representation (ST-GCN++ embeddings) feeds two heads, each L2-normalized:
- the action head is trained with a supervised contrastive loss on action labels, so performances of one action by
  different people come together;
- the style head is trained with the same loss on people, counting only pairs of the same action as positives or
  negatives, so it learns how one person performs an action, not which action it is.
They are trained offline (evaluate() below) and are not used by the live product: the results decide whether they help.
A style embedding is never used to name anyone.
"""

from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional

HIDDEN, OUTPUT, TEMPERATURE, EPOCHS = 128, 64, .1, 300


class Heads(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.trunk = nn.Sequential(nn.Linear(inputs, HIDDEN), nn.ReLU(), nn.Dropout(.2), nn.Linear(HIDDEN, HIDDEN),
                                   nn.ReLU())
        self.action = nn.Linear(HIDDEN, OUTPUT)
        self.style = nn.Linear(HIDDEN, OUTPUT)

    def forward(self, x):
        hidden = self.trunk((x - self.mean) / self.scale)
        return functional.normalize(self.action(hidden), dim=1), functional.normalize(self.style(hidden), dim=1)


def supervised_contrastive(z, labels, allowed=None):
    """Supervised contrastive loss: each sample's same-label samples are pulled closer than the others in allowed."""
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool)
    allowed = ~eye if allowed is None else allowed & ~eye
    positive = (labels[:, None] == labels[None, :]) & allowed
    logits = (z @ z.T / TEMPERATURE).masked_fill(~allowed, -1e9)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    rows = positive.any(dim=1) & ((allowed & ~positive).any(dim=1))
    if not rows.any():
        return z.sum() * 0
    return -((log_prob * positive).sum(dim=1)[rows] / positive.sum(dim=1)[rows]).mean()


def train(features, actions, people, seed=0, epochs=EPOCHS, style_weight=1.0):
    """Heads trained on (N, D) features with action and person labels (integers)."""
    torch.manual_seed(seed)
    x = torch.tensor(np.asarray(features), dtype=torch.float32)
    action = torch.tensor(actions)
    person = torch.tensor(people)
    heads = Heads(x.shape[1])
    heads.mean.copy_(x.mean(dim=0))
    heads.scale.copy_(x.std(dim=0) + 1e-6)
    optimizer = torch.optim.Adam(heads.parameters(), lr=1e-3, weight_decay=1e-4)
    same_action = action[:, None] == action[None, :]
    heads.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        action_z, style_z = heads(x)
        loss = supervised_contrastive(action_z, action)
        if style_weight:
            loss = loss + style_weight * supervised_contrastive(style_z, person, same_action)
        loss.backward()
        optimizer.step()
    return heads.eval()


def project(heads, features):
    with torch.inference_mode():
        action_z, style_z = heads(torch.tensor(np.asarray(features), dtype=torch.float32))
    return action_z.numpy().astype(np.float64), style_z.numpy().astype(np.float64)


def _nearest_prototype(train, train_labels, test):
    """Labels of test rows by their nearest train row (cosine), and that distance."""
    train = train / np.linalg.norm(train, axis=1, keepdims=True)
    test = test / np.linalg.norm(test, axis=1, keepdims=True)
    distances = 1 - test @ train.T
    nearest = distances.argmin(axis=1)
    return [train_labels[i] for i in nearest], distances.min(axis=1)


def _auroc(known, unknown):
    known, unknown = np.asarray(known)[:, None], np.asarray(unknown)[None, :]
    if not known.size or not unknown.size:
        return None
    return round(float(np.mean((known < unknown) + .5 * (known == unknown))), 3)


def _centroid_accuracy(vectors, targets, groups, clips):
    """Nearest-centroid accuracy of targets, holding out each clip and comparing only within its group."""
    hits = trials = 0
    for i in range(len(vectors)):
        pool = [j for j in range(len(vectors)) if clips[j] != clips[i] and groups[j] == groups[i]]
        classes = sorted({targets[j] for j in pool})
        if targets[i] not in classes or len(classes) < 2:
            continue
        centroids = {c: np.mean([vectors[j] for j in pool if targets[j] == c], axis=0) for c in classes}
        distance = {c: 1 - float(np.dot(vectors[i], m) / (np.linalg.norm(vectors[i]) * np.linalg.norm(m)))
                    for c, m in centroids.items()}
        hits += min(distance, key=distance.get) == targets[i]
        trials += 1
    return round(hits / trials, 3) if trials else None


def evaluate(segments, codes, dataset, seed):
    """Approach E's heads against the raw embeddings: actions on the held-out person, a new action held out of
    training, and whether the style head separates people within an action better than the action head."""
    encoded = [i for i, code in enumerate(codes) if code.embedding is not None]
    known = [i for i in encoded if segments[i].label in dataset.ACTIONS]
    others = [i for i in encoded if segments[i].label in dataset.OTHER]
    dev = [i for i in known if segments[i].subject in dataset.DEV_SUBJECTS]
    test = [i for i in known if segments[i].subject in dataset.TEST_SUBJECTS]
    test_other = [i for i in others if segments[i].subject in dataset.TEST_SUBJECTS]
    size = next(len(code.embedding) for code in codes if code.embedding is not None)
    embed = np.array([code.embedding if code.embedding is not None else np.zeros(size) for code in codes])
    label_id = {label: index for index, label in enumerate(dataset.ACTIONS)}
    person_id = {person: index for index, person in enumerate(sorted({s.subject for s in segments}))}

    def labels(indices):
        return [label_id[segments[i].label] for i in indices], [person_id[segments[i].subject] for i in indices]

    out = {}
    heads = train(embed[dev], *labels(dev), seed=seed)
    raw = {"train": embed[dev], "test": embed[test], "other": embed[test_other]}
    projected = {key: project(heads, value)[0] for key, value in raw.items()}
    for name, space in (("raw_embedding", raw), ("action_head", projected)):
        predicted, distance = _nearest_prototype(space["train"], [segments[i].label for i in dev], space["test"])
        _, other_distance = _nearest_prototype(space["train"], [segments[i].label for i in dev], space["other"])
        out[name] = {"held_out_person_closed_set_accuracy": round(float(np.mean(
            [p == segments[i].label for p, i in zip(predicted, test)])), 3),
            "unknown_auroc_other": _auroc(distance, other_distance)}
    # A new action: train the heads without it, then enrol five demonstrations of every action.
    rng = np.random.default_rng(seed)
    new_action = {}
    for held in dataset.ACTIONS:
        seen = [i for i in dev if segments[i].label != held]
        heads_without = train(embed[seen], *labels(seen), seed=seed)
        pool = defaultdict(list)
        for i in dev:
            pool[segments[i].label].append(i)
        hits = {"raw_embedding": [], "action_head": []}
        target = [i for i in test if segments[i].label == held]
        if not target:
            continue
        for _ in range(10):
            shots = [i for items in pool.values() for i in rng.choice(items, min(5, len(items)), replace=False)]
            for name, transform in (("raw_embedding", lambda v: v),
                                    ("action_head", lambda v, heads=heads_without: project(heads, v)[0])):
                predicted, _ = _nearest_prototype(transform(embed[shots]), [segments[i].label for i in shots],
                                                  transform(embed[target]))
                hits[name].append(np.mean([p == held for p in predicted]))
        new_action[held] = {name: round(float(np.mean(values)), 3) for name, values in hits.items()} | {
            "test_segments": len(target)}
    out["new_action_5_shot_recall"] = new_action
    # Style: held-out recordings of the development people. Train on two thirds of each person's recordings.
    clips = sorted({segments[i].clip for i in dev})
    held_clips = set(clips[::3])
    fit = [i for i in dev if segments[i].clip not in held_clips]
    check = [i for i in dev if segments[i].clip in held_clips]
    style_heads = train(embed[fit], *labels(fit), seed=seed)
    action_z, style_z = project(style_heads, embed[dev])
    by_index = {i: row for row, i in enumerate(dev)}
    targets = [segments[i].subject for i in dev]
    actions_of = [segments[i].label for i in dev]
    clip_of = [segments[i].clip if segments[i].clip in held_clips else "train" for i in dev]
    usable = [by_index[i] for i in check]

    def held_out(vectors, target, group):
        subset = usable + [by_index[i] for i in fit]
        return _centroid_accuracy([vectors[k] for k in subset], [target[k] for k in subset],
                                  [group[k] for k in subset], [clip_of[k] for k in subset])

    everything = ["all"] * len(dev)
    out["style_separation_held_out_recordings"] = {
        "subject_from_style_head_within_action": held_out(style_z, targets, actions_of),
        "subject_from_action_head_within_action": held_out(action_z, targets, actions_of),
        "subject_from_raw_embedding_within_action": held_out(embed[dev], targets, actions_of),
        "action_from_style_head": held_out(style_z, actions_of, everything),
        "action_from_action_head": held_out(action_z, actions_of, everything),
        "chance_subject": round(1 / len(dataset.DEV_SUBJECTS), 3), "chance_action": round(1 / len(dataset.ACTIONS), 3),
        "held_out_recordings": len(held_clips)}
    return out
