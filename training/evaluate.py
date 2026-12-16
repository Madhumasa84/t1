"""Measures of an embedding on people it never trained on: classifying known actions, learning new actions from a
few demonstrations and rejecting unknown ones the way Home Tower does, and whether style vectors of one person agree
across sessions. Run on a finished run:  python evaluate.py runs/<name> [--part test]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import augment
import data
import model as network


def auroc(positive, negative):
    """The chance that a positive scores above a negative (ties count half). nan without both."""
    positive, negative = np.asarray(positive, dtype=np.float64), np.asarray(negative, dtype=np.float64)
    if not len(positive) or not len(negative):
        return float("nan")
    order = np.argsort(np.concatenate([positive, negative]), kind="mergesort")
    values = np.concatenate([positive, negative])[order]
    ranks = np.empty(len(values))
    start = 0
    while start < len(values):  # average ranks over ties
        stop = start
        while stop + 1 < len(values) and values[stop + 1] == values[start]:
            stop += 1
        ranks[order[start:stop + 1]] = (start + stop) / 2 + 1
        start = stop + 1
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2)
                 / (len(positive) * len(negative)))


@torch.no_grad()
def embed(model, subset, device, options=None, levels=(), workers=2):
    """Embeddings (N, 256) of a subset, each clip prepared once without randomness unless options say otherwise;
    with levels, also the pooled features of those blocks. A GPU is given 256 clips at once and a CPU 16: there
    more is no faster and takes about 11 MB a clip."""
    loader = torch.utils.data.DataLoader(augment.Prepared(subset, options), num_workers=workers,
                                         batch_size=256 if device.type == "cuda" else 16)
    model.eval()
    embeddings, pooled = [], [[] for _ in levels]
    for inputs, _, _ in loader:
        out = model.embed(inputs.to(device), tuple(levels))
        if levels:
            out, features = out
            for store, feature in zip(pooled, features):
                store.append(feature.float().cpu())
        embeddings.append(out.float().cpu())
    embeddings = torch.cat(embeddings) if embeddings else torch.zeros(0, network.EMBEDDING)
    return (embeddings, [torch.cat(store) for store in pooled]) if levels else embeddings


@torch.no_grad()
def top1(model, embeddings, labels, device):
    """Accuracy of the model's classifier on embeddings of known classes."""
    if not len(labels):
        return float("nan")
    scores = model.cls_head.fc(embeddings.to(device)).cpu()
    return float((scores.argmax(dim=1).numpy() == labels).mean())


def few_shot(embeddings, labels, subjects, way=5, shots=3, episodes=300, nearest=3, seed=0, accept=.05):
    """Learning actions from demonstrations, as Home Tower does it. In each episode `way` actions are taught with
    `shots` clips each, all by one group of people, and clips by everyone else are read: an action is as far as the
    mean cosine distance to its `nearest` nearest demonstrations, the nearest action is the answer, and clips of
    actions that weren't taught are the unknown movement. Returns accuracy over taught actions, the AUROC of taught
    against untaught by distance, and the share of taught clips accepted when `accept` of untaught ones are."""
    unit = torch.nn.functional.normalize(embeddings, dim=1).numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    people = np.unique(subjects)
    classes = np.unique(labels)
    if way < 1 or len(classes) < way + 1 or len(people) < 2:  # nothing to teach, nothing left untaught, or nobody else
        return {"episodes": 0}
    correct, total, aurocs, accepted = 0, 0, [], []
    done = 0
    for _ in range(episodes * 4):
        if done == episodes:
            break
        teachers = rng.choice(people, max(1, len(people) // 2), replace=False)
        taught = rng.choice(classes, way, replace=False)
        from_teachers = np.isin(subjects, teachers)
        demos, usable = [], True
        for label in taught:
            pool = np.flatnonzero(from_teachers & (labels == label))
            if len(pool) < shots:
                usable = False
                break
            demos.append(rng.choice(pool, shots, replace=False))
        if not usable:
            continue
        queries = np.flatnonzero(~from_teachers)
        if not len(queries):
            continue
        distance = np.stack([np.sort(1 - unit[queries] @ unit[demo].T, axis=1)[:, :nearest].mean(axis=1)
                             for demo in demos], axis=1)
        known = np.isin(labels[queries], taught)
        if not known.any() or known.all():
            continue
        answer = taught[distance.argmin(axis=1)]
        correct += int((answer[known] == labels[queries][known]).sum())
        total += int(known.sum())
        best = distance.min(axis=1)
        aurocs.append(auroc(-best[known], -best[~known]))
        threshold = np.quantile(best[~known], accept)
        accepted.append(float((best[known] <= threshold).mean()))
        done += 1
    if not done:
        return {"episodes": 0}
    return {"episodes": done, "way": way, "shots": shots, "accuracy": correct / total,
            "unknown_auroc": float(np.mean(aurocs)), f"known_accepted_at_{accept:g}_false_acceptance":
            float(np.mean(accepted))}


def style_consistency(vectors, actions, subjects, sessions, max_pairs=200_000, seed=0):
    """Whether one person's way of doing an action is the same on another occasion. Over pairs of clips of the same
    action from different sessions: the AUROC of same-person against different-person pairs by cosine similarity
    (.5: style says nothing; 1: it tells people apart), and how often the most similar clip from another session is
    the same person's. The second number is how much the style vector identifies a person, which is why Home Tower
    never names anyone from it."""
    unit = torch.nn.functional.normalize(vectors, dim=1).numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    same, different, hits, asked = [], [], 0, 0
    for action in np.unique(actions):
        members = np.flatnonzero(actions == action)
        if len(members) < 3:
            continue
        similarity = unit[members] @ unit[members].T
        other_session = sessions[members][:, None] != sessions[members][None, :]
        same_person = subjects[members][:, None] == subjects[members][None, :]
        upper = np.triu(np.ones_like(other_session), 1)
        same.append(similarity[other_session & same_person & upper])
        different.append(similarity[other_session & ~same_person & upper])
        for row in range(len(members)):
            candidates = other_session[row]
            if (candidates & same_person[row]).any() and (candidates & ~same_person[row]).any():
                best = np.flatnonzero(candidates)[similarity[row, candidates].argmax()]
                hits += bool(same_person[row, best])
                asked += 1
    same, different = np.concatenate(same or [np.zeros(0)]), np.concatenate(different or [np.zeros(0)])
    if len(different) > max_pairs:
        different = rng.choice(different, max_pairs, replace=False)
    return {"same_person_pairs": int(len(same)), "different_person_pairs": int(len(different)),
            "auroc": auroc(same, different), "nearest_is_same_person": hits / asked if asked else float("nan"),
            "people": int(len(np.unique(subjects)))}


def report(model, clips, parts, part, config, device, style=None):
    """Every measure for one part ("validation" or "test") of the data. With a style head, style consistency alone:
    its backbone is the action run's it was trained on, where the action measures are, and its classifier is
    untrained."""
    known = data.known_classes(clips, config["data"].get("novel_classes", [])
                               + config["data"].get("validation_novel_classes", []))
    novel = config["data"].get("novel_classes" if part == "test" else "validation_novel_classes", [])
    indices = parts[part]
    names = np.array([clips.classes[label] for label in clips.labels[indices]])
    settings = config.get("eval", {})
    result = {"part": part, "clips": int(len(indices)), "subjects": int(len(np.unique(clips.subjects[indices])))}
    if style is not None:
        everything = data.Subset(clips, indices)
        _, pooled = embed(model, everything, device, levels=style.levels)
        with torch.no_grad():
            vectors = style([level.to(device) for level in pooled],
                            torch.from_numpy(everything.labels).to(device)).cpu()
        result["style"] = style_consistency(vectors, everything.labels, everything.subjects, everything.sessions)
        return result
    views = {"full_rate": None}
    for rate in settings.get("low_fps", [4.0]):
        views[f"{rate:g}_fps"] = {"low_fps": 1.0, "low_fps_range": [rate, rate]}
    for view, options in views.items():
        measured = {}
        seen = data.Subset(clips, indices[np.isin(names, known)], known)
        if len(seen):
            embeddings = embed(model, seen, device, options)
            measured["known_top1"] = top1(model, embeddings, seen.labels, device)
            measured["known_few_shot"] = few_shot(embeddings, seen.labels, seen.subjects, settings.get("way", 5),
                                                  settings.get("shots", 3), settings.get("episodes", 300))
        if novel:
            unseen = data.Subset(clips, indices[np.isin(names, novel)], novel)
            measured["novel_few_shot"] = few_shot(embed(model, unseen, device, options), unseen.labels,
                                                  unseen.subjects, min(settings.get("way", 5), len(novel) - 1),
                                                  settings.get("shots", 3), settings.get("episodes", 300))
        result[view] = measured
    return result


def main():
    import train
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--part", choices=("validation", "test"), default="test")
    parser.add_argument("--checkpoint", default="best.pt")
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips, parts = train.load_data(config)
    saved = torch.load(args.run / args.checkpoint, map_location="cpu", weights_only=True)
    model = network.STGCNPP(saved["model"]["cls_head.fc.weight"].shape[0])
    model.load_state_dict(saved["model"])
    style = None
    if "style" in saved:
        style = network.StyleHead(len(clips.classes), **config.get("style", {}).get("head", {}))
        style.load_state_dict(saved["style"])
        style.to(device).eval()
    result = report(model.to(device), clips, parts, args.part, config, device, style)
    (args.run / f"{args.part}_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
