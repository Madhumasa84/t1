"""Skeleton clips for training, in one compact format whatever dataset they come from.

A clip set is an .npz without pickled objects: every clip's COCO-17 keypoints in pixels and their confidences laid
end to end, with each clip's label, subject, session, frame rate and name. convert.py writes these files from each
dataset's own layout. Subjects are kept so that training and evaluation never share a person (split_subjects).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NUM_JOINTS = 17
# COCO-17 pairs that swap when a skeleton is mirrored.
MIRROR = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)
L_HIP, R_HIP = 11, 12


@dataclass
class Clips:
    """N clips. keypoint (F, 17, 2) and score (F, 17) hold all frames; clip i owns frames offsets[i]:offsets[i+1].
    A frame without the person has score 0 for every joint. labels index classes. subjects and sessions are text:
    the subject names a person within a dataset ("ntu:017"), the session a recording occasion of that person."""
    keypoint: np.ndarray
    score: np.ndarray
    offsets: np.ndarray
    labels: np.ndarray
    classes: list
    subjects: np.ndarray
    sessions: np.ndarray
    fps: np.ndarray
    names: np.ndarray

    def __len__(self):
        return len(self.labels)

    def frames(self, index):
        first, last = self.offsets[index], self.offsets[index + 1]
        return self.keypoint[first:last].astype(np.float32), self.score[first:last].astype(np.float32)

    def seconds(self, index):
        return float(self.offsets[index + 1] - self.offsets[index]) / float(self.fps[index])

    def select(self, keep):
        """The clips at indices keep, sharing the frame arrays."""
        keep = np.asarray(keep, dtype=np.int64)
        return Subset(self, keep)


class Subset:
    """Some clips of a Clips, with labels renumbered by an optional class list."""

    def __init__(self, clips, indices, classes=None):
        self.clips, self.indices = clips, np.asarray(indices, dtype=np.int64)
        self.classes = list(classes) if classes is not None else list(clips.classes)
        lookup = {name: number for number, name in enumerate(self.classes)}
        self.labels = np.array([lookup[clips.classes[label]] for label in clips.labels[self.indices]], dtype=np.int64)
        self.subjects = clips.subjects[self.indices]
        self.sessions = clips.sessions[self.indices]

    def __len__(self):
        return len(self.indices)

    def frames(self, index):
        return self.clips.frames(self.indices[index])

    def fps(self, index):
        return float(self.clips.fps[self.indices[index]])


def save(path, keypoints, scores, labels, classes, subjects, sessions, fps, names):
    """Write a clip set. keypoints and scores are lists of (T, 17, 2) and (T, 17) arrays, one per clip. The file
    appears under its name only once it is whole, so one that exists never has to be converted again."""
    lengths = np.array([len(item) for item in keypoints], dtype=np.int64)
    if not len(lengths):
        raise ValueError("No clips to save")
    path = Path(path)
    part = path.with_name(path.name + ".part.npz")
    np.savez_compressed(
        part, keypoint=np.concatenate(keypoints).astype(np.float16), score=np.concatenate(scores).astype(np.float16),
        offsets=np.concatenate([[0], np.cumsum(lengths)]), labels=np.asarray(labels, dtype=np.int32),
        classes=np.asarray(classes, dtype=str), subjects=np.asarray(subjects, dtype=str),
        sessions=np.asarray(sessions, dtype=str), fps=np.asarray(fps, dtype=np.float32),
        names=np.asarray(names, dtype=str))
    part.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        clips = Clips(data["keypoint"], data["score"], data["offsets"], data["labels"],
                      [str(name) for name in data["classes"]], data["subjects"], data["sessions"], data["fps"],
                      data["names"])
    if clips.keypoint.shape[1:] != (NUM_JOINTS, 2) or clips.score.shape[1:] != (NUM_JOINTS,):
        raise ValueError(f"{path} is not a COCO-17 clip set")
    if len(clips.offsets) != len(clips) + 1 or clips.offsets[-1] != len(clips.keypoint):
        raise ValueError(f"{path} has inconsistent clip offsets")
    return clips


def merge(sets, label_map=None):
    """Several clip sets as one. label_map renames classes ({"ntu:sitting down": "sit_down"}), which is how the same
    action in two datasets becomes one class; a key ending in * renames every class starting with it; a class
    mapped to None is dropped. Unmapped classes keep their names. A class is in the result only when a clip has it:
    a set may name classes whose clips its converter left out, as NTU's two-person classes are."""
    label_map = label_map or {}
    prefixes = [(key[:-1], value) for key, value in label_map.items() if key.endswith("*")]

    def renamed(name):
        if name in label_map:
            return label_map[name]
        return next((value for prefix, value in prefixes if name.startswith(prefix)), name)

    every = [item.classes[label] for item in sets for label in np.unique(item.labels)]
    unused = [key for key in label_map if not (any(name.startswith(key[:-1]) for name in every)
                                               if key.endswith("*") else key in every)]
    if unused:
        raise ValueError(f"label_map names classes that aren't in the data: {unused[:6]}")
    names = [[renamed(name) for name in item.classes] for item in sets]
    classes = sorted({renamed(name) for name in every} - {None})
    lookup = {name: number for number, name in enumerate(classes)}
    keypoints, scores, offsets, labels, kept, total = [], [], [0], [], [], 0
    for item, group in zip(sets, names):
        keep = np.array([group[label] is not None for label in item.labels])
        labels.append(np.array([lookup[group[label]] for label in item.labels[keep]], dtype=np.int32))
        kept.append((item, keep))
        for index in np.flatnonzero(keep):
            first, last = item.offsets[index], item.offsets[index + 1]
            keypoints.append(item.keypoint[first:last])
            scores.append(item.score[first:last])
            total += last - first
            offsets.append(total)
    return Clips(np.concatenate(keypoints), np.concatenate(scores), np.array(offsets, dtype=np.int64),
                 np.concatenate(labels), classes, np.concatenate([item.subjects[keep] for item, keep in kept]),
                 np.concatenate([item.sessions[keep] for item, keep in kept]),
                 np.concatenate([item.fps[keep] for item, keep in kept]),
                 np.concatenate([item.names[keep] for item, keep in kept]))


def split_subjects(clips, train, validation, novel_classes=()):
    """Indices for training, validation and test, by person. Only the subjects listed in train are trained on and
    only those in validation are used to choose settings; everyone else is test, so a person who was never listed
    can't end up in training. Clips of novel_classes never train, whoever performs them: they are held back to test
    learning an action from a few examples and rejecting an unknown one. Raises when a listed subject doesn't exist,
    so a misspelt identifier is noticed."""
    train, validation, novel = set(train), set(validation), set(novel_classes)
    present = set(clips.subjects.tolist())
    if train & validation:
        raise ValueError(f"Subjects in both train and validation: {sorted(train & validation)}")
    missing = (train | validation) - present
    if missing:
        raise ValueError(f"Subjects not in the data: {sorted(missing)[:8]}")
    unknown = novel - set(clips.classes)
    if unknown:
        raise ValueError(f"Novel classes not in the data: {sorted(unknown)[:8]}")
    is_novel = np.array([clips.classes[label] in novel for label in clips.labels])
    in_train = np.isin(clips.subjects, sorted(train))
    in_validation = np.isin(clips.subjects, sorted(validation))
    parts = {"train": np.flatnonzero(in_train & ~is_novel), "validation": np.flatnonzero(in_validation),
             "test": np.flatnonzero(~in_train & ~in_validation)}
    people = {name: set(clips.subjects[indices].tolist()) for name, indices in parts.items()}
    assert not (people["train"] & people["validation"] or people["train"] & people["test"]
                or people["validation"] & people["test"]), "A subject is in two parts"
    return parts


def known_classes(clips, novel_classes=()):
    novel = set(novel_classes)
    return [name for name in clips.classes if name not in novel]


class ClassBatches:
    """Batches of `classes` labels with `shots` clips each, drawn without end: every batch then holds positives for
    the contrastive loss and a few-shot episode. With `people`, a batch takes that many people for each of `classes`
    actions, `shots` clips each, for the style loss; clips of one person come from different sessions where they
    have more than one."""

    def __init__(self, labels, classes, shots, batches, seed=0, subjects=None, sessions=None, people=0):
        self.labels, self.classes, self.shots, self.batches = np.asarray(labels), classes, shots, batches
        self.rng = np.random.default_rng(seed)
        self.people = people
        self.sessions = sessions
        if people:
            groups = {}
            for index, (label, subject) in enumerate(zip(self.labels, subjects)):
                groups.setdefault(int(label), {}).setdefault(str(subject), []).append(index)
            # An action can be used when enough people did it more than once.
            self.groups = {label: {subject: items for subject, items in by.items() if len(items) >= shots}
                           for label, by in groups.items()}
            self.groups = {label: by for label, by in self.groups.items() if len(by) >= people}
            if len(self.groups) < 1:
                raise ValueError("No action has enough people with repeated clips for style training")
        else:
            self.groups = {int(label): np.flatnonzero(self.labels == label) for label in np.unique(self.labels)}
            if len(self.groups) < classes:
                raise ValueError(f"{len(self.groups)} classes in the data, {classes} asked for in a batch")

    def __len__(self):
        return self.batches

    def _spread(self, items):
        """shots clips of one person and action, from as many sessions as possible."""
        if self.sessions is None:
            return self.rng.choice(items, self.shots, replace=False)
        order = self.rng.permutation(items)
        chosen, seen = [], set()
        for index in order:  # first one per session, then whatever is left
            if self.sessions[index] not in seen:
                chosen.append(index)
                seen.add(self.sessions[index])
        chosen += [index for index in order if index not in chosen]
        return np.array(chosen[:self.shots])

    def __iter__(self):
        labels = sorted(self.groups)
        for _ in range(self.batches):
            batch = []
            picked = self.rng.choice(labels, min(self.classes, len(labels)), replace=False)
            for label in picked:
                if self.people:
                    names = sorted(self.groups[label])
                    for subject in self.rng.choice(names, self.people, replace=False):
                        batch.extend(self._spread(self.groups[label][subject]).tolist())
                else:
                    items = self.groups[label]
                    batch.extend(self.rng.choice(items, self.shots, replace=len(items) < self.shots).tolist())
            yield batch


def synthetic(classes=6, subjects=8, repeats=4, seed=0, fps=30.0):
    """Made-up clips for checking that the pipeline runs: each class is a limb swinging at its own rate, each subject
    has their own speed and reach, and every repeat is its own session. Not for measuring anything."""
    rng = np.random.default_rng(seed)
    stand = np.array([(0, -1.45), (-.05, -1.5), (.05, -1.5), (-.1, -1.45), (.1, -1.45), (-.25, -1.0), (.25, -1.0),
                      (-.3, -.55), (.3, -.55), (-.32, -.1), (.32, -.1), (-.15, 0), (.15, 0), (-.16, .55), (.16, .55),
                      (-.17, 1.1), (.17, 1.1)])
    keypoints, scores, labels, people, sessions, names = [], [], [], [], [], []
    for subject in range(subjects):
        speed, reach = rng.uniform(.7, 1.4), rng.uniform(.6, 1.4)
        for label in range(classes):
            for repeat in range(repeats):
                steps = int(rng.uniform(1.5, 3.5) * fps)
                t = np.arange(steps) / fps
                pose = np.repeat(stand[None], steps, axis=0)
                joint = (9, 10, 15, 16, 7, 8)[label % 6]
                swing = reach * .4 * np.sin(2 * np.pi * (.6 + .3 * (label // 6)) * speed * t)
                pose[:, joint, label % 2] += swing
                torso, x, y = rng.uniform(60, 140), rng.uniform(200, 1700), rng.uniform(300, 800)
                pixels = pose * torso + (x, y) + rng.normal(0, 1.0, pose.shape)
                keypoints.append(pixels)
                scores.append(np.clip(rng.normal(.9, .05, (steps, NUM_JOINTS)), 0, 1))
                labels.append(label)
                people.append(f"synthetic:{subject:02d}")
                sessions.append(f"r{repeat}")
                names.append(f"s{subject:02d}a{label:02d}r{repeat}")
    lengths = np.array([len(item) for item in keypoints])
    return Clips(np.concatenate(keypoints).astype(np.float16), np.concatenate(scores).astype(np.float16),
                 np.concatenate([[0], np.cumsum(lengths)]), np.array(labels, dtype=np.int32),
                 [f"synthetic:{label}" for label in range(classes)], np.array(people), np.array(sessions),
                 np.full(len(labels), fps, dtype=np.float32), np.array(names))
