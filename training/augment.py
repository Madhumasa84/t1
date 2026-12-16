"""From a clip's frames to the network's input, the way Home Tower's stgcn.prepare does it, with the differences
between a dataset and a home camera simulated on the way.

The steps, in the order the product applies them to a camera's stream: observations at the camera's own times (here:
the clip's frames, sped up or slowed down, and for a low frame rate only every few of them, unevenly spaced and
sometimes missed), linear interpolation onto a 30 Hz grid that never crosses a gap longer than MAX_FILL_GAP, the
person moved to the middle and scaled to PERSON_HEIGHT, confidence as the third channel, and 100 frames sampled.
With every augmentation off this gives the product's input exactly (tests/test_training.py).
"""

import math

import numpy as np

from data import L_HIP, MIRROR, NUM_JOINTS, R_HIP

CLIP_LEN, SOURCE_HZ = 100, 30.0
SOURCE_SIZE = (1920, 1080)
PERSON_HEIGHT = .8  # stgcn.PERSON_HEIGHT
MAX_FILL_GAP = .6  # motion.MAX_FILL_GAP
# A detector's box is taller than the span of its joints: the median over Home Tower's cached poses of the
# development clips was 1.26 (10th to 90th percentile 1.12 to 1.63). Used where a dataset has no boxes.
BOX_OVER_JOINTS = 1.26
LIMBS = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16), (0, 1, 2, 3, 4), (13, 14, 15, 16), (7, 8, 9, 10))

DEFAULTS = {
    "crop": [1.0, 1.0],  # the share of the clip kept, taken at a random place
    "speed": [1.0, 1.0],  # how much faster the movement is played
    "low_fps": 0.0,  # the share of clips seen at a home camera's frame rate
    "low_fps_range": [3.0, 5.0],
    "low_fps_jitter": .25,  # frame intervals vary by this share
    "low_fps_miss": .05,  # the share of frames without a pose
    "mirror": 0.0,
    "rotate": 0.0,  # degrees either way
    "height": [1.0, 1.0],  # the person's size relative to PERSON_HEIGHT
    "box": [BOX_OVER_JOINTS, BOX_OVER_JOINTS],  # box height over joint span, where there are no boxes
    "shift": 0.0,  # of the person's height
    "joint_noise": 0.0,  # of the person's height, for a fully confident joint
    "mask": 0.0,  # the share of clips with joints hidden
    "confidence": 0.0,  # how far confidences are scaled and jittered
    "random_frames": False,  # sample frames at random within each of the 100 bins, as MMAction2 trains
}


def settings(overrides=None):
    unknown = set(overrides or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown augmentation settings: {sorted(unknown)}")
    return {**DEFAULTS, **(overrides or {})}


def resample(times, values, grid, max_gap=MAX_FILL_GAP):
    """motion.resample: values at times read on grid, an exact observation or the linear interpolation of the two
    around it when they are at most max_gap apart, NaN elsewhere."""
    out = np.full((len(grid),) + values.shape[1:], np.nan)
    if not len(times):
        return out
    before = np.searchsorted(times, grid, side="right") - 1
    valid = before >= 0
    exact = valid & np.isclose(times[np.clip(before, 0, None)], grid, rtol=0, atol=1e-6)
    out[exact] = values[before[exact]]
    inner = np.flatnonzero(valid & ~exact & (before + 1 < len(times)))
    if len(inner):
        first, second = before[inner], before[inner] + 1
        span = times[second] - times[first]
        close = span <= max_gap + 1e-9
        inner, first, second, span = inner[close], first[close], second[close], span[close]
        weight = ((grid[inner] - times[first]) / span).reshape((-1,) + (1,) * (values.ndim - 1))
        out[inner] = values[first] * (1 - weight) + values[second] * weight
    return out


def low_fps_times(duration, rng, rate, jitter, miss):
    """The times a slow camera would have seen a clip of this duration at: about `rate` a second, unevenly, with
    some frames lost."""
    gaps = (1 / rate) * (1 + rng.uniform(-jitter, jitter, int(duration * rate * 2) + 4))
    times = rng.uniform(0, 1 / rate) + np.concatenate([[0.0], np.cumsum(gaps)])
    times = times[times <= duration]
    return times[rng.random(len(times)) >= miss]


def prepare(keypoint, score, fps, options=None, rng=None, boxes=None):
    """(CLIP_LEN, 17, 3) float32 from one person's frames: keypoint (T, 17, 2) in pixels, score (T, 17), a frame
    without the person having every score 0. boxes (T, 4) are the detector's when the data has them. None when
    fewer than two frames can be read."""
    options = options or DEFAULTS
    rng = rng or np.random.default_rng(0)
    posed = score.sum(axis=1) > 0
    times = np.arange(len(keypoint)) / fps
    joints = np.concatenate([keypoint, score[:, :, None]], axis=2).astype(np.float64)
    joints[~posed] = np.nan
    height = boxes[:, 3] - boxes[:, 1] if boxes is not None else None

    low, high = options["crop"]
    if low < 1.0:
        keep = rng.uniform(low, high) * times[-1]
        start = rng.uniform(0, times[-1] - keep)
        chosen = (times >= start) & (times <= start + keep)
        if chosen.sum() >= 2:
            times, joints = times[chosen] - times[chosen][0], joints[chosen]
            height = height[chosen] if height is not None else None
    times = times / rng.uniform(*options["speed"])

    if options["low_fps"] and rng.random() < options["low_fps"]:
        seen = low_fps_times(times[-1], rng, rng.uniform(*options["low_fps_range"]), options["low_fps_jitter"],
                             options["low_fps_miss"])
        if len(seen) >= 2:
            # What the camera saw is the clip's frame at or just after that moment; the product then interpolates
            # between those.
            nearest = np.clip(np.searchsorted(times, seen), 0, len(times) - 1)
            times, joints = seen, joints[nearest]
            height = height[nearest] if height is not None else None

    steps = int(math.floor((times[-1] - times[0]) * SOURCE_HZ + 1e-6)) + 1
    grid = times[-1] - (np.arange(steps)[::-1] / SOURCE_HZ)
    joints = resample(times, joints, grid)
    filled = np.isfinite(joints).all(axis=(1, 2))
    if filled.sum() < 2:
        return None
    body = joints[filled]
    if height is not None:
        tall = float(np.median(resample(times, height, grid)[filled]))
    else:
        span = body[:, :, 1].max(axis=1) - body[:, :, 1].min(axis=1)
        tall = float(np.median(span)) * rng.uniform(*options["box"])
    if not tall > 0:
        return None
    centre = np.median(body[:, [L_HIP, R_HIP], :2].mean(axis=1), axis=0)
    xy = (body[:, :, :2] - centre) / tall  # in the person's heights
    confidence = body[:, :, 2].copy()

    if options["mirror"] and rng.random() < options["mirror"]:
        xy, confidence = xy[:, MIRROR], confidence[:, MIRROR]
        xy[:, :, 0] *= -1
    if options["rotate"]:
        angle = math.radians(rng.uniform(-options["rotate"], options["rotate"]))
        turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        xy = xy @ turn.T
    if options["confidence"]:
        confidence = confidence * rng.uniform(1 - options["confidence"], 1 + options["confidence"] / 4)
        confidence = confidence + rng.normal(0, options["confidence"] / 4, confidence.shape)
    if options["mask"] and rng.random() < options["mask"]:
        hidden = list(LIMBS[rng.integers(len(LIMBS))]) if rng.random() < .5 else \
            rng.choice(NUM_JOINTS, rng.integers(1, 5), replace=False).tolist()
        first = rng.integers(0, len(xy))
        last = first + rng.integers(max(2, len(xy) // 4), len(xy) + 1)  # hidden for a stretch, not a flicker
        confidence[first:last, hidden] *= rng.uniform(0, .35)
        # A hidden joint is still reported, somewhere near where it should be.
        xy[first:last, hidden] += rng.normal(0, .08, (1, len(hidden), 2)) + rng.normal(
            0, .03, xy[first:last, hidden].shape)
    confidence = np.clip(confidence, 0.0, 1.0)
    if options["joint_noise"]:
        xy = xy + rng.normal(0, options["joint_noise"], xy.shape) * (1.5 - confidence[:, :, None])
    if options["shift"]:
        xy = xy + rng.uniform(-options["shift"], options["shift"], 2)

    size = PERSON_HEIGHT * rng.uniform(*options["height"]) * (SOURCE_SIZE[1] / 2)  # pixels of NTU60's picture
    out = np.zeros((steps, NUM_JOINTS, 3), dtype=np.float32)
    out[filled, :, 0] = xy[:, :, 0] * size / (SOURCE_SIZE[0] / 2)
    out[filled, :, 1] = xy[:, :, 1] * size / (SOURCE_SIZE[1] / 2)
    out[filled, :, 2] = confidence
    if steps < CLIP_LEN:
        indices = np.arange(CLIP_LEN) % steps
    elif options["random_frames"]:
        edges = (np.arange(CLIP_LEN + 1) * steps) // CLIP_LEN
        indices = np.minimum(edges[:-1] + (rng.random(CLIP_LEN) * np.diff(edges)).astype(np.int64), steps - 1)
    else:
        indices = (np.arange(CLIP_LEN) * steps) // CLIP_LEN
    return out[indices]


class Prepared:
    """A torch Dataset over a data.Subset: item -> (input (1, 100, 17, 3), label, index). views=2 gives two
    differently augmented inputs of each clip, stacked, for the contrastive loss."""

    def __init__(self, subset, options=None, seed=0, views=1):
        self.subset, self.options, self.seed, self.views = subset, settings(options), seed, views
        self.epoch = 0

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        keypoint, score = self.subset.frames(index)
        rng = np.random.default_rng((self.seed, self.epoch, index))
        views = []
        for _ in range(self.views):
            prepared = prepare(keypoint, score, self.subset.fps(index), self.options, rng)
            if prepared is None:  # nothing readable after augmentation: the clip as it is
                prepared = prepare(keypoint, score, self.subset.fps(index))
            if prepared is None:
                prepared = np.zeros((CLIP_LEN, NUM_JOINTS, 3), dtype=np.float32)
            views.append(prepared[None])
        return np.stack(views) if self.views > 1 else views[0], int(self.subset.labels[index]), index
