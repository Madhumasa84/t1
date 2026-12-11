"""Time-indexed motion buffers for track segments, and the movement features read from them.

A buffer holds one segment's observations: (time, person box, 17 COCO joints or None). Times are the pipeline's own
timestamps, so the frame rate may vary. A window of observations is resampled onto a regular grid by linear
interpolation, per joint, only between two observations at most MAX_FILL_GAP apart in which the joint was visible:
nothing is interpolated across a longer gap. Features are body-relative (mid-hip origin, torso-length units), so a
person's place in the room never enters them.
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import math
import warnings
import zlib

import numpy as np

if __package__:
    from .posture import JOINT_CONFIDENCE
else:
    from posture import JOINT_CONFIDENCE

L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
BODY = (L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)
LIMB_ENDS = (L_WRIST, R_WRIST, L_ANKLE, R_ANKLE)
ANGLES = ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST), (L_HIP, L_KNEE, L_ANKLE),
          (R_HIP, R_KNEE, R_ANKLE), (L_SHOULDER, L_HIP, L_KNEE), (R_SHOULDER, R_HIP, R_KNEE))
GRID_HZ = 10.0
MAX_FILL_GAP = .6  # seconds: a pose missing for one or two live frames is bridged, a longer gap never is
BUFFER_SECONDS = 15.0
MIN_BODY_JOINTS = 6  # of the 12 body joints, for a grid step to be readable
MIN_READABLE_SHARE = .7
# Torso lengths a second: below this at the 90th percentile of body and limb speed, nobody is moving. Chosen on
# development subjects 1-3 of GMDCSA24: no taught action fell below it; pose jitter alone reaches .3-.5.
STILL_SPEED = .6
SEQUENCE_FORMAT = "pose17-norm-f16/1"
# Per-step feature groups, each multiplied by its weight so that one unit means a comparable change.
FEATURE_WEIGHTS = (("positions", 2 * len(BODY), 1.0), ("displacement", 2, .5), ("angles", len(ANGLES) + 1, 2.0),
                   ("orientation", 2, 1.0), ("velocity", 2, .5), ("limb_speed", len(LIMB_ENDS), .25),
                   ("acceleration", 1, .1))
STEP_FEATURES = sum(size for _, size, _ in FEATURE_WEIGHTS)
STYLE_FIELDS = ("duration_seconds", "mean_speed", "peak_speed", "peak_limb_speed", "smoothness", "vertical_amplitude",
                "forward_lean_degrees", "lean_range_degrees", "knee_range_degrees", "time_to_peak")


@dataclass
class Window:
    """Observations of one segment: times (N,) in seconds, boxes (N, 4) and joints (N, 17, 3) in pixels of a frame
    of frame_size (width, height). A row of joints is NaN where the person had no matched pose."""
    times: np.ndarray
    boxes: np.ndarray
    joints: np.ndarray
    frame_size: tuple

    @property
    def duration(self):
        return float(self.times[-1] - self.times[0]) if len(self.times) else 0.0

    def between(self, start, end):
        keep = (self.times >= start - 1e-9) & (self.times <= end + 1e-9)
        return Window(self.times[keep], self.boxes[keep], self.joints[keep], self.frame_size)


class MotionBuffer:
    """One segment's recent observations, kept for BUFFER_SECONDS (longer while a demonstration is recorded). Each
    observation may carry the labels of detected objects touching the person's box (context): they are reported with
    what the person did, never compared."""

    def __init__(self, frame_size, keep=BUFFER_SECONDS):
        self.frame_size = tuple(frame_size)
        self.keep = keep
        self.hold_from = None  # while set, nothing at or after this time is dropped
        self.times, self.boxes, self.joints, self.context = deque(), deque(), deque(), deque()

    def add(self, now, box, joints, context=()):
        if self.times and now <= self.times[-1]:
            return  # one observation per time; timestamps only move forward
        self.times.append(float(now))
        self.boxes.append(np.asarray(box, dtype=np.float64)[:4])
        self.joints.append(np.full((17, 3), np.nan) if joints is None else np.asarray(joints, dtype=np.float64))
        self.context.append(frozenset(context))
        # A demonstration being recorded is kept from its start, up to twice the usual length.
        oldest = now - self.keep if self.hold_from is None else max(now - 2 * self.keep, min(now - self.keep,
                                                                                               self.hold_from))
        while self.times and self.times[0] < oldest:
            self.times.popleft()
            self.boxes.popleft()
            self.joints.popleft()
            self.context.popleft()

    @property
    def last(self):
        return self.times[-1] if self.times else None

    @property
    def first(self):
        return self.times[0] if self.times else None

    def window(self, start=None, end=None):
        times = np.array(self.times)
        window = Window(times, np.array(self.boxes).reshape(-1, 4), np.array(self.joints).reshape(-1, 17, 3),
                        self.frame_size)
        if start is None and end is None:
            return window
        return window.between(-math.inf if start is None else start, math.inf if end is None else end)

    def truncate(self, end):
        """Forget every observation after end: a segment ended back-dated may hold someone else after it."""
        while self.times and self.times[-1] > end + 1e-9:
            self.times.pop()
            self.boxes.pop()
            self.joints.pop()
            self.context.pop()

    def context_between(self, start, end, share=.5):
        """Object labels touching the person in at least share of the observations from start to end."""
        seen = [labels for t, labels in zip(self.times, self.context) if start - 1e-9 <= t <= end + 1e-9]
        counts = {}
        for labels in seen:
            for label in labels:
                counts[label] = counts.get(label, 0) + 1
        return tuple(sorted(label for label, count in counts.items() if count >= share * len(seen)))


def resample(times, values, grid, max_gap=MAX_FILL_GAP):
    """values (N, ...) at times (N,), read at grid (G,): an exact observation, else the linear interpolation of the
    two around it when they are at most max_gap apart. NaN anywhere it can't be read, and NaN in either neighbour
    stays NaN."""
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


def grid_for(window, hz=GRID_HZ, start=None, end=None):
    """A regular grid ending at end (default the last observation) and starting at or after start."""
    end = window.times[-1] if end is None else end
    start = window.times[0] if start is None else start
    steps = int(math.floor((end - start) * hz + 1e-6)) + 1
    return end - (np.arange(steps)[::-1] / hz)


def visible_joints(joints):
    """Joints (N, 17, 3) with x and y set to NaN where the joint's confidence is below JOINT_CONFIDENCE."""
    seen = joints.copy()
    seen[seen[..., 2] < JOINT_CONFIDENCE, :2] = np.nan
    return seen


def _midpoint(joints, left, right):
    return np.nanmean(joints[:, [left, right], :2], axis=1)


def _angle(a, b, c):
    """The angle at b, in units of pi (0 folded, 1 straight)."""
    first, second = a - b, c - b
    cosine = np.sum(first * second, axis=-1) / (np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1))
    return np.arccos(np.clip(cosine, -1, 1)) / math.pi


@dataclass
class Steps:
    """A window read on a regular grid: features (G, STEP_FEATURES) with NaN where unreadable, the readable steps,
    and the quantities style is read from."""
    grid: np.ndarray
    features: np.ndarray
    readable: np.ndarray
    scale: float
    center: np.ndarray  # (G, 2) body path in torso lengths, from where the window started
    trunk: np.ndarray  # (G,) trunk inclination from upright, in units of pi
    knees: np.ndarray  # (G, 2) knee angles in units of pi
    limb_speed: np.ndarray  # (G, 4) wrist and ankle speeds in torso lengths a second

    @property
    def readable_share(self):
        return float(self.readable.mean()) if len(self.readable) else 0.0


def read_steps(window, hz=GRID_HZ, start=None, end=None):
    """Resample a window and compute every per-step feature. None when the body's scale can't be read."""
    if len(window.times) < 2:
        return None
    grid = grid_for(window, hz, start, end)
    if len(grid) < 2:
        return None
    joints = resample(window.times, visible_joints(window.joints), grid)
    boxes = resample(window.times, window.boxes, grid)
    with _quiet():
        hips, shoulders = _midpoint(joints, L_HIP, R_HIP), _midpoint(joints, L_SHOULDER, R_SHOULDER)
        torso = np.linalg.norm(shoulders - hips, axis=1)
        scale = float(np.nanmedian(torso)) if np.isfinite(torso).any() else math.nan
        heights = boxes[:, 3] - boxes[:, 1]
        if not math.isfinite(scale) or scale <= 1e-6:
            scale = .3 * float(np.nanmedian(heights)) if np.isfinite(heights).any() else math.nan
        if not math.isfinite(scale) or scale <= 1e-6:
            return None
        # With the hips hidden, the body's origin is the shoulders shifted by their usual offset in this window.
        offset = np.nanmedian(hips - shoulders, axis=0) if np.isfinite(hips - shoulders).all(axis=1).any() else None
        center = hips.copy()
        if offset is not None:
            missing = ~np.isfinite(center).all(axis=1)
            center[missing] = shoulders[missing] + offset
        positions = (joints[:, BODY, :2] - center[:, None, :]) / scale
        started = np.flatnonzero(np.isfinite(center).all(axis=1))
        path = (center - center[started[0]]) / scale if len(started) else np.full_like(center, np.nan)
        angles = np.stack([_angle(joints[:, a, :2], joints[:, b, :2], joints[:, c, :2]) for a, b, c in ANGLES], axis=1)
        up = shoulders - hips
        trunk = np.arctan2(np.abs(up[:, 0]), -up[:, 1]) / math.pi  # 0 upright, .5 horizontal (image y points down)
        shoulder_width = np.abs(joints[:, L_SHOULDER, 0] - joints[:, R_SHOULDER, 0]) / scale
        aspect = (boxes[:, 2] - boxes[:, 0]) / heights
        dt = 1 / hz
        velocity = np.gradient(path, dt, axis=0)
        limbs = joints[:, LIMB_ENDS, :2] / scale
        limb_speed = np.linalg.norm(np.gradient(limbs, dt, axis=0), axis=2)
        acceleration = np.linalg.norm(np.gradient(velocity, dt, axis=0), axis=1)
        features = np.concatenate([
            positions.reshape(len(grid), -1), path, np.column_stack([angles, trunk]),
            np.column_stack([shoulder_width, aspect]), velocity, limb_speed, acceleration[:, None]], axis=1)
        readable = np.isfinite(joints[:, BODY, 0]).sum(axis=1) >= MIN_BODY_JOINTS
    features[~readable] = np.nan
    return Steps(grid, features, readable, scale, path, trunk, angles[:, 2:4], limb_speed)


def weights():
    """The weight of every per-step feature, in STEP_FEATURES order."""
    return np.concatenate([np.full(size, weight) for _, size, weight in FEATURE_WEIGHTS])


def energy(steps):
    """How much the person moves: the 90th percentile of the body's speed and of each step's fastest wrist or ankle,
    over readable steps, in torso lengths a second. Limbs count, so a wave of the hand moves as a squat does."""
    readable = steps.readable
    if not readable.any():
        return 0.0
    with _quiet():
        speed = np.linalg.norm(steps.features[readable][:, -7:-5], axis=1)
        limbs = np.nanmax(steps.limb_speed[readable], axis=1)
        values = np.concatenate([speed, limbs])
        values = values[np.isfinite(values)]
    return float(np.percentile(values, 90)) if len(values) else 0.0


def is_still(steps):
    """True when the body and limbs barely move in the readable steps."""
    return bool(steps.readable.any()) and energy(steps) < STILL_SPEED


def window_vector(steps, parts=4):
    """The per-step features averaged over each of parts equal stretches of the window, then their spread: a fixed
    length vector that keeps the movement's shape over time. NaN where a feature was never readable."""
    features = steps.features * weights()
    pieces = np.array_split(np.arange(len(features)), parts)
    with _quiet():
        means = [np.nanmean(features[piece], axis=0) if len(piece) else np.full(STEP_FEATURES, np.nan)
                 for piece in pieces]
        spread = np.nanstd(features, axis=0)
    return np.concatenate(means + [spread])


def style_statistics(steps, duration):
    """How one performance was carried out, all body-relative: STYLE_FIELDS to numbers (None when unreadable)."""
    readable = steps.readable
    with _quiet():
        speed = np.linalg.norm(np.gradient(steps.center, 1 / GRID_HZ, axis=0), axis=1)
        speed[~readable] = np.nan
        peak = np.nanpercentile(speed, 95) if np.isfinite(speed).any() else math.nan
        limbs = steps.limb_speed[readable]
        jerk = np.gradient(np.gradient(np.gradient(steps.center, 1 / GRID_HZ, axis=0), 1 / GRID_HZ, axis=0),
                           1 / GRID_HZ, axis=0)
        jerk_power = np.nansum(np.sum(jerk ** 2, axis=1)[readable]) / GRID_HZ
        smoothness = (-math.log(duration ** 3 / peak ** 2 * jerk_power)
                      if peak > 1e-3 and jerk_power > 0 and duration > 0 else math.nan)
        vertical = steps.center[readable, 1]
        trunk = steps.trunk[readable] * 180
        knees = steps.knees[readable] * 180
        values = {
            "duration_seconds": duration,
            "mean_speed": np.nanmean(speed),
            "peak_speed": peak,
            "peak_limb_speed": np.nanpercentile(limbs, 95) if np.isfinite(limbs).any() else math.nan,
            "smoothness": smoothness,
            "vertical_amplitude": np.nanmax(vertical) - np.nanmin(vertical)
            if np.isfinite(vertical).any() else math.nan,
            "forward_lean_degrees": np.nanmean(trunk),
            "lean_range_degrees": np.nanmax(trunk) - np.nanmin(trunk) if np.isfinite(trunk).any() else math.nan,
            "knee_range_degrees": np.nanmean(np.nanmax(knees, axis=0) - np.nanmin(knees, axis=0))
            if np.isfinite(knees).any() else math.nan,
            "time_to_peak": float(np.nanargmax(speed)) / max(1, len(speed) - 1)
            if np.isfinite(speed).any() else math.nan,
        }
    return {key: (round(float(value), 4) if value is not None and math.isfinite(value) else None)
            for key, value in values.items()}


@dataclass
class Quality:
    readable_share: float
    longest_gap: float
    moving: bool
    duration: float

    def problems(self, min_seconds=.4, max_seconds=15.0):
        """Why a window can't serve as a demonstration, as plain sentences (empty when it can)."""
        found = []
        if self.duration < min_seconds:
            found.append(f"It lasted {self.duration:.1f} s; record at least {min_seconds:g} s.")
        if self.duration > max_seconds:
            found.append(f"It lasted {self.duration:.1f} s; keep it under {max_seconds:g} s.")
        if self.longest_gap > MAX_FILL_GAP:
            found.append(f"The body was not seen for {self.longest_gap:.1f} s in the middle.")
        if self.readable_share < MIN_READABLE_SHARE:
            found.append(f"The body was clearly visible only {self.readable_share:.0%} of the time.")
        if not self.moving:
            found.append("The person did not move.")
        return found


def quality(window):
    """How well a window shows its person."""
    posed = np.isfinite(window.joints[:, 0, 0]) if len(window.times) else np.zeros(0, bool)
    times = window.times[posed]
    gaps = np.diff(times) if len(times) > 1 else np.zeros(0)
    edge_gaps = [times[0] - window.times[0], window.times[-1] - times[-1]] if len(times) else [window.duration]
    steps = read_steps(window)
    return Quality(readable_share=steps.readable_share if steps is not None else 0.0,
                   longest_gap=float(max([*gaps, *edge_gaps, 0.0])),
                   moving=steps is not None and bool(steps.readable.any()) and not is_still(steps),
                   duration=window.duration)


def pack_window(window):
    """Bytes of a window's derived pose sequence: times from its start, the box and joints as fractions of the frame,
    and confidences, as float16. Never pixels."""
    width, height = window.frame_size
    scale = np.array([width, height, width, height], dtype=np.float64)
    joints = window.joints.copy()
    joints[..., 0] /= width
    joints[..., 1] /= height
    rows = np.column_stack([window.times - window.times[0], window.boxes / scale, joints.reshape(len(joints), -1)])
    header = np.array([len(rows), rows.shape[1]], dtype="<u4").tobytes()
    return header + zlib.compress(rows.astype("<f2").tobytes())


def unpack_window(data, frame_size):
    """The Window that pack_window stored, in pixels of frame_size and times from zero."""
    count, columns = np.frombuffer(data[:8], dtype="<u4")
    if columns != 1 + 4 + 51:
        raise ValueError("Unknown pose sequence layout")
    rows = np.frombuffer(zlib.decompress(data[8:]), dtype="<f2").astype(np.float64).reshape(int(count), int(columns))
    width, height = frame_size
    joints = rows[:, 5:].reshape(-1, 17, 3)
    joints[..., 0] *= width
    joints[..., 1] *= height
    return Window(rows[:, 0], rows[:, 1:5] * np.array([width, height, width, height]), joints, tuple(frame_size))


def pack_array(array):
    """A float32 array as bytes with its shape: no pickle."""
    array = np.ascontiguousarray(array, dtype="<f4")
    return np.array([array.ndim, *array.shape], dtype="<u4").tobytes() + array.tobytes()


def unpack_array(data):
    ndim = int(np.frombuffer(data[:4], dtype="<u4")[0])
    shape = tuple(int(value) for value in np.frombuffer(data[4:4 + 4 * ndim], dtype="<u4"))
    return np.frombuffer(data[4 + 4 * ndim:], dtype="<f4").reshape(shape).astype(np.float64)


@contextmanager
def _quiet():
    """Silence numpy's warnings about all-NaN slices, which are expected for unreadable stretches."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield
