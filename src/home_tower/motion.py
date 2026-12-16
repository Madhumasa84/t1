"""Time-indexed motion buffers for track segments, and the movement features read from them.

A buffer holds one segment's observations: (time, person box, 17 COCO joints or None). Times are the pipeline's own
timestamps, so the frame rate may vary. A window of observations is resampled onto a regular grid by linear
interpolation, per joint, only between two observations in which the joint was visible and that are at most
fill_gap(times) apart: MAX_FILL_GAP at the usual live rate, more when the camera itself delivers frames further apart,
never more than MAX_BRIDGE_GAP. Nothing is interpolated across a longer gap. Features are body-relative (mid-hip origin, torso-length units), so a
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
# A slower camera leaves its frames further apart, and a fixed gap then refused valid recordings (stage 13.3: at 2 fps
# 37-48% of them). There a gap of BRIDGE_INTERVALS of the window's own typical interval between observations is bridged
# too (one frame missed, with jitter), never longer than MAX_BRIDGE_GAP. At 4.2 fps and above nothing changes. Chosen
# in checks/stage13_actions/low_fps.py; its recognition guard found 15 and 19 of 37 sit-downs and stand-ups at 2 and
# 3 fps against 6 and 12 with the fixed gap, with no more than 0.2 more wrong intervals a minute at any rate.
BRIDGE_INTERVALS = 2.5
MAX_BRIDGE_GAP = 1.25  # seconds: a longer gap is the body not seen, at any frame rate
MIN_POSES = 4  # observations with a pose that a demonstration needs, at any frame rate
SLOW_CAMERA_HZ = 4.0  # below this many frames a second, a refusal says that the camera was slow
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
# Movement segmentation: where one movement begins and ends in a segment's stream. Chosen on development subjects 1-3
# of GMDCSA24 (checks/stage13_actions/action_eval.py --ablate).
TRANSITION, MOVING = "transition", "moving"
TRANSITION_ON, TRANSITION_OFF = .3, .15  # posture change a second that starts a transition, and that continues it
MOVING_ON, MOVING_OFF = .9, .6  # torso lengths a second that start other movement, and that continue it
MIN_MOVEMENT, MAX_MOVEMENT = .75, 5.0  # seconds: the shortest and the longest window read as one movement
MOVEMENT_PAD = .2  # seconds kept on either side of a posture transition
MOVEMENT_JOIN = .3  # seconds: a pause no longer than this does not end a movement
SIGNAL_SMOOTHING = 3  # grid steps the movement signals are averaged over
TRANSITION_LAG = 3  # grid steps either side over which a posture change is measured
STYLE_FIELDS = ("duration_seconds", "mean_speed", "peak_speed", "peak_limb_speed", "smoothness", "vertical_amplitude",
                "forward_lean_degrees", "lean_range_degrees", "knee_range_degrees", "time_to_peak", "limb_amplitude",
                "arm_coordination", "arm_leg_coordination", "hand_preference")
MIN_HAND_TRAVEL = .5  # torso lengths both wrists must travel together before one hand is said to be preferred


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


def fill_gap(times):
    """The longest gap between observations at times (N,) that is bridged: MAX_FILL_GAP, or BRIDGE_INTERVALS of their
    median interval when the frames themselves came further apart, but never more than MAX_BRIDGE_GAP. A pose missing
    from frames that did arrive leaves the median as it is, so it is never bridged for longer."""
    if len(times) < 2:
        return MAX_FILL_GAP
    interval = float(np.median(np.diff(times)))
    return min(MAX_BRIDGE_GAP, max(MAX_FILL_GAP, BRIDGE_INTERVALS * interval))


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
    legs: np.ndarray = None  # (G,) how far the ankles are below the hips, in torso lengths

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
    gap = fill_gap(window.times)
    joints = resample(window.times, visible_joints(window.joints), grid, gap)
    boxes = resample(window.times, window.boxes, grid, gap)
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
        legs = np.nanmean(positions[:, [BODY.index(L_ANKLE), BODY.index(R_ANKLE)], 1], axis=1)
    features[~readable] = np.nan
    return Steps(grid, features, readable, scale, path, trunk, angles[:, 2:4], limb_speed, legs)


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


@dataclass
class Movement:
    """One stretch of a segment in which the person moved. kind is TRANSITION when the posture changed (sitting down,
    standing up, lying down, falling) and MOVING when the body or limbs moved without that (walking, waving)."""
    kind: str
    start: float
    end: float

    @property
    def seconds(self):
        return self.end - self.start


def _smoothed(values, steps):
    """The moving average over steps grid steps of the values that could be read; NaN where none could."""
    known = np.isfinite(values)
    kernel = np.ones(steps)
    total = np.convolve(np.where(known, values, 0.0), kernel, "same")
    count = np.convolve(known.astype(float), kernel, "same")
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def movement_signals(steps):
    """Two signals per grid step, 0 where they can't be read. energy: the faster of the body and its fastest wrist or
    ankle, in torso lengths a second (joint velocities). transition: how fast the posture changes, a second, where
    the posture is the trunk's inclination, the height of the hips above the ankles and the bend of the knees; a
    walker's posture hardly changes, while someone sitting down changes all three."""
    hz = 1 / (steps.grid[1] - steps.grid[0])
    with _quiet():
        body = np.linalg.norm(steps.features[:, -7:-5], axis=1)
        limbs = np.nanmax(steps.limb_speed, axis=1)
        energy = _smoothed(np.fmax(body, limbs), SIGNAL_SMOOTHING)
        legs = steps.legs if steps.legs is not None else np.full(len(steps.grid), np.nan)
        posture = np.stack([_smoothed(steps.trunk * 2, SIGNAL_SMOOTHING), _smoothed(legs / 2, SIGNAL_SMOOTHING),
                            _smoothed(np.nanmean(steps.knees, axis=1), SIGNAL_SMOOTHING)], axis=1)
    transition = np.zeros(len(steps.grid))
    lag = TRANSITION_LAG
    if len(posture) > 2 * lag:
        change = (posture[2 * lag:] - posture[:-2 * lag]) * hz / (2 * lag)
        transition[lag:-lag] = np.sqrt(np.nansum(change ** 2, axis=1))
    return np.nan_to_num(energy), transition


def _runs(mask):
    """[first, last] index pairs of each run of True values."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [[int(first), int(last) - 1] for first, last in zip(edges[::2], edges[1::2])]


def _episodes(signal, on, off, join):
    """Runs where the signal stays above off and somewhere exceeds on, joined across pauses of at most join steps."""
    found = []
    for first, last in _runs(signal > off):
        if signal[first:last + 1].max() <= on:
            continue
        if found and first - found[-1][1] - 1 <= join:
            found[-1][1] = last
        else:
            found.append([first, last])
    return found


def movements(steps):
    """The movements in a window, in order and never overlapping. Posture transitions come first, each kept with
    MOVEMENT_PAD around it and widened to MIN_MOVEMENT (less only where the window itself ends); what moves between
    them is MOVING. Anything shorter than MIN_MOVEMENT is left out. A movement may be longer than MAX_MOVEMENT: the
    reader takes its last MAX_MOVEMENT."""
    if steps is None or len(steps.grid) < 2:
        return []
    grid = steps.grid
    # The grid's rate without the rounding noise of its times: MIN_MOVEMENT is 7.5 steps at 10 Hz, and that noise
    # alone decided whether the shortest movement was 7 steps (which no reader takes) or 8.
    hz = round(1 / (grid[1] - grid[0]), 6)
    energy, transition = movement_signals(steps)
    last, join, pad = len(grid) - 1, int(round(MOVEMENT_JOIN * hz)), int(round(MOVEMENT_PAD * hz))
    shortest = int(math.ceil(MIN_MOVEMENT * hz - 1e-9))
    found, taken = [], np.zeros(len(grid), bool)

    def add(spans, first, end, apart):
        """Add [first, end] to spans in order, as part of the last one when it starts within apart steps of it."""
        if spans and first <= spans[-1][1] + apart:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([first, end])

    padded, widened = [], []
    for first, end in _episodes(transition, TRANSITION_ON, TRANSITION_OFF, join):
        add(padded, max(0, first - pad), min(last, end + pad), 1)  # padded transitions that touch are one
    for first, end in padded:
        missing = shortest - (end - first)
        if missing > 0:
            first, end = max(0, first - missing // 2), min(last, end + missing - missing // 2)
        add(widened, first, end, 0)  # and so are two short ones widened into each other
    for first, end in widened:
        found.append(Movement(TRANSITION, float(grid[first]), float(grid[end])))
        taken[first:end + 1] = True
    moving = np.zeros(len(grid), bool)
    for first, end in _episodes(energy, MOVING_ON, MOVING_OFF, 0):
        moving[first:end + 1] = True
    moving &= ~taken
    spans = []
    for first, end in _runs(moving):
        if spans and first - spans[-1][1] - 1 <= join and not taken[spans[-1][1]:first].any():
            spans[-1][1] = end
        else:
            spans.append([first, end])
    found += [Movement(MOVING, float(grid[first]), float(grid[end])) for first, end in spans if end - first >= shortest]
    return sorted(found, key=lambda movement: movement.start)


ONSET_CONTEXT = 2.0  # seconds before Record searched for where the recorded movement began


@dataclass
class Recorded:
    """The movement a demonstration recording holds, found as the live reader finds movements: the one that overlaps
    the recording longest, or None when nothing moved; count is how many movements the recording overlaps. Whether
    a movement was cut short by Record or Stop is not judged: on the development clips people kept moving around the
    labelled action, and whole and cut recordings looked alike (checks/stage13_actions/enrollment.py)."""
    movement: Movement = None
    count: int = 0


def recorded_movement(window, start, stop):
    """Find the movement in a recording from start to stop. window holds the person's observations from up to
    ONSET_CONTEXT seconds before start until stop, so a movement's onset is found where it really was, not cut at
    Record (round 3 found movements in the recording alone, and its trimmed recordings recognized worse)."""
    steps = read_steps(window, end=stop)
    if steps is None:
        return Recorded()
    found = [movement for movement in movements(steps) if movement.end > start and movement.start < stop]
    if not found:
        return Recorded()
    return Recorded(max(found, key=lambda m: min(m.end, stop) - max(m.start, start)), len(found))


def trimmed(window, found, start, stop):
    """The recording from start to stop cut to its movement (within Record and Stop), which leaves out the time
    taken to press the buttons; the whole recording when no movement was found or the cut holds one observation.
    Stage 13.3: at the live rate this found as many sit-downs and stand-ups as untrimmed recordings with 1 s of
    reaction time and twice as many with 2 s, with fewer wrong intervals (enrollment.py --part trim)."""
    recorded = window.between(start, stop)
    if found.movement is None:
        return recorded
    kept = recorded.between(max(start, found.movement.start), min(stop, found.movement.end))
    return kept if len(kept.times) > 1 else recorded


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


def _correlation(first, second, least=8):
    """Pearson correlation of two speed profiles over the steps where both were seen; NaN with fewer than least
    such steps or when either never changes."""
    both = np.isfinite(first) & np.isfinite(second)
    if both.sum() < least or np.std(first[both]) < 1e-6 or np.std(second[both]) < 1e-6:
        return math.nan
    return float(np.corrcoef(first[both], second[both])[0, 1])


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
        # Wrists and ankles relative to the body: how far they reach, whether they move together, and which hand.
        ends = steps.features[:, :2 * len(BODY)].reshape(len(steps.grid), len(BODY), 2)[
            :, [BODY.index(joint) for joint in LIMB_ENDS]]
        reach = np.linalg.norm(np.nanpercentile(ends[readable], 95, axis=0)
                               - np.nanpercentile(ends[readable], 5, axis=0), axis=1) if readable.any() else None
        relative = np.linalg.norm(np.gradient(ends, 1 / GRID_HZ, axis=0), axis=2)[readable]
        travel = np.nansum(relative[:, :2], axis=0) / GRID_HZ  # left and right wrist, torso lengths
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
            "limb_amplitude": np.nanmax(reach) if reach is not None and np.isfinite(reach).any() else math.nan,
            "arm_coordination": _correlation(relative[:, 0], relative[:, 1]),
            "arm_leg_coordination": _correlation(np.nanmean(relative[:, :2], axis=1),
                                                 np.nanmean(relative[:, 2:], axis=1)),
            # -1 the left hand did all the moving, +1 the right. The pose model names the person's own sides.
            "hand_preference": (travel[1] - travel[0]) / travel.sum() if travel.sum() >= MIN_HAND_TRAVEL
            else math.nan,
        }
    return {key: (round(float(value), 4) + 0.0 if value is not None and math.isfinite(value) else None)
            for key, value in values.items()}


@dataclass
class Quality:
    readable_share: float
    longest_gap: float
    moving: bool
    duration: float
    allowed_gap: float = MAX_FILL_GAP
    poses: int = MIN_POSES
    frame_rate: float = None  # the camera's frames a second while the person was seen (median interval), or None

    def problems(self, min_seconds=.4, max_seconds=15.0):
        """Why a window can't serve as a demonstration, as plain sentences (empty when it can)."""
        found = []
        slow = self.frame_rate is not None and self.frame_rate < SLOW_CAMERA_HZ
        camera = f" The camera was processing about {self.frame_rate:.1f} frames a second." if slow else ""
        if self.duration < min_seconds:
            found.append(f"It lasted {self.duration:.1f} s; record at least {min_seconds:g} s.")
        if self.duration > max_seconds:
            found.append(f"It lasted {self.duration:.1f} s; keep it under {max_seconds:g} s.")
        if self.poses < MIN_POSES:
            found.append(f"The body was seen in only {self.poses} frames; at least {MIN_POSES} are needed.{camera}")
        elif self.longest_gap > self.allowed_gap:
            found.append(f"The body was not seen for {self.longest_gap:.1f} s during the recording.{camera}")
        if self.poses >= MIN_POSES and self.readable_share < MIN_READABLE_SHARE:
            found.append(f"The body was clearly visible only {self.readable_share:.0%} of the time.")
        if self.poses >= MIN_POSES and not self.moving:
            found.append("The person did not move.")
        return found


def quality(window, start=None, end=None):
    """How well a window shows its person over the recording from start to end (default its first and last
    observation): a gap counts from the recording's own start and to its end, so a person who left view before Stop,
    or was first seen late, is not judged on the part they were seen in alone. Visibility and movement are read
    between the first and last observations, so a slow camera's first frame arriving after Record costs nothing."""
    start = window.times[0] if start is None or not len(window.times) else min(start, window.times[0])
    end = window.times[-1] if end is None or not len(window.times) else max(end, window.times[-1])
    if not len(window.times):
        return Quality(0.0, 0.0, False, 0.0, MAX_FILL_GAP, 0, None)
    posed = np.isfinite(window.joints[:, 0, 0])
    times = window.times[posed]
    gaps = np.diff(times) if len(times) > 1 else np.zeros(0)
    edge_gaps = [times[0] - start, end - times[-1]] if len(times) else [end - start]
    steps = read_steps(window)
    interval = float(np.median(np.diff(window.times))) if len(window.times) > 1 else 0.0
    return Quality(readable_share=steps.readable_share if steps is not None else 0.0,
                   longest_gap=float(max([*gaps, *edge_gaps, 0.0])),
                   moving=steps is not None and bool(steps.readable.any()) and not is_still(steps),
                   duration=float(end - start), allowed_gap=fill_gap(window.times), poses=int(posed.sum()),
                   frame_rate=1 / interval if interval > 0 else None)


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
