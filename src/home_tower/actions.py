"""Learn actions from a few confirmed demonstrations and recognize them in each segment's movement.

An action is a name with demonstrations. Each demonstration is encoded once per encoder into a prototype. A segment's
stream is cut into movements where the person moves (motion.movements). A movement is compared with every action,
over the movement itself and over a trailing window as long as that action's typical demonstration, and read as one
action, unknown movement, stillness, or insufficient evidence (see docs/action-learning.md). A movement that has ended
and was recognized as a whole is an action interval; while a movement goes on, consecutive agreeing readings open one,
which ends when the action stops matching, the segment ends or coverage ends. Buffers and intervals are kept per
segment, so they never join two people.
"""

from dataclasses import dataclass, field
import logging
import math
import queue
from statistics import median
import sys
import threading

import numpy as np

if __package__:
    from . import motion
else:
    import motion

FEATURES, DTW, NEURAL = "motion-features", "motion-dtw", "stgcnpp-ntu60-2d"
RECOGNIZED, UNKNOWN, STILL, INSUFFICIENT = "recognized", "unknown", "still", "insufficient"
EVAL_STEP = .5  # seconds between readings of one segment
MAX_EVALUATIONS_PER_FRAME = 2  # segments read per processed frame, the longest-waiting first
WORKER_THREADS = 1  # math threads the live worker computes with, leaving the other cores to the camera's models
MIN_WINDOW, MAX_WINDOW = .6, 8.0
AGREEING_READINGS = 2  # readings of the same action, while a movement goes on, before an interval opens
SETTLE = .6  # seconds a movement must have been over before it is read as ended: a shorter pause may be part of it
HORIZON = motion.MAX_MOVEMENT + 2.0  # seconds of a segment searched for movements at each reading
WHOLE = "movement"  # among a reading's encodings, the key of the whole movement's window
ONGOING_STEP = 1.0  # seconds a movement must have gone on since its last reading before it is read again
SHOWN_SECONDS = 2.0  # an action recognized as it ended stays a segment's current action this long, to be seen
UNKNOWN_READINGS = 4  # readings of unknown movement before it becomes a review candidate
HOLD_SECONDS = 1.5  # insufficient readings keep an interval open at most this long
MARGIN = 1.15  # the nearest action must be this much nearer (relative to its threshold) than the next
MISLABEL_RATIO = .8  # a demonstration nearer to another action than this share of its own looks mislabelled
SPREAD_FACTOR, MIN_SPREAD, MAX_SPREAD = 1.5, .6, 1.5  # per-action threshold from its own demonstrations' spread
MIN_COMMON = .5  # share of dimensions two vectors must both have for a distance
DTW_BAND = .3  # warping allowed, as a share of the sequence length
DTW_MAX_STEPS = 40


def vector_distance(a, b):
    """Root mean square difference over the dimensions both vectors have; infinite when they share too few."""
    common = np.isfinite(a) & np.isfinite(b)
    if common.sum() < MIN_COMMON * len(a):
        return math.inf
    return float(np.sqrt(np.mean((a[common] - b[common]) ** 2)))


def dtw_distance(a, b, band=DTW_BAND):
    """Dynamic time warping of two step-feature sequences (readable steps only), normalized by their total length."""
    a = a[np.isfinite(a).any(axis=1)]
    b = b[np.isfinite(b).any(axis=1)]
    if len(a) < 3 or len(b) < 3:
        return math.inf
    both = np.isfinite(a)[:, None, :] & np.isfinite(b)[None, :, :]
    difference = np.where(both, a[:, None, :] - b[None, :, :], 0.0)
    shared = both.sum(axis=2)
    with np.errstate(all="ignore"):
        cost = np.sqrt((difference ** 2).sum(axis=2) / shared)
    cost[shared < MIN_COMMON * a.shape[1]] = np.nanmax(cost[np.isfinite(cost)]) if np.isfinite(cost).any() else 1e3
    n, m = cost.shape
    width = max(1, int(math.ceil(band * max(n, m))))
    previous = [math.inf] * (m + 1)
    previous[0] = 0.0
    for i in range(1, n + 1):
        row = cost[i - 1].tolist()
        current = [math.inf] * (m + 1)
        centre = i * m / n
        low, high = max(1, int(centre - width)), min(m, int(math.ceil(centre + width)))
        for j in range(low, high + 1):
            best = previous[j - 1]
            if previous[j] < best:
                best = previous[j]
            if current[j - 1] < best:
                best = current[j - 1]
            current[j] = row[j - 1] + best
        previous = current
    return previous[m] / (n + m)


def cosine_distance(a, b):
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 1 - float(np.dot(a, b)) / norm if norm > 0 else math.inf


@dataclass
class Encoding:
    """An encoder's reading of one window: the embedding (None when the window can't be read) and its steps."""
    embedding: object
    steps: object


class FeatureEncoder:
    """Approach A: the window vector of motion.py, compared by root mean square difference.

    threshold is the distance accepted; with spread, an action with three or more demonstrations accepts instead
    SPREAD_FACTOR times the largest distance between a demonstration and its nearest other one, within
    [MIN_SPREAD, MAX_SPREAD] times threshold. gate is the share of an action's slowest demonstration's body speed
    (motion.energy) a window needs before it is compared with that action. rounding is the step window lengths are
    rounded to, so actions of similar length share one window. threshold, gate and spread were chosen on development
    subjects 1-3 by checks/stage13_actions/action_eval.py --calibrate: the setting that recognizes the most actions
    correctly while accepting at most 5% of unrelated movement."""
    # version 2: gaps bridged by the camera's own frame rate (motion.fill_gap); nothing else changed
    name, version, threshold, gate, spread, rounding = FEATURES, "2", .152, .7, False, .5
    nearest = 1  # an action is as far as the mean distance to this many of its nearest demonstrations

    @property
    def key(self):
        return f"{self.name}/{self.version}"

    def encode(self, window, start=None, end=None):
        steps = motion.read_steps(window, start=start, end=end)
        if steps is None or steps.readable_share < motion.MIN_READABLE_SHARE:
            return Encoding(None, steps)
        return Encoding(motion.window_vector(steps), steps)

    def encode_many(self, items):
        return [self.encode(*item) for item in items]

    distance = staticmethod(vector_distance)

    def details(self):
        return {"grid_hz": motion.GRID_HZ, "features": motion.STEP_FEATURES, "parts": 4}


class DTWEncoder(FeatureEncoder):
    """Approach B: the weighted per-step features as a sequence, compared by dynamic time warping."""
    name, version, threshold, gate, spread, rounding = DTW, "2", .086, .7, False, .5

    def encode(self, window, start=None, end=None):
        steps = motion.read_steps(window, start=start, end=end)
        if steps is None or steps.readable_share < motion.MIN_READABLE_SHARE:
            return Encoding(None, steps)
        sequence = steps.features * motion.weights()
        if len(sequence) > DTW_MAX_STEPS:
            sequence = sequence[np.linspace(0, len(sequence) - 1, DTW_MAX_STEPS).round().astype(int)]
        return Encoding(sequence, steps)

    distance = staticmethod(dtw_distance)

    def details(self):
        return {"grid_hz": motion.GRID_HZ, "features": motion.STEP_FEATURES, "band": DTW_BAND,
                "max_steps": DTW_MAX_STEPS}


ENCODER_CHOICES = ("features", "dtw", "stgcnpp")
DEFAULT_ENCODER = "stgcnpp"  # falls back to motion features when its checkpoint is missing (see load_encoder)


def load_encoder(choice, weights=None):
    """(encoder, note) for a choice of ENCODER_CHOICES. When ST-GCN++ can't be loaded, the motion-feature encoder is
    used and the note says why; incompatible weights are never loaded."""
    if choice == "features":
        return FeatureEncoder(), None
    if choice == "dtw":
        return DTWEncoder(), None
    if choice != "stgcnpp":
        raise ValueError(f"Unknown action encoder {choice}")
    try:
        if __package__:
            from . import stgcn
        else:
            import stgcn
    except ImportError as error:
        return FeatureEncoder(), f"ST-GCN++ needs PyTorch ({error}); using motion features"
    encoder, why = stgcn.load_encoder(weights) if weights is not None else stgcn.load_encoder()
    if encoder is None:
        return FeatureEncoder(), f"{why}; using motion features"
    return encoder, None


@dataclass
class Example:
    """One demonstration's prototype: its action, its embedding, how long it lasted and how fast the body moved."""
    action: int
    embedding: object
    duration: float
    demonstration: int = None
    energy: float = 0.0


@dataclass
class Reading:
    state: str
    action: int = None
    name: str = None
    score: float = 0.0
    seconds: float = 0.0  # the length of the window that was read
    candidates: tuple = ()  # (name, score) of the nearest actions, best first


class ActionLibrary:
    """Known actions and their prototypes for one encoder, with each action's acceptance threshold."""

    def __init__(self, encoder, names, examples):
        self.encoder = encoder
        self.names = dict(names)  # action -> name
        self.examples = {action: [] for action in self.names}
        for example in examples:
            if example.action in self.examples and example.embedding is not None:
                self.examples[example.action].append(example)
        self.examples = {action: items for action, items in self.examples.items() if items}
        self.durations = {action: window_seconds([item.duration for item in items], encoder.rounding)
                          for action, items in self.examples.items()}
        self.min_energy = {action: min(item.energy for item in items) for action, items in self.examples.items()}
        self.thresholds = {action: self._threshold(items) for action, items in self.examples.items()}

    @property
    def actions(self):
        return list(self.examples)

    def _threshold(self, items):
        base = self.encoder.threshold
        if len(items) < 3 or not self.encoder.spread:
            return base
        nearest = [min(self.encoder.distance(item.embedding, other.embedding) for other in items if other is not item)
                   for item in items]
        nearest = [value for value in nearest if math.isfinite(value)]
        if len(nearest) < 3:
            return base
        return float(np.clip(SPREAD_FACTOR * max(nearest), MIN_SPREAD * base, MAX_SPREAD * base))

    def distance(self, embedding, items):
        """How far an embedding is from an action's demonstrations: the mean distance to the nearest
        encoder.nearest of them, so that one odd demonstration alone neither accepts nor rejects."""
        nearest = sorted(self.encoder.distance(embedding, item.embedding) for item in items)[:self.encoder.nearest]
        return sum(nearest) / len(nearest)

    def _window(self, encodings, action):
        """The encoding an action is compared on: the movement's own window when the stream was cut into movements
        (under WHOLE), else the trailing window as long as the action's typical demonstration."""
        return encodings[WHOLE] if WHOLE in encodings else encodings.get(self.durations[action])

    def distances(self, encodings):
        """{action: distance / threshold} for each action whose window could be read. encodings is {WHOLE: Encoding}
        for a movement, or {seconds: Encoding} of trailing windows."""
        found = {}
        for action, items in self.examples.items():
            encoding = self._window(encodings, action)
            if encoding is None or encoding.embedding is None:
                continue
            if motion.energy(encoding.steps) < self.encoder.gate * self.min_energy[action]:
                found[action] = math.inf  # far slower than every demonstration: not this action
                continue
            found[action] = self.distance(encoding.embedding, items) / self.thresholds[action]
        return found

    def read(self, encodings):
        """One reading from {WHOLE: Encoding} of a movement's window, or from {seconds: Encoding} of the trailing
        windows this library asks for (window_lengths())."""
        relative = self.distances(encodings)
        ranked = sorted(relative.items(), key=lambda item: item[1])
        candidates = tuple((self.names[action], score_of(value)) for action, value in ranked[:3]
                           if math.isfinite(value))
        if ranked:
            action, best = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else math.inf
            if best <= 1 and (second == math.inf or second >= MARGIN * best):
                return Reading(RECOGNIZED, action, self.names[action], score_of(best),
                               _span(self._window(encodings, action).steps), candidates)
        if len(relative) < len(self.examples):
            return Reading(INSUFFICIENT, candidates=candidates)
        latest = encodings[WHOLE] if WHOLE in encodings else encodings.get(min(encodings)) if encodings else None
        steps = latest.steps if latest is not None else None
        if steps is None or steps.readable_share < motion.MIN_READABLE_SHARE:
            return Reading(INSUFFICIENT, candidates=candidates)
        if motion.is_still(steps):
            return Reading(STILL, candidates=candidates)
        # An unfamiliar movement keeps its nearest action's score (below 0.5), so how close unfamiliar movement comes
        # to being accepted can be followed in a home (household_eval.py), not only whether it was.
        return Reading(UNKNOWN, score=candidates[0][1] if candidates else 0.0, seconds=_span(steps),
                       candidates=candidates)

    def window_lengths(self):
        return sorted(set(self.durations.values()))

    def classify(self, encoding):
        """The reading of one whole window (a trimmed clip), every action compared with the same window."""
        return self.read({WHOLE: encoding})

    def suspicious(self, action, embedding):
        """The name of another action a new demonstration of action looks more like, or None. One demonstration is
        compared with single demonstrations here, not with the mean of several as a reading is: a wrongly named
        demonstration is given away by the one it resembles."""
        own = self.examples.get(action)
        if not own or embedding is None:
            return None
        nearest_own = min(self.encoder.distance(embedding, item.embedding) for item in own) / self.thresholds[action]
        others = [(min(self.encoder.distance(embedding, item.embedding) for item in items) / self.thresholds[other],
                   other) for other, items in self.examples.items() if other != action]
        if not others:
            return None
        nearest_other, other = min(others)
        if nearest_other <= 1 and nearest_other < MISLABEL_RATIO * nearest_own:
            return self.names[other]
        return None


def _span(steps):
    """Seconds covered by a window's grid."""
    return round(float(steps.grid[-1] - steps.grid[0]), 2)


def score_of(relative):
    """A match score in [0, 1] from distance / threshold: 0.5 at the threshold, 1 for an exact match."""
    return round(float(np.clip(1 - relative / 2, 0, 1)), 3)


def window_seconds(durations, rounding=.5):
    """The window an action is read over: its median demonstration, rounded so similar actions share a window."""
    value = min(MAX_WINDOW, max(MIN_WINDOW, median(durations)))
    return round(max(rounding, round(value / rounding) * rounding), 2)


@dataclass
class Interval:
    """A closed stretch of one segment read as one action (state recognized) or as unknown movement."""
    segment: int
    track: int
    state: str
    action: int
    name: str
    start: float
    end: float
    score: float
    complete: bool  # False when the segment or coverage ended while it still matched: the duration is cut short
    style: dict = None
    window: object = None  # the derived pose sequence of unknown movement, for review
    context: tuple = ()  # labels of objects touching the person for most of it: reported, never matched


@dataclass
class _Open:
    key: tuple
    name: str
    track: int
    start: float
    end: float
    scores: list = field(default_factory=list)
    count: int = 1


class ActionIntervals:
    """Turn each segment's readings into intervals, one after another: a person does one thing at a time, so an
    interval begins no earlier than the segment's previous one ended. step is the seconds between a segment's
    readings: readings agree only while they follow one another, no further apart than two and a half steps."""

    def __init__(self, step=EVAL_STEP):
        self.step = step
        self.closed = []
        self.open = {}  # segment -> _Open
        self.pending = {}  # segment -> _Open not yet agreed often enough
        self.ends = {}  # segment -> where its last closed interval ended

    def observe(self, segment, track, reading, now, buffer):
        current = self.open.get(segment)
        if reading.state == INSUFFICIENT:
            if current is not None and now - current.end > HOLD_SECONDS:
                self._close(segment, current.end, buffer, complete=False)
            return
        key = (reading.state, reading.action) if reading.state in (RECOGNIZED, UNKNOWN) else None
        if current is not None:
            if current.key == key:
                current.end = now
                current.scores.append(reading.score)
                return
            self._close(segment, current.end, buffer, complete=True)
        if key is None:
            self.pending.pop(segment, None)
            return
        waiting = self.pending.get(segment)
        if waiting is not None and waiting.key == key and now - waiting.end <= self.step * 2.5:
            waiting.count += 1
            waiting.end = now
            waiting.scores.append(reading.score)
        else:
            start = max(now - reading.seconds, buffer.first, self.ends.get(segment, -math.inf))
            waiting = self.pending[segment] = _Open(key, reading.name, track, start, now, [reading.score])
        if waiting.count >= (AGREEING_READINGS if reading.state == RECOGNIZED else UNKNOWN_READINGS):
            self.open[segment] = self.pending.pop(segment)

    def ended(self, segment, track, reading, start, end, buffer, complete=True):
        """A movement from start to end was read as a whole. Recognized, it is an interval without agreeing readings
        before it: its window was the movement itself, not a guess at where the movement lies. Unknown, it is kept
        for review only when it lasted as long as sustained unknown readings would have to. The part of it that an
        earlier interval already covers stays that interval's; what is left counts while it is a movement long.
        Returns the interval this reading closed, or None when it made none."""
        self.pending.pop(segment, None)
        key = (reading.state, reading.action) if reading.state in (RECOGNIZED, UNKNOWN) else None
        current = self.open.get(segment)
        if current is not None:
            if current.key == key:  # readings during the movement already opened it: it ends with the movement
                current.end = end
                current.scores.append(reading.score)
                return self._close(segment, end, buffer, complete)
            self._close(segment, min(current.end, end), buffer, complete=True)
        covered = self.ends.get(segment, -math.inf)
        if covered > start:
            start = covered
            if end - start < motion.MIN_MOVEMENT - 1e-6:
                return None
        if key is None or (reading.state == UNKNOWN and end - start < UNKNOWN_READINGS * EVAL_STEP):
            return None
        self.open[segment] = _Open(key, reading.name, track, start, end, [reading.score])
        return self._close(segment, end, buffer, complete)

    def end_segment(self, segment, end, buffer):
        """The segment ended at end: an open interval closes there, cut short."""
        self.pending.pop(segment, None)
        current = self.open.get(segment)
        if current is not None:
            self._close(segment, min(current.end, end), buffer, complete=False)
        self.ends.pop(segment, None)

    def _close(self, segment, end, buffer, complete):
        current = self.open.pop(segment)
        if end <= current.start:  # none of it lies after the interval before it
            return None
        self.ends[segment] = end
        state, action = current.key
        style = window = None
        context = ()
        if buffer is not None:
            context = buffer.context_between(current.start, end)
            stretch = buffer.window(current.start, end)
            if state == RECOGNIZED:
                steps = motion.read_steps(stretch, start=current.start, end=end)
                if steps is not None and steps.readable_share >= motion.MIN_READABLE_SHARE:
                    style = motion.style_statistics(steps, end - current.start)
            elif len(stretch.times) >= 2:
                window = stretch
        self.closed.append(Interval(segment, current.track, state, action, current.name, current.start, end,
                                    round(float(np.mean(current.scores)), 3), complete, style, window, context))
        return self.closed[-1]

    def report(self):
        return [{"segment": item.segment, "track_id": item.track, "state": item.state, "action": item.name,
                 "start_seconds": round(item.start, 3), "end_seconds": round(item.end, 3), "score": item.score,
                 "complete": item.complete, "style": item.style, "context": list(item.context)}
                for item in sorted(self.closed, key=lambda item: (item.start, item.segment))]


def limit_threads(count):
    """Let PyTorch compute on the calling thread with at most count threads. The limit is per thread (OpenMP), so the
    camera's models on other threads keep theirs; NumPy's math here is single-threaded already."""
    torch = sys.modules.get("torch")  # imported only by the models that use it
    if torch is not None and torch.get_num_threads() != count:
        torch.set_num_threads(count)


class ActionWorker:
    """Encode windows on a background thread, so the camera never waits for the encoder. At most capacity jobs wait:
    a job that doesn't fit is not taken, and its segment is read on a later frame. PyTorch and NumPy release the
    interpreter lock while they compute, so the camera's own models keep running meanwhile. The worker computes with
    WORKER_THREADS math threads: with PyTorch's default it took the camera's cores, and ST-GCN++ cut the live preview
    from 5.3 to 1.9 frames a second (checks/stage13_actions/README.md)."""

    def __init__(self, capacity=2):
        self.jobs = queue.Queue(capacity)
        self.done = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, name="action-encoder", daemon=True)
        self.thread.start()

    def submit(self, key, encoder, items):
        try:
            self.jobs.put_nowait((key, encoder, items))
            return True
        except queue.Full:
            return False

    def _run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            key, encoder, items = job
            try:
                limit_threads(WORKER_THREADS)
                result = encoder.encode_many(items)
            except Exception:  # a failed reading is skipped; the camera goes on
                logging.exception("Action encoder failed")
                result = None
            self.done.put((key, result))

    def results(self):
        found = []
        while True:
            try:
                found.append(self.done.get_nowait())
            except queue.Empty:
                return found

    def stop(self):
        """Let the thread finish its current job and end. Waiting jobs are dropped."""
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        self.jobs.put(None)
        self.thread.join(timeout=5)


class ActionTracker:
    """Motion buffers per segment of one TrackSegments recorder, read on a schedule into action intervals.

    Every step seconds a segment's recent stream is cut into movements (motion.movements), which costs no encoding.
    A movement that has been over for SETTLE seconds is read once, as a whole: one window, the movement's own, from
    motion.MIN_MOVEMENT to motion.MAX_MOVEMENT long. A movement still going on is read up to now, every ONGOING_STEP.
    Someone who isn't moving is not encoded at all. With movements=False every segment is instead read every step
    over each action's trailing window, moving or not, as before movements were found: the comparison in
    checks/stage13_actions.

    Without a worker each due segment is encoded at once (at most budget a frame), so a saved video gives the same
    readings every time. With an ActionWorker, encoding runs on its thread and each reading is applied, at the time it
    was taken, on a later frame; one reading per segment is outstanding at a time, so they apply in order."""

    def __init__(self, segments, library=None, step=EVAL_STEP, budget=MAX_EVALUATIONS_PER_FRAME, worker=None,
                 movements=True):
        self.segments = segments
        self.library = library
        self.step, self.budget = step, budget
        self.worker = worker
        self.movements = movements
        self.read_until = {}  # segment -> end of its last movement read as a whole
        self.read_ongoing = {}  # segment -> end of the window last read while its movement went on
        self.shown = {}  # segment -> (name, score, start, end) of the action last recognized as it ended
        self.encoded = 0  # windows given to the encoder
        self.outstanding = set()  # segments with a reading on the worker
        self.buffers = {}  # segment -> MotionBuffer
        self.tracks = {}  # segment -> track
        self.due = {}  # segment -> time of its next reading
        self.readings = {}  # segment -> latest Reading
        self.intervals = ActionIntervals(max(step, ONGOING_STEP) if movements else step)
        self.recording = None  # (segment, start) of a demonstration being recorded
        self.handled = len(segments.segments)  # closed segments of the recorder already handled
        self.last = None
        self.evaluations = 0

    def set_library(self, library):
        """Read with a new library from now on. Intervals of actions it no longer has are dropped unrecorded."""
        self.library = library
        self.readings.clear()
        self.read_ongoing.clear()
        self.shown.clear()
        self.intervals.pending.clear()
        known = library.names if library is not None else {}
        for segment, interval in list(self.intervals.open.items()):
            state, action = interval.key
            if state == RECOGNIZED and action not in known:
                del self.intervals.open[segment]

    def observe(self, people_joints, segment_ids, now, frame_size, objects=()):
        """Add every person with a segment, given as matched_joints() output with {track: segment}, then read the
        segments that are due, at most budget of them. objects are [(label, xyxy box)] detected in the frame (furniture
        and screens); those touching a person's box are kept as that observation's context."""
        self._end_segments()
        self._apply_finished()
        for track, box, joints in people_joints:
            segment = segment_ids.get(track) if track is not None else None
            if segment is None:
                continue
            if segment not in self.buffers:
                self.buffers[segment] = motion.MotionBuffer(frame_size)
                self.tracks[segment] = track
                self.due[segment] = now + self.step
            self.buffers[segment].add(now, box, joints, touching(box, objects))
        self.last = now
        if self.library is None or not self.library.actions:
            return
        due = sorted((self.due[segment], segment) for segment in set(segment_ids.values())
                     if segment in self.buffers and self.due[segment] <= now + 1e-9 and segment not in self.outstanding)
        for _, segment in due[:self.budget]:
            self._read(segment, now)

    def _read(self, segment, now):
        lengths = self.library.window_lengths()
        buffer = self.buffers[segment]
        if not self.movements:
            plan = (None, now - min(lengths), now)
        else:
            plan = self._movement(segment, now)
            if plan is None:  # nothing to encode
                self.due[segment] = now + self.step
                return
        whole, start, end = plan
        if whole is None:
            window = buffer.window(end - max(lengths) - 1, end)
            keys, items = list(lengths), [(window, end - seconds, end) for seconds in lengths]
        else:
            keys, items = [WHOLE], [(buffer.window(start - 1, end), start, end)]
        if self.worker is None:
            self._apply(segment, plan, self.library, dict(zip(keys, self.library.encoder.encode_many(items))))
        elif self.worker.submit((self, segment, plan, self.library, keys), self.library.encoder, items):
            self.outstanding.add(segment)
        else:
            return  # the worker is busy: try again on the next frame
        # After a movement that ended, one still going on may be waiting: look again on the next frame.
        self.due[segment] = now if whole == "ended" else now + self.step

    def _movement(self, segment, now):
        """What to encode for a segment now: ("ended", start, end) for the earliest movement that is over and not yet
        read, else ("ongoing", start, end) for the one going on, else None. With nobody moving, the reading is
        still or insufficient at once, without the encoder."""
        buffer = self.buffers[segment]
        steps = motion.read_steps(buffer.window(now - HORIZON, now), end=now)
        found = motion.movements(steps)
        done = self.read_until.get(segment, -math.inf)
        ongoing = None
        for movement in found:
            start = max(movement.start, done, movement.end - motion.MAX_MOVEMENT)
            if movement.end <= done + 1e-6 or movement.end - max(movement.start, done) < motion.MIN_MOVEMENT - 1e-6:
                continue
            if movement.end <= now - SETTLE:
                return "ended", start, movement.end
            ongoing = ("ongoing", start, movement.end)
        if ongoing is not None:
            # Read again only once the movement has gone on: during a pause its window is the one already read.
            return ongoing if ongoing[2] >= self.read_ongoing.get(segment, -math.inf) + ONGOING_STEP - 1e-6 else None
        if any(movement.end > now - SETTLE for movement in found):
            return None  # something just began, or is pausing: too little yet to read, and not stillness either
        recent = steps.readable[steps.grid > now - 1.0] if steps is not None else np.zeros(0, bool)
        state = STILL if recent.size and recent.mean() >= motion.MIN_READABLE_SHARE else INSUFFICIENT
        self.readings[segment] = Reading(state)
        self.intervals.observe(segment, self.tracks[segment], self.readings[segment], now, buffer)
        return None

    def _apply_finished(self):
        if self.worker is None:
            return
        for (tracker, segment, plan, library, keys), encodings in self.worker.results():
            if tracker is not self:
                continue
            self.outstanding.discard(segment)
            # A reading of an ended segment, or by a library since replaced, is dropped.
            if encodings is not None and segment in self.buffers and library is self.library:
                self._apply(segment, plan, library, dict(zip(keys, encodings)))

    def _apply(self, segment, plan, library, encodings, complete=True):
        whole, start, end = plan
        reading = library.read(encodings)
        self.evaluations += 1
        self.encoded += len(encodings)
        self.readings[segment] = reading
        buffer = self.buffers[segment]
        if whole == "ended":
            self.read_until[segment] = end
            self.read_ongoing.pop(segment, None)
            interval = self.intervals.ended(segment, self.tracks[segment], reading, max(start, buffer.first), end,
                                            buffer, complete)
            if interval is not None and interval.state == RECOGNIZED:  # shown as it went into the history
                self.shown[segment] = (interval.name, interval.score, interval.start, interval.end)
        else:
            if whole == "ongoing":
                self.read_ongoing[segment] = end
                # An interval opened by these readings starts where the movement did.
                reading.seconds = max(reading.seconds, end - start)
            self.intervals.observe(segment, self.tracks[segment], reading, end, buffer)

    def _flush(self, segment, end):
        """The segment or coverage ended at end with movements not yet read as a whole: read them now, on this
        thread and each over its own window alone, so that an action isn't lost because nothing followed it. There
        can be more than one: a movement is read only once it has been over for SETTLE seconds, and another may
        have begun by then."""
        if not self.movements or self.library is None or not self.library.actions or segment not in self.buffers:
            return
        buffer = self.buffers[segment]
        done = self.read_until.get(segment, -math.inf)
        plans = [("ended", max(movement.start, done, movement.end - motion.MAX_MOVEMENT), movement.end)
                 for movement in motion.movements(motion.read_steps(buffer.window(end - HORIZON, end), end=end))
                 if movement.end > done + 1e-6
                 and movement.end - max(movement.start, done) >= motion.MIN_MOVEMENT - 1e-6]
        if not plans:
            return
        encodings = self.library.encoder.encode_many([(buffer.window(start - 1, last), start, last)
                                                      for _, start, last in plans])
        for plan, encoding in zip(plans, encodings):
            # Only the last movement can have been cut short by the end; the ones before it were over.
            self._apply(segment, plan, self.library, {WHOLE: encoding}, complete=plan is not plans[-1])

    def _end_segments(self):
        for segment, _, _, end, _ in self.segments.segments[self.handled:]:
            if segment in self.buffers:
                self.buffers[segment].truncate(end)
                self._flush(segment, end)
            buffer = self.buffers.pop(segment, None)
            self.intervals.end_segment(segment, end, buffer)
            for kept in (self.tracks, self.due, self.readings, self.read_until, self.read_ongoing, self.shown):
                kept.pop(segment, None)
            self.outstanding.discard(segment)
        self.handled = len(self.segments.segments)

    def close(self):
        """End coverage, after the TrackSegments recorder was closed. Readings still on the worker are dropped."""
        self._end_segments()
        for segment, buffer in list(self.buffers.items()):
            self._flush(segment, buffer.last)
            self.intervals.end_segment(segment, buffer.last, buffer)
        self.buffers.clear()
        self.read_until.clear()
        self.read_ongoing.clear()
        self.shown.clear()
        self.outstanding.clear()
        self.recording = None

    def current(self, segment):
        """What the segment is doing now: its open interval if one is open (with since, when it started), else an
        action recognized as it ended within the last SHOWN_SECONDS, else its latest reading (since None: not yet
        confirmed by agreeing readings)."""
        interval = self.intervals.open.get(segment)
        if interval is not None:
            state, action = interval.key
            return {"state": state, "action": interval.name, "score": round(float(np.mean(interval.scores)), 3),
                    "since": interval.start}
        shown = self.shown.get(segment)
        if shown is not None and self.last is not None and self.last - shown[3] <= SHOWN_SECONDS:
            return {"state": RECOGNIZED, "action": shown[0], "score": shown[1], "since": shown[2]}
        reading = self.readings.get(segment)
        if reading is None:
            return None
        return {"state": reading.state, "action": reading.name, "score": reading.score, "since": None}

    def start_recording(self, segment, now):
        if segment not in self.buffers:
            raise ValueError("That person is not in view now")
        self.buffers[segment].hold_from = now
        self.recording = (segment, now)

    def stop_recording(self, now, context=0.0):
        """The recorded window, with up to context seconds from before Record that the buffer still holds. Fails if
        the person's segment ended meanwhile: the recording may hold two people."""
        if self.recording is None:
            raise ValueError("Nothing is being recorded")
        segment, start = self.recording
        self.recording = None
        buffer = self.buffers.get(segment)
        if buffer is None:
            raise ValueError("The person left view or came too close to someone during the recording; record again")
        buffer.hold_from = None
        return buffer.window(start - context, now)


def touching(box, objects, share=.1):
    """Labels of objects overlapping box by at least share of the smaller of the two."""
    found = set()
    for label, other in objects:
        width = min(box[2], other[2]) - max(box[0], other[0])
        height = min(box[3], other[3]) - max(box[1], other[1])
        smaller = min((box[2] - box[0]) * (box[3] - box[1]), (other[2] - other[0]) * (other[3] - other[1]))
        if width > 0 and height > 0 and smaller > 0 and width * height >= share * smaller:
            found.add(label)
    return found


def example(encoder, action, window, demonstration=None):
    """The prototype of one demonstration window."""
    encoding = encoder.encode(window)
    return Example(action, encoding.embedding, window.duration, demonstration,
                   motion.energy(encoding.steps) if encoding.steps is not None else 0.0)


def build_library(encoder, names, demonstrations):
    """A library from {action: name} and (action, window, demonstration id) demonstrations, encoding each one."""
    return ActionLibrary(encoder, names, [example(encoder, action, window, demonstration)
                                          for action, window, demonstration in demonstrations])
