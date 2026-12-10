"""Estimate TV watch time for tracked people oriented toward an active television."""

from collections import Counter, deque
from math import hypot

import cv2
import numpy as np

if __package__:
    from .arrivals import box_pixels, parse_box
    from .posture import HOLD_SECONDS, JOINT_CONFIDENCE, StateIntervals
else:
    from arrivals import box_pixels, parse_box
    from posture import HOLD_SECONDS, JOINT_CONFIDENCE, StateIntervals

WATCHING = "watching"
UNCERTAIN = "uncertain"
NOT_WATCHING = "not watching"
RECORDED_STATES = (WATCHING, UNCERTAIN)

AUTO = "auto"
TV_ON = "on"
TV_OFF = "off"
TV_STATES = (AUTO, TV_ON, TV_OFF, UNCERTAIN)

TOWARD = "toward"
AWAY = "away"

MIN_TV_PIXELS = 8
SCREEN_MARGIN = .15
# Screen readings are relative to the room, so camera exposure and handheld motion cancel out.
SCREEN_GRID = (16, 9)
ROOM_GRID = (64, 36)
CHANGE_SECONDS = .5
# Compare the screen with an earlier sample only while the box has moved less than one grid cell.
STEADY_SCREEN_IOU = (SCREEN_GRID[0] - 1) / (SCREEN_GRID[0] + 1)
# A screen at least as bright as the room on average is emitting light.
ON_BRIGHTNESS = 1.0
# A darker screen is on when its picture changes at least twice as much as the room, and off when it changes no
# more than the room, as a dark panel reflecting it would.
ON_CHANGE = 2.0
OFF_CHANGE = 1.0
# A still screen is off only when it is also less than half as bright as the room. A dark panel reflects little of
# the room's light, but a glossy one seen at an angle can reflect as much as a dim, still picture gives off, so a
# still screen between half and the room's brightness stays uncertain.
OFF_BRIGHTNESS = .5

# The viewing direction reads the first seven COCO joints: nose, eyes, ears, and shoulders.
VIEWING_JOINTS = 7
MIN_FACE_COS = .25
MAX_AWAY_COS = -.15

ON_SCREEN_MAX_AREA_RATIO = .95
ON_SCREEN_MIN_CONTAINMENT = .80
OCCLUDED_SCREEN_SHARE = .25
CONFIRM_TV_HITS = 5
CONFIRM_TV_WINDOW = 2.0
CONFIRM_TV_IOU = .50
KEEP_TV_IOU = .30
STALE_TV_SECONDS = 2.0
STALE_OCCLUDED_TV_SECONDS = 5.0
# A reading that can't be refreshed is carried this long: a screen read as on stays on while it is hidden, and a
# head keeps its direction while its face can't be seen. Nothing is carried past a reading that says otherwise.
CARRY_SECONDS = 2.0


def _intersection_area(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return width * height if width > 0 and height > 0 else 0.0


def _box_area(box):
    return max(0.0, (box[2] - box[0]) * (box[3] - box[1]))


def _iou(a, b):
    inter = _intersection_area(a, b)
    if inter <= 0:
        return 0.0
    return inter / (_box_area(a) + _box_area(b) - inter)


def is_on_screen_person(person_box, tv_box):
    """True when a person detection lies inside the TV screen (an on-screen actor, not in the room)."""
    if tv_box is None:
        return False
    p_area = _box_area(person_box)
    tv_area = _box_area(tv_box)
    if p_area <= 0 or tv_area <= 0 or p_area > ON_SCREEN_MAX_AREA_RATIO * tv_area:
        return False
    return _intersection_area(person_box, tv_box) / p_area >= ON_SCREEN_MIN_CONTAINMENT


def filter_screen_people(detection, tv_box):
    """Drop person, cat and dog detections inside tv_box, so actors and animals on screen are not in the room."""
    if tv_box is None or len(detection.boxes) == 0:
        return detection
    subject_ids = {index for index, label in detection.names.items() if label in ("person", "cat", "dog")}
    if not subject_ids:
        return detection
    classes = detection.boxes.cls.tolist()
    boxes = detection.boxes.xyxy.tolist()
    keep = [int(cls) not in subject_ids or not is_on_screen_person(box, tv_box) for cls, box in zip(classes, boxes)]
    if all(keep):
        return detection
    return detection[keep]


def _screen_patch_box(tv_box, width, height):
    if tv_box is None:
        return None
    x1, y1, x2, y2 = tv_box
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    ix1 = max(0, min(width, int(round(x1 + SCREEN_MARGIN * bw))))
    ix2 = max(0, min(width, int(round(x2 - SCREEN_MARGIN * bw))))
    iy1 = max(0, min(height, int(round(y1 + SCREEN_MARGIN * bh))))
    iy2 = max(0, min(height, int(round(y2 - SCREEN_MARGIN * bh))))
    if ix2 - ix1 < MIN_TV_PIXELS or iy2 - iy1 < MIN_TV_PIXELS:
        return None
    return ix1, iy1, ix2, iy2


def is_tv_occluded(tv_box, people_boxes, width, height):
    """True when any real person box covers enough of the inner TV screen to spoil brightness reading."""
    patch = _screen_patch_box(tv_box, width, height)
    if patch is None:
        return False
    patch_area = _box_area(patch)
    if patch_area <= 0:
        return False
    return any(
        not is_on_screen_person(box, tv_box) and _intersection_area(box, patch) / patch_area >= OCCLUDED_SCREEN_SHARE
        for box in people_boxes
    )


def parse_tv(value):
    """Validate normalized [x1, y1, x2, y2] TV coordinates in [0, 1], or accept None to clear."""
    return parse_box(value, "TV")


def parse_tv_state(value):
    """Validate a configured TV state mode."""
    if value not in TV_STATES:
        raise ValueError(f"TV state must be one of {', '.join(TV_STATES)}")
    return value


def tv_pixels(tv, width, height):
    """Scale a normalized TV [x1, y1, x2, y2] region to pixel coordinates."""
    return box_pixels(tv, width, height)


def screen_sample(frame, tv_box):
    """Small luma grids of the inner screen and the room, and the screen's brightness relative to the room."""
    height, width = frame.shape[:2]
    patch_box = _screen_patch_box(tv_box, width, height)
    if patch_box is None:
        return None
    x1, y1, x2, y2 = patch_box
    screen = cv2.resize(_luma(frame[y1:y2, x1:x2]), SCREEN_GRID, interpolation=cv2.INTER_AREA)
    room = _luma(cv2.resize(frame, ROOM_GRID, interpolation=cv2.INTER_AREA))
    return {"box": tuple(tv_box), "brightness": float(screen.mean()) / max(1.0, float(room.mean())),
            "screen": screen, "room": room}


def screen_features(sample, earlier=None, clear=True):
    """Brightness relative to the room and, when comparable, screen change relative to room change since earlier.

    The change needs an earlier sample of the same screen area with nobody in front of it: moving hands and
    reflections over a dark panel would otherwise look like a picture.
    """
    change = None
    if clear and earlier is not None and _iou(earlier["box"], sample["box"]) >= STEADY_SCREEN_IOU:
        screen_change = float(np.abs(sample["screen"] - earlier["screen"]).mean())
        room_change = float(np.abs(sample["room"] - earlier["room"]).mean())
        # One luma level of compression noise keeps a still room from inflating the ratio.
        change = round(screen_change / (room_change + 1.0), 4)
    return {"brightness": round(sample["brightness"], 4), "change": change}


def read_screen(features):
    """Read a TV as on, off, or uncertain from screen_features, or None when the screen could not be seen."""
    if features is None:
        return UNCERTAIN
    if features["brightness"] >= ON_BRIGHTNESS:
        return TV_ON
    change = features["change"]
    if change is None:
        return UNCERTAIN
    if change >= ON_CHANGE:
        return TV_ON
    if change < OFF_CHANGE and features["brightness"] < OFF_BRIGHTNESS:
        return TV_OFF
    return UNCERTAIN


def _luma(image):
    if image.ndim == 3:
        return (.114 * image[:, :, 0] + .587 * image[:, :, 1] + .299 * image[:, :, 2]).astype(np.float32)
    return image.astype(np.float32)


def _confident_points(joints, indices):
    return [(float(joints[index][0]), float(joints[index][1]))
            for index in indices if joints[index][2] >= JOINT_CONFIDENCE]


def _midpoint(points):
    return (sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points))


def face_readable(joints):
    """True when the nose or an eye is confident, so the viewing direction is read from the face itself."""
    return joints is not None and len(joints) >= VIEWING_JOINTS and bool(_confident_points(joints, (0, 1, 2)))


def estimate_viewing_direction(joints, person_box, tv_box):
    """Estimate whether a tracked person is facing toward, away from, or uncertainly aligned with the TV."""
    if joints is None or tv_box is None or len(joints) < VIEWING_JOINTS:
        return UNCERTAIN
    px1, py1, px2, py2 = person_box
    person_w = max(1.0, float(px2 - px1))
    tx1, ty1, tx2, ty2 = tv_box
    tv_cx, tv_cy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
    tv_w = max(1.0, float(tx2 - tx1))

    nose = _confident_points(joints, (0,))
    eyes = _confident_points(joints, (1, 2))
    ears = _confident_points(joints, (3, 4))
    shoulders = _confident_points(joints, (5, 6))
    head_pts = nose + eyes + ears
    if not head_pts:
        return UNCERTAIN
    hx, hy = _midpoint(head_pts)
    to_tv_x, to_tv_y = tv_cx - hx, tv_cy - hy

    front = nose or eyes
    if not front:
        # Back of head or occluded face: cannot tell viewing direction unless facing away is clear.
        return UNCERTAIN

    front_x, front_y = _midpoint(front)
    if len(ears) == 2:
        back_x, back_y = _midpoint(ears)
        front_threshold = max(3.0, .25 * abs(ears[0][0] - ears[1][0]))
    elif len(ears) == 1:
        back_x, back_y = ears[0]
        front_threshold = 0.0
    elif len(shoulders) == 2:
        back_x, back_y = _midpoint(shoulders)
        front_threshold = max(3.0, .20 * abs(shoulders[0][0] - shoulders[1][0]))
    else:
        back_x, back_y = None, None
        front_threshold = 0.0

    # Dead-on front view (symmetric face toward camera): toward only if TV is roughly aligned with camera/person.
    if back_x is not None and len(eyes) == 2 and front_threshold > 0 and abs(front_x - back_x) < front_threshold:
        if abs(to_tv_x) <= .6 * max(person_w, tv_w):
            return TOWARD
        return AWAY

    if back_x is None:
        return UNCERTAIN

    fx, fy = front_x - back_x, front_y - back_y
    fnorm = hypot(fx, fy)
    tv_dist = hypot(to_tv_x, to_tv_y)
    if fnorm < 2.0 or tv_dist < 1e-6:
        return UNCERTAIN

    cosine = (fx * to_tv_x + fy * to_tv_y) / (fnorm * tv_dist)
    if cosine >= MIN_FACE_COS:
        return TOWARD
    if cosine <= MAX_AWAY_COS:
        return AWAY
    return UNCERTAIN


def classify_watch_state(tv_state, orientation):
    """Combine TV power state and viewer orientation into watching, uncertain, or not watching."""
    if tv_state == TV_OFF or orientation == AWAY:
        return NOT_WATCHING
    if tv_state == TV_ON and orientation == TOWARD:
        return WATCHING
    return UNCERTAIN


class TvWatchIntervals(StateIntervals):
    """Turn each track's TV watch labels into watching and uncertain intervals."""

    def __init__(self):
        super().__init__(RECORDED_STATES, "state")


class TvWatchTracker:
    """Track smoothed TV watching and uncertain watch intervals for each visible person track."""

    def __init__(self, tv=None, tv_state=AUTO, hold_seconds=HOLD_SECONDS):
        self.tv = parse_tv(tv)
        self.configured_state = parse_tv_state(tv_state)
        self.hold_seconds = hold_seconds
        self.seen_tv_box = None
        self._candidate_box = None
        self._candidate_hits = 0
        self._candidate_at = None
        self._tv_missing_since = None
        self.samples = deque()  # (seconds, screen_sample) kept for the change comparison, oldest first
        self.pending = {}  # track_id -> (raw_state, since_seconds)
        self.stable = {}  # track_id -> smoothed state
        self.facing = {}  # track_id -> (viewing direction, seconds) of the last frame whose face could be read
        self._screen_on_at = None  # when the screen last read on, cleared by any other reading
        self.intervals = TvWatchIntervals()
        self.last_screen_state = None
        self.last_screen_features = None
        self.last_tv_box = None
        self.observed_states = Counter()

    def active_tv_box(self, width, height):
        """Return pixel [x1, y1, x2, y2] for the configured or confirmed TV box, or None."""
        if self.tv is not None:
            return tv_pixels(self.tv, width, height)
        return self.seen_tv_box

    def set_tv(self, tv, tv_state=None):
        """Update the configured TV box and optional state override without discarding past intervals."""
        self.tv = parse_tv(tv)
        if tv_state is not None:
            self.configured_state = parse_tv_state(tv_state)
        self.seen_tv_box = None
        self._candidate_box = None
        self._candidate_hits = 0
        self._candidate_at = None
        self._tv_missing_since = None
        self.last_tv_box = None
        self.samples.clear()
        self._forget_readings()

    def reset_coverage(self):
        """Clear transient frame state across a camera gap."""
        self._candidate_box = None
        self._candidate_hits = 0
        self._candidate_at = None
        self._tv_missing_since = None
        self.last_tv_box = None
        self.samples.clear()
        self._forget_readings()
        self.intervals.close()

    def _forget_readings(self):
        """Drop every smoothed and carried reading, so nothing is carried across a gap or a new TV box."""
        self.pending.clear()
        self.stable.clear()
        self.facing.clear()
        self._screen_on_at = None

    def _confirm_candidate(self, cand, now):
        if (self._candidate_box is not None and self._candidate_at is not None
                and now - self._candidate_at <= CONFIRM_TV_WINDOW
                and _iou(cand, self._candidate_box) >= CONFIRM_TV_IOU):
            self._candidate_hits += 1
        else:
            self._candidate_hits = 1
        self._candidate_box = cand
        self._candidate_at = now
        if self._candidate_hits >= CONFIRM_TV_HITS:
            self.seen_tv_box = cand

    def _locate_tv(self, detected_tv_boxes, people_boxes, width, height, now):
        """Return the TV box to read this frame and whether a stale or covered box makes its screen unreadable."""
        if self.tv is not None:
            return tv_pixels(self.tv, width, height), False
        if detected_tv_boxes:
            cand = max(detected_tv_boxes, key=_box_area)
            keep = self.seen_tv_box is None or _iou(cand, self.seen_tv_box) >= KEEP_TV_IOU
            self._confirm_candidate(cand, now)
            if keep:
                self._tv_missing_since = None
                return cand, False
            return self.seen_tv_box, True
        if self.seen_tv_box is None:
            return None, False
        if self._tv_missing_since is None:
            self._tv_missing_since = now
        limit = STALE_OCCLUDED_TV_SECONDS if is_tv_occluded(
            self.seen_tv_box, people_boxes, width, height
        ) else STALE_TV_SECONDS
        if now - self._tv_missing_since >= limit:
            self.seen_tv_box = None
            self._tv_missing_since = None
            return None, False
        return self.seen_tv_box, True

    def _screen_features(self, frame, tv_px, people_boxes, now):
        """Screen features for this frame, compared with the newest sample at least CHANGE_SECONDS old."""
        sample = screen_sample(frame, tv_px)
        if sample is None:
            self.samples.clear()
            return None
        while len(self.samples) > 1 and now - self.samples[1][0] >= CHANGE_SECONDS:
            self.samples.popleft()
        earlier = self.samples[0][1] if self.samples and now - self.samples[0][0] >= CHANGE_SECONDS else None
        height, width = frame.shape[:2]
        patch = _screen_patch_box(tv_px, width, height)
        clear = not any(_intersection_area(box, patch) > 0 for box in people_boxes
                        if not is_on_screen_person(box, tv_px))
        self.samples.append((now, sample))
        return screen_features(sample, earlier, clear)

    def observe(self, frame, people_joints, detected_tv_boxes, now):
        """Observe one frame and return {track_id: WATCHING | UNCERTAIN | NOT_WATCHING}."""
        height, width = frame.shape[:2]
        people_boxes = [box for _, box, _ in people_joints]
        tv_px, unreadable = self._locate_tv(detected_tv_boxes, people_boxes, width, height, now)
        features = None
        if tv_px is None:
            self.samples.clear()
        elif self.configured_state == AUTO and not unreadable and not is_tv_occluded(
                tv_px, people_boxes, width, height):
            features = self._screen_features(frame, tv_px, people_boxes, now)
        return self.update(features, tv_px, people_joints, now)

    def update(self, features, tv_px, people_joints, now):
        """Turn one frame's screen features and viewers into watch states: everything after the pixels.

        features is screen_features() output, or None when the screen could not be read. tv_px is the pixel TV
        box, or None when no TV is in view. Saved recordings replay through this method.
        """
        self.last_tv_box = tv_px
        self.last_screen_features = features
        if tv_px is None:
            self.last_screen_state = None
            self._forget_readings()
            self.intervals.observe({}, now)
            return {}

        screen_state = read_screen(features) if self.configured_state == AUTO else self.configured_state
        if self.configured_state == AUTO:
            if features is not None:
                self._screen_on_at = now if screen_state == TV_ON else None
            elif self._screen_on_at is not None and now - self._screen_on_at <= CARRY_SECONDS:
                # Hidden behind someone or missed by the detector for a moment: it was on when last seen.
                screen_state = TV_ON
        self.last_screen_state = screen_state
        self.observed_states[screen_state] += 1

        present = {track: (box, joints) for track, box, joints in people_joints
                   if track is not None and not is_on_screen_person(box, tv_px)}
        for track in list(self.pending):
            if track not in present:
                del self.pending[track]
                self.stable.pop(track, None)
                self.facing.pop(track, None)

        states = {}
        for track, (box, joints) in present.items():
            direction = estimate_viewing_direction(joints, box, tv_px)
            if direction != UNCERTAIN or face_readable(joints):
                self.facing[track] = (direction, now)
            else:
                # No face to read (turned from the camera, or the pose was missed): the head was last seen
                # facing this way. A face that is read but unclear replaces the carried direction instead.
                carried, at = self.facing.get(track, (UNCERTAIN, now))
                if now - at <= CARRY_SECONDS:
                    direction = carried
            raw = classify_watch_state(screen_state, direction)
            prev_raw, since = self.pending.get(track, (None, now))
            if raw != prev_raw:
                since = now
                self.pending[track] = (raw, since)
            prev_stable = self.stable.get(track)
            if raw == NOT_WATCHING and (screen_state == TV_OFF or prev_stable in (None, NOT_WATCHING)):
                smoothed = NOT_WATCHING
            elif now - since + 1e-9 >= self.hold_seconds:
                smoothed = raw
            elif prev_stable is not None:
                smoothed = prev_stable
            else:
                smoothed = UNCERTAIN
            self.stable[track] = smoothed
            states[track] = smoothed

        self.intervals.observe(states, now)
        return states

    def close(self, end=None):
        """Close any open watch intervals cleanly at the end of a recording or gap."""
        self.intervals.close(end)

    def report(self):
        """Summary of TV configuration, observed screen state counts, and closed intervals."""
        return {
            "box": self.tv,
            "configured_state": self.configured_state,
            "last_screen_state": self.last_screen_state,
            "screen_state_frames": dict(self.observed_states),
            "watch_time_by_track_id": self.intervals.report(),
        }
