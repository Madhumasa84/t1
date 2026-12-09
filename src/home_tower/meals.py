"""Meal routines for tracked people at a configured table area, scored from 30-second epochs per person.

Two layers decide each observation of each tracked person:
- Who is at the table. A person box with at least TABLE_OVERLAP of its area inside the table area, widened by
  TABLE_MARGIN of the table's size on every side, puts that person at the table, unless they stand or lie down.
- Whether they eat. A hand-to-mouth gesture is a wrist coming within NEAR shoulder widths of the nose after being at
  least FAR away, and counts once. The hands are readable while the nose, both shoulders and a wrist are visible.

Per person, time at the table, readable time and gestures add up into fixed epochs. score_meals groups one person's
epochs into sittings after the fact and calls each a meal, a possible meal for the household to confirm, or neither,
as sitting at the table without eating. Gestures can't tell eating from drinking or touching the face, so a sitting
with few gestures is a possible meal rather than a meal.
"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import floor, hypot

if __package__:
    from .arrivals import box_pixels, parse_box
    from .posture import JOINT_CONFIDENCE
    from .sleep import share_inside
else:
    from arrivals import box_pixels, parse_box
    from posture import JOINT_CONFIDENCE
    from sleep import share_inside

MEAL, POSSIBLE = "meal", "possible meal"
EPOCH_SECONDS = 30.0
TABLE_MARGIN = .25
TABLE_OVERLAP = .3
AWAY_POSTURES = ("standing", "lying down")
NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_WRIST, RIGHT_WRIST = 0, 5, 6, 9, 10
# Wrist-to-nose distance in shoulder widths: a gesture starts at NEAR, and the next needs the hand back to FAR first.
NEAR = .5
FAR = 1.0
# A person away from the table this long ends the sitting. Across lost coverage, a sitting continues if the same
# person is back at the table within GAP_SECONDS.
LEAVE_SECONDS = 120.0
GAP_SECONDS = 1200.0
# A sitting shorter than this is never a meal: passing by, or a moment at the table.
MIN_SITTING_SECONDS = 180.0
# A meal needs MEAL_GESTURES gestures at MEAL_RATE per readable minute; POSSIBLE_GESTURES make a possible meal.
MEAL_GESTURES = 10
MEAL_RATE = 1.0
POSSIBLE_GESTURES = 3


def parse_table(value):
    """Validate a normalized [x1, y1, x2, y2] table area in [0, 1], or accept None to clear."""
    return parse_box(value, "Table")


def mouth_distance(joints):
    """The nearer visible wrist's distance from the nose in shoulder widths, or None when not readable."""
    if joints is None:
        return None
    seen = [None if confidence < JOINT_CONFIDENCE else (x, y) for x, y, confidence in joints]
    nose, left, right = seen[NOSE], seen[LEFT_SHOULDER], seen[RIGHT_SHOULDER]
    wrists = [seen[index] for index in (LEFT_WRIST, RIGHT_WRIST) if seen[index] is not None]
    if nose is None or left is None or right is None or not wrists:
        return None
    shoulders = hypot(left[0] - right[0], left[1] - right[1])
    if shoulders <= 0:
        return None
    return min(hypot(x - nose[0], y - nose[1]) for x, y in wrists) / shoulders


class TableTimeline:
    """Epochs of each tracked person's time at the table area, readable time and hand-to-mouth gestures."""

    def __init__(self, table=None):
        self.table = parse_table(table)
        self.epochs = []  # closed (start, end, track, at_table_seconds, readable_seconds, gestures, coverage_ended)
        self.open = {}  # (epoch start, track) -> [at_table_seconds, readable_seconds, gestures]
        self.near = {}  # track -> whether the hand was last near the mouth
        self.last = None  # (seconds, {track: (at_table, readable)}) of the previous observation
        self.counts = defaultdict(int)  # track -> gestures since coverage began
        self.last_at_table = {}  # track -> gestures since coverage began, for tracks at the table just now

    def set_table(self, table):
        """Change or clear the table area. Coverage of the old area ends at the last observation."""
        self.close()
        self.table = parse_table(table)

    def observe(self, frame_size, people_joints, postures, now):
        """Record people [(track or None, xyxy, 17x3 joints or None)] and final postures {track: label} at time now.

        Returns {track: gestures so far in this coverage} for tracks at the table, or None without a table area.
        """
        if self.table is None:
            self.last_at_table = {}
            return None
        self._account(now)
        table = box_pixels(self.table, *frame_size)
        width, height = table[2] - table[0], table[3] - table[1]
        around = (table[0] - TABLE_MARGIN * width, table[1] - TABLE_MARGIN * height,
                  table[2] + TABLE_MARGIN * width, table[3] + TABLE_MARGIN * height)
        state = {}
        for track, box, joints in people_joints:
            if track is None:
                continue
            at_table = share_inside(box, around) >= TABLE_OVERLAP and postures.get(track) not in AWAY_POSTURES
            distance = mouth_distance(joints) if at_table else None
            if distance is not None:
                if distance <= NEAR and self.near.get(track) is False:
                    self._epoch(now, track)[2] += 1
                    self.counts[track] += 1
                if distance <= NEAR or distance >= FAR:
                    self.near[track] = distance <= NEAR
            state[track] = (at_table, distance is not None)
        self.last = (now, state)
        self.last_at_table = {track: self.counts[track] for track, (at_table, _) in state.items() if at_table}
        return self.last_at_table

    def _epoch(self, now, track):
        start = floor(now / EPOCH_SECONDS) * EPOCH_SECONDS
        return self.open.setdefault((start, track), [0.0, 0.0, 0])

    def _account(self, now):
        """Add the previous observation's time, up to now, to the epochs it covers, and close epochs before now."""
        if self.last is not None:
            start, state = self.last
            while start < now:
                end = min(now, floor(start / EPOCH_SECONDS) * EPOCH_SECONDS + EPOCH_SECONDS)
                for track, (at_table, readable) in state.items():
                    if at_table:
                        values = self._epoch(start, track)
                        values[0] += end - start
                        values[1] += (end - start) * readable
                start = end
        for (epoch, track) in sorted(self.open):
            if epoch + EPOCH_SECONDS <= now:
                self._close_epoch(epoch, track, epoch + EPOCH_SECONDS, False)

    def _close_epoch(self, epoch, track, end, coverage_ended):
        at_table, readable, gestures = self.open.pop((epoch, track))
        if at_table > 0:
            self.epochs.append((epoch, end, track, round(at_table, 3), round(readable, 3), gestures, coverage_ended))

    def close(self, end=None):
        """End coverage at end, or at the last observation. Partly observed epochs close with what was seen."""
        if self.last is not None:
            close_at = self.last[0] if end is None else end
            self._account(close_at)
            for epoch, track in sorted(self.open):
                self._close_epoch(epoch, track, min(epoch + EPOCH_SECONDS, max(close_at, epoch)), True)
        self.open.clear()
        self.near.clear()
        self.counts.clear()
        self.last = None
        self.last_at_table = {}

    def report(self):
        """The table area and the sittings score_meals finds in the closed epochs, keyed by track."""
        return {"table": self.table, "epoch_seconds": EPOCH_SECONDS,
                "sittings": score_meals([(start, end, track, track, at, readable, gestures, ended)
                                         for start, end, track, at, readable, gestures, ended in self.epochs])}


def meal_kind(gestures, readable_seconds):
    """A sitting's kind from its gestures and readable seconds: meal, possible meal, or None."""
    minutes = readable_seconds / 60
    if gestures >= MEAL_GESTURES and minutes > 0 and gestures / minutes >= MEAL_RATE:
        return MEAL
    return POSSIBLE if gestures >= POSSIBLE_GESTURES else None


def score_meals(epochs):
    """Group [(start, end, person, track, at_table, readable, gestures, coverage_ended)] epochs into sittings.

    A person's epochs form one sitting while each starts within LEAVE_SECONDS of the previous one's end, or within
    GAP_SECONDS when coverage ended after the previous one. Sittings shorter than MIN_SITTING_SECONDS at the table are
    left out. Returns sittings in time order, each with its kind (meal, possible meal, or None).
    """
    by_person = defaultdict(list)
    for epoch in sorted(epochs, key=lambda item: (item[0], str(item[3]))):
        by_person[epoch[2]].append(epoch)
    sittings = []
    for person, rows in by_person.items():
        groups = []
        for row in rows:
            previous = groups[-1][-1] if groups else None
            if previous is not None and row[0] - previous[1] <= (GAP_SECONDS if previous[7] else LEAVE_SECONDS):
                groups[-1].append(row)
            else:
                groups.append([row])
        for group in groups:
            at_table = sum(row[4] for row in group)
            if at_table < MIN_SITTING_SECONDS - 1e-9:
                continue
            readable = sum(row[5] for row in group)
            gestures = sum(row[6] for row in group)
            uncovered = sum(max(0.0, after[0] - before[1]) for before, after in zip(group, group[1:]) if before[7])
            tracks = []
            for row in group:
                if row[3] not in tracks:
                    tracks.append(row[3])
            sittings.append({
                "start_seconds": round(group[0][0], 3), "end_seconds": round(group[-1][1], 3),
                "person": person, "first_track": group[0][3], "tracks": tracks,
                "kind": meal_kind(gestures, readable), "gestures": gestures,
                "at_table_seconds": round(at_table, 3), "readable_seconds": round(readable, 3),
                "uncovered_seconds": round(uncovered, 3),
            })
    return sorted(sittings, key=lambda sitting: (sitting["start_seconds"], str(sitting["person"])))


def _utc_seconds(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _utc_text(seconds):
    moment = datetime.fromtimestamp(seconds, timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


# Meal frequency is counted over this many days.
FREQUENCY_DAYS = 7


def household_meals(household, since, now, include_rejected=False):
    """Meals and possible meals ending after since, newest first, and each person's meals per day.

    A track assigned to one profile is that profile, so a meal split by a camera restart joins up again; an
    unassigned track is its own person. The household's confirmations turn a possible meal into a meal, or remove it;
    include_rejected keeps the removed ones in the list, never in the counts.
    """
    start = min(since, now - timedelta(days=FREQUENCY_DAYS)) - timedelta(seconds=GAP_SECONDS)
    rows = household.meal_epochs(_utc_text(start.timestamp()))
    spans = {}
    for row in rows:
        first, last = spans.get(row[2], (row[0], row[1]))
        spans[row[2]] = (min(first, row[0]), max(last, row[1]))
    people = {track: household.tracks_profile([track], *span) for track, span in spans.items()}
    epochs = [(_utc_seconds(started), _utc_seconds(ended), ("profile", people[track]) if people[track] else track,
               track, at, readable, gestures, ended_coverage)
              for started, ended, track, at, readable, gestures, ended_coverage in rows]
    confirmations = household.meal_confirmations()
    meals, counts = [], defaultdict(int)
    for sitting in score_meals(epochs):
        if sitting["kind"] is None:
            continue
        run, track = sitting["first_track"]
        started, ended = _utc_text(sitting["start_seconds"]), _utc_text(sitting["end_seconds"])
        meal_id = f"{run}:{track}:{started}"
        confirmed = confirmations.get(meal_id)
        if confirmed is False and not include_rejected:
            continue
        kind = MEAL if confirmed else sitting["kind"]
        person = sitting["person"]
        profile = person[1] if person[0] == "profile" else None
        if kind == MEAL and confirmed is not False and sitting["end_seconds"] > (now - timedelta(days=FREQUENCY_DAYS)).timestamp():
            counts[profile] += 1
        if sitting["end_seconds"] > since.timestamp():
            meals.append({"id": meal_id, "start_utc": started, "end_utc": ended, "kind": kind,
                          "confirmed": confirmed, "profile": profile, "gestures": sitting["gestures"],
                          "at_table_seconds": sitting["at_table_seconds"],
                          "readable_seconds": sitting["readable_seconds"],
                          "uncovered_seconds": sitting["uncovered_seconds"]})
    frequency = [{"profile": profile, "meals": count, "per_day": round(count / FREQUENCY_DAYS, 2)}
                 for profile, count in sorted(counts.items(), key=lambda item: (item[0] is None, item[0] or 0))]
    return meals[::-1], frequency
