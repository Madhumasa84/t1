"""Sleep and wake estimates for whoever is in a configured bed area, scored from 30-second epochs as actigraphy is.

Two layers decide each observation:
- Who is in the bed. A person box mostly inside the bed area puts that person in bed. An occupant who vanishes while
  in bed, as under a blanket, stays in bed, hidden, until someone is seen touching the bed without being in it:
  getting out. Darkness and two people in the bed are uncertain: nothing about one person's sleep can be read there.
- What the occupant is doing. Sitting or standing up is active. Otherwise the bed area's change over the last second,
  relative to the rest of the room's, reads still, active, or uncertain in between, for a hidden occupant too.
  Comparing with the room cancels camera exposure and lighting changes.

Each observation lasts until the next. Observed time adds up into fixed epochs, and score_sleep turns a sequence of
epochs into sleep episodes after the fact, so the same epochs always give the same episodes.
"""

from collections import Counter, deque
from datetime import datetime, timedelta, timezone
import math

import cv2
import numpy as np

if __package__:
    from .arrivals import box_pixels, parse_box
    from .posture import SITTING
else:
    from arrivals import box_pixels, parse_box
    from posture import SITTING

STANDING = "standing"
UPRIGHT = (SITTING, STANDING)

OUT, STILL, ACTIVE, UNCERTAIN, UNCOVERED = "out of bed", "still", "active", "uncertain", "uncovered"
EPOCH_KINDS = (OUT, STILL, ACTIVE, UNCERTAIN, UNCOVERED)

EPOCH_SECONDS = 30.0
# A person box with at least this share of its area inside the bed area is in bed.
BED_OVERLAP = .5
# Below this mean luma (0-255) the frame is too dark to read.
DARK_LUMA = 20.0
MOTION_SECONDS = 1.0
BED_GRID = (16, 9)
ROOM_GRID = (64, 36)
# Bed change divided by room change (plus one luma level of compression noise): below STILL_CHANGE the bed is still,
# at or above ACTIVE_CHANGE someone in it is moving, and in between the reading is uncertain.
STILL_CHANGE = 1.5
ACTIVE_CHANGE = 3.0
# An epoch observed for less than half its length is uncovered. One with this much active time is active.
ACTIVE_EPOCH_SECONDS = 5.0
# Sleep begins after this long still in bed, dated from when the stillness began.
SLEEP_ONSET_SECONDS = 600.0
# Movement shorter than this between stretches of sleep stays sleep.
BRIEF_WAKE_SECONDS = 300.0
# Sleep separated by no more than this belongs to one episode.
EPISODE_GAP_SECONDS = 1800.0
# An episode with at least this much sleep is a night's sleep; shorter ones are naps.
NIGHT_SLEEP_SECONDS = 3 * 3600.0


def parse_bed(value):
    """Validate a normalized [x1, y1, x2, y2] bed area in [0, 1], or accept None to clear."""
    return parse_box(value, "Bed")


def share_inside(box, area):
    """The share of box's area that lies inside area."""
    width = min(box[2], area[2]) - max(box[0], area[0])
    height = min(box[3], area[3]) - max(box[1], area[1])
    size = (box[2] - box[0]) * (box[3] - box[1])
    return width * height / size if width > 0 and height > 0 and size > 0 else 0.0


def motion_kind(change):
    """Read a bed change from BedTimeline._change: still, active, or uncertain in between or without a change."""
    if change is None:
        return UNCERTAIN
    return ACTIVE if change >= ACTIVE_CHANGE else STILL if change < STILL_CHANGE else UNCERTAIN


def epoch_kind(seconds, length=EPOCH_SECONDS):
    """One epoch's kind from its observed seconds by observation kind."""
    observed = sum(seconds.values())
    if observed < length / 2:
        return UNCOVERED
    if seconds[OUT] >= observed / 2:
        return OUT
    if seconds[ACTIVE] >= ACTIVE_EPOCH_SECONDS:
        return ACTIVE
    if seconds[STILL] >= seconds[UNCERTAIN] and seconds[STILL] >= seconds[OUT]:
        return STILL
    return UNCERTAIN


class BedTimeline:
    """Observe one bed area frame by frame and add each observation's time into epochs.

    Times are one clock: video timestamps for recordings, elapsed seconds for live input. Epochs are aligned to
    multiples of EPOCH_SECONDS on that clock. Use a new timeline per clock.
    """

    def __init__(self, bed=None):
        self.bed = parse_bed(bed)
        self.epochs = []  # closed epochs as (start, end, kind, sorted tracks), in time order
        self.open = {}  # epoch start -> [Counter of seconds by kind, set of tracks]
        self.samples = deque()  # (seconds, bed grid, room grid), oldest first
        self.last = None  # (seconds, kind, tracks) of the previous observation
        self.occupied = False  # someone was in the bed, seen or hidden, at the last readable observation
        self.last_kind = None

    def set_bed(self, bed):
        """Change or clear the bed area. Coverage of the old area ends at the last observation."""
        self.close()
        self.bed = parse_bed(bed)

    def observe(self, frame, boxes, postures, now):
        """Record person boxes [(track or None, xyxy)] and final postures {track: label} at time now.

        Returns this observation's kind, or None without a bed area.
        """
        if self.bed is None:
            self.last_kind = None
            return None
        self._account(now)
        height, width = frame.shape[:2]
        bed = box_pixels(self.bed, width, height)
        luma = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        tracks = []
        if float(luma.mean()) < DARK_LUMA:
            self.samples.clear()
            kind = UNCERTAIN
            tracks = self.last[2] if self.last is not None else []
        else:
            change = self._change(luma.astype(np.float32), bed, now)
            in_bed = [(track, box) for track, box in boxes if share_inside(box, bed) >= BED_OVERLAP]
            if in_bed:
                tracks = sorted(track for track, _ in in_bed if track is not None)
                upright = len(in_bed) == 1 and postures.get(in_bed[0][0]) in UPRIGHT
                kind = UNCERTAIN if len(in_bed) > 1 else ACTIVE if upright else motion_kind(change)
                self.occupied = True
            elif self.occupied and not any(share_inside(box, bed) > 0 for _, box in boxes):
                # Vanished in bed, as under a blanket: hidden, read from the bed's movement.
                tracks = self.last[2] if self.last is not None else []
                kind = motion_kind(change)
            else:
                self.occupied = False
                kind = OUT
        self.last = (now, kind, tracks)
        self.last_kind = kind
        return kind

    def _change(self, luma, bed, now):
        """Bed change over MOTION_SECONDS relative to the room outside the bed, or None without an earlier sample."""
        height, width = luma.shape
        x1, y1 = max(0, int(bed[0])), max(0, int(bed[1]))
        x2, y2 = min(width, max(x1 + 1, int(math.ceil(bed[2])))), min(height, max(y1 + 1, int(math.ceil(bed[3]))))
        bed_grid = cv2.resize(luma[y1:y2, x1:x2], BED_GRID, interpolation=cv2.INTER_AREA)
        room_grid = cv2.resize(luma, ROOM_GRID, interpolation=cv2.INTER_AREA)
        while len(self.samples) > 1 and now - self.samples[1][0] >= MOTION_SECONDS:
            self.samples.popleft()
        earlier = self.samples[0] if self.samples and now - self.samples[0][0] >= MOTION_SECONDS else None
        self.samples.append((now, bed_grid, room_grid))
        if earlier is None:
            return None
        bed_change = float(np.abs(bed_grid - earlier[1]).mean())
        cells = np.abs(room_grid - earlier[2])
        columns = (np.arange(ROOM_GRID[0]) + .5) * width / ROOM_GRID[0]
        rows = (np.arange(ROOM_GRID[1]) + .5) * height / ROOM_GRID[1]
        outside = ~(((rows >= bed[1]) & (rows < bed[3]))[:, None] & ((columns >= bed[0]) & (columns < bed[2]))[None, :])
        # The median ignores someone moving elsewhere in the room; a bed filling the view leaves the whole room.
        room_change = float(np.median(cells[outside] if outside.mean() >= .1 else cells))
        return bed_change / (room_change + 1.0)

    def _account(self, now):
        """Add the previous observation's time, up to now, to the epochs it covers, and close epochs before now."""
        if self.last is not None:
            start, kind, tracks = self.last
            while start < now:
                epoch = math.floor(start / EPOCH_SECONDS) * EPOCH_SECONDS
                end = min(now, epoch + EPOCH_SECONDS)
                seconds, seen = self.open.setdefault(epoch, [Counter(), set()])
                seconds[kind] += end - start
                seen.update(tracks)
                start = end
        for epoch in sorted(self.open):
            if epoch + EPOCH_SECONDS <= now:
                self._close_epoch(epoch, epoch + EPOCH_SECONDS)

    def _close_epoch(self, epoch, end):
        seconds, seen = self.open.pop(epoch)
        self.epochs.append((epoch, end, epoch_kind(seconds, end - epoch), sorted(seen)))

    def close(self, end=None):
        """End coverage at end, or at the last observation. Partly observed epochs close with what was seen."""
        if self.last is not None:
            close_at = self.last[0] if end is None else end
            self._account(close_at)
            for epoch in sorted(self.open):
                self._close_epoch(epoch, min(epoch + EPOCH_SECONDS, max(close_at, epoch)))
        self.open.clear()
        self.samples.clear()
        self.last = None
        self.occupied = False
        self.last_kind = None

    def report(self):
        """The bed area, epoch counts by kind, and the episodes score_sleep finds in the closed epochs."""
        return {"bed": self.bed, "epoch_seconds": EPOCH_SECONDS,
                "epochs_by_kind": dict(Counter(kind for _, _, kind, _ in self.epochs)),
                "episodes": score_sleep(self.epochs)}


def score_sleep(epochs, onset=SLEEP_ONSET_SECONDS, brief_wake=BRIEF_WAKE_SECONDS, episode_gap=EPISODE_GAP_SECONDS,
                night=NIGHT_SLEEP_SECONDS):
    """Find sleep episodes in [(start, end, kind, tracks)] epochs sorted by start. Time between epochs is uncovered.

    Every run of still epochs lasting onset seconds is sleep from its first epoch. Active runs shorter than
    brief_wake with sleep directly on both sides are sleep too. Sleep separated by at most episode_gap of anything
    else forms one episode, from its first sleep epoch's start to its last's end; one with night seconds of sleep is
    a night. The defaults are for people.
    Stillness can't tell quiet wakefulness from sleep, so the first minutes of a reported onset may be awake.
    """
    items = []
    for start, end, kind, tracks in epochs:
        if items and start > items[-1][1]:
            items.append([items[-1][1], start, UNCOVERED, [], False])
        items.append([start, end, kind, list(tracks), False])

    def runs(kind):
        index = 0
        while index < len(items):
            if items[index][2] != kind:
                index += 1
                continue
            first = index
            while index + 1 < len(items) and items[index + 1][2] == kind and items[index + 1][0] == items[index][1]:
                index += 1
            yield first, index
            index += 1

    for first, last in runs(STILL):
        if items[last][1] - items[first][0] >= onset - 1e-9:
            for item in items[first:last + 1]:
                item[4] = True
    for first, last in list(runs(ACTIVE)):
        if (first > 0 and last + 1 < len(items) and items[first - 1][4] and items[last + 1][4]
                and items[last][1] - items[first][0] < brief_wake):
            for item in items[first:last + 1]:
                item[4] = True

    sleep = [index for index, item in enumerate(items) if item[4]]
    groups = []
    for index in sleep:
        if groups and items[index][0] - items[groups[-1][-1]][1] <= episode_gap:
            groups[-1].append(index)
        else:
            groups.append([index])
    episodes = []
    for group in groups:
        totals = Counter()
        tracks = set()
        for start, end, kind, item_tracks, asleep in items[group[0]:group[-1] + 1]:
            totals["sleep" if asleep else kind] += end - start
            tracks.update(item_tracks)
        sleep_seconds = totals["sleep"]
        episodes.append({
            "onset_seconds": round(items[group[0]][0], 3),
            "wake_seconds": round(items[group[-1]][1], 3),
            "kind": "night" if sleep_seconds >= night else "nap",
            "sleep_seconds": round(sleep_seconds, 3),
            "awake_in_bed_seconds": round(totals[STILL] + totals[ACTIVE], 3),
            "out_of_bed_seconds": round(totals[OUT], 3),
            "uncertain_seconds": round(totals[UNCERTAIN], 3),
            "uncovered_seconds": round(totals[UNCOVERED], 3),
            "tracks": sorted(tracks),
        })
    return episodes


def _utc_seconds(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _utc_text(seconds):
    moment = datetime.fromtimestamp(seconds, timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


# Episodes are scored from epochs this far before the period shown, so one that began earlier is found whole.
EPISODE_LOOKBACK = timedelta(hours=18)


def household_episodes(household, since):
    """Episodes ending after since (an aware datetime) from the household's saved epochs, each with its profile."""
    rows = household.sleep_epochs(_utc_text((since - EPISODE_LOOKBACK).timestamp()))
    epochs = [(_utc_seconds(start), _utc_seconds(end), kind, tracks) for start, end, kind, tracks in rows]
    episodes = []
    for episode in score_sleep(epochs):
        if episode["wake_seconds"] <= since.timestamp():
            continue
        onset, wake = _utc_text(episode.pop("onset_seconds")), _utc_text(episode.pop("wake_seconds"))
        tracks = episode.pop("tracks")
        episodes.append({"onset_utc": onset, "wake_utc": wake, **episode,
                         "profile": household.tracks_profile(tracks, onset, wake)})
    return episodes[::-1]
