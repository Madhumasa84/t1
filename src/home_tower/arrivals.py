"""Doorway arrival detection from tracked person boxes in a fixed camera view."""

import math

import cv2

if __package__:
    from .household import FLICKER_SECONDS, NEIGHBOUR_OVERLAP, overlap
else:
    from household import FLICKER_SECONDS, NEIGHBOUR_OVERLAP, overlap

DOORWAY_OVERLAP = .25
ARRIVAL_CONFIRM_SECONDS = .5
OCCLUSION_WINDOW_SECONDS = 1.0


def parse_doorway(value):
    """Validate normalized [x1, y1, x2, y2] doorway coordinates in [0, 1], or accept None to clear."""
    if value is None:
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        if len(parts) != 4:
            raise ValueError("Doorway must be four comma-separated numbers: x1,y1,x2,y2")
        try:
            value = [float(part) for part in parts]
        except ValueError as error:
            raise ValueError("Doorway coordinates must be numbers") from error
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("Doorway must be [x1, y1, x2, y2]")
    coords = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError("Doorway coordinates must be finite numbers")
        coords.append(float(item))
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Doorway coordinates must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    if x2 - x1 < .01 or y2 - y1 < .01:
        raise ValueError("Doorway is too small")
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def doorway_pixels(doorway, width, height):
    """Scale a normalized doorway [x1, y1, x2, y2] to pixel coordinates."""
    if doorway is None:
        return None
    x1, y1, x2, y2 = doorway
    return [x1 * width, y1 * height, x2 * width, y2 * height]


class DoorwayArrivals:
    """Detect people entering through a configured doorway while ignoring passers-by and occlusions.

    Every track gets an origin on its first appearance:
    - 'doorway' when it first appears inside the doorway without overlapping an existing or recently
      vanished 'room' track (so a fresh track ID from an occlusion near the doorway stays 'room');
    - 'room' when it first appears outside the doorway, is already present on the first frame, or
      splits/recovers from a 'room' track.
    Tracks with origin 'doorway' confirm as arrivals once observed for ARRIVAL_CONFIRM_SECONDS.
    """

    def __init__(self, doorway=None):
        self.doorway = parse_doorway(doorway)
        self.origin = {}  # track_id -> 'doorway' | 'room'
        self.pending = {}  # track_id -> (first_seen_seconds, last_seen_seconds)
        self.confirmed = set()
        self.arrivals = []  # list of (track_id, arrived_seconds)
        self.previous = {}  # track_id -> box
        self.recently_lost = {}  # track_id -> (vanished_seconds, box, origin)
        self.last = None

    def set_doorway(self, doorway):
        """Update or clear the normalized doorway box without resetting confirmed arrivals."""
        self.doorway = parse_doorway(doorway)
        self.reset_coverage()

    def reset_coverage(self):
        """Clear transient frame state across a camera gap so pre-existing people count as already present."""
        self.pending.clear()
        self.previous.clear()
        self.recently_lost.clear()
        self.last = None

    def observe(self, boxes, now, frame_size):
        """Record tracked person boxes [(track_id or None, xyxy), ...] at time now.

        Returns newly confirmed [(track_id, arrived_seconds), ...] at this observation.
        """
        if self.doorway is None:
            self.reset_coverage()
            return []
        width, height = frame_size
        door_px = doorway_pixels(self.doorway, width, height)
        present = {track: box for track, box in boxes if track is not None}

        for lost_id, (vanished_at, _, _) in list(self.recently_lost.items()):
            if now - vanished_at > OCCLUSION_WINDOW_SECONDS or lost_id in present:
                del self.recently_lost[lost_id]
        for prev_id, prev_box in self.previous.items():
            if prev_id not in present and prev_id in self.origin:
                self.recently_lost[prev_id] = (now, prev_box, self.origin[prev_id])

        if self.last is None:
            for track in present:
                if track not in self.origin:
                    self.origin[track] = "room"
            self.previous = present
            self.last = now
            return []

        for track, box in present.items():
            if track in self.origin:
                if track in self.confirmed and overlap(box, door_px) < DOORWAY_OVERLAP:
                    self.origin[track] = "room"
                continue
            in_door = overlap(box, door_px) >= DOORWAY_OVERLAP
            near_room = any(
                overlap(box, other_box) >= NEIGHBOUR_OVERLAP and self.origin.get(other) == "room"
                for other, other_box in present.items() if other != track
            ) or any(
                overlap(box, lost_box) >= NEIGHBOUR_OVERLAP and lost_origin == "room"
                for _, lost_box, lost_origin in self.recently_lost.values()
            )
            if in_door and not near_room:
                self.origin[track] = "doorway"
                self.pending[track] = (now, now)
            else:
                self.origin[track] = "room"

        new_arrivals = []
        for track, (since, last_seen) in list(self.pending.items()):
            if track not in present:
                if now - last_seen > FLICKER_SECONDS:
                    del self.pending[track]
                continue
            self.pending[track] = (since, now)
            if now - since + 1e-9 >= ARRIVAL_CONFIRM_SECONDS:
                del self.pending[track]
                if track not in self.confirmed:
                    self.confirmed.add(track)
                    event = (track, since)
                    self.arrivals.append(event)
                    new_arrivals.append(event)

        self.previous = present
        self.last = now
        return sorted(new_arrivals, key=lambda item: (item[1], item[0]))

    def report(self):
        """All confirmed arrivals in arrival order, rounded to milliseconds."""
        return [{"track_id": track, "arrived_seconds": round(arrived, 3)}
                for track, arrived in sorted(self.arrivals, key=lambda item: (item[1], item[0]))]


def draw_doorway(image, doorway):
    """Draw the configured doorway rectangle and label onto an annotated BGR frame."""
    if doorway is None:
        return
    height, width = image.shape[:2]
    x1, y1, x2, y2 = doorway_pixels(doorway, width, height)
    p1 = (max(0, min(width - 1, round(x1))), max(0, min(height - 1, round(y1))))
    p2 = (max(0, min(width - 1, round(x2))), max(0, min(height - 1, round(y2))))
    cv2.rectangle(image, p1, p2, (255, 200, 0), 2)
    label_y = max(18, p1[1] - 6) if p1[1] >= 20 else min(height - 8, p1[1] + 18)
    cv2.putText(image, "Doorway", (p1[0] + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, "Doorway", (p1[0] + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 200, 0), 1, cv2.LINE_AA)
