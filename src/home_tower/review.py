"""Review items for sustained activity that no enabled feature explains.

Each observation compares the frame with one MOTION_SECONDS earlier on a ROOM_GRID of mean luma cells. The room's
median cell change is taken off every cell, so an exposure shift or a dimmer light cancels. A cell is moving when what
is left is at least CELL_CHANGE luma levels. Moving cells inside a person box, a pet box or the TV screen, each widened
by BOX_MARGIN, are explained, in the frame now and in the earlier frame it is compared with: something that moved
changes both where it is and where it was. People explain their own movement whether or not anyone has said who they
are. The
observation reads:
- unreadable when the frame is dark; when the whole picture shifted by CAMERA_SHIFT or more, measured by phase
  correlation on a SHIFT_SIZE copy, which is the camera itself moving; or when more than GLOBAL_SHARE of all cells
  move at once, as when a light is switched on or off. Against a blank wall a moving object is all there is to
  correlate, so it reads as the camera moving and is missed rather than flagged;
- unexplained when at least MIN_SHARE of the cells move with nothing to explain them;
- quiet otherwise.
Unexplained readings that keep coming, no more than GAP_SECONDS apart, open an incident once they have lasted
SUSTAIN_SECONDS, dated from the first. The incident stays open until QUIET_SECONDS pass without one, and becomes one
review item with the room, its times, the reason, and the area that moved. A brief flicker never opens one.
"""

from collections import deque
from math import hypot

import cv2
import numpy as np

if __package__:
    from .sleep import DARK_LUMA, MOTION_SECONDS, ROOM_GRID
else:
    from sleep import DARK_LUMA, MOTION_SECONDS, ROOM_GRID

QUIET, UNEXPLAINED, UNREADABLE = "quiet", "unexplained", "unreadable"
REASON = "movement that no person, pet or TV explains"
CELL_CHANGE = 12.0
GLOBAL_SHARE = .4
SHIFT_SIZE = (160, 90)
CAMERA_SHIFT = .5  # pixels at SHIFT_SIZE over MOTION_SECONDS: 2 pixels a second at 640 wide
MIN_SHARE = .01
BOX_MARGIN = .1
GAP_SECONDS = 2.0
SUSTAIN_SECONDS = 10.0
QUIET_SECONDS = 30.0
MAX_ROOM_LENGTH = 40


def room_name(value):
    """Collapse whitespace in a room name of 1 to MAX_ROOM_LENGTH printable characters."""
    if not isinstance(value, str):
        raise ValueError("Room must be text")
    name = " ".join(value.split())
    if not 0 < len(name) <= MAX_ROOM_LENGTH or not name.isprintable():
        raise ValueError(f"Room must be 1-{MAX_ROOM_LENGTH} printable characters")
    return name


def explaining_boxes(result, tv_box=None):
    """Every person, cat and dog box in a detection result, at any kept confidence, and the TV screen box if any:
    whatever could explain movement. A weak detection still explains movement, so it is never flagged."""
    labels = [index for index, label in result.names.items() if label in ("person", "cat", "dog", "tv")]
    boxes = [box for box, cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()) if int(cls) in labels]
    return boxes + ([list(tv_box)] if tv_box is not None else [])


class UnexplainedActivity:
    """Turn sustained unexplained movement into review items, one per incident."""

    def __init__(self):
        self.samples = deque()  # (seconds, luma grid, SHIFT_SIZE luma, explaining boxes)
        self.window = cv2.createHanningWindow(SHIFT_SIZE, cv2.CV_32F)
        self.items = []  # (start, end, peak share, [x1, y1, x2, y2] normalized area), in the order they ended
        self.run_start = None  # first unexplained reading of the current run
        self.run_area = None  # normalized area that moved during the current run
        self.last_unexplained = None
        self.open = None  # [start, end, peak, area] of the open incident
        self.last_reading = None
        self.last_cells = None  # boolean grid of the last unexplained cells, for the overlay

    def observe(self, frame, explained, now):
        """Read the frame at time now, with explaining boxes [xyxy] of people, pets and the TV. Returns the reading."""
        height, width = frame.shape[:2]
        luma = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        self.last_cells = None
        if float(luma.mean()) < DARK_LUMA:
            self.samples.clear()
            return self._read(UNREADABLE, now)
        grid = cv2.resize(luma.astype(np.float32), ROOM_GRID, interpolation=cv2.INTER_AREA)
        small = cv2.resize(luma.astype(np.float32), SHIFT_SIZE, interpolation=cv2.INTER_AREA)
        while len(self.samples) > 1 and now - self.samples[1][0] >= MOTION_SECONDS:
            self.samples.popleft()
        earlier = self.samples[0] if self.samples and now - self.samples[0][0] >= MOTION_SECONDS else None
        self.samples.append((now, grid, small, list(explained)))
        if earlier is None:
            return self._read(QUIET, now)
        (dx, dy), _ = cv2.phaseCorrelate(earlier[2], small, self.window)
        if hypot(dx, dy) >= CAMERA_SHIFT:
            return self._read(UNREADABLE, now)
        cells = np.abs(grid - earlier[1])
        moving = cells - float(np.median(cells)) >= CELL_CHANGE
        if moving.mean() > GLOBAL_SHARE:
            return self._read(UNREADABLE, now)
        columns = (np.arange(ROOM_GRID[0]) + .5) * width / ROOM_GRID[0]
        rows = (np.arange(ROOM_GRID[1]) + .5) * height / ROOM_GRID[1]
        for x1, y1, x2, y2 in list(explained) + earlier[3]:
            dx, dy = (x2 - x1) * BOX_MARGIN, (y2 - y1) * BOX_MARGIN
            moving &= ~(((rows >= y1 - dy) & (rows < y2 + dy))[:, None] & ((columns >= x1 - dx) & (columns < x2 + dx))[None, :])
        share = float(moving.mean())
        if share < MIN_SHARE:
            return self._read(QUIET, now)
        self.last_cells = moving
        ys, xs = np.nonzero(moving)
        area = [xs.min() / ROOM_GRID[0], ys.min() / ROOM_GRID[1], (xs.max() + 1) / ROOM_GRID[0],
                (ys.max() + 1) / ROOM_GRID[1]]
        return self._read(UNEXPLAINED, now, share, area)

    def _read(self, reading, now, share=0.0, area=None):
        if reading == UNEXPLAINED:
            if self.last_unexplained is None or now - self.last_unexplained > GAP_SECONDS:
                self.run_start, self.run_area, self.run_peak = now, area, share
            old = self.run_area
            self.run_area = [min(old[0], area[0]), min(old[1], area[1]), max(old[2], area[2]), max(old[3], area[3])]
            self.run_peak = max(self.run_peak, share)
            self.last_unexplained = now
            if self.open is None and now - self.run_start >= SUSTAIN_SECONDS:
                self.open = [self.run_start, now, self.run_peak, self.run_area]
            elif self.open is not None:
                self.open[1] = now
                self.open[2] = max(self.open[2], self.run_peak)
                old = self.open[3]
                self.open[3] = [min(old[0], self.run_area[0]), min(old[1], self.run_area[1]),
                                max(old[2], self.run_area[2]), max(old[3], self.run_area[3])]
        elif self.open is not None and now - self.last_unexplained > QUIET_SECONDS:
            self._end()
        self.last_reading = reading
        return reading

    def _end(self):
        start, end, peak, area = self.open
        self.items.append((start, end, peak, [round(value, 3) for value in area]))
        self.open = None

    def close(self, end=None):
        """End coverage: an open incident ends at its last unexplained reading, and the run starts over."""
        if self.open is not None:
            self._end()
        self.samples.clear()
        self.run_start = self.last_unexplained = self.run_area = None

    def report(self):
        return {"reason": REASON, "items": [{"start_seconds": round(start, 3), "end_seconds": round(end, 3),
                                             "peak_share": round(peak, 3), "area": area}
                                            for start, end, peak, area in self.items]}
