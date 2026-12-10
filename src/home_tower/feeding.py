"""Pet feeding visits at a configured bowl area.

A pet is at the bowl while at least BOWL_SHARE of the bowl area lies inside its box and its box isn't travelling: a
pet walking past the bowl crosses it, but its box keeps moving across the frame. A pet eating moves its head and
body in place, which is not travelling. A visit starts the first time a pet track is at the
bowl and ends when it has been away for more than RETURN_SECONDS, so looking up from the bowl or stepping back
briefly stays one visit. A visit with less than MIN_VISIT_SECONDS at the bowl is dropped as passing by. A person at
the bowl, refilling it, is not a pet and makes no visit. A water bowl looks the same as a food bowl, so drinking at
the configured bowl counts as a visit.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone

if __package__:
    from .arrivals import box_pixels, parse_box
    from .sleep import share_inside
else:
    from arrivals import box_pixels, parse_box
    from sleep import share_inside

BOWL_SHARE = .5
BOWL_SIDEWAYS = .5
BOWL_REACH = .02
RETURN_SECONDS = 60.0
MIN_VISIT_SECONDS = 5.0
HABIT_DAYS = 7


def parse_bowl(value):
    """Validate a normalized [x1, y1, x2, y2] bowl area in [0, 1], or accept None to clear."""
    return parse_box(value, "Bowl")


def at_bowl(box, bowl):
    """True when the pet is at the bowl: either at least BOWL_SHARE of the bowl sits inside its box (overhead views)
    or its box reaches down from above into the bowl while overlapping at least BOWL_SIDEWAYS of the narrower width."""
    if share_inside(bowl, box) >= BOWL_SHARE:
        return True
    bx1, by1, bx2, by2 = bowl
    px1, py1, px2, py2 = box
    x_overlap = min(px2, bx2) - max(px1, bx1)
    min_width = min(px2 - px1, bx2 - bx1)
    bowl_height = by2 - by1
    if x_overlap <= 0 or min_width <= 0 or bowl_height <= 0:
        return False
    return (py1 <= by1 and py2 >= by1 + BOWL_REACH * bowl_height
            and x_overlap >= BOWL_SIDEWAYS * min_width)


class BowlVisits:
    """Turn each pet track's time at the bowl area into feeding visits."""

    def __init__(self, bowl):
        self.bowl = bowl
        self.visits = []  # (track, species, start, end, at_bowl_seconds), in the order they ended
        self.open = {}  # track -> [species, start, end of last time at the bowl, at-bowl seconds]
        self.at_bowl = {}  # track -> since when it is at the bowl now
        self.last = None

    def set_bowl(self, bowl):
        """A new bowl area ends every visit at the last observation."""
        self.close()
        self.bowl = bowl

    def observe(self, frame_size, pets, travelling, now):
        """Record pets [(track, xyxy, species)] and the tracks whose boxes are travelling across the frame at time now.

        Returns the tracks at the bowl now, or None without a bowl area.
        """
        self._account(now)
        if self.bowl is None:
            self.last = now
            return None
        bowl = box_pixels(self.bowl, *frame_size)
        here = {track: species for track, box, species in pets
                if at_bowl(box, bowl) and track not in travelling}
        for track in list(self.at_bowl):
            if track not in here:
                del self.at_bowl[track]
        for track, species in here.items():
            self.at_bowl.setdefault(track, now)
            visit = self.open.setdefault(track, [species, now, now, 0.0])
            visit[2] = now
        for track, (_, _, until, _) in list(self.open.items()):
            if track not in here and now - until > RETURN_SECONDS:
                self._end(track)
        self.last = now
        return set(here)

    def _account(self, now):
        """The tracks at the bowl at the last observation stay there until now."""
        if self.last is None:
            return
        for track in self.at_bowl:
            self.open[track][2] = now
            self.open[track][3] += now - self.last

    def close(self, end=None):
        """End coverage: every visit ends, at end if given for tracks still at the bowl, else at the last observation."""
        if end is not None:
            self._account(end)
        self.at_bowl.clear()
        for track in list(self.open):
            self._end(track)

    def _end(self, track):
        species, start, end, seconds = self.open.pop(track)
        if seconds >= MIN_VISIT_SECONDS:
            self.visits.append((track, species, start, end, seconds))

    def report(self):
        return {"bowl": self.bowl,
                "visits": [{"track_id": track, "species": species, "start_seconds": round(start, 3),
                            "end_seconds": round(end, 3), "at_bowl_seconds": round(seconds, 3)}
                           for track, species, start, end, seconds in sorted(self.visits, key=lambda row: row[2])]}


def household_feeding(household, since, now):
    """Visits since the datetime since, newest first, each with the pet whose segment holds it; and for each pet (or
    None for visits no pet holds) over the last HABIT_DAYS: its visits, visits a day, and the hours of day (UTC) when
    it started a visit most often, once an hour has more than one visit."""
    habit_since = now - timedelta(days=HABIT_DAYS)
    visits = household.feeding_visits(_utc(min(since, habit_since)))
    shown = [visit for visit in visits if visit["started_at_utc"] >= _utc(since)]
    habits = []
    for pet in sorted({visit["pet"] for visit in visits}, key=lambda pet: (pet is None, pet or 0)):
        mine = [visit for visit in visits if visit["pet"] == pet and visit["started_at_utc"] >= _utc(habit_since)]
        hours = Counter(datetime.fromisoformat(visit["started_at_utc"].replace("Z", "+00:00")).hour for visit in mine)
        top = max(hours.values(), default=0)
        habits.append({"pet": pet, "visits": len(mine), "per_day": round(len(mine) / HABIT_DAYS, 2),
                       "usual_hours_utc": sorted(hour for hour, count in hours.items() if count == top > 1)})
    return shown, habits


def _utc(moment):
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
