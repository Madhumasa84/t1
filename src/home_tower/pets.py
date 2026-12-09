"""Pet activity for cats and dogs, tracked apart from people so that human occupancy never depends on a pet.

Each pet detection is tracked by its own ByteTrack instance, and its own TrackSegments split each pet track wherever
two pets crowd each other, as for people: an activity interval belongs to one pet only within a segment.

Each observation reads each tracked pet as:
- carried, while CARRIED_SHARE of its box lies inside a person box: held or on a lap, so its movement is the person's;
- moving, when its box centre moved at least MOVING_SHARE of its box diagonal over the last MOTION_SECONDS;
- resting, when it moved less than RESTING_SHARE;
- otherwise as before, so a pet doesn't flicker between the two around one threshold.
A pet that leaves the view ends its intervals there: time out of view counts as nothing.
"""

from collections import deque
from math import hypot

if __package__:
    from .household import TrackSegments
    from .posture import StateIntervals
    from .sleep import share_inside
else:
    from household import TrackSegments
    from posture import StateIntervals
    from sleep import share_inside

SPECIES = ("cat", "dog")
MOVING, RESTING, CARRIED = "moving", "resting", "carried"
ACTIVITIES = (MOVING, RESTING, CARRIED)
CARRIED_SHARE = .6
MOTION_SECONDS = 1.0
MOVING_SHARE = .15
RESTING_SHARE = .05


def pet_detections(result, low_confidence):
    """The cat and dog rows of a detection result at or above low_confidence, and each row's species."""
    pet_ids = [index for index, label in result.names.items() if label in SPECIES]
    if not pet_ids or result.boxes is None:
        return result[:0], []
    keep = [index for index, (cls, conf) in enumerate(zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()))
            if int(cls) in pet_ids and conf >= low_confidence]
    pets = result[keep]
    return pets, [result.names[int(cls)] for cls in pets.boxes.cls.tolist()]


class PetActivity:
    """Track cats and dogs, split their tracks into reliable segments, and record moving, resting and carried."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.segments = TrackSegments()
        self.intervals = StateIntervals(ACTIVITIES, "activity")
        self.species = {}  # track -> species of its first detection
        self.centres = {}  # track -> deque of (seconds, centre x, centre y, diagonal)
        self.states = {}  # track -> last activity
        self.last_pets = []  # [(track, xyxy, species)] of the last observation
        self.last_segments = {}  # {track: segment} of the last observation

    def observe(self, frame, result, people_boxes, now, low_confidence):
        """Track the pets in a detection result at time now, beside [(track or None, xyxy)] people.

        Returns {track: activity} for the tracked pets in view.
        """
        pets, species = pet_detections(result, low_confidence)
        # Update even without pets, so that lost tracks age out.
        tracks = self.tracker.update(pets.boxes.cpu().numpy(), frame)
        seen = []
        for row in tracks:
            track, detection = int(row[4]), int(row[-1])
            box = [float(value) for value in row[:4]]
            self.species.setdefault(track, species[detection])
            seen.append((track, box, self.species[track]))
        self.last_pets = seen
        self.last_segments = self.segments.observe([(track, box) for track, box, _ in seen], now)
        states = {}
        for track, box, _ in seen:
            centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            diagonal = hypot(box[2] - box[0], box[3] - box[1])
            history = self.centres.setdefault(track, deque())
            history.append((now, *centre, diagonal))
            while len(history) > 1 and now - history[1][0] >= MOTION_SECONDS:
                history.popleft()
            state = self.states.get(track)
            if any(share_inside(box, person) >= CARRIED_SHARE for _, person in people_boxes):
                state = CARRIED
            elif now - history[0][0] >= MOTION_SECONDS - 1e-9:
                then = history[0]
                moved = hypot(centre[0] - then[1], centre[1] - then[2]) / max(diagonal, then[3], 1.0)
                if moved >= MOVING_SHARE:
                    state = MOVING
                elif moved < RESTING_SHARE:
                    state = RESTING
                elif state == CARRIED:
                    state = None
            elif state == CARRIED:
                state = None
            if state is not None:
                self.states[track] = state
                states[track] = state
        for track in set(self.centres) - {track for track, _, _ in seen}:
            del self.centres[track]
            self.states.pop(track, None)
        self.intervals.observe(states, now)
        return states

    def close(self, end=None):
        """End coverage: every pet's intervals and segments end, and tracking starts afresh."""
        self.intervals.close(end)
        self.segments.close(end)
        self.centres.clear()
        self.states.clear()
        self.last_pets = []
        self.last_segments = {}

    def report(self):
        """Each pet track's species, segments, and activity intervals and totals."""
        intervals = self.intervals.report()
        segments = {}
        for segment, track, start, end, ended_by in self.segments.segments:
            segments.setdefault(track, []).append({"segment": segment, "start_seconds": round(start, 3),
                                                   "end_seconds": round(end, 3), "ended_by": ended_by})
        return {"pets": [{"track_id": track, "species": species, "segments": segments.get(track, []),
                          **intervals.get(track, {**{f"{name}_seconds": 0.0 for name in ACTIVITIES}, "intervals": []})}
                         for track, species in sorted(self.species.items())]}


def household_pets(household, since_utc):
    """The household's pets, each with its activity seconds over segments that ended after since_utc, and those
    segments, newest first. A segment that no pet holds counts toward no pet."""
    segments = household.pet_segments(since_utc)
    pets = []
    for pet in household.pets():
        totals = dict.fromkeys(ACTIVITIES, 0.0)
        for segment in segments:
            if segment["pet"] == pet["id"]:
                for activity, seconds in segment["activity_seconds"].items():
                    totals[activity] = round(totals[activity] + seconds, 3)
        pets.append({**pet, "activity_seconds": totals})
    return pets, segments
