"""Pet activity for cats and dogs, tracked apart from people so that human occupancy never depends on a pet.

Each pet detection is tracked by its own ByteTrack instance, and its own TrackSegments split each pet track wherever
two pets crowd each other, as for people: an activity interval belongs to one pet only within a segment.

Each observation reads each tracked pet as:
- carried, while CARRIED_SHARE of its box lies inside a person box: held or on a lap, so its movement is the person's;
- moving, when its box centre moved at least MOVING_SHARE of its box diagonal over the last MOTION_SECONDS;
- resting, when it moved less than RESTING_SHARE;
- otherwise as before, so a pet doesn't flicker between the two around one threshold.
A pet that leaves the view ends its intervals there: time out of view counts as nothing.

Sleep is scored from the activity intervals after the fact, as Stage 6 scores people: 30-second epochs read still,
active or uncertain, and a long enough still run is sleep. A carried pet's own movement can't be read, so carried time
is uncertain, never awake or asleep. Out of view there are no intervals, so it adds no sleep.
"""

from collections import deque
from datetime import timedelta
from math import floor, hypot

if __package__:
    from .household import SEGMENT_GAP_SECONDS, TrackSegments, iou
    from .posture import StateIntervals
    from .sleep import ACTIVE, EPOCH_SECONDS, STILL, UNCERTAIN, _utc_seconds, _utc_text, score_sleep, share_inside
else:
    from household import SEGMENT_GAP_SECONDS, TrackSegments, iou
    from posture import StateIntervals
    from sleep import ACTIVE, EPOCH_SECONDS, STILL, UNCERTAIN, _utc_seconds, _utc_text, score_sleep, share_inside

SPECIES = ("cat", "dog")
MOVING, RESTING, CARRIED = "moving", "resting", "carried"
ACTIVITIES = (MOVING, RESTING, CARRIED)
CARRIED_SHARE = .6
MOTION_SECONDS = 1.0
MOVING_SHARE = .15
RESTING_SHARE = .05
GROW_MOVING = .25
GROW_RESTING = .10
CROSS_SPECIES_IOU = .85
# Pets sleep in shorter bouts than people: sleep starts after 5 minutes still, a minute of movement between sleep
# stays sleep, and sleep 10 minutes apart is one episode. These are starting values, not yet checked on a household.
PET_SLEEP = {"onset": 300.0, "brief_wake": 60.0, "episode_gap": 600.0, "night": 3 * 3600.0}
# An epoch with at least this much moving time is active; else one with this much carried time is uncertain.
ACTIVE_EPOCH_SECONDS = 5.0
SLEEP_LOOKBACK = timedelta(hours=6)


def pet_detections(result, low_confidence):
    """The cat and dog rows of a detection result at or above low_confidence, and each row's species.

    A detection overlapping a stronger detection of the other species is dropped so one animal is not tracked as both.
    """
    pet_ids = [index for index, label in result.names.items() if label in SPECIES]
    if not pet_ids or result.boxes is None:
        return result[:0], []
    candidates = [
        (index, float(conf), box, result.names[int(cls)])
        for index, (cls, conf, box) in enumerate(
            zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()))
        if int(cls) in pet_ids and conf >= low_confidence
    ]
    candidates.sort(key=lambda row: row[1], reverse=True)
    kept = []
    for index, conf, box, kind in candidates:
        if any(kind != other_kind and iou(box, other_box) >= CROSS_SPECIES_IOU
               for _, _, other_box, other_kind in kept):
            continue
        kept.append((index, conf, box, kind))
    kept.sort(key=lambda row: row[0])
    indices = [row[0] for row in kept]
    return result[indices], [row[3] for row in kept]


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
                scale = max(diagonal, then[3], 1.0)
                moved = hypot(centre[0] - then[1], centre[1] - then[2]) / scale
                grow = abs(diagonal - then[3]) / scale
                if moved >= MOVING_SHARE or grow >= GROW_MOVING:
                    state = MOVING
                elif moved < RESTING_SHARE and grow < GROW_RESTING:
                    state = RESTING
                elif state == CARRIED:
                    state = None
            elif state == CARRIED:
                state = None
            if state is not None:
                self.states[track] = state
                states[track] = state
        active = {track for track, _, _ in seen}
        for track in list(self.centres):
            if track not in active and now - self.centres[track][-1][0] > SEGMENT_GAP_SECONDS:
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
                          **intervals.get(track, {**{f"{name}_seconds": 0.0 for name in ACTIVITIES}, "intervals": []}),
                          "sleep": pet_sleep([(row["activity"], row["start_seconds"], row["end_seconds"])
                                              for row in intervals.get(track, {}).get("intervals", [])])}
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


def pet_epochs(intervals):
    """30-second epochs [(start, end, kind, [])] from one pet's [(activity, start, end)] intervals. An epoch observed
    for less than half its length is left out, so it is uncovered."""
    if not intervals:
        return []
    first = floor(min(start for _, start, _ in intervals) / EPOCH_SECONDS) * EPOCH_SECONDS
    last = max(end for _, _, end in intervals)
    epochs = []
    start = first
    while start < last:
        end = start + EPOCH_SECONDS
        seconds = dict.fromkeys(ACTIVITIES, 0.0)
        for activity, a, b in intervals:
            seconds[activity] += max(0.0, min(b, end) - max(a, start))
        if sum(seconds.values()) >= EPOCH_SECONDS / 2:
            kind = (ACTIVE if seconds[MOVING] >= ACTIVE_EPOCH_SECONDS else
                    UNCERTAIN if seconds[CARRIED] >= ACTIVE_EPOCH_SECONDS else STILL)
            epochs.append((start, end, kind, []))
        start = end
    return epochs


def pet_sleep(intervals):
    """Sleep episodes from one pet's [(activity, start, end)] intervals: onset, wake, sleep, awake (still or moving
    but not asleep), uncertain and uncovered seconds."""
    episodes = []
    for episode in score_sleep(pet_epochs(intervals), **PET_SLEEP):
        episodes.append({"onset_seconds": episode["onset_seconds"], "wake_seconds": episode["wake_seconds"],
                         "sleep_seconds": episode["sleep_seconds"], "awake_seconds": episode["awake_in_bed_seconds"],
                         "uncertain_seconds": episode["uncertain_seconds"],
                         "uncovered_seconds": episode["uncovered_seconds"]})
    return episodes


def household_pet_sleep(household, since):
    """Each pet's sleep episodes ending after since (an aware datetime), from the activity of its assigned segments."""
    by_pet = {}
    for pet, activity, start, end in household.assigned_pet_intervals(_utc_text((since - SLEEP_LOOKBACK).timestamp())):
        by_pet.setdefault(pet, []).append((activity, _utc_seconds(start), _utc_seconds(end)))
    sleep = []
    for pet, intervals in sorted(by_pet.items()):
        for episode in pet_sleep(intervals):
            if episode["wake_seconds"] > since.timestamp():
                onset, wake = _utc_text(episode.pop("onset_seconds")), _utc_text(episode.pop("wake_seconds"))
                sleep.append({"pet": pet, "onset_utc": onset, "wake_utc": wake, **episode})
    return sorted(sleep, key=lambda episode: episode["onset_utc"], reverse=True)
