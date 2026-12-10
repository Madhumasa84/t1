"""One day's summary: each household member's sitting, TV, sleep and meals, each pet's activity, sleep and feeding,
the review items, and how much of the day the camera saw.

A day runs from local midnight to the next, so a daylight-saving day lasts 23 or 25 hours. Every total comes from the
saved events, recomputed on each request from the current profile assignments, so correcting a segment moves its time
and nothing is counted twice:
- sitting, TV and pet activity are clipped to the day, so time that crosses midnight is split between the two days;
- a sleep episode, a person's or a pet's, belongs to the day it ends, as last night's sleep, never split;
- a meal or a feeding visit belongs to the day it starts;
- coverage is the time the camera was running: a state counts until the next one, or until HEARTBEAT_SECONDS after it
  was last seen, so the time after a crash is a gap. Time still to come today is not yet observed.
Sitting and watching TV overlap, so the totals are not meant to be added up.
"""

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone

if __package__:
    from . import meals, pets, sleep
    from .presence import HEARTBEAT_SECONDS, UNAVAILABLE
    from .sleep import _utc_seconds, _utc_text
else:
    import meals
    import pets
    import sleep
    from presence import HEARTBEAT_SECONDS, UNAVAILABLE
    from sleep import _utc_seconds, _utc_text

UNASSIGNED = "Unassigned"


def parse_day(value):
    """A YYYY-MM-DD date."""
    if not isinstance(value, str):
        raise ValueError("date must be YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError("date must be YYYY-MM-DD") from None


def day_bounds(day, zone=None):
    """The aware start and end of day in zone, the computer's local time when None."""
    start, end = datetime.combine(day, time()), datetime.combine(day + timedelta(days=1), time())
    if zone is None:
        return start.astimezone(), end.astimezone()
    return start.replace(tzinfo=zone), end.replace(tzinfo=zone)


def coverage(history, start, end, now):
    """Seconds observed and not observed between start and the earlier of end and now, the gaps, and the seconds of
    the day still to come."""
    until = max(start, min(end, now))
    events = history.events(_utc_text(start.timestamp()), _utc_text(until.timestamp()))
    observed = []
    for index, (at, state, last_seen) in enumerate(events):
        if state == UNAVAILABLE:
            continue
        span_end = _utc_seconds(events[index + 1][0]) if index + 1 < len(events) else until.timestamp()
        if last_seen is not None:
            span_end = min(span_end, _utc_seconds(last_seen) + HEARTBEAT_SECONDS)
        span_start = max(_utc_seconds(at), start.timestamp())
        span_end = min(span_end, until.timestamp())
        if span_end > span_start:
            observed.append((span_start, span_end))
    gaps, cursor = [], start.timestamp()
    for span_start, span_end in observed:
        if span_start > cursor:
            gaps.append((cursor, span_start))
        cursor = max(cursor, span_end)
    if until.timestamp() > cursor:
        gaps.append((cursor, until.timestamp()))
    seen = sum(span_end - span_start for span_start, span_end in observed)
    return {"observed_seconds": round(seen, 3), "unobserved_seconds": round(until.timestamp() - start.timestamp() - seen, 3),
            "not_yet_seconds": round(end.timestamp() - until.timestamp(), 3),
            "gaps": [{"start_utc": _utc_text(a), "end_utc": _utc_text(b)} for a, b in gaps]}


def daily_summary(household, day, now, zone=None):
    """The summary of day (a date), as of now (an aware datetime)."""
    start, end = day_bounds(day, zone)
    start_utc, end_utc = _utc_text(start.timestamp()), _utc_text(end.timestamp())

    def member():
        return {"sitting_seconds": 0.0, "posture_unclear_seconds": 0.0, "watch_seconds": 0.0,
                "watch_uncertain_seconds": 0.0, "sleep_episodes": 0, "sleep_seconds": 0.0, "meals": 0,
                "possible_meals": 0}

    people = defaultdict(member)
    fields = {("posture", "sitting"): "sitting_seconds", ("posture", "unclear"): "posture_unclear_seconds",
              ("tv", "watching"): "watch_seconds", ("tv", "uncertain"): "watch_uncertain_seconds"}
    for profile, kind, state, seconds in household.person_activity(start_utc, end_utc):
        if (kind, state) in fields:
            people[profile][fields[kind, state]] += seconds
    for episode in sleep.household_episodes(household, start):
        if episode["wake_utc"] <= end_utc:
            people[episode["profile"]]["sleep_episodes"] += 1
            people[episode["profile"]]["sleep_seconds"] += episode["sleep_seconds"]
    for meal in meals.household_meals(household, start, now)[0]:
        if start_utc <= meal["start_utc"] < end_utc:
            people[meal["profile"]]["meals" if meal["kind"] == meals.MEAL else "possible_meals"] += 1

    def pet_row():
        return {**{f"{activity}_seconds": 0.0 for activity in pets.ACTIVITIES}, "sleep_episodes": 0,
                "sleep_seconds": 0.0, "feeding_visits": 0}

    animals = defaultdict(pet_row)
    for pet, activity, a, b in household.assigned_pet_intervals(start_utc):
        seconds = min(_utc_seconds(b), end.timestamp()) - max(_utc_seconds(a), start.timestamp())
        if seconds > 0:
            animals[pet][f"{activity}_seconds"] += seconds
    for episode in pets.household_pet_sleep(household, start):
        if episode["wake_utc"] <= end_utc:
            animals[episode["pet"]]["sleep_episodes"] += 1
            animals[episode["pet"]]["sleep_seconds"] += episode["sleep_seconds"]
    for visit in household.feeding_visits(start_utc):
        if visit["started_at_utc"] < end_utc:
            animals[visit["pet"]]["feeding_visits"] += 1

    def rounded(row):
        return {key: round(value, 3) if isinstance(value, float) else value for key, value in row.items()}

    profiles = household.profiles()
    members = [{"profile": profile["id"], "name": profile["name"], **rounded(people.pop(profile["id"], member()))}
               for profile in profiles]
    if None in people:
        members.append({"profile": None, "name": UNASSIGNED, **rounded(people.pop(None))})
    pet_rows = [{"pet": pet["id"], "name": pet["name"], "species": pet["species"],
                 **rounded(animals.pop(pet["id"], pet_row()))} for pet in household.pets()]
    if None in animals:
        pet_rows.append({"pet": None, "name": UNASSIGNED, "species": None, **rounded(animals.pop(None))})
    items = [item for item in household.review_items(start_utc) if start_utc <= item["started_at_utc"] < end_utc]
    return {"date": day.isoformat(), "start_utc": start_utc, "end_utc": end_utc,
            "coverage": coverage(household.history, start, end, now),
            "members": members, "pets": pet_rows,
            "review_items": {"items": len(items), "needs_a_look": sum(not item["dismissed"] for item in items)}}
