from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from home_tower import household, sleep, summary
from home_tower.presence import PRESENT, UNAVAILABLE, VACANT, PresenceHistory

DAY1, DAY2 = date(2026, 11, 1), date(2026, 11, 2)
NOW = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)


def utc(text):
    """'1 23:50' -> the UTC text for day 1 of November 2026 at 23:50; '2 00:10' for day 2, and so on."""
    day, clock = text.split()
    hours, minutes = clock.split(":")
    moment = datetime(2026, 11, int(day), int(hours), int(minutes), tzinfo=timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def moment(text):
    return datetime.fromisoformat(utc(text).replace("Z", "+00:00"))


def seconds(a, b):
    return (moment(b) - moment(a)).total_seconds()


@pytest.fixture
def records(tmp_path):
    history = PresenceHistory(tmp_path / "history.sqlite3")
    yield household.Household(history)
    history.db.close()


def day(records, which):
    return summary.daily_summary(records, which, NOW, timezone.utc)


def member(result, name):
    return next(row for row in result["members"] if row["name"] == name)


def segment(records, run, track, start, end, profile=None):
    row = records.start_segment(run, track, utc(start))
    records.end_segment(row, utc(end), "absent")
    if profile is not None:
        records.assign(row, profile)
    return row


def test_a_day_is_local_midnight_to_midnight_through_daylight_saving():
    # Python subtracts datetimes in one zone by the clock face, so compare real instants.
    start, end = summary.day_bounds(date(2026, 3, 8), ZoneInfo("America/New_York"))
    assert end.timestamp() - start.timestamp() == 23 * 3600
    start, end = summary.day_bounds(date(2026, 11, 1), ZoneInfo("America/New_York"))
    assert end.timestamp() - start.timestamp() == 25 * 3600
    with pytest.raises(ValueError):
        summary.parse_day("2026-13-01")


def test_sitting_and_tv_across_midnight_split_between_days_and_overlap(records):
    ana = records.create_profile("Ana", "parent")
    segment(records, "run", 1, "1 23:40", "2 00:20", ana)
    records.history.record_intervals("run", [(1, "sitting", utc("1 23:50"), utc("2 00:10"), 1200.0),
                                             (1, "standing", utc("2 00:10"), utc("2 00:20"), 600.0)])
    records.history.record_tv_intervals("run", [(1, "watching", utc("1 23:55"), utc("2 00:05"), 600.0)])
    first, second = day(records, DAY1), day(records, DAY2)
    # Each day gets its own side of midnight, and the two add up to the recorded intervals.
    assert member(first, "Ana")["sitting_seconds"] == member(second, "Ana")["sitting_seconds"] == 600
    assert member(first, "Ana")["watch_seconds"] == member(second, "Ana")["watch_seconds"] == 300
    # Watching happened while sitting: both totals hold the same 5 minutes, and neither is reduced.
    assert member(first, "Ana")["sitting_seconds"] + member(second, "Ana")["sitting_seconds"] == 1200


def test_correcting_a_profile_moves_its_time_and_restarts_keep_both_runs(records):
    ana, ben = records.create_profile("Ana", "parent"), records.create_profile("Ben", "child")
    wrong = segment(records, "before-restart", 1, "1 10:00", "1 10:30", ana)
    # The same track number after a restart is a different person in a different run.
    segment(records, "after-restart", 1, "1 11:00", "1 11:20", ben)
    records.history.record_intervals("before-restart", [(1, "sitting", utc("1 10:00"), utc("1 10:30"), 1800.0)])
    records.history.record_intervals("after-restart", [(1, "sitting", utc("1 11:00"), utc("1 11:20"), 1200.0)])
    assert (member(day(records, DAY1), "Ana")["sitting_seconds"], member(day(records, DAY1), "Ben")["sitting_seconds"]) \
        == (1800, 1200)
    records.assign(wrong, ben)
    result = day(records, DAY1)
    assert (member(result, "Ana")["sitting_seconds"], member(result, "Ben")["sitting_seconds"]) == (0, 3000)
    records.assign(wrong, None)
    result = day(records, DAY1)
    assert member(result, "Unassigned")["sitting_seconds"] == 1800 and member(result, "Ben")["sitting_seconds"] == 1200


def test_a_night_across_midnight_counts_once_on_the_day_it_ends(records):
    ana = records.create_profile("Ana", "parent")
    segment(records, "run", 1, "1 22:50", "2 07:10", ana)
    night = moment("1 23:00")
    epochs = []
    while night < moment("2 07:00"):
        later = night + timedelta(seconds=30)
        epochs.append((utc_moment(night), utc_moment(later), sleep.STILL, [1]))
        night = later
    records.record_sleep_epochs("run", epochs)
    first, second = member(day(records, DAY1), "Ana"), member(day(records, DAY2), "Ana")
    assert first["sleep_episodes"] == 0 and first["sleep_seconds"] == 0
    [episode] = [episode for episode in sleep.household_episodes(records, NOW - timedelta(days=3))
                 if episode["profile"] == ana]
    assert second["sleep_episodes"] == 1 and second["sleep_seconds"] == episode["sleep_seconds"] == seconds("1 23:00", "2 07:00")


def utc_moment(moment):
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def test_coverage_counts_gaps_restarts_and_the_time_after_a_crash(records):
    rows = [("1 00:00", UNAVAILABLE, None),
            ("1 08:00", PRESENT, "1 09:00"),     # seen until 9:00, then the next state at 9:00
            ("1 09:00", VACANT, "1 11:59"),      # the computer crashed after 11:59: coverage ends 5 seconds later
            ("1 13:00", UNAVAILABLE, "1 13:00"),  # the restart
            ("1 13:01", VACANT, None)]           # from a history made before the heartbeat: runs to the next event
    records.db.executemany("INSERT INTO presence_events (observed_at_utc, state, last_seen_utc) VALUES (?, ?, ?)",
                           [(utc(at), state, utc(seen) if seen else None) for at, state, seen in rows])
    seen = day(records, DAY1)["coverage"]
    observed = seconds("1 08:00", "1 11:59") + 5 + seconds("1 13:01", "2 00:00")
    assert seen["observed_seconds"] == pytest.approx(observed, abs=.002)
    assert seen["observed_seconds"] + seen["unobserved_seconds"] == pytest.approx(86400, abs=.002)
    assert [(gap["start_utc"], gap["end_utc"]) for gap in seen["gaps"]] == [
        (utc("1 00:00"), utc("1 08:00")), (utc_moment(moment("1 11:59") + timedelta(seconds=5)),
                                           utc("1 13:01"))]
    # Today is cut at now: the rest is still to come, not missed.
    today = summary.daily_summary(records, DAY2, moment("2 06:00"), timezone.utc)["coverage"]
    assert (today["observed_seconds"], today["not_yet_seconds"]) == (6 * 3600, 18 * 3600)


def test_summary_is_the_same_every_time_it_is_read(records):
    ana = records.create_profile("Ana", "parent")
    segment(records, "run", 1, "1 10:00", "1 10:30", ana)
    records.history.record_intervals("run", [(1, "sitting", utc("1 10:00"), utc("1 10:30"), 1800.0)])
    assert day(records, DAY1) == day(records, DAY1)


def test_summary_endpoint(preview_server):
    from test_arrivals import call

    open_preview, _ = preview_server
    httpd = open_preview()
    assert call(httpd, "/summary?date=2026-02-30")[0] == 400
    status, result = call(httpd, "/summary?date=2026-11-01")
    assert status == 200 and result["date"] == "2026-11-01"
    assert set(result) == {"date", "start_utc", "end_utc", "coverage", "members", "pets", "review_items"}
    status, today = call(httpd, "/summary")
    assert status == 200 and today["coverage"]["not_yet_seconds"] > 0


def test_pets_split_activity_at_midnight_and_count_sleep_and_feeding_once(records, tmp_path):
    from home_tower.pets import MOVING, RESTING, STILL

    miso = records.create_pet("Miso", "cat")
    records.record_pet_segments("run", [(1, "cat", utc("1 22:30"), utc("2 01:00"), "absent")])
    records.record_pet_intervals("run", [(1, RESTING, utc("1 22:30"), utc("1 23:00")),
                                         (1, MOVING, utc("1 23:00"), utc("1 23:10")),
                                         (1, STILL, utc("1 23:10"), utc("2 00:40")),
                                         (1, MOVING, utc("2 00:40"), utc("2 01:00"))])
    records.record_feeding_visits("run", [(1, "cat", utc("1 23:55"), utc("2 00:02"), 420.0)])
    first, second = day(records, DAY1)["pets"][0], day(records, DAY2)["pets"][0]
    assert first["pet"] == second["pet"] == miso
    # Half an hour lying awake is resting, and adds no sleep.
    assert (first["moving_seconds"], first["resting_seconds"], first["still_seconds"]) == (600, 1800, 3000)
    assert (second["moving_seconds"], second["resting_seconds"], second["still_seconds"]) == (1200, 0, 2400)
    # The sleep from 23:10 to 00:40 ends on day 2; the visit starting before midnight is day 1's.
    assert (first["sleep_episodes"], second["sleep_episodes"]) == (0, 1)
    assert second["sleep_seconds"] == seconds("1 23:10", "2 00:40")
    assert (first["feeding_visits"], second["feeding_visits"]) == (1, 0)
    # A restart reopens the same history: the summary reads back unchanged.
    before = day(records, DAY2)
    reopened = household.Household(PresenceHistory(tmp_path / "history.sqlite3"))
    assert summary.daily_summary(reopened, DAY2, NOW, timezone.utc) == before
    reopened.db.close()


def test_review_item_and_midnight_wake_are_counted_on_one_day_only(records):
    from home_tower import review
    from home_tower.pets import STILL

    ana = records.create_profile("Ana", "parent")
    miso = records.create_pet("Miso", "cat")
    segment(records, "run", 1, "1 23:00", "2 00:10", ana)
    records.record_pet_segments("run", [(1, "cat", utc("1 23:00"), utc("2 00:10"), "absent")])
    records.record_review_items("run", "Hall", review.REASON, [(utc("1 23:59"), utc("2 00:01"), .05, [.1, .1, .2, .2])])
    night = moment("1 23:40")
    epochs = []
    while night < moment("2 00:00"):
        later = night + timedelta(seconds=30)
        epochs.append((utc_moment(night), utc_moment(later), sleep.STILL, [1]))
        night = later
    records.record_sleep_epochs("run", epochs)
    records.record_pet_intervals("run", [(1, STILL, utc("1 23:50"), utc("2 00:00"))])
    first, second = day(records, DAY1), day(records, DAY2)
    assert (first["review_items"], second["review_items"]) == ({"items": 1, "needs_a_look": 1},
                                                              {"items": 0, "needs_a_look": 0})
    assert (member(first, "Ana")["sleep_episodes"], member(second, "Ana")["sleep_episodes"]) == (1, 0)
    assert (first["pets"][0]["sleep_episodes"], second["pets"][0]["sleep_episodes"]) == (1, 0)
