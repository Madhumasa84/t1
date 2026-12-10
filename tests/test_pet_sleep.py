from datetime import datetime, timedelta, timezone

import pytest

from home_tower import household, pets
from home_tower.pets import CARRIED, MOVING, RESTING, STILL, pet_epochs, pet_sleep
from home_tower.presence import PresenceHistory
from home_tower.sleep import ACTIVE, UNCERTAIN

MINUTE = 60.0


def test_epochs_read_still_active_uncertain_or_leave_time_out():
    intervals = [(STILL, 0, 60), (MOVING, 60, 66), (STILL, 66, 90), (CARRIED, 90, 120), (STILL, 150, 160)]
    # 150-180 is observed for 10 s, under half the epoch, so it is left out as uncovered.
    assert [(start, end, kind) for start, end, kind, _ in pet_epochs(intervals)] == [
        (0, 30, STILL), (30, 60, STILL), (60, 90, ACTIVE), (90, 120, UNCERTAIN)]


def test_lying_awake_is_not_sleep():
    # Resting is lying or sitting with the head or breathing still moving: awake, however long it lasts.
    assert pet_sleep([(RESTING, 0, 20 * MINUTE)]) == []
    # An epoch reads as what the pet did for most of it: a twitch in a still epoch stays still, a still moment in a
    # restless one stays awake.
    assert [kind for _, _, kind, _ in pet_epochs([(STILL, 0, 26), (RESTING, 26, 30), (RESTING, 30, 50),
                                                  (STILL, 50, 60)])] == [STILL, ACTIVE]
    # Dozing off after lying awake: sleep is dated from when the pet went still.
    [episode] = pet_sleep([(RESTING, 0, 10 * MINUTE), (STILL, 10 * MINUTE, 16 * MINUTE)])
    assert (episode["onset_seconds"], episode["sleep_seconds"]) == (600, 360)


def test_five_still_minutes_are_sleep_and_four_are_not():
    [episode] = pet_sleep([(STILL, 0, 5 * MINUTE)])
    assert (episode["onset_seconds"], episode["wake_seconds"], episode["sleep_seconds"]) == (0, 300, 300)
    assert pet_sleep([(STILL, 0, 4 * MINUTE), (MOVING, 4 * MINUTE, 5 * MINUTE)]) == []


def test_changing_position_keeps_the_sleep_and_getting_up_ends_it():
    intervals = [(STILL, 0, 6 * MINUTE), (MOVING, 6 * MINUTE, 6.5 * MINUTE), (STILL, 6.5 * MINUTE, 12 * MINUTE),
                 (MOVING, 12 * MINUTE, 15 * MINUTE)]
    [episode] = pet_sleep(intervals)
    # Half a minute of turning over between sleep stays sleep; three minutes of walking about end the episode.
    assert (episode["onset_seconds"], episode["wake_seconds"], episode["sleep_seconds"]) == (0, 720, 720)


def test_time_out_of_view_adds_no_sleep():
    # Asleep 6 minutes, hidden behind furniture for a minute, asleep 6 more: one episode with a minute out of view.
    [episode] = pet_sleep([(STILL, 0, 6 * MINUTE), (STILL, 7 * MINUTE, 13 * MINUTE)])
    assert (episode["sleep_seconds"], episode["uncovered_seconds"]) == (720, 60)
    # Leaving the view for half an hour, then 2 still minutes on return: only the first 6 minutes are sleep.
    episodes = pet_sleep([(STILL, 0, 6 * MINUTE), (STILL, 36 * MINUTE, 38 * MINUTE)])
    assert [episode["sleep_seconds"] for episode in episodes] == [360]


def test_a_pet_carried_or_on_a_lap_is_uncertain_never_asleep():
    assert pet_sleep([(CARRIED, 0, 20 * MINUTE)]) == []
    [episode] = pet_sleep([(STILL, 0, 6 * MINUTE), (CARRIED, 6 * MINUTE, 7 * MINUTE),
                           (STILL, 7 * MINUTE, 13 * MINUTE)])
    assert (episode["sleep_seconds"], episode["uncertain_seconds"]) == (720, 60)


def test_household_pet_sleep_comes_from_assigned_segments_only(tmp_path):
    history = PresenceHistory(tmp_path / "history.sqlite3")
    records = household.Household(history)
    miso = records.create_pet("Miso", "cat")
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=2)

    def utc(moment):
        return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    # The only cat: its segment goes to Miso. A dog's segment, with no dog profile, goes to nobody.
    records.record_pet_segments("run", [(1, "cat", utc(start), utc(start + timedelta(minutes=8)), "absent"),
                                        (2, "dog", utc(start), utc(start + timedelta(minutes=8)), "absent")])
    records.record_pet_intervals("run", [(1, STILL, utc(start), utc(start + timedelta(minutes=8))),
                                         (2, STILL, utc(start), utc(start + timedelta(minutes=8)))])
    [episode] = pets.household_pet_sleep(records, now - timedelta(hours=24))
    assert episode["pet"] == miso
    # Epochs start on the 30-second grid, so 8 minutes can span 16 or 17 epochs, part of the first and last uncovered.
    assert 7 * MINUTE <= episode["sleep_seconds"] <= 8.5 * MINUTE
    # An epoch observed for less than half its length is uncovered, so onset and wake fall within one epoch.
    assert utc(start - timedelta(seconds=30)) <= episode["onset_utc"] <= utc(start + timedelta(seconds=30))
    end = start + timedelta(minutes=8)
    assert utc(end - timedelta(seconds=30)) <= episode["wake_utc"] <= utc(end + timedelta(seconds=30))
    assert pets.household_pet_sleep(records, now) == []
    history.db.close()


def test_replay_report_scores_each_track():
    activity = pets.PetActivity(None)
    activity.species[1] = "cat"
    activity.intervals.intervals.append((1, STILL, 0.0, 6 * MINUTE))
    [pet] = activity.report()["pets"]
    assert [episode["sleep_seconds"] for episode in pet["sleep"]] == [pytest.approx(360)]
