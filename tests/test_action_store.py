import json
import sqlite3

import pytest

from home_tower import action_store, actions, motion
from home_tower.household import Household
from home_tower.presence import PresenceHistory
from skeletons import reach, squat, wave, window


@pytest.fixture
def store(tmp_path):
    history = PresenceHistory(tmp_path / "history.sqlite3")
    yield action_store.ActionStore(Household(history))
    history.db.close()


def segment(store, profile=None, run="run", track=1):
    row = store.household.start_segment(run, track, "2026-12-11T10:00:00.000Z")
    store.household.end_segment(row, "2026-12-11T10:01:00.000Z", "absent")
    if profile is not None:
        store.household.assign(row, profile)
    return row


def test_migrations_run_once_and_keep_existing_data(tmp_path):
    path = tmp_path / "old.sqlite3"
    history = PresenceHistory(path)
    household = Household(history)
    profile = household.create_profile("Asha", "parent")
    history.db.close()
    for _ in range(2):
        history = PresenceHistory(path)
        action_store.ActionStore(Household(history))
        rows = history.db.execute("SELECT component, version FROM schema_migrations").fetchall()
        assert rows == [("actions", 1)]
        assert Household(history).profiles()[0]["id"] == profile
        history.db.close()


def test_failed_migration_leaves_nothing_behind(tmp_path, monkeypatch):
    history = PresenceHistory(tmp_path / "history.sqlite3")
    broken = ((1, ("CREATE TABLE actions (id INTEGER PRIMARY KEY)", "THIS IS NOT SQL")),)
    monkeypatch.setattr(action_store, "MIGRATIONS", broken)
    with pytest.raises(sqlite3.OperationalError):
        action_store.migrate(history.db)
    assert not history.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'actions'").fetchone()
    assert not history.db.execute("SELECT * FROM schema_migrations").fetchall()
    history.db.close()


def test_settings_default_off_and_validated(store):
    assert not store.enabled()
    store.set_enabled(True)
    assert store.enabled()
    assert store.retention_days() == action_store.DEFAULT_RETENTION_DAYS
    for bad in (0, 366, 1.5, True, "7"):
        with pytest.raises(ValueError):
            store.set_retention_days(bad)


def test_names_are_validated_and_unique_in_any_case(store):
    first = store.create_action("  sit   down ")
    assert store.actions()[0]["name"] == "sit down"
    assert store.action_named("SIT DOWN") == first
    with pytest.raises(ValueError):
        store.create_action("Sit Down")
    for bad in ("", "x" * 41, "a\x07b", None, 3):
        with pytest.raises(ValueError):
            store.create_action(bad)
    other = store.create_action("stand up")
    with pytest.raises(ValueError):
        store.rename_action(other, "sit down")
    with pytest.raises(LookupError):
        store.rename_action(999, "x")


def test_unassigned_demonstration_needs_approval(store):
    action = store.create_action("wave")
    unassigned = segment(store)
    with pytest.raises(ValueError, match="not assigned"):
        store.add_demonstration(action, window(wave, 2.0), None, unassigned, "live")
    store.add_demonstration(action, window(wave, 2.0), None, unassigned, "live", approved=True)
    demonstration, = store.actions()[0]["demonstrations"]
    assert demonstration["unassigned"] and demonstration["profile"] is None


def test_library_reencodes_for_a_new_encoder_version_and_keeps_both(store):
    action = store.create_action("wave")
    for speed in (1.0, 1.1):
        store.add_demonstration(action, window(wave, 2.0, speed=speed), None, None, "evaluation", approved=True)
    store.add_demonstration(store.create_action("squat"), window(squat, 2.0), None, None, "evaluation",
                            approved=True)
    first = store.library(actions.FeatureEncoder())
    assert sorted(first.names.values()) == ["squat", "wave"]

    class Changed(actions.FeatureEncoder):
        version = "3"

    second = store.library(Changed())
    assert len(store.models()) == 2
    counts = store.db.execute("SELECT model_id, COUNT(*) FROM action_prototypes GROUP BY model_id").fetchall()
    assert [count for _, count in counts] == [3, 3]
    reading = second.classify(second.encoder.encode(window(wave, 2.0, speed=1.05)))
    assert reading.name == "wave"


def test_stored_prototypes_give_the_same_readings_after_reopening(tmp_path):
    path = tmp_path / "history.sqlite3"
    history = PresenceHistory(path)
    store = action_store.ActionStore(Household(history))
    for name, movement in (("wave", wave), ("squat", squat)):
        action = store.create_action(name)
        for speed in (1.0, 1.1, 1.2):
            store.add_demonstration(action, window(movement, 2.0, speed=speed), None, None, "evaluation",
                                    approved=True)
    encoder = actions.FeatureEncoder()
    probes = [encoder.encode(window(movement, 2.0, speed=1.05)) for movement in (wave, squat, reach)]
    before = [store.library(encoder).classify(probe) for probe in probes]
    history.db.close()
    history = PresenceHistory(path)
    after = [action_store.ActionStore(Household(history)).library(encoder).classify(probe) for probe in probes]
    history.db.close()
    assert [(r.state, r.name, r.score) for r in before] == [(r.state, r.name, r.score) for r in after]
    assert [r.name for r in after] == ["wave", "squat", None]


def test_incompatible_sequences_are_skipped_and_counted(store):
    action = store.create_action("wave")
    store.add_demonstration(action, window(wave, 2.0), None, None, "evaluation", approved=True)
    with store.db:
        store.db.execute("UPDATE action_demonstrations SET sequence_format = 'pose25/9'")
    library = store.library(actions.FeatureEncoder())
    assert store.incompatible == 1 and not library.actions


def test_read_only_library_writes_nothing(tmp_path):
    path = tmp_path / "history.sqlite3"
    history = PresenceHistory(path)
    store = action_store.ActionStore(Household(history))
    store.add_demonstration(store.create_action("wave"), window(wave, 2.0), None, None, "evaluation", approved=True)
    history.db.close()
    before = path.read_bytes()
    library, incompatible = action_store.read_only_library(path, actions.FeatureEncoder())
    assert library.names and incompatible == 0
    assert path.read_bytes() == before
    empty = tmp_path / "empty.sqlite3"
    sqlite3.connect(empty).close()
    assert not action_store.read_only_library(empty, actions.FeatureEncoder())[0].actions


def interval(state, action, start, complete=True, style=None, unknown_window=None):
    return actions.Interval(1, 7, state, action, "x", start, start + 2, .8, complete, style, unknown_window)


def test_intervals_are_recorded_once_and_review_is_bounded(store):
    action = store.create_action("wave")
    row = segment(store)
    rows = [(7, row, interval("recognized", action, 0), "2026-12-11T10:00:01.000Z", "2026-12-11T10:00:03.000Z")]
    rows[0][2].context = ("chair",)
    store.record_intervals("run", None, rows)
    store.record_intervals("run", None, rows)
    recorded, = store.intervals("2026-12-11T00:00:00.000Z")
    assert recorded["context"] == ["chair"]
    unknown = window(reach, 2.0)
    for index in range(action_store.MAX_REVIEW + 5):
        store.record_intervals("run", None, [(7, row, interval("unknown", None, index, unknown_window=unknown),
                                              f"2026-12-11T10:{index:02d}:10.000Z",
                                              f"2026-12-11T10:{index:02d}:12.000Z")])
    found = store.intervals("2026-12-11T00:00:00.000Z")
    assert sum(entry["reviewable"] for entry in found) == action_store.MAX_REVIEW
    assert len(found) == action_store.MAX_REVIEW + 6


def test_review_can_teach_or_be_dismissed(store):
    profile = store.household.create_profile("Asha", "parent")
    row = segment(store, profile)
    store.record_intervals("run", None, [(7, row, interval("unknown", None, 0, unknown_window=window(reach, 2.0)),
                                          "2026-12-11T10:00:01.000Z", "2026-12-11T10:00:03.000Z"),
                                         (7, row, interval("unknown", None, 5, unknown_window=window(reach, 2.0)),
                                          "2026-12-11T10:00:06.000Z", "2026-12-11T10:00:08.000Z")])
    first, second = sorted(entry["id"] for entry in store.intervals("2026-12-11T00:00:00.000Z"))
    reach_action = store.create_action("reach")
    store.teach_from_review(first, reach_action)
    taught, = store.actions()[0]["demonstrations"]
    assert taught["profile"] == profile and taught["source"] == "review"
    with pytest.raises(LookupError):
        store.teach_from_review(first, reach_action)
    store.dismiss_review(second)
    assert not any(entry["reviewable"] for entry in store.intervals("2026-12-11T00:00:00.000Z"))
    assert not store.db.execute("SELECT * FROM action_review").fetchall()


def test_corrections(store):
    wave_action, squat_action = store.create_action("wave"), store.create_action("squat")
    store.record_intervals("run", None, [(7, None, interval("recognized", wave_action, 0),
                                          "2026-12-11T10:00:01.000Z", "2026-12-11T10:00:03.000Z")])
    entry, = store.intervals("2026-12-11T00:00:00.000Z")
    store.correct_interval(entry["id"], squat_action)
    entry, = store.intervals("2026-12-11T00:00:00.000Z")
    assert (entry["correction"], entry["corrected_name"]) == ("relabelled", "squat")
    store.correct_interval(entry["id"], rejected=True)
    assert store.intervals("2026-12-11T00:00:00.000Z")[0]["correction"] == "rejected"
    store.correct_interval(entry["id"])
    assert store.intervals("2026-12-11T00:00:00.000Z")[0]["correction"] == "confirmed"
    with pytest.raises(LookupError):
        store.correct_interval(999)
    with pytest.raises(ValueError):
        store.correct_interval(entry["id"], rejected="yes")


def test_relabel_and_delete_demonstrations_and_actions(store):
    wave_action, squat_action = store.create_action("wave"), store.create_action("squat")
    demonstration = store.add_demonstration(wave_action, window(squat, 2.0), None, None, "evaluation", approved=True)
    store.library(actions.FeatureEncoder())
    store.relabel_demonstration(demonstration, squat_action)
    assert [a["demonstration_count"] for a in store.actions()] == [1, 0]  # squat, wave
    store.record_intervals("run", None, [(7, None, interval("recognized", squat_action, 0),
                                          "2026-12-11T10:00:01.000Z", "2026-12-11T10:00:03.000Z")])
    store.delete_action(squat_action)
    assert [a["name"] for a in store.actions()] == ["wave"]
    for table in ("action_demonstrations", "action_prototypes", "action_intervals"):
        assert not store.db.execute(f"SELECT * FROM {table}").fetchall()
    with pytest.raises(LookupError):
        store.delete_demonstration(demonstration)


def test_style_only_for_enabled_profiles_and_assigned_segments(store):
    asha = store.household.create_profile("Asha", "parent")
    ravi = store.household.create_profile("Ravi", "parent")
    action = store.create_action("squat")
    fast = motion.style_statistics(motion.read_steps(window(squat, 2.0, speed=1.6)), 1.2)
    slow = motion.style_statistics(motion.read_steps(window(squat, 2.0, speed=.8)), 2.5)
    rows = []
    for index, (profile, style) in enumerate([(asha, fast)] * 4 + [(ravi, slow)] * 4 + [(None, fast)] * 2):
        row = segment(store, profile, track=index)
        rows.append((index, row, interval("recognized", action, index * 5, style=style),
                     f"2026-12-11T10:00:{index:02d}.000Z", f"2026-12-11T10:00:{index:02d}.500Z"))
    rows.append((99, segment(store, asha, track=99), interval("recognized", action, 99, complete=False, style=slow),
                 "2026-12-11T10:01:00.000Z", "2026-12-11T10:01:01.000Z"))
    store.record_intervals("run", None, rows)
    assert store.styles() == {}
    store.set_style_profile(asha, True)
    mine, = store.styles()[asha]
    assert mine["performances"] == 4  # the cut-short one doesn't count, nor anyone else's
    assert any(found["words"] == "moves faster" for found in mine["comparisons"])
    assert ravi not in store.styles()
    # Reassigning a segment moves its performance; unassigning makes it nobody's.
    first_row = rows[0][1]
    store.household.assign(first_row, None)
    assert store.styles()[asha][0]["performances"] == 3
    store.set_style_profile(asha, False)
    assert store.styles() == {}
    kept = store.db.execute("""SELECT COUNT(*) FROM action_intervals i JOIN track_segments s ON s.id = i.segment_id
        WHERE s.profile_id = ? AND i.style IS NOT NULL""", (asha,)).fetchone()[0]
    assert kept == 0
    with pytest.raises(LookupError):
        store.set_style_profile(999, True)


def test_retention_and_forget_all(store):
    action = store.create_action("wave")
    store.add_demonstration(action, window(wave, 2.0), None, None, "evaluation", approved=True)
    store.record_intervals("run", None, [
        (7, None, interval("unknown", None, 0, unknown_window=window(reach, 2.0)), "2026-11-01T10:00:00.000Z",
         "2026-11-01T10:00:02.000Z"),
        (7, None, interval("recognized", action, 5), "2026-12-11T10:00:00.000Z", "2026-12-11T10:00:02.000Z")])
    assert store.purge("2026-12-01T00:00:00.000Z") == 1
    assert len(store.intervals("2000-01-01T00:00:00.000Z")) == 1
    assert not store.db.execute("SELECT * FROM action_review").fetchall()
    store.set_style_profile(store.household.create_profile("Asha", "parent"), True)
    store.forget_all()
    for table in ("actions", "action_demonstrations", "action_prototypes", "action_intervals", "action_review",
                  "action_style_profiles"):
        assert not store.db.execute(f"SELECT * FROM {table}").fetchall()


def test_stored_sequences_hold_no_pixels(store):
    store.add_demonstration(store.create_action("wave"), window(wave, 2.0), None, None, "evaluation", approved=True)
    blob, style = store.db.execute("SELECT sequence, style FROM action_demonstrations").fetchone()
    back = motion.unpack_window(blob, (1, 1))  # in fractions of the frame: below 1 everywhere it was in view
    assert (back.joints[..., :2] <= 1.01).all()
    assert set(json.loads(style)) == set(motion.STYLE_FIELDS)


def test_deleted_poses_are_not_left_in_the_history_file(tmp_path):
    path = tmp_path / "history.sqlite3"
    history = PresenceHistory(path)
    store = action_store.ActionStore(Household(history))
    assert history.db.execute("PRAGMA secure_delete").fetchone()[0] == 1
    action = store.create_action("wave")
    kept = store.add_demonstration(action, window(wave, 4.0), None, None, "evaluation", approved=True)
    recorded = window(wave, 6.0, speed=1.3)
    blob = motion.pack_window(recorded)
    probes = [blob[i:i + 24] for i in range(16, len(blob) - 24, len(blob) // 5)]
    gone = store.add_demonstration(action, recorded, None, None, "evaluation", approved=True)
    assert all(probe in path.read_bytes() for probe in probes)
    store.delete_demonstration(gone)
    assert not any(probe in path.read_bytes() for probe in probes)
    assert [d for d, _, _ in action_store.stored_demonstrations(history.db)[1]] == [kept]
    history.db.close()


def test_restart_with_a_new_encoder_version_leaves_stored_intervals_as_they_were(tmp_path):
    """Stage 13.3 bumped every encoder version: prototypes are recomputed after a restart, intervals never."""
    path = tmp_path / "history.sqlite3"
    history = PresenceHistory(path)
    store = action_store.ActionStore(Household(history))
    action = store.create_action("wave")
    store.add_demonstration(action, window(wave, 2.0), None, None, "evaluation", approved=True)
    row = segment(store, profile=store.household.create_profile("Asha", "parent"))
    store.library(actions.FeatureEncoder())
    store.record_intervals("run", None, [(7, row, interval("recognized", action, 0),
                                          "2026-12-11T10:00:01.000Z", "2026-12-11T10:00:03.000Z")])
    before = store.intervals("2026-12-11T00:00:00.000Z")
    history.db.close()

    class Changed(actions.FeatureEncoder):
        version = "9"

    history = PresenceHistory(path)
    store = action_store.ActionStore(Household(history))
    store.library(Changed())
    assert store.intervals("2026-12-11T00:00:00.000Z") == before
    assert before[0]["profile"] is not None and before[0]["state"] == "recognized"
    history.db.close()
