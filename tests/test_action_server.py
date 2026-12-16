"""Action learning through the preview server: teaching, recognition, corrections, style and deletion."""

import pytest

from skeletons import box_of, squat, wave
from test_household import call

BOX = box_of(wave(0.0))


def moving(movement):
    return lambda now: {1: movement(now)}


def person(httpd):
    return httpd.preview.in_view[0]


def teach(httpd, show, movement, name, seconds=2.0, **body):
    assert call(httpd, "/actions/record", {"segment": person(httpd)["segment"]})[0] == 200
    show(httpd, [(1, BOX)], seconds, joints=moving(movement), step=.1)
    status, summary = call(httpd, "/actions/record/stop", {})
    assert status == 200 and not summary["problems"], summary
    return call(httpd, "/actions/teach", {"name": name, **body})


@pytest.fixture
def learning(preview_server):
    open_preview, show = preview_server
    httpd = open_preview(action_encoder="features", action_worker=False)
    assert call(httpd, "/actions/settings", {"enabled": True}) == (200, {"enabled": True, "retention_days": 30})
    return httpd, show


def test_off_by_default_and_turned_on_from_the_page(preview_server):
    open_preview, show = preview_server
    httpd = open_preview(action_encoder="features", action_worker=False)
    status, view = call(httpd, "/actions")
    assert status == 200 and not view["enabled"] and view["encoder"] is None
    show(httpd, [(1, BOX)], 1.0, joints=moving(wave), step=.1)
    assert httpd.preview.action_tracker is None and person(httpd)["action"] is None
    assert call(httpd, "/actions/record", {"segment": person(httpd)["segment"]})[0] == 400
    assert call(httpd, "/actions/settings", {"enabled": True})[0] == 200
    assert call(httpd, "/actions")[1]["encoder"] == "motion-features/2"
    assert call(httpd, "/actions/settings", {"enabled": False})[1]["enabled"] is False
    assert httpd.preview.action_tracker is None and httpd.preview.action_library is None


def test_teach_recognize_correct_and_forget(learning):
    httpd, show = learning
    profile = call(httpd, "/profiles", {"name": "Asha", "role": "parent"})[1]["id"]
    show(httpd, [(1, BOX)], 1.0, joints=moving(wave), step=.1)
    segment = person(httpd)["segment"]

    status, reply = teach(httpd, show, wave, "wave")
    assert status == 400 and "Choose who" in reply["error"]  # unassigned, not approved: nothing stored
    assert call(httpd, "/actions")[1]["pending"]["profile"] is None
    assert call(httpd, "/assign", {"segment": segment, "profile": profile})[0] == 200
    assert call(httpd, "/actions/teach", {"name": "wave"})[0] == 200
    assert teach(httpd, show, squat, "squat")[0] == 200
    assert teach(httpd, show, squat, "squat")[0] == 200

    show(httpd, [(1, BOX)], 3.0, joints=moving(wave), step=.1)
    assert person(httpd)["action"] == {"state": "recognized", "action": "wave"}
    show(httpd, [], 4.0)  # they leave: the segment and its interval end
    view = call(httpd, "/actions")[1]
    waves = [entry for entry in view["intervals"] if entry["name"] == "wave"]
    assert waves and all(entry["profile"] == profile and entry["segment"] == segment for entry in waves)
    known = {action["name"]: action for action in view["actions"]}
    assert known["squat"]["demonstration_count"] == 2
    assert all(item["profile"] == profile for item in known["squat"]["demonstrations"])

    interval = waves[0]["id"]
    assert call(httpd, "/actions/intervals/correct", {"interval": interval, "rejected": True})[0] == 200
    assert call(httpd, "/actions/intervals/correct", {"interval": interval, "action": known["squat"]["id"]})[0] == 200
    corrected = next(e for e in call(httpd, "/actions")[1]["intervals"] if e["id"] == interval)
    assert corrected["correction"] == "relabelled" and corrected["corrected_name"] == "squat"

    assert call(httpd, "/actions/styles", {"profile": profile, "enabled": True})[0] == 200
    styles = call(httpd, "/actions")[1]["styles"][str(profile)]
    assert {row["name"] for row in styles} >= {"squat"}

    demonstration = known["wave"]["demonstrations"][0]["id"]
    assert call(httpd, "/actions/demonstrations/relabel",
                {"demonstration": demonstration, "action": known["squat"]["id"]})[0] == 200
    assert call(httpd, "/actions/rename", {"action": known["wave"]["id"], "name": "hello"})[0] == 200
    assert call(httpd, "/actions/delete", {"action": known["wave"]["id"]})[0] == 200
    assert call(httpd, "/actions/delete", {"action": known["wave"]["id"]})[0] == 404
    assert call(httpd, "/actions/forget", {})[0] == 400
    assert call(httpd, "/actions/forget", {"confirm": True})[0] == 200
    view = call(httpd, "/actions")[1]
    assert not view["actions"] and not view["intervals"] and not view["style_profiles"]
    assert not httpd.preview.action_library.actions


def test_unassigned_person_teaches_only_with_approval(learning):
    httpd, show = learning
    show(httpd, [(1, BOX)], 1.0, joints=moving(squat), step=.1)
    status, reply = teach(httpd, show, squat, "squat", approved=True)
    assert status == 200
    demonstration, = call(httpd, "/actions")[1]["actions"][0]["demonstrations"]
    assert demonstration["unassigned"] and demonstration["profile"] is None


def test_bad_recordings_are_refused(learning):
    httpd, show = learning
    show(httpd, [(1, BOX)], 1.0, joints=moving(wave), step=.1)
    segment = person(httpd)["segment"]
    assert call(httpd, "/actions/record", {"segment": segment})[0] == 200
    show(httpd, [(1, BOX)], .2, joints=moving(wave), step=.1)
    summary = call(httpd, "/actions/record/stop", {})[1]
    assert any("at least" in problem for problem in summary["problems"])
    assert call(httpd, "/actions/teach", {"name": "wave", "approved": True})[0] == 400
    assert call(httpd, "/actions/teach/discard", {})[0] == 200
    assert call(httpd, "/actions/record/stop", {})[0] == 400
    assert call(httpd, "/actions/teach", {"name": "wave", "approved": True})[0] == 400

    assert call(httpd, "/actions/record", {"segment": person(httpd)["segment"]})[0] == 200
    show(httpd, [(1, BOX), (2, BOX)], .5, joints=moving(wave), step=.1)  # someone steps right in front
    status, reply = call(httpd, "/actions/record/stop", {})
    assert status == 400 and "record again" in reply["error"]
    assert call(httpd, "/actions/record", {"segment": segment})[0] == 400  # that segment ended


def test_low_frame_rate_recording_is_accepted_and_its_quality_shown(learning):
    httpd, show = learning
    show(httpd, [(1, BOX)], 2.0, joints=moving(wave), step=.4)  # the server processes 2.5 frames a second
    assert call(httpd, "/actions")[1]["frame_rate"] == pytest.approx(2.5)
    assert call(httpd, "/actions")[1]["in_view"] == [{"segment": person(httpd)["segment"], "profile": None}]
    assert call(httpd, "/actions/record", {"segment": person(httpd)["segment"]})[0] == 200
    show(httpd, [(1, BOX)], 3.0, joints=moving(squat), step=.4)
    status, summary = call(httpd, "/actions/record/stop", {})
    assert status == 200 and summary["problems"] == [], summary  # refused before stage 13.3: gaps over 0.6 s
    quality = summary["quality"]
    assert quality["frame_rate"] == pytest.approx(2.5) and quality["poses"] >= 7 and quality["visible"] >= .7
    assert quality["movement"] is not None and quality["movements"] >= 1
    assert 0 < quality["kept_seconds"] <= summary["seconds"]  # taught: the movement, cut from the recording
    assert call(httpd, "/actions/teach", {"name": "squat", "approved": True})[0] == 200


def test_a_person_who_leaves_before_stop_is_refused(learning):
    httpd, show = learning
    show(httpd, [(1, BOX)], 1.0, joints=moving(wave), step=.1)
    assert call(httpd, "/actions/record", {"segment": person(httpd)["segment"]})[0] == 200
    show(httpd, [(1, BOX)], 1.5, joints=moving(squat), step=.1)
    show(httpd, [], 1.5, step=.1)  # out of view, though the segment has not ended yet
    status, summary = call(httpd, "/actions/record/stop", {})
    assert status == 400 or any("not seen" in problem for problem in summary["problems"]), summary


@pytest.mark.parametrize("path, body", [
    ("/actions/record", {"segment": True}), ("/actions/record", {"segment": 1.0}),
    ("/actions/settings", {"enabled": "yes"}), ("/actions/settings", {"retention_days": 0}),
    ("/actions/teach", {"name": "x\x00"}), ("/actions/intervals/correct", {"interval": 1, "rejected": 1}),
    ("/actions/styles", {"profile": 1, "enabled": "on"}), ("/actions/rename", {"action": -1, "name": "x"}),
    ("/actions/demonstrations/relabel", {"demonstration": 1}), ("/actions/review/teach", {"interval": "1"}),
])
def test_requests_are_validated(learning, path, body):
    httpd, _ = learning
    assert call(httpd, path, body)[0] == 400


def test_actions_follow_the_server_security_rules(learning):
    httpd, _ = learning
    assert call(httpd, "/actions/forget", {"confirm": True}, origin=False)[0] == 403
    assert call(httpd, "/actions/settings", b"{}", content_type="text/plain")[0] == 415
    assert call(httpd, "/actions/unknown", {})[0] == 404
    assert call(httpd, "/actions/settings", b"x" * 5000)[0] == 413


def snapshot(httpd):
    """What the existing stages recorded, without IDs and clock times."""
    view = call(httpd, "/household")[1]
    return {"segments": [(s["ended_by"], s["sitting_seconds"], s["unclear_seconds"], s["watch_seconds"])
                         for s in view["segments"]],
            "presence": httpd.preview.history.db.execute(
                "SELECT state FROM presence_events ORDER BY rowid").fetchall()}


def test_action_learning_changes_nothing_the_other_stages_record(preview_server):
    open_preview, show = preview_server
    snapshots = []
    for name, enabled in (("off.sqlite3", False), ("on.sqlite3", True)):
        httpd = open_preview(name, action_encoder="features", action_worker=False)
        if enabled:
            call(httpd, "/actions/settings", {"enabled": True})
            show(httpd, [(1, BOX)], 1.0, joints=moving(squat), step=.1)
            assert teach(httpd, show, squat, "squat", approved=True)[0] == 200
            show(httpd, [], 2.0)
        show(httpd, [(1, BOX)], 6.0, joints=moving(squat), postures={1: "sitting"}, step=.2)
        show(httpd, [], 2.0)
        show(httpd, [(1, BOX), (2, [400, 100, 500, 400])], 4.0, joints=moving(wave), postures={1: "sitting"}, step=.2)
        httpd.preview.end_coverage()
        snapshots.append(snapshot(httpd))
    off, on = snapshots
    # The run with actions on also recorded its teaching stretch first; everything after it is the same.
    assert on["segments"][:len(off["segments"])] == off["segments"]
    assert on["presence"][-len(off["presence"]):] == off["presence"]
