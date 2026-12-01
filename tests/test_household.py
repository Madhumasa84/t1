import pytest

from home_tower.household import Household, TrackSegments, iou, overlap, profile_name
from home_tower.presence import PresenceHistory

LEFT, RIGHT = [0, 0, 100, 200], [300, 0, 400, 200]
NEAR_LEFT = [70, 0, 170, 200]  # overlaps LEFT by 30 percent of either box, 18 percent of their union
ON_LEFT = [40, 0, 140, 200]  # 60 percent of either box, 43 percent of their union
OVER_LEFT = [20, 0, 120, 200]  # 80 percent of either box, 67 percent of their union
INSIDE_LEFT = [20, 100, 80, 190]  # wholly inside LEFT, 27 percent of their union: a child in front of an adult


def segments(observations, end=None):
    """Observations are (now, boxes) or (now, boxes, tracks whose box holds a second body)."""
    recorder = TrackSegments()
    for now, boxes, *shared in observations:
        recorder.observe(boxes, now, *shared)
    recorder.close(end)
    return [(track, start, stop, ended_by) for _, track, start, stop, ended_by in recorder.segments]


def test_overlap_measures():
    assert overlap(LEFT, RIGHT) == iou(LEFT, RIGHT) == 0
    assert overlap(LEFT, INSIDE_LEFT) == 1 and iou(LEFT, INSIDE_LEFT) == pytest.approx(.27)
    assert overlap(LEFT, OVER_LEFT) == pytest.approx(.8) and iou(LEFT, OVER_LEFT) == pytest.approx(2 / 3)


def test_people_apart_keep_one_segment_each_until_coverage_ends():
    observations = [(t / 10, [(1, LEFT), (2, RIGHT)]) for t in range(10)]
    assert sorted(segments(observations, end=1.0)) == [(1, 0.0, 1.0, "coverage"), (2, 0.0, 1.0, "coverage")]


def test_crossing_ends_both_segments_and_the_tracks_restart_unassigned():
    recorder = TrackSegments()
    first = recorder.observe([(1, LEFT), (2, RIGHT)], 0.0)
    assert recorder.observe([(1, LEFT), (2, OVER_LEFT)], 0.5) == {}  # crowded: nobody holds a segment
    recorder.observe([(1, OVER_LEFT), (2, LEFT)], 0.6)
    # The tracker may have swapped the IDs while the boxes overlapped. Both continue in new segments.
    after = recorder.observe([(1, RIGHT), (2, LEFT)], 1.0)
    assert set(after.values()).isdisjoint(first.values())
    recorder.close()
    assert sorted(row[1:] for row in recorder.segments) == [
        (1, 0.0, 0.5, "crowded"), (1, 1.0, 1.0, "coverage"), (2, 0.0, 0.5, "crowded"), (2, 1.0, 1.0, "coverage")]


def test_neighbours_that_stay_put_keep_their_segments():
    # Side by side, and a small box wholly inside a large one: the tracker does not confuse them.
    observations = [(t / 10, [(1, LEFT), (2, NEAR_LEFT), (3, INSIDE_LEFT)]) for t in range(10)]
    assert len(segments(observations)) == 3


def test_a_track_hidden_behind_a_neighbour_ends_both_from_when_it_vanished():
    # Track 2 disappears behind track 1 for longer than a dropout. Either ID could come back on the wrong person,
    # so the half-second allowance for a lone dropout does not apply.
    # At the first observation both are new beside each other, so their segments start one observation later.
    assert sorted(segments([(0.0, [(1, LEFT), (2, ON_LEFT)]), (0.1, [(1, LEFT), (2, ON_LEFT)]), (0.2, [(1, LEFT)]),
                            (0.4, [(1, LEFT)]), (0.6, [(1, LEFT), (2, ON_LEFT)])], end=0.8)) == [
        (1, 0.1, 0.2, "crowded"), (1, 0.4, 0.6, "crowded"), (2, 0.1, 0.2, "crowded"), (2, 0.6, 0.8, "coverage")]


def test_a_dropout_of_a_frame_beside_others_ends_nobody():
    observations = [(t / 25, [(1, LEFT), (2, ON_LEFT)]) for t in range(10)]
    observations[5] = (5 / 25, [(1, LEFT)])  # track 2's detection drops out for one frame at 25 fps
    assert sorted(segments(observations, end=0.4)) == [(1, 0.04, 0.4, "coverage"), (2, 0.04, 0.4, "coverage")]


def test_a_longer_hiding_ends_both_back_dated_to_when_it_began():
    recorder = TrackSegments()
    for now, boxes in [(0.0, [(1, LEFT), (2, ON_LEFT)]), (0.04, [(1, LEFT), (2, ON_LEFT)]), (0.08, [(1, LEFT)])]:
        recorder.observe(boxes, now)
    # Undecided at 0.12 s: track 1 carries on, so the preview still shows it assigned.
    assert recorder.observe([(1, LEFT)], 0.12) == {1: 1}
    recorder.observe([(1, LEFT)], 0.2)  # hidden longer than the allowance: both end at 0.08 s
    recorder.observe([(1, LEFT), (2, ON_LEFT)], 0.24)
    recorder.close(0.28)
    assert sorted(row[1:] for row in recorder.segments) == [
        (1, 0.04, 0.08, "crowded"), (1, 0.2, 0.24, "crowded"), (2, 0.04, 0.08, "crowded"), (2, 0.24, 0.28, "coverage")]


def test_no_new_segment_starts_beside_an_undecided_dropout():
    recorder = TrackSegments()
    recorder.observe([(1, LEFT), (2, ON_LEFT), (3, RIGHT)], 0.0)
    recorder.observe([(1, LEFT), (2, ON_LEFT), (3, RIGHT)], 0.04)
    recorder.observe([(1, LEFT), (2, OVER_LEFT), (3, RIGHT)], 0.08)  # crowded: both end
    # Track 2 drops out while track 1 is still clear of segments: track 1 waits rather than start one.
    assert recorder.observe([(1, LEFT), (3, RIGHT)], 0.12) == {3: 1}


def test_closing_during_an_undecided_dropout_ends_it_back_dated():
    assert sorted(segments([(0.0, [(1, LEFT), (2, ON_LEFT)]), (0.04, [(1, LEFT), (2, ON_LEFT)]),
                            (0.08, [(1, LEFT)])], end=0.12)) == [(1, 0.04, 0.08, "crowded"), (2, 0.04, 0.08, "crowded")]


def test_someone_appearing_beside_a_track_ends_its_segment():
    assert sorted(segments([(0.0, [(1, LEFT)]), (0.2, [(1, LEFT), (7, NEAR_LEFT)]),
                            (0.4, [(1, LEFT), (7, NEAR_LEFT)])], end=0.6)) == [
        (1, 0.0, 0.2, "crowded"), (1, 0.4, 0.6, "coverage"), (7, 0.2, 0.6, "coverage")]


def test_side_by_side_boxes_below_the_overlap_limit_stay_in_one_segment():
    observations = [(t / 10, [(1, LEFT), (2, NEAR_LEFT)]) for t in range(10)]
    assert len(segments(observations)) == 2


def test_an_untracked_box_over_a_track_crowds_it():
    assert segments([(0.0, [(1, LEFT)]), (0.2, [(1, LEFT), (None, ON_LEFT)]), (0.4, [(1, LEFT)])], end=0.6) == [
        (1, 0.0, 0.2, "crowded"), (1, 0.4, 0.6, "coverage")]


def test_a_box_holding_a_second_body_ends_its_segment():
    # At 0.4 s the pose step finds a second body inside track 1's box. Track 2 is apart and carries on.
    apart = [(1, LEFT), (2, RIGHT)]
    observations = [(0.0, apart), (0.2, apart), (0.4, apart, {1}), (0.6, apart)]
    assert sorted(segments(observations, end=.8)) == [
        (1, 0.0, .4, "crowded"), (1, .6, .8, "coverage"), (2, 0.0, .8, "coverage")]


def test_a_short_absence_keeps_the_segment():
    assert segments([(0.0, [(1, LEFT)]), (0.2, []), (0.6, [(1, LEFT)]), (0.8, [(1, LEFT)])], end=1.0) == [
        (1, 0.0, 1.0, "coverage")]


def test_a_longer_absence_ends_the_segment_where_the_track_went_missing():
    assert segments([(0.0, [(1, LEFT)]), (0.2, []), (0.4, []), (0.8, []), (1.0, [(1, LEFT)])], end=1.2) == [
        (1, 0.0, 0.2, "absent"), (1, 1.0, 1.2, "coverage")]


def test_a_return_after_a_long_unobserved_gap_starts_a_new_segment():
    assert segments([(0.0, [(1, LEFT)]), (0.2, []), (2.0, [(1, LEFT)])], end=2.2) == [
        (1, 0.0, 0.2, "absent"), (1, 2.0, 2.2, "coverage")]


def test_closing_while_a_track_is_missing_ends_it_where_it_went_missing():
    assert segments([(0.0, [(1, LEFT)]), (0.2, [(1, LEFT)]), (0.4, [])]) == [(1, 0.0, 0.4, "absent")]


def test_closing_without_an_end_uses_the_last_observation():
    assert segments([(0.0, [(1, LEFT)]), (0.3, [(1, LEFT)])]) == [(1, 0.0, 0.3, "coverage")]


@pytest.fixture
def history(tmp_path):
    history = PresenceHistory(tmp_path / "history.sqlite3")
    yield history
    history.db.close()


@pytest.fixture
def household(history):
    return Household(history)


def utc(seconds):
    return f"2026-11-30T10:00:{seconds:06.3f}Z"


def test_profile_names_and_roles_are_checked(household):
    assert profile_name("  Amma \t Devi ") == "Amma Devi"
    assert profile_name("ശ്രീ‍കുട്ടി") == "ശ്രീ‍കുട്ടി"  # a zero-width joiner inside a Malayalam name
    for name in ("", "   ", "x" * 41, "Bad\x00name", 7):
        with pytest.raises(ValueError):
            household.create_profile(name, "parent")
    with pytest.raises(ValueError):
        household.create_profile("Appa", "uncle")
    household.create_profile("Appa", "parent")
    with pytest.raises(ValueError):
        household.create_profile("appa", "grandparent")
    assert household.profiles() == [{"id": 1, "name": "Appa", "role": "parent"}]


def test_assigned_time_is_the_overlap_of_intervals_with_assigned_segments(history, household):
    # Track 3 sits from 1 to 9 s. A crossing ends its first segment at 4 s; a new segment runs from 5 s.
    history.record_intervals("run", [(3, "sitting", utc(1), utc(9), 8.0), (3, "unclear", utc(9), utc(10), 1.0)])
    first = household.start_segment("run", 3, utc(0))
    household.end_segment(first, utc(4), "crowded")
    second = household.start_segment("run", 3, utc(5))
    household.end_segment(second, utc(10), "coverage")
    other_run = household.start_segment("other", 3, utc(0))
    household.end_segment(other_run, utc(10), "coverage")
    amma = household.create_profile("Amma", "parent")
    paati = household.create_profile("Paati", "grandparent")
    household.assign(first, amma)

    rows = {row["id"]: row for row in household.segments(utc(0))}
    assert (rows[first]["profile"], rows[first]["sitting_seconds"], rows[first]["unclear_seconds"]) == (amma, 3.0, 0)
    assert (rows[second]["profile"], rows[second]["sitting_seconds"], rows[second]["unclear_seconds"]) == (None, 4.0, 1.0)
    assert rows[other_run]["sitting_seconds"] == 0  # a track ID means nothing outside its own tracker run
    # The crowded second, 4-5 s, belongs to no segment and so to nobody.

    household.assign(first, paati)  # correct the mistake
    household.assign(second, amma)
    rows = {row["id"]: row for row in household.segments(utc(0))}
    assert (rows[first]["profile"], rows[second]["profile"]) == (paati, amma)
    household.assign(second, None)
    assert household.assignments([first, second]) == {first: paati, second: None}


def test_unknown_segments_and_profiles_are_refused(household):
    segment = household.start_segment("run", 1, utc(0))
    with pytest.raises(LookupError):
        household.assign(segment, 99)
    with pytest.raises(LookupError):
        household.assign(segment + 1, None)


def test_a_segment_left_open_by_a_crash_ends_at_its_last_saved_interval(tmp_path):
    history = PresenceHistory(tmp_path / "history.sqlite3")
    household = Household(history)
    history.record_intervals("run", [(1, "sitting", utc(1), utc(3), 2.0)])
    crashed = household.start_segment("run", 1, utc(0))
    empty = household.start_segment("run", 2, utc(5))
    history.db.close()

    history = PresenceHistory(tmp_path / "history.sqlite3")
    rows = {row["id"]: row for row in Household(history).segments(utc(0))}
    assert (rows[crashed]["ended_at_utc"], rows[crashed]["sitting_seconds"]) == (utc(3), 2.0)
    assert rows[empty]["ended_at_utc"] == utc(5)
    history.db.close()


# End-to-end through the browser preview's pipeline, with scripted boxes, track IDs and final posture labels.
import json
import threading
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import torch
from ultralytics.engine.results import Results

from home_tower import camera_server
from home_tower import compare_video as video

S, U = "sitting", "unclear"
SOFA_LEFT, SOFA_RIGHT = [10, 40, 70, 110], [90, 40, 150, 110]


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def room(tmp_path, monkeypatch):
    """Returns open(): a CameraPreview on one history file, driven by room.show(now, boxes, labels)."""
    state = {"boxes": [], "labels": {}, "bodies": []}
    clock = Clock()

    def predict(model, frame, *args):
        if model == "pose":
            boxes = [box + [.9, 0] for box, _ in state["bodies"]]
            joints = torch.tensor([joints for _, joints in state["bodies"]], dtype=torch.float32).reshape(-1, 17, 3)
            return Results(frame, path="room.jpg", names={0: "person"},
                           boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6), keypoints=joints)
        boxes = [box + [.9, 0] for _, box in state["boxes"]]
        return Results(frame, path="room.jpg", names={0: "person"},
                       boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6))

    def track(frame, result, tracker):
        return result, {index: track for index, (track, _) in enumerate(state["boxes"]) if track is not None}

    def view(frame, people, pose, track_ids, hold, now, display_ids, intervals, timestamp):
        labels = {track: state["labels"].get(track, U) for track in track_ids.values()}
        intervals.observe(labels, timestamp)
        return frame, 0, 0, 0, labels

    monkeypatch.setattr(video, "predict_frame", predict)
    monkeypatch.setattr(video, "track_people", track)
    monkeypatch.setattr(video, "gated_pose_view", view)
    monkeypatch.setattr(camera_server, "monotonic", clock)
    image = np.zeros((120, 160, 3), np.uint8)
    previews = []

    class Room:
        def open(self):
            history = PresenceHistory(tmp_path / "history.sqlite3")
            models = ((video.POSE_GATE_MODEL, "detector", [0]), (video.MODELS[-1], "pose", [0]))
            with patch.object(camera_server.video, "load_models", return_value=models):
                self.preview = camera_server.CameraPreview(video.POSE_GATE_MODEL, history, 5)
            previews.append(self.preview)
            return self.preview

        def show(self, now, boxes, labels=None, session="browser", bodies=()):
            """bodies: the pose model's skeletons, [(pose box, 17 joints)]."""
            clock.now = now
            state["boxes"], state["labels"], state["bodies"] = boxes, labels or {}, list(bodies)
            self.preview.annotate(session, image)
            return {person["id"]: person for person in self.preview.in_view}

        def close(self):
            self.preview.disconnect()
            self.preview.history.db.close()

    yield Room()
    for preview in previews:
        preview.history.db.close()


def by_segment(preview):
    return {row["id"]: row for row in preview.household.segments("")}


def test_assignment_follows_a_track_only_until_a_crossing(room):
    preview = room.open()
    amma = preview.household.create_profile("Amma", "parent")
    paati = preview.household.create_profile("Paati", "grandparent")
    both = {1: S, 2: S}
    people = room.show(0.0, [(1, SOFA_LEFT), (2, SOFA_RIGHT)], both)
    first, second = people[1]["segment"], people[2]["segment"]
    preview.household.assign(first, amma)
    preview.household.assign(second, paati)
    assert room.show(1.0, [(1, SOFA_LEFT), (2, SOFA_RIGHT)], both)[1]["profile"] == amma
    # At 2.0 s the boxes overlap: while crowded, nobody holds a segment and nobody can be assigned.
    crowded = room.show(2.0, [(1, [40, 40, 100, 110]), (2, [50, 40, 110, 110])], both)
    assert [person["segment"] for person in crowded.values()] == [None, None]
    # The tracker may have swapped them. Both come back as new, unassigned segments.
    after = room.show(2.4, [(1, SOFA_RIGHT), (2, SOFA_LEFT)], both)
    assert {person["profile"] for person in after.values()} == {None}
    assert {person["segment"] for person in after.values()}.isdisjoint({first, second})
    room.show(3.0, [(1, SOFA_RIGHT), (2, SOFA_LEFT)], both)
    room.close()

    # Each sat 0-3 s. Assigned: 0-2 s each. The crowded 2.0-2.4 s counts for nobody; 2.4-3.0 s awaits review.
    preview = room.open()
    rows = by_segment(preview)
    assert (rows[first]["profile"], rows[first]["sitting_seconds"]) == (amma, pytest.approx(2.0, abs=.002))
    assert (rows[second]["profile"], rows[second]["sitting_seconds"]) == (paati, pytest.approx(2.0, abs=.002))
    review = [row for row in rows.values() if row["profile"] is None]
    assert [row["sitting_seconds"] for row in review] == [pytest.approx(.6, abs=.002)] * 2
    assert {row["ended_by"] for row in rows.values()} == {"crowded", "coverage"}

    # A correction moves exactly that segment's time; the restart above changed no assignment.
    preview.household.assign(first, paati)
    rows = by_segment(preview)
    totals = {profile: sum(row["sitting_seconds"] for row in rows.values() if row["profile"] == profile)
              for profile in (amma, paati)}
    assert totals == {amma: 0, paati: pytest.approx(4.0, abs=.004)}


def test_leaving_and_returning_needs_a_new_assignment(room):
    preview = room.open()
    amma = preview.household.create_profile("Amma", "parent")
    segment = room.show(0.0, [(1, SOFA_LEFT)], {1: S})[1]["segment"]
    preview.household.assign(segment, amma)
    room.show(0.4, [(1, SOFA_LEFT)], {1: S})
    room.show(0.6, [])  # gone for more than half a second
    room.show(1.4, [])
    # The tracker kept the ID, but someone else could have walked in: the new segment is unassigned.
    back = room.show(1.6, [(1, SOFA_LEFT)], {1: S})[1]
    assert back["segment"] != segment and back["profile"] is None
    room.close()
    preview = room.open()
    assert by_segment(preview)[segment]["sitting_seconds"] == pytest.approx(.6, abs=.002)


def test_a_second_body_inside_a_box_ends_its_assignment(room, skeleton):
    preview = room.open()
    amma = preview.household.create_profile("Amma", "parent")
    own, other = skeleton(40, 40, 70), skeleton(60, 40, 70)
    segment = room.show(0.0, [(1, own[0])], {1: S}, bodies=[own])[1]["segment"]
    preview.household.assign(segment, amma)
    assert room.show(0.2, [(1, own[0])], {1: S}, bodies=[own])[1]["profile"] == amma
    # Someone the detector does not box separately stands in front: one box, two bodies. No segment, no assignment.
    merged = [own[0][0], 40, other[0][2], 110]
    assert room.show(0.4, [(1, merged)], {1: S}, bodies=[own, other])[1]["segment"] is None
    back = room.show(0.6, [(1, own[0])], {1: S}, bodies=[own])[1]
    assert back["segment"] not in (None, segment) and back["profile"] is None
    room.close()
    preview = room.open()
    assert by_segment(preview)[segment]["sitting_seconds"] == pytest.approx(.4, abs=.002)


def test_a_new_session_ends_every_assignment(room):
    preview = room.open()
    amma = preview.household.create_profile("Amma", "parent")
    segment = room.show(0.0, [(1, SOFA_LEFT)], {1: S})[1]["segment"]
    preview.household.assign(segment, amma)
    room.show(0.5, [(1, SOFA_LEFT)], {1: S})
    restarted = room.show(0.7, [(1, SOFA_LEFT)], {1: S}, session="another browser")[1]
    assert restarted["profile"] is None and restarted["segment"] != segment
    room.close()


@pytest.fixture
def server(room):
    """The real handler on the test's own thread, as the server runs it: SQLite stays on one thread."""
    preview = room.open()
    httpd = camera_server.PreviewServer(("127.0.0.1", 0), camera_server.CameraHandler)
    httpd.preview = preview
    yield httpd, preview
    httpd.server_close()


def call(httpd, path, body=None, origin=True, content_type="application/json"):
    """Send one request from another thread and answer it here."""
    base = f"http://127.0.0.1:{httpd.server_port}"
    headers = {"Origin": base} if origin else {}
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        headers["Content-Type"] = content_type
    result = {}

    def client():
        try:
            with urlopen(Request(base + path, data=data, headers=headers), timeout=10) as response:
                result["value"] = response.status, json.loads(response.read())
        except HTTPError as error:
            payload = error.read()
            result["value"] = error.code, (json.loads(payload) if error.headers.get_content_type() == "application/json"
                                           else None)

    thread = threading.Thread(target=client)
    thread.start()
    httpd.handle_request()
    thread.join()
    return result["value"]


def test_profile_and_assignment_endpoints(server):
    httpd, preview = server
    segment = preview.household.start_segment("run", 1, "2026-11-30T10:00:00.000Z")
    assert call(httpd, "/profiles", {"name": " Amma ", "role": "parent"}) == (201, {"id": 1})
    assert call(httpd, "/profiles", {"name": "amma", "role": "parent"})[0] == 400
    assert call(httpd, "/profiles", {"name": "Appa", "role": "boss"})[0] == 400
    assert call(httpd, "/profiles", ["Appa"])[0] == 400
    assert call(httpd, "/profiles", b"{not json")[0] == 400
    assert call(httpd, "/profiles", b"[" * 4000)[0] == 400
    assert call(httpd, "/profiles", b"\xff")[0] == 400
    assert call(httpd, "/profiles", {"name": "Appa", "role": "parent"}, origin=False)[0] == 403
    assert call(httpd, "/profiles", {"name": "Appa", "role": "parent"}, content_type="text/plain")[0] == 415
    assert call(httpd, "/profiles", b"x" * 5000)[0] == 413
    assert call(httpd, "/assign", {"segment": segment, "profile": 1}) == (200, {"segment": segment, "profile": 1})
    assert call(httpd, "/assign", {"segment": True, "profile": 1})[0] == 400
    assert call(httpd, "/assign", {"segment": segment, "profile": 1.0})[0] == 400
    assert call(httpd, "/assign", {"segment": segment + 1, "profile": None})[0] == 404
    assert call(httpd, "/assign", {"segment": segment, "profile": 9})[0] == 404
    status, state = call(httpd, "/household")
    assert status == 200 and state["profiles"] == [{"id": 1, "name": "Amma", "role": "parent"}]
    assert state["roles"] == ["parent", "grandparent", "child"]
    assert call(httpd, "/missing")[0] == 404
