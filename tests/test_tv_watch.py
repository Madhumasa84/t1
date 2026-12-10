import json
import threading
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from home_tower import camera_server, compare_video as video
from home_tower.presence import PresenceHistory
from home_tower.tv import (
    AUTO, AWAY, CARRY_SECONDS, CHANGE_SECONDS, NOT_WATCHING, TOWARD, TV_OFF, TV_ON, UNCERTAIN, WATCHING,
    TvWatchTracker, estimate_viewing_direction, parse_tv, parse_tv_state, read_screen, screen_features, screen_sample,
)

TV_REGION = [0.05, 0.2, 0.25, 0.7]  # pixel [32, 96, 160, 336] on 640x480
TV_PIXELS = [32, 96, 160, 336]
VIEWER_1_BOX = [360, 120, 460, 400]
VIEWER_2_BOX = [490, 120, 590, 400]


def make_joints(box, facing):
    """Build 17x3 COCO keypoints centered on box for 'toward_left', 'away_right', 'front', or 'hidden'."""
    x1, y1, x2, _ = box
    cx = (x1 + x2) / 2.0
    hy = y1 + 40.0
    joints = np.zeros((17, 3), dtype=np.float32)
    joints[5] = [cx + 15, hy + 45, 0.9]
    joints[6] = [cx - 15, hy + 45, 0.9]
    if facing == "hidden":
        return joints
    if facing == "toward_left":
        joints[0] = [cx - 22, hy, 0.95]
        joints[1] = [cx - 14, hy - 8, 0.95]
        joints[3] = [cx + 8, hy - 6, 0.9]
    elif facing == "away_right":
        joints[0] = [cx + 22, hy, 0.95]
        joints[2] = [cx + 14, hy - 8, 0.95]
        joints[4] = [cx - 8, hy - 6, 0.9]
    elif facing == "front":
        joints[0] = [cx, hy, 0.95]
        joints[1] = [cx + 10, hy - 8, 0.95]
        joints[2] = [cx - 10, hy - 8, 0.95]
        joints[3] = [cx + 18, hy - 6, 0.9]
        joints[4] = [cx - 18, hy - 6, 0.9]
    return joints.tolist()


def make_frame(screen_mode):
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    x1, y1, x2, y2 = TV_PIXELS
    if screen_mode == "off":
        frame[y1:y2, x1:x2] = 12  # dark, still panel
    elif screen_mode == "on":
        # Striped high-contrast picture on the TV region, brighter than the room.
        patch = frame[y1:y2, x1:x2]
        patch[:, ::4] = (230, 200, 50)
        patch[:, 2::4] = (30, 60, 210)
    elif screen_mode == "dim":
        frame[y1:y2, x1:x2] = 60  # darker than the room: unreadable until it can be compared over time
    elif screen_mode == "bright":
        frame[y1:y2, x1:x2] = 250  # flat glowing panel
    return frame


def read(frame, earlier=None, clear=True, box=TV_PIXELS):
    return read_screen(screen_features(screen_sample(frame, box), earlier, clear))


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def tv_room(tmp_path, monkeypatch):
    state = {"frame": make_frame("on"), "people": [], "tv_detections": []}
    clock = Clock()

    def predict(model, frame, *args):
        if model == "pose":
            boxes = [box + [.9, 0] for _, box, _ in state["people"]]
            joints = np.array([j for _, _, j in state["people"]], dtype=np.float32)
            return Results(frame, path="room.jpg", names={0: "person"},
                           boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6),
                           keypoints=None if not len(boxes) else torch.from_numpy(joints),
                           speed={"inference": 1.0})
        boxes = [box + [.9, 0] for _, box, _ in state["people"]] + [box + [.9, 62] for box in state["tv_detections"]]
        return Results(frame, path="room.jpg", names={0: "person", 62: "tv"},
                       boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6),
                       speed={"inference": 1.0})

    def track(frame, result, tracker):
        people = result[result.boxes.cls == 0]
        kept_boxes = [[round(v, 2) for v in box] for box in people.boxes.xyxy.tolist()]
        ids = {}
        for index, kbox in enumerate(kept_boxes):
            for track_id, pbox, _ in state["people"]:
                if track_id is not None and [round(v, 2) for v in pbox] == kbox:
                    ids[index] = track_id
                    break
        return people, ids

    monkeypatch.setattr(video, "predict_frame", predict)
    monkeypatch.setattr(video, "track_people", track)
    monkeypatch.setattr(camera_server, "monotonic", clock)
    previews = []

    class Room:
        def open(self, tv_box=None, tv_state=None):
            history = PresenceHistory(tmp_path / "history.sqlite3")
            models = ((video.POSE_GATE_MODEL, "detector", [0, 62]), (video.MODELS[-1], "pose", [0]))
            with patch.object(camera_server.video, "load_models", return_value=models):
                self.preview = camera_server.CameraPreview(
                    video.POSE_GATE_MODEL, history, 5, tv_box=tv_box, tv_state=tv_state
                )
            previews.append(self.preview)
            return self.preview

        def show(self, now, people, *, screen="on", tv_detections=(), session="browser"):
            clock.now = now
            state["frame"] = make_frame(screen)
            state["people"] = people
            state["tv_detections"] = list(tv_detections)
            self.preview.annotate(session, state["frame"])
            return {person["id"]: person for person in self.preview.in_view}

        def close(self):
            self.preview.disconnect()
            self.preview.history.db.close()

    yield Room()
    for preview in previews:
        preview.history.db.close()


@pytest.fixture
def tv_server(tv_room):
    preview = tv_room.open()
    httpd = camera_server.PreviewServer(("127.0.0.1", 0), camera_server.CameraHandler)
    httpd.preview = preview
    yield httpd, preview, tv_room
    httpd.server_close()


def call(httpd, path, body=None, origin=True, content_type="application/json"):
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


def test_parse_tv_and_state_validation():
    assert parse_tv(None) is None
    assert parse_tv("0.05, 0.2, 0.25, 0.7") == [0.05, 0.2, 0.25, 0.7]
    assert parse_tv_state("auto") == "auto"
    assert parse_tv_state("on") == "on"
    with pytest.raises(ValueError):
        parse_tv([0.5, 0.2, 0.4, 0.7])
    with pytest.raises(ValueError):
        parse_tv_state("broken")


def test_screen_reading_is_relative_to_the_room():
    # A picture or a flat glowing panel brighter than the room is on at once.
    assert read(make_frame("on")) == TV_ON
    assert read(make_frame("bright")) == TV_ON
    # The same scenes under half or double the camera exposure read the same.
    for scale in (.5, 2.0):
        assert read(np.clip(make_frame("on") * scale, 0, 255).astype(np.uint8)) == TV_ON
    # A dark screen needs an earlier sample: unreadable at first, then off while it stays still.
    off = make_frame("off")
    assert read(off) == UNCERTAIN
    assert read(off, screen_sample(off, TV_PIXELS)) == TV_OFF
    assert read(np.clip(off * 2.0, 0, 255).astype(np.uint8), screen_sample(np.clip(off * 2.0, 0, 255).astype(
        np.uint8), TV_PIXELS)) == TV_OFF
    # A dark picture that changes while the room stays still is on.
    dark_scene = make_frame("dim")
    dark_scene[TV_PIXELS[1]:TV_PIXELS[3], TV_PIXELS[0]:TV_PIXELS[2]:8] = 5
    assert read(dark_scene, screen_sample(make_frame("dim"), TV_PIXELS)) == TV_ON
    # A still screen darker than the room but not under half its brightness may be a dim, still picture or a glossy
    # panel reflecting the room: neither on nor off.
    dim = make_frame("dim")
    assert .5 <= screen_sample(dim, TV_PIXELS)["brightness"] < 1
    assert read(dim, screen_sample(dim, TV_PIXELS)) == UNCERTAIN


def test_dark_panel_stays_off_when_camera_shakes_or_hands_cover_it():
    rng = np.random.default_rng(5)
    room = rng.integers(40, 200, (480, 640, 3), dtype=np.uint8)
    x1, y1, x2, y2 = TV_PIXELS
    room[y1:y2, x1:x2] = 15
    before = screen_sample(room, TV_PIXELS)
    # Handheld shake moves the whole textured room a few pixels; the still panel changes less than the room.
    shaken = np.roll(room, (4, 6), axis=(0, 1))
    assert read(shaken, before) == TV_OFF
    # An arm or towel moving over the panel is not a picture: with someone overlapping it, change is not compared.
    wiped = room.copy()
    wiped[y1 + 60:y1 + 120, x1 + 30:x2 - 30] = 200
    assert read(wiped, before) == TV_ON  # what the overlap gate prevents
    assert read(wiped, before, clear=False) == UNCERTAIN
    # A detector box that jumped by more than a grid cell is not compared either.
    moved = [x1 + 30, y1, x2 + 30, y2]
    assert read(room, screen_sample(room, TV_PIXELS), box=moved) == UNCERTAIN


def test_viewing_direction_geometry():
    # Sprawled wide recliner box with a 1-ear profile toward the TV must still read as toward.
    recliner = [340, 120, 635, 420]
    joints = np.zeros((17, 3), dtype=np.float32)
    joints[0] = [515, 215, 0.85]
    joints[1] = [520, 210, 0.85]
    joints[2] = [518, 210, 0.85]
    joints[3] = [530, 213, 0.88]
    assert estimate_viewing_direction(joints.tolist(), recliner, TV_PIXELS) == TOWARD

    assert estimate_viewing_direction(make_joints(VIEWER_1_BOX, "toward_left"), VIEWER_1_BOX, TV_PIXELS) == TOWARD
    assert estimate_viewing_direction(make_joints(VIEWER_1_BOX, "away_right"), VIEWER_1_BOX, TV_PIXELS) == AWAY
    assert estimate_viewing_direction(make_joints(VIEWER_1_BOX, "front"), VIEWER_1_BOX, TV_PIXELS) == AWAY
    assert estimate_viewing_direction(make_joints(VIEWER_1_BOX, "hidden"), VIEWER_1_BOX, TV_PIXELS) == UNCERTAIN


def test_zero_watch_time_when_tv_off_empty_or_facing_away():
    on_frame = make_frame("on")
    off_frame = make_frame("off")
    j_toward = make_joints(VIEWER_1_BOX, "toward_left")
    j_away = make_joints(VIEWER_1_BOX, "away_right")

    # TV off while viewer looks toward TV -> 0 watching, 0 uncertain.
    tracker = TvWatchTracker(TV_REGION)
    tracker.observe(off_frame, [], [], 0.0)
    for t in (0.5, 1.0, 2.0, 3.0):
        tracker.observe(off_frame, [(1, VIEWER_1_BOX, j_toward)], [], t)
    tracker.close(4.0)
    assert tracker.report()["watch_time_by_track_id"] == {}

    # A viewer already there when the dark screen is first seen waits as uncertain until it can be compared.
    tracker = TvWatchTracker(TV_REGION)
    for t in (0.0, 0.5, 1.0, 2.0, 3.0):
        tracker.observe(off_frame, [(1, VIEWER_1_BOX, j_toward)], [], t)
    tracker.close(4.0)
    assert tracker.report()["watch_time_by_track_id"][1]["watching_seconds"] == 0
    assert tracker.report()["watch_time_by_track_id"][1]["uncertain_seconds"] == pytest.approx(CHANGE_SECONDS)

    # Empty room while TV is on -> 0 watching, 0 uncertain.
    tracker = TvWatchTracker(TV_REGION)
    for t in (0.0, 1.0, 2.0):
        tracker.observe(on_frame, [], [], t)
    tracker.close(3.0)
    assert tracker.report()["watch_time_by_track_id"] == {}

    # Person facing away while TV is on -> 0 watching, 0 uncertain.
    tracker = TvWatchTracker(TV_REGION)
    for t in (0.0, 0.5, 1.0, 2.0):
        tracker.observe(on_frame, [(1, VIEWER_1_BOX, j_away)], [], t)
    tracker.close(3.0)
    assert tracker.report()["watch_time_by_track_id"] == {}


def test_uncertain_intervals_recorded_when_tv_state_or_direction_unclear():
    tracker = TvWatchTracker(TV_REGION)
    j_hidden = make_joints(VIEWER_1_BOX, "hidden")
    j_toward = make_joints(VIEWER_1_BOX, "toward_left")
    on_frame = make_frame("on")
    dim_frame = make_frame("dim")

    # TV state uncertain (a dim screen not yet comparable) + facing toward -> recorded as uncertain watch time.
    for t in (0.0, 0.2, 0.4):
        tracker.observe(dim_frame, [(1, VIEWER_1_BOX, j_toward)], [], t)
    # TV turns on once the face has been hidden for longer than a direction is carried -> still uncertain watch
    # time, then looks at TV at 4.0 -> watching.
    for t in (2.6, 3.0, 3.6):
        tracker.observe(on_frame, [(1, VIEWER_1_BOX, j_hidden)], [], t)
    for t in (4.0, 4.5, 6.0):
        tracker.observe(on_frame, [(1, VIEWER_1_BOX, j_toward)], [], t)
    tracker.close(7.0)
    summary = tracker.report()["watch_time_by_track_id"][1]
    assert summary["watching_seconds"] == pytest.approx(2.5, abs=0.002)
    assert summary["uncertain_seconds"] == pytest.approx(4.5, abs=0.002)


def test_readings_are_carried_through_brief_gaps_and_no_further():
    tv_px = TV_PIXELS
    on, off = {"brightness": 1.5, "change": None}, {"brightness": .1, "change": .2}
    viewer = {name: [(1, VIEWER_1_BOX, make_joints(VIEWER_1_BOX, name))]
              for name in ("toward_left", "away_right", "hidden")}
    unclear = make_joints(VIEWER_1_BOX, "toward_left")
    unclear[3] = [0, 0, 0]  # a nose and an eye but nothing to tell which way they point
    unclear[5] = [0, 0, 0]

    def states(frames):
        tracker = TvWatchTracker(TV_REGION)
        return [tracker.update(features, tv_px, people, t).get(1) for t, features, people in frames]

    # A head keeps its direction while its face can't be read, for CARRY_SECONDS after the last reading.
    watched = states([(0.0, on, viewer["toward_left"]), (0.5, on, viewer["toward_left"]),
                      (1.5, on, viewer["hidden"]), (0.5 + CARRY_SECONDS, on, viewer["hidden"]),
                      (0.9 + CARRY_SECONDS, on, viewer["hidden"]), (1.3 + CARRY_SECONDS, on, viewer["hidden"])])
    assert watched == [UNCERTAIN, WATCHING, WATCHING, WATCHING, WATCHING, UNCERTAIN]
    # A head turned away stays turned away: no watching and nothing to review while it is hidden.
    assert states([(0.0, on, viewer["away_right"]), (0.5, on, viewer["hidden"]),
                   (1.5, on, viewer["hidden"])]) == [NOT_WATCHING] * 3
    # A face that is seen but unclear replaces the carried direction at once.
    assert states([(0.0, on, viewer["toward_left"]), (0.5, on, viewer["toward_left"]),
                   (1.0, on, [(1, VIEWER_1_BOX, unclear)]), (1.5, on, viewer["hidden"])])[-1] == UNCERTAIN

    # A screen read as on stays on while it can't be read, for CARRY_SECONDS after the last reading.
    hidden_screen = states([(0.0, on, viewer["toward_left"]), (0.5, on, viewer["toward_left"]),
                            (1.5, None, viewer["toward_left"]), (0.5 + CARRY_SECONDS, None, viewer["toward_left"]),
                            (0.9 + CARRY_SECONDS, None, viewer["toward_left"]),
                            (1.3 + CARRY_SECONDS, None, viewer["toward_left"])])
    assert hidden_screen == [UNCERTAIN, WATCHING, WATCHING, WATCHING, WATCHING, UNCERTAIN]
    # A screen switched off before it is hidden is never carried as on.
    assert states([(0.0, on, viewer["toward_left"]), (0.5, on, viewer["toward_left"]),
                   (1.0, off, viewer["toward_left"]), (1.5, None, viewer["toward_left"]),
                   (2.0, None, viewer["toward_left"])]) == [UNCERTAIN, WATCHING, NOT_WATCHING, NOT_WATCHING, UNCERTAIN]

    # Nothing is carried across a camera gap.
    tracker = TvWatchTracker(TV_REGION)
    tracker.update(on, tv_px, viewer["toward_left"], 0.0)
    tracker.update(on, tv_px, viewer["toward_left"], 0.5)
    tracker.reset_coverage()
    assert tracker.update(None, tv_px, viewer["hidden"], 1.0) == {1: UNCERTAIN}


def test_two_viewers_watching_then_one_leaves_and_household_totals_match(tv_server):
    httpd, preview, room = tv_server
    amma = call(httpd, "/profiles", {"name": "Amma", "role": "parent"})[1]["id"]
    paati = call(httpd, "/profiles", {"name": "Paati", "role": "grandparent"})[1]["id"]
    assert call(httpd, "/tv", {"tv": TV_REGION, "state": "auto"}) == (200, {"tv": TV_REGION, "state": "auto"})
    assert call(httpd, "/tv", {})[0] == 400
    assert call(httpd, "/tv", {"state": "broken"})[0] == 400
    assert call(httpd, "/tv", {"tv": TV_REGION}, origin=False)[0] == 403

    j1 = make_joints(VIEWER_1_BOX, "toward_left")
    j2 = make_joints(VIEWER_2_BOX, "toward_left")
    # Both watch from t=0..5 s (first 0.3 s held as uncertain, 0.5..5.0 watching = 4.5 s).
    p = room.show(0.0, [(1, VIEWER_1_BOX, j1), (2, VIEWER_2_BOX, j2)], screen="on")
    assert call(httpd, "/assign", {"segment": p[1]["segment"], "profile": amma})[0] == 200
    assert call(httpd, "/assign", {"segment": p[2]["segment"], "profile": paati})[0] == 200
    for t in (0.5, 1.0, 2.5, 4.0):
        assert room.show(t, [(1, VIEWER_1_BOX, j1), (2, VIEWER_2_BOX, j2)], screen="on")[1]["watch_state"] == WATCHING

    # Viewer 1 leaves at t=5.0 s while Viewer 2 stays until coverage ends at t=10.0 s.
    for t in (5.0, 7.0, 9.0, 10.0):
        in_view = room.show(t, [(2, VIEWER_2_BOX, j2)], screen="on")
        assert set(in_view) == {2} and in_view[2]["watch_state"] == WATCHING
    status, state = call(httpd, "/household")
    assert status == 200 and state["tv"]["box"] == TV_REGION and state["tv"]["state"] == AUTO
    room.close()

    reopened = room.open()
    assert reopened.household.tv() == TV_REGION and reopened.household.tv_state() == AUTO
    rows = reopened.household.segments("")
    totals = {pid: sum(r["watch_seconds"] for r in rows if r["profile"] == pid) for pid in (amma, paati)}
    uncertains = {pid: sum(r["watch_uncertain_seconds"] for r in rows if r["profile"] == pid) for pid in (amma, paati)}
    assert totals[amma] == pytest.approx(4.5, abs=0.002)
    assert totals[paati] == pytest.approx(9.5, abs=0.002)
    assert uncertains[amma] == pytest.approx(0.5, abs=0.002)
    assert uncertains[paati] == pytest.approx(0.5, abs=0.002)


def test_auto_detected_tv_through_compare_video(tmp_path, monkeypatch):
    source = tmp_path / "livingroom.mp4"
    out = tmp_path / "out"
    out.mkdir()
    frame_on = make_frame("on")
    j_toward = make_joints(VIEWER_1_BOX, "toward_left")
    j_away = make_joints(VIEWER_1_BOX, "away_right")

    class Capture:
        index = -1

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == video.cv2.CAP_PROP_FPS:
                return 2.0
            if prop == video.cv2.CAP_PROP_POS_MSEC:
                return max(0, self.index) * 500.0
            return 0.0

        def read(self):
            self.index += 1
            return self.index < 6, frame_on.copy()  # 3.0 seconds total: 0.0..2.5 + 0.5 frame period

        def release(self):
            pass

    class DummyEncoder:
        def __init__(self, command, **kwargs):
            from pathlib import Path
            Path(command[-1]).write_bytes(b"")
            self.stdin = self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write(self, data):
            pass

        def close(self):
            pass

        def wait(self):
            return 0

    cap = Capture()
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda *_: cap)
    monkeypatch.setattr(video.subprocess, "Popen", DummyEncoder)
    monkeypatch.setattr(video, "new_tracker", lambda: video.SimpleNamespace(
        args=video.SimpleNamespace(track_low_thresh=0.1), update=lambda boxes, frame: np.zeros((0, 8))))

    def predict(model, frame, *args):
        idx = cap.index
        joints = j_toward if idx < 4 else j_away  # watches 0..2.0 s, turns away 2.0..3.0 s
        if model == "pose":
            return Results(frame, path="livingroom.jpg", names={0: "person"},
                           boxes=torch.tensor([VIEWER_1_BOX + [.9, 0]], dtype=torch.float32),
                           keypoints=torch.tensor([joints], dtype=torch.float32),
                           speed={"inference": 1.0})
        return Results(frame, path="livingroom.jpg", names={0: "person", 62: "tv"},
                       boxes=torch.tensor([VIEWER_1_BOX + [.9, 0], TV_PIXELS + [.9, 62]], dtype=torch.float32),
                       speed={"inference": 1.0})

    monkeypatch.setattr(video, "predict_frame", predict)
    monkeypatch.setattr(video, "track_people", lambda frame, result, tracker: (result[result.boxes.cls == 0], {0: 1}))

    models = [(video.POSE_GATE_MODEL, "detector", [0, 62]), (video.MODELS[-1], "pose", [0])]
    video.compare(source, out, models, pipeline=True)
    report = json.loads((out / "livingroom_scores.json").read_text())
    watch = report["tv"]["watch_time_by_track_id"]["1"]
    assert watch["watching_seconds"] == pytest.approx(2.0, abs=0.002)
    assert watch["uncertain_seconds"] == pytest.approx(0.5, abs=0.002)


def test_on_screen_actor_ignored_and_occluded_tv_is_uncertain(tv_room):
    room = tv_room
    preview = room.open(tv_box=TV_REGION)
    # Empty room with an actor detected inside the TV screen: zero people in view, zero watch time.
    actor_box = [45, 110, 145, 310]
    for t in (0.0, 2.0, 4.0, 5.5):
        in_view = room.show(t, [(1, actor_box, make_joints(actor_box, "front"))], screen="on")
        assert in_view == {}
    assert preview.room.state == "No one visible"

    # Real person walks right in front of an off TV: occluded screen reads uncertain, never ON.
    in_front = [20, 80, 180, 440]
    in_view = room.show(5.5 + CARRY_SECONDS + .5, [(2, in_front, make_joints(in_front, "toward_left"))], screen="on")
    assert preview.tv_tracker.last_screen_state == UNCERTAIN
    assert in_view[1]["watch_state"] == UNCERTAIN
    room.close()
    assert preview.tv_tracker.report()["watch_time_by_track_id"].get(1) is None


def test_transient_false_tv_detection_does_not_lock_on():
    tracker = TvWatchTracker()
    frame = make_frame("dim")
    j_toward = make_joints(VIEWER_1_BOX, "toward_left")
    # Single false-positive TV detection at t=0.0, then none on t=0.5..2.0.
    tracker.observe(frame, [(1, VIEWER_1_BOX, j_toward)], [TV_PIXELS], 0.0)
    for t in (0.5, 1.0, 2.0):
        assert tracker.observe(frame, [(1, VIEWER_1_BOX, j_toward)], [], t) == {}
    assert tracker.seen_tv_box is None
    tracker.close(2.5)
    assert tracker.report()["watch_time_by_track_id"] == {
        1: {"watching_seconds": 0, "uncertain_seconds": 0.5,
            "intervals": [{"state": UNCERTAIN, "start_seconds": 0.0, "end_seconds": 0.5}]}
    }

    # Even if confirmed briefly by 5 quick detections, disappearance expires seen_tv_box.
    tracker2 = TvWatchTracker()
    for t in (0.0, 0.05, 0.1, 0.15, 0.2):
        tracker2.observe(frame, [(1, VIEWER_1_BOX, j_toward)], [TV_PIXELS], t)
    assert tracker2.seen_tv_box == TV_PIXELS
    tracker2.observe(frame, [(1, VIEWER_1_BOX, j_toward)], [], 0.5)
    assert tracker2.seen_tv_box == TV_PIXELS
    assert tracker2.observe(frame, [(1, VIEWER_1_BOX, j_toward)], [], 2.5) == {}
    assert tracker2.seen_tv_box is None


def test_saved_frames_replay_through_update_with_identical_totals():
    j_toward = make_joints(VIEWER_1_BOX, "toward_left")
    j_away = make_joints(VIEWER_1_BOX, "away_right")
    live = TvWatchTracker()
    saved = []
    timeline = [(t / 4, "on" if t < 16 else "off", j_toward if t % 9 else j_away) for t in range(24)]
    for now, screen, joints in timeline:
        people = [(1, VIEWER_1_BOX, joints)]
        live.observe(make_frame(screen), people, [TV_PIXELS], now)
        saved.append((live.last_screen_features, live.last_tv_box, people, now))
    live.close(6.0)

    replay = TvWatchTracker()
    for features, tv_box, people, now in saved:
        replay.update(features, tv_box, people, now)
    replay.close(6.0)
    assert replay.report() == live.report()
    assert live.report()["watch_time_by_track_id"][1]["watching_seconds"] > 0
